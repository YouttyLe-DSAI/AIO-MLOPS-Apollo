"""Contracts of src/compression: synthetic data only, nothing here measures CIFAR-10 quality."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml

from src.baseline.common import build_model, split_indices
from src.compression import package, precision
from src.compression.data import Cifar10, augment, check_no_leakage, check_split
from src.compression.pruning import prune
from src.compression.training import distillation_loss, fit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/compression.yaml").read_text())


def load(path, **stubs):
    for name in stubs:
        sys.modules.setdefault(name, stubs[name])
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest():
    labels = np.repeat(np.arange(10), 40)
    return {"dataset": "CIFAR-10", "seed": 42, "indices": split_indices(labels, 42, 4, 2), "counts": {"test": 40},
            "files_sha256": {"a": "b"}, "class_order": ["x"]}


@pytest.fixture(scope="module")
def data(manifest):
    d = object.__new__(Cifar10)
    d.device, d.manifest = "cpu", manifest
    d.mean, d.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    g = torch.Generator().manual_seed(0)
    d.images = {k: torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8, generator=g) for k, n in (("official_train", 400), ("test", 40))}
    d.labels = {"official_train": torch.arange(10).repeat_interleave(40), "test": torch.arange(10).repeat(4)}
    return d


@pytest.fixture(scope="module")
def fp32(tmp_path_factory):
    torch.manual_seed(0)
    model = build_model().eval()
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    package.export_onnx(model, path)
    return model, path


def test_calibration_comes_from_training_images_only(manifest):
    assert check_no_leakage(manifest)["in_validation"] == 0
    leaked = json.loads(json.dumps(manifest))
    leaked["indices"]["calibration"][0] = leaked["indices"]["validation"][0]
    with pytest.raises(ValueError, match="training subset"):
        check_no_leakage(leaked)


def test_a_different_split_is_refused(manifest):
    other = json.loads(json.dumps(manifest))
    other["indices"]["train"].pop()
    with pytest.raises(ValueError, match="indices"):
        check_split(manifest, other)


def test_augmentation_is_a_shifted_or_flipped_crop():
    x = torch.randint(1, 256, (64, 3, 32, 32), dtype=torch.uint8)
    out = augment(x, torch.Generator().manual_seed(1))
    assert out.shape == x.shape and out.dtype == x.dtype
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4))
    for i in range(8):
        crops = [c for t in range(9) for l in range(9) for c in (padded[i, :, t:t + 32, l:l + 32],)]
        assert any(torch.equal(out[i], c) or torch.equal(out[i], c.flip(2)) for c in crops)


def test_distillation_loss_matches_its_two_limits():
    s, t, y = torch.randn(6, 10), torch.randn(6, 10), torch.arange(6)
    assert torch.isclose(distillation_loss(s, t, y, 4.0, 0.0), torch.nn.functional.cross_entropy(s, y))
    assert distillation_loss(t, t, y, 4.0, 1.0).abs() < 1e-6
    assert distillation_loss(s, t, y, 4.0, 1.0) > 0


def test_fit_learns_and_keeps_the_best_validation_epoch(data):
    stage = {"epochs": 2, "lr": 0.01, "momentum": 0.9, "weight_decay": 0.0}
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    teacher = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    before = [p.clone() for p in teacher.parameters()]
    summary, history = fit(model, data, {"precision": "fp32", "seed": 1, "batch_size": 64, "eval_batch_size": 64},
                           {**stage, "temperature": 4.0, "alpha": 0.9}, teacher=teacher)
    assert [r["epoch"] for r in history] == [1, 2]
    assert summary["best_val_accuracy"] == max(r["val_accuracy"] for r in history)
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters()))  # the teacher does not move


def test_pruning_really_shrinks_the_architecture(tmp_path):
    model = build_model()
    evidence = prune(model, 0.5, 8)
    assert evidence["after"]["params"] == sum(p.numel() for p in model.parameters()) < evidence["before"]["params"] == 11_173_962
    assert evidence["after"]["macs"] < evidence["before"]["macs"]
    assert all(n % 8 == 0 for n in evidence["after"]["channels"].values())
    assert model.fc.out_features == 10
    package.export_onnx(model, tmp_path / "p.onnx")
    assert package.check_parity(model, tmp_path / "p.onnx") < 1e-3


def test_fp16_keeps_the_float32_interface(fp32, tmp_path):
    _, source = fp32
    precision.to_fp16(source, tmp_path / "m.onnx")
    m = onnx.load(str(tmp_path / "m.onnx"))
    assert precision.precision_of(m) == "FP16" and precision.precision_of(onnx.load(str(source))) == "FP32"
    assert {v.type.tensor_type.elem_type for v in [*m.graph.input, *m.graph.output]} == {onnx.TensorProto.FLOAT}


def test_int8_quantizes_only_the_shortcut_of_each_residual_add(fp32, tmp_path):
    _, source = fp32
    images = np.random.default_rng(0).standard_normal((8, 3, 32, 32)).astype(np.float32)
    precision.to_int8(source, tmp_path / "m.onnx", images, "minmax")
    m = onnx.load(str(tmp_path / "m.onnx"))
    made_by = {o: n for n in m.graph.node for o in n.output}
    adds = [n for n in m.graph.node if n.op_type == "Add"]
    assert len(adds) == 8
    for add in adds:
        assert sorted(made_by[i].op_type for i in add.input) == ["Conv", "DequantizeLinear"]
    for conv in (n for n in m.graph.node if n.op_type == "Conv"):
        assert [made_by[i].op_type for i in conv.input[:2]] == ["DequantizeLinear"] * 2
    assert len(precision.onnx_predictions(tmp_path / "m.onnx", images)) == 8


def test_release_accepts_exactly_what_the_pipeline_writes(fp32, tmp_path):
    _, source = fp32
    fetch = load("infra/release/fetch_model.py", boto3=types.ModuleType("boto3"))
    build = load("infra/release/build_engine.py")
    images = np.zeros((4, 3, 32, 32), np.float32)
    precision.to_fp16(source, tmp_path / "FP16.onnx")
    precision.to_int8(source, tmp_path / "INT8.onnx", images + 1, "minmax")
    for name, path in (("FP32", source), ("FP16", tmp_path / "FP16.onnx"), ("INT8", tmp_path / "INT8.onnx")):
        assert fetch.onnx_precision(path) == name == precision.precision_of(onnx.load(str(path)))
        cmd = build.trtexec_command({"input": {"name": "input", "shape": [-1, 3, 32, 32]}, "target_precision": name}, path, tmp_path / "x")
        assert not {"--fp16", "--int8"} & set(cmd) and not any(a.startswith("--calib") for a in cmd)  # gone in TensorRT 11


def test_the_folder_follows_the_serving_contract(fp32, manifest, tmp_path):
    _, source = fp32
    args = dict(model_version_id="m-v1", variant="baseline", accuracy=0.9, manifest=manifest, manifest_sha256="s",
                source={"created_by": "t", "training_run": "r"}, compression={"method": "x"}, evidence={"e.json": {"a": 1}})
    meta = yaml.safe_load((package.write_folder(tmp_path / "ok", source, precision="FP32", **args) / "meta.yaml").read_text())
    required = load("scripts/register_model_version.py").REQUIRED
    assert all(meta.get(k) is not None for k in required)
    assert meta["dataset"]["calibration_source"].startswith("train") and (tmp_path / "ok/e.json").is_file()
    with pytest.raises(ValueError, match="FP32, not INT8"):
        package.write_folder(tmp_path / "bad", source, precision="INT8", **args)


def test_config_is_consistent():
    ids = [CONFIG[v]["model_version_id"] for v in ("fp16", "int8", "pruned", "distilled")]
    assert len(set(ids)) == 4 and CONFIG["baseline"]["model_version_id"] not in ids
    assert set(CONFIG["int8"]["methods"]) <= set(precision.METHODS)
    base = yaml.safe_load((ROOT / "configs/baseline.yaml").read_text())
    assert all(CONFIG[k] == base[k] for k in ("seed", "val_per_class", "calibration_per_class", "batch_size"))
