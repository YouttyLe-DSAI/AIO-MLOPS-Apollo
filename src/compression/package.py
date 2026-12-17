"""ONNX export and the Model version folder (model.onnx + meta.yaml + evidence) of the serving contract."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml

from src.baseline.common import CLASSES, MEAN, STD, sha256
from src.compression.precision import precision_of


def export_onnx(model, target: Path) -> None:
    """Same interface as the baseline: input [N,3,32,32] float32 (already normalized) -> logits [N,10]."""
    target.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), str(target), opset_version=17, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    onnx.checker.check_model(onnx.load(str(target)))


def check_parity(model, path: Path) -> float:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for n in (1, 8, 31):
        x = np.random.default_rng(42).standard_normal((n, 3, 32, 32)).astype(np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(x)).numpy()
        actual = session.run(["logits"], {"input": x})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        worst = max(worst, float(np.abs(actual - expected).max()))
    return worst


def write_folder(folder: Path, model: Path, *, model_version_id: str, variant: str, precision: str, accuracy: float,
                 manifest: dict, manifest_sha256: str, source: dict, compression: dict, evidence: dict[str, object]) -> Path:
    found = precision_of(onnx.load(str(model)))
    if found != precision:
        raise ValueError(f"{model_version_id}: the ONNX is {found}, not {precision}")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(model, folder / "model.onnx")
    meta = {
        "model_version_id": model_version_id, "variant": variant, "target_precision": precision, "artifact_format": "onnx",
        "input": {"name": "input", "shape": [-1, 3, 32, 32], "dtype": "float32"},
        "output": {"name": "logits", "shape": [-1, 10], "dtype": "float32"},
        "num_classes": 10, "offline_top1_accuracy": accuracy,
        "preprocessing": {"color": "RGB", "layout": "NCHW", "scale": "uint8 / 255", "mean": list(MEAN), "std": list(STD),
                          "input_already_normalized": True},
        "class_order": CLASSES,
        "dataset": {"name": manifest["dataset"], "seed": manifest["seed"], "counts": manifest["counts"],
                    "manifest_sha256": manifest_sha256, "calibration_source": "training subset only"},
        "compression": compression,
        "source": {**source, "onnx_sha256": sha256(folder / "model.onnx")},
    }
    (folder / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    for name, value in evidence.items():
        if isinstance(value, Path):
            shutil.copy2(value, folder / name)
        else:
            (folder / name).write_text(value if isinstance(value, str) else json.dumps(value, indent=2) + "\n")
    return folder
