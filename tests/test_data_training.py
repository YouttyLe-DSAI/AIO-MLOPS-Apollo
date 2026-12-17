"""The data flow and the training flow: checks, versions, gate, names (small fake data, local MLflow)."""
import copy
import json

import numpy as np
import pytest
import yaml

from src.baseline.common import MEAN, STD, split_indices
from src.baseline.pipeline import gate, next_id
from src.dataset import pipeline as data

TOL = 0.02


@pytest.fixture(scope="module")
def cifar():
    """50,000 + 10,000 different random images with CIFAR-10's channel mean and deviation."""
    rng = np.random.default_rng(0)

    def images(n):
        return np.clip((rng.standard_normal((n, 32, 32, 3), dtype=np.float32) * STD + MEAN) * 255, 0, 255).astype(np.uint8)
    y, ty = np.repeat(np.arange(10), 5000), np.repeat(np.arange(10), 1000)
    return {"train": (images(50000), y), "test": (images(10000), ty)}, {"indices": split_indices(y, 42, 500, 100)}


def failed(rows):
    return [r["name"] for r in rows if not r["ok"]]


def test_good_data_passes_every_check(cifar):
    assert failed(data.check(*cifar, TOL)) == []


def test_each_defect_is_found(cifar):
    (images, manifest) = cifar
    x, y = images["train"]
    tx, ty = images["test"]
    val, train = manifest["indices"]["validation"][0], manifest["indices"]["train"][0]

    leak = x.copy()
    leak[train] = tx[0]
    assert failed(data.check({"train": (leak, y), "test": (tx, ty)}, manifest, TOL)) == ["no identical image in two splits"]
    leak = x.copy()
    leak[train] = leak[val]
    assert failed(data.check({"train": (leak, y), "test": (tx, ty)}, manifest, TOL)) == ["no identical image in two splits"]
    blank = x.copy()
    blank[train] = 0
    assert failed(data.check({"train": (blank, y), "test": (tx, ty)}, manifest, TOL)) == ["no blank images"]
    labels = y.copy()
    labels[train] = (labels[train] + 1) % 10
    assert "class balance" in failed(data.check({"train": (x, labels), "test": (tx, ty)}, manifest, TOL))
    bad = copy.deepcopy(manifest)
    bad["indices"]["calibration"][0] = val
    assert failed(data.check(images, bad, TOL)) == ["calibration only from training"]
    bad = copy.deepcopy(manifest)
    bad["indices"]["train"].append(val)
    assert "split covers everything once" in failed(data.check(images, bad, TOL))
    assert failed(data.check(images, manifest, 0)) == ["preprocessing constants"]


def test_a_dataset_version_is_published_once_and_fetched_back(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    data.mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    c = yaml.safe_load(open("configs/dataset.yaml"))
    root = tmp_path / "data"
    root.mkdir()
    (root / data.ARCHIVE).write_bytes(b"archive")
    (root / data.RECEIPT).write_text(json.dumps({"url": "https://example.org/x", "md5": "0"}))

    def publish(seed):
        path = root / f"manifest{seed}.json"
        path.write_text(json.dumps({"seed": seed, "counts": {"train": 1}}))
        return data.publish(c, root, path, [{"name": "images", "ok": True, "detail": "fine"}])
    v1, run, new = publish(42)
    assert (v1, new) == ("cifar10-v1", True) and publish(42) == (v1, run, False)
    assert publish(7)[0] == "cifar10-v2"
    assert data.fetch("latest", tmp_path / "a")["version"] == "cifar10-v2"
    got = data.fetch("cifar10-v1", tmp_path / "b")
    assert got["run_id"] == run and got["seed"] == 42 and (tmp_path / "b" / data.ARCHIVE).read_bytes() == b"archive"
    with pytest.raises(SystemExit, match="not published"):
        data.fetch("cifar10-v9", tmp_path / "c")


def test_the_gate():
    rule = yaml.safe_load(open("configs/training.yaml"))["gate"]

    def passed(top1, reference=0.9485):
        return [ok for _, ok, _ in gate(top1, reference, rule)]
    assert passed(0.9485) == passed(0.9435) == [True, True]
    assert passed(0.9434) == [True, False] and passed(0.93) == [False, False]


def test_model_version_ids_are_never_reused():
    ids = ["resnet18-baseline-fp32-v1", "resnet18-baseline-fp32-v10", "resnet18-baseline-fp16-v12", "resnet18-baseline-fp32-v1-rc"]
    assert next_id("resnet18-baseline-fp32", ids) == "resnet18-baseline-fp32-v11"
    assert next_id("resnet18-baseline-fp32", []) == "resnet18-baseline-fp32-v1"


def test_the_training_seed_does_not_move_the_split():
    c = yaml.safe_load(open("configs/baseline.l4.yaml"))
    d = yaml.safe_load(open("configs/dataset.yaml"))
    assert c["split_seed"] == d["seed"] and all(c[k] == d[k] for k in ("val_per_class", "calibration_per_class"))
    old = yaml.safe_load(open("configs/baseline.yaml"))
    recipe = ("model", "epochs", "batch_size", "lr", "momentum", "weight_decay", "deterministic", "seed")
    assert all(c[k] == old[k] for k in recipe)
