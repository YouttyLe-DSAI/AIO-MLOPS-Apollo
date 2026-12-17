"""Data flow: download -> check -> split -> publish a dataset version in MLflow.

    python -m src.dataset.pipeline --config configs/dataset.yaml --data-root data [--no-publish]

A version (cifar10-v1, cifar10-v2, ...) is one finished run of the MLflow experiment `data` that holds the archive,
the split manifest and the check report. It never changes: the same archive and split give the same version again,
anything else gives the next number. Training fetches a version with `fetch()`, so every model names its data.
No GPU needed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import yaml
from mlflow import MlflowClient
from torchvision import datasets

from src.baseline.common import CLASSES, MEAN, STD, prepare, sha256, write_json

EXPERIMENT = "data"
ARCHIVE = "cifar-10-python.tar.gz"
RECEIPT = "download_provenance.json"
MANIFEST = "dataset_manifest.json"
FOLDER = "dataset"  # artifact folder of the MLflow run


def say(text: str) -> None:
    print(text, flush=True)


def download(sources: list[str], root: Path) -> str:
    """The first source that answers with the official archive (scripts/download_data.py checks the MD5)."""
    script = Path(__file__).resolve().parents[2] / "scripts/download_data.py"
    for source in sources:
        if subprocess.run([sys.executable, str(script), "--source", source, "--data-root", str(root)]).returncode == 0:
            return source
        say(f"  {source}: failed, trying the next source")
    raise SystemExit("No source delivered the official archive")


def images_of(root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for name, train in (("train", True), ("test", False)):
        ds = datasets.CIFAR10(root, train=train, download=False)
        out[name] = (np.asarray(ds.data), np.asarray(ds.targets))
    return out


def check(data: dict, manifest: dict, tolerance: float) -> list[dict]:
    """Every check as {"name", "ok", "detail"}; one that fails stops the flow before anything is published."""
    (x, y), (tx, ty) = data["train"], data["test"]
    idx = {k: set(v) for k, v in manifest["indices"].items()}
    train, val, calib = idx["train"], idx["validation"], idx["calibration"]
    rows = []

    def add(name: str, ok, detail: str) -> None:
        rows.append({"name": name, "ok": bool(ok), "detail": detail})

    add("images", x.shape == (50000, 32, 32, 3) and tx.shape == (10000, 32, 32, 3) and x.dtype == tx.dtype == np.uint8,
        f"{len(x)} training and {len(tx)} test images, {'x'.join(map(str, x.shape[1:]))}, {x.dtype}")
    per, tper = np.bincount(y, minlength=10), np.bincount(ty, minlength=10)
    add("class balance", len(per) == len(tper) == len(CLASSES) and len(set(per)) == len(set(tper)) == 1,
        f"{per.min()}-{per.max()} training and {tper.min()}-{tper.max()} test images per class")
    blank = sum(int((a.reshape(len(a), -1).min(1) == a.reshape(len(a), -1).max(1)).sum()) for a in (x, tx))
    add("no blank images", blank == 0, f"{blank} images with a single colour")
    add("split covers everything once", not train & val and train | val == set(range(len(x)))
        and all(len(v) == len(idx[k]) for k, v in manifest["indices"].items()),
        f"{len(train)} training + {len(val)} validation = {len(x)}")
    vper = np.bincount(y[sorted(val)], minlength=10)
    add("validation is stratified", len(set(vper)) == 1, f"{vper.min()}-{vper.max()} images per class")
    add("calibration only from training", calib and calib <= train and not calib & val,
        f"{len(calib)} images, {len(calib & val)} of them in validation")

    def keys(a: np.ndarray) -> list[bytes]:
        return [i.tobytes() for i in a]
    train_keys, test_keys = keys(x), set(keys(tx))
    val_keys = {train_keys[i] for i in val}
    shared = sum(k in test_keys for k in train_keys)
    shared_val = sum(train_keys[i] in val_keys for i in train)
    add("no identical image in two splits", shared == 0 and shared_val == 0,
        f"{shared} shared with the test set, {shared_val} with validation")
    part = x[sorted(train)].reshape(-1, 3) / np.float32(255)
    mean, std = part.mean(0, dtype=np.float64), part.std(0, dtype=np.float64)
    off = max(np.abs(mean - MEAN).max(), np.abs(std - STD).max())
    add("preprocessing constants", off <= tolerance, f"mean {np.round(mean, 4).tolist()}, std {np.round(std, 4).tolist()}, off by {off:.4f}")
    return rows


# ------------------------------------------------------------------ versions in MLflow

def versions(client: MlflowClient) -> list:
    """Published dataset versions, newest first."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    runs = client.search_runs([experiment.experiment_id], "tags.role = 'dataset' and attributes.status = 'FINISHED'", max_results=1000)
    return sorted(runs, key=lambda r: number(r.data.tags["dataset.version"]), reverse=True)


def number(version: str) -> int:
    m = re.fullmatch(r"[a-z0-9]+-v(\d+)", version)
    if not m:
        raise ValueError(f"Not a dataset version: {version}")
    return int(m[1])


def same_data(run, manifest_sha: str, archive_sha: str) -> bool:
    return run.data.tags["dataset.manifest_sha256"] == manifest_sha and run.data.tags["dataset.archive_sha256"] == archive_sha


def publish(c: dict, root: Path, manifest_path: Path, rows: list[dict]) -> tuple[str, str, bool]:
    """(version, MLflow run, is it new)"""
    client = MlflowClient()
    manifest_sha, archive_sha = sha256(manifest_path), sha256(root / ARCHIVE)
    known = versions(client)
    if same := next((r for r in known if same_data(r, manifest_sha, archive_sha)), None):
        return same.data.tags["dataset.version"], same.info.run_id, False
    version = f"{c['version_prefix']}-v{number(known[0].data.tags['dataset.version']) + 1 if known else 1}"
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads((root / RECEIPT).read_text())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=version, tags={
            "role": "dataset", "dataset.version": version, "dataset.name": c["name"], "dataset.manifest_sha256": manifest_sha,
            "dataset.archive_sha256": archive_sha, "dataset.url": receipt["url"], "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
            "requested_by": os.environ.get("REQUESTED_BY") or "apollo-pipeline",
            "checks": json.dumps([[r["name"], r["ok"], r["detail"]] for r in rows])}) as run:
        mlflow.log_params({k: c[k] for k in ("seed", "val_per_class", "calibration_per_class")})
        mlflow.log_metrics({**{f"images.{k}": v for k, v in manifest["counts"].items()},
                            "checks_passed": sum(r["ok"] for r in rows), "checks_total": len(rows)})
        for path in (root / ARCHIVE, root / RECEIPT):
            mlflow.log_artifact(str(path), FOLDER)
        mlflow.log_text(manifest_path.read_text(), f"{FOLDER}/{MANIFEST}")
        mlflow.log_dict({"checks": rows}, f"{FOLDER}/checks.json")
        return version, run.info.run_id, True


def fetch(version: str, root: Path) -> dict:
    """Put a published version ("latest" or its name) into `root`, checked against its SHA-256, ready for prepare()."""
    found = versions(MlflowClient())
    run = next((r for r in found if version in ("latest", r.data.tags["dataset.version"])), None)
    if run is None:
        raise SystemExit(f"Dataset version {version} is not published: run the data flow first")
    tags, root = run.data.tags, Path(root)
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path=FOLDER, dst_path=str(root / ".download")))
    for name, tag in ((ARCHIVE, "dataset.archive_sha256"), (MANIFEST, "dataset.manifest_sha256")):
        if sha256(folder / name) != tags[tag]:
            raise SystemExit(f"{name} differs from the published {tags['dataset.version']}")
    manifest = json.loads((folder / MANIFEST).read_text())
    for name in (ARCHIVE, RECEIPT, MANIFEST):
        (folder / name).replace(root / name)
    return {"version": tags["dataset.version"], "run_id": run.info.run_id, "manifest": root / MANIFEST,
            "manifest_sha256": tags["dataset.manifest_sha256"], "seed": manifest["seed"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--no-publish", action="store_true", help="only download, split and check")
    args = ap.parse_args()
    c = yaml.safe_load(Path(args.config).read_text())
    say("== 1/4 download")
    say(f"  source: {download(c['sources'], args.data_root)}")
    say("== 2/4 split")
    path, manifest = prepare({**c, "data_root": str(args.data_root)})
    say("  " + ", ".join(f"{k} {v}" for k, v in manifest["counts"].items()))
    say("== 3/4 check")
    rows = check(images_of(args.data_root), json.loads(path.read_text()), c["checks"]["mean_std_tolerance"])
    for r in rows:
        say(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['name']}: {r['detail']}")
    write_json(args.data_root / "checks.json", {"checks": rows})
    if not all(r["ok"] for r in rows):
        raise SystemExit("The data did not pass; nothing was published")
    say("== 4/4 publish")
    if args.no_publish:
        return say("  skipped (--no-publish)")
    version, run_id, new = publish(c, args.data_root, path, rows)
    say(f"  {version}: {'published' if new else 'unchanged, already published'} (MLflow run {run_id})")
    say("----- SUMMARY -----")
    say(f"**{version}** ({'new' if new else 'unchanged'}), {len(rows)}/{len(rows)} checks passed, MLflow run `{run_id}`\n")
    say("| Check | Result |\n| --- | --- |")
    for r in rows:
        say(f"| {r['name']} | {r['detail']} |")
    say("----- END SUMMARY -----")


if __name__ == "__main__":
    main()
