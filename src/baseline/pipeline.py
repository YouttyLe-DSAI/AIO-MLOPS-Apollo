"""Training flow: dataset version -> train -> ONNX -> quality gate -> Model version in MLflow.

    python -m src.baseline.pipeline --config configs/baseline.l4.yaml --mode trial|full [--seed 42]
                                    [--dataset latest] [--work /work]

Runs on the L4 inside the cluster (infra/training/). `trial` trains 3 epochs to prove that everything works and
never registers. `full` trains all epochs and registers the model only when it passes the gate of configs/training.yaml.
The best epoch is chosen on the validation set; the test set is only used to report and for the gate.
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
import yaml
from mlflow import MlflowClient

from src.baseline.common import config, sha256
from src.baseline.export import export
from src.baseline.prepare_handoff import prepare as package
from src.baseline.train import train
from src.dataset.pipeline import fetch

ROOT = Path(__file__).resolve().parents[2]


def say(text: str) -> None:
    print(text, flush=True)


def gate(top1: float, reference: float, rule: dict) -> list[tuple[str, bool, str]]:
    """(check, passed, detail): is the new model good enough to be registered?"""
    floor = reference - rule["max_drop_pp"] / 100
    return [("minimum Top-1", top1 >= rule["min_top1"], f"{top1:.2%}, needs {rule['min_top1']:.2%}"),
            ("against the baseline in use", top1 >= floor - 1e-9,
             f"{(top1 - reference) * 100:+.2f} points, at most -{rule['max_drop_pp']} allowed")]


def next_id(prefix: str, existing: list[str]) -> str:
    """resnet18-baseline-fp32-v1 exists -> resnet18-baseline-fp32-v2. An ID is an image tag: never used twice."""
    used = [int(m[1]) for x in existing if (m := re.fullmatch(re.escape(prefix) + r"-v(\d+)", x))]
    return f"{prefix}-v{max(used, default=0) + 1}"


def registered(model: str) -> list:
    return list(MlflowClient().search_model_versions(f"name='{model}'"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/baseline.l4.yaml")
    ap.add_argument("--rules", default="configs/training.yaml")
    ap.add_argument("--mode", choices=["trial", "full"], default="trial")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dataset", default="latest", help="dataset version, e.g. cifar10-v1")
    ap.add_argument("--work", type=Path, default=Path("/work/training"))
    args = ap.parse_args()
    rules = yaml.safe_load(Path(args.rules).read_text())
    c = config(args.config)
    c.update(output_dir=str(args.work / "run"), data_root=str(args.work / "data"))
    if args.mode == "trial":
        c["epochs"] = rules["trial_epochs"]
    if args.seed is not None:
        c["seed"] = args.seed

    say("== 1/5 data")
    data = fetch(args.dataset, Path(c["data_root"]))
    say(f"  {data['version']} (MLflow run {data['run_id']}), checksums match")
    c["split_seed"] = data["seed"]
    versions = registered(rules["registered_model"])
    current = next((v for v in versions if v.tags.get("model_version_id") == rules["reference"]), None)
    if current is None and args.mode == "full":  # before paying for the GPU, not after
        raise SystemExit(f"{rules['reference']} is not registered: there is nothing to compare a new baseline with")

    say(f"== 2/5 train {c['model']}, {c['epochs']} epochs, seed {c['seed']}")
    by, commit = os.environ.get("REQUESTED_BY") or "apollo-pipeline", os.environ.get("GIT_COMMIT", "unknown")
    tags = {"role": "training", "mode": args.mode, "dataset.version": data["version"], "dataset.run": data["run_id"],
            "git_commit": commit, "requested_by": by, "epochs_total": str(c["epochs"])}
    summary = train(c, tags=tags, artifact_path="baseline")
    out, run_id = Path(c["output_dir"]), summary["mlflow_run_id"]
    if sha256(out / "dataset_manifest.json") != data["manifest_sha256"]:
        raise SystemExit("The split used for training differs from the published dataset version")
    say(f"  best epoch {summary['best_epoch']}, validation {summary['best_val_accuracy']:.4f}, test {summary['test_accuracy']:.4f}")

    say("== 3/5 export to ONNX and compare with PyTorch on the 10,000 test images")
    repository = args.work / "triton_models"
    export(out / "best.pt", repository)
    onnx = repository / f"{c['model']}_cifar10_fp32/1/model.onnx"
    top1 = json.loads((out / "onnx_metrics.json").read_text())["test_accuracy"]
    client = MlflowClient()
    for name in ("onnx_metrics.json", "model_metadata.json", "calibration.npy", "inference_examples.npz"):
        client.log_artifact(run_id, str(out / name), "baseline")
    client.log_metric(run_id, "onnx_test_accuracy", top1)

    say("== 4/5 quality gate")
    rows = []
    if args.mode == "trial":
        say(f"  not applied: {c['epochs']} epochs only prove that the flow works")
    else:
        rows = gate(top1, float(current.tags["offline_top1_accuracy"]), rules["gate"])
    for name, ok, detail in rows:
        say(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}")
    passed = all(ok for _, ok, _ in rows)

    say("== 5/5 register")
    mvid, result = "", "trial"
    if args.mode == "trial":
        say("  skipped: a trial is never registered")
    elif not passed:
        result = "rejected"
        say("  refused by the gate; the run stays in MLflow")
    else:
        mvid, result = next_id(rules["id_prefix"], [v.tags.get("model_version_id", "") for v in versions]), "registered"
        folder = args.work / "model-versions" / mvid
        package(out, onnx, folder, run_id, mvid, created_by=by,
                extra={"dataset": {"version": data["version"], "run": data["run_id"]},
                       "source": {"git_commit": commit, "training_seed": c["seed"], "epochs": c["epochs"]}})
        subprocess.run([sys.executable, str(ROOT / "scripts/register_model_version.py"), str(folder),
                        "--name", rules["registered_model"]], check=True)
    client.set_tag(run_id, "result", result)
    if rows:
        client.set_tag(run_id, "gate", json.dumps([list(r) for r in rows]))
    if mvid:
        client.set_tag(run_id, "model_version_id", mvid)

    say("----- SUMMARY -----")
    say(f"**{mvid or f'{args.mode}: not registered'}**\n\n| | |\n| --- | --- |\n| Data | {data['version']} |\n"
        f"| Epochs | {c['epochs']}, best {summary['best_epoch']} |\n| Top-1 on test (ONNX) | {top1:.2%} |")
    for name, ok, detail in rows:
        say(f"| Gate: {name} | {'passed' if ok else 'not passed'}: {detail} |")
    say(f"| Training time | {summary['training_seconds_this_invocation'] / 60:.1f} min |\n| MLflow run | `{run_id}` |")
    say("----- END SUMMARY -----")
    if result == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", (Path.cwd() / "mlruns").as_uri()))
    main()
