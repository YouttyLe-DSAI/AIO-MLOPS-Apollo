"""Build the compressed variants of the baseline and register them in MLflow.

    python -m src.compression.pipeline --config configs/compression.yaml [--only fp16,int8,pruned,distilled]
                                       [--work /work] [--no-register]

Runs on the L4 inside the cluster (infra/compression/). For each variant: build the ONNX, measure Top-1 on the
10,000 test images with ONNX Runtime, build the TensorRT Engine the way a release does, check that it agrees,
log the run to MLflow and register the Model version. A model_version_id that is already registered is skipped,
so a stopped Job can simply be started again; the teacher is reused from MLflow too.

Choices (best epoch, calibration method) are made on the validation set. The test set is only used to report.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from mlflow import MlflowClient

from src.baseline.common import CLASSES, build_model, sha256, write_json
from src.compression import engine, package, precision
from src.compression.data import Cifar10, check_no_leakage
from src.compression.pruning import prune, size_of
from src.compression.training import accuracy, fit

VARIANTS = ("fp16", "int8", "pruned", "distilled")
EXPERIMENT = {"fp16": "fp16", "int8": "ptq-int8", "pruned": "pruning", "distilled": "distillation"}
SMOKE_PP = 0.5  # the release's smoke test refuses more than this between offline and Triton


def say(text: str) -> None:
    print(text, flush=True)


def per_class(pred: np.ndarray, labels: np.ndarray) -> dict:
    return {name: float((pred[labels == i] == i).mean()) for i, name in enumerate(CLASSES)}


def history_csv(history: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    return out.getvalue()


class Pipeline:
    def __init__(self, c: dict, work: Path, register: bool):
        self.c, self.work, self.register = c, work, register
        self.client = MlflowClient()
        self.git = os.environ.get("GIT_COMMIT", "unknown")
        work.mkdir(parents=True, exist_ok=True)
        base = work / "baseline"
        run = c["baseline"]["training_run"]
        self.checkpoint = Path(mlflow.artifacts.download_artifacts(run_id=run, artifact_path="baseline/best.pt", dst_path=str(base)))
        manifest = Path(mlflow.artifacts.download_artifacts(run_id=run, artifact_path="baseline/dataset_manifest.json", dst_path=str(base)))
        version = self.registered(c["baseline"]["model_version_id"])
        if version is None:
            raise SystemExit(f"{c['baseline']['model_version_id']} is not registered")
        self.baseline_tags = version.tags
        self.onnx = Path(mlflow.artifacts.download_artifacts(artifact_uri=version.source, dst_path=str(base / "registered")))
        self.onnx = next(self.onnx.rglob("model.onnx"))
        for path, tag in ((self.onnx, "source.onnx_sha256"), (self.checkpoint, "source.checkpoint_sha256"),
                          (manifest, "dataset.manifest_sha256")):
            if sha256(path) != version.tags[tag]:
                raise SystemExit(f"{path.name} differs from the registered baseline ({tag})")
        self.data = Cifar10(c, manifest)
        self.manifest, self.manifest_sha = self.data.manifest, sha256(manifest)
        self.test_x, self.test_y = self.data.arrays("test")

    def registered(self, model_version_id: str):
        found = self.client.search_model_versions(f"name='{self.c['registered_model']}'")
        return next((v for v in found if v.tags.get("model_version_id") == model_version_id), None)

    def baseline_model(self):
        model = build_model("resnet18")
        model.load_state_dict(torch.load(self.checkpoint, map_location="cpu", weights_only=True)["model"])
        return model.eval()

    # ---- variants: each returns (onnx path, variant, precision, compression facts, evidence files)
    def fp16(self, run):
        out = self.work / "fp16.onnx"
        precision.to_fp16(self.onnx, out)
        return out, "baseline", "FP16", {"method": "FP16 weights and operations, FP32 input and output"}, {}

    def int8(self, run):
        c = self.c["int8"]
        facts = check_no_leakage(self.manifest)
        calibration, _ = self.data.arrays("calibration")
        val_x, val_y = self.data.arrays("validation")
        scores = {}
        for method in c["methods"]:
            path = self.work / f"int8-{method}.onnx"
            precision.to_int8(self.onnx, path, calibration, method)
            scores[method] = float((precision.onnx_predictions(path, val_x) == val_y).mean())
            mlflow.log_metric(f"val_accuracy.{method}", scores[method])
            say(f"  int8 {method}: validation {scores[method]:.4f}")
        best = max(scores, key=scores.get)
        facts.update(method=best, chosen_on="validation set", validation_accuracy=scores,
                     indices=self.manifest["indices"]["calibration"], manifest_sha256=self.manifest_sha)
        compression = {"method": "post-training quantization, QDQ, symmetric, weights per channel",
                       "calibration_method": best, "calibration_images": facts["images"]}
        return self.work / f"int8-{best}.onnx", "baseline", "INT8", compression, {"calibration.json": facts}

    def trained(self, name: str, model, stage: dict, teacher=None):
        def on_epoch(row):
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
            if row["epoch"] % 5 == 0 or row["epoch"] == 1:
                say(f"  {name} epoch {row['epoch']}/{stage['epochs']}: val {row['val_accuracy']:.4f} ({row['epoch_seconds']:.1f} s)")
        mlflow.log_params({k: v for k, v in stage.items()})
        summary, history = fit(model, self.data, self.c, stage, teacher=teacher, on_epoch=on_epoch)
        mlflow.log_metrics({"best_val_accuracy": summary["best_val_accuracy"], "best_epoch": summary["best_epoch"]})
        return summary, history

    def pruned(self, run):
        c = self.c["pruned"]
        model = self.baseline_model().to(self.data.device)
        evidence = prune(model, c["ratio"], c["round_to"])
        evidence["val_accuracy_before_finetuning"] = accuracy(model, self.data, "validation", self.c["eval_batch_size"])
        say(f"  pruned: params {evidence['before']['params']:,} -> {evidence['after']['params']:,}, "
            f"MACs {evidence['before']['macs']:,} -> {evidence['after']['macs']:,}")
        summary, history = self.trained("pruned", model, c)
        out = self.save("pruned", model)
        facts = {"method": "structured channel pruning, then fine-tuning", "ratio": c["ratio"], **self.sizes(model)}
        return out, "pruned", "FP32", facts, {"pruning.json": evidence, "history.csv": history_csv(history), "training.json": summary}

    def teacher(self):
        c = self.c["teacher"]
        experiment = mlflow.get_experiment_by_name(EXPERIMENT["distilled"])
        key = json.dumps({**c, "seed": self.c["seed"], "batch_size": self.c["batch_size"], "manifest": self.manifest_sha}, sort_keys=True)
        model = build_model(c["arch"])
        found = self.client.search_runs([experiment.experiment_id], "tags.role = 'teacher' and attributes.status = 'FINISHED'")
        for r in found:
            if r.data.tags.get("teacher_key") == key:
                path = mlflow.artifacts.download_artifacts(run_id=r.info.run_id, artifact_path="teacher.pt", dst_path=str(self.work))
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                say(f"  teacher: reused from MLflow run {r.info.run_id}")
                return model, r.info.run_id, r.data.metrics
        with mlflow.start_run(run_name=f"teacher-{c['arch']}", nested=True,
                              tags={"role": "teacher", "teacher_key": key, "git_commit": self.git}) as run:
            self.trained("teacher", model, c)
            metrics = {"best_val_accuracy": accuracy(model, self.data, "validation", self.c["eval_batch_size"]),
                       "test_accuracy": accuracy(model, self.data, "test", self.c["eval_batch_size"])}
            mlflow.log_metrics(metrics)
            torch.save(model.state_dict(), self.work / "teacher.pt")
            mlflow.log_artifact(str(self.work / "teacher.pt"))
            say(f"  teacher: test {metrics['test_accuracy']:.4f}")
            return model, run.info.run_id, metrics

    def distilled(self, run):
        c = self.c["distilled"]
        teacher, teacher_run, metrics = self.teacher()
        model = build_model(c["arch"])
        summary, history = self.trained("distilled", model, c, teacher=teacher)
        out = self.save("distilled", model)
        facts = {"method": "knowledge distillation from a ResNet-50 teacher", "teacher": self.c["teacher"]["arch"],
                 "teacher_run": teacher_run, "teacher_top1": round(metrics["test_accuracy"], 4),
                 "temperature": c["temperature"], "alpha": c["alpha"], **self.sizes(model)}
        return out, "distilled", "FP32", facts, {"history.csv": history_csv(history), "training.json": summary}

    def sizes(self, model) -> dict:
        now, before = size_of(model), size_of(self.baseline_model())
        return {"params": now["params"], "baseline_params": before["params"], "macs": now["macs"], "baseline_macs": before["macs"]}

    def save(self, name: str, model) -> Path:
        """Whole module, not only weights: a pruned network no longer has the standard ResNet-18 shapes."""
        model = model.to("cpu").eval()
        torch.save(model, self.work / f"{name}.pt")
        mlflow.log_artifact(str(self.work / f"{name}.pt"))
        out = self.work / f"{name}.onnx"
        package.export_onnx(model, out)
        mlflow.log_metric("onnx_max_abs_error", package.check_parity(model, out))
        return out

    def run(self, name: str) -> dict | None:
        c = self.c[name]
        mvid = c["model_version_id"]
        if self.register and (v := self.registered(mvid)):
            say(f"== {name}: {mvid} is already registered (version {v.version}), skipped")
            return None
        say(f"== {name}: {mvid}")
        mlflow.set_experiment(EXPERIMENT[name])
        with mlflow.start_run(run_name=mvid, tags={"git_commit": self.git, "model_version_id": mvid}) as run:
            mlflow.log_params({"seed": self.c["seed"], "baseline": self.c["baseline"]["model_version_id"],
                               "training_precision": self.c["precision"] if name in ("pruned", "distilled") else "none"})
            onnx, variant, prec, facts, evidence = getattr(self, name)(run)
            pred = precision.onnx_predictions(onnx, self.test_x)
            top1 = float((pred == self.test_y).mean())
            plan = self.work / f"{name}.plan"
            engine.build({"input": {"name": "input", "shape": [-1, 3, 32, 32]}, "target_precision": prec}, onnx, plan)
            trt = engine.predictions(plan, self.test_x)
            result = {"model_version_id": mvid, "precision": prec, "top1_onnx": top1,
                      "top1_tensorrt": float((trt == self.test_y).mean()), "agreement": float((trt == pred).mean()),
                      "baseline_top1": float(self.baseline_tags["offline_top1_accuracy"]), "per_class": per_class(pred, self.test_y),
                      "onnx_bytes": onnx.stat().st_size, "engine_bytes": plan.stat().st_size, "gpu": torch.cuda.get_device_name()}
            say(f"  top-1 ONNX {top1:.4f}, TensorRT {result['top1_tensorrt']:.4f}, agreement {result['agreement']:.4f}")
            if abs(top1 - result["top1_tensorrt"]) * 100 > SMOKE_PP:
                raise RuntimeError(f"{mvid}: TensorRT and ONNX Top-1 differ by more than {SMOKE_PP} points; not registered")
            mlflow.log_metrics({"offline_top1_accuracy": top1, "tensorrt_top1_accuracy": result["top1_tensorrt"],
                                "tensorrt_agreement": result["agreement"], "onnx_mib": result["onnx_bytes"] / 2 ** 20,
                                **{f"top1.{k}": v for k, v in result["per_class"].items()}})
            facts = {**facts, "onnx_mib": round(result["onnx_bytes"] / 2 ** 20, 2),
                     "tensorrt_top1": round(result["top1_tensorrt"], 4)}
            folder = package.write_folder(
                self.work / "model-versions" / mvid, onnx, model_version_id=mvid, variant=variant, precision=prec, accuracy=top1,
                manifest=self.manifest, manifest_sha256=self.manifest_sha, compression=facts,
                source={"created_by": os.environ.get("REQUESTED_BY") or "apollo-pipeline", "training_run": run.info.run_id,
                        "baseline": self.c["baseline"]["model_version_id"], "git_commit": self.git},
                evidence={**evidence, "evaluation.json": result})
            mlflow.log_artifacts(str(folder), "model-version")
        if self.register:
            root = Path(__file__).resolve().parents[2]
            subprocess.run([sys.executable, str(root / "scripts/register_model_version.py"), str(folder),
                            "--name", self.c["registered_model"]], check=True)
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/compression.yaml")
    ap.add_argument("--only", default=",".join(VARIANTS), help="comma-separated subset of: " + ", ".join(VARIANTS))
    ap.add_argument("--work", type=Path, default=Path("/work/compression"))
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()
    names = [n for n in VARIANTS if n in {x.strip() for x in args.only.split(",")}]
    if not names:
        raise SystemExit(f"--only must name some of {VARIANTS}")
    pipeline = Pipeline(yaml.safe_load(Path(args.config).read_text()), args.work, not args.no_register)
    results = [r for r in (pipeline.run(n) for n in names) if r]
    write_json(args.work / "results.json", results)
    say("----- SUMMARY -----")
    say("| Model version | Precision | Top-1 ONNX | Top-1 TensorRT | Baseline |\n| --- | --- | --- | --- | --- |")
    for r in results:
        say(f"| {r['model_version_id']} | {r['precision']} | {r['top1_onnx']:.4f} | {r['top1_tensorrt']:.4f} | {r['baseline_top1']:.4f} |")
    say("----- END SUMMARY -----")


if __name__ == "__main__":
    main()
