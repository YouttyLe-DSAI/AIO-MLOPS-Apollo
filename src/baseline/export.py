"""Validate an export in staging before publishing a Triton model directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch

from .common import build_model, loader, sha256, write_json, CLASSES, MEAN, STD
from .evidence import accuracy_within_tolerance, validate_model_layout


def publish_export(staged, destination, evidence, out):
    """Commit prestaged model/evidence files and roll back both on failure."""
    if destination.exists():
        validate_model_layout(destination)
    backup = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}.backup")
    previous_evidence = evidence.parent / 'previous'
    previous_evidence.mkdir()
    sources = sorted(evidence.iterdir())
    for source in sources:
        target = out / source.name
        if target.exists() and (not target.is_file() or target.is_symlink()):
            raise ValueError(f'Refusing to replace an unrecognized evidence path: {target}')
    had_previous = destination.exists()
    saved, committed = [], []
    published = False
    try:
        for source in sources:
            target = out / source.name
            if target.exists():
                target.replace(previous_evidence / source.name)
                saved.append(source.name)
        if had_previous:
            destination.replace(backup)
        staged.replace(destination)
        published = True
        for source in sources:
            source.replace(out / source.name)
            committed.append(source.name)
    except BaseException:
        for name in committed:
            (out / name).unlink(missing_ok=True)
        for name in saved:
            (previous_evidence / name).replace(out / name)
        if published:
            shutil.rmtree(destination)
        if backup.exists():
            backup.replace(destination)
        raise
    if had_previous:
        shutil.rmtree(backup)


def export(checkpoint, repository, *, log_mlflow=False, tracking_uri=None, run_id=None, data_root=None):
    checkpoint = Path(checkpoint).resolve()
    out = checkpoint.parent
    summary = json.loads((out / "summary.json").read_text())
    if sha256(checkpoint) != summary["checkpoint_sha256"]:
        raise ValueError("Export requires the checkpoint selected in summary.json (normally best.pt)")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["epoch"] != summary["best_epoch"]:
        raise ValueError("Selected checkpoint epoch differs from summary.json")
    manifest = json.loads((out / "dataset_manifest.json").read_text())
    if sha256(out / "dataset_manifest.json") != state["manifest_sha256"]:
        raise ValueError("Checkpoint and dataset manifest mismatch")
    pytorch_accuracy = json.loads((out / "test_metrics.json").read_text())["top1_accuracy"]
    if pytorch_accuracy != summary["test_accuracy"]:
        raise ValueError("PyTorch test metrics differ from the selected checkpoint summary")
    if (tracking_uri or run_id) and not log_mlflow:
        raise ValueError("--tracking-uri/--run-id require --log-mlflow")
    c = {**state["config"]}
    if data_root is not None:
        c["data_root"] = str(data_root)
    torch.set_num_threads(c["threads"])
    model = build_model(c["model"]).eval()
    model.load_state_dict(state["model"])
    name = f"{c['model']}_cifar10_fp32"
    repository = Path(repository)
    if (repository / name).exists():
        validate_model_layout(repository / name)
    repository.mkdir(parents=True, exist_ok=True)
    # Published files remain untouched until every quality gate passes.
    with (tempfile.TemporaryDirectory(prefix=f".{name}-", dir=repository) as temporary,
          tempfile.TemporaryDirectory(prefix='.export-evidence-', dir=out) as evidence_temporary):
        stage = Path(temporary)
        staged_model = stage / name
        target = staged_model / "1/model.onnx"
        target.parent.mkdir(parents=True)
        evidence = Path(evidence_temporary) / 'new'
        evidence.mkdir()
        torch.onnx.export(model, torch.zeros(1, 3, 32, 32), str(target), opset_version=17,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        onnx.checker.check_model(onnx.load(target))
        (staged_model / "config.pbtxt").write_text(f'''name: "{name}"
platform: "onnxruntime_onnx"
version_policy {{ specific {{ versions: [ 1 ] }} }}
max_batch_size: 128
input [ {{ name: "input" data_type: TYPE_FP32 dims: [ 3, 32, 32 ] }} ]
output [ {{ name: "logits" data_type: TYPE_FP32 dims: [ 10 ] }} ]
instance_group [ {{ kind: KIND_GPU count: 1 }} ]
dynamic_batching {{ preferred_batch_size: [ 8, 32, 128 ] max_queue_delay_microseconds: 1000 }}
''')
        options = ort.SessionOptions()
        options.intra_op_num_threads = c["threads"]
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])
        errors, agreements = [], []
        rng = np.random.default_rng(42)
        for n in (1, 8, 31):
            x = rng.standard_normal((n, 3, 32, 32)).astype(np.float32)
            with torch.inference_mode():
                reference = model(torch.from_numpy(x)).numpy()
            actual = session.run(["logits"], {"input": x})[0]
            np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
            errors.append(float(np.max(np.abs(reference - actual))))
            agreements.append(float(np.mean(reference.argmax(1) == actual.argmax(1))))
        cpu_config = {**c, "device": "cpu"}
        correct, samples = 0, 0
        confusion = np.zeros((10, 10), dtype=np.int64)
        for x, y in loader(cpu_config, manifest, "test"):
            pred = session.run(["logits"], {"input": x.numpy()})[0].argmax(1)
            labels = y.numpy()
            correct += int((pred == labels).sum())
            samples += len(y)
            confusion += np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
        if samples != manifest["counts"]["test"]:
            raise ValueError("Export must evaluate the complete manifest test set")
        metrics = {"test_accuracy": correct / samples, "test_samples": samples,
                   "correct_predictions": correct,
                   "pytorch_test_accuracy": pytorch_accuracy,
                   "absolute_accuracy_delta": abs(correct / samples - pytorch_accuracy),
                   "parity_batches": [1, 8, 31], "max_absolute_logit_error": max(errors),
                   "prediction_agreement_on_parity_batches": agreements, "confusion_matrix": confusion.tolist(),
                   "runtime": ort.__version__, "provider": "CPUExecutionProvider"}
        if not accuracy_within_tolerance(metrics['test_accuracy'], pytorch_accuracy):
            raise RuntimeError(f"ONNX test accuracy differs by more than 0.1 percentage points: {metrics}")
        write_json(evidence / "onnx_metrics.json", metrics)
        calibration = np.concatenate([x.numpy() for x, _ in loader(cpu_config, manifest, "calibration")])
        np.save(evidence / "calibration.npy", calibration)
        x, y = next(iter(loader(cpu_config, manifest, "test")))
        np.savez(evidence / "inference_examples.npz", input=x[:8].numpy(), labels=y[:8].numpy())
        metadata = {"model": name, "version": 1, "format": "ONNX", "precision": "FP32", "opset": 17,
                    "input": manifest["input"], "input_name": "input", "output_name": "logits",
                    "output": "10 raw class logits (no softmax)", "class_order": CLASSES, "mean": MEAN, "std": STD,
                    "checkpoint_sha256": sha256(checkpoint), "onnx_sha256": sha256(target),
                    "onnx_bytes": target.stat().st_size, "best_epoch": state["epoch"],
                    "onnx_metrics_sha256": sha256(evidence / "onnx_metrics.json"),
                    "triton_config_sha256": sha256(staged_model / 'config.pbtxt'),
                    "calibration_sha256": sha256(evidence / "calibration.npy"),
                    "calibration_samples": len(calibration), "calibration_source": "training subset only",
                    "dataset_manifest_sha256": state["manifest_sha256"],
                    "triton_validation": "config prepared; live Triton server not tested by this export"}
        write_json(evidence / "model_metadata.json", metadata)
        write_json(staged_model / "metadata.json", metadata)
        publish_export(staged_model, repository / name, evidence, out)
    if log_mlflow:
        original = json.loads((out / "mlflow_run.json").read_text())
        mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or original["tracking_uri"])
        with mlflow.start_run(run_id=run_id or original["run_id"]):
            mlflow.set_tag("source_training_run_id", original["run_id"])
            mlflow.log_metric("onnx_test_accuracy", metrics["test_accuracy"])
            for filename in ["onnx_metrics.json", "model_metadata.json", "calibration.npy", "inference_examples.npz"]:
                mlflow.log_artifact(str(out / filename))
            mlflow.log_artifacts(str(repository / name), artifact_path="triton_model")
    print(json.dumps({"onnx": str(repository / name / "1/model.onnx"), **metrics}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Selected checkpoint from a trusted source")
    parser.add_argument("--repository", default="triton_models")
    parser.add_argument("--data-root", help="Override the dataset location after moving a run")
    parser.add_argument("--log-mlflow", action="store_true", help="Log export artifacts explicitly; default is local only")
    parser.add_argument("--tracking-uri", help="Logging destination, overriding the original store")
    parser.add_argument("--run-id", help="Destination run, overriding the original training run")
    args = parser.parse_args()
    export(args.checkpoint, args.repository, log_mlflow=args.log_mlflow,
           tracking_uri=args.tracking_uri, run_id=args.run_id, data_root=args.data_root)
