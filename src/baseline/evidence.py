"""Validate the files that bind a checkpoint, its export and its evaluation."""
import hashlib
import json
import math
import re
from pathlib import Path


PUBLISHED_MODEL_ID = "resnet18-baseline-fp32-v1"
PUBLISHED_ONNX_SHA256 = "854ce13226af8a634431e70e87bad2226d09d78e07acb641b6d431288dc0900a"
LEGACY_LAST_SHA256 = "efaa441e440fd2716801980a0ef7654d2941caa053dc1f9a71b46af93009677d"
LEGACY_BEST_SHA256 = "7af55a05e13cd14a12d302bf231f3264861eff01fad87a3f38cb1fdd4cf230fa"
PUBLISHED_METRICS_SHA256 = "7b53d43b2dea2ab103dfc864db10e5dac32f52a7abe93be2f2c4e30053232e47"
PUBLISHED_CONFIG_SHA256 = "a3c02766d3537664946afc464b75fba10485ceee0408945caa7c043cb9fe8a16"
REQUIRED_RUN_FILES = (
    'best.pt', 'last.pt', 'config.yaml', 'dataset_manifest.json', 'environment.json',
    'requirements.lock.txt', 'history.csv', 'test_metrics.json', 'test_predictions.csv',
    'summary.json', 'mlflow_run.json', 'onnx_metrics.json', 'model_metadata.json',
    'calibration.npy', 'inference_examples.npz',
)


def accuracy_within_tolerance(actual, reference, tolerance=.001):
    delta = abs(actual - reference)
    return (math.isfinite(actual) and math.isfinite(reference)
            and (delta <= tolerance or math.isclose(delta, tolerance, rel_tol=0, abs_tol=1e-12)))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require_digest(path, expected, label):
    if sha256(path) != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")


def validate_run(run):
    """Check completed training/export evidence before upload or packaging."""
    run = Path(run)
    for name in REQUIRED_RUN_FILES:
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    summary = read_json(run / "summary.json")
    metadata = read_json(run / "model_metadata.json")
    name = metadata.get('model')
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Model name must be a single valid path component')
    if summary['model'] not in ('resnet18', 'resnet50') or name != f"{summary['model']}_cifar10_fp32":
        raise ValueError('Model name differs from the training architecture')
    for key, fallback in [('environment_file', 'environment.json'), ('requirements_file', 'requirements.lock.txt')]:
        relative = Path(summary.get(key, fallback))
        if relative.is_absolute() or '..' in relative.parts or not (run / relative).resolve().is_relative_to(run.resolve()):
            raise ValueError(f'Invocation evidence must stay inside the run: {key}')
        if not (run / relative).is_file():
            raise FileNotFoundError(run / relative)
    metrics = read_json(run / "onnx_metrics.json")
    manifest = read_json(run / "dataset_manifest.json")
    require_digest(run / "best.pt", summary["checkpoint_sha256"], "Checkpoint")
    if metadata["checkpoint_sha256"] != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint provenance mismatch")
    require_digest(run / "dataset_manifest.json", metadata["dataset_manifest_sha256"], "Dataset manifest")
    require_digest(run / "calibration.npy", metadata["calibration_sha256"], "Calibration")
    metrics_digest = metadata.get('onnx_metrics_sha256')
    if not metrics_digest and metadata['onnx_sha256'] == PUBLISHED_ONNX_SHA256 and summary['checkpoint_sha256'] == LEGACY_BEST_SHA256:
        metrics_digest = PUBLISHED_METRICS_SHA256
    if not metrics_digest:
        raise ValueError('New exports must record onnx_metrics_sha256')
    require_digest(run / 'onnx_metrics.json', metrics_digest, 'ONNX metrics')
    accuracy = float(metrics["test_accuracy"])
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("ONNX accuracy must be a finite fraction in [0,1]")
    if metrics["test_samples"] != manifest["counts"]["test"]:
        raise ValueError("ONNX evaluation sample count differs from the dataset manifest")
    if metrics["pytorch_test_accuracy"] != summary["test_accuracy"]:
        raise ValueError("ONNX reference accuracy differs from the selected checkpoint")
    if not accuracy_within_tolerance(accuracy, summary['test_accuracy']):
        raise ValueError("ONNX accuracy differs from PyTorch by more than 0.1 percentage points")
    return summary, metadata, metrics, manifest


def validate_model_layout(model_dir):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    if model_dir.is_symlink():
        raise ValueError('Triton model directory must not be a symlink')
    if {p.name for p in model_dir.iterdir()} != {'1', 'config.pbtxt', 'metadata.json'}:
        raise ValueError('Expected exactly version 1, config.pbtxt and metadata.json; refusing unrelated Triton files or versions')
    version = model_dir / '1'
    if version.is_symlink() or not version.is_dir() or {p.name for p in version.iterdir()} != {'model.onnx'}:
        raise ValueError('Expected only 1/model.onnx in the Triton version directory')
    for name in ('config.pbtxt', 'metadata.json', '1/model.onnx'):
        path = model_dir / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Expected a regular, non-symlink Triton file: {name}')


def validate_model_dir(model_dir, metadata):
    """A complete Triton model must contain the evaluated ONNX and metadata."""
    model_dir = Path(model_dir)
    validate_model_layout(model_dir)
    if not (model_dir / "config.pbtxt").is_file():
        raise FileNotFoundError(model_dir / "config.pbtxt")
    require_digest(model_dir / "1/model.onnx", metadata["onnx_sha256"], "ONNX")
    config_digest = metadata.get('triton_config_sha256')
    if not config_digest and metadata['onnx_sha256'] == PUBLISHED_ONNX_SHA256:
        config_digest = PUBLISHED_CONFIG_SHA256
    if not config_digest:
        raise ValueError('New exports must record triton_config_sha256')
    require_digest(model_dir / 'config.pbtxt', config_digest, 'Triton config')
    if read_json(model_dir / "metadata.json") != metadata:
        raise ValueError("Triton metadata differs from the evaluated export")


def verify_manifest(root, checksums):
    """Verify extracted files; never resolve a manifest outside its root."""
    root = Path(root).resolve()
    for name, entry in checksums.items():
        relative = Path(name)
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
            raise ValueError(f"Non-portable checksum path: {name}")
        expected = entry["sha256"] if isinstance(entry, dict) else entry
        require_digest(path, expected, "Artifact")
