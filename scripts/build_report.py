"""Create the baseline evidence report from a completed training/export run."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="artifacts/resnet18_cifar10_seed42")
    p.add_argument("--output", type=Path, default=Path("results/baseline"))
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    run = Path(a.run)
    result = a.output
    report_path = a.report or (Path('docs/baseline-report.md') if result == Path('results/baseline') else result / 'baseline-report.md')
    result.mkdir(parents=True, exist_ok=True)
    Path("docs").mkdir(exist_ok=True)
    read = lambda f: json.loads((run / f).read_text())
    summary, test, onnx = (read(f) for f in ("summary.json", "test_metrics.json", "onnx_metrics.json"))
    if a.report is None and report_path.exists() and summary['checkpoint_sha256'] not in report_path.read_text():
        raise FileExistsError('Report belongs to another run; choose an explicit --report')
    if (result / "summary.json").exists() and json.loads((result / "summary.json").read_text())["checkpoint_sha256"] != summary["checkpoint_sha256"]:
        raise FileExistsError("Output belongs to another run; choose a new --output and --report")
    environment, metadata, manifest = (read(f) for f in (summary.get('environment_file', 'environment.json'), "model_metadata.json", "dataset_manifest.json"))
    original_environment = read('environment.json')
    c = yaml.safe_load((run / "config.yaml").read_text())
    with (run / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    if len(history) != c["epochs"] or [int(r["epoch"]) for r in history] != list(range(1, c["epochs"] + 1)):
        raise ValueError("History must contain every completed epoch exactly once")
    assert summary["best_epoch"] == int(max(history, key=lambda r: float(r["val_accuracy"]))["epoch"])
    assert test["samples"] == onnx["test_samples"] == 10000
    epochs = [int(r["epoch"]) for r in history]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for field, label, color in [("train_accuracy", "Training", "#1d4ed8"), ("val_accuracy", "Validation", "#d97706")]:
        axes[0].plot(epochs, [100 * float(r[field]) for r in history], label=label, color=color)
    axes[0].axvline(summary["best_epoch"], color="#64748b", ls="--", lw=1, label="Selected epoch")
    axes[0].set(xlabel="Epoch", ylabel="Top-1 accuracy (%)", title=f"CIFAR-10 · {c['model']} · seed {c['seed']}")
    axes[0].legend(frameon=False)
    for field, label, color in [("train_loss", "Training", "#1d4ed8"), ("val_loss", "Validation", "#d97706")]:
        axes[1].plot(epochs, [float(r[field]) for r in history], label=label, color=color)
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss during training")
    axes[1].legend(frameon=False)
    fig.savefig(result / "training-curves.png", dpi=180)
    plt.close(fig)
    cm = np.asarray(test["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "#0f172a")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=manifest["class_order"],
           yticklabels=manifest["class_order"], xlabel="Predicted class", ylabel="True class", title=f"Official CIFAR-10 test set · {test['samples']:,} images")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(im, ax=ax, label="Images")
    fig.savefig(result / "confusion-matrix.png", dpi=180)
    plt.close(fig)
    for name in ("summary.json", "config.yaml", "environment.json", "requirements.lock.txt", "history.csv", "test_metrics.json", "test_predictions.csv", "onnx_metrics.json", "model_metadata.json", "dataset_manifest.json", "mlflow_run.json"):
        shutil.copy2(run / name, result / name)
    managed_optional = ('download_provenance*.json', 'environment_resume_epoch*.json', 'requirements_resume_epoch*.lock.txt',
                        'nvidia-smi.csv', 'training_source.zip', 'train.log', 'export.log', 'tests.log')
    for pattern in managed_optional:
        for stale in result.glob(pattern):
            if stale.is_file() and not (run / stale.name).is_file():
                stale.unlink()
    for source in [*run.glob('environment_resume_epoch*.json'), *run.glob('requirements_resume_epoch*.lock.txt'), *run.glob('download_provenance*.json')]:
        shutil.copy2(source, result / source.name)
    provenance = run / "download_provenance.json"
    if provenance.exists():
        shutil.copy2(provenance, result / "download_provenance.json")
    for filename in ("train.log", "export.log", "tests.log"):
        if (run / filename).exists():
            shutil.copy2(run / filename, result / filename)
    snapshot = run / "training_source.zip"
    if snapshot.exists():
        shutil.copy2(snapshot, result / "training_source.zip")
    captured_gpu = run / "nvidia-smi.csv"
    if captured_gpu.exists():
        shutil.copy2(captured_gpu, result / captured_gpu.name)
    else:
        (result / "nvidia-smi.csv").unlink(missing_ok=True)
    counts = manifest["counts"]
    report = f'''# Baseline training — {c['model']} / {manifest['dataset']}

Báo cáo được tạo từ thư mục run `{run}`. Phần cứng invocation cuối: **{environment.get('gpu') or 'CPU'}**; precision **{environment.get('precision', 'not recorded')}**. Phần cứng khởi đầu run: **{original_environment.get('gpu') or 'CPU'}**. Timing/peak memory bên dưới thuộc invocation trong `{summary.get('environment_file', 'environment.json')}`, bắt đầu sau epoch {summary.get('invocation_start_epoch', 0)}. GPU của máy tạo báo cáo không được dùng làm bằng chứng training.

| Chỉ số | Kết quả |
|---|---:|
| Validation top-1 tốt nhất | {summary['best_val_accuracy'] * 100:.2f}% |
| Epoch được chọn | {summary['best_epoch']} |
| PyTorch test top-1 | {summary['test_accuracy'] * 100:.2f}% |
| ONNX test top-1 | {onnx['test_accuracy'] * 100:.2f}% |
| Test samples | {test['samples']:,} |
| Parameters | {summary['parameters']:,} |
| ONNX size | {metadata['onnx_bytes'] / 1024 ** 2:.2f} MiB |
| Training + evaluation, invocation này | {summary['training_seconds_this_invocation'] / 60:.2f} phút |
| Peak PyTorch allocated VRAM | {summary['peak_cuda_memory_bytes'] / 1024 ** 3:.2f} GiB |

Thời gian không gồm cài môi trường, tải dữ liệu hoặc export. VRAM là bộ nhớ PyTorch cấp phát; không phải số đo serving.

## Data và cấu hình

- Train / validation / test: {counts['train']:,} / {counts['validation']:,} / {counts['test']:,}. Calibration: {counts['calibration']:,}, policy: {manifest.get('calibration_policy', 'not recorded')}.
- Seed {c['seed']}; model `{c['model']}`; batch {c['batch_size']}; epochs {c['epochs']}; SGD lr {c['lr']}, momentum {c['momentum']}, weight decay {c['weight_decay']}.
- Input: `{metadata['input']}`. Mean `{metadata['mean']}`, std `{metadata['std']}`. Class order: `{metadata['class_order']}`.
- Archive MD5: `{manifest.get('archive_md5', 'not recorded')}`. Nguồn tải chỉ được xác nhận khi có `download_provenance.json` bên trong run; không suy ra từ máy đang tạo report.

## Kiểm chứng và provenance

- ONNX parity batches: `{onnx['parity_batches']}`, max absolute logit error `{onnx['max_absolute_logit_error']}`. Accuracy delta: {onnx['absolute_accuracy_delta'] * 100:.4f} điểm phần trăm.
- Training run gốc: `{summary['mlflow_run_id']}`. Tracking URI được giữ trong `mlflow_run.json` của run.
- Checkpoint SHA-256: `{summary['checkpoint_sha256']}`.
- ONNX SHA-256: `{metadata['onnx_sha256']}`.
- Dataset manifest SHA-256: `{metadata['dataset_manifest_sha256']}`.
- Python {environment['python']}; torch {environment['torch']}; torchvision {environment['torchvision']}; CUDA {environment.get('cuda')}; cuDNN {environment.get('cudnn')}.

Số lượng unit tests và kết quả kiểm tra dependency không được suy ra từ metrics của training. Xem log kiểm tra đi kèm run nếu có và CI của commit cần bàn giao. Báo cáo này không tự xác nhận trạng thái Release/Benchmark; kết quả serving được lưu riêng trong `results/apollo-benchmark/`.

## Hình kết quả

Biểu đồ training và confusion matrix được ghi trong `{result}`. Config, manifest, lịch sử và metrics gốc được sao chép vào cùng thư mục để truy vết. Snapshot GPU chỉ được sao chép từ run khi có; không gọi `nvidia-smi` trên máy tạo report.
'''
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    print(f"Created {report_path} and {result}/")
