"""A real optimizer/scheduler restart must match uninterrupted training."""
from pathlib import Path

import pytest
import torch

from src.baseline import train as pipeline
from src.baseline.common import sha256, write_json


def test_epoch_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"synthetic_fixture": True})
    monkeypatch.setattr(pipeline, "prepare", lambda c: (manifest, {"synthetic_fixture": True}))
    monkeypatch.setattr(pipeline, "build_model", lambda _: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 10)))
    x = torch.arange(96, dtype=torch.float32).reshape(8, 3, 2, 2) / 96
    y = torch.arange(8)

    def batches(c, m, split, epoch=0):
        return [(x[:4], y[:4]), (x[4:], y[4:])]

    monkeypatch.setattr(pipeline, "loader", batches)
    c = dict(seed=42, model="resnet18", data_root="unused", output_dir=str(tmp_path / "full"),
             epochs=2, batch_size=4, eval_batch_size=4, workers=0, threads=1, lr=0.1,
             momentum=0.9, weight_decay=0.0005, val_per_class=500, calibration_per_class=100,
             device="cpu", deterministic=True, experiment="resume-contract")
    pipeline.train(c)

    def interrupted(c, m, split, epoch=0):
        if split == "train" and epoch == 1:
            raise RuntimeError("simulated process interruption")
        return batches(c, m, split, epoch)

    resumed = {**c, "output_dir": str(tmp_path / "resumed")}
    monkeypatch.setattr(pipeline, "loader", interrupted)
    with pytest.raises(RuntimeError, match="simulated"):
        pipeline.train(resumed)
    monkeypatch.setattr(pipeline, "loader", batches)
    checkpoint = Path(resumed["output_dir"]) / "last.pt"
    config_path = checkpoint.parent / "config.yaml"
    original_config = config_path.read_bytes()
    with pytest.raises(ValueError, match="Resume config mismatch"):
        pipeline.train({**resumed, "epochs": 3}, str(checkpoint))
    assert config_path.read_bytes() == original_config
    best_path = checkpoint.with_name('best.pt')
    original_best = best_path.read_bytes()
    best_path.write_bytes(b'checkpoint from another training run')
    original_history = checkpoint.with_name('history.csv').read_bytes()
    with pytest.raises(ValueError, match='not bound to this trajectory'):
        pipeline.train(resumed, str(checkpoint))
    assert checkpoint.with_name('history.csv').read_bytes() == original_history
    assert config_path.read_bytes() == original_config
    best_path.write_bytes(original_best)
    pipeline.train(resumed, str(checkpoint))
    full = torch.load(Path(c["output_dir"]) / "last.pt", weights_only=True)
    actual = torch.load(checkpoint, weights_only=True)
    for key, value in full["model"].items():
        torch.testing.assert_close(value, actual["model"][key], rtol=0, atol=0)
    assert actual["epoch"] == full["epoch"] == 2
    assert actual["scheduler"] == full["scheduler"]
    assert actual["manifest_sha256"] == sha256(manifest)
    import json
    summary = json.loads(checkpoint.with_name('summary.json').read_text())
    assert summary['environment_file'] == 'environment_resume_epoch1.json'
    assert summary['requirements_file'] == 'requirements_resume_epoch1.lock.txt'
    tracking = json.loads(checkpoint.with_name('mlflow_run.json').read_text())
    artifacts = {entry.path for entry in pipeline.mlflow.MlflowClient().list_artifacts(tracking['run_id'])}
    assert summary['environment_file'] in artifacts and summary['requirements_file'] in artifacts


def test_history_trim_failure_preserves_original_file(tmp_path, monkeypatch):
    history = tmp_path / 'history.csv'
    history.write_text('epoch,val_accuracy\n1,0.8\n2,0.9\n')
    original = history.read_bytes()
    original_replace = Path.replace

    def fail_commit(self, target):
        if Path(target) == history:
            raise OSError('interruption while committing trimmed history')
        return original_replace(self, target)

    monkeypatch.setattr(Path, 'replace', fail_commit)
    pipeline.recover_history(history, 2)  # Complete history must not be rewritten.
    with pytest.raises(OSError, match='interruption'):
        pipeline.recover_history(history, 1)
    assert history.read_bytes() == original
    monkeypatch.setattr(Path, 'replace', original_replace)
    pipeline.recover_history(history, 1)
    assert history.read_text() == 'epoch,val_accuracy\n1,0.8\n'


def test_resume_recovers_interruption_between_best_and_last_commit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MLFLOW_TRACKING_URI', (tmp_path / 'mlruns').as_uri())
    manifest = tmp_path / 'manifest.json'
    write_json(manifest, {'synthetic_fixture': True})
    monkeypatch.setattr(pipeline, 'prepare', lambda c: (manifest, {}))
    monkeypatch.setattr(pipeline, 'build_model', lambda _: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 10)))
    x, y = torch.zeros(4, 3, 2, 2), torch.zeros(4, dtype=torch.long)
    monkeypatch.setattr(pipeline, 'loader', lambda *args: [(x, y)])
    scores = iter([.5, .6, .7, .7])
    monkeypatch.setattr(pipeline, 'evaluate', lambda *args: ({'top1_accuracy': next(scores), 'loss': .1}, [(0, 0)] * 4))
    c = dict(seed=42, model='resnet18', data_root='unused', output_dir=str(tmp_path / 'run'),
             epochs=2, batch_size=4, eval_batch_size=4, workers=0, threads=1, lr=.1,
             momentum=.9, weight_decay=.0005, val_per_class=500, calibration_per_class=100,
             device='cpu', deterministic=True, experiment='resume-commit-window')
    save = pipeline.atomic_save

    def interrupt_last(state, path):
        if path.name == 'last.pt' and state['epoch'] == 2:
            raise RuntimeError('interrupted after best checkpoint commit')
        return save(state, path)

    monkeypatch.setattr(pipeline, 'atomic_save', interrupt_last)
    with pytest.raises(RuntimeError, match='after best'):
        pipeline.train(c)
    last = Path(c['output_dir']) / 'last.pt'
    old = torch.load(last, weights_only=True)
    assert old['best_checkpoint_sha256'] != sha256(last.with_name('best.pt'))
    monkeypatch.setattr(pipeline, 'atomic_save', save)
    pipeline.train(c, str(last))
    resumed = torch.load(last, weights_only=True)
    assert resumed['epoch'] == 2
    assert resumed['best_checkpoint_sha256'] == sha256(last.with_name('best.pt'))
