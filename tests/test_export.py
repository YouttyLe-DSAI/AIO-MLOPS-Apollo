"""Exercise a real tiny ONNX export, including late validation failure."""
import json
from pathlib import Path

import pytest
import torch

from src.baseline import export as pipeline
from src.baseline.common import sha256, write_json


def tiny_run(root, monkeypatch, *, wrong_labels=False):
    root.mkdir()
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.zero_()
        model[1].bias[0] = 1
    manifest = root / 'dataset_manifest.json'
    write_json(manifest, {'counts': {'test': 4}, 'input': {'shape': ['N', 3, 32, 32]}})
    checkpoint = root / 'best.pt'
    torch.save({'epoch': 2, 'best_epoch': 2, 'config': {'threads': 1, 'model': 'resnet18', 'data_root': 'original'},
                'model': model.state_dict(), 'manifest_sha256': sha256(manifest)}, checkpoint)
    write_json(root / 'summary.json', {'best_epoch': 2, 'checkpoint_sha256': sha256(checkpoint), 'test_accuracy': 1.})
    write_json(root / 'test_metrics.json', {'top1_accuracy': 1.})
    write_json(root / 'mlflow_run.json', {'tracking_uri': 'file:///unavailable-original-store', 'run_id': 'original-run'})
    monkeypatch.setattr(pipeline, 'build_model', lambda _: model)
    labels = torch.ones(4, dtype=torch.long) if wrong_labels else torch.zeros(4, dtype=torch.long)
    observed = []

    def batches(c, manifest, split):
        observed.append(c['data_root'])
        return [(torch.zeros(4, 3, 32, 32), labels)]

    monkeypatch.setattr(pipeline, 'loader', batches)
    return checkpoint, observed


def test_rejected_export_preserves_existing_model_and_metadata(tmp_path, monkeypatch):
    checkpoint, _ = tiny_run(tmp_path / 'run', monkeypatch, wrong_labels=True)
    model_dir = tmp_path / 'repository/resnet18_cifar10_fp32'
    (model_dir / '1').mkdir(parents=True)
    (model_dir / '1/model.onnx').write_bytes(b'previous validated ONNX')
    (model_dir / 'metadata.json').write_bytes(b'previous validated metadata')
    (model_dir / 'config.pbtxt').write_bytes(b'previous config')
    (checkpoint.parent / 'onnx_metrics.json').write_bytes(b'previous metrics')
    before = {path: path.read_bytes() for path in [model_dir / '1/model.onnx', model_dir / 'metadata.json', checkpoint.parent / 'onnx_metrics.json']}
    with pytest.raises(RuntimeError, match='accuracy differs'):
        pipeline.export(checkpoint, tmp_path / 'repository')
    assert all(path.read_bytes() == content for path, content in before.items())


def test_portable_export_does_not_contact_original_mlflow(tmp_path, monkeypatch):
    checkpoint, observed = tiny_run(tmp_path / 'run', monkeypatch)
    monkeypatch.setattr(pipeline.mlflow, 'set_tracking_uri', lambda *args: pytest.fail('Local export must not contact MLflow'))
    pipeline.export(checkpoint, tmp_path / 'repository', data_root='downloaded-data')
    metadata = json.loads((checkpoint.parent / 'model_metadata.json').read_text())
    assert metadata['checkpoint_sha256'] == sha256(checkpoint)
    assert metadata['onnx_metrics_sha256'] == sha256(checkpoint.parent / 'onnx_metrics.json')
    assert set(observed) == {'downloaded-data'}
    assert (tmp_path / 'repository/resnet18_cifar10_fp32/1/model.onnx').is_file()


def test_unselected_checkpoint_is_rejected_before_export(tmp_path, monkeypatch):
    checkpoint, _ = tiny_run(tmp_path / 'run', monkeypatch)
    last = checkpoint.with_name('last.pt')
    last.write_bytes(b'weights from another epoch')
    with pytest.raises(ValueError, match='checkpoint selected'):
        pipeline.export(last, tmp_path / 'repository')
    assert not (tmp_path / 'repository').exists()


def test_publish_failure_restores_previous_model(tmp_path, monkeypatch):
    staged, previous = tmp_path / 'staged', tmp_path / 'published'
    staged.mkdir()
    previous.mkdir()
    (previous / '1').mkdir()
    (previous / '1/model.onnx').write_bytes(b'old valid model')
    (previous / 'config.pbtxt').write_bytes(b'old config')
    (previous / 'metadata.json').write_bytes(b'old metadata')
    evidence = tmp_path / 'evidence/new'
    evidence.mkdir(parents=True)
    (evidence / 'onnx_metrics.json').write_bytes(b'new measurements')
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'onnx_metrics.json').write_bytes(b'old measurements')
    replace = Path.replace

    def fail_publish(self, target):
        if self == staged:
            raise OSError('simulated publication failure')
        return replace(self, target)

    monkeypatch.setattr(Path, 'replace', fail_publish)
    with pytest.raises(OSError, match='publication failure'):
        pipeline.publish_export(staged, previous, evidence, out)
    assert (previous / '1/model.onnx').read_bytes() == b'old valid model'
    assert (out / 'onnx_metrics.json').read_bytes() == b'old measurements'


def test_evidence_commit_failure_rolls_back_model_and_run(tmp_path, monkeypatch):
    checkpoint, _ = tiny_run(tmp_path / 'run', monkeypatch)
    previous = tmp_path / 'repository/resnet18_cifar10_fp32'
    (previous / '1').mkdir(parents=True)
    for name, data in [('1/model.onnx', b'old model'), ('config.pbtxt', b'old config'), ('metadata.json', b'old metadata')]:
        (previous / name).write_bytes(data)
    (checkpoint.parent / 'onnx_metrics.json').write_bytes(b'old metrics')
    (checkpoint.parent / 'calibration.npy').write_bytes(b'old calibration')
    before_model = {p.relative_to(previous): p.read_bytes() for p in previous.rglob('*') if p.is_file()}
    before_run = {p.name: p.read_bytes() for p in checkpoint.parent.iterdir() if p.is_file()}
    replace = Path.replace

    def fail_evidence_commit(self, target):
        if self.parent.name == 'new' and self.name == 'model_metadata.json':
            raise OSError('run filesystem failed during evidence commit')
        return replace(self, target)

    monkeypatch.setattr(Path, 'replace', fail_evidence_commit)
    with pytest.raises(OSError, match='run filesystem failed'):
        pipeline.export(checkpoint, tmp_path / 'repository')
    assert {p.relative_to(previous): p.read_bytes() for p in previous.rglob('*') if p.is_file()} == before_model
    assert {p.name: p.read_bytes() for p in checkpoint.parent.iterdir() if p.is_file()} == before_run


def test_export_refuses_to_remove_other_triton_versions(tmp_path, monkeypatch):
    checkpoint, _ = tiny_run(tmp_path / 'run', monkeypatch)
    extra = tmp_path / 'repository/resnet18_cifar10_fp32/2/model.onnx'
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b'unrelated served version')
    with pytest.raises(ValueError, match='unrelated Triton'):
        pipeline.export(checkpoint, tmp_path / 'repository')
    assert extra.read_bytes() == b'unrelated served version'
