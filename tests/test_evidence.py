import hashlib
import json
from pathlib import Path

import pytest

from src.baseline import evidence
from src.baseline.train import record_download_provenance
from tests.helpers import fixture_run


@pytest.mark.parametrize('missing', ['last.pt', 'test_metrics.json', 'inference_examples.npz', 'history.csv'])
def test_completed_run_inventory_is_shared_and_required(tmp_path, missing):
    onnx = fixture_run(tmp_path / 'run')
    (onnx.parent / missing).unlink()
    with pytest.raises(FileNotFoundError):
        evidence.validate_run(onnx.parent)


def test_legacy_metrics_are_bound_to_the_known_evaluation(tmp_path, monkeypatch):
    onnx = fixture_run(tmp_path / 'run')
    path = onnx.parent / 'model_metadata.json'
    metadata = json.loads(path.read_text())
    metrics_path = onnx.parent / 'onnx_metrics.json'
    monkeypatch.setattr(evidence, 'PUBLISHED_ONNX_SHA256', metadata['onnx_sha256'])
    monkeypatch.setattr(evidence, 'LEGACY_BEST_SHA256', metadata['checkpoint_sha256'])
    monkeypatch.setattr(evidence, 'PUBLISHED_METRICS_SHA256', metadata.pop('onnx_metrics_sha256'))
    path.write_text(json.dumps(metadata))
    evidence.validate_run(onnx.parent)
    metrics = json.loads(metrics_path.read_text())
    metrics['test_accuracy'] -= .0001
    metrics_path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='ONNX metrics SHA-256'):
        evidence.validate_run(onnx.parent)


def test_accuracy_gate_accepts_exact_sample_count_boundary():
    assert evidence.accuracy_within_tolerance(9485 / 10000, 9475 / 10000)
    assert not evidence.accuracy_within_tolerance(9485 / 10000, 9474 / 10000)


def test_training_carries_verified_download_receipt(tmp_path):
    data, run = tmp_path / 'data', tmp_path / 'run'
    data.mkdir()
    run.mkdir()
    archive = data / 'cifar-10-python.tar.gz'
    archive.write_bytes(b'archive fixture')
    receipt = {'url': 'https://mirror.example/cifar-10-python.tar.gz',
               'md5': hashlib.md5(archive.read_bytes()).hexdigest(),
               'sha256': evidence.sha256(archive)}
    (data / 'download_provenance.json').write_text(json.dumps(receipt))
    record_download_provenance({'data_root': str(data)}, run, {'archive_md5': receipt['md5']})
    assert json.loads((run / 'download_provenance.json').read_text()) == receipt
    archive.write_bytes(b'other archive')
    with pytest.raises(ValueError, match='Download provenance'):
        record_download_provenance({'data_root': str(data)}, run, {'archive_md5': receipt['md5']})


@pytest.mark.parametrize('name', ['/tmp/escape', '../escape', 'resnet18/other'])
def test_model_name_cannot_escape_archive_prefix(tmp_path, name):
    onnx = fixture_run(tmp_path / 'run')
    path = onnx.parent / 'model_metadata.json'
    metadata = json.loads(path.read_text())
    metadata['model'] = name
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='single valid path component'):
        evidence.validate_run(onnx.parent)


@pytest.mark.parametrize('kind', ['directory-config', 'symlink-version'])
def test_model_layout_rejects_unrelated_directory_contents(tmp_path, kind):
    from tests.helpers import fixture_model
    onnx = fixture_run(tmp_path / 'run')
    model = fixture_model(onnx.parent, onnx, tmp_path / 'model')
    if kind == 'directory-config':
        (model / 'config.pbtxt').unlink()
        (model / 'config.pbtxt/private-files').mkdir(parents=True)
    else:
        (model / '1').rename(tmp_path / 'outside-version')
        (model / '1').symlink_to(tmp_path / 'outside-version', target_is_directory=True)
    with pytest.raises(ValueError):
        evidence.validate_model_layout(model)


def test_missing_invocation_environment_cannot_be_packaged(tmp_path):
    onnx = fixture_run(tmp_path / 'run')
    path = onnx.parent / 'summary.json'
    summary = json.loads(path.read_text())
    summary['environment_file'] = 'environment_resume_epoch1.json'
    path.write_text(json.dumps(summary))
    with pytest.raises(FileNotFoundError):
        evidence.validate_run(onnx.parent)


def test_resuming_from_another_mirror_preserves_initial_receipt(tmp_path):
    data, run = tmp_path / 'data', tmp_path / 'run'
    data.mkdir()
    run.mkdir()
    archive = data / 'cifar-10-python.tar.gz'
    archive.write_bytes(b'archive fixture')
    receipt = {'url': 'https://first.example/archive', 'md5': hashlib.md5(archive.read_bytes()).hexdigest(), 'sha256': evidence.sha256(archive)}
    path = data / 'download_provenance.json'
    path.write_text(json.dumps(receipt))
    record_download_provenance({'data_root': str(data)}, run, {'archive_md5': receipt['md5']})
    original = (run / 'download_provenance.json').read_bytes()
    receipt['url'] = 'https://second.example/archive'
    path.write_text(json.dumps(receipt))
    resumed = record_download_provenance({'data_root': str(data)}, run, {'archive_md5': receipt['md5']}, resume_epoch=1)
    assert (run / 'download_provenance.json').read_bytes() == original
    assert json.loads((run / resumed).read_text())['url'] == receipt['url']
