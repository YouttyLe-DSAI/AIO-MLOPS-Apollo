"""Handoff rejects changed evidence before it can replace a Model version."""
import hashlib
import json
from pathlib import Path

import pytest

from src.baseline.prepare_handoff import prepare
from tests.helpers import fixture_run


def test_handoff_retains_accuracy_contract_and_remote_provenance(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    target = tmp_path / 'version'
    meta = prepare(run, onnx, target, 'remote-training-run', model_version_id='fixture-fp32-v1')
    assert meta['offline_top1_accuracy'] == .9485
    assert meta['input'] == {'name': 'input', 'shape': [-1, 3, 32, 32], 'dtype': 'float32'}
    assert meta['source']['training_run'] == 'remote-training-run'
    assert meta['source']['original_training_run'] == 'original-run'
    assert (target / 'model.onnx').read_bytes() == onnx.read_bytes()


def test_changed_export_cannot_replace_existing_handoff(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    target = tmp_path / 'version'
    prepare(run, onnx, target, model_version_id='fixture-fp32-v1')
    before = (target / 'meta.yaml').read_bytes()
    onnx.write_bytes(b'changed model')
    with pytest.raises(ValueError, match='ONNX SHA-256'):
        prepare(run, onnx, target)
    assert (target / 'meta.yaml').read_bytes() == before
    assert (target / 'model.onnx').read_bytes() != onnx.read_bytes()


def test_changed_split_manifest_is_rejected(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    (run / 'dataset_manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest SHA-256'):
        prepare(run, onnx, tmp_path / 'version')
    assert not (tmp_path / 'version').exists()


def test_released_id_rejects_different_onnx_even_in_a_fresh_folder(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    with pytest.raises(ValueError, match='reserved for its original ONNX'):
        prepare(run, onnx, tmp_path / 'version')
    assert not (tmp_path / 'version').exists()


def test_handoff_uses_measured_onnx_accuracy(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    metrics_path = run / 'onnx_metrics.json'
    metrics = json.loads(metrics_path.read_text())
    metrics['test_accuracy'] = .9484
    metrics_path.write_text(json.dumps(metrics))
    path = run / 'model_metadata.json'
    metadata = json.loads(path.read_text())
    metadata['onnx_metrics_sha256'] = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(metadata))
    meta = prepare(run, onnx, tmp_path / 'version', model_version_id='fixture-fp32-v1')
    assert meta['offline_top1_accuracy'] == .9484
    assert meta['source']['pytorch_test_accuracy'] == .9485


def test_other_precision_cannot_be_mislabeled_as_fp32(tmp_path):
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    path = run / 'model_metadata.json'
    metadata = json.loads(path.read_text())
    metadata['precision'] = 'FP16'
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='ResNet-18 FP32'):
        prepare(run, onnx, tmp_path / 'version')
