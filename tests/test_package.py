import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tarfile

import pytest

from tests.helpers import fixture_run, fixture_model


def load_script(name):
    spec = spec_from_file_location(name, Path(__file__).resolve().parents[1] / f'scripts/{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_absolute_run_is_portable_and_verifies_extracted_files(tmp_path, monkeypatch):
    onnx = fixture_run(tmp_path / 'external-run')
    model = fixture_model(onnx.parent, onnx, tmp_path / 'external-model')
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    archive = load_script('package_artifacts').package(onnx.parent.resolve(), tmp_path / 'handoff.tar.gz', model)
    extracted = tmp_path / 'extracted'
    extracted.mkdir()
    with tarfile.open(archive) as stream:
        stream.extractall(extracted, filter='data')
    manifest = json.loads((extracted / 'handoff-sha256.json').read_text())
    assert 'artifacts/external-run/best.pt' in manifest
    assert 'triton_models/resnet18_cifar10_fp32/1/model.onnx' in manifest
    assert 'src/baseline/train.py' in manifest
    assert 'scripts/verify_handoff.py' in manifest
    assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in manifest)
    verifier = load_script('verify_handoff')
    verifier.verify(extracted)
    (extracted / 'artifacts/external-run/best.pt').write_bytes(b'corrupt extracted copy')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        verifier.verify(extracted)


@pytest.mark.parametrize('corruption', ['missing-model', 'wrong-model', 'wrong-calibration'])
def test_package_rejects_incomplete_or_mismatched_export(tmp_path, monkeypatch, corruption):
    onnx = fixture_run(tmp_path / 'run')
    model = tmp_path / 'model'
    if corruption != 'missing-model':
        fixture_model(onnx.parent, onnx, model)
    if corruption == 'wrong-model':
        (model / '1/model.onnx').write_bytes(b'other export')
    if corruption == 'wrong-calibration':
        (onnx.parent / 'calibration.npy').write_bytes(b'other calibration data')
    monkeypatch.chdir(tmp_path)
    output = tmp_path / 'handoff.tar.gz'
    with pytest.raises((FileNotFoundError, ValueError)):
        load_script('package_artifacts').package(onnx.parent, output, model)
    assert not output.exists()


def test_verifier_rejects_absolute_manifest_key(tmp_path):
    outside = tmp_path / 'original.pt'
    outside.write_bytes(b'original file')
    root = tmp_path / 'extracted'
    root.mkdir()
    (root / 'handoff-sha256.json').write_text(json.dumps({str(outside): hashlib.sha256(outside.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match='Non-portable'):
        load_script('verify_handoff').verify(root)
