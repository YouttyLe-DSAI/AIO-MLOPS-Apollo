import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from scripts.check_gpu_fit import execution_evidence
from tests.helpers import fixture_run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('device,expected', [('NVIDIA GeForce RTX 4090', True), ('NVIDIA L4', False), ('NVIDIA H100 80GB HBM3', False)])
def test_gpu_fit_identifies_actual_execution_device(device, expected):
    evidence = execution_evidence(device, 'NVIDIA GeForce RTX 4090')
    assert evidence['actual_rtx4090_tested'] is expected
    if expected:
        assert 'Measured on RTX 4090' in evidence['note']


@pytest.mark.parametrize('corruption', ['changed-data', 'missing-checksum'])
def test_benchmark_report_rejects_changed_raw_data_before_writing(tmp_path, corruption):
    base = tmp_path / 'results/apollo-benchmark'
    raw = base / 'raw-run'
    raw.mkdir(parents=True)
    csv = raw / 'benchmark.csv'
    csv.write_text('original raw measurements')
    manifest = {'benchmark.csv': {'sha256': hashlib.sha256(csv.read_bytes()).hexdigest()}}
    for name in ('metadata.json', 'smoke_test.json'):
        (raw / name).write_text('{}')
        manifest[name] = {'sha256': hashlib.sha256((raw / name).read_bytes()).hexdigest()}
    (base / 'raw-files-sha256.json').write_text(json.dumps(manifest))
    (base / 'verification.json').write_text(json.dumps({'all_checks_passed': True, 'downloaded_run_dir': 'results/apollo-benchmark/raw-run'}))
    if corruption == 'changed-data':
        csv.write_text('changed raw measurements')
    else:
        manifest.pop('metadata.json')
        (base / 'raw-files-sha256.json').write_text(json.dumps(manifest))
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/report_apollo_benchmark.py'), '--root', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode != 0
    assert ('SHA-256 mismatch' if corruption == 'changed-data' else 'checksum inventory is incomplete') in result.stderr
    assert not (base / 'report').exists()


def test_training_report_uses_run_evidence_and_does_not_query_local_gpu(tmp_path):
    onnx = fixture_run(tmp_path / 'run')
    run = onnx.parent
    config = yaml.safe_load((run / 'config.yaml').read_text())
    config['model'] = 'resnet50'
    (run / 'config.yaml').write_text(yaml.safe_dump(config))
    summary = json.loads((run / 'summary.json').read_text())
    summary['environment_file'] = 'environment_resume_epoch1.json'
    summary['invocation_start_epoch'] = 1
    (run / 'summary.json').write_text(json.dumps(summary))
    resumed = json.loads((run / 'environment.json').read_text())
    resumed['gpu'] = 'NVIDIA GeForce RTX 4090'
    (run / summary['environment_file']).write_text(json.dumps(resumed))
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    marker = tmp_path / 'queried-local-gpu'
    command = fake_bin / 'nvidia-smi'
    command.write_text(f'#!/bin/sh\ntouch "{marker}"\necho "wrong local GPU"\n')
    command.chmod(0o755)
    environment = {**os.environ, 'PATH': str(fake_bin) + os.pathsep + os.environ['PATH']}
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/build_report.py'), '--run', str(run)],
                            cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = (tmp_path / 'docs/baseline-report.md').read_text()
    assert 'resnet50' in report and 'recorded training GPU' in report
    assert 'Phần cứng invocation cuối: **NVIDIA GeForce RTX 4090**' in report
    assert (tmp_path / 'results/baseline/environment_resume_epoch1.json').is_file()
    assert 'zalo-ai' not in report and 'mirror Paddle' not in report
    assert '5 tests đạt' not in report and '`pip check`: không có' not in report
    assert not marker.exists()
    assert not (tmp_path / 'results/baseline/nvidia-smi.csv').exists()


def test_raw_checksums_survive_autocrlf_checkout(tmp_path):
    base = ROOT / 'results/apollo-benchmark'
    receipt = json.loads((base / 'verification.json').read_text())
    manifest = json.loads((base / 'raw-files-sha256.json').read_text())
    folder = receipt['downloaded_run_dir']
    for name, entry in manifest.items():
        assert hashlib.sha256((ROOT / folder / name).read_bytes()).hexdigest() == entry['sha256']
    if not (ROOT / '.git').exists():
        pytest.skip('Git-index checkout check runs in checkout CI; extracted raw bytes have been verified')
    paths = [f'{folder}/{name}' for name in manifest]
    result = subprocess.run(['git', '-c', 'core.autocrlf=true', 'checkout-index',
                             f'--prefix={tmp_path}/', '--', *paths], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for name, entry in manifest.items():
        assert hashlib.sha256((tmp_path / folder / name).read_bytes()).hexdigest() == entry['sha256']


def test_custom_report_output_preserves_existing_default_report(tmp_path):
    onnx = fixture_run(tmp_path / 'run')
    default = tmp_path / 'docs/baseline-report.md'
    default.parent.mkdir()
    default.write_text('Original team baseline report')
    stale = tmp_path / 'custom-results/download_provenance.json'
    stale.parent.mkdir()
    stale.write_text('{"url":"stale provenance"}')
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/build_report.py'), '--run', str(onnx.parent),
                             '--output', 'custom-results'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert default.read_text() == 'Original team baseline report'
    assert (tmp_path / 'custom-results/baseline-report.md').is_file()
    assert not stale.exists()
