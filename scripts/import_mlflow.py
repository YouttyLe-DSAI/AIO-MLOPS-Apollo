"""Import a completed baseline into MLflow without rerunning training.

Authentication uses MLFLOW_TRACKING_USERNAME/PASSWORD from the environment.
A FINISHED import with matching source run/checkpoint and complete artifacts is reused.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import sys
import tempfile
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline.evidence import validate_run, validate_model_dir


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def import_run(directory: Path, model_dir: Path, report: Path | None = None) -> dict:
    directory = directory.resolve()
    summary, metadata, _, _ = validate_run(directory)
    validate_model_dir(model_dir, metadata)
    config = yaml.safe_load((directory / 'config.yaml').read_text())
    environment = json.loads((directory / 'environment.json').read_text())
    expected = summary['checkpoint_sha256']
    if sha256(directory / 'best.pt') != expected:
        raise ValueError('Checkpoint SHA-256 does not match the completed run')
    with (directory / 'history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    if [int(row['epoch']) for row in history] != list(range(1, config['epochs'] + 1)):
        raise ValueError('History must contain every epoch exactly once')
    if int(max(history, key=lambda row: float(row['val_accuracy']))['epoch']) != summary['best_epoch']:
        raise ValueError('Best epoch disagrees with validation history')
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', Path('mlruns').resolve().as_uri()))
    experiment = mlflow.set_experiment(config['experiment'])
    client = MlflowClient()
    source_id = summary['mlflow_run_id']
    found = client.search_runs([experiment.experiment_id],
        filter_string=f"tags.source_run_id = '{source_id}' AND tags.checkpoint_sha256 = '{expected}'",
        max_results=100)
    complete = [r for r in found if r.info.status == 'FINISHED' and r.data.tags.get('import_status') == 'complete']
    artifacts = {}
    for folder, prefix in [(directory, 'baseline'), (model_dir, 'triton_model')]:
        for artifact in sorted(folder.rglob('*')):
            if artifact.is_file():
                artifacts[f'{prefix}/{artifact.relative_to(folder).as_posix()}'] = artifact
    reusable = next((r for r in complete if verify_remote_artifacts(client, r.info.run_id, artifacts)), None)
    if reusable:
        run_id = reusable.info.run_id
        reused = True
    else:
        with mlflow.start_run(run_name=f"{config['model']}-fp32-seed{config['seed']}-import",
                tags={'source_run_id': source_id, 'checkpoint_sha256': expected,
                      'imported_handoff': 'true', 'import_status': 'uploading',
                      'execution_gpu': environment.get('gpu') or 'cpu',
                      'onnx_sha256': metadata['onnx_sha256'],
                      'training_precision': 'FP32', 'training_performed_during_import': 'false'}) as run:
            run_id = run.info.run_id
            mlflow.log_params(config)
            timestamp = int(time.time() * 1000)
            records = [Metric(key, float(value), timestamp, int(row['epoch']))
                       for row in history for key, value in row.items() if key != 'epoch']
            for start in range(0, len(records), 1000):
                client.log_batch(run_id, metrics=records[start:start + 1000])
            mlflow.log_metrics({key: summary[key] for key in ('test_accuracy', 'test_loss', 'best_val_accuracy')})
            for name, artifact in artifacts.items():
                print(f'Uploading {name} ({artifact.stat().st_size} bytes)', flush=True)
                mlflow.log_artifact(str(artifact), artifact_path=str(Path(name).parent))
            mlflow.set_tag('import_status', 'complete')
        reused = False
    result = {'run_id': run_id, 'source_run_id': source_id,
              'experiment_id': str(experiment.experiment_id), 'reused': reused,
              'tracking_uri': mlflow.get_tracking_uri(), 'checkpoint_sha256': expected,
              'onnx_sha256': metadata['onnx_sha256'],
              'test_accuracy': summary['test_accuracy'],
              'training_gpu': environment.get('gpu'), 'kind': 'historical_training_import'}
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


def verify_remote_artifacts(client, run_id, artifacts):
    """A completion tag alone cannot prove that an upload is still complete."""
    expected = {(name, False) for name in artifacts if name.startswith('triton_model/')}
    for name, _ in list(expected):
        for parent in Path(name).parents:
            if parent.as_posix() != 'triton_model' and parent.as_posix().startswith('triton_model/'):
                expected.add((parent.as_posix(), True))
    remote = set()
    pending = ['triton_model']
    while pending:
        try:
            entries = client.list_artifacts(run_id, pending.pop())
        except MlflowException as error:
            if error.error_code == 'RESOURCE_DOES_NOT_EXIST':
                return False
            raise
        for entry in entries:
            if (entry.path, entry.is_dir) not in expected:
                return False
            if (entry.path, entry.is_dir) in remote:
                continue
            remote.add((entry.path, entry.is_dir))
            if entry.is_dir:
                pending.append(entry.path)
    if remote != expected:
        return False
    with tempfile.TemporaryDirectory(prefix='baseline-import-verify-') as temporary:
        for name, local in artifacts.items():
            try:
                downloaded = Path(client.download_artifacts(run_id, name, temporary))
                if sha256(downloaded) != sha256(local):
                    return False
            except MlflowException as error:
                if error.error_code == 'RESOURCE_DOES_NOT_EXIST':
                    return False
                raise
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', type=Path, default=Path('artifacts/resnet18_cifar10_seed42'))
    parser.add_argument('--model-dir', type=Path, default=Path('triton_models/resnet18_cifar10_fp32'))
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    import_run(args.run, args.model_dir, args.report)
