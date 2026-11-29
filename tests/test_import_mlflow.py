"""Remote completion tags cannot conceal missing or changed artifacts."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import shutil

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from tests.helpers import fixture_run, fixture_model


def importer():
    path = Path(__file__).resolve().parents[1] / 'scripts/import_mlflow.py'
    spec = spec_from_file_location('baseline_import', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_completed_import_is_reused_only_after_artifact_verification(tmp_path, monkeypatch):
    module = importer()
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    model = fixture_model(run, onnx, tmp_path / 'model')
    downloads = []
    existing = SimpleNamespace(info=SimpleNamespace(status='FINISHED', run_id='completed-import'),
                               data=SimpleNamespace(tags={'import_status': 'complete'}))

    class Client:
        def list_artifacts(self, run_id, prefix):
            source = model / prefix.removeprefix('triton_model').lstrip('/')
            return [SimpleNamespace(path=f'{prefix}/{p.name}', is_dir=p.is_dir()) for p in source.iterdir()]

        def search_runs(self, experiments, filter_string, max_results):
            assert experiments == ['experiment-id']
            assert 'original-run' in filter_string
            return [existing]

        def download_artifacts(self, run_id, name, destination):
            prefix, relative = name.split('/', 1)
            source = (run if prefix == 'baseline' else model) / relative
            target = Path(destination) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            downloads.append(name)
            return str(target)

    monkeypatch.setattr(module, 'MlflowClient', Client)
    monkeypatch.setattr(module.mlflow, 'set_tracking_uri', lambda _: None)
    monkeypatch.setattr(module.mlflow, 'get_tracking_uri', lambda: 'https://tracking.example')
    monkeypatch.setattr(module.mlflow, 'set_experiment', lambda _: SimpleNamespace(experiment_id='experiment-id'))

    def must_not_upload(*args, **kwargs):
        raise AssertionError('A verified completed import must not start another upload')

    monkeypatch.setattr(module.mlflow, 'start_run', must_not_upload)
    result = module.import_run(run, model)
    assert result['reused'] is True
    assert result['run_id'] == 'completed-import'
    assert 'triton_model/1/model.onnx' in downloads


@pytest.mark.parametrize('state', ['missing', 'empty', 'wrong-onnx', 'extra-version', 'wrong-config'])
def test_incomplete_local_model_is_rejected_before_tracking(tmp_path, monkeypatch, state):
    module = importer()
    run = tmp_path / 'run'
    onnx = fixture_run(run)
    model = tmp_path / 'model'
    if state == 'empty':
        model.mkdir()
    elif state in ('wrong-onnx', 'extra-version', 'wrong-config'):
        fixture_model(run, onnx, model)
    if state == 'wrong-onnx':
        (model / '1/model.onnx').write_bytes(b'other model')
    if state == 'extra-version':
        (model / '2').mkdir()
        (model / '2/model.onnx').write_bytes(b'other served version')
    if state == 'wrong-config':
        (model / 'config.pbtxt').write_bytes(b'')
    monkeypatch.setattr(module.mlflow, 'set_tracking_uri', lambda _: pytest.fail('Invalid local evidence must not reach MLflow'))
    with pytest.raises((FileNotFoundError, ValueError)):
        module.import_run(run, model)


@pytest.mark.parametrize('missing', [False, True])
def test_remote_complete_tag_does_not_hide_corruption(tmp_path, missing):
    module = importer()
    local = tmp_path / 'correct.onnx'
    local.write_bytes(b'correct model')
    remote = tmp_path / 'remote.onnx'
    remote.write_bytes(b'corrupt model')

    class Client:
        def list_artifacts(self, run_id, prefix):
            return [SimpleNamespace(path='triton_model/1', is_dir=True)] if prefix == 'triton_model' else [SimpleNamespace(path='triton_model/1/model.onnx', is_dir=False)]

        def download_artifacts(self, *args):
            if missing:
                raise MlflowException('Artifact is missing', error_code=RESOURCE_DOES_NOT_EXIST)
            return str(remote)

    assert module.verify_remote_artifacts(Client(), 'completed-import', {'triton_model/1/model.onnx': local}) is False


def test_remote_extra_version_is_not_reused(tmp_path):
    module = importer()
    local = tmp_path / 'model.onnx'
    local.write_bytes(b'validated model')
    client = SimpleNamespace(list_artifacts=lambda *args: [SimpleNamespace(path='triton_model/2', is_dir=True)])
    assert module.verify_remote_artifacts(client, 'run', {'triton_model/1/model.onnx': local}) is False


def test_remote_verification_timeout_does_not_trigger_reimport(tmp_path):
    module = importer()
    local = tmp_path / 'model.onnx'
    local.write_bytes(b'validated model')

    class Client:
        def list_artifacts(self, run_id, prefix):
            return [SimpleNamespace(path='triton_model/1', is_dir=True)] if prefix == 'triton_model' else [SimpleNamespace(path='triton_model/1/model.onnx', is_dir=False)]

        def download_artifacts(self, *args):
            raise TimeoutError('tracking request timed out')

    with pytest.raises(TimeoutError, match='timed out'):
        module.verify_remote_artifacts(Client(), 'run', {'triton_model/1/model.onnx': local})
