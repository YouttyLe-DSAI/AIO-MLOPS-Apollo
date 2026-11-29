"""Small evidence fixtures; these do not claim to measure CIFAR-10 quality."""
import hashlib
import json
from pathlib import Path
import shutil

import yaml

TRITON_CONFIG = 'name: "resnet18_cifar10_fp32"\nplatform: "onnxruntime_onnx"\n'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_run(root):
    root.mkdir()
    onnx = root / 'export.onnx'
    onnx.write_bytes(b'fixture ONNX bytes; graph checks are tested with a real tiny export separately')
    (root / 'best.pt').write_bytes(b'fixture selected checkpoint')
    (root / 'last.pt').write_bytes(b'fixture last checkpoint')
    (root / 'calibration.npy').write_bytes(b'fixture calibration')
    (root / 'inference_examples.npz').write_bytes(b'fixture inference inputs')
    manifest = {'dataset': 'CIFAR-10', 'seed': 42,
                'counts': {'train': 45000, 'validation': 5000, 'test': 10000, 'calibration': 1000}}
    (root / 'dataset_manifest.json').write_text(json.dumps(manifest))
    summary = {'checkpoint_sha256': digest(root / 'best.pt'), 'test_accuracy': .9485,
               'mlflow_run_id': 'original-run', 'model': 'resnet18', 'best_epoch': 2,
               'best_val_accuracy': .9, 'test_loss': .1, 'parameters': 10,
               'training_seconds_this_invocation': 1, 'peak_cuda_memory_bytes': 0}
    metrics = {'test_accuracy': .9485, 'pytorch_test_accuracy': .9485, 'test_samples': 10000,
               'parity_batches': [1, 8, 31], 'max_absolute_logit_error': 0., 'absolute_accuracy_delta': 0.}
    (root / 'onnx_metrics.json').write_text(json.dumps(metrics))
    metadata = {'model': 'resnet18_cifar10_fp32', 'precision': 'FP32', 'onnx_bytes': onnx.stat().st_size,
                'onnx_sha256': digest(onnx), 'checkpoint_sha256': summary['checkpoint_sha256'],
                'dataset_manifest_sha256': digest(root / 'dataset_manifest.json'),
                'calibration_sha256': digest(root / 'calibration.npy'),
                'onnx_metrics_sha256': digest(root / 'onnx_metrics.json'),
                'triton_config_sha256': hashlib.sha256(TRITON_CONFIG.encode()).hexdigest(),
                'input_name': 'input', 'output_name': 'logits', 'input': {'shape': ['N', 3, 32, 32]},
                'mean': [.4914, .4822, .4465], 'std': [.2470, .2435, .2616],
                'class_order': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']}
    manifest['class_order'] = metadata['class_order']
    (root / 'dataset_manifest.json').write_text(json.dumps(manifest))
    metadata['dataset_manifest_sha256'] = digest(root / 'dataset_manifest.json')
    test = {'top1_accuracy': .9485, 'samples': 10000, 'confusion_matrix': [[1000 if i == j else 0 for j in range(10)] for i in range(10)]}
    for name, value in [('summary.json', summary), ('model_metadata.json', metadata), ('test_metrics.json', test),
                        ('environment.json', {'gpu': 'recorded training GPU', 'precision': 'FP32', 'python': '3.12',
                                              'torch': '2.5.1', 'torchvision': '0.20.1', 'cuda': None, 'cudnn': None}),
                        ('mlflow_run.json', {'run_id': 'original-run', 'tracking_uri': 'file:///unavailable-original-store'})]:
        (root / name).write_text(json.dumps(value))
    (root / 'config.yaml').write_text(yaml.safe_dump({'experiment': 'fixture', 'epochs': 2, 'model': 'resnet18',
        'seed': 42, 'lr': .1, 'momentum': .9, 'weight_decay': .0005, 'batch_size': 128}))
    (root / 'history.csv').write_text('epoch,val_accuracy,train_accuracy,train_loss,val_loss\n1,0.8,0.8,0.2,0.2\n2,0.9,0.9,0.1,0.1\n')
    (root / 'requirements.lock.txt').write_text('fixture==1\n')
    (root / 'test_predictions.csv').write_text('test_index,label,prediction\n0,0,0\n')
    return onnx


def fixture_model(run, onnx, target):
    (target / '1').mkdir(parents=True)
    shutil.copyfile(onnx, target / '1/model.onnx')
    shutil.copyfile(run / 'model_metadata.json', target / 'metadata.json')
    (target / 'config.pbtxt').write_text(TRITON_CONFIG)
    return target
