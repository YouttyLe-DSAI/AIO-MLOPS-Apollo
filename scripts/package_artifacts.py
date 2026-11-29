"""Package a validated run with portable archive-relative checksum paths."""
import argparse
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline.evidence import sha256, validate_run, validate_model_dir

CHECKOUT = Path(__file__).resolve().parents[1]


def package(run, output, model_dir=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    _, metadata, _, _ = validate_run(run)
    for name in ('last.pt', 'test_metrics.json', 'inference_examples.npz'):
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    model_dir = Path(model_dir) if model_dir else CHECKOUT / 'triton_models' / metadata['model']
    validate_model_dir(model_dir, metadata)
    files = {}

    def collect(source, member):
        for path in sorted(source.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc', '.gz'):
                continue
            if path.is_symlink():
                raise ValueError(f'Symlinks cannot be included in this handoff: {path}')
            files[(member / path.relative_to(source)).as_posix()] = path

    for name in ('src', 'configs', 'scripts', 'tests', 'docs', 'results', 'benchmarks', 'docker', '.github'):
        source = CHECKOUT / name
        if not source.is_dir():
            raise FileNotFoundError(source)
        collect(source, Path(name))
    collect(run, Path('artifacts') / run.name)
    collect(model_dir, Path('triton_models') / metadata['model'])
    for name in ('README.md', 'requirements-training.txt', '.gitignore'):
        if (CHECKOUT / name).is_file():
            files[name] = CHECKOUT / name
    for required in ('scripts/verify_handoff.py', 'src/baseline/train.py', 'requirements-training.txt'):
        if required not in files:
            raise FileNotFoundError(CHECKOUT / required)
    checksums = {name: sha256(path) for name, path in sorted(files.items())}
    for name in checksums:
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'Unsafe archive member: {name}')
    manifest = (json.dumps(checksums, indent=2) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.handoff-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with tarfile.open(temporary, 'w:gz') as archive:
            for name, path in sorted(files.items()):
                archive.add(path, arcname=name, recursive=False)
            entry = tarfile.TarInfo('handoff-sha256.json')
            entry.size = len(manifest)
            archive.addfile(entry, io.BytesIO(manifest))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    output.with_name('handoff-sha256.json').write_bytes(manifest)
    output.with_suffix(output.suffix + '.sha256').write_text(sha256(output) + '  ' + output.name + '\n')
    print(output, output.stat().st_size, 'bytes')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('artifacts/resnet18_cifar10_seed42'))
    parser.add_argument('--model-dir', type=Path, help='Triton model directory containing config.pbtxt and 1/model.onnx')
    parser.add_argument('--output', type=Path, default=Path('artifacts/baseline-handoff.tar.gz'))
    args = parser.parse_args()
    package(args.run, args.output, args.model_dir)
