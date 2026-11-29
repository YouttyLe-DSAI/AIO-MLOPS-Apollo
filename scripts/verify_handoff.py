"""Verify all files in an extracted handoff archive from its root directory."""
import hashlib
import json
from pathlib import Path


def verify(root=Path('.')):
    root = root.resolve()
    checksums = json.loads((root / 'handoff-sha256.json').read_text())
    for filename, expected in checksums.items():
        relative = Path(filename)
        path = (root / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root):
            raise ValueError(f'Non-portable checksum path: {filename}')
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {filename}')
    print(f'Verified {len(checksums)} files')


if __name__ == '__main__':
    verify()
