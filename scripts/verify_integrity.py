#!/usr/bin/env python3
"""Check the publication inventory and file hashes with Python's standard library."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', '__pycache__', '.pytest_cache', '.venv', 'venv', 'target', 'build', 'dist', 'tmp', 'validation-output'}


def included(path):
    relative = path.relative_to(ROOT)
    return not any(part in IGNORED for part in relative.parts) and relative.as_posix() != 'PUBLICATION_MANIFEST.json'


def main():
    manifest = json.loads((ROOT / 'PUBLICATION_MANIFEST.json').read_text())
    rows = manifest['files']
    expected = {row['path'] for row in rows}
    if len(expected) != len(rows):
        raise SystemExit('FAIL: duplicate paths in publication manifest')
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and included(p)}
    if actual != expected:
        raise SystemExit(f'FAIL: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    for row in rows:
        path = ROOT / row['path']
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise SystemExit(f'FAIL: external or symbolic path: {row["path"]}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise SystemExit(f'FAIL: changed file: {row["path"]}')
    print(f'PASS: {len(rows)} files, complete inventory and SHA-256 hashes match')


if __name__ == '__main__':
    main()
