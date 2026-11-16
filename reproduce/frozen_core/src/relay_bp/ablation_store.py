"""Durable, content-checked blocks for the BB experiment coordinator.

One coordinator owns an OS lock. Only that coordinator publishes worker results.
A worker never marks a block complete. Recovery verifies every committed artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _publish(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value):
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()
    _publish(path, lambda stream: stream.write(payload))


def write_npz(path, arrays):
    _publish(path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(path, allow_pickle=False) as restored:
        if set(restored.files) != set(arrays):
            raise RuntimeError("NPZ field verification failed")
        for name, values in arrays.items():
            if not np.array_equal(
                restored[name], values, equal_nan=np.asarray(values).dtype.kind in "fc"
            ):
                raise RuntimeError(f"NPZ roundtrip failed: {name}")
    return digest(path)


def event(root, state, **details):
    record = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), state=state, **details
    )
    with open(Path(root) / "events.jsonl", "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record
