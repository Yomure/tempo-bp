"""One native preselection shot's capture/raw publication, not a coordinator.

The caller supplies an existing durable parent directory, owns an exclusive lock,
and derives context/physical inputs from the
frozen run, bank, sample and roster originals. This module never decodes, samples
or creates a roster. It reopens the externally hashed, predeclared audit-ID file
for every shot, including those outside the raw subset.

Each dedicated directory contains capture.npz and its receipt, optional raw.npz
and its receipt, and a final complete.json binding all component bytes. Without
that complete set, neither load nor save adopts, overwrites or repairs anything.
In particular a new decoder run cannot fill a prior shot's missing raw records.
Complete means this shot's artifact publication only; it does not prove source
originals, complete candidate discovery, or the full decoder trajectory.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .ablation_native_capture import _uint
from .ablation_native_capture_store import (
    _context,
    audit_bound_native_capture,
    make_bound_native_capture,
    save_bound_native_capture,
    load_bound_native_capture,
)
from .ablation_native_raw_audit import (
    make_native_raw_audit,
    save_native_raw_audit,
    load_native_raw_audit,
)
from .ablation_scored_shot import REFERENCES, _content_hash, _require, _sha
from .ablation_store import digest, write_json

SCHEMA = "bb_native_preselection_shot_publication_v1"
CAPTURE_FILES = frozenset(("capture.npz", "capture.npz.json"))
RAW_FILES = frozenset(("raw.npz", "raw.npz.json"))
COMPLETE = "complete.json"


def _raw_required(audit_ids_path, expected_audit_ids_sha256, global_shot_id):
    """Determine membership from the external input, never from output status."""
    _sha(expected_audit_ids_sha256)
    raw = Path(audit_ids_path).read_bytes()
    _require(
        hashlib.sha256(raw).hexdigest() == expected_audit_ids_sha256,
        "predeclared audit IDs file hash mismatch",
    )
    ids = json.loads(raw)
    _require(isinstance(ids, list) and bool(ids), "empty/invalid audit IDs")
    for value in ids:
        _uint(value, "audit shot ID")
    _require(len(set(ids)) == len(ids), "duplicate audit shot IDs")
    return global_shot_id in ids


def _source_inputs(expected_context, H, O, prior_llrs, syndrome, observable_bias):
    _context(expected_context)
    return dict(
        expected_context=expected_context,
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )


def _directory(path):
    _require(
        path.is_dir() and not path.is_symlink(),
        "native shot publication requires a regular directory",
    )


def _parse_complete(raw):
    receipt = json.loads(raw)
    _require(
        isinstance(receipt, dict)
        and set(receipt)
        == {
            "schema",
            "context",
            "audit_ids_sha256",
            "raw_required",
            "capture_content_sha256",
            "raw_content_sha256",
            "files",
            "content_sha256",
        }
        and receipt["schema"] == SCHEMA,
        "invalid native shot completion receipt",
    )
    _context(receipt["context"])
    _require(type(receipt["raw_required"]) is bool, "invalid raw subset flag")
    for key in ("audit_ids_sha256", "capture_content_sha256", "content_sha256"):
        _sha(receipt[key])
    if receipt["raw_required"]:
        _sha(receipt["raw_content_sha256"])
    else:
        _require(receipt["raw_content_sha256"] is None, "unexpected raw audit identity")
    _require(
        receipt["content_sha256"]
        == _content_hash(
            {k: v for k, v in receipt.items() if k != "content_sha256"}, {}
        ),
        "native shot completion content hash mismatch",
    )
    return receipt


def load_native_shot(
    directory,
    *,
    expected_context,
    audit_ids_path,
    expected_audit_ids_sha256,
    H,
    O,
    prior_llrs,
    syndrome,
    observable_bias,
):
    """Require a complete exact publication and reopen both component audits.

    Return (capture arrays, raw arrays or None, audit summary). Source originals
    other than the audit-ID file remain the caller's responsibility.
    """
    inputs = _source_inputs(
        expected_context, H, O, prior_llrs, syndrome, observable_bias
    )
    raw_required = _raw_required(
        audit_ids_path, expected_audit_ids_sha256, expected_context["global_shot_id"]
    )
    directory = Path(directory)
    _directory(directory)
    files = CAPTURE_FILES | (RAW_FILES if raw_required else frozenset())
    _require(
        {p.name for p in directory.iterdir()} == files | {COMPLETE},
        "incomplete or unexpected native shot publication; deliberate recovery required",
    )
    for name in files | {COMPLETE}:
        p = directory / name
        _require(
            p.is_file() and not p.is_symlink(),
            "native shot components must be regular files",
        )
    complete_bytes = (directory / COMPLETE).read_bytes()
    receipt = _parse_complete(complete_bytes)
    _require(
        receipt["context"] == expected_context, "external native shot context mismatch"
    )
    _require(
        receipt["audit_ids_sha256"] == expected_audit_ids_sha256
        and receipt["raw_required"] == raw_required,
        "native shot differs from predeclared raw subset",
    )
    _require(
        isinstance(receipt["files"], dict) and set(receipt["files"]) == files,
        "native shot completion file inventory mismatch",
    )
    for name, sha in receipt["files"].items():
        _sha(sha)
        _require(
            digest(directory / name) == sha,
            f"native shot component file hash mismatch: {name}",
        )
    capture, capture_check = load_bound_native_capture(
        directory / "capture.npz", **inputs
    )
    _require(
        capture_check["content_sha256"] == receipt["capture_content_sha256"],
        "native shot capture receipt identity mismatch",
    )
    raw = raw_check = None
    if raw_required:
        raw, raw_check = load_native_raw_audit(
            directory / "raw.npz",
            **inputs,
            audit_ids_path=audit_ids_path,
            expected_audit_ids_sha256=expected_audit_ids_sha256,
            bound_capture=capture,
            expected_capture_sha256=receipt["capture_content_sha256"],
        )
        _require(
            raw_check["content_sha256"] == receipt["raw_content_sha256"],
            "native shot raw receipt identity mismatch",
        )
    _require(
        _raw_required(
            audit_ids_path,
            expected_audit_ids_sha256,
            expected_context["global_shot_id"],
        )
        == raw_required,
        "predeclared raw subset changed during load",
    )
    _require(
        {p.name for p in directory.iterdir()} == files | {COMPLETE}
        and (directory / COMPLETE).read_bytes() == complete_bytes
        and all(
            digest(directory / name) == sha for name, sha in receipt["files"].items()
        ),
        "native shot publication changed during load",
    )
    return (
        capture,
        raw,
        dict(
            valid=True,
            content_sha256=receipt["content_sha256"],
            complete_file_sha256=hashlib.sha256(complete_bytes).hexdigest(),
            files=dict(receipt["files"]),
            context=receipt["context"],
            raw_required=raw_required,
            audit_ids_sha256=expected_audit_ids_sha256,
            capture=capture_check,
            raw_audit=raw_check,
            posterior_pooling_verified=raw_required,
            decoder_trajectory_verified=False,
            source_originals_opened=False,
            scope="One complete shot artifact publication; no proof of candidate-discovery or decoder-trajectory completeness",
        ),
    )


def save_native_shot(
    directory,
    shot,
    *,
    expected_context,
    audit_ids_path,
    expected_audit_ids_sha256,
    H,
    O,
    prior_llrs,
    syndrome,
    observable_bias,
):
    """Save one already decoded shot under the caller's exclusive lock.

    A completed directory accepts only an exactly matching NativeShot capture,
    including timing and member-return provenance. Use load_native_shot before
    decoding on resume. A partial directory is rejected before considering the
    supplied shot; this operation never fills missing components from a rerun.
    """
    inputs = _source_inputs(
        expected_context, H, O, prior_llrs, syndrome, observable_bias
    )
    source_inputs = dict(
        inputs,
        audit_ids_path=audit_ids_path,
        expected_audit_ids_sha256=expected_audit_ids_sha256,
    )
    raw_required = _raw_required(
        audit_ids_path, expected_audit_ids_sha256, expected_context["global_shot_id"]
    )
    directory = Path(directory)
    _require(
        directory.parent.is_dir() and not directory.parent.is_symlink(),
        "caller must provide an existing durable parent directory",
    )
    old = None
    if directory.exists() or directory.is_symlink():
        _directory(directory)
        if any(directory.iterdir()):
            # No creation/capture/raw preparation happens before this complete
            # restore check. A supplied rerun cannot repair an old partial shot.
            _, _, old = load_native_shot(directory, **source_inputs)
    capture = make_bound_native_capture(
        shot, **{k: expected_context[k] for k in (*REFERENCES, "sample_role")}
    )
    capture_check = audit_bound_native_capture(capture, **inputs)
    if old is not None:
        _require(
            old["capture"]["content_sha256"] == capture_check["content_sha256"],
            "completed native shot differs from supplied NativeShot; no overwrite",
        )
        return old
    directory.mkdir(exist_ok=True)
    _directory(directory)
    _require(
        not any(directory.iterdir()), "native shot directory changed before publication"
    )
    parent_fd = os.open(directory.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    saved = save_bound_native_capture(directory / "capture.npz", capture, **inputs)
    raw_check = None
    if raw_required:
        raw_inputs = dict(
            source_inputs,
            bound_capture=capture,
            expected_capture_sha256=saved["content_sha256"],
        )
        raw = make_native_raw_audit(shot, **raw_inputs)
        raw_check = save_native_raw_audit(directory / "raw.npz", raw, **raw_inputs)
    _require(
        _raw_required(
            audit_ids_path,
            expected_audit_ids_sha256,
            expected_context["global_shot_id"],
        )
        == raw_required,
        "predeclared raw subset changed before completion",
    )
    files = CAPTURE_FILES | (RAW_FILES if raw_required else frozenset())
    _require(
        {p.name for p in directory.iterdir()} == files,
        "unexpected native shot component before completion",
    )
    receipt = dict(
        schema=SCHEMA,
        context=expected_context,
        audit_ids_sha256=expected_audit_ids_sha256,
        raw_required=raw_required,
        capture_content_sha256=saved["content_sha256"],
        raw_content_sha256=None if raw_check is None else raw_check["content_sha256"],
        files={name: digest(directory / name) for name in sorted(files)},
    )
    receipt["content_sha256"] = _content_hash(receipt, {})
    write_json(directory / COMPLETE, receipt)
    _, _, verified = load_native_shot(directory, **source_inputs)
    return verified
