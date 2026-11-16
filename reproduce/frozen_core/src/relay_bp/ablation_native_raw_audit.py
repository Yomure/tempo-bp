"""Predeclared native raw-posterior audit shots, bound to compact captures.

The caller holds the exclusive coordinator lock and supplies context from the
run/bank/sample/roster originals. ``expected_capture_sha256`` is the externally
retained bound capture receipt's *content* hash, not its NPZ file hash.
``expected_audit_ids_sha256`` is the byte hash of an independently frozen JSON
list of global shot IDs. Only that predeclared list admits a shot; outputs never
select the audit sample.

Existing scored-shot logic retains every captured valid candidate, including
duplicates, and rebuilds first-occurrence/member-mean pooling in both views.
Terminal posteriors and fixed metadata cover every member, including failures.
This establishes consistency with the bound capture, not an omitted execution
trajectory or the completeness of the decoder's original candidate discovery.
NPZ and receipt publication are individually atomic; orphan pairs are refused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .ablation_native_capture import _uint
from .ablation_native_capture_store import (
    _context,
    _parse as _parse_capture,
    audit_bound_native_capture,
    make_bound_native_capture,
)
from .ablation_scored_shot import (
    REFERENCES,
    _content_hash,
    _json,
    _require,
    _sha,
    _parse as _parse_scored,
    audit_scored_shot,
    make_scored_shot,
)
from .ablation_store import digest, write_json, write_npz

SCHEMA = "bb_native_preselection_raw_audit_v1"
EXTRA_ARRAYS = frozenset(("member_terminal_posteriors", "member_fixed_values"))


def _audit_ids(path, expected_sha256, shot_id):
    _sha(expected_sha256)
    raw = Path(path).read_bytes()
    _require(
        hashlib.sha256(raw).hexdigest() == expected_sha256,
        "predeclared audit IDs file hash mismatch",
    )
    ids = json.loads(raw)
    _require(isinstance(ids, list) and bool(ids), "empty/invalid audit IDs")
    for value in ids:
        _uint(value, "audit shot ID")
    _require(len(ids) == len(set(ids)), "duplicate audit shot IDs")
    _require(shot_id in ids, "shot is outside predeclared audit IDs")


def _scored_context(context):
    value = {k: v for k, v in context.items() if k != "sample_role"}
    value["ordered_members"] = [
        {k: v for k, v in member.items() if k != "seed"}
        for member in context["ordered_members"]
    ]
    return value


def _seal(meta, arrays):
    meta = {k: v for k, v in meta.items() if k != "content_sha256"}
    meta["content_sha256"] = _content_hash(meta, arrays)
    return dict(arrays, binding=np.frombuffer(_json(meta), dtype=np.uint8).copy())


def _parse(arrays):
    _require(isinstance(arrays, dict) and "binding" in arrays, "missing raw binding")
    raw = arrays["binding"]
    _require(
        isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 1,
        "invalid raw binding array",
    )
    meta = json.loads(raw.tobytes())
    _require(
        isinstance(meta, dict)
        and set(meta)
        == {
            "schema",
            "context",
            "audit_ids_sha256",
            "bound_capture_content_sha256",
            "capture_sha256",
            "member_output_sha256",
            "content_sha256",
        }
        and meta["schema"] == SCHEMA,
        "unsupported native raw audit binding",
    )
    _context(meta["context"])
    for key in (
        "audit_ids_sha256",
        "bound_capture_content_sha256",
        "capture_sha256",
        "content_sha256",
    ):
        _sha(meta[key])
    _require(raw.tobytes() == _json(meta), "noncanonical raw binding")
    data = {k: v for k, v in arrays.items() if k != "binding"}
    _require(
        meta["content_sha256"]
        == _content_hash(
            {k: v for k, v in meta.items() if k != "content_sha256"}, data
        ),
        "native raw audit content hash mismatch",
    )
    scored = {k[7:]: v for k, v in data.items() if k.startswith("scored_")}
    _require(
        set(data) == {"scored_" + k for k in scored} | EXTRA_ARRAYS,
        "unexpected/missing native raw audit arrays",
    )
    return meta, scored


def make_native_raw_audit(shot, **audit_inputs):
    """Retain a complete original roster call; no decoding or member selection."""
    context = audit_inputs["expected_context"]
    _context(context)
    _audit_ids(
        audit_inputs["audit_ids_path"],
        audit_inputs["expected_audit_ids_sha256"],
        context["global_shot_id"],
    )
    _sha(audit_inputs["expected_capture_sha256"])
    # Check the actual supplied NativeShot's returns, seeds and constructor data,
    # not just the reduced scored view produced from its candidate cache.
    actual_capture = make_bound_native_capture(
        shot, **{k: context[k] for k in (*REFERENCES, "sample_role")}
    )
    actual_meta, _, _, _ = _parse_capture(actual_capture)
    _require(
        actual_meta["content_sha256"] == audit_inputs["expected_capture_sha256"],
        "NativeShot differs from externally bound capture",
    )
    scored = make_scored_shot(
        shot,
        [m["id"] for m in context["ordered_members"]],
        retain_posteriors=True,
        **{k: context[k] for k in REFERENCES},
    )
    cmeta, _, member_meta, _ = _parse_capture(audit_inputs["bound_capture"])
    arrays = {"scored_" + k: v.copy() for k, v in scored.items()}
    arrays.update(
        member_terminal_posteriors=np.asarray(
            [m.result["posterior_ratios"] for m in shot.member_cache], dtype="<f8"
        ),
        member_fixed_values=np.asarray(
            [m.fixed_values for m in shot.member_cache], dtype=np.int8
        ),
    )
    result = _seal(
        dict(
            schema=SCHEMA,
            context=context,
            audit_ids_sha256=audit_inputs["expected_audit_ids_sha256"],
            bound_capture_content_sha256=cmeta["content_sha256"],
            capture_sha256=cmeta["capture_sha256"],
            member_output_sha256=member_meta["member_output_sha256"],
        ),
        arrays,
    )
    audit_native_raw_audit(result, **audit_inputs)
    return result


def audit_native_raw_audit(
    arrays,
    *,
    expected_context,
    audit_ids_path,
    expected_audit_ids_sha256,
    bound_capture,
    expected_capture_sha256,
    H,
    O,
    prior_llrs,
    syndrome,
    observable_bias,
):
    """Rebuild both pools and match all retained records to a frozen capture.

    Reopen the predeclared IDs file here. The caller reopens the other source
    originals and passes their independently derived context and capture hash.
    """
    _context(expected_context)
    _sha(expected_capture_sha256)
    _audit_ids(
        audit_ids_path, expected_audit_ids_sha256, expected_context["global_shot_id"]
    )
    meta, scored = _parse(arrays)
    _require(meta["context"] == expected_context, "external raw audit context mismatch")
    _require(
        meta["audit_ids_sha256"] == expected_audit_ids_sha256,
        "raw audit belongs to different predeclared IDs",
    )
    physical = dict(
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )
    capture_check = audit_bound_native_capture(
        bound_capture, expected_context=expected_context, **physical
    )
    _require(
        meta["bound_capture_content_sha256"]
        == capture_check["content_sha256"]
        == expected_capture_sha256,
        "external bound capture hash mismatch",
    )
    _require(
        meta["capture_sha256"] == capture_check["capture_sha256"]
        and meta["member_output_sha256"] == capture_check["member_output_sha256"],
        "raw audit stable capture/member identity mismatch",
    )
    checked = audit_scored_shot(
        scored,
        expected_context=_scored_context(expected_context),
        require_posteriors=True,
        **physical,
    )
    _, capture, cmeta, _ = _parse_capture(bound_capture)
    scored_meta, full, _ = _parse_scored(scored)
    pool = {k[5:]: v for k, v in capture.items() if k.startswith("pool_")}
    _require(
        set(full) == set(pool) and all(np.array_equal(full[k], pool[k]) for k in full),
        "raw scored pool differs from complete captured pool",
    )
    _require(
        scored_meta["factory_kind"] == cmeta["factory_kind"]
        and np.array_equal(
            scored["member_counters"][:, 0], capture["member_iterations"]
        )
        and np.array_equal(
            scored["member_counters"][:, 1], capture["member_gamma_updates"]
        )
        and np.array_equal(
            scored["member_decoder_seconds"], capture["member_decoder_seconds"]
        ),
        "raw scored member return/accounting differs from capture",
    )
    count = len(expected_context["ordered_members"])
    fixed = arrays["member_fixed_values"]
    n = len(full["fixed_values"])
    _require(
        fixed.dtype == np.int8
        and fixed.shape == (count, n)
        and np.all(fixed == full["fixed_values"]),
        "raw member fixed metadata differs from captured conditioning",
    )
    terminal = arrays["member_terminal_posteriors"]
    _require(
        terminal.dtype == np.dtype("<f8")
        and terminal.shape == (count, n)
        and not np.any(np.isnan(terminal))
        and np.all(np.isfinite(terminal[fixed == -1]))
        and not np.any(np.isposinf(terminal) & (fixed != 0))
        and not np.any(np.isneginf(terminal) & (fixed != 1)),
        "invalid/nonfinite raw member terminal posterior",
    )
    hashes = np.asarray(
        [list(hashlib.sha256(row.tobytes()).digest()) for row in terminal],
        dtype=np.uint8,
    )
    _require(
        np.array_equal(hashes, capture["member_terminal_posterior_hashes"]),
        "raw member terminal posterior differs from capture",
    )
    for i, local in enumerate(capture["member_final_local_index"]):
        if local >= 0:
            rows = np.flatnonzero(full["record_member_ids"] == i)
            _require(
                np.array_equal(
                    terminal[i].view(np.uint64),
                    scored["raw_posteriors"][rows[int(local)]].view(np.uint64),
                ),
                "raw terminal differs from actual returned candidate posterior",
            )
    # These checks also protect a long audit against source changes during load.
    _audit_ids(
        audit_ids_path, expected_audit_ids_sha256, expected_context["global_shot_id"]
    )
    _require(
        _parse_capture(bound_capture)[0]["content_sha256"] == expected_capture_sha256,
        "bound capture changed during raw audit",
    )
    return dict(
        valid=True,
        content_sha256=meta["content_sha256"],
        capture_sha256=meta["capture_sha256"],
        bound_capture_content_sha256=expected_capture_sha256,
        member_output_sha256=capture_check["member_output_sha256"],
        audit_ids_sha256=expected_audit_ids_sha256,
        captured_record_count=len(scored["raw_posteriors"]),
        member_count=count,
        posterior_pooling_verified=True,
        captured_records_verified=True,
        member_returns_verified=True,
        audit_ids_file_opened=True,
        source_originals_opened=False,
        decoder_trajectory_verified=False,
        factory_kind=checked["factory_kind"],
        scope="Complete captured records and fixed-roster pooling; not decoder trajectory completeness",
        views=checked["views"],
    )


def load_native_raw_audit(path, **audit_inputs):
    """Reopen the committed pair and all supplied source bindings on resume."""
    path = Path(path)
    receipt_path = path.with_suffix(path.suffix + ".json")
    _require(
        path.is_file() and receipt_path.is_file(),
        "incomplete native raw audit publication",
    )
    _require(
        not path.is_symlink() and not receipt_path.is_symlink(),
        "native raw audit publication must use regular files",
    )
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    _require(
        isinstance(receipt, dict)
        and set(receipt) == {"schema", "file_sha256", "content_sha256"}
        and receipt["schema"] == SCHEMA,
        "invalid native raw audit receipt",
    )
    _sha(receipt["file_sha256"])
    _sha(receipt["content_sha256"])
    _require(
        digest(path) == receipt["file_sha256"], "native raw audit file hash mismatch"
    )
    with np.load(path, allow_pickle=False) as loaded:
        _require(len(loaded.files) == len(set(loaded.files)), "duplicate NPZ fields")
        arrays = {k: loaded[k] for k in loaded.files}
    result = audit_native_raw_audit(arrays, **audit_inputs)
    _require(
        result["content_sha256"] == receipt["content_sha256"],
        "native raw audit receipt mismatch",
    )
    _require(
        receipt_path.read_bytes() == receipt_bytes
        and digest(path) == receipt["file_sha256"],
        "native raw audit publication changed during load",
    )
    return arrays, result


def save_native_raw_audit(path, arrays, **audit_inputs):
    """Publish under the caller's lock; refuse orphans and changed resumes."""
    path = Path(path)
    result = audit_native_raw_audit(arrays, **audit_inputs)
    receipt_path = path.with_suffix(path.suffix + ".json")
    if any(p.exists() or p.is_symlink() for p in (path, receipt_path)):
        _, old = load_native_raw_audit(path, **audit_inputs)
        _require(
            old["content_sha256"] == result["content_sha256"],
            "existing native raw audit differs",
        )
        return old
    file_hash = write_npz(path, arrays)
    write_json(
        receipt_path,
        dict(
            schema=SCHEMA,
            file_sha256=file_hash,
            content_sha256=result["content_sha256"],
        ),
    )
    _, verified = load_native_raw_audit(path, **audit_inputs)
    return verified
