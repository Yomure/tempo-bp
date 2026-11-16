"""Complete fixed-roster pilot/confirmation shots, under the caller's lock.

The caller opens the run/bank/sample/roster originals and supplies their context
and physical inputs. Truth is deliberately absent. This module neither selects
members nor decodes: the supplied NativeShot must contain exactly that roster.

Compact data share one fixed-pool score representation between both views and
retain every actual member return plus all eight exact selector outputs. Only
the externally predeclared raw subset retains candidate and terminal posterior
vectors. No evaluation role is relabelled as member-selection data. The generic
inner capture's historical schema name does not assign a sample role.

Completion is published last. Partial directories require deliberate recovery;
neither a rerun nor a new receipt can repair them here. A completed exact resume
does not rewrite files. Publication consistency does not establish source
originals, omitted candidate discovery, or the full decoder trajectory.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .ablation_grid import ROLES
from .ablation_native_capture import (
    _parse as _parse_capture,
    _uint,
    audit_native_capture,
    make_native_capture,
)
from .ablation_native_shot_store import _directory, _raw_required
from .ablation_scored_shot import (
    REFERENCES,
    _content_hash,
    _context as _scored_context,
    _json,
    _parse as _parse_scored,
    _require,
    _sha,
    audit_scored_shot,
    make_scored_shot,
)
from .ablation_selectors import SELECTORS
from .ablation_store import digest, write_json, write_npz

SCHEMA = "bb_native_fixed_roster_evaluation_shot_v1"
EVALUATION_ROLES = frozenset(("sample_size_pilot", "final_confirmation"))
VIEWS = ("full", "member_final")
CAPTURE_FILES = frozenset(("capture.npz", "capture.npz.json"))
RAW_FILES = frozenset(("raw.npz", "raw.npz.json"))
OUTPUT_ARRAYS = frozenset(
    ("selector_metadata", "selector_corrections_packed", "selector_observables_packed")
)
TERMINAL_ARRAYS = frozenset(("member_terminal_posteriors", "member_fixed_values"))
COMPLETE = "complete.json"


def _project_context(context):
    result = {k: v for k, v in context.items() if k != "sample_role"}
    result["ordered_members"] = [
        {k: v for k, v in member.items() if k != "seed"}
        for member in context["ordered_members"]
    ]
    return result


def _context(context):
    _require(
        isinstance(context, dict)
        and set(context)
        == {
            *REFERENCES,
            "sample_role",
            "global_shot_id",
            "native_source_roster_sha256",
            "ordered_members",
            "posterior_temperature",
        },
        "unexpected/missing evaluation context",
    )
    _require(
        isinstance(context["sample_role"], str)
        and context["sample_role"] in EVALUATION_ROLES
        and context["sample_role"] in ROLES,
        "evaluation requires sample_size_pilot or final_confirmation role",
    )
    members = context["ordered_members"]
    _require(isinstance(members, list) and members, "empty evaluation roster")
    for member in members:
        _require(
            isinstance(member, dict)
            and set(member) == {"id", "kind", "seed", "constructor_overrides_sha256"},
            "invalid evaluation member context",
        )
        _uint(member["seed"], "member seed")
    _scored_context(_project_context(context))


def _json_array(value):
    return np.frombuffer(_json(value), dtype=np.uint8).copy()


def _seal(meta, arrays):
    meta = {k: v for k, v in meta.items() if k != "content_sha256"}
    meta["content_sha256"] = _content_hash(meta, arrays)
    return dict(arrays, binding=_json_array(meta))


def _parse(arrays, component):
    _require(
        isinstance(arrays, dict) and "binding" in arrays, "missing evaluation binding"
    )
    raw = arrays["binding"]
    _require(
        isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 1,
        "invalid evaluation binding array",
    )
    meta = json.loads(raw.tobytes())
    _require(
        isinstance(meta, dict)
        and set(meta)
        == {
            "schema",
            "component",
            "context",
            "capture_content_sha256",
            "content_sha256",
        }
        and meta["schema"] == SCHEMA
        and meta["component"] == component,
        "invalid evaluation component binding",
    )
    _context(meta["context"])
    _sha(meta["content_sha256"])
    if component == "capture":
        _require(
            meta["capture_content_sha256"] is None, "unexpected capture dependency"
        )
    else:
        _sha(meta["capture_content_sha256"])
    _require(raw.tobytes() == _json(meta), "noncanonical evaluation binding")
    data = {k: v for k, v in arrays.items() if k != "binding"}
    _require(
        meta["content_sha256"]
        == _content_hash(
            {k: v for k, v in meta.items() if k != "content_sha256"}, data
        ),
        "evaluation component content hash mismatch",
    )
    scored = {k[7:]: v for k, v in data.items() if k.startswith("scored_")}
    return meta, data, scored


def _outputs(selections):
    """Exact producer outputs in fixed view/selector order, with packed bits."""
    _require(set(selections) == set(VIEWS), "unexpected selector views")
    rows, corrections, observables = [], [], []
    for view in VIEWS:
        _require(set(selections[view]) == set(SELECTORS), "unexpected selector names")
        for name in SELECTORS:
            value = selections[view][name]
            _require(value.selector == name, "selector identity mismatch")
            rows.append(
                dict(
                    view=view,
                    selector=name,
                    success=value.success,
                    candidate_index=value.candidate_index,
                    prior_cost=value.prior_cost,
                    class_scores=[
                        dict(observables=list(key), score=score)
                        for key, score in value.class_scores.items()
                    ],
                )
            )
            for values, target in (
                (value.correction, corrections),
                (value.observables, observables),
            ):
                bits = np.asarray(values)
                _require(
                    bits.ndim == 1 and np.all((bits == 0) | (bits == 1)),
                    "invalid selector bits",
                )
                target.append(bits.astype(np.uint8))
    return dict(
        selector_metadata=_json_array(rows),
        selector_corrections_packed=np.packbits(
            np.asarray(corrections), axis=1, bitorder="little"
        ),
        selector_observables_packed=np.packbits(
            np.asarray(observables), axis=1, bitorder="little"
        ),
    )


def _same_arrays(left, right):
    return set(left) == set(right) and all(
        left[k].dtype == right[k].dtype
        and left[k].shape == right[k].shape
        and left[k].tobytes() == right[k].tobytes()
        for k in left
    )


def _capture_parts(arrays, scored):
    _, full, _ = _parse_scored(scored)
    capture = {k[8:]: v for k, v in arrays.items() if k.startswith("capture_")}
    capture.update({"pool_" + k: v for k, v in full.items()})
    return capture


def make_native_evaluation_capture(shot, *, expected_context, **physical):
    """Capture the actual complete roster and outputs; do not decode or select."""
    _context(expected_context)
    capture = make_native_capture(shot)
    scored = make_scored_shot(
        shot,
        [m["id"] for m in expected_context["ordered_members"]],
        **{k: expected_context[k] for k in REFERENCES},
    )
    arrays = {"scored_" + k: v.copy() for k, v in scored.items()}
    arrays.update(
        {
            "capture_" + k: v.copy()
            for k, v in capture.items()
            if not k.startswith("pool_")
        }
    )
    arrays.update(_outputs(shot.view.selections))
    arrays["selector_seconds"] = np.asarray(shot.view.selector_seconds, dtype="<f8")
    result = _seal(
        dict(
            schema=SCHEMA,
            component="capture",
            context=expected_context,
            capture_content_sha256=None,
        ),
        arrays,
    )
    audit_native_evaluation_capture(
        result, expected_context=expected_context, **physical
    )
    return result


def audit_native_evaluation_capture(arrays, *, expected_context, **physical):
    """Replay both score views and require every saved output to match exactly."""
    _context(expected_context)
    meta, data, scored = _parse(arrays, "capture")
    _require(
        meta["context"] == expected_context, "external evaluation context mismatch"
    )
    scored_meta, _, _ = _parse_scored(scored)
    _require(
        not scored_meta["raw_posteriors_retained"],
        "compact evaluation must omit raw posteriors",
    )
    checked = audit_scored_shot(
        scored, expected_context=_project_context(expected_context), **physical
    )
    capture = _capture_parts(data, scored)
    _require(
        set(data)
        == {"scored_" + k for k in scored}
        | {"capture_" + k for k in capture if not k.startswith("pool_")}
        | OUTPUT_ARRAYS
        | {"selector_seconds"},
        "unexpected/missing evaluation capture arrays",
    )
    cmeta, _, _, _, _, _ = _parse_capture(capture)
    capture_check = audit_native_capture(capture, **physical)
    members = [
        dict(
            id=m["member_id"],
            kind=m["kind"],
            seed=m["seed"],
            constructor_overrides_sha256=m["constructor_overrides_sha256"],
        )
        for m in cmeta["members"]
    ]
    _require(
        cmeta["global_shot_id"] == expected_context["global_shot_id"]
        and cmeta["roster_sha256"] == expected_context["native_source_roster_sha256"]
        and members == expected_context["ordered_members"],
        "actual captured roster/seeds/shot differ from evaluation context",
    )
    _require(
        cmeta["factory_kind"] == scored_meta["factory_kind"]
        and np.array_equal(
            scored["member_counters"][:, 0], capture["member_iterations"]
        )
        and np.array_equal(
            scored["member_counters"][:, 1], capture["member_gamma_updates"]
        )
        and np.array_equal(
            scored["member_decoder_seconds"], capture["member_decoder_seconds"]
        ),
        "captured member accounting differs from scored shot",
    )
    expected_outputs = _outputs(
        {view: checked["views"][view]["selections"] for view in VIEWS}
    )
    _require(
        _same_arrays({k: data[k] for k in OUTPUT_ARRAYS}, expected_outputs),
        "exact selector output mismatch",
    )
    seconds = data["selector_seconds"]
    _require(
        seconds.dtype == np.dtype("<f8")
        and seconds.shape == ()
        and np.isfinite(seconds)
        and seconds >= 0,
        "invalid selector timing",
    )
    return dict(
        valid=True,
        content_sha256=meta["content_sha256"],
        capture_sha256=cmeta["capture_sha256"],
        member_output_sha256=capture_check["member_output_sha256"],
        context=meta["context"],
        factory_kind=checked["factory_kind"],
        member_count=len(members),
        selector_outputs_verified=True,
        member_decoder_seconds=cmeta["member_decoder_seconds"],
        wall_seconds=cmeta["wall_seconds"],
        selector_seconds=float(seconds),
        posterior_pooling_verified=False,
        source_originals_opened=False,
        decoder_trajectory_verified=False,
        views=checked["views"],
    )


def _make_raw(shot, capture, capture_check, *, expected_context, **physical):
    scored = make_scored_shot(
        shot,
        [m["id"] for m in expected_context["ordered_members"]],
        retain_posteriors=True,
        **{k: expected_context[k] for k in REFERENCES},
    )
    arrays = {"scored_" + k: v.copy() for k, v in scored.items()}
    arrays.update(
        member_terminal_posteriors=np.asarray(
            [m.result["posterior_ratios"] for m in shot.member_cache], dtype="<f8"
        ),
        member_fixed_values=np.asarray(
            [m.fixed_values for m in shot.member_cache], dtype=np.int8
        ),
    )
    raw = _seal(
        dict(
            schema=SCHEMA,
            component="raw",
            context=expected_context,
            capture_content_sha256=capture_check["content_sha256"],
        ),
        arrays,
    )
    _audit_raw(
        raw, capture, capture_check, expected_context=expected_context, **physical
    )
    return raw


def _audit_raw(arrays, capture, capture_check, *, expected_context, **physical):
    meta, data, scored = _parse(arrays, "raw")
    _require(
        meta["context"] == expected_context, "external raw evaluation context mismatch"
    )
    _require(
        meta["capture_content_sha256"] == capture_check["content_sha256"],
        "raw evaluation capture identity mismatch",
    )
    _require(
        set(data) == {"scored_" + k for k in scored} | TERMINAL_ARRAYS,
        "unexpected/missing raw evaluation arrays",
    )
    checked = audit_scored_shot(
        scored,
        expected_context=_project_context(expected_context),
        require_posteriors=True,
        **physical,
    )
    _, _, compact_scored = _parse(capture, "capture")
    # Context/physical hashes and raw-retention flags are separately audited.
    shared = set(scored) - {"binding", "raw_posteriors"}
    _require(
        _same_arrays(
            {k: scored[k] for k in shared}, {k: compact_scored[k] for k in shared}
        ),
        "raw scored pool/accounting differs from compact capture",
    )
    _require(
        checked["factory_kind"] == capture_check["factory_kind"],
        "raw factory differs from compact capture",
    )
    generic = _capture_parts(capture, compact_scored)
    count, n = len(expected_context["ordered_members"]), len(
        scored["full_fixed_values"]
    )
    fixed, terminal = data["member_fixed_values"], data["member_terminal_posteriors"]
    _require(
        fixed.dtype == np.int8
        and fixed.shape == (count, n)
        and np.all(fixed == scored["full_fixed_values"]),
        "raw member fixed metadata mismatch",
    )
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
        np.array_equal(hashes, generic["member_terminal_posterior_hashes"]),
        "raw terminal posterior differs from actual member return",
    )
    for i, local in enumerate(generic["member_final_local_index"]):
        if local >= 0:
            rows = np.flatnonzero(scored["full_record_member_ids"] == i)
            _require(
                terminal[i].tobytes()
                == scored["raw_posteriors"][rows[int(local)]].tobytes(),
                "raw terminal differs from returned candidate posterior",
            )
    return dict(
        valid=True,
        content_sha256=meta["content_sha256"],
        capture_content_sha256=capture_check["content_sha256"],
        captured_record_count=len(scored["raw_posteriors"]),
        member_count=count,
        posterior_pooling_verified=True,
        member_returns_verified=True,
        decoder_trajectory_verified=False,
        source_originals_opened=False,
        views=checked["views"],
    )


def _save_component(path, arrays):
    meta = json.loads(arrays["binding"].tobytes())
    file_hash = write_npz(path, arrays)
    write_json(
        path.with_suffix(".npz.json"),
        dict(
            schema=SCHEMA, file_sha256=file_hash, content_sha256=meta["content_sha256"]
        ),
    )


def _load_component(path, component):
    receipt = json.loads(path.with_suffix(".npz.json").read_bytes())
    _require(
        isinstance(receipt, dict)
        and set(receipt) == {"schema", "file_sha256", "content_sha256"}
        and receipt["schema"] == SCHEMA,
        "invalid evaluation component receipt",
    )
    _sha(receipt["file_sha256"])
    _sha(receipt["content_sha256"])
    _require(
        digest(path) == receipt["file_sha256"],
        "evaluation component file hash mismatch",
    )
    with np.load(path, allow_pickle=False) as loaded:
        _require(len(loaded.files) == len(set(loaded.files)), "duplicate NPZ fields")
        arrays = {k: loaded[k] for k in loaded.files}
    meta, _, _ = _parse(arrays, component)
    _require(
        meta["content_sha256"] == receipt["content_sha256"],
        "evaluation component receipt identity mismatch",
    )
    return arrays


def load_native_evaluation_shot(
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
    """Restore a complete shot; return (compact arrays, raw or None, checks).

    ``checks['capture']['views'][view]['selections'][selector]`` holds the exact
    SelectionResult for truth comparison by the caller. Every member, including
    invalid members, remains in compact captures and in the required raw subset.
    """
    _context(expected_context)
    raw_required = _raw_required(
        audit_ids_path, expected_audit_ids_sha256, expected_context["global_shot_id"]
    )
    directory = Path(directory)
    _directory(directory)
    files = CAPTURE_FILES | (RAW_FILES if raw_required else frozenset())
    _require(
        {p.name for p in directory.iterdir()} == files | {COMPLETE},
        "incomplete or unexpected evaluation publication; deliberate recovery required",
    )
    _require(
        all(
            (directory / name).is_file() and not (directory / name).is_symlink()
            for name in files | {COMPLETE}
        ),
        "evaluation components must be regular files",
    )
    complete_bytes = (directory / COMPLETE).read_bytes()
    receipt = json.loads(complete_bytes)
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
        "invalid evaluation completion receipt",
    )
    _context(receipt["context"])
    _require(type(receipt["raw_required"]) is bool, "invalid raw requirement")
    for key in ("audit_ids_sha256", "capture_content_sha256", "content_sha256"):
        _sha(receipt[key])
    _require(
        receipt["content_sha256"]
        == _content_hash(
            {k: v for k, v in receipt.items() if k != "content_sha256"}, {}
        ),
        "evaluation completion content hash mismatch",
    )
    _require(
        receipt["context"] == expected_context, "external evaluation context mismatch"
    )
    _require(
        receipt["audit_ids_sha256"] == expected_audit_ids_sha256
        and receipt["raw_required"] == raw_required,
        "evaluation differs from predeclared raw subset",
    )
    if raw_required:
        _sha(receipt["raw_content_sha256"])
    else:
        _require(receipt["raw_content_sha256"] is None, "unexpected raw identity")
    _require(
        isinstance(receipt["files"], dict) and set(receipt["files"]) == files,
        "evaluation completion file inventory mismatch",
    )
    for name, sha in receipt["files"].items():
        _sha(sha)
        _require(
            digest(directory / name) == sha,
            f"evaluation component hash mismatch: {name}",
        )
    physical = dict(
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )
    capture = _load_component(directory / "capture.npz", "capture")
    capture_check = audit_native_evaluation_capture(
        capture, expected_context=expected_context, **physical
    )
    _require(
        capture_check["content_sha256"] == receipt["capture_content_sha256"],
        "evaluation capture completion identity mismatch",
    )
    raw = raw_check = None
    if raw_required:
        raw = _load_component(directory / "raw.npz", "raw")
        raw_check = _audit_raw(
            raw, capture, capture_check, expected_context=expected_context, **physical
        )
        _require(
            raw_check["content_sha256"] == receipt["raw_content_sha256"],
            "evaluation raw completion identity mismatch",
        )
    _require(
        _raw_required(
            audit_ids_path,
            expected_audit_ids_sha256,
            expected_context["global_shot_id"],
        )
        == raw_required,
        "audit subset changed during evaluation load",
    )
    _require(
        directory.is_dir()
        and not directory.is_symlink()
        and {p.name for p in directory.iterdir()} == files | {COMPLETE}
        and (directory / COMPLETE).is_file()
        and not (directory / COMPLETE).is_symlink()
        and (directory / COMPLETE).read_bytes() == complete_bytes
        and all(
            (directory / name).is_file()
            and not (directory / name).is_symlink()
            and digest(directory / name) == sha
            for name, sha in receipt["files"].items()
        ),
        "evaluation publication changed during load",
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
            source_originals_opened=False,
            decoder_trajectory_verified=False,
        ),
    )


def save_native_evaluation_shot(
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
    """Publish under the caller's exclusive lock; exact resumes never rewrite.

    Call load before decoding on resume. No missing component can be supplied
    by a fresh call: any nonempty partial directory is refused before capture.
    """
    _context(expected_context)
    physical = dict(
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )
    inputs = dict(
        expected_context=expected_context,
        audit_ids_path=audit_ids_path,
        expected_audit_ids_sha256=expected_audit_ids_sha256,
        **physical,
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
            _, _, old = load_native_evaluation_shot(directory, **inputs)
    capture = make_native_evaluation_capture(
        shot, expected_context=expected_context, **physical
    )
    capture_check = audit_native_evaluation_capture(
        capture, expected_context=expected_context, **physical
    )
    if old is not None:
        _require(
            old["capture"]["content_sha256"] == capture_check["content_sha256"],
            "completed evaluation differs from supplied NativeShot; no overwrite",
        )
        return old
    raw = (
        _make_raw(
            shot, capture, capture_check, expected_context=expected_context, **physical
        )
        if raw_required
        else None
    )
    directory.mkdir(exist_ok=True)
    _directory(directory)
    _require(
        not any(directory.iterdir()), "evaluation directory changed before publication"
    )
    parent_fd = os.open(directory.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    _save_component(directory / "capture.npz", capture)
    if raw is not None:
        _save_component(directory / "raw.npz", raw)
    _require(
        _raw_required(
            audit_ids_path,
            expected_audit_ids_sha256,
            expected_context["global_shot_id"],
        )
        == raw_required,
        "audit subset changed before evaluation completion",
    )
    files = CAPTURE_FILES | (RAW_FILES if raw_required else frozenset())
    _require(
        {p.name for p in directory.iterdir()} == files,
        "unexpected evaluation component before completion",
    )
    receipt = dict(
        schema=SCHEMA,
        context=expected_context,
        audit_ids_sha256=expected_audit_ids_sha256,
        raw_required=raw_required,
        capture_content_sha256=capture_check["content_sha256"],
        raw_content_sha256=(
            None
            if raw is None
            else json.loads(raw["binding"].tobytes())["content_sha256"]
        ),
        files={name: digest(directory / name) for name in sorted(files)},
    )
    receipt["content_sha256"] = _content_hash(receipt, {})
    write_json(directory / COMPLETE, receipt)
    _, _, verified = load_native_evaluation_shot(directory, **inputs)
    return verified
