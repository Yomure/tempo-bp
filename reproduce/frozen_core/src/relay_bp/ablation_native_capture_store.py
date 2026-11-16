"""Durable native preselection shots bound to externally supplied frozen inputs.

The caller owns the exclusive coordinator lock and reads the run, bank, sample
and roster originals. This component checks those supplied identities and real
physical inputs; hashes do not prove omitted posterior sources or trajectories.
NPZ and receipt are individually atomic. A crash between them leaves an orphan
that must be investigated, never silently overwritten or adopted on resume.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ablation_member_selection import SELECTION_ROLE
from .ablation_native_capture import (
    make_native_capture,
    audit_native_capture,
    selection_rows_from_capture,
    _parse as _parse_capture,
    _uint,
)
from .ablation_scored_shot import (
    REFERENCES,
    _context as _scored_context,
    _content_hash,
    _physical_hash,
    _json,
    _sha,
    _require,
)
from .ablation_selector_artifact import _matrix, _bits, _unpack
from .ablation_store import digest, write_json, write_npz

SCHEMA = "bb_bound_native_preselection_capture_v1"
EXTRA_ARRAYS = frozenset(("selection_cache", "member_observables_packed"))


def _context(value):
    """Use scored-shot identities, adding selection role and explicit seeds."""
    _require(
        isinstance(value, dict)
        and set(value)
        == {
            *REFERENCES,
            "global_shot_id",
            "native_source_roster_sha256",
            "ordered_members",
            "posterior_temperature",
            "sample_role",
        },
        "unexpected/missing native capture context",
    )
    _require(
        value["sample_role"] == SELECTION_ROLE,
        "native preselection requires structure_member_selection role",
    )
    members = value["ordered_members"]
    _require(isinstance(members, list) and members, "empty member context")
    for member in members:
        _require(
            isinstance(member, dict)
            and set(member) == {"id", "kind", "seed", "constructor_overrides_sha256"},
            "invalid member context",
        )
        _uint(member["seed"], "member seed")
    projected = {k: v for k, v in value.items() if k != "sample_role"}
    projected["ordered_members"] = [
        {k: v for k, v in member.items() if k != "seed"} for member in members
    ]
    _scored_context(projected)


def _member_context(meta):
    return [
        dict(
            id=member["member_id"],
            kind=member["kind"],
            seed=member["seed"],
            constructor_overrides_sha256=member["constructor_overrides_sha256"],
        )
        for member in meta["members"]
    ]


def _json_array(value):
    return np.frombuffer(_json(value), dtype=np.uint8).copy()


def _seal(meta, arrays):
    meta = {k: v for k, v in meta.items() if k != "content_sha256"}
    meta["content_sha256"] = _content_hash(meta, arrays)
    return dict(arrays, binding=_json_array(meta))


def make_bound_native_capture(
    shot,
    *,
    run_identity_sha256,
    bank_manifest_sha256,
    sample_sha256,
    sample_role=SELECTION_ROLE,
):
    """Capture one complete call; later audit must use independently read context."""
    capture = make_native_capture(shot)
    cmeta, _, _, _, _, decodings = _parse_capture(capture)
    pool_meta = json.loads(capture["pool_metadata"].tobytes())
    context = dict(
        run_identity_sha256=run_identity_sha256,
        bank_manifest_sha256=bank_manifest_sha256,
        sample_sha256=sample_sha256,
        sample_role=sample_role,
        global_shot_id=cmeta["global_shot_id"],
        native_source_roster_sha256=cmeta["roster_sha256"],
        posterior_temperature=pool_meta["posterior_temperature"],
        ordered_members=_member_context(cmeta),
    )
    _context(context)
    inputs = shot._pool_inputs
    physical = dict(
        H=inputs["check_matrix"],
        O=inputs["observable_matrix"],
        prior_llrs=inputs["prior_llrs"],
        syndrome=inputs["syndrome"],
        observable_bias=inputs["observable_bias"],
    )
    o = _matrix(physical["O"], decodings.shape[1], "O")
    bias = _bits(physical["observable_bias"], o.shape[0], "observable bias")
    member_obs = ((o @ decodings.T).T % 2).astype(np.uint8) ^ bias
    rows = selection_rows_from_capture(
        capture, sample_sha256=sample_sha256, sample_role=sample_role
    )
    arrays = {"capture_" + k: v.copy() for k, v in capture.items()}
    arrays.update(
        selection_cache=_json_array(rows),
        member_observables_packed=np.packbits(member_obs, axis=1, bitorder="little"),
    )
    result = _seal(
        dict(
            schema=SCHEMA,
            context=context,
            physical_sha256=_physical_hash(**physical),
            capture_sha256=cmeta["capture_sha256"],
        ),
        arrays,
    )
    audit_bound_native_capture(result, expected_context=context, **physical)
    return result


def _parse(arrays):
    _require(
        isinstance(arrays, dict) and "binding" in arrays, "missing capture binding"
    )
    raw = arrays["binding"]
    _require(
        isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 1,
        "invalid capture binding array",
    )
    try:
        meta = json.loads(raw.tobytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("invalid capture binding JSON") from error
    _require(
        isinstance(meta, dict)
        and set(meta)
        == {"schema", "context", "physical_sha256", "capture_sha256", "content_sha256"}
        and meta["schema"] == SCHEMA,
        "unsupported native capture binding",
    )
    _context(meta["context"])
    for key in ("physical_sha256", "capture_sha256", "content_sha256"):
        _sha(meta[key])
    _require(raw.tobytes() == _json(meta), "noncanonical capture binding")
    data = {k: v for k, v in arrays.items() if k != "binding"}
    _require(
        meta["content_sha256"]
        == _content_hash(
            {k: v for k, v in meta.items() if k != "content_sha256"}, data
        ),
        "bound native capture content hash mismatch",
    )
    capture = {k[8:]: v for k, v in data.items() if k.startswith("capture_")}
    _require(
        set(data) == {"capture_" + k for k in capture} | EXTRA_ARRAYS,
        "unexpected/missing bound capture arrays",
    )
    cmeta, _, _, _, _, decodings = _parse_capture(capture)
    _require(
        meta["capture_sha256"] == cmeta["capture_sha256"], "capture identity mismatch"
    )
    return meta, capture, cmeta, decodings


def audit_bound_native_capture(
    arrays,
    *,
    expected_context,
    H,
    O,
    prior_llrs,
    syndrome,
    observable_bias,
):
    """Recompute physics/cache from packed corrections and supplied real inputs.

    expected_context must come from the caller's frozen source originals, not
    this artifact. Posterior costs/hashes and timing remain producer records.
    """
    _context(expected_context)
    meta, capture, cmeta, decodings = _parse(arrays)
    _require(meta["context"] == expected_context, "external capture context mismatch")
    _require(
        cmeta["global_shot_id"] == expected_context["global_shot_id"]
        and cmeta["roster_sha256"] == expected_context["native_source_roster_sha256"]
        and _member_context(cmeta) == expected_context["ordered_members"],
        "captured shot/roster differs from external context",
    )
    pool_meta = json.loads(capture["pool_metadata"].tobytes())
    _require(
        pool_meta["posterior_temperature"] == expected_context["posterior_temperature"],
        "captured posterior temperature differs from external context",
    )
    physical = dict(
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )
    _require(
        meta["physical_sha256"] == _physical_hash(**physical),
        "physical input identity mismatch",
    )
    checked = audit_native_capture(capture, **physical)
    o = _matrix(O, decodings.shape[1], "O")
    bias = _bits(observable_bias, o.shape[0], "observable bias")
    member_obs = _unpack(
        arrays["member_observables_packed"],
        len(decodings),
        o.shape[0],
        "member observables",
    )
    _require(
        np.array_equal(member_obs, ((o @ decodings.T).T % 2).astype(np.uint8) ^ bias),
        "actual member observable mismatch",
    )
    rows = selection_rows_from_capture(
        capture,
        sample_sha256=expected_context["sample_sha256"],
        sample_role=expected_context["sample_role"],
    )
    cache = arrays["selection_cache"]
    _require(
        cache.dtype == np.uint8 and cache.ndim == 1 and cache.tobytes() == _json(rows),
        "reference minimum selection cache mismatch",
    )
    return dict(
        valid=True,
        content_sha256=meta["content_sha256"],
        capture_sha256=cmeta["capture_sha256"],
        full_pool_artifact_sha256=checked["full_pool_artifact_sha256"],
        member_output_sha256=checked["member_output_sha256"],
        external_context_verified=True,
        physical_input_binding_verified=True,
        physical_outputs_verified=True,
        selection_cache_verified=True,
        source_originals_opened=False,
        posterior_pooling_verified=False,
        decoder_trajectory_verified=False,
        legacy_full_pool_hash_verified=False,
        arbitrary_subsets_supported=False,
        temperature_retuning_supported=False,
        factory_kind=cmeta["factory_kind"],
        selection_rows=rows,
        member_observables=member_obs.tolist(),
    )


def load_bound_native_capture(path, **audit_inputs):
    """Require the committed pair, then recheck the external inputs and physics."""
    path = Path(path)
    receipt_path = path.with_suffix(path.suffix + ".json")
    _require(
        path.is_file() and receipt_path.is_file(),
        "incomplete existing native capture publication",
    )
    _require(
        not path.is_symlink() and not receipt_path.is_symlink(),
        "native capture publication must use regular files",
    )
    receipt = json.loads(receipt_path.read_text())
    _require(
        isinstance(receipt, dict)
        and set(receipt) == {"schema", "file_sha256", "content_sha256"}
        and receipt["schema"] == SCHEMA,
        "invalid native capture receipt",
    )
    _sha(receipt["file_sha256"])
    _sha(receipt["content_sha256"])
    _require(
        digest(path) == receipt["file_sha256"], "native capture file hash mismatch"
    )
    with np.load(path, allow_pickle=False) as loaded:
        _require(len(loaded.files) == len(set(loaded.files)), "duplicate NPZ fields")
        arrays = {k: loaded[k] for k in loaded.files}
    result = audit_bound_native_capture(arrays, **audit_inputs)
    _require(
        result["content_sha256"] == receipt["content_sha256"],
        "native capture receipt mismatch",
    )
    return arrays, result


def save_bound_native_capture(path, arrays, **audit_inputs):
    """Publish under the caller's exclusive lock; exact resumes never rewrite."""
    path = Path(path)
    result = audit_bound_native_capture(arrays, **audit_inputs)
    receipt_path = path.with_suffix(path.suffix + ".json")
    if any(p.exists() or p.is_symlink() for p in (path, receipt_path)):
        _, old = load_bound_native_capture(path, **audit_inputs)
        _require(
            old["content_sha256"] == result["content_sha256"],
            "existing native capture differs",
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
    _, verified = load_bound_native_capture(path, **audit_inputs)
    return verified
