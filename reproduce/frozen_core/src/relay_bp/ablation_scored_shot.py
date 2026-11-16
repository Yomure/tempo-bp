"""Durable fixed-roster selector replay, bound to externally checked run inputs.

The caller owns the coordinator lock and opens the bank/run source originals.
SHA strings alone do not establish those originals or a decoder trajectory.
Only explicitly retained raw records establish posterior pooling here.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse

from .ablation_selectors import CandidateRecord
from .ablation_selector_artifact import make_scored_artifact, audit_scored_artifact
from .ablation_store import digest, write_json, write_npz

SCHEMA = "bb_bound_scored_shot_v1"
REFERENCES = ("run_identity_sha256", "bank_manifest_sha256", "sample_sha256")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _sha(value):
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value),
        "invalid SHA256 reference",
    )


def _context(value):
    _require(
        isinstance(value, dict)
        and set(value)
        == {
            *REFERENCES,
            "global_shot_id",
            "native_source_roster_sha256",
            "ordered_members",
            "posterior_temperature",
        },
        "unexpected/missing shot context",
    )
    for key in (*REFERENCES, "native_source_roster_sha256"):
        _sha(value[key])
    _require(
        type(value["global_shot_id"]) is int and 0 <= value["global_shot_id"] < 2**64,
        "invalid global shot ID",
    )
    temperature = value["posterior_temperature"]
    _require(
        type(temperature) is float and math.isfinite(temperature) and temperature > 0,
        "invalid frozen posterior temperature",
    )
    members = value["ordered_members"]
    _require(isinstance(members, list) and members, "empty member context")
    ids = []
    for m in members:
        _require(
            isinstance(m, dict)
            and set(m) == {"id", "kind", "constructor_overrides_sha256"},
            "invalid member context",
        )
        _require(isinstance(m["id"], str) and m["id"], "invalid member ID")
        _require(m["kind"] in ("single_trajectory", "multi_leg"), "invalid member kind")
        _sha(m["constructor_overrides_sha256"])
        ids.append(m["id"])
    _require(len(ids) == len(set(ids)), "duplicate member IDs")


def _content_hash(meta, arrays):
    h = hashlib.sha256(_json(meta))
    for key, arr in sorted(arrays.items()):
        _require(
            isinstance(arr, np.ndarray) and not arr.dtype.hasobject,
            "only non-object arrays may be persisted",
        )
        h.update(_json([key, arr.dtype.str, list(arr.shape)]))
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _physical_hash(*, H, O, prior_llrs, syndrome, observable_bias):
    arrays = {}
    for name, matrix in (("H", H), ("O", O)):
        m = sparse.csr_matrix(matrix)
        _require(
            m.has_canonical_format and np.all((m.data == 0) | (m.data == 1)),
            "physical matrices must be canonical binary",
        )
        m = m.copy()
        m.eliminate_zeros()
        arrays[name + "_shape"] = np.asarray(m.shape, dtype="<i8")
        arrays[name + "_indices"] = np.asarray(m.indices, dtype="<i8")
        arrays[name + "_indptr"] = np.asarray(m.indptr, dtype="<i8")
    for name, value in (("syndrome", syndrome), ("observable_bias", observable_bias)):
        a = np.asarray(value)
        _require(a.ndim == 1 and np.all((a == 0) | (a == 1)), "invalid physical bits")
        arrays[name] = np.asarray(a, dtype=np.uint8)
    arrays["prior_llrs"] = np.asarray(prior_llrs, dtype="<f8")
    return _content_hash({}, arrays)


def make_scored_shot(
    shot,
    member_ids,
    *,
    run_identity_sha256,
    bank_manifest_sha256,
    sample_sha256,
    retain_posteriors=False,
):
    """Capture both views once; references must later match reopened originals."""
    _require(type(retain_posteriors) is bool, "invalid raw audit flag")
    view = shot.prepare_subset(member_ids)
    lookup = {m.member_id: m for m in shot.member_cache}
    members = [lookup[i] for i in view.member_ids]
    context = dict(
        run_identity_sha256=run_identity_sha256,
        bank_manifest_sha256=bank_manifest_sha256,
        sample_sha256=sample_sha256,
        global_shot_id=shot.global_shot_id,
        native_source_roster_sha256=shot.roster_sha256,
        posterior_temperature=float(view.full.posterior_temperature),
        ordered_members=[
            dict(
                id=m.member_id,
                kind=m.kind,
                constructor_overrides_sha256=m.constructor_overrides_sha256,
            )
            for m in members
        ],
    )
    _context(context)
    full, final = make_scored_artifact(view.full), make_scored_artifact(
        view.member_final
    )
    # Full/final differ only by the available candidates, not posterior sources.
    delta = {"metadata", "view_record_indices", "pool_indices"}
    _require(
        all(np.array_equal(full[k], final[k]) for k in full.keys() - delta),
        "full/final shared source mismatch",
    )
    arrays = {"full_" + k: v for k, v in full.items()}
    arrays.update({"final_" + k: final[k] for k in delta})
    arrays["member_counters"] = np.asarray(
        [[m.iterations, m.gamma_updates] for m in members], dtype="<u8"
    )
    arrays["member_decoder_seconds"] = np.asarray(
        [m.decoder_seconds for m in members], dtype="<f8"
    )
    n = len(view.full.fixed_values)
    arrays["raw_posteriors"] = (
        np.asarray(
            [c.posterior for m in members for c in m.candidates], dtype="<f8"
        ).reshape(-1, n)
        if retain_posteriors
        else np.empty((0, n), dtype="<f8")
    )
    inputs = shot._pool_inputs
    physical = dict(
        H=inputs["check_matrix"],
        O=inputs["observable_matrix"],
        prior_llrs=inputs["prior_llrs"],
        syndrome=inputs["syndrome"],
        observable_bias=inputs["observable_bias"],
    )
    meta = dict(
        schema=SCHEMA,
        context=context,
        physical_sha256=_physical_hash(**physical),
        raw_posteriors_retained=retain_posteriors,
        factory_kind=shot.factory_kind,
    )
    meta["content_sha256"] = _content_hash(meta, arrays)
    arrays["binding"] = np.frombuffer(_json(meta), dtype=np.uint8).copy()
    audit_scored_shot(
        arrays,
        expected_context=context,
        require_posteriors=retain_posteriors,
        **physical,
    )
    return arrays


def _parse(arrays):
    _require(isinstance(arrays, dict) and "binding" in arrays, "missing shot binding")
    raw = arrays["binding"]
    _require(
        isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 1,
        "invalid binding array",
    )
    meta = json.loads(raw.tobytes())
    _require(
        isinstance(meta, dict)
        and set(meta)
        == {
            "schema",
            "context",
            "physical_sha256",
            "raw_posteriors_retained",
            "factory_kind",
            "content_sha256",
        }
        and meta["schema"] == SCHEMA,
        "unsupported shot binding",
    )
    _context(meta["context"])
    _sha(meta["physical_sha256"])
    _require(type(meta["raw_posteriors_retained"]) is bool, "invalid audit flag")
    _require(
        meta["factory_kind"]
        in ("default_fresh_rust_decoders", "injected_unverified_factory"),
        "unknown decoder factory identity",
    )
    _require(_json(meta) == raw.tobytes(), "noncanonical binding")
    data = {k: v for k, v in arrays.items() if k != "binding"}
    _require(
        meta["content_sha256"]
        == _content_hash(
            {k: v for k, v in meta.items() if k != "content_sha256"}, data
        ),
        "shot content hash mismatch",
    )
    full = {k[5:]: v for k, v in data.items() if k.startswith("full_")}
    delta = {"metadata", "view_record_indices", "pool_indices"}
    _require(
        set(data)
        == {"full_" + k for k in full}
        | {"final_" + k for k in delta}
        | {"member_counters", "member_decoder_seconds", "raw_posteriors"},
        "unexpected/missing shot arrays",
    )
    final = dict(full, **{k: data["final_" + k] for k in delta})
    return meta, full, final


def audit_scored_shot(
    arrays,
    *,
    expected_context,
    H,
    O,
    prior_llrs,
    syndrome,
    observable_bias,
    require_posteriors=False,
):
    """Require external shot/run/bank/roster identity plus actual physical inputs.

    Callers derive expected_context from the frozen bank and run originals, not
    from this artifact. This function does not read those originals itself.
    """
    _context(expected_context)
    _require(type(require_posteriors) is bool, "invalid required audit flag")
    meta, full, final = _parse(arrays)
    _require(meta["context"] == expected_context, "external shot context mismatch")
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
    _require(
        not require_posteriors or meta["raw_posteriors_retained"],
        "predeclared raw posterior audit shot is missing",
    )
    count = len(expected_context["ordered_members"])
    counters, seconds = arrays["member_counters"], arrays["member_decoder_seconds"]
    _require(
        counters.dtype == np.dtype("<u8") and counters.shape == (count, 2),
        "invalid member counters",
    )
    _require(
        seconds.dtype == np.dtype("<f8")
        and seconds.shape == (count,)
        and np.all(np.isfinite(seconds))
        and np.all(seconds >= 0),
        "invalid member timings",
    )
    # The scored artifact validator checks index shapes and physics before use.
    checks = {
        name: audit_scored_artifact(a, **physical)
        for name, a in (("full", full), ("member_final", final))
    }
    for name, artifact in (("full", full), ("member_final", final)):
        score_meta = json.loads(artifact["metadata"].tobytes())
        _require(
            score_meta["vote_unit"] == "native_member"
            and score_meta["candidate_pool_view"] == name,
            "bound native artifact has wrong vote unit or candidate view",
        )
        _require(
            score_meta["posterior_temperature"]
            == expected_context["posterior_temperature"],
            "posterior temperature differs from frozen external context",
        )
    _require(
        checks["full"]["posterior_source_sha256"]
        == checks["member_final"]["posterior_source_sha256"],
        "full/final posterior source differs",
    )
    _require(
        np.array_equal(
            final["view_record_indices"], np.sort(full["member_vote_record_indices"])
        ),
        "member-final candidates differ from actual native member votes",
    )
    _require(
        np.all(full["record_member_ids"] < count), "record outside external roster"
    )
    raw = arrays["raw_posteriors"]
    n = sparse.csr_matrix(H).shape[1]
    records = len(full["record_member_ids"])
    expected_rows = records if meta["raw_posteriors_retained"] else 0
    _require(
        raw.dtype == np.dtype("<f8") and raw.shape == (expected_rows, n),
        "raw posterior shape mismatch",
    )
    if meta["raw_posteriors_retained"]:
        cs = np.unpackbits(full["corrections_packed"], axis=1, bitorder="little")[:, :n]
        raw_records = [
            CandidateRecord(int(member), int(stage), cs[int(candidate)], posterior)
            for member, stage, candidate, posterior in zip(
                full["record_member_ids"],
                full["record_stage_ids"],
                full["record_candidate_indices"],
                raw,
            )
        ]
        checks = {
            name: audit_scored_artifact(a, raw_records=raw_records, **physical)
            for name, a in (("full", full), ("member_final", final))
        }
    return dict(
        valid=True,
        content_sha256=meta["content_sha256"],
        posterior_pooling_verified=meta["raw_posteriors_retained"],
        decoder_trajectory_verified=False,
        source_originals_opened=False,
        factory_kind=meta["factory_kind"],
        views=checks,
    )


def load_scored_shot(path, **audit_inputs):
    """Validate receipt, file, external identity and physical replay on resume."""
    path = Path(path)
    receipt = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    _require(
        isinstance(receipt, dict)
        and set(receipt) == {"schema", "file_sha256", "content_sha256"}
        and receipt["schema"] == SCHEMA,
        "invalid shot receipt",
    )
    _require(digest(path) == receipt["file_sha256"], "shot file hash mismatch")
    with np.load(path, allow_pickle=False) as loaded:
        _require(len(loaded.files) == len(set(loaded.files)), "duplicate NPZ fields")
        arrays = {k: loaded[k] for k in loaded.files}
    result = audit_scored_shot(arrays, **audit_inputs)
    _require(
        result["content_sha256"] == receipt["content_sha256"], "shot receipt mismatch"
    )
    return arrays, result


def save_scored_shot(path, arrays, **audit_inputs):
    """Publish under the caller's exclusive lock; never overwrite an orphan."""
    path = Path(path)
    result = audit_scored_shot(arrays, **audit_inputs)
    receipt_path = path.with_suffix(path.suffix + ".json")
    if path.exists() or receipt_path.exists():
        _require(
            path.exists() and receipt_path.exists(),
            "incomplete existing shot publication",
        )
        _, old = load_scored_shot(path, **audit_inputs)
        _require(
            old["content_sha256"] == result["content_sha256"], "existing shot differs"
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
    _, verified = load_scored_shot(path, **audit_inputs)
    return verified
