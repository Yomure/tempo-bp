"""Preselection NativeShot capture, without raw posterior or mean vectors.

The full-120 scored pool is retained only as a compact, auditable fixed pool.
It does not enable posterior scoring for any not-yet-selected member subset.
Run/bank binding and raw-posterior audit samples belong to the outer runner.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from .ablation_member_selection import SEMANTICS, SELECTION_ROLE
from .ablation_selector_artifact import (
    make_scored_artifact,
    audit_scored_artifact,
    _parse as _parse_pool,
    _digest,
    _json,
    _require,
    _unpack,
    _matrix,
    _bits,
)

SCHEMA = "bb_native_preselection_capture_v1"
ARRAYS = frozenset(
    (
        "member_decodings_packed",
        "member_valid",
        "member_final_local_index",
        "member_iterations",
        "member_gamma_updates",
        "member_decoder_seconds",
        "member_terminal_posterior_hashes",
    )
)
META = frozenset(
    (
        "schema",
        "global_shot_id",
        "roster_sha256",
        "factory_kind",
        "members",
        "member_output_sha256",
        "full_pool_artifact_sha256",
        "legacy_full_pool_declared_sha256",
        "legacy_hash_scope",
        "member_decoder_seconds",
        "wall_seconds",
        "capture_sha256",
    )
)
OMIT = frozenset(
    (
        "decoding",
        "posterior_ratios",
        "candidate_decodings",
        "candidate_posteriors",
        "fixed_mask",
        "fixed_values",
        "decoded_detectors",
    )
)
RESULT_KEYS = frozenset(
    (
        "global_shot_id",
        "success",
        "candidate_count",
        "candidate_stage_ids",
        "candidate_costs",
        "selected_stage_id",
        "decoding_quality",
        "iterations",
        "max_iter",
        "gamma_updates",
        "prepass_iterations",
        "main_iterations",
        "successful_stage_count",
        "unique_count",
        "executed_leg_count",
        "candidate_iterations",
        "candidate_cumulative_iterations",
        "candidate_gamma_updates",
        "leg_theta_indices",
        "leg_iterations",
        "leg_gamma_updates",
        "invalid_fallback",
    )
)


def _sha(value, name):
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value),
        f"invalid {name}",
    )
    return value


def _uint(value, name):
    _require(type(value) is int and 0 <= value < 2**64, f"invalid {name}")
    return value


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _stable_members(meta, pool, arrays):
    """Hashes exclude timings, local ensemble indices, and unrelated members."""
    pmeta, p, c, _, _, _ = _parse_pool(pool)
    hashes = []
    for i, member in enumerate(meta["members"]):
        rows = np.flatnonzero(p["record_member_ids"] == i)
        candidate = p["record_candidate_indices"][rows]
        info = dict(global_shot_id=meta["global_shot_id"], member=member)
        values = dict(
            fixed_values=p["fixed_values"],
            decoding=arrays["member_decodings_packed"][i],
            valid=arrays["member_valid"][i : i + 1],
            final_local_index=arrays["member_final_local_index"][i : i + 1],
            iterations=arrays["member_iterations"][i : i + 1],
            gamma_updates=arrays["member_gamma_updates"][i : i + 1],
            terminal_posterior_hash=arrays["member_terminal_posterior_hashes"][i],
            candidate_corrections=p["corrections_packed"][candidate],
            candidate_stages=p["record_stage_ids"][rows],
            candidate_posterior_hashes=p["posterior_hashes"][rows],
        )
        hashes.append(_digest(info, values))
    return hashes


def _seal(meta, arrays):
    meta = {k: v for k, v in meta.items() if k != "capture_sha256"}
    meta["capture_sha256"] = _digest(meta, arrays)
    return dict(arrays, metadata=np.frombuffer(_json(meta), dtype=np.uint8).copy())


def make_native_capture(shot):
    """Capture one complete native call; errors/partial calls are not completed shots."""
    pool = make_scored_artifact(shot.view.full)
    pmeta = json.loads(pool["metadata"].tobytes())
    _require(
        pmeta["candidate_pool_view"] == "full"
        and pmeta["vote_unit"] == "native_member",
        "native capture requires full native pool",
    )
    ids = [m.member_id for m in shot.member_cache]
    _require(tuple(ids) == shot.view.member_ids, "native cache/view roster mismatch")
    members, terminal = [], []
    for index, member in enumerate(shot.member_cache):
        fixed = np.asarray(member.fixed_values)
        decoding = np.asarray(member.result["decoding"])
        _require(
            decoding.shape == (shot.view.full.fixed_values.size,)
            and np.all((decoding == 0) | (decoding == 1)),
            "actual member decoding must be a binary vector in original coordinates",
        )
        posterior = np.asarray(member.result["posterior_ratios"], dtype=np.float64)
        _require(
            posterior.shape == fixed.shape
            and not np.any(np.isnan(posterior))
            and np.all(np.isfinite(posterior[fixed == -1]))
            and not np.any(np.isposinf(posterior) & (fixed != 0))
            and not np.any(np.isneginf(posterior) & (fixed != 1)),
            "invalid/nonfinite member terminal posterior",
        )
        _require(
            np.array_equal(np.asarray(member.result["fixed_mask"]), fixed != -1)
            and np.array_equal(
                np.asarray(member.result["fixed_values"])[fixed != -1],
                fixed[fixed != -1],
            ),
            "raw result conditioning differs from member metadata",
        )
        record_indices = np.flatnonzero(
            np.asarray(shot.view.full.record_member_ids) == index
        )
        candidate_indices = np.asarray(
            shot.view.full.record_candidate_indices, dtype=np.int64
        )[record_indices]
        _require(
            np.array_equal(
                np.asarray(member.result["candidate_decodings"]),
                shot.view.full.corrections[candidate_indices],
            ),
            "member candidate outputs differ from full pool",
        )
        raw_posteriors = np.asarray(
            member.result["candidate_posteriors"], dtype=np.float64
        )
        _require(
            raw_posteriors.shape == (len(record_indices), len(fixed)),
            "raw candidate posterior shape",
        )
        _require(
            [
                hashlib.sha256(row.astype("<f8").tobytes()).hexdigest()
                for row in raw_posteriors
            ]
            == [shot.view.full.posterior_hashes[r] for r in record_indices],
            "member candidate posteriors differ from full pool source hashes",
        )
        _require(
            not (set(member.result) - OMIT - RESULT_KEYS),
            "unrecognized native result fields; extend capture schema explicitly",
        )
        _require(
            hashlib.sha256(_json(member.constructor_overrides)).hexdigest()
            == member.constructor_overrides_sha256,
            "constructor hash mismatch",
        )
        members.append(
            dict(
                member_id=member.member_id,
                kind=member.kind,
                seed=int(member.seed),
                constructor_overrides_sha256=member.constructor_overrides_sha256,
                result_summary={
                    k: _plain(v) for k, v in member.result.items() if k not in OMIT
                },
            )
        )
        terminal.append(
            list(
                hashlib.sha256(
                    np.asarray(member.result["posterior_ratios"], dtype="<f8").tobytes()
                ).digest()
            )
        )
        _require(
            np.array_equal(member.fixed_values, shot.view.full.fixed_values),
            "member conditioning differs from full pool",
        )
    arrays = {"pool_" + k: v.copy() for k, v in pool.items()}
    arrays.update(
        member_decodings_packed=np.packbits(
            np.asarray(
                [m.result["decoding"] for m in shot.member_cache], dtype=np.uint8
            ),
            axis=1,
            bitorder="little",
        ),
        member_valid=np.asarray(
            [m.result["success"] for m in shot.member_cache], dtype=bool
        ),
        member_final_local_index=np.asarray(
            [
                -1 if m.final_local_index is None else m.final_local_index
                for m in shot.member_cache
            ],
            dtype="<i8",
        ),
        member_iterations=np.asarray(
            [m.iterations for m in shot.member_cache], dtype="<u8"
        ),
        member_gamma_updates=np.asarray(
            [m.gamma_updates for m in shot.member_cache], dtype="<u8"
        ),
        member_decoder_seconds=np.asarray(
            [m.decoder_seconds for m in shot.member_cache], dtype="<f8"
        ),
        member_terminal_posterior_hashes=np.asarray(terminal, dtype=np.uint8),
    )
    meta = dict(
        schema=SCHEMA,
        global_shot_id=int(shot.global_shot_id),
        roster_sha256=shot.roster_sha256,
        factory_kind=shot.factory_kind,
        members=members,
        full_pool_artifact_sha256=pmeta["artifact_sha256"],
        legacy_full_pool_declared_sha256=hashlib.sha256(
            _json(shot.view.full.to_artifact())
        ).hexdigest(),
        legacy_hash_scope="declaration only; compact artifact cannot reconstruct omitted posterior means",
        member_decoder_seconds=float(shot.member_decoder_seconds),
        wall_seconds=float(shot.wall_seconds),
    )
    meta["member_output_sha256"] = _stable_members(meta, pool, arrays)
    result = _seal(meta, arrays)
    _parse(result)
    return result


def _parse(arrays):
    _require(
        all(
            isinstance(v, np.ndarray) and not v.dtype.hasobject for v in arrays.values()
        ),
        "native capture must contain non-object numpy arrays",
    )
    _require("metadata" in arrays, "missing capture metadata")
    raw = arrays["metadata"]
    _require(
        raw.dtype == np.uint8 and raw.ndim == 1, "capture metadata must be UTF8 uint8"
    )
    try:
        meta = json.loads(raw.tobytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("invalid native capture metadata") from error
    _require(
        isinstance(meta, dict) and set(meta) == META and meta["schema"] == SCHEMA,
        "unsupported native capture metadata",
    )
    pool = {k[5:]: v for k, v in arrays.items() if k.startswith("pool_")}
    _require(
        set(arrays) == {"pool_" + k for k in pool} | ARRAYS | {"metadata"},
        "extra or missing member arrays",
    )
    _require(
        np.array_equal(
            _seal(meta, {k: v for k, v in arrays.items() if k != "metadata"})[
                "metadata"
            ],
            raw,
        ),
        "native capture hash mismatch",
    )
    pmeta, p, c, obs, fallback, _ = _parse_pool(pool)
    _require(
        pmeta["candidate_pool_view"] == "full"
        and pmeta["vote_unit"] == "native_member",
        "capture needs full native pool",
    )
    _require(
        meta["full_pool_artifact_sha256"] == pmeta["artifact_sha256"],
        "compact full pool identity mismatch",
    )
    for name in ("roster_sha256", "legacy_full_pool_declared_sha256", "capture_sha256"):
        _sha(meta[name], name)
    _uint(meta["global_shot_id"], "global shot ID")
    _require(
        meta["factory_kind"]
        in ("default_fresh_rust_decoders", "injected_unverified_factory"),
        "unknown native factory identity",
    )
    _require(
        meta["legacy_hash_scope"]
        == "declaration only; compact artifact cannot reconstruct omitted posterior means",
        "legacy hash provenance scope mismatch",
    )
    members = meta["members"]
    _require(isinstance(members, list) and bool(members), "empty member roster")
    count = len(members)
    ids = []
    for m in members:
        _require(
            set(m)
            == {
                "member_id",
                "kind",
                "seed",
                "constructor_overrides_sha256",
                "result_summary",
            },
            "invalid member metadata",
        )
        _require(
            isinstance(m["member_id"], str) and bool(m["member_id"]),
            "invalid string member ID",
        )
        ids.append(m["member_id"])
        _require(m["kind"] in ("single_trajectory", "multi_leg"), "invalid member kind")
        _uint(m["seed"], "member seed")
        _sha(m["constructor_overrides_sha256"], "constructor hash")
        _require(
            isinstance(m["result_summary"], dict)
            and not (set(m["result_summary"]) - RESULT_KEYS),
            "invalid result summary fields",
        )
    _require(len(set(ids)) == count, "duplicate member IDs")
    for name in ("member_iterations", "member_gamma_updates"):
        _require(
            arrays[name].dtype == np.dtype("<u8") and arrays[name].shape == (count,),
            f"invalid {name}",
        )
    _require(
        arrays["member_final_local_index"].dtype == np.dtype("<i8")
        and arrays["member_final_local_index"].shape == (count,),
        "invalid final local indices",
    )
    _require(
        arrays["member_valid"].dtype == bool
        and arrays["member_valid"].shape == (count,),
        "invalid member valid array",
    )
    seconds = arrays["member_decoder_seconds"]
    _require(
        seconds.dtype == np.dtype("<f8")
        and seconds.shape == (count,)
        and np.all(np.isfinite(seconds))
        and np.all(seconds >= 0),
        "invalid member timing",
    )
    _require(
        arrays["member_terminal_posterior_hashes"].dtype == np.uint8
        and arrays["member_terminal_posterior_hashes"].shape == (count, 32),
        "terminal posterior hash shape",
    )
    for key in ("member_decoder_seconds", "wall_seconds"):
        _require(
            type(meta[key]) is float and math.isfinite(meta[key]) and meta[key] >= 0,
            "invalid shot timing",
        )
    _require(
        meta["member_decoder_seconds"] == sum(float(t) for t in seconds),
        "member timing total mismatch",
    )
    decodings = _unpack(
        arrays["member_decodings_packed"],
        count,
        pmeta["n_variables"],
        "member decoding",
    )
    _require(
        np.all(
            decodings[:, p["fixed_values"] != -1]
            == p["fixed_values"][p["fixed_values"] != -1]
        ),
        "member return violates exact fixed metadata",
    )
    record_members = p["record_member_ids"]
    _require(
        np.all(record_members < count)
        and record_members.tolist() == sorted(record_members.tolist()),
        "native records not grouped by roster order",
    )
    expected_votes = []
    for i, member in enumerate(members):
        summary = member["result_summary"]
        rows = np.flatnonzero(record_members == i)
        valid = bool(arrays["member_valid"][i])
        local = int(arrays["member_final_local_index"][i])
        _require(
            valid == bool(len(rows)), "member success and candidate coverage mismatch"
        )
        if member["kind"] == "single_trajectory":
            _require(len(rows) <= 1, "single trajectory has multiple candidates")
        if valid:
            _require(0 <= local < len(rows), "member final local index out of range")
            r = int(rows[local])
            expected_votes.append(r)
            _require(
                np.array_equal(decodings[i], c[p["record_candidate_indices"][r]]),
                "member return differs from actual final candidate",
            )
            _require(
                np.array_equal(
                    arrays["member_terminal_posterior_hashes"][i],
                    p["posterior_hashes"][r],
                ),
                "selected terminal posterior hash differs from final candidate",
            )
        else:
            _require(local == -1, "invalid member has final candidate index")
        _require(
            type(summary.get("success")) is bool and summary["success"] == valid,
            "result success mismatch",
        )
        for key, actual in (
            ("global_shot_id", meta["global_shot_id"]),
            ("candidate_count", len(rows)),
            ("iterations", int(arrays["member_iterations"][i])),
            ("gamma_updates", int(arrays["member_gamma_updates"][i])),
        ):
            _require(_uint(summary.get(key), key) == actual, f"result {key} mismatch")
        cap = _uint(summary.get("max_iter"), "max_iter")
        _require(
            int(arrays["member_gamma_updates"][i])
            <= int(arrays["member_iterations"][i])
            <= cap,
            "member iteration/update budget violation",
        )
        _require(
            summary.get("candidate_stage_ids") == p["record_stage_ids"][rows].tolist(),
            "member stage IDs mismatch",
        )
        if valid and member["kind"] == "multi_leg":
            _require(
                summary.get("selected_stage_id")
                == int(p["record_stage_ids"][rows[local]]),
                "selected stage differs from actual final record",
            )
    _require(
        p["member_vote_record_indices"].tolist() == expected_votes,
        "native vote/final mapping mismatch",
    )
    if not len(c):
        _require(
            np.array_equal(fallback[0], decodings[0]),
            "empty native pool must preserve first member fallback",
        )
    _require(
        meta["member_output_sha256"] == _stable_members(meta, pool, arrays),
        "stable member output hash mismatch",
    )
    return meta, pool, p, c, obs, decodings


def audit_native_capture(arrays, *, H, O, prior_llrs, syndrome, observable_bias):
    """Audit physical results and mincache inputs, not raw posterior provenance."""
    meta, pool, p, c, obs, decodings = _parse(arrays)
    report = audit_scored_artifact(
        pool,
        H=H,
        O=O,
        prior_llrs=prior_llrs,
        syndrome=syndrome,
        observable_bias=observable_bias,
    )
    h = _matrix(H, decodings.shape[1], "H")
    target = _bits(syndrome, h.shape[0], "syndrome")
    valid = np.all((h @ decodings.T).T % 2 == target, axis=1)
    _require(
        np.array_equal(valid, arrays["member_valid"]),
        "member physical validity mismatch",
    )
    # Actual generator Q may differ from reference fsum in its last bits.
    for i, member in enumerate(meta["members"]):
        rows = np.flatnonzero(p["record_member_ids"] == i)
        summary = member["result_summary"]
        q = summary.get("decoding_quality")
        _require(
            type(q) in (int, float) and math.isfinite(q),
            "nonfinite actual member quality",
        )
        if len(rows):
            local = int(arrays["member_final_local_index"][i])
            costs = (
                summary.get("candidate_costs") if member["kind"] == "multi_leg" else [q]
            )
            _require(
                isinstance(costs, list)
                and len(costs) == len(rows)
                and all(type(v) in (int, float) and math.isfinite(v) for v in costs),
                "invalid actual member costs",
            )
            _require(
                local == min(range(len(costs)), key=lambda j: (costs[j], j))
                and q == costs[local],
                "actual return is not first generator minimum",
            )
            for cost, r in zip(costs, rows):
                _require(
                    math.isclose(
                        cost,
                        p["prior_costs"][p["record_candidate_indices"][r]],
                        rel_tol=1e-10,
                        abs_tol=1e-8,
                    ),
                    "generator/reference Q disagreement",
                )
    return dict(
        valid=True,
        scope="native preselection physical outputs and minimum cache",
        posterior_pooling_verified=False,
        decoder_trajectory_verified=False,
        bank_run_binding_verified=False,
        legacy_full_pool_hash_verified=False,
        full_pool_artifact_sha256=meta["full_pool_artifact_sha256"],
        member_output_sha256=meta["member_output_sha256"],
        posterior_source_scope=report["scope"],
    )


def selection_rows_from_capture(arrays, *, sample_sha256, sample_role):
    """Reference min-Q rows; their source is the compact pool, not legacy JSON."""
    _sha(sample_sha256, "sample SHA256")
    _require(
        sample_role == SELECTION_ROLE,
        "member selection requires structure_member_selection role",
    )
    meta, _, p, _, obs, _ = _parse(arrays)
    rows = []
    for i, member in enumerate(meta["members"]):
        records = np.flatnonzero(p["record_member_ids"] == i).tolist()
        chosen = (
            min(
                records,
                key=lambda r: p["prior_costs"][p["record_candidate_indices"][r]],
            )
            if records
            else None
        )
        candidate = None if chosen is None else p["record_candidate_indices"][chosen]
        rows.append(
            dict(
                member_id=member["member_id"],
                shot_id=meta["global_shot_id"],
                sample_sha256=sample_sha256,
                sample_role=sample_role,
                cache_semantics=SEMANTICS,
                valid=candidate is not None,
                prior_cost=(
                    0.0 if candidate is None else float(p["prior_costs"][candidate])
                ),
                observables=(
                    [0] * obs.shape[1] if candidate is None else obs[candidate].tolist()
                ),
                iterations=int(arrays["member_iterations"][i]),
                constructor_overrides_sha256=member["constructor_overrides_sha256"],
                source_pool_sha256=meta["full_pool_artifact_sha256"],
                native_roster_sha256=meta["roster_sha256"],
                reference_record_index=chosen,
            )
        )
    return rows
