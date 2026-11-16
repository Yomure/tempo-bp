"""Fixed-roster, fixed-temperature selector scores, without posterior vectors.

NPZ callers must use allow_pickle=False. Checksums detect changed bytes; they
are not a proof of posterior origin. Full origin checks require raw_records.
No new member subset or temperature can be evaluated from this artifact.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from .ablation_selectors import PreparedPool, SelectionResult, SELECTORS, prepare_pool

SCHEMA = "bb_fixed_selector_scores_v1"
DERIVATION = (
    "member_first_unique_mean_then_equal_member_mean_then_Rbar_div_T_then_fsum_v1"
)
INDICES = (
    "record_candidate_indices",
    "record_member_ids",
    "record_stage_ids",
    "member_ids",
    "member_unique_counts",
    "view_record_indices",
    "pool_indices",
    "member_vote_record_indices",
    "free_indices",
)
FIELDS = frozenset(
    (
        *INDICES,
        "corrections_packed",
        "observables_packed",
        "prior_costs",
        "posterior_costs",
        "fixed_values",
        "posterior_hashes",
        "fallback_correction_packed",
        "fallback_observables_packed",
    )
)
META = frozenset(
    (
        "schema",
        "n_variables",
        "n_observables",
        "vote_unit",
        "candidate_pool_view",
        "posterior_source_view",
        "posterior_temperature",
        "posterior_score_derivation",
        "posterior_rbar_sha256",
        "posterior_source_sha256",
        "artifact_sha256",
    )
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(metadata, arrays):
    hasher = hashlib.sha256(_json(metadata))
    for name, value in sorted(arrays.items()):
        hasher.update(_json([name, value.dtype.str, list(value.shape)]))
        hasher.update(value.tobytes(order="C"))
    return hasher.hexdigest()


def _seal(metadata, arrays):
    """Construct self hashes; structural and mathematical checks are separate."""
    meta = {
        k: v
        for k, v in metadata.items()
        if k not in ("artifact_sha256", "posterior_source_sha256")
    }
    source_meta = {k: v for k, v in meta.items() if k != "candidate_pool_view"}
    source_arrays = {
        k: v
        for k, v in arrays.items()
        if k not in ("view_record_indices", "pool_indices")
    }
    meta["posterior_source_sha256"] = _digest(source_meta, source_arrays)
    meta["artifact_sha256"] = _digest(meta, arrays)
    return dict(arrays, metadata=np.frombuffer(_json(meta), dtype=np.uint8).copy())


def make_scored_artifact(pool: PreparedPool) -> dict[str, np.ndarray]:
    """Capture exact CPU reference scores for this already-fixed combination."""
    from .ablation_selectors import posterior_candidate_costs

    # The public helper validates the full reference pool before computing Q.
    post = posterior_candidate_costs(pool)
    arrays = {name: np.asarray(getattr(pool, name), dtype="<i8") for name in INDICES}
    arrays.update(
        corrections_packed=np.packbits(pool.corrections, axis=1, bitorder="little"),
        observables_packed=np.packbits(pool.observables, axis=1, bitorder="little"),
        prior_costs=np.asarray(pool.prior_costs, dtype="<f8").copy(),
        posterior_costs=np.asarray(post, dtype="<f8").copy(),
        fixed_values=np.asarray(pool.fixed_values, dtype=np.int8).copy(),
        posterior_hashes=np.array(
            [list(bytes.fromhex(s)) for s in pool.posterior_hashes], dtype=np.uint8
        ).reshape(-1, 32),
    )
    for name, length in (
        ("fallback_correction", pool.fixed_values.size),
        ("fallback_observables", pool.observables.shape[1]),
    ):
        value = getattr(pool, name)
        arrays[name + "_packed"] = (
            np.empty((0, (length + 7) // 8), dtype=np.uint8)
            if value is None
            else np.packbits(value.reshape(1, -1), axis=1, bitorder="little")
        )
    meta = dict(
        schema=SCHEMA,
        n_variables=pool.fixed_values.size,
        n_observables=pool.observables.shape[1],
        vote_unit=pool.vote_unit,
        candidate_pool_view=pool.candidate_pool_view,
        posterior_source_view=pool.posterior_source_view,
        posterior_temperature=float(pool.posterior_temperature),
        posterior_score_derivation=DERIVATION,
        posterior_rbar_sha256=hashlib.sha256(
            np.asarray(pool.rbar_free, dtype="<f8").tobytes()
        ).hexdigest(),
    )
    result = _seal(meta, arrays)
    _parse(result)
    return result


def _unpack(array, rows, width, name):
    _require(
        array.dtype == np.uint8 and array.shape == (rows, (width + 7) // 8),
        f"invalid packed shape/dtype: {name}",
    )
    bits = np.unpackbits(array, axis=1, bitorder="little")
    _require(not np.any(bits[:, width:]), f"nonzero padding: {name}")
    return bits[:, :width].copy()


def _parse(arrays):
    _require(set(arrays) == FIELDS | {"metadata"}, "unexpected/missing artifact arrays")
    _require(
        all(
            isinstance(a, np.ndarray) and not a.dtype.hasobject for a in arrays.values()
        ),
        "artifact must contain non-object numpy arrays",
    )
    raw = arrays["metadata"]
    _require(
        raw.dtype == np.uint8 and raw.ndim == 1, "metadata must be UTF8 uint8 vector"
    )
    try:
        meta = json.loads(raw.tobytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("invalid metadata JSON") from error
    _require(
        isinstance(meta, dict) and set(meta) == META, "unexpected/missing metadata"
    )
    _require(
        meta["schema"] == SCHEMA and meta["posterior_score_derivation"] == DERIVATION,
        "unsupported score schema/derivation",
    )
    for name in ("posterior_rbar_sha256", "posterior_source_sha256", "artifact_sha256"):
        value = meta[name]
        _require(
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            f"invalid {name}",
        )
    data = {k: arrays[k] for k in FIELDS}
    _require(
        np.array_equal(_seal(meta, data)["metadata"], raw),
        "artifact/source hash or noncanonical metadata mismatch",
    )
    n, k = meta["n_variables"], meta["n_observables"]
    _require(
        type(n) is int and n > 0 and type(k) is int and k >= 0, "invalid dimensions"
    )
    t = meta["posterior_temperature"]
    _require(
        type(t) is float and math.isfinite(t) and t > 0, "invalid fixed temperature"
    )
    _require(
        meta["vote_unit"] in ("native_member", "relay_stage")
        and meta["posterior_source_view"] == "full",
        "unsupported source/voting identity",
    )
    _require(
        meta["candidate_pool_view"] in ("full", "member_final"),
        "unsupported candidate view",
    )
    for name in INDICES:
        _require(
            data[name].dtype == np.dtype("<i8")
            and data[name].ndim == 1
            and np.all(data[name] >= 0),
            f"invalid integer indices: {name}",
        )
    for name in ("prior_costs", "posterior_costs"):
        _require(
            data[name].dtype == np.dtype("<f8")
            and data[name].ndim == 1
            and np.all(np.isfinite(data[name])),
            f"invalid/nonfinite {name}",
        )
    count = len(data["prior_costs"])
    _require(data["posterior_costs"].shape == (count,), "posterior score shape")
    c = _unpack(data["corrections_packed"], count, n, "correction")
    obs = _unpack(data["observables_packed"], count, k, "observable")
    _require(len({r.tobytes() for r in c}) == count, "duplicate global correction")
    fixed = data["fixed_values"]
    _require(
        fixed.dtype == np.int8
        and fixed.shape == (n,)
        and np.all(np.isin(fixed, [-1, 0, 1])),
        "invalid fixed metadata",
    )
    _require(
        np.array_equal(data["free_indices"], np.flatnonzero(fixed == -1)),
        "free indices disagree with fixed metadata",
    )
    _require(
        np.all(c[:, fixed != -1] == fixed[fixed != -1]),
        "candidate violates fixed metadata",
    )
    record = data["record_candidate_indices"].tolist()
    members, stages = (
        data["record_member_ids"].tolist(),
        data["record_stage_ids"].tolist(),
    )
    mids = data["member_ids"].tolist()
    _require(len(record) == len(members) == len(stages), "record lengths disagree")
    _require(len(set(zip(members, stages))) == len(record), "duplicate member stage")
    _require(
        list(dict.fromkeys(record)) == list(range(count)),
        "candidate discovery order/range mismatch",
    )
    _require(list(dict.fromkeys(members)) == mids, "member discovery order mismatch")
    counts = [
        len({c for c, m in zip(record, members) if m == member}) for member in mids
    ]
    _require(
        data["member_unique_counts"].tolist() == counts, "member unique counts mismatch"
    )
    _require(
        data["posterior_hashes"].dtype == np.uint8
        and data["posterior_hashes"].shape == (len(record), 32),
        "raw posterior hash shape/dtype",
    )
    view, pool, votes = (
        data[name].tolist()
        for name in (
            "view_record_indices",
            "pool_indices",
            "member_vote_record_indices",
        )
    )
    _require(
        view == sorted(set(view)) and all(i < len(record) for i in view),
        "invalid view indices",
    )
    _require(
        pool == sorted({record[i] for i in view}), "pool indices disagree with view"
    )
    if meta["candidate_pool_view"] == "full":
        _require(view == list(range(len(record))), "full view missing records")
    else:
        _require(
            len(view) == len(mids) and {members[i] for i in view} == set(mids),
            "member-final requires one record per valid member",
        )
    if meta["vote_unit"] == "native_member":
        _require(all(i < len(record) for i in votes), "vote index out of range")
        _require(
            [members[i] for i in votes] == mids,
            "vote requires one record per valid member in order",
        )
        _require(all(record[i] in pool for i in votes), "vote outside candidate view")
    else:
        _require(not votes and len(mids) <= 1, "Relay voting/posterior member mismatch")
    fallback = _unpack(
        data["fallback_correction_packed"], int(count == 0), n, "fallback correction"
    )
    fallback_obs = _unpack(
        data["fallback_observables_packed"], int(count == 0), k, "fallback observable"
    )
    return meta, data, c, obs, fallback, fallback_obs


def replay_scored_artifact(arrays):
    """Recompute fixed-condition selectors; no decoder, truth or posterior input."""
    meta, data, c, obs, fallback, fallback_obs = _parse(arrays)
    if not len(c):
        return {
            name: SelectionResult(
                name, fallback[0].copy(), fallback_obs[0].copy(), False, None, None, {}
            )
            for name in SELECTORS
        }
    groups = {}
    for i in data["pool_indices"].tolist():
        groups.setdefault(tuple(int(x) for x in obs[i]), []).append(i)
    prior = data["prior_costs"]
    representatives = {
        cls: min(ids, key=lambda i: (prior[i], i)) for cls, ids in groups.items()
    }
    votes = dict.fromkeys(groups, 0.0)
    voting_records = (
        data["member_vote_record_indices"]
        if meta["vote_unit"] == "native_member"
        else data["view_record_indices"]
    )
    for record in voting_records:
        i = data["record_candidate_indices"][record]
        votes[tuple(int(x) for x in obs[i])] += 1.0
    class_scores = dict(
        minimum={cls: -float(prior[i]) for cls, i in representatives.items()},
        class_vote=votes,
    )
    for name, costs in (
        ("prior_class_mass", prior),
        ("posterior_class_mass", data["posterior_costs"]),
    ):
        class_scores[name] = {
            cls: float(logsumexp(-costs[ids])) for cls, ids in groups.items()
        }
    results = {}
    for name, scores in class_scores.items():
        _require(
            all(math.isfinite(v) for v in scores.values()), "nonfinite class scores"
        )
        winner = min(
            groups,
            key=lambda cls: (
                -scores[cls],
                prior[representatives[cls]],
                representatives[cls] if name == "minimum" else groups[cls][0],
            ),
        )
        i = representatives[winner]
        results[name] = SelectionResult(
            name, c[i].copy(), obs[i].copy(), True, i, float(prior[i]), scores
        )
    return results


def _matrix(value, width, name):
    if sparse.issparse(value):
        _require(
            value.has_canonical_format and np.all(value.data == 1),
            f"{name} must be canonical binary sparse matrix",
        )
        result = value.tocsr(copy=True)
    else:
        raw = np.asarray(value)
        _require(
            raw.ndim == 2 and np.all((raw == 0) | (raw == 1)),
            f"{name} must be binary matrix",
        )
        result = sparse.csr_matrix(raw)
    _require(result.shape[1] == width, f"{name} width mismatch")
    return result


def _bits(value, width, name):
    raw = np.asarray(value)
    _require(
        raw.shape == (width,) and np.all((raw == 0) | (raw == 1)), f"invalid {name}"
    )
    return raw.astype(np.uint8)


def _fixed(h, target):
    rows = [set(h.indices[h.indptr[r] : h.indptr[r + 1]]) for r in range(h.shape[0])]
    neighbors = [set() for _ in range(h.shape[1])]
    for r, cols in enumerate(rows):
        for col in cols:
            neighbors[col].add(r)
    todo = deque(r for r, cols in enumerate(rows) if len(cols) == 1)
    residual = target.copy()
    fixed = np.full(h.shape[1], -1, dtype=np.int8)
    while todo:
        r = todo.popleft()
        if len(rows[r]) != 1:
            continue
        col = next(iter(rows[r]))
        fixed[col] = residual[r]
        for neighbor in sorted(neighbors[col]):
            rows[neighbor].remove(col)
            residual[neighbor] ^= fixed[col]
            if len(rows[neighbor]) == 1:
                todo.append(neighbor)
    return fixed


def audit_scored_artifact(
    arrays, *, H, O, prior_llrs, syndrome, observable_bias, raw_records=None
):
    """Verify real physical inputs; optional raw records also verify pooling.

    Without raw records, q_post/source hashes remain assertions by the producer.
    Even a raw-record match does not independently prove the decoder trajectory.
    """
    meta, data, c, obs, fallback, fallback_obs = _parse(arrays)
    n, k = meta["n_variables"], meta["n_observables"]
    h, o = _matrix(H, n, "H"), _matrix(O, n, "O")
    _require(o.shape[0] == k, "O observable dimension mismatch")
    target = _bits(syndrome, h.shape[0], "syndrome")
    bias = _bits(observable_bias, k, "observable bias")
    fixed = _fixed(h, target)
    _require(
        np.array_equal(fixed, data["fixed_values"]),
        "exact conditioning metadata mismatch",
    )
    prior = np.asarray(prior_llrs, dtype=np.float64)
    _require(prior.shape == (n,) and not np.any(np.isnan(prior)), "invalid prior LLRs")
    _require(
        np.all(np.isfinite(prior[fixed == -1]))
        and not np.any(np.isposinf(prior) & (fixed != 0))
        and not np.any(np.isneginf(prior) & (fixed != 1)),
        "prior infinity contradicts exact constraints",
    )
    _require(np.all((h @ c.T).T % 2 == target), "candidate is syndrome-invalid")
    _require(
        np.array_equal(((o @ c.T).T % 2).astype(np.uint8) ^ bias, obs),
        "candidate observable mismatch",
    )
    constant = math.fsum(float(x) for x in prior[(fixed == 1) & np.isfinite(prior)])
    scores = np.array(
        [
            math.fsum(
                [
                    constant,
                    *(float(prior[j]) for j in np.flatnonzero(row & (fixed == -1))),
                ]
            )
            for row in c
        ],
        dtype=np.float64,
    )
    _require(np.array_equal(scores, data["prior_costs"]), "prior Q mismatch")
    if not len(c):
        _require(
            not np.array_equal(h @ fallback[0] % 2, target),
            "fallback must remain syndrome-invalid",
        )
        _require(
            np.array_equal(
                (o @ fallback[0] % 2).astype(np.uint8) ^ bias, fallback_obs[0]
            ),
            "fallback observable mismatch",
        )
    selections = replay_scored_artifact(arrays)
    if raw_records is not None:
        pool = prepare_pool(
            raw_records,
            prior_llrs=prior,
            observable_matrix=o,
            check_matrix=h,
            syndrome=target,
            fixed_values=fixed,
            fallback_correction=fallback[0] if not len(c) else None,
            observable_bias=bias,
            vote_unit=meta["vote_unit"],
            candidate_pool_view=meta["candidate_pool_view"],
            final_record_indices=(
                data["view_record_indices"]
                if meta["candidate_pool_view"] == "member_final"
                else None
            ),
            member_vote_record_indices=(
                data["member_vote_record_indices"]
                if meta["vote_unit"] == "native_member"
                else None
            ),
            posterior_temperature=meta["posterior_temperature"],
        )
        expected = make_scored_artifact(pool)
        _require(
            all(np.array_equal(expected[name], arrays[name]) for name in expected),
            "raw posterior/source reconstruction mismatch",
        )
    return dict(
        valid=True,
        scope="fixed roster and fixed temperature selector scores",
        posterior_pooling_verified=raw_records is not None,
        decoder_trajectory_verified=False,
        arbitrary_subsets_supported=False,
        temperature_retuning_supported=False,
        posterior_source_sha256=meta["posterior_source_sha256"],
        selections=selections,
    )
