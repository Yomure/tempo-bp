"""Development-only roster selection from frozen reference-minimum caches.

Truth is used only by select_member_rosters, never by the runtime selector or
selection_rows_from_native. No decoder is constructed or executed here.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping, Sequence

import numpy as np

from .ablation_grid import ROLES

SELECTION_ROLE = "structure_member_selection"


def _role(value):
    if value not in ROLES or value != SELECTION_ROLE:
        raise ValueError("member selection requires structure_member_selection role")
    return value


SEMANTICS = "reference_minimum_fsum_member_first_discovery_v1"


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _sha(value, name):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA256")
    return value


def _uint(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= int(value) < 2**64
    ):
        raise ValueError(f"{name} must be uint64")
    return int(value)


def _ids(values, name):
    values = tuple(values)
    if (
        not values
        or any(not isinstance(v, str) or not v for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{name} must contain nonempty unique IDs")
    return values


def _shots(values):
    values = tuple(_uint(v, "shot ID") for v in values)
    if not values or len(set(values)) != len(values):
        raise ValueError("shot IDs must be nonempty and unique")
    return values


def selection_rows_from_native(
    shot, *, sample_sha256: str, sample_role: str
) -> list[dict]:
    """One trusted cache row per member, using the actual full PreparedPool.

    This deliberately does not use the Rust-selected vote candidate or its
    accumulated cost. Reference pool costs are math.fsum costs; exact ties use
    each member's own first record. Invalid Q/observable placeholders are zero
    and are always excluded by valid, never substituted for nonfinite valid Q.
    """
    _sha(sample_sha256, "sample_sha256")
    _role(sample_role)
    pool = shot.view.full
    # Roundtrip invokes the selector artifact's dimension/score validation.
    artifact = pool.to_artifact()
    type(pool).from_artifact(artifact)
    if pool.candidate_pool_view != "full":
        raise ValueError("member selection requires a full-trajectory pool")
    if tuple(m.member_id for m in shot.member_cache) != shot.view.member_ids:
        raise ValueError("native full view and cache roster differ")
    source = _hash(artifact)
    result = []
    for member_index, member in enumerate(shot.member_cache):
        records = [r for r, m in enumerate(pool.record_member_ids) if m == member_index]
        chosen = (
            min(
                records,
                key=lambda r: pool.prior_costs[pool.record_candidate_indices[r]],
            )
            if records
            else None
        )
        candidate = None if chosen is None else pool.record_candidate_indices[chosen]
        q = 0.0 if candidate is None else float(pool.prior_costs[candidate])
        if not np.isfinite(q):
            raise ValueError("nonfinite reference minimum prior cost")
        result.append(
            dict(
                member_id=member.member_id,
                shot_id=_uint(shot.global_shot_id, "shot ID"),
                sample_sha256=sample_sha256,
                sample_role=sample_role,
                cache_semantics=SEMANTICS,
                valid=candidate is not None,
                prior_cost=q,
                observables=(
                    np.zeros(pool.observables.shape[1], dtype=np.uint8)
                    if candidate is None
                    else pool.observables[candidate]
                ).tolist(),
                iterations=_uint(member.iterations, "iterations"),
                constructor_overrides_sha256=member.constructor_overrides_sha256,
                source_pool_sha256=source,
                native_roster_sha256=shot.roster_sha256,
                reference_record_index=chosen,
            )
        )
    return result


def cache_member_rows(
    rows: Iterable[Mapping],
    *,
    member_id: str,
    shot_ids: Sequence[int],
    sample_sha256: str,
    sample_role: str,
) -> dict:
    """Transpose one member's streamed rows into an identity-bound small cache."""
    _ids([member_id], "member ID")
    ids = _shots(shot_ids)
    _sha(sample_sha256, "sample_sha256")
    _role(sample_role)
    lookup = {}
    for raw in rows:
        row = dict(raw)
        shot = _uint(row["shot_id"], "shot ID")
        if (
            row["member_id"] != member_id
            or row.get("sample_role") != sample_role
            or row["sample_sha256"] != sample_sha256
            or row["cache_semantics"] != SEMANTICS
        ):
            raise ValueError("row member, sample bank, or selector semantics mismatch")
        if shot in lookup:
            raise ValueError("duplicate member shot")
        _sha(row["source_pool_sha256"], "source_pool_sha256")
        _sha(row["native_roster_sha256"], "native_roster_sha256")
        _sha(row["constructor_overrides_sha256"], "constructor_overrides_sha256")
        lookup[shot] = row
    if set(lookup) != set(ids):
        raise ValueError("member cache does not cover the complete shot bank")
    ordered = [lookup[s] for s in ids]
    identities = {
        (r["constructor_overrides_sha256"], r["native_roster_sha256"]) for r in ordered
    }
    if len(identities) != 1:
        raise ValueError("member identity changed inside the bank")
    result = dict(
        member_id=member_id,
        shot_ids=list(ids),
        sample_sha256=sample_sha256,
        sample_role=sample_role,
        cache_semantics=SEMANTICS,
        constructor_overrides_sha256=ordered[0]["constructor_overrides_sha256"],
        native_roster_sha256=ordered[0]["native_roster_sha256"],
        source_sha256=_hash(ordered),
        source_pool_sequence_sha256=_hash([r["source_pool_sha256"] for r in ordered]),
    )
    for name in ("valid", "prior_cost", "observables", "iterations"):
        result[name] = [r[name] for r in ordered]
    result["cache_sha256"] = _hash(result)
    return result


def _validate_cache(raw, ids, sample, width):
    _role(raw.get("sample_role"))
    member = dict(raw)
    if (
        _hash({k: v for k, v in member.items() if k != "cache_sha256"})
        != member["cache_sha256"]
    ):
        raise ValueError("member cache content hash mismatch")
    if (
        _shots(member["shot_ids"]) != ids
        or member["sample_sha256"] != sample
        or member["cache_semantics"] != SEMANTICS
    ):
        raise ValueError(
            "member cache uses different shots, bank, or minimum semantics"
        )
    for key in (
        "constructor_overrides_sha256",
        "source_sha256",
        "source_pool_sequence_sha256",
        "native_roster_sha256",
    ):
        _sha(member[key], key)
    count = len(ids)
    valid = np.asarray(member["valid"])
    q = np.asarray(member["prior_cost"], dtype=np.float64)
    obs = np.asarray(member["observables"])
    iterations = np.asarray(
        [_uint(x, "iterations") for x in member["iterations"]], dtype=np.uint64
    )
    if (
        valid.shape != (count,)
        or valid.dtype != np.bool_
        or q.shape != (count,)
        or not np.all(np.isfinite(q))
    ):
        raise ValueError("invalid validity or nonfinite reference Q cache")
    if (
        obs.shape != (count, width)
        or not np.all((obs == 0) | (obs == 1))
        or iterations.shape != (count,)
    ):
        raise ValueError("invalid observable or iteration cache")
    if np.any(q[~valid] != 0.0) or np.any(obs[~valid] != 0):
        raise ValueError("invalid rows must use declared zero placeholders")
    return dict(
        id=member["member_id"],
        valid=valid,
        q=q,
        obs=obs.astype(np.uint8),
        total_iterations=sum(map(int, iterations)),
        identity={
            k: member[k]
            for k in (
                "member_id",
                "constructor_overrides_sha256",
                "source_sha256",
                "source_pool_sequence_sha256",
                "cache_sha256",
                "native_roster_sha256",
            )
        },
    )


def select_member_rosters(
    members: Sequence[Mapping],
    *,
    truth,
    shot_ids: Sequence[int],
    sample_sha256: str,
    sample_role: str,
    expected_member_ids: Sequence[str],
    random_seed: int,
    retain: int = 30,
    prefix_sizes=(1, 5, 10, 20, 30),
    pool_size: int = 120,
) -> dict:
    """Freeze random/ranked/greedy rosters using development truth only.

    Member order is discovery order. A newly appended member replaces an
    existing valid minimum iff its reference Q is strictly smaller. Greedy
    evaluates every remaining member and continues even if all gains are zero
    or negative; ties use total work of all members, then fixed member ID.
    """
    ids = _shots(shot_ids)
    expected = _ids(expected_member_ids, "expected members")
    _sha(sample_sha256, "sample_sha256")
    _role(sample_role)
    seed = _uint(random_seed, "random_seed")
    retain = _uint(retain, "retain")
    size = _uint(pool_size, "pool_size")
    if len(expected) != size or not 0 < retain <= size:
        raise ValueError("pool size or retained size disagrees with declared roster")
    prefixes = tuple(_uint(n, "prefix size") for n in prefix_sizes)
    if (
        not prefixes
        or prefixes != tuple(sorted(set(prefixes)))
        or any(n == 0 or n > retain for n in prefixes)
    ):
        raise ValueError("invalid prefix sizes")
    observed = _ids([m["member_id"] for m in members], "cache members")
    if set(observed) != set(expected):
        raise ValueError("member caches do not cover declared roster")
    truth = np.asarray(truth)
    if (
        truth.ndim != 2
        or truth.shape[0] != len(ids)
        or truth.shape[1] == 0
        or not np.all((truth == 0) | (truth == 1))
    ):
        raise ValueError("truth must be a binary matrix covering every shot")
    truth = truth.astype(np.uint8)
    caches = {
        m["member_id"]: _validate_cache(m, ids, sample_sha256, truth.shape[1])
        for m in members
    }
    if (
        len({c["identity"]["source_pool_sequence_sha256"] for c in caches.values()})
        != 1
    ):
        raise ValueError(
            "members originate from different per-shot full pool artifacts"
        )
    if len({c["identity"]["native_roster_sha256"] for c in caches.values()}) != 1:
        raise ValueError("member caches come from different frozen native rosters")

    def empty():
        return (
            np.zeros(len(ids), dtype=bool),
            np.zeros(len(ids)),
            np.zeros_like(truth),
        )

    def append(state, member):
        valid, q, obs = (a.copy() for a in state)
        c = caches[member]
        replace = c["valid"] & (~valid | (c["q"] < q))
        valid[replace] = True
        q[replace] = c["q"][replace]
        obs[replace] = c["obs"][replace]
        return valid, q, obs

    def strict(state):
        return int(np.count_nonzero(~state[0] | np.any(state[2] != truth, axis=1)))

    single = {key: strict(append(empty(), key)) for key in expected}
    fixed_ids = sorted(expected)
    rng = np.random.Generator(np.random.PCG64(seed))
    random_order = list(rng.permutation(fixed_ids))
    rank_order = sorted(
        expected, key=lambda k: (single[k], caches[k]["total_iterations"], k)
    )
    groups = {}
    for method, order in (
        ("random", random_order),
        ("single_quality_rank", rank_order),
        ("greedy", None),
    ):
        selected = []
        state = empty()
        before = len(ids)
        work = 0
        steps = []
        snapshots = {}
        for step in range(retain):
            if order is None:
                objectives = []
                for key in fixed_ids:
                    if key not in selected:
                        objectives.append(
                            dict(
                                member_id=key,
                                strict=strict(append(state, key)),
                                total_iterations=work + caches[key]["total_iterations"],
                            )
                        )
                winner = min(
                    objectives,
                    key=lambda r: (r["strict"], r["total_iterations"], r["member_id"]),
                )
                key = winner["member_id"]
            else:
                key = str(order[step])
                objectives = None
            state = append(state, key)
            after = strict(state)
            work += caches[key]["total_iterations"]
            selected.append(key)
            steps.append(
                dict(
                    step=step + 1,
                    member_id=key,
                    strict_before=before,
                    strict_after=after,
                    strict_reduction=before - after,
                    total_iterations=work,
                    nonpositive_gain=after >= before,
                    evaluated_candidates=objectives,
                )
            )
            before = after
            if step + 1 in prefixes:
                snapshots[str(step + 1)] = dict(
                    member_ids=selected.copy(),
                    strict=after,
                    shots=len(ids),
                    strict_rate=after / len(ids),
                    total_iterations=work,
                )
        groups[method] = dict(member_ids=selected, steps=steps, prefixes=snapshots)
    manifest = dict(
        schema="bb_member_selection_v1",
        scope="development_selection_only",
        selector=SEMANTICS,
        sample_sha256=sample_sha256,
        sample_role=sample_role,
        shot_ids_sha256=_hash(list(ids)),
        shots=len(ids),
        truth_sha256=hashlib.sha256(truth.tobytes()).hexdigest(),
        truth_shape=list(truth.shape),
        pool_size=size,
        retain=retain,
        prefix_sizes=list(prefixes),
        random_seed=seed,
        random_algorithm="numpy.random.Generator(PCG64).permutation(sorted_member_ids)",
        numpy_version=np.__version__,
        member_identities=[caches[k]["identity"] for k in fixed_ids],
        single_strict=single,
        rosters=groups,
        criterion=[
            "combined_strict",
            "sum_all_selected_member_iterations",
            "member_id",
        ],
        invalid_policy="strict failure; zero Q/observable placeholders excluded by valid",
        tie_policy="strictly_lower_Q_replaces; otherwise first member in frozen roster",
        global_optimum_claim=False,
        limitation="Training heuristic; no independent confirmation or decoder execution performed",
    )
    manifest["manifest_sha256"] = _hash(manifest)
    return manifest
