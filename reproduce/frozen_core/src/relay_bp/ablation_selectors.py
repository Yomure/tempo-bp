"""CPU reference selectors for the BB ablation protocol, sections 6 and 8.

Input records are successful stages in a frozen discovery order, never truth
labels. Posterior pooling always uses the complete trajectory, including when
``candidate_pool_view='member_final'`` restricts the scoring candidates.
``PreparedPool.to_artifact`` retains the data needed to rerun every selector
without decoding. It does not establish the provenance of the raw posteriors;
that requires the separately retained raw audit subset or decoder replay.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Iterable

import numpy as np
from scipy import sparse
from scipy.special import logsumexp


SELECTORS = ("minimum", "class_vote", "prior_class_mass", "posterior_class_mass")


def _binary(value: Any, length: int, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (length,) or not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must be a binary vector of length {length}")
    return np.array(array, dtype=np.uint8, copy=True)


def _matrix(value: Any, columns: int, name: str):
    matrix = sparse.csr_matrix(value) if sparse.issparse(value) else np.asarray(value)
    values = matrix.data if sparse.issparse(matrix) else matrix
    if matrix.ndim != 2 or matrix.shape[1] != columns:
        raise ValueError(f"{name} must have {columns} columns")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} must be binary")
    return matrix.astype(np.int64)


def _gf2(matrix: Any, vector: np.ndarray) -> np.ndarray:
    return np.asarray(matrix @ vector).reshape(-1).astype(np.uint8) % 2


def _identifier(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a nonnegative integer")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _mean(rows: list[np.ndarray], name: str) -> np.ndarray:
    # Divide before summing to avoid overflow for large finite LLRs. This
    # deliberately fixes member/stage reduction order to first discovery.
    total = np.zeros_like(rows[0], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for row in rows:
            total += row / len(rows)
    if not np.all(np.isfinite(total)):
        raise ValueError(f"{name} produced nonfinite free-variable LLRs")
    return total


@dataclass(frozen=True)
class CandidateRecord:
    member_id: int
    stage_id: int
    correction: Any
    posterior: Any


@dataclass(frozen=True)
class SelectionResult:
    selector: str
    correction: np.ndarray
    observables: np.ndarray
    success: bool
    candidate_index: int | None
    prior_cost: float | None
    class_scores: dict[tuple[int, ...], float]


@dataclass(frozen=True)
class PreparedPool:
    """Validated candidates and selector-recomputable sufficient quantities.

    Candidate indices refer to globally unique full-trajectory corrections in
    first discovery order. ``record_*`` retains multiplicity for stage voting;
    it never gives duplicate corrections extra prior/posterior class mass.
    ``member_means`` can be cached for later native member-subset selection.
    Infinite fixed-variable prior contributions are a common class constant
    and are omitted. Finite fixed-variable prior contributions are retained.
    """

    corrections: np.ndarray
    observables: np.ndarray
    prior_costs: np.ndarray
    prior_llrs_free: np.ndarray
    prior_constant: float
    fixed_values: np.ndarray
    free_indices: np.ndarray
    record_candidate_indices: tuple[int, ...]
    record_member_ids: tuple[int, ...]
    record_stage_ids: tuple[int, ...]
    posterior_hashes: tuple[str, ...]
    member_ids: tuple[int, ...]
    member_unique_counts: tuple[int, ...]
    member_means: np.ndarray
    rbar_free: np.ndarray
    view_record_indices: tuple[int, ...]
    pool_indices: tuple[int, ...]
    member_vote_record_indices: tuple[int, ...]
    vote_unit: str
    candidate_pool_view: str
    posterior_source_view: str
    posterior_temperature: float
    fallback_correction: np.ndarray | None
    fallback_observables: np.ndarray | None

    def to_artifact(self) -> dict[str, Any]:
        """Return JSON-safe fields; corrections/classes are bit-packed hex.

        Numeric arrays are float64 before JSON encoding. Persist with
        ``allow_nan=False``; no Infinity/NaN placeholder is needed for exact
        fixed variables because only free posterior coordinates are stored.
        """

        def packed(row):
            return np.packbits(row, bitorder="little").tobytes().hex()

        return {
            "schema": "bb_ablation_selectors_v2",
            "cost_reduction": "math.fsum_selected_free_llrs_and_fixed_constant_v1",
            "n_variables": self.fixed_values.size,
            "n_observables": self.observables.shape[1],
            "corrections_packed": [packed(row) for row in self.corrections],
            "observables_packed": [packed(row) for row in self.observables],
            "prior_costs": self.prior_costs.tolist(),
            "prior_llrs_free": self.prior_llrs_free.tolist(),
            "prior_constant": self.prior_constant,
            "fixed_values": self.fixed_values.tolist(),
            "free_indices": self.free_indices.tolist(),
            "record_candidate_indices": list(self.record_candidate_indices),
            "record_member_ids": list(self.record_member_ids),
            "record_stage_ids": list(self.record_stage_ids),
            "posterior_hashes": list(self.posterior_hashes),
            "member_ids": list(self.member_ids),
            "member_unique_counts": list(self.member_unique_counts),
            "member_means": self.member_means.tolist(),
            "rbar_free": self.rbar_free.tolist(),
            "view_record_indices": list(self.view_record_indices),
            "pool_indices": list(self.pool_indices),
            "member_vote_record_indices": list(self.member_vote_record_indices),
            "vote_unit": self.vote_unit,
            "candidate_pool_view": self.candidate_pool_view,
            "posterior_source_view": self.posterior_source_view,
            "posterior_temperature": self.posterior_temperature,
            "fallback_correction_packed": (
                None
                if self.fallback_correction is None
                else packed(self.fallback_correction)
            ),
            "fallback_observables_packed": (
                None
                if self.fallback_observables is None
                else packed(self.fallback_observables)
            ),
        }

    @classmethod
    def from_artifact(cls, artifact: dict[str, Any]) -> PreparedPool:
        """Restore sufficient data, checking dimensions and derived scores.

        The independent auditor must additionally check stored classes and
        syndrome validity against the frozen matrices/sample; those inputs
        are deliberately not duplicated in every shot artifact.
        """
        if artifact.get("schema") != "bb_ablation_selectors_v2":
            raise ValueError("unsupported selector artifact schema")
        if (
            artifact.get("cost_reduction")
            != "math.fsum_selected_free_llrs_and_fixed_constant_v1"
        ):
            raise ValueError("unsupported selector cost reduction")
        n = _identifier(artifact["n_variables"], "n_variables")
        k = _identifier(artifact["n_observables"], "n_observables")

        def unpack(value, length):
            raw = bytes.fromhex(value)
            if len(raw) != (length + 7) // 8:
                raise ValueError("packed vector length mismatch")
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
            if np.any(bits[length:]):
                raise ValueError("nonzero packed padding bits")
            return bits[:length].copy()

        corrections = np.asarray(
            [unpack(x, n) for x in artifact["corrections_packed"]], dtype=np.uint8
        ).reshape(len(artifact["corrections_packed"]), n)
        observables = np.asarray(
            [unpack(x, k) for x in artifact["observables_packed"]], dtype=np.uint8
        ).reshape(len(corrections), k)
        tuple_fields = (
            "record_candidate_indices",
            "record_member_ids",
            "record_stage_ids",
            "posterior_hashes",
            "member_ids",
            "member_unique_counts",
            "view_record_indices",
            "pool_indices",
            "member_vote_record_indices",
        )
        values = {name: tuple(artifact[name]) for name in tuple_fields}
        for name in ("prior_costs", "prior_llrs_free", "rbar_free"):
            values[name] = np.asarray(artifact[name], dtype=np.float64)
        for name in ("fixed_values", "free_indices"):
            raw = np.asarray(artifact[name])
            if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
                raise ValueError(f"{name} contains noninteger metadata")
            values[name] = raw.astype(np.int64)
        values["member_means"] = np.asarray(
            artifact["member_means"], dtype=np.float64
        ).reshape(len(values["member_ids"]), len(values["free_indices"]))
        for name in (
            "prior_constant",
            "vote_unit",
            "candidate_pool_view",
            "posterior_source_view",
            "posterior_temperature",
        ):
            values[name] = artifact[name]
        pool = cls(
            corrections=corrections,
            observables=observables,
            fallback_correction=(
                None
                if artifact["fallback_correction_packed"] is None
                else unpack(artifact["fallback_correction_packed"], n)
            ),
            fallback_observables=(
                None
                if artifact["fallback_observables_packed"] is None
                else unpack(artifact["fallback_observables_packed"], k)
            ),
            **values,
        )
        _validate_prepared(pool)
        return pool


def prepare_pool(
    records: Iterable[CandidateRecord],
    *,
    prior_llrs: Any,
    observable_matrix: Any,
    check_matrix: Any,
    syndrome: Any,
    fixed_values: Any,
    fallback_correction: Any = None,
    observable_bias: Any = None,
    vote_unit: str = "native_member",
    candidate_pool_view: str = "full",
    final_record_indices: Iterable[int] | None = None,
    member_vote_record_indices: Iterable[int] | None = None,
    posterior_temperature: float = 1.0,
) -> PreparedPool:
    """Validate and prepare one shot. ``fixed_values`` is -1/free, 0, or 1.

    Exact fixed-variable metadata must come from conditioning the frozen H and
    syndrome, not from posterior magnitude. Signed infinities are allowed
    only on fixed coordinates and must agree with their value. All successful
    records, including repeated corrections, are validated before deduplication.
    ``final_record_indices`` gives one explicit generator return per valid
    native member for the member-final view; no decoder is rerun here.
    ``member_vote_record_indices`` freezes each valid member's actual return
    as its vote in either view. Without it, the lowest-cost record in each
    member's view is used, with ties resolved in that member's discovery order.
    """
    priors = np.asarray(prior_llrs, dtype=np.float64)
    if priors.ndim != 1:
        raise ValueError("prior_llrs must be a vector")
    n = priors.size
    fixed = np.asarray(fixed_values)
    if fixed.shape != (n,) or not np.all(np.isin(fixed, [-1, 0, 1])):
        raise ValueError("fixed_values must contain -1, 0, or 1 for each variable")
    fixed = fixed.astype(np.int8)
    free = np.flatnonzero(fixed == -1)
    _validate_llrs(priors, fixed, "prior_llrs")
    h = _matrix(check_matrix, n, "check_matrix")
    o = _matrix(observable_matrix, n, "observable_matrix")
    target = _binary(syndrome, h.shape[0], "syndrome")
    bias = _binary(
        np.zeros(o.shape[0]) if observable_bias is None else observable_bias,
        o.shape[0],
        "observable_bias",
    )
    if vote_unit not in ("native_member", "relay_stage"):
        raise ValueError("unknown vote_unit")
    if candidate_pool_view not in ("full", "member_final"):
        raise ValueError("unknown candidate_pool_view")
    if not math.isfinite(posterior_temperature) or posterior_temperature <= 0:
        raise ValueError("posterior_temperature must be finite and positive")
    records = list(records)
    unique, classes, by_correction = [], [], {}
    record_candidates, record_members, record_stages, hashes = [], [], [], []
    member_posteriors: dict[int, dict[bytes, np.ndarray]] = {}
    stage_keys = set()
    for index, record in enumerate(records):
        member = _identifier(record.member_id, "member_id")
        stage = _identifier(record.stage_id, "stage_id")
        if (member, stage) in stage_keys:
            raise ValueError(f"duplicate successful stage {(member, stage)}")
        stage_keys.add((member, stage))
        correction = _binary(record.correction, n, f"record {index} correction")
        if not np.array_equal(_gf2(h, correction), target):
            raise ValueError(f"record {index} is syndrome-invalid")
        if np.any(correction[fixed != -1] != fixed[fixed != -1]):
            raise ValueError(f"record {index} violates exact fixed variables")
        posterior = np.asarray(record.posterior, dtype=np.float64)
        if posterior.shape != (n,):
            raise ValueError(f"record {index} posterior length mismatch")
        _validate_llrs(posterior, fixed, f"record {index} posterior")
        key = correction.tobytes()
        if key not in by_correction:
            by_correction[key] = len(unique)
            unique.append(correction)
            classes.append(_gf2(o, correction) ^ bias)
        member_posteriors.setdefault(member, {}).setdefault(key, posterior[free].copy())
        record_candidates.append(by_correction[key])
        record_members.append(member)
        record_stages.append(stage)
        hashes.append(hashlib.sha256(posterior.astype("<f8").tobytes()).hexdigest())
    if vote_unit == "relay_stage" and len(member_posteriors) > 1:
        raise ValueError("a pure Relay call must be one posterior member")
    if candidate_pool_view == "full":
        if final_record_indices is not None:
            raise ValueError("final_record_indices is only used by member_final")
        view = tuple(range(len(records)))
    else:
        if final_record_indices is None:
            raise ValueError("member_final requires explicit final_record_indices")
        view = tuple(_identifier(i, "final_record_index") for i in final_record_indices)
        if any(i >= len(records) for i in view):
            raise ValueError("final_record_index out of range")
        if len(view) != len(member_posteriors) or len(
            {record_members[i] for i in view}
        ) != len(view):
            raise ValueError("member_final requires one record per valid member")
        view = tuple(sorted(view))
    corrections = np.asarray(unique, dtype=np.uint8).reshape(len(unique), n)
    observables = np.asarray(classes, dtype=np.uint8).reshape(len(unique), o.shape[0])
    # Fixed +infinity at value 0 contributes zero; fixed -infinity at value 1
    # is common to every valid correction and drops out of class comparisons.
    constant = math.fsum(float(x) for x in priors[(fixed == 1) & np.isfinite(priors)])
    prior_costs = _costs(corrections[:, free], priors[free], constant, "prior cost")
    members = tuple(member_posteriors)
    if member_vote_record_indices is not None:
        if vote_unit != "native_member":
            raise ValueError("explicit member votes require native_member voting")
        vote_records = tuple(
            _identifier(i, "member_vote_record_index")
            for i in member_vote_record_indices
        )
    elif vote_unit == "native_member":
        # Python min preserves this member's first record when costs tie.
        # Global correction discovery order belongs to other members too.
        vote_records = tuple(
            min(
                (i for i in view if record_members[i] == member),
                key=lambda i: prior_costs[record_candidates[i]],
            )
            for member in members
        )
    else:
        vote_records = ()
    means = [
        _mean(list(member_posteriors[m].values()), f"member {m} posterior mean")
        for m in members
    ]
    rbar = _mean(means, "Rbar") if means else np.zeros(len(free), dtype=np.float64)
    fallback, fallback_observables = None, None
    if not records:
        if fallback_correction is None:
            raise ValueError("an empty pool requires the generator's invalid fallback")
        fallback = _binary(fallback_correction, n, "fallback_correction")
        if np.array_equal(_gf2(h, fallback), target):
            raise ValueError(
                "empty-pool fallback is syndrome-valid, inconsistent with failure"
            )
        fallback_observables = _gf2(o, fallback) ^ bias
    pool = PreparedPool(
        corrections,
        observables,
        prior_costs,
        priors[free].copy(),
        constant,
        fixed,
        free,
        tuple(record_candidates),
        tuple(record_members),
        tuple(record_stages),
        tuple(hashes),
        members,
        tuple(len(member_posteriors[m]) for m in members),
        np.asarray(means, dtype=np.float64).reshape(len(members), len(free)),
        rbar,
        view,
        tuple(sorted({record_candidates[i] for i in view})),
        vote_records,
        vote_unit,
        candidate_pool_view,
        "full",
        float(posterior_temperature),
        fallback,
        fallback_observables,
    )
    _validate_prepared(pool)
    return pool


def _validate_llrs(llrs: np.ndarray, fixed: np.ndarray, name: str) -> None:
    if np.any(np.isnan(llrs)) or np.any(~np.isfinite(llrs[fixed == -1])):
        raise ValueError(f"{name} contains NaN or nonfinite free-variable LLRs")
    if np.any(np.isposinf(llrs) & (fixed != 0)) or np.any(
        np.isneginf(llrs) & (fixed != 1)
    ):
        raise ValueError(f"{name} infinite sign disagrees with exact fixed value")


def _costs(
    corrections: np.ndarray, llrs: np.ndarray, constant: float, name: str
) -> np.ndarray:
    # A candidate's reference cost must not depend on other candidates in a
    # BLAS batch. Use the same reduction when preparing and replaying pools,
    # selecting member rosters, and scoring prior/posterior class masses.
    try:
        costs = np.asarray(
            [
                math.fsum([constant, *(float(llrs[j]) for j in np.flatnonzero(row))])
                for row in corrections
            ],
            dtype=np.float64,
        )
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is nonfinite") from exc
    if not np.all(np.isfinite(costs)):
        raise ValueError(f"{name} is nonfinite")
    return costs


def _validate_prepared(pool: PreparedPool) -> None:
    count, n = pool.corrections.shape
    if pool.fixed_values.shape != (n,) or not np.all(
        np.isin(pool.fixed_values, [-1, 0, 1])
    ):
        raise ValueError("invalid fixed metadata")
    if not np.array_equal(pool.free_indices, np.flatnonzero(pool.fixed_values == -1)):
        raise ValueError("free indices disagree with fixed metadata")
    f = len(pool.free_indices)
    if pool.prior_llrs_free.shape != (f,) or pool.rbar_free.shape != (f,):
        raise ValueError("free LLR dimensions disagree")
    if pool.member_means.shape != (len(pool.member_ids), f):
        raise ValueError("member posterior mean dimensions disagree")
    if pool.observables.shape[0] != count or pool.prior_costs.shape != (count,):
        raise ValueError("candidate dimensions disagree")
    if not np.all((pool.corrections == 0) | (pool.corrections == 1)):
        raise ValueError("corrections must be binary")
    if not np.all((pool.observables == 0) | (pool.observables == 1)):
        raise ValueError("observables must be binary")
    if len({row.tobytes() for row in pool.corrections}) != count:
        raise ValueError("global correction pool contains duplicates")
    fixed = pool.fixed_values != -1
    if np.any(pool.corrections[:, fixed] != pool.fixed_values[fixed]):
        raise ValueError("stored correction violates exact fixed variables")
    for values in (
        pool.prior_costs,
        pool.prior_llrs_free,
        pool.member_means,
        pool.rbar_free,
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError("nonfinite selector sufficient data")
    if not math.isfinite(pool.prior_constant):
        raise ValueError("nonfinite prior constant")
    expected_costs = _costs(
        pool.corrections[:, pool.free_indices],
        pool.prior_llrs_free,
        pool.prior_constant,
        "restored prior cost",
    )
    if not np.array_equal(expected_costs, pool.prior_costs):
        raise ValueError("stored prior costs disagree with corrections/LLRs")
    if pool.member_ids and not np.array_equal(
        _mean(list(pool.member_means), "restored Rbar"), pool.rbar_free
    ):
        raise ValueError("stored Rbar disagrees with member means")
    lengths = [
        len(getattr(pool, name))
        for name in (
            "record_candidate_indices",
            "record_member_ids",
            "record_stage_ids",
            "posterior_hashes",
        )
    ]
    if len(set(lengths)) != 1:
        raise ValueError("record provenance lengths disagree")
    for name in (
        "record_candidate_indices",
        "record_member_ids",
        "record_stage_ids",
        "member_ids",
        "member_unique_counts",
        "view_record_indices",
        "pool_indices",
        "member_vote_record_indices",
    ):
        for value in getattr(pool, name):
            _identifier(value, name)
    if len(set(zip(pool.record_member_ids, pool.record_stage_ids))) != lengths[0]:
        raise ValueError("duplicate successful stage in provenance")
    if pool.member_ids != tuple(dict.fromkeys(pool.record_member_ids)):
        raise ValueError("posterior members disagree with stage provenance")
    expected_counts = tuple(
        len(
            {
                c
                for c, m in zip(pool.record_candidate_indices, pool.record_member_ids)
                if m == member
            }
        )
        for member in pool.member_ids
    )
    if expected_counts != pool.member_unique_counts:
        raise ValueError("member unique counts disagree with provenance")
    if tuple(dict.fromkeys(pool.record_candidate_indices)) != tuple(range(count)):
        raise ValueError("global candidate indices disagree with discovery order")
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
        for value in pool.posterior_hashes
    ):
        raise ValueError("invalid raw posterior hash")
    if any(i < 0 or i >= count for i in pool.record_candidate_indices):
        raise ValueError("record candidate index out of range")
    if any(i < 0 or i >= lengths[0] for i in pool.view_record_indices):
        raise ValueError("view record index out of range")
    if pool.pool_indices != tuple(
        sorted({pool.record_candidate_indices[i] for i in pool.view_record_indices})
    ):
        raise ValueError("candidate pool indices disagree with source records")
    if (
        pool.vote_unit not in ("native_member", "relay_stage")
        or pool.posterior_source_view != "full"
    ):
        raise ValueError("unsupported pooling/voting identity")
    if pool.candidate_pool_view not in ("full", "member_final"):
        raise ValueError("unknown candidate pool view")
    if pool.candidate_pool_view == "full" and pool.view_record_indices != tuple(
        range(lengths[0])
    ):
        raise ValueError("full view omits or reorders stage records")
    if pool.candidate_pool_view == "member_final":
        if len(pool.view_record_indices) != len(pool.member_ids) or len(
            {pool.record_member_ids[i] for i in pool.view_record_indices}
        ) != len(pool.member_ids):
            raise ValueError("member_final requires one record per valid member")
        if pool.view_record_indices != tuple(sorted(pool.view_record_indices)):
            raise ValueError("member_final records must retain discovery order")
    if pool.vote_unit == "native_member":
        votes = pool.member_vote_record_indices
        if any(i >= lengths[0] for i in votes):
            raise ValueError("member vote record index out of range")
        if tuple(pool.record_member_ids[i] for i in votes) != pool.member_ids:
            raise ValueError(
                "member votes require one record per valid member in member order"
            )
        if any(
            pool.record_candidate_indices[i] not in pool.pool_indices for i in votes
        ):
            raise ValueError("member vote correction is absent from candidate view")
    elif pool.member_vote_record_indices:
        raise ValueError("relay-stage voting cannot carry member votes")
    if pool.vote_unit == "relay_stage" and len(pool.member_ids) > 1:
        raise ValueError("a pure Relay call must be one posterior member")
    if not math.isfinite(pool.posterior_temperature) or pool.posterior_temperature <= 0:
        raise ValueError("invalid posterior temperature")
    if count == 0 and (
        pool.fallback_correction is None or pool.fallback_observables is None
    ):
        raise ValueError("empty pool lacks frozen fallback")
    if count == 0:
        _binary(pool.fallback_correction, n, "stored fallback correction")
        _binary(
            pool.fallback_observables,
            pool.observables.shape[1],
            "stored fallback observables",
        )


def posterior_candidate_costs(pool: PreparedPool) -> np.ndarray:
    """Freeze the exact full-trajectory posterior cost of every unique candidate.

    This is sufficient for the four selectors at this temperature and roster.
    It cannot reconstruct posterior sources, a new roster, or a new temperature.
    """
    _validate_prepared(pool)
    with np.errstate(over="ignore", invalid="ignore"):
        posterior_llrs = pool.rbar_free / pool.posterior_temperature
    if not np.all(np.isfinite(posterior_llrs)):
        raise ValueError("temperature scaling produced nonfinite posterior LLRs")
    return _costs(
        pool.corrections[:, pool.free_indices], posterior_llrs, 0.0, "posterior cost"
    )


def select_all(pool: PreparedPool) -> dict[str, SelectionResult]:
    """Select four corrections from the same pool, with stable exact ties.

    Class-score ties use that class's least original prior cost, then the
    first discovery of the class. A winning class returns its least-cost
    correction, breaking correction-cost ties by first discovery.
    """
    _validate_prepared(pool)
    if not pool.pool_indices:
        return {
            name: SelectionResult(
                name,
                pool.fallback_correction.copy(),
                pool.fallback_observables.copy(),
                False,
                None,
                None,
                {},
            )
            for name in SELECTORS
        }
    groups: dict[tuple[int, ...], list[int]] = {}
    for i in pool.pool_indices:
        groups.setdefault(tuple(int(v) for v in pool.observables[i]), []).append(i)
    representative = {
        key: min(ids, key=lambda i: (pool.prior_costs[i], i))
        for key, ids in groups.items()
    }
    votes = {key: 0.0 for key in groups}
    if pool.vote_unit == "native_member":
        voted = [
            pool.record_candidate_indices[r] for r in pool.member_vote_record_indices
        ]
    else:
        voted = [pool.record_candidate_indices[r] for r in pool.view_record_indices]
    for i in voted:
        votes[tuple(int(v) for v in pool.observables[i])] += 1
    posterior_costs = posterior_candidate_costs(pool)
    scores = {
        "minimum": {
            key: -float(pool.prior_costs[representative[key]]) for key in groups
        },
        "class_vote": votes,
        "prior_class_mass": {
            key: float(logsumexp(-pool.prior_costs[ids])) for key, ids in groups.items()
        },
        "posterior_class_mass": {
            key: float(logsumexp(-posterior_costs[ids])) for key, ids in groups.items()
        },
    }
    results = {}
    for name, class_scores in scores.items():
        if not all(math.isfinite(score) for score in class_scores.values()):
            raise ValueError(f"{name} produced nonfinite class scores")
        winner = min(
            groups,
            key=lambda key: (
                -class_scores[key],
                pool.prior_costs[representative[key]],
                representative[key] if name == "minimum" else groups[key][0],
            ),
        )
        index = representative[winner]
        results[name] = SelectionResult(
            name,
            pool.corrections[index].copy(),
            pool.observables[index].copy(),
            True,
            index,
            float(pool.prior_costs[index]),
            class_scores,
        )
    return results
