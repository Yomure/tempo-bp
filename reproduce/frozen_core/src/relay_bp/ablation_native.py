"""Sequential native member collection with reusable full-trajectory caches.

This module neither chooses a trained roster nor schedules a formal experiment.
Production construction uses a fresh Rust decoder per member. An explicit factory
is a testing seam and is labelled as such in the returned provenance.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import sparse

from .ablation_selectors import CandidateRecord, PreparedPool, prepare_pool, select_all


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _uint(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    if not 0 <= int(value) < 2**64:
        raise ValueError(f"{name} is outside uint64")
    return int(value)


def member_seed(
    member_id: str, *, domain: str = "bb-native-v1", base_seed: int = 0
) -> int:
    """Stable member stream, invariant under roster subset/reordering."""
    if (
        not isinstance(member_id, str)
        or not member_id
        or not isinstance(domain, str)
        or not domain
    ):
        raise ValueError("member ID and seed domain must be nonempty strings")
    return int(
        _hash(
            ["native-member-seed-v1", domain, _uint(base_seed, "base_seed"), member_id]
        )[:16],
        16,
    )


def _binary(value, length, name):
    a = np.asarray(value)
    if a.shape != (length,) or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be a binary vector of length {length}")
    return a.astype(np.uint8, copy=True)


@dataclass(frozen=True)
class MemberCache:
    member_id: str
    kind: str
    seed: int
    constructor_overrides_sha256: str
    constructor_overrides: dict
    decoder_seconds: float
    iterations: int
    gamma_updates: int
    result: dict
    candidates: tuple[CandidateRecord, ...]
    final_local_index: int | None
    fixed_values: np.ndarray


class NativeMemberError(RuntimeError):
    """A failed member aborts collection; completed work remains inspectable."""

    def __init__(
        self,
        member_id,
        completed_members,
        failed_member_seconds,
        cause,
        diagnostic=None,
        cause_type=None,
    ):
        super().__init__(f"native member {member_id!r} failed: {cause}")
        self.member_id = member_id
        self.completed_members = tuple(completed_members)
        self.failed_member_seconds = failed_member_seconds
        self.completed_iterations = sum(m.iterations for m in completed_members)
        self.known_decoder_seconds = (
            sum(m.decoder_seconds for m in completed_members) + failed_member_seconds
        )
        self.failed_member_iterations_known = False
        self.cause_type = cause_type or type(cause).__name__
        self.cause_message = str(cause)
        if diagnostic is None and isinstance(cause, BaseException):
            if len(cause.args) > 1 and isinstance(cause.args[1], Mapping):
                diagnostic = cause.args[1]
        self.diagnostic = copy.deepcopy(diagnostic)

    def __reduce__(self):
        # BaseException's default reducer reconstructs from .args (only the
        # rendered message), which loses this constructor's required fields.
        # Never rely on __cause__ surviving a ProcessPool transport.
        return (
            type(self),
            (
                self.member_id,
                self.completed_members,
                self.failed_member_seconds,
                self.cause_message,
                self.diagnostic,
                self.cause_type,
            ),
        )


@dataclass(frozen=True)
class NativeView:
    member_ids: tuple[str, ...]
    full: PreparedPool
    member_final: PreparedPool
    selections: dict
    iterations: int
    gamma_updates: int
    member_decoder_seconds: float
    selector_seconds: float


@dataclass(frozen=True)
class NativeShot:
    global_shot_id: int
    member_cache: tuple[MemberCache, ...]
    view: NativeView
    member_decoder_seconds: float
    wall_seconds: float
    factory_kind: str
    roster_sha256: str
    _pool_inputs: dict

    def prepare_subset(self, member_ids: Sequence[str]) -> NativeView:
        """Reuse frozen member outputs; the ordered subset freezes its fallback.

        Its first member's actual invalid output is used iff this subset has no
        valid candidates. Rbar is recomputed across these selected members, but
        remains identical between this subset's full and member-final views.
        """
        ids = tuple(member_ids)
        lookup = {m.member_id: m for m in self.member_cache}
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(lookup):
            raise ValueError(
                "subset must be a nonempty unique roster of cached members"
            )
        return _prepare_views(tuple(lookup[i] for i in ids), self._pool_inputs)


def _prepare_views(members, inputs):
    started = time.perf_counter()
    records, final = [], []
    for member_index, member in enumerate(members):
        offset = len(records)
        records.extend(
            CandidateRecord(member_index, c.stage_id, c.correction, c.posterior)
            for c in member.candidates
        )
        if member.final_local_index is not None:
            final.append(offset + member.final_local_index)
    arguments = dict(
        inputs,
        fixed_values=members[0].fixed_values,
        fallback_correction=members[0].result["decoding"],
        vote_unit="native_member",
        member_vote_record_indices=final,
    )
    full = prepare_pool(records, candidate_pool_view="full", **arguments)
    reduced = prepare_pool(
        records,
        candidate_pool_view="member_final",
        final_record_indices=final,
        **arguments,
    )
    if not np.array_equal(full.rbar_free, reduced.rbar_free):
        raise RuntimeError("full-trajectory posterior changed between candidate views")
    selections = {"full": select_all(full), "member_final": select_all(reduced)}
    return NativeView(
        tuple(m.member_id for m in members),
        full,
        reduced,
        selections,
        sum(m.iterations for m in members),
        sum(m.gamma_updates for m in members),
        sum(m.decoder_seconds for m in members),
        time.perf_counter() - started,
    )


class NativeEnsemble:
    """Freeze a roster and construct independent standalone/multi-leg members.

    Each member is ``{id, kind, parameters}``, where parameters are the concrete
    constructor kwargs (excluding matrices/priors). Supported kinds are
    ``single_trajectory`` and ``multi_leg``. ``decoder_factory``, if supplied,
    receives ``(kind, constructor_kwargs)`` and must create a fresh decoder; this
    injection is marked ``injected_unverified_factory`` in every result.
    """

    def __init__(
        self,
        members: Sequence[Mapping],
        *,
        check_matrix,
        observable_matrix,
        error_priors,
        observable_bias=None,
        prior_llrs=None,
        domain="bb-native-v1",
        base_seed=0,
        decoder_factory: Callable | None = None,
    ):
        construction_started = time.perf_counter()
        priors = np.array(error_priors, dtype=np.float64, copy=True)
        if (
            priors.ndim != 1
            or not np.all(np.isfinite(priors))
            or not np.all((priors > 0) & (priors < 1))
        ):
            raise ValueError(
                "original error_priors must be finite and strictly in (0,1)"
            )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            llrs = np.log((1 - priors) / priors)
        if not np.all(np.isfinite(llrs)):
            raise ValueError("error_priors must yield finite original prior LLRs")
        if prior_llrs is not None and not np.array_equal(np.asarray(prior_llrs), llrs):
            raise ValueError(
                "saved prior LLRs disagree with the original probability formula"
            )
        self.h, self.o = sparse.csr_matrix(
            check_matrix, dtype=np.int64
        ), sparse.csr_matrix(observable_matrix, dtype=np.int64)
        for matrix, original in ((self.h, check_matrix), (self.o, observable_matrix)):
            values = (
                original.data if sparse.issparse(original) else np.asarray(original)
            )
            if (
                matrix.shape[1] != len(priors)
                or not np.all((values == 0) | (values == 1))
                or not np.all((matrix.data == 0) | (matrix.data == 1))
                or not matrix.has_canonical_format
            ):
                raise ValueError(
                    "matrices must be canonical binary matrices matching priors"
                )
        self.priors, self.llrs = priors, llrs
        self.bias = _binary(
            np.zeros(self.o.shape[0]) if observable_bias is None else observable_bias,
            self.o.shape[0],
            "observable_bias",
        )
        members = list(members)
        if not members or len({m["id"] for m in members}) != len(members):
            raise ValueError("native roster must be nonempty with unique member IDs")
        self.members, self.decoders = [], []
        self.factory_kind = (
            "default_fresh_rust_decoders"
            if decoder_factory is None
            else "injected_unverified_factory"
        )
        if decoder_factory is None:
            from relay_bp.bp import (
                SgamStandaloneExperimentDecoderF64,
                SgamMultilegExperimentDecoderF64,
            )

            classes = {
                "single_trajectory": SgamStandaloneExperimentDecoderF64,
                "multi_leg": SgamMultilegExperimentDecoderF64,
            }
            decoder_factory = lambda kind, kwargs: classes[kind](**kwargs)
        for raw in members:
            if set(raw) - {"id", "kind", "parameters"}:
                raise ValueError(
                    "unknown native member fields; no preconstructed instances accepted"
                )
            kind = raw["kind"]
            if kind not in ("single_trajectory", "multi_leg"):
                raise ValueError("unknown member kind")
            seed = member_seed(raw["id"], domain=domain, base_seed=base_seed)
            parameters = copy.deepcopy(dict(raw["parameters"]))
            if "check_matrix" in parameters or "error_priors" in parameters:
                raise ValueError(
                    "member parameters cannot override frozen matrices/priors"
                )
            if "seed" in parameters and _uint(parameters["seed"], "seed") != seed:
                raise ValueError(
                    "member seed conflicts with frozen domain-derived seed"
                )
            parameters["seed"] = seed
            if kind == "multi_leg":
                theta_seed = member_seed(
                    raw["id"], domain=domain + ":theta-v1", base_seed=base_seed
                )
                if (
                    "theta_seed" in parameters
                    and _uint(parameters["theta_seed"], "theta_seed") != theta_seed
                ):
                    raise ValueError(
                        "member theta_seed conflicts with frozen domain-derived seed"
                    )
                parameters["theta_seed"] = theta_seed
            metadata = dict(id=raw["id"], kind=kind, parameters=parameters)
            _canonical(metadata)
            decoder = decoder_factory(
                kind,
                dict(
                    parameters, check_matrix=self.h.copy(), error_priors=priors.copy()
                ),
            )
            if any(decoder is old for old in self.decoders):
                raise ValueError("factory reused a decoder across independent members")
            self.members.append(metadata)
            self.decoders.append(decoder)
        self.roster_sha256 = _hash(
            dict(domain=domain, base_seed=int(base_seed), members=self.members)
        )
        # One-time cost, separate from each NativeShot.wall_seconds. A runner
        # must amortize or report this once, rather than charging it per shot.
        self.construction_seconds = time.perf_counter() - construction_started

    def decode_candidates(self, syndrome, *, global_shot_id=0) -> NativeShot:
        shot = _uint(global_shot_id, "global_shot_id")
        syndrome = _binary(syndrome, self.h.shape[0], "syndrome")
        started = time.perf_counter()
        caches = []
        for index, (spec, decoder) in enumerate(zip(self.members, self.decoders)):
            call_started = time.perf_counter()
            elapsed = None
            try:
                result = decoder.decode_candidates(syndrome.copy(), global_shot_id=shot)
                elapsed = time.perf_counter() - call_started
                cache = self._capture(index, spec, result, elapsed, syndrome, shot)
                if caches and not np.array_equal(
                    cache.fixed_values, caches[0].fixed_values
                ):
                    raise ValueError("members disagree on exact conditioning metadata")
                caches.append(cache)
            except BaseException as error:
                raise NativeMemberError(
                    spec["id"],
                    caches,
                    time.perf_counter() - call_started if elapsed is None else elapsed,
                    error,
                ) from error
        inputs = dict(
            prior_llrs=self.llrs.copy(),
            check_matrix=self.h.copy(),
            observable_matrix=self.o.copy(),
            syndrome=syndrome,
            observable_bias=self.bias.copy(),
        )
        view = _prepare_views(tuple(caches), inputs)
        return NativeShot(
            shot,
            tuple(caches),
            view,
            sum(c.decoder_seconds for c in caches),
            time.perf_counter() - started,
            self.factory_kind,
            self.roster_sha256,
            inputs,
        )

    def _capture(self, index, spec, result, elapsed, syndrome, shot):
        return capture_decoder_result(
            index,
            spec,
            result,
            elapsed,
            syndrome,
            shot,
            priors=self.priors,
            check_matrix=self.h,
            observable_matrix=self.o,
            prior_llrs=self.llrs,
            observable_bias=self.bias,
        )


def capture_decoder_result(
    index,
    spec,
    result,
    elapsed,
    syndrome,
    shot,
    *,
    priors,
    check_matrix,
    observable_matrix,
    prior_llrs,
    observable_bias,
):
    """Validate one raw experiment result without assigning RNG or vote identity.

    Callers freeze and validate the problem inputs before decoder construction.
    This is shared by native members and direct controlled Relay calls; selector
    vote semantics are assigned separately after every record has been checked.
    """
    result = copy.deepcopy(dict(result))
    if _uint(result["global_shot_id"], "returned global_shot_id") != shot:
        raise ValueError("member returned a different global shot ID")
    n = len(priors)
    mask = _binary(result["fixed_mask"], n, "fixed_mask").astype(bool)
    values = _binary(result["fixed_values"], n, "fixed_values")
    fixed = np.where(mask, values, -1).astype(np.int8)
    correction = _binary(result["decoding"], n, "selected correction")
    valid = np.array_equal(
        np.asarray(check_matrix @ correction).reshape(-1) % 2, syndrome
    )
    if valid != bool(result["success"]):
        raise ValueError("member success disagrees with physical parity")
    count = _uint(result["candidate_count"], "candidate_count")
    c, p = np.asarray(result["candidate_decodings"]), np.asarray(
        result["candidate_posteriors"]
    )
    stages = [_uint(x, "candidate_stage") for x in result["candidate_stage_ids"]]
    if (
        c.shape != (count, n)
        or p.shape != (count, n)
        or len(stages) != count
        or stages != sorted(set(stages))
    ):
        raise ValueError("candidate arrays/stage identities disagree")
    if bool(count) != valid or (spec["kind"] == "single_trajectory" and count > 1):
        raise ValueError("candidate pool disagrees with member success/kind")
    iterations = _uint(result["iterations"], "iterations")
    updates = _uint(result["gamma_updates"], "gamma_updates")
    cap = _uint(result["max_iter"], "max_iter")
    if iterations > cap or updates > iterations:
        raise ValueError("invalid member iteration accounting")
    selected_posterior = np.asarray(result["posterior_ratios"], dtype=np.float64)
    if (
        selected_posterior.shape != (n,)
        or np.any(np.isnan(selected_posterior))
        or not np.all(np.isfinite(selected_posterior[~mask]))
    ):
        raise ValueError("invalid terminal posterior")
    if np.any(np.isposinf(selected_posterior) & (fixed != 0)) or np.any(
        np.isneginf(selected_posterior) & (fixed != 1)
    ):
        raise ValueError("terminal posterior infinite sign contradicts fixed values")
    records = tuple(
        CandidateRecord(index, stage, c[i].copy(), p[i].copy())
        for i, stage in enumerate(stages)
    )
    # Validate every candidate before any member can be treated as completed.
    prepare_pool(
        records,
        prior_llrs=prior_llrs,
        observable_matrix=observable_matrix,
        check_matrix=check_matrix,
        syndrome=syndrome,
        fixed_values=fixed,
        fallback_correction=correction,
        observable_bias=observable_bias,
    )
    selected_index = None
    if count:
        if spec["kind"] == "multi_leg":
            selected_stage = _uint(result["selected_stage_id"], "selected_stage_id")
            costs = np.asarray(result["candidate_costs"], dtype=np.float64)
        else:
            selected_stage = stages[0]
            costs = np.array([result["decoding_quality"]], dtype=np.float64)
        if (
            costs.shape != (count,)
            or not np.all(np.isfinite(costs))
            or selected_stage not in stages
        ):
            raise ValueError("invalid candidate costs or selected stage")
        selected_index = stages.index(selected_stage)
        if selected_index != min(range(count), key=lambda i: (costs[i], i)):
            raise ValueError("member did not return its first minimum-Q candidate")
        if float(result["decoding_quality"]) != costs[selected_index]:
            raise ValueError("selected quality does not match its candidate")
        for i in range(count):
            q = math.fsum(float(x) for x in prior_llrs[c[i] == 1])
            if not math.isclose(q, costs[i], rel_tol=1e-10, abs_tol=1e-8):
                raise ValueError(
                    "candidate cost disagrees with original physical prior"
                )
        if not np.array_equal(correction, c[selected_index]) or not np.array_equal(
            selected_posterior.view(np.uint64),
            np.asarray(p[selected_index], dtype=np.float64).view(np.uint64),
        ):
            raise ValueError(
                "selected correction/posterior does not belong to selected candidate"
            )
    result["decoding"] = correction
    return MemberCache(
        spec["id"],
        spec["kind"],
        spec["parameters"]["seed"],
        _hash(spec["parameters"]),
        copy.deepcopy(spec["parameters"]),
        elapsed,
        iterations,
        updates,
        result,
        records,
        selected_index,
        fixed,
    )
