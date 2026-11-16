"""Direct controlled Relay collection with stage votes and one posterior member.

This adapter does not choose a roster, freeze samples, persist results, or claim
the identity of the original Relay-BP implementation. All constructor settings
must be explicit. It preserves the supplied gamma/theta seeds verbatim.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import inspect
import math
import time

import numpy as np
from scipy import sparse

from .ablation_grid import content_hash
from .ablation_native import MemberCache, _binary, _uint, capture_decoder_result
from .ablation_selectors import PreparedPool, prepare_pool, select_all


@dataclass(frozen=True)
class RelayShot:
    global_shot_id: int
    cache: MemberCache
    pool: PreparedPool
    selections: dict
    constructor_sha256: str
    factory_kind: str
    selector_seconds: float
    wall_seconds: float


def _audit_work(cache, parameters):
    """Check exported stage accounting against the explicit execution policy."""
    raw = cache.result
    pre = _uint(raw["prepass_iterations"], "prepass_iterations")
    main = _uint(raw["main_iterations"], "main_iterations")
    legs = [_uint(x, "leg_iterations") for x in raw["leg_iterations"]]
    updates = [_uint(x, "leg_gamma_updates") for x in raw["leg_gamma_updates"]]
    executed = _uint(raw["executed_leg_count"], "executed_leg_count")
    cap = parameters["pre_iter"] + parameters["num_sets"] * parameters["set_max_iter"]
    if (
        raw["max_iter"] != cap
        or pre > parameters["pre_iter"]
        or main != sum(legs)
        or cache.iterations != pre + main
        or executed != len(legs)
        or len(updates) != executed
        or len(raw["leg_theta_indices"]) != executed
        or executed > parameters["num_sets"]
        or any(i > parameters["set_max_iter"] for i in legs)
        or any(u > max(0, i - 1) for u, i in zip(updates, legs))
        or not 0 <= cache.gamma_updates - sum(updates) <= max(0, pre - 1)
    ):
        raise ValueError("Relay stage accounting disagrees with total work/budget")
    if parameters["controller"] == "fixed" and any(updates):
        raise ValueError("fixed main controller reported gamma updates")
    pool = parameters["leg_theta_pool"]
    for index in raw["leg_theta_indices"]:
        if pool is None:
            if index is not None:
                raise ValueError("unexpected sampled leg theta")
        elif index is None or _uint(index, "leg theta index") >= len(pool):
            raise ValueError("leg theta index outside explicit pool")
    count = len(cache.candidates)
    stages = [c.stage_id for c in cache.candidates]
    unique = len({c.correction.tobytes() for c in cache.candidates})
    if (
        _uint(raw["successful_stage_count"], "successful_stage_count") != count
        or _uint(raw["unique_count"], "unique_count") != unique
        or any(stage > executed for stage in stages)
        or raw["invalid_fallback"] != "prepass_terminal"
    ):
        raise ValueError("Relay candidate counts/stages/fallback disagree")
    if not count and _uint(raw["selected_stage_id"], "selected_stage_id") != 0:
        raise ValueError("empty Relay pool must retain prepass fallback identity")
    stage_iters = [pre] + legs
    caps = [parameters["pre_iter"]] + [parameters["set_max_iter"]] * executed
    if any(i != caps[s] for s, i in enumerate(stage_iters) if s not in stages):
        raise ValueError("unsuccessful Relay stage did not exhaust its cap")
    expected_updates = []
    for stage, iterations in enumerate(stage_iters):
        adaptive = (
            parameters["prepass_type"] == "sgam"
            if stage == 0
            else parameters["controller"] == "sgam"
        )
        theta = parameters["prepass_theta"] if stage == 0 else parameters
        if stage and pool is not None:
            theta = dict(parameters, **pool[raw["leg_theta_indices"][stage - 1]])
        interval = theta["adaptive_gamma_update_interval"]
        expected_updates.append(max(0, iterations - 1) // interval if adaptive else 0)
    if updates != expected_updates[1:] or cache.gamma_updates != sum(expected_updates):
        raise ValueError("Relay gamma update count disagrees with each stage theta")
    cumulative = np.cumsum(stage_iters).tolist()
    candidate_iterations = [
        _uint(x, "candidate_iterations") for x in raw["candidate_iterations"]
    ]
    candidate_cumulative = [
        _uint(x, "candidate_cumulative_iterations")
        for x in raw["candidate_cumulative_iterations"]
    ]
    candidate_updates = [
        _uint(x, "candidate_gamma_updates") for x in raw["candidate_gamma_updates"]
    ]
    stage_updates = [cache.gamma_updates - sum(updates)] + updates
    if (
        candidate_iterations != [stage_iters[s] for s in stages]
        or candidate_cumulative != [cumulative[s] for s in stages]
        or candidate_updates != [stage_updates[s] for s in stages]
    ):
        raise ValueError("Relay candidate work disagrees with its actual stage")
    stop = parameters["stopping_criterion"]
    if stop == "all":
        if executed != parameters["num_sets"]:
            raise ValueError("all-legs call ended before configured legs")
    else:
        target = parameters["stop_nconv"]
        reached = count >= target if stop == "nconv" else unique >= target
        if (not reached and executed != parameters["num_sets"]) or (
            reached and (not stages or stages[-1] != executed)
        ):
            raise ValueError("Relay stopping policy disagrees with final stage")
        seen = set()
        for i, record in enumerate(cache.candidates[:-1]):
            seen.add(record.correction.tobytes())
            progress = i + 1 if stop == "nconv" else len(seen)
            if progress >= target:
                raise ValueError("Relay continued after its stopping threshold")


class RelayGenerator:
    def __init__(
        self,
        parameters,
        *,
        check_matrix,
        observable_matrix,
        error_priors,
        observable_bias=None,
        prior_llrs=None,
        posterior_temperature=1.0,
        decoder_factory=None,
    ):
        from relay_bp.bp import SgamMultilegExperimentDecoderF64

        started = time.perf_counter()
        signature = inspect.signature(SgamMultilegExperimentDecoderF64)
        required = set(signature.parameters) - {"check_matrix", "error_priors"}
        if set(parameters) != required:
            raise ValueError("Relay requires every constructor parameter explicitly")
        parameters = copy.deepcopy(dict(parameters))
        for key in (
            "seed",
            "theta_seed",
            "pre_iter",
            "num_sets",
            "set_max_iter",
            "stop_nconv",
            "adaptive_gamma_update_interval",
        ):
            parameters[key] = _uint(parameters[key], key)
        if any(
            parameters[key] == 0
            for key in (
                "num_sets",
                "set_max_iter",
                "stop_nconv",
                "adaptive_gamma_update_interval",
            )
        ):
            raise ValueError("Relay main budgets and intervals must be positive")
        if parameters["prepass_theta"] is None:
            raise ValueError("prepass_theta must be independent and explicit")
        theta_keys = {key for key in required if key.startswith("adaptive_gamma_")}
        if set(parameters["prepass_theta"]) != theta_keys:
            raise ValueError("prepass_theta must contain every theta parameter")
        if (
            parameters["controller"] not in ("fixed", "sgam")
            or parameters["prepass_type"] not in ("bp", "mem", "sgam")
            or parameters["posterior_source"] not in ("root", "previous")
            or parameters["stopping_criterion"] not in ("all", "nconv", "nunique")
        ):
            raise ValueError("unknown controlled Relay policy")
        self.constructor_sha256 = content_hash(parameters)
        priors = np.array(error_priors, dtype=np.float64, copy=True)
        if (
            priors.ndim != 1
            or not np.all(np.isfinite(priors))
            or not np.all((priors > 0) & (priors < 1))
        ):
            raise ValueError("error_priors must be finite and strictly in (0,1)")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            llrs = np.log((1 - priors) / priors)
        if not np.all(np.isfinite(llrs)):
            raise ValueError("original prior LLRs must be finite")
        if prior_llrs is not None and not np.array_equal(prior_llrs, llrs):
            raise ValueError("saved prior LLRs disagree with original probabilities")
        self.h, self.o = (
            sparse.csr_matrix(m, dtype=np.int64).copy()
            for m in (check_matrix, observable_matrix)
        )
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
                raise ValueError("matrices must be canonical binary matching priors")
        self.bias = _binary(
            np.zeros(self.o.shape[0]) if observable_bias is None else observable_bias,
            self.o.shape[0],
            "observable_bias",
        )
        if (
            isinstance(posterior_temperature, bool)
            or not math.isfinite(posterior_temperature)
            or posterior_temperature <= 0
        ):
            raise ValueError("posterior temperature must be finite and positive")
        self.temperature = float(posterior_temperature)
        self.priors, self.llrs, self.parameters = priors, llrs, parameters
        self.factory_kind = (
            "default_fresh_rust_decoder"
            if decoder_factory is None
            else "injected_unverified_factory"
        )
        factory = (
            SgamMultilegExperimentDecoderF64
            if decoder_factory is None
            else decoder_factory
        )
        self.decoder = factory(
            **dict(
                copy.deepcopy(parameters),
                check_matrix=self.h.copy(),
                error_priors=priors.copy(),
            )
        )
        self.construction_seconds = time.perf_counter() - started

    def decode_candidates(self, syndrome, *, global_shot_id):
        if content_hash(self.parameters) != self.constructor_sha256:
            raise ValueError("Relay constructor metadata changed after construction")
        shot = _uint(global_shot_id, "global_shot_id")
        syndrome = _binary(syndrome, self.h.shape[0], "syndrome")
        started = time.perf_counter()
        raw = self.decoder.decode_candidates(syndrome.copy(), global_shot_id=shot)
        elapsed = time.perf_counter() - started
        cache = capture_decoder_result(
            0,
            dict(id="relay_call", kind="multi_leg", parameters=self.parameters),
            raw,
            elapsed,
            syndrome,
            shot,
            priors=self.priors,
            check_matrix=self.h,
            observable_matrix=self.o,
            prior_llrs=self.llrs,
            observable_bias=self.bias,
        )
        _audit_work(cache, self.parameters)
        selection_started = time.perf_counter()
        pool = prepare_pool(
            cache.candidates,
            prior_llrs=self.llrs,
            check_matrix=self.h,
            observable_matrix=self.o,
            syndrome=syndrome,
            fixed_values=cache.fixed_values,
            fallback_correction=cache.result["decoding"],
            observable_bias=self.bias,
            vote_unit="relay_stage",
            candidate_pool_view="full",
            posterior_temperature=self.temperature,
        )
        selections = select_all(pool)
        return RelayShot(
            shot,
            cache,
            pool,
            selections,
            self.constructor_sha256,
            self.factory_kind,
            time.perf_counter() - selection_started,
            time.perf_counter() - started,
        )
