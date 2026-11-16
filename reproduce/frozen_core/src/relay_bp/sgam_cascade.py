"""Experimental K1-failure cascade with indexed K30/K60 rescue decoders.

This module is deliberately separate from the default decoder exports. K1
successes are preserved; both rescue routes run only after a K1 failure. No
candidate pools or observable truth are required. The result keeps the original
selected route's detailed result and separately accounts for all executed work.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import Any

import numpy as np
from scipy.sparse import issparse

from .bp import SgamRelayDiversityExperimentDecoderF64

_U64_MAX = (1 << 64) - 1
_ROUTES = ("k1", "k30", "k60")
_CONTROLLER = {
    "adaptive_gamma_gamma_min": -0.296368677642675,
    "adaptive_gamma_gamma_max": 1.0723607199103,
    "adaptive_gamma_initial_gamma_min": -0.22628432386414646,
    "adaptive_gamma_initial_gamma_max": 0.6216020925981884,
    "adaptive_gamma_kappa0": 0.3889158850651435,
    "adaptive_gamma_confidence_temperature": 4.336413650468335,
    "adaptive_gamma_beta": 1.0,
    "adaptive_gamma_zeta": 0.02,
    "adaptive_gamma_target_temperature": 2.7000129617108777,
    "adaptive_gamma_denominator_delta": 0.0001,
}


def _integer(value, name, *, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not Boolean")
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= integer <= _U64_MAX:
        raise ValueError(f"{name} must be in [{minimum}, {_U64_MAX}]")
    return integer


@dataclass(frozen=True)
class SgamCascadeResult:
    """Selected physical result plus actual route work, without truth labels.

    ``candidate_count`` belongs to the selected route; ``total_candidate_count``
    sums successful stages across all executed routes, without deduplication.
    ``iterations`` always includes failed/discarded routes. ``max_iter`` is the
    three-route worst-case cap, even when only K1 executes.
    """

    shot_id: int
    selected_route: str
    selected_result: Any
    route_results: tuple[tuple[str, Any], ...]
    max_iter: int

    @property
    def decoding(self):
        return self.selected_result.decoding

    @property
    def decoded_detectors(self):
        return self.selected_result.decoded_detectors

    @property
    def posterior_ratios(self):
        return self.selected_result.posterior_ratios

    @property
    def success(self):
        return self.selected_result.success

    @property
    def decoding_quality(self):
        return self.selected_result.decoding_quality

    @property
    def candidate_count(self):
        return self.selected_result.candidate_count

    @property
    def iterations(self):
        return sum(int(result.iterations) for _, result in self.route_results)

    @property
    def selected_route_iterations(self):
        return self.selected_result.iterations

    @property
    def total_candidate_count(self):
        return sum(int(result.candidate_count) for _, result in self.route_results)

    @property
    def triggered(self):
        return len(self.route_results) > 1

    @property
    def route_call_counts(self):
        executed = {name for name, _ in self.route_results}
        return {name: int(name in executed) for name in _ROUTES}

    @property
    def route_iterations(self):
        executed = {name: int(result.iterations) for name, result in self.route_results}
        return {name: executed.get(name, 0) for name in _ROUTES}


class SgamCascadeDecoder:
    """Run retain K1, then retain K30 and K60 only for syndrome-invalid shots.

    Shared controller values are explicit frozen diversity defaults. Only the
    per-route gamma-update cadence differs. K30 and K60 both run on a trigger;
    their syndrome-valid outputs compete by original Rust prior cost, ties
    retaining K30. If both fail, the entire original K1 result is selected.

    Batch calls validate every syndrome and shot ID before executing anything.
    Consecutive IDs share one K1 batch call; sparse rescue calls preserve the
    original global IDs. Timing this interface includes Python dispatch and
    indexed binding calls, and should not be compared to old core-only timing.
    """

    def __init__(
        self,
        check_matrix,
        error_priors,
        *,
        pre_iter=80,
        num_sets=300,
        set_max_iter=60,
        stop_nconv=5,
        seed=0,
    ):
        pre_iter = _integer(pre_iter, "pre_iter")
        num_sets = _integer(num_sets, "num_sets")
        set_max_iter = _integer(set_max_iter, "set_max_iter")
        stop_nconv = _integer(stop_nconv, "stop_nconv", minimum=1)
        seed = _integer(seed, "seed")
        route_cap = pre_iter + num_sets * set_max_iter
        if route_cap > _U64_MAX:
            raise ValueError("per-route iteration budget exceeds u64")
        matrix = (
            check_matrix.copy()
            if issparse(check_matrix)
            else np.asarray(check_matrix).copy()
        )
        if len(matrix.shape) != 2:
            raise ValueError("check_matrix must be a matrix")
        priors = np.asarray(error_priors)
        if priors.dtype.kind not in "biuf" or priors.shape != (matrix.shape[1],):
            raise ValueError(
                "error_priors must be a real vector matching matrix columns"
            )
        if not np.all(np.isfinite(priors)) or np.any((priors <= 0) | (priors >= 1)):
            raise ValueError(
                "error_priors must be finite and strictly between zero and one"
            )
        priors = priors.astype(np.float64, copy=True)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            log_priors = np.log((1.0 - priors) / priors)
        if np.any((priors <= 0) | (priors >= 1)) or not np.all(np.isfinite(log_priors)):
            raise ValueError(
                "error_priors must yield finite original prior LLRs in float64"
            )
        self._detector_count = matrix.shape[0]
        self.max_iter = 3 * route_cap
        shared = {
            "alpha": 1.0,
            "pre_iter": pre_iter,
            "num_sets": num_sets,
            "set_max_iter": set_max_iter,
            "stop_nconv": stop_nconv,
            "stopping_criterion": "nconv",
            **_CONTROLLER,
            "adaptive_gamma_seed": seed,
            "posterior_restart_interval": 0,
            "gamma_anchor_radius_fraction": None,
            "deduplicate_candidates": False,
            "failed_leg_posterior_action": "retain",
        }
        self._parameters = {
            name: {**shared, "adaptive_gamma_update_interval": interval}
            for name, interval in zip(_ROUTES, (1, 30, 60))
        }
        self._decoders = {
            name: SgamRelayDiversityExperimentDecoderF64(matrix, priors, **parameters)
            for name, parameters in self._parameters.items()
        }

    @property
    def route_parameters(self):
        """Copies of all effective constructor kwargs, suitable for provenance."""
        return {name: values.copy() for name, values in self._parameters.items()}

    def _syndromes(self, detectors):
        rows = np.asarray(detectors)
        if rows.ndim != 2 or rows.shape[1] != self._detector_count:
            raise ValueError("detectors must be a batch matching check_matrix rows")
        if rows.dtype.kind not in "biuf" or np.any((rows != 0) & (rows != 1)):
            raise ValueError("detectors must contain finite binary values")
        return np.ascontiguousarray(rows, dtype=np.uint8)

    def _rescue(self, syndrome, shot_id, primary):
        executed = [("k1", primary)]
        selected_route, selected = "k1", primary
        if not primary.success:
            for name in _ROUTES[1:]:
                result = self._decoders[name].decode_detailed_batch(
                    syndrome[None, :], shot_offset=shot_id
                )[0]
                executed.append((name, result))
                if result.success:
                    if not np.isfinite(result.decoding_quality):
                        raise RuntimeError("successful rescue has nonfinite prior cost")
                    if (
                        not selected.success
                        or result.decoding_quality < selected.decoding_quality
                    ):
                        selected_route, selected = name, result
        return SgamCascadeResult(
            shot_id, selected_route, selected, tuple(executed), self.max_iter
        )

    def decode_detailed(self, syndrome, *, global_shot_id):
        row = np.asarray(syndrome)
        if row.ndim != 1:
            raise ValueError("syndrome must be a vector")
        return self.decode_detailed_batch(row[None, :], shot_ids=[global_shot_id])[0]

    def decode_detailed_batch(self, detectors, *, shot_offset=0, shot_ids=None):
        rows = self._syndromes(detectors)
        offset = _integer(shot_offset, "shot_offset")
        if shot_ids is None:
            if len(rows) and offset + len(rows) - 1 > _U64_MAX:
                raise ValueError("shot_offset plus batch rows exceeds u64")
            ids = [offset + index for index in range(len(rows))]
        else:
            if offset != 0:
                raise ValueError(
                    "explicit shot_ids cannot be combined with nonzero shot_offset"
                )
            values = np.asarray(shot_ids, dtype=object)
            if values.shape != (len(rows),):
                raise ValueError("shot_ids must be a vector matching the batch length")
            ids = [_integer(value, "shot_id") for value in values]
        primary = []
        begin = 0
        while begin < len(rows):
            end = begin + 1
            while end < len(rows) and ids[end] == ids[end - 1] + 1:
                end += 1
            primary.extend(
                self._decoders["k1"].decode_detailed_batch(
                    rows[begin:end], shot_offset=ids[begin]
                )
            )
            begin = end
        return [
            self._rescue(row, shot_id, result)
            for row, shot_id, result in zip(rows, ids, primary)
        ]
