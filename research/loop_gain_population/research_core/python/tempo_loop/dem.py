"""Decoding matrices from a stim detector error model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class DemMatrices:
    check_matrix: sparse.csc_matrix
    observables_matrix: sparse.csc_matrix
    priors: np.ndarray


def dem_to_matrices(dem) -> DemMatrices:
    """One column per distinct detector and observable effect, in first-seen order.

    Mechanisms merge only when both supports agree, with combined probability
    p <- p (1 - q) + q (1 - p). Repeated targets cancel by XOR within and across
    separator-delimited components. Combined probability 0 is dropped; 1 is rejected.
    """
    import stim

    columns: dict[tuple[frozenset, frozenset], int] = {}
    priors: list[float] = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        q = inst.args_copy()[0]
        # Targets and separator-delimited components both combine by XOR.
        dets: set[int] = set()
        obs: set[int] = set()
        comp_dets: set[int] = set()
        comp_obs: set[int] = set()
        for t in inst.targets_copy() + [stim.target_separator()]:
            if t.is_relative_detector_id():
                comp_dets.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                comp_obs.symmetric_difference_update((t.val,))
            elif t.is_separator():
                dets ^= comp_dets
                obs ^= comp_obs
                comp_dets, comp_obs = set(), set()
        key = (frozenset(dets), frozenset(obs))
        if key not in columns:
            columns[key] = len(columns)
            priors.append(0.0)
        c = columns[key]
        priors[c] = priors[c] * (1 - q) + q * (1 - priors[c])

    p = np.array(priors, dtype=np.float64)
    if np.any(p >= 1.0):
        raise ValueError("error mechanisms with probability >= 1 are not supported")
    keep = np.flatnonzero(p > 0.0)
    sets = list(columns)
    h = _csc([sets[c][0] for c in keep], dem.num_detectors)
    o = _csc([sets[c][1] for c in keep], dem.num_observables)
    return DemMatrices(h, o, p[keep])


def _csc(cols: list[frozenset], rows: int) -> sparse.csc_matrix:
    indptr = np.zeros(len(cols) + 1, dtype=np.int64)
    indices = []
    for j, s in enumerate(cols):
        indices.extend(sorted(s))
        indptr[j + 1] = len(indices)
    data = np.ones(len(indices), dtype=np.uint8)
    return sparse.csc_matrix((data, np.array(indices, dtype=np.int64), indptr), shape=(rows, len(cols)))
