"""Single-trajectory TEMPO-BP decoder."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy import sparse

from ._core import TempoCore


@dataclass(frozen=True)
class TempoParams:
    """Decoder parameters; symbols follow docs/theory.md."""

    total_iter: int = 10000
    warmup_iter: int = 0
    update_interval: int = 1
    alpha: float = 1.0
    gamma_min: float = -0.296368677642675
    gamma_max: float = 1.0723607199103
    init_gamma_min: float = -0.22628432386414646
    init_gamma_max: float = 0.6216020925981884
    kappa0: float = 0.3889158850651435
    confidence_temperature: float = 4.336413650468335
    beta: float = 1.0
    zeta: float = 0.02
    target_temperature: float = 2.7000129617108777
    denominator_eps: float = 1e-4
    seed: int = 0
    adapt: bool = True
    control_mode: int = 0   # research only; see crates/tempo_bp/src/params.rs

    def replace(self, **changes) -> "TempoParams":
        unknown = set(changes) - {f.name for f in fields(self)}
        if unknown:
            raise TypeError(f"unknown parameters: {sorted(unknown)}")
        return TempoParams(**{**self.as_dict(), **changes})

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def canonical_csr(check_matrix) -> sparse.csr_matrix:
    """Binary CSR with sorted, unique column indices; rejects non-binary input."""
    h = sparse.csr_matrix(check_matrix)
    h.sum_duplicates()
    h.eliminate_zeros()
    if np.any(h.data != 1):
        raise ValueError("check matrix entries must be 0 or 1")
    h.sort_indices()
    return h


def binary(array, ndim: int) -> np.ndarray:
    a = np.asarray(array)
    if a.ndim != ndim or (a.size and not np.isin(a, (0, 1)).all()):
        raise ValueError(f"syndromes must be a {ndim}-D array of 0/1 values")
    return np.ascontiguousarray(a, dtype=np.uint8)


class TempoBP:
    """TEMPO-BP for one check matrix and prior vector.

    Each syndrome is decoded with the random stream of its global shot index,
    so results are independent of batching and thread count.
    """

    def __init__(self, check_matrix, error_priors, params: TempoParams | None = None, **overrides):
        self.params = (params or TempoParams()).replace(**overrides)
        self.check_matrix = canonical_csr(check_matrix)
        priors = np.ascontiguousarray(error_priors, dtype=np.float64)
        rows, cols = self.check_matrix.shape
        self._core = TempoCore(
            rows,
            cols,
            self.check_matrix.indptr.astype(np.int64),
            self.check_matrix.indices.astype(np.int64),
            priors,
            **self.params.as_dict(),
        )

    @property
    def num_checks(self) -> int:
        return self._core.num_checks

    @property
    def num_variables(self) -> int:
        return self._core.num_variables

    def initial_memory(self, shot: int = 0) -> np.ndarray:
        """Memory field gamma drawn for `shot` at the start of the main stage."""
        return self._core.initial_memory(int(shot))

    def decode(self, syndrome, shot: int = 0) -> dict:
        """Decode one syndrome; see docs/theory.md section 4.4 for the fields."""
        return self._core.decode(binary(syndrome, 1), int(shot))

    def decode_batch(self, syndromes, shots=None, shot_offset: int = 0) -> dict:
        """Decode rows of `syndromes` in parallel.

        Row k uses shot index `shots[k]`, or `shot_offset + k` when `shots` is None.
        """
        syndromes = binary(syndromes, 2)
        if shots is None:
            shots = shot_offset + np.arange(len(syndromes), dtype=np.uint64)
        shots = np.ascontiguousarray(shots, dtype=np.uint64)
        return self._core.decode_batch(syndromes, shots)

    def decode_batch_trace(self, syndromes, shots=None, shot_offset=0, *,
                           median_stride=50, tail=200, amplitude_limit=1e200):
        """Private E2 diagnostics with unchanged iteration arithmetic.

        trace_max and trace_median are (shots, total_iter), indexed by t-1.
        Unexecuted/unsampled entries are NaN. Median samples occur at stride,
        quarter-cap endpoints, final tail iterations, and each terminal step.
        Gamma statistics exclude peeled variables. gamma_counts uses 1e-8
        absolute proximity to [gamma_min, gamma_max, interior];
        gamma_exact_counts uses exact equality. gamma_quantiles use linear
        interpolation at [0,.25,.5,.75,1]. A threshold stop is separately
        flagged diagnostic_stopped and does not count as an ordinary cap result.
        No decoding/posterior matrix is returned by this method.
        """
        syndromes = binary(syndromes, 2)
        if shots is None:
            shots = shot_offset + np.arange(len(syndromes), dtype=np.uint64)
        shots = np.ascontiguousarray(shots, dtype=np.uint64)
        return self._core.decode_batch_trace(
            syndromes, shots, median_stride=median_stride, tail=tail,
            amplitude_limit=amplitude_limit,
        )
