"""Auditable BP-OSD reference for the BB ablation experiment.

The upstream reference is stimbposd 0.2.0 / ldpc 2.4.1, minimum-sum BP80,
OSD-CS with requested order 10. Upstream caps the effective OSD order at
max(0, n_columns - n_rows). BP80 is not a bound on the work of the OSD fallback.
The returned correction is in the declared H-column coordinates, not an
observable-only prediction or a vector of elementary Stim error instructions.
"""

from __future__ import annotations

from importlib.metadata import version
import hashlib
import time
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix

from .stim.sinter.check_matrices import CheckMatrices

REFERENCE_PARAMETERS = {
    "max_bp_iters": 80,
    "bp_method": "minimum_sum",
    "osd_order": 10,
    "osd_method": "osd_cs",
}
VALIDATED_DEPENDENCIES = {"stimbposd": "0.2.0", "ldpc": "2.4.1"}


def audit_dem_supports(dem) -> dict[str, int]:
    """Reject DEMs whose information the upstream converter would discard.

    Both stimbposd 0.2.0 and beliefmatching merge columns by detector support,
    overwriting observables when that support has different observable classes.
    Same-D/same-O merging is exact XOR probability aggregation and is allowed.
    Repeated targets within one separator segment are rejected because the
    converter uses a set there, while actual DEM composition uses parity.
    """
    seen: dict[tuple[int, ...], tuple[int, ...]] = {}
    errors = duplicates = 0
    for index, instruction in enumerate(dem.flattened()):
        if instruction.type != "error":
            continue
        errors += 1
        detectors, observables, segment = set(), set(), set()
        for target in instruction.targets_copy():
            if target.is_separator():
                segment.clear()
                continue
            if target.is_relative_detector_id():
                kind, support = "D", detectors
            elif target.is_logical_observable_id():
                kind, support = "L", observables
            else:
                raise ValueError("unsupported DEM target")
            key = (kind, target.val)
            if key in segment:
                raise ValueError(
                    f"upstream conversion loses repeated target parity at instruction {index}"
                )
            segment.add(key)
            if target.val in support:
                support.remove(target.val)
            else:
                support.add(target.val)
        key = tuple(sorted(detectors))
        value = tuple(sorted(observables))
        if key in seen:
            if seen[key] != value:
                raise ValueError(
                    f"upstream conversion loses observable classes: detector support {key} "
                    f"maps to {seen[key]} and {value} at instruction {index}"
                )
            duplicates += 1
        else:
            seen[key] = value
    return {
        "error_instructions": errors,
        "unique_detector_supports": len(seen),
        "same_D_same_O_additional_instructions": duplicates,
        "same_D_different_O_count": 0,
        "within_segment_duplicate_targets": 0,
    }


def _dependencies() -> dict[str, str]:
    actual = {name: version(name) for name in VALIDATED_DEPENDENCIES}
    if actual != VALIDATED_DEPENDENCIES:
        raise RuntimeError(
            f"BP-OSD dependency versions need revalidation: {actual}; expected {VALIDATED_DEPENDENCIES}"
        )
    return actual


def _binary(value: Any, length: int, name: str) -> np.ndarray:
    a = np.asarray(value)
    if a.shape != (length,) or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be a binary vector of length {length}")
    return np.array(a, dtype=np.uint8, copy=True)


def _bias(value, length):
    return _binary(np.zeros(length) if value is None else value, length, "bias")


def _copy_matrices(matrices: CheckMatrices) -> CheckMatrices:
    h, o = csc_matrix(matrices.check_matrix, copy=True), csc_matrix(
        matrices.observables_matrix, copy=True
    )
    for matrix in (h, o):
        matrix.sum_duplicates()
        if not np.all((matrix.data == 0) | (matrix.data == 1)):
            raise ValueError("check and observable matrices must be binary")
        matrix.eliminate_zeros()
        matrix.sort_indices()
    p = np.asarray(matrices.error_priors, dtype=np.float64)
    if p.shape != (h.shape[1],) or o.shape[1] != h.shape[1]:
        raise ValueError("matrix/prior dimensions disagree")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("error priors must be finite and lie in [0,1]")
    return CheckMatrices(
        h.astype(np.uint8),
        o.astype(np.uint8),
        p.copy(),
        _bias(matrices.syndrome_bias, h.shape[0]),
        _bias(matrices.observables_bias, o.shape[0]),
    )


def _same_matrices(a: CheckMatrices, b: CheckMatrices) -> bool:
    return (
        a.check_matrix.shape == b.check_matrix.shape
        and a.observables_matrix.shape == b.observables_matrix.shape
        and (a.check_matrix != b.check_matrix).nnz == 0
        and (a.observables_matrix != b.observables_matrix).nnz == 0
        and np.array_equal(a.error_priors, b.error_priors)
        and np.array_equal(a.syndrome_bias, b.syndrome_bias)
        and np.array_equal(a.observables_bias, b.observables_bias)
    )


def _gf2(matrix, correction):
    return np.asarray(matrix @ correction).reshape(-1).astype(np.uint8) % 2


class BposdReferenceDecoder:
    """Pinned reference with physical corrections and measured decoding costs.

    ``from_dem`` reproduces upstream full-hyperedge construction.
    ``from_check_matrices`` requires a frozen H/O/prior bundle to match that
    construction exactly. Different edge or pruned representations are rejected.
    """

    @classmethod
    def from_dem(cls, dem) -> BposdReferenceDecoder:
        start = time.perf_counter()
        dependencies = _dependencies()
        audit = audit_dem_supports(dem)
        from stimbposd import BPOSD

        upstream = BPOSD(model=dem, **REFERENCE_PARAMETERS)
        raw = _copy_matrices(
            CheckMatrices(
                upstream._matrices.check_matrix,
                upstream._matrices.observables_matrix,
                upstream._matrices.priors,
            )
        )
        return cls._finish(upstream._bposd, raw, dem, dependencies, audit, start)

    @classmethod
    def from_check_matrices(
        cls, matrices: CheckMatrices, *, dem
    ) -> BposdReferenceDecoder:
        start = time.perf_counter()
        self = cls.from_dem(dem)
        target = _copy_matrices(matrices)
        if not _same_matrices(self.matrices, target):
            raise ValueError(
                "frozen H/O/priors/biases differ from upstream full DEM matrices"
            )
        self.configuration["frozen_matrices_verified"] = True
        self.configuration["construction_seconds"] = time.perf_counter() - start
        return self

    @classmethod
    def _finish(cls, backend, matrices, dem, dependencies, audit, start):
        self = cls()
        self._backend, self.matrices = backend, matrices
        effective_order = max(
            0, min(10, matrices.check_matrix.shape[1] - matrices.check_matrix.shape[0])
        )
        expected = {
            "max_iter": 80,
            "bp_method": "minimum_sum",
            "osd_method": "OSD_CS",
            "osd_order": effective_order,
            "input_vector_type": "syndrome",
            "ms_scaling_factor": 1.0,
            "schedule": "parallel",
            "omp_thread_count": 1,
        }
        effective = {name: getattr(backend, name) for name in expected}
        if effective != expected:
            raise RuntimeError(
                f"effective BP-OSD configuration differs from validated upstream defaults: {effective}"
            )
        self.configuration = {
            "schema": "bb_ablation_bposd_reference_v1",
            "dependencies": dependencies,
            "requested": dict(REFERENCE_PARAMETERS),
            "effective": effective,
            "matrix_mode": "upstream_full",
            "upstream_adapter_equivalent": True,
            "frozen_matrices_verified": False,
            "coordinate_system": "declared_check_matrix_columns",
            "upstream_coordinate_system": "stimbposd_full_coalesced_dem_columns",
            "dem_text_sha256": hashlib.sha256(str(dem).encode()).hexdigest(),
            "dem_text_hash_scope": "local serialization only; not cross-platform or sample identity",
            "dem_support_audit": audit,
            "H_shape": list(matrices.check_matrix.shape),
            "O_shape": list(matrices.observables_matrix.shape),
            "construction_seconds": time.perf_counter() - start,
            "cost_scope": "BP and conditional OSD are both inside bp_osd_seconds; BP80 does not cap total work",
            "osd_operation_count": "not exposed by this validated upstream API",
        }
        return self

    def decode(self, syndrome: Any) -> dict[str, Any]:
        """Decode a raw detector syndrome in the upstream full-matrix convention.

        Failed BP invokes the upstream OSD fallback exactly once. Whatever
        physical correction that call returns is audited and returned, even
        if it is syndrome-invalid; there is no extra repair or silent fallback.
        No truth/observable labels are used. OSD output has no claimed matching
        terminal BP posterior, and zero-syndrome stale BP state is not reused.
        """
        start = time.perf_counter()
        supplied = _binary(syndrome, self.matrices.check_matrix.shape[0], "syndrome")
        zero = not bool(np.any(supplied))
        begin = time.perf_counter()
        # Use decode's returned correction. ldpc's separate .decoding property
        # is not the authoritative return path and has different state rules.
        returned = self._backend.decode(supplied)
        bp_osd_seconds = time.perf_counter() - begin
        correction = _binary(
            returned, self.matrices.check_matrix.shape[1], "backend correction"
        )
        bp_converged = bool(self._backend.converge)
        # ldpc 2.4.1 returns zero immediately for a zero syndrome, sets converge
        # True, but leaves .iter and log_prob_ratios from the preceding shot.
        bp_iterations = 0 if zero else int(self._backend.iter)
        if not 0 <= bp_iterations <= 80:
            raise RuntimeError(
                "backend reports BP iteration count outside declared cap"
            )
        used_osd = not zero and not bp_converged
        decoded = _gf2(self.matrices.check_matrix, correction)
        predicted = _gf2(self.matrices.observables_matrix, correction)
        success = bool(np.array_equal(decoded, supplied))
        result = {
            "decoding": correction,
            "decoded_detectors": decoded,
            "predicted_observables": predicted,
            "success": success,
            "bp_converged": bp_converged,
            "bp_iterations": bp_iterations,
            "used_osd": used_osd,
            "return_path": (
                "zero_syndrome" if zero else ("bp" if bp_converged else "osd")
            ),
            "bp_max_iterations": 80,
            "effective_osd_order": self.configuration["effective"]["osd_order"],
            "bp_osd_seconds": bp_osd_seconds,
        }
        result["decode_and_audit_seconds"] = time.perf_counter() - start
        return result

    def decode_batch(self, syndromes: Any) -> list[dict[str, Any]]:
        data = np.asarray(syndromes)
        if data.ndim != 2 or data.shape[1] != self.matrices.check_matrix.shape[0]:
            raise ValueError("syndromes must have shape (shots, check rows)")
        if not np.all((data == 0) | (data == 1)):
            raise ValueError("syndromes must be binary")
        return [self.decode(row) for row in data]
