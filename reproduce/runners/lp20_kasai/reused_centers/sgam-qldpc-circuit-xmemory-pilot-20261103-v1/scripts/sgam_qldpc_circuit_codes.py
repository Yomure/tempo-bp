"""Gate-level X-memory circuits for the fixed LP20 and Kasai instances.

The code matrices/logical bases come from ``sgam_qldpc_pilot_codes``.  Only
X-memory detectors and logical-X observables are declared, while both X and Z
stabilizer extraction gates execute.  The circuit noise is the existing BB
``uniform_circuit`` function, imported lazily from the active frozen core.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import maximum_bipartite_matching
import stim

from sgam_qldpc_pilot_codes import build_code

DEFAULT_ROUNDS = {'lp20': 20, 'kasai': 12}
DISTANCE_UPPER_BOUNDS = {'lp20': 20, 'kasai': 12}


def edge_color_layers(checks):
    """Return exactly Delta deterministic disjoint layers of original edges.

    Complete the rectangular bipartite graph to a Delta-regular multigraph on
    equally sized sides, then remove a perfect matching for each color.  Real
    edges are consumed before parallel padding edges, and padding never becomes
    a circuit gate.  SciPy's matcher sees sorted CSR indices without randomness.
    """
    matrix = sparse.csr_matrix(checks, copy=True)
    matrix.sum_duplicates()
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise ValueError('nonempty check/data vertex sets required')
    if not np.all((matrix.data == 0) | (matrix.data == 1)):
        raise ValueError('check matrix must be binary without duplicate edges')
    matrix.eliminate_zeros()
    matrix.sort_indices()
    m, n = matrix.shape
    rows = np.diff(matrix.indptr)
    columns = np.bincount(matrix.indices, minlength=n)
    degree = int(max(rows.max(initial=0), columns.max(initial=0)))
    if not degree:
        return []
    size = max(m, n)
    counts = np.zeros((size, size), dtype=np.int32)
    edge_rows = np.repeat(np.arange(m), rows)
    counts[edge_rows, matrix.indices] = 1
    original = counts.astype(bool)
    row_deficit = degree - counts.sum(axis=1)
    col_deficit = degree - counts.sum(axis=0)
    i = j = 0
    while i < size and j < size:
        if row_deficit[i] == 0:
            i += 1
            continue
        if col_deficit[j] == 0:
            j += 1
            continue
        amount = int(min(row_deficit[i], col_deficit[j]))
        counts[i, j] += amount
        row_deficit[i] -= amount
        col_deficit[j] -= amount
    if row_deficit.any() or col_deficit.any():
        raise ValueError('regular completion left an unmatched degree deficit')
    layers = []
    vertices = np.arange(size)
    for _ in range(degree):
        graph = sparse.csr_matrix(counts > 0)
        matching = maximum_bipartite_matching(graph, perm_type='column')
        if matching.shape != (size,) or (matching < 0).any() or len(np.unique(matching)) != size:
            raise ValueError('regular bipartite graph has no perfect matching')
        if not np.all(counts[vertices, matching] > 0):
            raise ValueError('matching contains an absent edge')
        layer = []
        for row, column in enumerate(matching):
            column = int(column)
            counts[row, column] -= 1
            if original[row, column]:
                original[row, column] = False
                layer.append([row, column])
        layers.append(layer)
    if original.any() or counts.any():
        raise ValueError('color decomposition did not consume every edge')
    return layers


def _round_count(name, rounds):
    value = DEFAULT_ROUNDS[name] if rounds is None else rounds
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('rounds must be a positive integer')
    return int(value)


def _ideal_from_code(code, rounds):
    """Construct the declared extraction schedule; also used by tiny tests."""
    if not isinstance(rounds, (int, np.integer)) or isinstance(rounds, (bool, np.bool_)) or rounds < 1:
        raise ValueError('rounds must be a positive integer')
    rounds = int(rounds)
    hx, hz = sparse.csr_matrix(code.hx), sparse.csr_matrix(code.hz)
    mx, mz = hx.shape[0], hz.shape[0]
    if hx.shape[1] != code.n or hz.shape[1] != code.n or np.asarray(code.lx).shape != (code.k, code.n):
        raise ValueError('code check/logical dimensions differ')
    x_layers, z_layers = edge_color_layers(hx), edge_color_layers(hz)
    data = list(range(code.n))
    x_ancilla = list(range(code.n, code.n + mx))
    z_ancilla = list(range(code.n + mx, code.n + mx + mz))
    circuit = stim.Circuit()
    circuit.append('RX', data)
    circuit.append('TICK')
    measurements = 0
    previous_x = None
    for tick in range(rounds):
        circuit.append('RX', x_ancilla)
        circuit.append('TICK')
        for layer in x_layers:
            circuit.append('CX', [target for row, column in layer
                                  for target in (code.n + row, column)])
            circuit.append('TICK')
        current_x = measurements
        circuit.append('MX', x_ancilla)
        measurements += mx
        for row in range(mx):
            targets = [stim.target_rec(current_x + row - measurements)]
            if previous_x is not None:
                targets.append(stim.target_rec(previous_x + row - measurements))
            circuit.append('DETECTOR', targets, [float(row), float(tick)])
        previous_x = current_x
        circuit.append('TICK')
        circuit.append('R', z_ancilla)
        circuit.append('TICK')
        for layer in z_layers:
            circuit.append('CX', [target for row, column in layer
                                  for target in (column, code.n + mx + row)])
            circuit.append('TICK')
        circuit.append('M', z_ancilla)
        measurements += mz
        circuit.append('TICK')
    data_start = measurements
    circuit.append('MX', data)
    measurements += code.n
    for row in range(mx):
        support = hx.indices[hx.indptr[row]:hx.indptr[row + 1]]
        targets = [stim.target_rec(previous_x + row - measurements)]
        targets.extend(stim.target_rec(data_start + int(column) - measurements) for column in support)
        circuit.append('DETECTOR', targets, [float(row), float(rounds)])
    for logical, support in enumerate(np.asarray(code.lx)):
        targets = [stim.target_rec(data_start + int(column) - measurements)
                   for column in np.flatnonzero(support)]
        circuit.append('OBSERVABLE_INCLUDE', targets, [logical])
    expected_detectors = mx * (rounds + 1)
    expected_measurements = rounds * (mx + mz) + code.n
    if circuit.num_detectors != expected_detectors or circuit.num_observables != code.k or circuit.num_measurements != expected_measurements:
        raise ValueError('circuit measurement/detector/observable accounting differs')
    metadata = dict(schema='sgam_qldpc_circuit_xmemory_v1', code=code.name,
        n=int(code.n), k=int(code.k), rounds=rounds,
        distance_upper_bound=DISTANCE_UPPER_BOUNDS.get(code.name),
        memory_basis='X', evaluated_error_component='Z', xyz=False,
        data_qubits=data, x_ancilla_qubits=x_ancilla, z_ancilla_qubits=z_ancilla,
        x_checks=mx, z_checks=mz, num_qubits=code.n + mx + mz,
        num_measurements=expected_measurements, num_detectors=expected_detectors,
        num_observables=code.k, x_color_layers=x_layers, z_color_layers=z_layers,
        cnot_layers_per_round=len(x_layers) + len(z_layers),
        cnot_gates_per_round=int(hx.nnz + hz.nnz),
        cnot_gates_total=rounds * int(hx.nnz + hz.nnz),
        phase_ticks_per_round=len(x_layers) + len(z_layers) + 4,
        total_ticks=1 + rounds * (len(x_layers) + len(z_layers) + 4),
        schedule='X RX/CX(ancilla,data)/MX then Z R/CX(data,ancilla)/M',
        coloring='index-ordered regular completion; repeated sorted-CSR perfect matching',
        circuit_distance_certified=False, flags=False, transport_noise=False,
        detector_definition='first X check, consecutive X differences, final data-X closure',
        logical_definition='all logical-X rows evaluated on final data-X readout',
        final_data_measurement_noisy=False)
    return circuit, metadata


def build_ideal_circuit(name, rounds=None):
    """Return a flat ideal X-memory circuit and JSON-serializable metadata."""
    name = name.lower()
    if name not in DEFAULT_ROUNDS:
        raise ValueError('name must be lp20 or kasai')
    return _ideal_from_code(build_code(name), _round_count(name, rounds))


def _noise_function():
    from relay_bp.stim.noise import insert_uniform_academic_circuit_noise
    return insert_uniform_academic_circuit_noise


def build_circuit(name, p, rounds=None):
    """Apply exactly the BB noise helper, with the final data readout ideal."""
    p = float(p)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('p must be finite and in [0,1]')
    ideal, metadata = build_ideal_circuit(name, rounds)
    # Flattening keeps the helper's repeat-body final-measurement option out of
    # the contract; every ancilla readout is noisy and final data MX is ideal.
    noisy = _noise_function()(ideal.flattened(), p,
        apply_to_final_data_qubit_measurement=False, data_qubits=metadata['data_qubits'])
    if noisy.num_detectors != ideal.num_detectors or noisy.num_observables != ideal.num_observables:
        raise ValueError('noise insertion changed declared output dimensions')
    metadata = dict(metadata, p=p, noise_model='BB uniform_circuit',
        noise_function='relay_bp.stim.noise.insert_uniform_academic_circuit_noise',
        idle_noise=True, extra_phenomenological_noise=False,
        circuit_stats={'num_detectors': noisy.num_detectors, 'num_observables': noisy.num_observables,
             'num_measurements': noisy.num_measurements, 'num_qubits': noisy.num_qubits})
    return noisy, metadata
