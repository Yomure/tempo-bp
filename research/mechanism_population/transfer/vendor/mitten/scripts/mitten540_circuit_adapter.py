"""Pinned mitten540 matrices and author-ordered CSS CNOT X-memory circuit.

The extraction boundaries match sgam_qldpc_circuit_codes._ideal_from_code.
Only the author's interaction supports/order are imported; this is not a
reproduction of atom movement, CZ pulses, or a certified circuit distance.
No decoder is imported or called by this module.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
import stim

from sgam_qldpc_pilot_codes import Code, gf2_rank

SOURCE_COMMIT = '1b58edd24e19b6b5da6814fd3a74ebb376b6e90f'
SOURCE_RELATIVE = Path('docs/experiments/data/mitten540_design_20261110/upstream/processor_codes/mitten/[[540,108,18]]')
SOURCE_HASHES = {
    'Hx.npy': '93e3852d9e2296f67f98b7946bae4b90209c86f246f5c3475286c74c1bfa8a21',
    'Hz.npy': 'a2e1f5dffadb5138c6b01a0874f394b8f6675adee07ccce6e96b5436121de314',
    'Lx.npy': 'a7e360c664cc2e8b7de7efed7a2efbea3694bc07e6523a519b1499417c2f5947',
    'Lz.npy': 'ce65dfdc913ba23efa1c9a78875f4f0f39862346a99aca7b0346872e682a9bbc',
    'hook_free_SE_cycle_schedule.json': '761e8e89b3a61ea11b45eaf7da5023560b2ab7160de0f38abe6ed5f4cad5ec3b',
}
SOURCE_FILES = tuple(SOURCE_RELATIVE / name for name in SOURCE_HASHES)
N, K, CHECKS, ROUNDS = 540, 108, 216, 18


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_inputs(matrices, schedule):
    """Validate full logical width and exact author layer edge coverage."""
    for name, rows in (('Hx', CHECKS), ('Hz', CHECKS), ('Lx', K), ('Lz', K)):
        matrix = np.asarray(matrices[name])
        _require(matrix.shape == (rows, N) and np.all((matrix == 0) | (matrix == 1)),
                 name + ' must have the fixed binary shape')
        _require(gf2_rank(matrix) == rows, name + ' rank differs')
    hx, hz, lx, lz = (np.asarray(matrices[key], np.uint8) for key in ('Hx', 'Hz', 'Lx', 'Lz'))
    _require(not np.any((hx @ hz.T) % 2), 'CSS checks do not commute')
    _require(not np.any((lx @ hz.T) % 2) and not np.any((lz @ hx.T) % 2),
             'logical basis does not commute with stabilizers')
    _require(np.array_equal((lx @ lz.T) % 2, np.eye(K, dtype=np.uint8)),
             'paired logical basis differs')
    _require(np.all(hx.sum(axis=1) == 9) and np.all(hz.sum(axis=1) == 9),
             'stabilizer weights differ')
    _require(all(schedule['code'][key] == value for key, value in
                 dict(n=N, k=K, d=18, group_order=108).items()), 'schedule code metadata differs')
    layers = {}
    for basis, checks in (('X', hx), ('Z', hz)):
        raw_layers = schedule[basis + '_layers']['layers']
        _require(len(raw_layers) == 12, basis + ' must have 12 layers')
        by_layer, all_edges = [], []
        for index, layer in enumerate(raw_layers):
            _require(layer['layer'] == index, basis + ' layer order differs')
            edges = []
            for move in layer['moves']:
                check_range = schedule['qubit_indexing'][basis + '_checks_rows_of_H' + basis.lower()][move['check_block']]
                data_range = schedule['qubit_indexing']['data_qubits'][move['data_block']]
                for pair in move['cz_gates']:
                    _require(len(pair) == 2 and all(type(value) is int for value in pair),
                             'gate endpoints must be integer pairs')
                    row, column = pair
                    _require(0 <= row < CHECKS and 0 <= column < N and
                             check_range[0] <= row <= check_range[1] and
                             data_range[0] <= column <= data_range[1], 'gate index/block differs')
                    edges.append((row, column))
            _require(len(edges) == (216 if index < 6 else 108), 'layer gate count differs')
            _require(len({row for row, _ in edges}) == len(edges) and
                     len({column for _, column in edges}) == len(edges), 'in-layer qubit conflict')
            by_layer.append(edges)
            all_edges.extend(edges)
        expected = set(zip(*checks.nonzero()))
        _require(len(all_edges) == len(set(all_edges)) == len(expected) and
                 set(all_edges) == expected, basis + ' layers do not cover each check edge exactly once')
        layers[basis] = by_layer
    return layers


def load_source(source_dir=None):
    """Load only the five pinned upstream bytes; source_dir is for validation tests."""
    directory = Path(source_dir) if source_dir is not None else Path(__file__).resolve().parents[1] / SOURCE_RELATIVE
    content = {}
    for name, expected in SOURCE_HASHES.items():
        raw = (directory / name).read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == expected, 'upstream SHA-256 differs: ' + name)
        content[name] = raw
    matrices = {name: np.load(io.BytesIO(content[name + '.npy']), allow_pickle=False)
                for name in ('Hx', 'Hz', 'Lx', 'Lz')}
    schedule = json.loads(content['hook_free_SE_cycle_schedule.json'])
    layers = validate_inputs(matrices, schedule)
    code = Code('mitten540', N, K, sparse.csr_matrix(matrices['Hx']),
                sparse.csr_matrix(matrices['Hz']), matrices['Lx'], matrices['Lz'])
    return code, layers


def build_code(name='mitten540'):
    _require(name == 'mitten540', 'only frozen mitten540 is supported')
    return load_source()[0]


def build_ideal_circuit(name='mitten540', rounds=None):
    _require(name == 'mitten540', 'only frozen mitten540 is supported')
    rounds = ROUNDS if rounds is None else rounds
    _require(type(rounds) is int and rounds == ROUNDS, 'frozen mitten540 requires 18 rounds')
    code, layers = load_source()
    data = list(range(N))
    x_ancilla = list(range(N, N + CHECKS))
    z_ancilla = list(range(N + CHECKS, N + 2 * CHECKS))
    circuit = stim.Circuit()
    circuit.append('RX', data)
    circuit.append('TICK')
    measurements, previous_x = 0, None
    for tick in range(rounds):
        circuit.append('RX', x_ancilla)
        circuit.append('TICK')
        for layer in layers['X']:
            circuit.append('CX', [target for row, column in layer for target in (N + row, column)])
            circuit.append('TICK')
        current_x = measurements
        circuit.append('MX', x_ancilla)
        measurements += CHECKS
        for row in range(CHECKS):
            targets = [stim.target_rec(current_x + row - measurements)]
            if previous_x is not None:
                targets.append(stim.target_rec(previous_x + row - measurements))
            circuit.append('DETECTOR', targets, [float(row), float(tick)])
        previous_x = current_x
        circuit.append('TICK')
        circuit.append('R', z_ancilla)
        circuit.append('TICK')
        for layer in layers['Z']:
            circuit.append('CX', [target for row, column in layer for target in (column, N + CHECKS + row)])
            circuit.append('TICK')
        circuit.append('M', z_ancilla)
        measurements += CHECKS
        circuit.append('TICK')
    data_start = measurements
    circuit.append('MX', data)
    measurements += N
    for row in range(CHECKS):
        support = code.hx.indices[code.hx.indptr[row]:code.hx.indptr[row + 1]]
        targets = [stim.target_rec(previous_x + row - measurements)]
        targets.extend(stim.target_rec(data_start + int(column) - measurements) for column in support)
        circuit.append('DETECTOR', targets, [float(row), float(rounds)])
    for logical, support in enumerate(code.lx):
        circuit.append('OBSERVABLE_INCLUDE',
                       [stim.target_rec(data_start + int(column) - measurements)
                        for column in np.flatnonzero(support)], [logical])
    _require((circuit.num_qubits, circuit.num_measurements, circuit.num_detectors,
              circuit.num_observables, circuit.num_ticks) == (972, 8316, 4104, 108, 505),
             'mitten circuit output accounting differs')
    metadata = dict(schema='sgam_qldpc_circuit_xmemory_v1', code=code.name, n=N, k=K,
        rounds=rounds, author_reported_distance=18, distance_status='not_recertified',
        memory_basis='X', evaluated_error_component='Z', xyz=False,
        data_qubits=data, x_ancilla_qubits=x_ancilla, z_ancilla_qubits=z_ancilla,
        x_checks=CHECKS, z_checks=CHECKS, num_qubits=972, num_measurements=8316,
        num_detectors=4104, num_observables=K, x_color_layers=layers['X'], z_color_layers=layers['Z'],
        cnot_layers_per_round=24, cnot_gates_per_round=3888, cnot_gates_total=69984,
        phase_ticks_per_round=28, total_ticks=505,
        schedule='author X12 then Z12; RX/CX(ancilla,data)/MX then R/CX(data,ancilla)/M',
        coloring='author frozen layer supports/order; no coloring or schedule search',
        author_source_commit=SOURCE_COMMIT, author_source_sha256=dict(SOURCE_HASHES),
        author_gate_representation='CZ interaction supports expressed as standard CSS CNOTs; no explicit H layers',
        circuit_distance_certified=False, flags=False, transport_noise=False,
        detector_definition='first X check, consecutive X differences, final data-X closure',
        logical_definition='all original 108 logical-X rows evaluated on final data-X readout',
        final_data_measurement_noisy=False)
    return circuit, metadata


def _noise_function():
    from relay_bp.stim.noise import insert_uniform_academic_circuit_noise
    return insert_uniform_academic_circuit_noise


def build_circuit(name, p, rounds=None):
    p = float(p)
    _require(math.isfinite(p) and 0 <= p <= 1, 'p must be finite and in [0,1]')
    ideal, metadata = build_ideal_circuit(name, rounds)
    noisy = _noise_function()(ideal.flattened(), p,
        apply_to_final_data_qubit_measurement=False, data_qubits=metadata['data_qubits'])
    _require(noisy.num_detectors == ideal.num_detectors and noisy.num_observables == ideal.num_observables,
             'noise insertion changed output dimensions')
    metadata.update(p=p, noise_model='BB uniform_circuit',
        noise_function='relay_bp.stim.noise.insert_uniform_academic_circuit_noise',
        idle_noise=True, extra_phenomenological_noise=False,
        circuit_stats=dict(num_detectors=noisy.num_detectors, num_observables=noisy.num_observables,
                           num_measurements=noisy.num_measurements, num_qubits=noisy.num_qubits))
    return noisy, metadata
