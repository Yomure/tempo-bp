"""Scoped circuit/coloring checks without any native decoder invocation."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sgam_qldpc_circuit_codes as circuits
from sgam_qldpc_pilot_codes import Code, build_code


def toy_code():
    checks = sparse.csr_matrix([[1, 1, 1, 1]], dtype=np.uint8)
    lx = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.uint8)
    return Code('toy', 4, 2, checks, checks.copy(), lx, lx[::-1].copy())


def inject_before(circuit, instruction, gate, qubits, occurrence=0):
    out = stim.Circuit()
    found = 0
    for item in circuit:
        if item.name == instruction:
            if found == occurrence:
                out.append(gate, qubits, [1])
            found += 1
        out.append(item)
    return out


class CircuitCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = {name: circuits.build_ideal_circuit(name) for name in ('lp20', 'kasai')}

    def assert_layers(self, checks):
        h = sparse.csr_matrix(checks)
        layers = circuits.edge_color_layers(h)
        degree = max(np.diff(h.indptr).max(initial=0), np.bincount(h.indices, minlength=h.shape[1]).max(initial=0))
        self.assertEqual(len(layers), degree)
        edges = []
        for layer in layers:
            self.assertEqual(len(layer), len({r for r, _ in layer}))
            self.assertEqual(len(layer), len({c for _, c in layer}))
            edges.extend(tuple(edge) for edge in layer)
        rows, columns = h.nonzero()
        self.assertEqual(set(edges), set(zip(rows.tolist(), columns.tolist())))
        self.assertEqual(len(edges), h.nnz)
        self.assertEqual(layers, circuits.edge_color_layers(h))

    def test_minimum_coloring_rectangular_padding_and_permutation_orientation(self):
        for h in (np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.uint8),
                  np.array([[1, 1, 1, 0, 0], [1, 0, 0, 1, 1]], np.uint8),
                  np.array([[1, 0], [1, 1], [0, 1], [1, 0]], np.uint8)):
            with self.subTest(shape=h.shape):
                self.assert_layers(h)
        self.assertEqual(circuits.edge_color_layers(sparse.csr_matrix((2, 3))), [])
        with self.assertRaisesRegex(ValueError, 'binary'):
            circuits.edge_color_layers(sparse.csr_matrix([[2, 0], [0, 1]]))

    def test_fixed_code_layer_counts_and_complete_measurement_accounting(self):
        for name, rounds, x_checks, z_checks, layers, gates, qubits in (
                ('lp20', 20, 495, 495, 16, 7920, 2112),
                ('kasai', 12, 288, 288, 24, 6912, 1728)):
            with self.subTest(name=name):
                code = build_code(name)
                circuit, metadata = self.real[name]
                self.assertEqual(circuit.num_qubits, qubits)
                self.assertEqual(circuit.num_detectors, x_checks * (rounds + 1))
                self.assertEqual(circuit.num_observables, code.k)
                self.assertEqual(circuit.num_measurements, rounds * (x_checks + z_checks) + code.n)
                self.assertEqual(metadata['cnot_layers_per_round'], layers)
                self.assertEqual(metadata['cnot_gates_per_round'], gates)
                self.assertEqual(metadata['total_ticks'], 1 + rounds * (layers + 4))
                self.assertEqual(sum(item.name == 'TICK' for item in circuit), metadata['total_ticks'])
                self.assertEqual(sum(len(item.targets_copy()) // 2 for item in circuit if item.name == 'CX'), rounds * gates)
                self.assertEqual(metadata['memory_basis'], 'X')
                self.assertEqual(metadata['evaluated_error_component'], 'Z')
                self.assertFalse(metadata['circuit_distance_certified'])
                json.dumps(metadata, allow_nan=False)

    def test_real_noiseless_detectors_and_all_logicals_are_deterministic(self):
        for name, (circuit, _) in self.real.items():
            with self.subTest(name=name):
                # DEM construction itself rejects a nondeterministic detector or observable.
                dem = circuit.detector_error_model(decompose_errors=False)
                self.assertEqual(dem.num_errors, 0)
                detectors, logicals = circuit.compile_detector_sampler(seed=17).sample(2, separate_observables=True)
                self.assertFalse(detectors.any())
                self.assertFalse(logicals.any())

    def test_toy_data_z_and_measurement_faults_use_x_memory_records(self):
        code = toy_code()
        ideal, _ = circuits._ideal_from_code(code, 2)
        # A data Z before first extraction flips the first X detector and logical Xs.
        changed = inject_before(ideal, 'TICK', 'Z_ERROR', [0])
        det, obs = changed.compile_detector_sampler(seed=3).sample(2, separate_observables=True)
        np.testing.assert_array_equal(det, [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(obs, [[1, 1], [1, 1]])
        # A readout fault appears in the two adjacent X-difference detectors.
        measured = inject_before(ideal, 'MX', 'Z_ERROR', [code.n])
        det, obs = measured.compile_detector_sampler(seed=3).sample(2, separate_observables=True)
        np.testing.assert_array_equal(det, [[1, 1, 0], [1, 1, 0]])
        self.assertFalse(obs.any())
        # An X component alone does not flip X-memory detectors/observables.
        changed = inject_before(ideal, 'TICK', 'X_ERROR', [0])
        det, obs = changed.compile_detector_sampler(seed=3).sample(2, separate_observables=True)
        self.assertFalse(det.any())
        self.assertFalse(obs.any())

    def test_final_data_z_fault_preserves_full_logical_width_above_63(self):
        for name, (ideal, _) in self.real.items():
            with self.subTest(name=name):
                code = build_code(name)
                bit = int(np.flatnonzero(code.lx[-1])[0])
                out = stim.Circuit()
                final = max(i for i, item in enumerate(ideal) if item.name == 'MX')
                for i, item in enumerate(ideal):
                    if i == final:
                        out.append('Z_ERROR', [bit], [1])
                    out.append(item)
                det, obs = out.compile_detector_sampler(seed=29).sample(1, separate_observables=True)
                expected = np.zeros(ideal.num_detectors, dtype=bool)
                expected[-code.hx.shape[0]:] = code.hx[:, bit].toarray().ravel().astype(bool)
                np.testing.assert_array_equal(det[0], expected)
                np.testing.assert_array_equal(obs[0], code.lx[:, bit].astype(bool))
                self.assertTrue(obs[0, -1])
                self.assertGreater(obs.shape[1], 63)

    def test_bb_noise_helper_contract_and_ideal_terminal_data_measurement(self):
        # Read the canonical helper by file to avoid importing a platform-specific decoder extension.
        spec = importlib.util.spec_from_file_location('bb_noise_for_circuit_test', ROOT / 'src/relay_bp/stim/noise.py')
        noise = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(noise)
        ideal, metadata = circuits._ideal_from_code(toy_code(), 2)
        with patch.object(circuits, 'build_ideal_circuit', return_value=(ideal, metadata)):
            with patch.object(circuits, '_noise_function', return_value=noise.insert_uniform_academic_circuit_noise):
                noisy, info = circuits.build_circuit('toy', .001)
        mx = [item for item in noisy if item.name == 'MX']
        self.assertEqual(mx[-1].gate_args_copy(), [])
        self.assertEqual([t.value for t in mx[-1].targets_copy()], [0, 1, 2, 3])
        self.assertTrue(all(item.gate_args_copy() == [.001] for item in mx[:-1]))
        self.assertTrue(any(item.name == 'DEPOLARIZE1' for item in noisy))
        self.assertEqual(sum(len(item.targets_copy()) // 2 for item in noisy if item.name == 'DEPOLARIZE2'), metadata['cnot_gates_total'])
        self.assertFalse(info['final_data_measurement_noisy'])
        self.assertFalse(info['extra_phenomenological_noise'])
        self.assertEqual(noisy.num_observables, 2)

    def test_unknown_code_invalid_rounds_and_nonfinite_p_rejected(self):
        with self.assertRaisesRegex(ValueError, 'name'):
            circuits.build_ideal_circuit('other')
        for rounds in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, 'rounds'):
                circuits.build_ideal_circuit('lp20', rounds=rounds)
        for p in (float('nan'), float('inf'), -1, 1.1):
            with self.assertRaisesRegex(ValueError, 'p must'):
                circuits.build_circuit('lp20', p)


if __name__ == '__main__':
    unittest.main()
