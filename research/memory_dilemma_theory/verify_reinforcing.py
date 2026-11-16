"""Independent integer G1 verification; optional reconstruction from the circuit.

Writes only beside this script. No simulator or decoder call is used. The
certificate's input arrays are from the previous round, read without changes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "research/tempo_mechanism_followup_20261112/evidence"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-dem", action="store_true")
    args = parser.parse_args()
    inputs = [OLD / "bb144_dem_matrix.npz", OLD / "spectra_integer_ray.npz",
              OLD / "spectra_ray_completion.npz",
              ROOT / "examples/circuits/bb144_memory_x_p0.004.stim",
              ROOT / "python/tempo_bp/profiles/bb144.json"]
    graph, ray, completion = [np.load(p) for p in inputs[:3]]
    ptr, ev = graph["indptr"], graph["indices"]
    ncheck, nvar = map(int, graph["shape"])
    assert (ncheck, nvar, len(ev)) == (936, 8784, 30672)
    assert np.array_equal(ev, graph["edge_variable"])
    syndrome = ray["syndrome"]
    m, a, b = [ray[k] for k in ("check_field", "a", "b")]
    q2 = [0] * nvar
    for v, value in zip(ev, m):
        q2[int(v)] += int(value)
    assert all(value % 2 == 0 for value in q2)
    q = [value // 2 for value in q2]
    w = [abs(value) for value in q]
    assert all(int(a[e]) == q[int(v)] for e, v in enumerate(ev))
    assert all(int(b[e]) == int(a[e]) - int(m[e]) for e in range(len(ev)))
    field = [0] * nvar
    active, odd_active, minima = [], [], []
    outputs = 0
    e0 = completion["completion"]
    for c in range(ncheck):
        edges = list(range(int(ptr[c]), int(ptr[c+1])))
        variables = [int(ev[e]) for e in edges]
        t = min(w[v] for v in variables)
        minima.append(sum(w[v] == t for v in variables))
        assert minima[-1] >= 2
        assert sum(int(e0[v]) for v in variables) % 2 == int(syndrome[c])
        if t:
            active.append(c)
            if len(edges) % 2:
                odd_active.append(c)
            assert (int(syndrome[c]) + sum(q[v] < 0 for v in variables)) % 2 == 0
        for v in variables:
            field[v] += t
        for e in edges:
            others = [f for f in edges if f != e]
            mag = min(abs(int(a[f])) for f in others)
            parity = int(syndrome[c]) + sum(int(a[f]) < 0 for f in others)
            direct = (-1 if parity % 2 else 1) * mag
            assert direct == int(m[e])
            assert any(abs(int(a[f])) == mag and int(b[f]) == 0 for f in others)
            outputs += 1
    assert field == [2 * value for value in w]
    assert all(int(a[e]) * int(b[e]) >= 0 for e in range(len(ev)))
    assert all(int(b[e]) == 0 for e in range(len(ev)) if int(a[e]) == 0)
    aa = sum(int(x) ** 2 for x in a)
    bb = sum(int(x) ** 2 for x in b)
    ab = sum(int(x) * int(y) for x, y in zip(a, b))
    assert aa * bb - ab * ab > 0
    # Exact 3-step contraction of the *coefficient* block, not physical infinity norm.
    profile = json.loads(inputs[4].read_text())["params"]
    ell = Fraction(profile["gamma_min"])
    assert -1 < ell < 0
    block = [[Fraction(1), Fraction(0), 2*ell],
             [Fraction(1), Fraction(0), Fraction(0)],
             [Fraction(1), Fraction(0), ell]]
    power3 = multiply(multiply(block, block), block)
    norm = max(sum(abs(value) for value in row) for row in power3)
    assert norm < 1
    identity = None
    if args.check_dem:
        import stim
        source = ROOT / "python/tempo_bp/dem.py"
        spec = importlib.util.spec_from_file_location("t1_dem_readonly", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        circuit = stim.Circuit.from_file(str(inputs[3]))
        parsed = module.dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
        h = parsed.check_matrix.tocsr()
        h.sort_indices()
        assert h.shape == (ncheck, nvar)
        assert np.array_equal(h.indptr, ptr) and np.array_equal(h.indices, ev)
        identity = {"stim_version": stim.__version__, "parser_sha256": sha(source),
                    "exact_integer_topology_match": True}
    result = {
        "status": "PASS", "graph": [ncheck, nvar, len(ev)],
        "sample_index": int(ray["sample_index"]),
        "G1_exact": True, "all_parameter_family_outputs": outputs,
        "minimum_multiplicity": min(minima), "active_checks": len(active),
        "odd_active_checks": len(odd_active), "zero_variables": w.count(0),
        "weights": {str(k): w.count(k) for k in sorted(set(w))},
        "message_basis_gram_determinant": aa * bb - ab * ab,
        "valid_completion": True, "endpoint_exact": str(ell),
        "coefficient_three_step_norm_exact": str(norm),
        "coefficient_three_step_norm": float(norm),
        "circuit_identity": identity,
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
        "decoder_calls": 0, "new_syndrome_samples": 0,
        "scope": "Homogeneous G1 family and endpoint coefficient algebra; not initialized-trajectory attraction."
    }
    target = HERE / "reinforcing_verification.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
