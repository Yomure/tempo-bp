#!/usr/bin/env python3
"""Independent rational certificates; does not import a decoder or simulator.

The real DEM is rebuilt using the repository's documented DEM construction.
After that construction all belief-sign certificates use integer/rational
arithmetic, including rigorous intervals for the logarithms of exact binary64
input probabilities. All writes are confined to this script's directory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign(x):
    return -1 if x < 0 else 1


def step(rows, syndrome, prior, mu, belief, gain):
    # An independently written, direct exact min-sum update.
    incoming = {}
    for a, row in enumerate(rows):
        assert len(row) >= 2
        for i in row:
            others = [mu[(a, j)] for j in row if j != i]
            parity = (-1) ** syndrome[a]
            for x in others:
                parity *= sign(x)
            incoming[(a, i)] = parity * min(map(abs, others))
    new_belief = []
    for i in range(len(prior)):
        q = sum(v for (a, j), v in incoming.items() if j == i)
        new_belief.append(prior[i] + gain[i] * (belief[i] - prior[i]) + q)
    new_mu = {(a, i): new_belief[i] - incoming[(a, i)]
              for a, row in enumerate(rows) for i in row}
    decision = [int(x <= 0) for x in new_belief]
    residual = [syndrome[a] ^ (sum(decision[i] for i in row) % 2)
                for a, row in enumerate(rows)]
    return new_mu, new_belief, incoming, residual


def verify_one_pair(c):
    rows = [[j for j, bit in enumerate(row) if bit] for row in c["H"]]
    prior = list(map(F, c["L"]))
    result = []
    fields = []
    for k, history in enumerate(c["histories"]):
        mu = {(a, i): prior[i] for a, row in enumerate(rows) for i in row}
        belief = prior[:]
        record = []
        for raw_gain in history:
            gain = list(map(F, raw_gain))
            mu, belief, incoming, residual = step(
                rows, c["syndrome"], prior, mu, belief, gain)
            assert residual == [1], "A claimed admissible path stopped earlier."
            record.append({"R": list(map(str, belief)),
                           "mu": [str(mu[(0, i)]) for i in range(2)],
                           "residual": residual})
        assert belief == list(map(F, c["expected_R"][k]))
        assert [mu[(0, i)] for i in range(2)] == list(map(F, c["expected_mu"][k]))
        local = [belief[0], prior[0], gain[0], F(residual[0])]
        assert local == list(map(F, c["expected_local_tuple"]))
        field = prior[0] - mu[(0, 1)]
        d = belief[0] - prior[0]
        optimum = -field / d
        assert field == F(c["expected_F"][k])
        assert d == F(c["expected_D"])
        assert optimum == F(c["expected_optimal_zero_target_gain"][k])
        ratio = abs(field) / abs(belief[0])
        assert ratio == F(c["expected_memoryless_amplitude_ratio"])
        fields.append(field)
        result.append({"trajectory": record, "F": str(field), "D": str(d),
                       "F_times_D": str(field * d), "optimal_gain": str(optimum),
                       "own_current_incoming": str(incoming[(0, 0)]),
                       "memoryless_amplitude_ratio": str(ratio)})
    assert fields[0] == -fields[1] and fields[0] != 0
    assert result[0]["own_current_incoming"] == result[1]["own_current_incoming"]
    return result


def verify_toy(cert):
    temporal = verify_one_pair(cert["temporal_pair"])
    original = verify_one_pair(cert["toy"])
    profile_path = ROOT / "python/tempo_bp/profiles/bb144.json"
    profile = json.loads(profile_path.read_text())["params"]
    lower, upper = F(profile["gamma_min"]), F(profile["gamma_max"])
    for hist in cert["temporal_pair"]["histories"]:
        assert all(lower < F(g) < upper for gs in hist for g in gs)
    assert all(lower < F(x["optimal_gain"]) < upper for x in temporal)
    assert lower < F(-20, 401) < F(-18, 401) < 0
    assert 0 < F(18, 401) < F(20, 401) < upper
    assert F(profile["zeta"]) < F(19, 400)
    c = cert["first_iteration_toy"]
    prior = list(map(F, c["L"]))
    # Since belief=prior, gain cancels identically. The rational value below
    # merely exercises the direct implementation at one negative gain.
    mu = {(0, i): prior[i] for i in range(2)}
    _, belief, _, residual = step([[0, 1]], [1], prior, mu, prior, [F(-3, 10)] * 2)
    assert belief == list(map(F, c["expected_R"])) and residual == [0]
    assert [int(x <= 0) for x in belief] == c["expected_decision"]
    return {"temporal_pair": temporal, "opposite_sign_alone_counterexample": original,
            "temporal_pair_inside_current_profile_gain_range": True,
            "temporal_pair_field_exceeds_profile_target_bound": True,
            "profile_sha256": sha(profile_path),
            "negative_memory_first_iteration": "passed"}


def ln_unit_interval(u, terms):
    """Bounds ln(u), 1<=u<=2, by positive atanh series and geometric tail."""
    assert F(1) <= u <= F(2)
    x = (u - 1) / (u + 1)
    lower = 2 * sum((x ** (2 * n + 1) / (2 * n + 1)
                     for n in range(terms)), F(0))
    tail = 2 * x ** (2 * terms + 1) / ((2 * terms + 1) * (1 - x * x))
    return lower, lower + tail


def log_odds_dyadic_bounds(p, terms, bits):
    assert 0 < p < F(1, 2)
    ratio = (1 - p) / p
    k = 0
    while ratio >= 2:
        ratio /= 2
        k += 1
    lo2, hi2 = ln_unit_interval(F(2), terms)
    lo, hi = ln_unit_interval(ratio, terms)
    lo, hi = k * lo2 + lo, k * hi2 + hi
    scale = 1 << bits
    low_n = (lo * scale).numerator // (lo * scale).denominator
    high_n = -((-hi * scale).numerator // (-hi * scale).denominator)
    assert F(low_n, scale) <= lo <= hi <= F(high_n, scale)
    return low_n, high_n


def verify_actual(cert):
    import numpy as np
    import stim

    c = cert["actual_dem_first_iteration"]
    source = ROOT / "python/tempo_bp/dem.py"
    spec = importlib.util.spec_from_file_location("lookahead_dem_construction", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    circuit_path = ROOT / c["circuit"]
    circuit = stim.Circuit.from_file(str(circuit_path))
    dem = circuit.detector_error_model(decompose_errors=False)
    matrices = module.dem_to_matrices(dem)
    h = matrices.check_matrix.tocsr()
    h.sort_indices()
    assert list(h.shape) == c["expected_shape"] and h.nnz == c["expected_edges"]
    rows = [list(map(int, h.indices[h.indptr[a]:h.indptr[a+1]]))
            for a in range(h.shape[0])]
    assert all(len(row) >= 2 for row in rows), "Certificate assumes no peeling."
    priors = [F(float(x)) for x in matrices.priors]
    distinct = sorted(set(priors))
    idx = {p: j for j, p in enumerate(distinct)}
    kind = [idx[p] for p in priors]
    bounds = [log_odds_dyadic_bounds(p, c["log_bound_series_terms"],
                                   c["dyadic_bound_bits"]) for p in distinct]
    fault = c["fault_column"]
    syndrome = [int(fault in row) for row in rows]
    assert [a for a, bit in enumerate(syndrome) if bit] == c["expected_syndrome_support"]

    # First-step beliefs are exact integer linear combinations of nine log
    # values. Every initial message is positive, so the outgoing min is the
    # log-odds associated with the largest OTHER input probability.
    coefficients = [[0] * len(distinct) for _ in priors]
    for i, typ in enumerate(kind):
        coefficients[i][typ] = 1
    for a, row in enumerate(rows):
        multiplier = 1 - 2 * syndrome[a]
        for i in row:
            typ = max(kind[j] for j in row if j != i)
            coefficients[i][typ] += multiplier
    intervals = []
    decision = []
    margins = []
    for coef in coefficients:
        low = sum(v * bounds[j][0 if v >= 0 else 1] for j, v in enumerate(coef))
        high = sum(v * bounds[j][1 if v >= 0 else 0] for j, v in enumerate(coef))
        assert low > 0 or high < 0, "A first-step hard decision is uncertified."
        decision.append(int(high < 0))
        intervals.append((low, high))
        margins.append(low if low > 0 else -high)
    support = [i for i, bit in enumerate(decision) if bit]
    assert support == c["expected_decision_support"] == [fault]
    assert [sum(decision[i] for i in row) % 2 for row in rows] == syndrome
    # Exact equality to the true error implies every logical observable agrees.
    bits = c["dyadic_bound_bits"]
    canonical_graph = json.dumps(rows, separators=(",", ":")).encode()
    return {"shape": list(h.shape), "edges": h.nnz,
            "prior_interpretation": "Exact binary64 probabilities produced by the documented DEM construction; exact natural logarithms enclosed rationally.",
            "circuit_sha256": sha(circuit_path), "dem_constructor_sha256": sha(source),
            "dem_text_sha256": hashlib.sha256(str(dem).encode()).hexdigest(),
            "canonical_rows_sha256": hashlib.sha256(canonical_graph).hexdigest(),
            "prior_bounds": [{"p": str(p), "L_lower_numerator": bounds[j][0],
                              "L_upper_numerator": bounds[j][1]} for j, p in enumerate(distinct)],
            "bound_denominator": 1 << bits,
            "hard_decision_support": support,
            "syndrome_support": c["expected_syndrome_support"],
            "minimum_certified_abs_R": str(F(min(margins), 1 << bits)),
            "minimum_certified_abs_R_decimal_for_reading": float(F(min(margins), 1 << bits)),
            "fault_R_interval": [str(F(x, 1 << bits)) for x in intervals[fault]],
            "every_real_gain": True,
            "reason": "Initialization R=L cancels the memory term exactly; decoded error equals the actual single fault."}


def main():
    cert = json.loads((HERE / "certificate.json").read_text())
    result = {"status": "passed", "toy": verify_toy(cert), "actual_dem": verify_actual(cert),
              "verifier_sha256": sha(Path(__file__)),
              "certificate_sha256": sha(HERE / "certificate.json")}
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "passed", "actual_margin": result["actual_dem"]["minimum_certified_abs_R"],
                      "actual_decision": result["actual_dem"]["hard_decision_support"]}))


if __name__ == "__main__":
    main()
