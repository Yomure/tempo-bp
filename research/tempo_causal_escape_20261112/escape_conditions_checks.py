"""Independent exact-dyadic replay of frozen short causal windows.

The saved binary64 states/actions are interpreted as exact dyadic rationals.
Integer min-sum and integer variable updates do not use diagnostic_sim.Sim.
No new input sampling or formal decoder experiment is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "research/tempo_mechanism_followup_20261112"
sys.path.insert(0, str(OLD))
from diagnostic_sim import problem_from_circuit  # noqa: E402

NAMES = ("terminal_shot0_t12.npz", "terminal_shot1_t128.npz", "terminal_shot4_t276.npz")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dyadic(values):
    ratios = [float(x).as_integer_ratio() for x in values]
    exponent = max(d.bit_length() - 1 for _, d in ratios)
    integers = np.asarray([n << (exponent - (d.bit_length() - 1)) for n, d in ratios], dtype=object)
    return integers, exponent


def shift(values, amount):
    assert amount >= 0
    return values * (1 << amount)


def integer_check(mu, syndrome, indptr):
    out = np.empty(mu.size, dtype=object)
    for a in range(len(indptr) - 1):
        first, last = map(int, indptr[a:a + 2])
        row = mu[first:last]
        assert row.size >= 2
        absolute = [abs(x) for x in row]
        selected = min(range(row.size), key=absolute.__getitem__)
        minimum = absolute[selected]
        second = min(absolute[j] for j in range(row.size) if j != selected)
        common_sign = -1 if (int(syndrome[a]) + sum(x < 0 for x in row)) % 2 else 1
        for j, value in enumerate(row):
            out[first + j] = common_sign * (-1 if value < 0 else 1) * (second if j == selected else minimum)
    return out


def same_dyadic(a, ea, b, eb):
    scale = max(ea, eb)
    return np.array_equal(shift(a, scale - ea), shift(b, scale - eb))


def exact_window(pb, packet, gain, tracked=()):
    mu, emu = dyadic(packet["mu"])
    belief, er = dyadic(packet["R"])
    gamma, eg = dyadic(gain)
    prior, el = dyadic(pb.L)
    cached, ec = dyadic(packet["cached_m"])
    syndrome = packet["syndrome"].astype(np.uint8)
    target = packet["observable"].astype(np.uint8)
    initial_decision = np.asarray(belief <= 0, dtype=np.uint8)
    initial_residual = (np.asarray(pb.H @ initial_decision).ravel() % 2) ^ syndrome
    assert initial_residual.any(), "The frozen window must start before syndrome-valid absorption."
    recomputed = integer_check(mu, syndrome, pb.H.indptr)
    assert same_dyadic(cached, ec, recomputed, emu)
    horizon = int(packet["hit_time"] - packet["t"])
    records, decisions = [], []
    first_success = None
    for step in range(1, horizon + 1):
        if step == 1:
            messages, em = cached, ec
        else:
            messages, em = integer_check(mu, syndrome, pb.H.indptr), emu
        field = np.zeros(pb.N, dtype=object)
        for variable, value in zip(pb.edge_var, messages):
            field[int(variable)] += value
        ed = max(er, el)
        deviation = shift(belief, ed - er) - shift(prior, ed - el)
        enew = max(el, ed + eg, em)
        belief = (shift(prior, enew - el)
                  + shift(gamma * deviation, enew - (ed + eg))
                  + shift(field, enew - em))
        mu = belief[pb.edge_var] - shift(messages, enew - em)
        er = emu = enew
        decision = np.asarray(belief <= 0, dtype=np.uint8)
        residual = (np.asarray(pb.H @ decision).ravel() % 2) ^ syndrome
        observable = np.asarray(pb.O @ decision).ravel() % 2
        valid = not residual.any()
        if valid and first_success is None:
            first_success = step
        margin = min(abs(x) for x in belief)
        records.append(dict(step=step, invalid_checks=np.flatnonzero(residual).tolist(),
                            valid=bool(valid), observable=observable.tolist(),
                            logical_match=bool(np.array_equal(observable, target)),
                            minimum_belief_margin_numerator=str(margin),
                            common_denominator_exponent=er,
                            minimum_belief_margin_float=float(margin / (1 << er)),
                            tracked={str(i): {"belief_numerator": str(belief[i]),
                                "belief_exponent": er, "field_numerator": str(field[i]),
                                "field_exponent": em, "belief": float(belief[i] / (1 << er)),
                                "field": float(field[i] / (1 << em))} for i in tracked}))
        decisions.append(decision)
    return dict(first_success=first_success, steps=records, cached_check_exact=True,
                initial_invalid_checks=np.flatnonzero(initial_residual).tolist()), decisions


def dual_obstruction(H, flexible, residual):
    """Return a row-combination certificate y H_F=0, y r=1 if inconsistent."""
    block = H[:, flexible].toarray().astype(np.uint8)
    basis = {}
    for a, vector in enumerate(block):
        row = int.from_bytes(np.packbits(vector, bitorder="little").tobytes(), "little")
        rhs, witness = int(residual[a]), 1 << a
        while row:
            pivot = row.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = (row, rhs, witness)
                break
            previous, bit, combination = basis[pivot]
            row ^= previous
            rhs ^= bit
            witness ^= combination
        if not row and rhs:
            y = np.asarray([(witness >> j) & 1 for j in range(H.shape[0])], dtype=np.uint8)
            assert not np.any(np.asarray(y @ block).ravel() % 2)
            assert int(y @ residual) % 2 == 1
            return dict(possible=False, dual_rows=np.flatnonzero(y).tolist())
    return dict(possible=True, rank=len(basis))


def cone_checks(pb, packet, original_decisions, lower_decisions):
    from scipy import sparse
    flexible = packet["upper"].astype(bool).copy()
    target_s = packet["syndrome"].astype(np.uint8)
    target_o = packet["observable"].astype(np.uint8)
    augmented = sparse.vstack((pb.H, pb.O), format="csr")
    rows = []
    for j, (actual, baseline) in enumerate(zip(original_decisions, lower_decisions), 1):
        changed = actual != baseline
        assert not np.any(changed & ~flexible)
        residual_s = (np.asarray(pb.H @ baseline).ravel() % 2) ^ target_s
        residual_o = (np.asarray(pb.O @ baseline).ravel() % 2) ^ target_o
        syn = dual_obstruction(pb.H, flexible, residual_s)
        strict = dual_obstruction(augmented, flexible, np.concatenate((residual_s, residual_o)))
        rows.append(dict(step=j, causal_cone_variables=int(flexible.sum()),
                         actual_decision_differences=int(changed.sum()),
                         actual_difference_variables=np.flatnonzero(changed).tolist(),
                         syndrome_completion=syn, logical_completion=strict))
        touched = np.asarray(pb.H.astype(np.int64) @ flexible.astype(np.int64)).ravel() > 0
        flexible |= np.asarray(pb.H.T.astype(np.int64) @ touched.astype(np.int64)).ravel() > 0
    return rows


def summarize_fraction(value):
    return {"numerator": str(value.numerator), "denominator": str(value.denominator),
            "float": float(value)}


def tracked_fraction(record, variable, quantity):
    value = record["tracked"][str(variable)]
    return Fraction(int(value[quantity + "_numerator"]), 1 << value[quantity + "_exponent"])


def all_subsets(pb, packet):
    upper = np.flatnonzero(packet["upper"])
    assert len(upper) == 7
    baseline = np.where(packet["upper"], packet["gamma_lower"], packet["gamma"])
    records, traces = [], {}
    for mask in range(1 << len(upper)):
        selected = upper[[bool(mask & (1 << j)) for j in range(len(upper))]]
        gain = baseline.copy()
        gain[selected] = packet["gamma"][selected]
        tracked = (6901,) if len(selected) == 0 or selected.tolist() == [6901] else ()
        replay, decisions = exact_window(pb, packet, gain, tracked=tracked)
        valid = replay["first_success"] is not None
        if tracked:
            traces[tuple(selected.tolist())] = (replay, decisions)
        records.append(dict(mask=mask, restored_upper_variables=selected.tolist(),
            first_success=replay["first_success"],
            final_invalid_checks=replay["steps"][-1]["invalid_checks"],
            final_logical_match=replay["steps"][-1]["logical_match"] if valid else None))
    successes = [r["first_success"] is not None for r in records]
    exact_iff_variables = [int(variable) for j, variable in enumerate(upper)
        if all(successes[mask] == bool(mask & (1 << j)) for mask in range(len(records)))]
    assert exact_iff_variables == [6901]
    assert all(r["first_success"] == 4 for r in records if r["first_success"] is not None)
    assert all(r["final_logical_match"] for r in records if r["first_success"] is not None)
    low, dl = traces[()]
    high, dh = traces[(6901,)]
    assert all(np.array_equal(a, b) for a, b in zip(dl[:3], dh[:3]))
    assert np.flatnonzero(dl[3] != dh[3]).tolist() == [6901]
    i = 6901
    gl, gh = Fraction.from_float(float(baseline[i])), Fraction.from_float(float(packet["gamma"][i]))
    prior = Fraction.from_float(float(pb.L[i]))
    rl3 = tracked_fraction(low["steps"][2], i, "belief")
    rh3 = tracked_fraction(high["steps"][2], i, "belief")
    rl4 = tracked_fraction(low["steps"][3], i, "belief")
    rh4 = tracked_fraction(high["steps"][3], i, "belief")
    ql4 = tracked_fraction(low["steps"][3], i, "field")
    qh4 = tracked_fraction(high["steps"][3], i, "field")
    retention = (gh - gl) * (rl3 - prior)
    propagated = gh * (rh3 - rl3)
    field = qh4 - ql4
    assert rh4 - rl4 == retention + propagated + field
    assert retention > 0 and propagated < 0 and field < 0
    lower_state_raise_last_gain = rl4 + (gh - gl) * (rl3 - prior)
    upper_state_lower_last_gain = rh4 - (gh - gl) * (rh3 - prior)
    lower_state_threshold = -(prior + ql4) / (rl3 - prior)
    upper_state_threshold = -(prior + qh4) / (rh3 - prior)
    assert lower_state_raise_last_gain > 0
    assert upper_state_lower_last_gain < 0
    assert gl < lower_state_threshold < gh and gl < upper_state_threshold < gh
    neighbors = pb.H[:, i].nonzero()[0].tolist()
    assert low["steps"][-1]["invalid_checks"] == neighbors
    microscopic = dict(variable=i, gamma_low=float(gl), gamma_high=float(gh), prior=float(prior),
        initial_belief=float(packet["R"][i]), prior_weak_positive=False,
        identical_decisions_first_three_steps=True, fourth_step_only_changed_variable=i,
        column_checks=neighbors, low_trace=low["steps"], high_trace=high["steps"],
        fourth_step_decomposition={"gain_retention": summarize_fraction(retention),
            "propagated_belief": summarize_fraction(propagated),
            "changed_check_field": summarize_fraction(field),
            "sum": summarize_fraction(rh4 - rl4)},
        same_state_last_step_gain_interventions={
            "raise_gain_on_lower_state_belief": summarize_fraction(lower_state_raise_last_gain),
            "lower_gain_on_upper_state_belief": summarize_fraction(upper_state_lower_last_gain),
            "lower_state_positive_belief_gain_threshold": summarize_fraction(lower_state_threshold),
            "upper_state_positive_belief_gain_threshold": summarize_fraction(upper_state_threshold),
            "scope": "direct terminal-step gain switch, not a scheduled TEMPO control action"})
    assert microscopic["initial_belief"] > microscopic["prior"]
    return dict(upper_variables=upper.tolist(), subsets=len(records),
                success_count=sum(successes), exact_success_iff_variables=exact_iff_variables,
                all_successes_logically_correct=True, subsets_records=records,
                microscopic_certificate=microscopic)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet-dir", type=Path, default=None)
    args = parser.parse_args()
    packet_dir = args.packet_dir or (HERE / "evidence")
    if not (packet_dir / NAMES[0]).exists():
        packet_dir = ROOT / "tmp/tempo_causal_escape_20261112"
    circuit = ROOT / "examples/circuits/bb144_memory_x_p0.004.stim"
    _, pb = problem_from_circuit(circuit)
    assert not pb.steps
    with np.load(OLD / "evidence/bb144_dem_matrix.npz") as frozen:
        assert np.array_equal(pb.H.indptr, frozen["indptr"])
        assert np.array_equal(pb.H.indices, frozen["indices"])
    output = dict(method="exact common-denominator dyadic integer arithmetic",
                  object="saved binary64 state and action values, not full-history real-arithmetic trajectory",
                  new_syndrome_samples=0, native_decoder_calls=0, short_counterfactual_windows=134,
                  cases=[], provenance={str(circuit.relative_to(ROOT)): sha(circuit),
                                      str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
                                      str((OLD / "diagnostic_sim.py").relative_to(ROOT)): sha(OLD / "diagnostic_sim.py"),
                                      "python/tempo_bp/dem.py": sha(ROOT / "python/tempo_bp/dem.py"),
                                      str((OLD / "evidence/bb144_dem_matrix.npz").relative_to(ROOT)):
                                          sha(OLD / "evidence/bb144_dem_matrix.npz")},
                  reconstructed_prior_L_binary64_sha256=hashlib.sha256(pb.L.tobytes()).hexdigest())
    for name in NAMES:
        path = packet_dir / name
        with np.load(path) as data:
            packet = {key: data[key] for key in data.files}
        original, ds_a = exact_window(pb, packet, packet["gamma"])
        lower_gain = np.where(packet["upper"], packet["gamma_lower"], packet["gamma"])
        lower, ds_b = exact_window(pb, packet, lower_gain)
        horizon = int(packet["hit_time"] - packet["t"])
        assert original["first_success"] == horizon
        assert original["steps"][-1]["logical_match"]
        assert lower["first_success"] is None
        row = dict(sample_index=int(packet["sample_index"]), control_time=int(packet["t"]),
                   horizon=horizon, upper_variables=np.flatnonzero(packet["upper"]).tolist(),
                   original=original, upper_replaced_by_lower=lower,
                   causal_cones=cone_checks(pb, packet, ds_a, ds_b))
        output["cases"].append(row)
        output["provenance"][str(path.relative_to(ROOT))] = sha(path)
        print(json.dumps({"sample": row["sample_index"], "horizon": horizon,
                          "original_first_success": original["first_success"],
                          "lower_final_invalid": len(lower["steps"][-1]["invalid_checks"]),
                          "cone_sizes": [x["causal_cone_variables"] for x in row["causal_cones"]]}), flush=True)
        if int(packet["sample_index"]) == 7:
            output["sample7_all_subsets"] = all_subsets(pb, packet)
            print(json.dumps({"exact_subsets": 128, "success_count":
                output["sample7_all_subsets"]["success_count"], "success_iff_variable":
                output["sample7_all_subsets"]["exact_success_iff_variables"]}), flush=True)
    output["status"] = "passed"
    (HERE / "escape_conditions_checks.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
