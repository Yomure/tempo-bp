"""Freeze the real NumPy diagnostic traces used in Fig. 2a, b and stored 2e data.

Run explicitly to regenerate source data; fig2.py only reads the frozen CSVs.
This script writes only to manuscript/figures/data and does not modify research.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
import numpy as np
import scipy
import stim

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "manuscript/figures/data"
sys.path.insert(0, str(ROOT / "research/mechanism"))
from sim import Sim, load_profile, problem_from_circuit

CIRCUIT = ROOT / "examples/circuits/bb144_memory_x_p0.004.stim"
SAMPLER_SEED = 777
SAMPLE_BATCH_SIZE = 128
SAMPLE_INDEX = 5
TEMPO_SEED = 0
CAP = 300
CONTROL_STEP = 84
RESPONSE_VARIABLES = {"lower": 3502, "upper": 3446}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def amplitude_row(sim, name, residual, observed):
    amplitude = np.abs(sim.R[0])
    decision = sim.decision()
    predicted_observables = np.asarray(sim.pb.O.dot(decision.T).T % 2, dtype=np.uint8)
    return {
        "mode": name,
        "iteration": sim.t,
        "median_abs_R": float(np.median(amplitude)),
        "max_abs_R": float(np.max(amplitude)),
        "median_abs_R_free": float(np.median(amplitude[sim.pb.free])),
        "unsatisfied_checks": int(residual.sum()),
        "converged": int(not sim.active[0]),
        "logical_observable_match": int(np.array_equal(predicted_observables, observed)),
    }


def extract():
    OUT.mkdir(parents=True, exist_ok=True)
    circuit, pb = problem_from_circuit(CIRCUIT)
    params = load_profile("bb144")
    syndromes, observables = circuit.compile_detector_sampler(seed=SAMPLER_SEED).sample(
        SAMPLE_BATCH_SIZE, separate_observables=True
    )
    syndrome = syndromes[[SAMPLE_INDEX]].astype(np.uint8)
    observed = observables[[SAMPLE_INDEX]].astype(np.uint8)
    write_csv("fig2_syndrome.csv", [
        {"detector_index": i, "syndrome_bit": int(bit)}
        for i, bit in enumerate(syndrome[0])
    ])
    write_csv("fig2_observables.csv", [
        {"observable_index": i, "observable_bit": int(bit)}
        for i, bit in enumerate(observed[0])
    ])
    rows, response, summaries = [], [], {}
    initial_gamma_sha = None
    for name, mode, gamma0 in [
        ("BP", "bp", 0.0),
        ("uniform_positive", "const", 0.1),
        ("uniform_negative", "const", -0.1),
        ("TEMPO-BP", "tempo", 0.0),
    ]:
        sim = Sim(pb, params, mode=mode, gamma0=gamma0)
        sim.init(syndrome, np.random.default_rng(TEMPO_SEED))
        if mode == "tempo":
            initial_gamma_sha = hashlib.sha256(sim.gamma.tobytes()).hexdigest()
        rows.append(amplitude_row(sim, name, sim.residual(sim.decision()), observed))
        for _ in range(CAP):
            info = sim.step()
            rows.append(amplitude_row(sim, name, info["r"], observed))
            if mode == "tempo" and sim.t == CONTROL_STEP:
                ctrl = info["ctrl"]
                Qnext = sim.field_sum(sim.c2v)[0]
                for role, variable in RESPONSE_VARIABLES.items():
                    v = variable
                    intercept = pb.L[v] + Qnext[v]
                    slope = ctrl["D"][0, v]
                    old = ctrl["gamma_old"][0, v]
                    chosen = sim.gamma[0, v]
                    raw = ctrl["raw"][0, v]
                    assert ctrl["upd"][0, v]
                    assert sim.R[0, v] > 0 and slope > params["denominator_eps"]
                    assert (raw < params["gamma_min"]) if role == "lower" else (raw > params["gamma_max"])
                    response.append({
                        "role": role,
                        "variable_index": v,
                        "control_iteration": sim.t,
                        "next_iteration": sim.t + 1,
                        "L": float(pb.L[v]),
                        "R_current": float(sim.R[0, v]),
                        "Q_next": float(Qnext[v]),
                        "intercept": float(intercept),
                        "slope": float(slope),
                        "target_U": float(ctrl["U"][0, v]),
                        "raw_target_gamma": float(raw),
                        "gamma_min": params["gamma_min"],
                        "gamma_max": params["gamma_max"],
                        "projected_target_gamma": float(np.clip(raw, params["gamma_min"], params["gamma_max"])),
                        "gamma_old": float(old),
                        "kappa": float(ctrl["kappa"][0, v]),
                        "residual_fraction_rho": float(ctrl["rho"][0, v]),
                        "gamma_chosen_actual": float(chosen),
                        "zeta": params["zeta"],
                        "predicted_old": float(ctrl["pred_old"][0, v]),
                        "predicted_chosen": float(ctrl["pred_new"][0, v]),
                    })
            if mode == "tempo" and sim.t == CONTROL_STEP + 1:
                for row in response:
                    v = row["variable_index"]
                    actual_next = float(sim.R[0, v])
                    row["observed_R_next"] = actual_next
                    row["prediction_abs_error"] = abs(actual_next - row["predicted_chosen"])
                    assert np.isclose(actual_next, row["predicted_chosen"], rtol=0, atol=1e-13)
            if not sim.active.any():
                break
        summaries[name] = {
            "iterations": sim.t,
            "converged": bool(not sim.active[0]),
            "final_unsatisfied_checks": rows[-1]["unsatisfied_checks"],
            "logical_observable_match": bool(rows[-1]["logical_observable_match"]),
            "final_median_abs_R": rows[-1]["median_abs_R"],
            "final_max_abs_R": rows[-1]["max_abs_R"],
        }
    assert summaries["TEMPO-BP"]["converged"]
    assert summaries["TEMPO-BP"]["iterations"] == 199
    assert all(not summaries[x]["converged"] for x in ("BP", "uniform_positive", "uniform_negative"))
    assert np.isfinite([r["median_abs_R"] for r in rows]).all()
    assert np.isfinite([r["max_abs_R"] for r in rows]).all()
    write_csv("fig2_trajectories.csv", rows)
    write_csv("fig2_response_parameters.csv", response)
    # Include a useful plotting range, exact raw targets, and all control-specific abscissae.
    gamma_grid = np.unique(np.concatenate([
        np.linspace(-0.5, 1.25, 351),
        [params["gamma_min"], params["gamma_max"]],
        [r[k] for r in response for k in ("raw_target_gamma", "gamma_old", "gamma_chosen_actual")],
    ]))
    write_csv("fig2_response_lines.csv", [
        {"role": row["role"], "variable_index": row["variable_index"], "gamma": float(gamma),
         "R_next": row["intercept"] + float(gamma) * row["slope"]}
        for row in response for gamma in gamma_grid
    ])
    sources = [CIRCUIT, ROOT / "research/mechanism/sim.py", ROOT / "python/tempo_bp/profiles/bb144.json",
               ROOT / "python/tempo_bp/dem.py", Path(__file__)]
    provenance = {
        "kind": "Selected real single-syndrome NumPy diagnostic, not a benchmark or population estimate",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "stim": stim.__version__},
        "circuit": str(CIRCUIT.relative_to(ROOT)),
        "physical_error_rate": 0.004,
        "code": "gross [[144,12,12]], X-memory",
        "detectors": pb.M, "variables": pb.N, "free_variables": int(pb.free.sum()), "edges": pb.E,
        "sampler_seed": SAMPLER_SEED, "sample_batch_size": SAMPLE_BATCH_SIZE,
        "sample_index_zero_based": SAMPLE_INDEX, "tempo_rng_seed": TEMPO_SEED,
        "syndrome_sha256_uint8": hashlib.sha256(syndrome.tobytes()).hexdigest(),
        "tempo_initial_gamma_sha256_float64": initial_gamma_sha,
        "iteration_cap": CAP,
        "params": params,
        "selection": {
            "initial_screen": "32 syndromes with Stim seed 7; four arms at cap 300. Sample 1 had fixed-arm failure and TEMPO success, but did not show persistent amplitude growth. Eight TEMPO seeds were screened on that initial candidate (0:193, 1:59, 2:42, 3:89, 4:55, 5:128, 6:41, 7:unconverged at 300). That candidate was rejected as uninformative about runaway, not as a performance failure.",
            "bounded_additional_screen": "128 fresh syndromes with Stim seed 777. Of 24 BP failures at cap 300, four also failed under uniform +0.1 with final median amplitude >1e10. The four were followed up with TEMPO seed 0 and uniform -0.1. Sample 5 is the lowest-index qualifying syndrome with TEMPO convergence after 50 and at most 300 iterations and no uniform -0.1 convergence. Its TEMPO trajectory converges at 199. Full intermediate outcomes are in fig2_additional_screen.json; this is illustrative post-selection, not a representative sample.",
            "response_selection": "At the same control step, choose positive-current-belief variables with response slopes >0.25, raw targets respectively below and above Gamma, old next-belief predictions respectively above +zeta and below -zeta, and absolute applied gamma changes >0.1. Minimize the largest endpoint amplitude over the two lines and all control steps. This selects step 84 and variables 3502 and 3446.",
            "post_selection": True,
        },
        "amplitude_definition": "Median and maximum of |R| over all 8784 detector-error-model variables; median over free variables also supplied. No normalization, smoothing, rescaling, extrapolation, or continuation past convergence.",
        "response_identity": "R_next(gamma) = (L + Q_next) + gamma * (R_current - L); lines condition on the same real saved look-ahead check update.",
        "applied_gamma": "Actual applied gamma is the clipped convex blend of old gamma and the projected raw target, with kappa. It is not the endpoint itself.",
        "prediction_max_abs_error": max(r["prediction_abs_error"] for r in response),
        "summaries": summaries,
        "limitations": [
            "A single deliberately selected syndrome and initialization; no statistical or representative-trajectory claim.",
            "The NumPy transcription differs from the native decoder in floating-point summation order; individual chaotic paths need not be bit-identical.",
            "The upper action mitigates the next negative belief but does not prevent its immediate sign flip or attain the target band.",
            "The two projected endpoint targets are outside the open-loop target crossings; finite blend steps need not attain the target band.",
            "No new native decoder calls and no benchmark-table data were used.",
        ],
    }
    screen_path = OUT / "fig2_additional_screen.json"
    if screen_path.exists():
        provenance["additional_screen_sha256"] = sha(screen_path)
    (OUT / "fig2_trajectory_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    extract_escape()
    print(json.dumps({"summaries": summaries, "response": response}, indent=2))


def extract_escape():
    """Copy stored exact dyadic evidence; never rerun the causal calculation."""
    source = ROOT / "research/tempo_causal_escape_20261112/escape_conditions_checks.json"
    data = json.loads(source.read_text())
    certificate = data["sample7_all_subsets"]["microscopic_certificate"]
    rows = []
    for branch, key in [("lower_replacement", "low_trace"), ("upper_kept", "high_trace")]:
        for step in certificate[key]:
            value = step["tracked"]["6901"]
            numerator = int(value["belief_numerator"])
            exponent = int(value["belief_exponent"])
            from fractions import Fraction
            exact = Fraction(numerator, 2 ** exponent)
            assert float(exact) == value["belief"]
            rows.append({
                "branch": branch, "variable_index": 6901,
                "step_after_control": step["step"], "iteration": 12 + step["step"],
                "belief": value["belief"], "belief_numerator": str(numerator),
                "belief_denominator_power_of_two": exponent,
                "belief_exact_fraction": str(exact),
                "unsatisfied_checks": len(step["invalid_checks"]),
                "syndrome_valid": int(step["valid"]),
                "observable_matches_frozen_target": int(step["logical_match"]),
                "held_gamma": certificate["gamma_low" if branch == "lower_replacement" else "gamma_high"],
            })
    write_csv("fig2_causal_escape.csv", rows)
    provenance = {
        "source": str(source.relative_to(ROOT)), "source_sha256": sha(source),
        "source_pointer": "sample7_all_subsets.microscopic_certificate",
        "method": "Extract stored exact values; no simulation or replay was run.",
        "sample_index_zero_based": 7, "control_time": 12, "variable_index_zero_based": 6901,
        "branch_comparison": "All seven original upper targets replaced by lower targets versus only variable 6901 retaining its original upper target; the branches differ in exactly one actual blended control action.",
        "selection_scope": "Post-selected terminal four-step window, exact dyadic arithmetic on the saved binary64 state and gains; not a population estimate or an exact-arithmetic certification of all preceding history.",
        "same_decisions_first_three_steps": certificate["identical_decisions_first_three_steps"],
        "fourth_step_only_changed_variable": certificate["fourth_step_only_changed_variable"],
        "final_low_residual_checks": certificate["column_checks"],
        "new_syndrome_samples": 0, "new_decoder_calls": 0,
    }
    (OUT / "fig2_causal_escape_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    extract()
