"""Population-level controller ablation and uniform-memory sweep on the gross code (p = 0.4%).

Uses the research copy of the decoder (tempo_ablate), whose mode 0 is bit-identical to production.
Every arm decodes the same syndromes with the same per-shot initial memory field. Diagnostics, not a benchmark.
"""
import sys, time, json
from pathlib import Path
import numpy as np, stim
import tempo_ablate as ta

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
which = sys.argv[1]
N = int(sys.argv[2]); CAP = int(sys.argv[3])
code = sys.argv[4] if len(sys.argv) > 4 else "bb144"
c = stim.Circuit.from_file(str(ROOT / f"examples/circuits/{code}_memory_x_p0.004.stim"))
m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
det, obs = c.compile_detector_sampler(seed=20261113).sample(N, separate_observables=True)
O = m.observables_matrix.tocsr()
base = ta.load_profile(code).replace(total_iter=CAP)

def run(name, prm):
    t0 = time.time()
    o = ta.TempoBP(m.check_matrix, m.priors, prm).decode_batch(det)
    logical = (O.dot(o["decoding"].T).T % 2).astype(np.uint8)
    wrong = (logical != obs).any(axis=1)
    valid = np.asarray(o["valid"])
    fail = ~valid | wrong
    res = dict(name=name, shots=N, cap=CAP, unconverged=int((~valid).sum()), wrong_class=int((valid & wrong).sum()),
               failures=int(fail.sum()), nonfinite=int(np.asarray(o["nonfinite"]).sum()),
               mean_iter=float(np.mean(o["iterations"])), p99_iter=float(np.quantile(o["iterations"], .99)),
               amp_median=float(np.median(o["max_abs_posterior"])),
               amp_q99=float(np.quantile(np.where(np.isfinite(o["max_abs_posterior"]), o["max_abs_posterior"], 1e308), .99)),
               runaway=int((np.asarray(o["final_abs_posterior"]) > 1e12).sum()),
               ctrl_events=np.asarray(o["ctrl_events"]).sum(axis=0).tolist(), ctrl_dgamma=np.asarray(o["ctrl_dgamma"]).sum(axis=0).tolist(),
               seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    np.savez_compressed(OUT / f"{which}_{code}_{name}.npz", valid=valid, wrong=wrong, iterations=o["iterations"],
                        prior_cost=o["prior_cost"], max_abs=o["max_abs_posterior"], final_abs=o["final_abs_posterior"],
                        nonfinite=o["nonfinite"], ctrl_events=o["ctrl_events"], ctrl_dgamma=o["ctrl_dgamma"])
    return res

results = []
if which == "ablation":
    arms = [
        ("tempo", base),
        ("always_lower", base.replace(control_mode=1)),
        ("blind_decay", base.replace(control_mode=2)),
        ("nonnegative", base.replace(gamma_min=0.0)),
        ("no_residual_gate", base.replace(beta=0.0, kappa0=base.kappa0 * (1 - base.beta))),
        ("always_upper", base.replace(control_mode=3)),
        ("static", base.replace(adapt=False)),
        ("bp", base.replace(adapt=False, gamma_min=0.0, init_gamma_min=0.0, init_gamma_max=1e-18)),
    ]
elif which == "sweep":
    arms = []
    for g in (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
        arms.append((f"gamma_{g:+.2f}", base.replace(adapt=False, gamma_min=min(g, base.gamma_min) - 1e-9, gamma_max=max(g + 1e-9, base.gamma_max),
                                                      init_gamma_min=g, init_gamma_max=g + 1e-12)))
    arms.append(("tempo", base))
for name, prm in arms:
    results.append(run(name, prm))
(OUT / f"{which}_{code}_N{N}_cap{CAP}.json").write_text(json.dumps(results, indent=1))
