"""Open-loop disordered memory: does the sign of the memory strengths matter? (gross code, p = 0.4%)"""
import sys, time, json
from pathlib import Path
import numpy as np, stim
import tempo_ablate as ta
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
N = int(sys.argv[1]); CAP = int(sys.argv[2])
c = stim.Circuit.from_file(str(ROOT / "examples/circuits/bb144_memory_x_p0.004.stim"))
m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
det, obs = c.compile_detector_sampler(seed=20261113).sample(N, separate_observables=True)
O = m.observables_matrix.tocsr()
base = ta.load_profile("bb144").replace(total_iter=CAP, adapt=False)
arms = [("relay_interval", -0.22628432386414646, 0.6216020925981884),
        ("shifted_nonneg", 0.0, 0.8478864164623349),
        ("clipped_nonneg", 0.0, 0.6216020925981884),
        ("narrow_mixed", -0.1, 0.3),
        ("narrow_nonneg", 0.0, 0.4),
        ("negative_only", -0.3, 0.0),
        ("tempo_init", base.init_gamma_min, base.init_gamma_max)]
res = []
for name, lo, hi in arms:
    t0 = time.time()
    prm = base.replace(gamma_min=min(lo, base.gamma_min), gamma_max=max(hi, base.gamma_max), init_gamma_min=lo, init_gamma_max=hi)
    o = ta.TempoBP(m.check_matrix, m.priors, prm).decode_batch(det)
    wrong = ((O.dot(o["decoding"].T).T % 2).astype(np.uint8) != obs).any(axis=1)
    valid = np.asarray(o["valid"])
    r = dict(name=name, lo=lo, hi=hi, shots=N, cap=CAP, unconverged=int((~valid).sum()), failures=int((~valid | wrong).sum()),
             nonfinite=int(np.asarray(o["nonfinite"]).sum()), runaway=int((np.asarray(o["final_abs_posterior"]) > 1e12).sum()),
             mean_iter=float(np.mean(o["iterations"])), seconds=time.time() - t0)
    print(json.dumps(r), flush=True); res.append(r)
(OUT / f"dmem_N{N}_cap{CAP}.json").write_text(json.dumps(res, indent=1))
