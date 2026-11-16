"""Growth rate of belief magnitudes versus uniform memory strength on shots where BP is trapped."""
import numpy as np
from sim import *
circuit, pb = problem_from_circuit(ROOT/"examples/circuits/bb144_memory_x_p0.004.stim")
prm = load_profile("bb144")
det, _ = circuit.compile_detector_sampler(seed=11).sample(600, separate_observables=True)
sim = Sim(pb, prm, mode="bp"); sim.run(det, 150, np.random.default_rng(0))
S = det[np.flatnonzero(sim.active)[:40]]
print("trapped shots used:", S.shape[0])
T = 320
for g in (-0.2, -0.1, -0.05, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
    tr = []
    sim = Sim(pb, prm, mode="const", gamma0=g)
    sim.init(S, np.random.default_rng(1))
    for t in range(T):
        sim.step()
        with np.errstate(all="ignore"):
            tr.append(np.where(sim.active, np.log(np.median(np.abs(sim.R), axis=1)), np.nan))
    tr = np.array(tr)                                  # T x shots: log median |R_i|
    act = sim.active
    slope = (tr[T - 1] - tr[T // 2]) / (T - 1 - T // 2)
    s = slope[act & np.isfinite(slope)]
    print("gamma %+.2f  still trapped %2d/40   log-growth per iteration of median|R|: median %+.4f  IQR [%+.4f, %+.4f]   ln(1+gamma)=%+.4f   median|R| at end: %.3g" %
          (g, act.sum(), np.median(s) if s.size else np.nan, *(np.quantile(s, [.25, .75]) if s.size else (np.nan, np.nan)), np.log1p(g), np.nanmedian(np.exp(tr[T - 1][act])) if act.any() else np.nan))
