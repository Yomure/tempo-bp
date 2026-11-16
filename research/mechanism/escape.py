"""Escape-time statistics: decode the same hard syndromes with many independent memory fields."""
import sys, time, json
from pathlib import Path
import numpy as np, stim
from tempo_bp import TempoBP, dem_to_matrices, load_profile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
code = sys.argv[1] if len(sys.argv) > 1 else "bb144"
N0 = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
NH = int(sys.argv[3]) if len(sys.argv) > 3 else 200
R = int(sys.argv[4]) if len(sys.argv) > 4 else 64
circuit = stim.Circuit.from_file(str(ROOT / f"examples/circuits/{code}_memory_x_p0.004.stim"))
m = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
det, obs = circuit.compile_detector_sampler(seed=20261112).sample(N0, separate_observables=True)
prm = load_profile(code)
dec = TempoBP(m.check_matrix, m.priors, prm)
t0 = time.time(); out = dec.decode_batch(det); print("pass1 %.1fs" % (time.time() - t0))
it = np.asarray(out["iterations"]); valid = np.asarray(out["valid"])
print("unconverged", (~valid).mean(), "mean it", it.mean(), "quantiles", np.quantile(it, [.5, .9, .99, .999]))
rng = np.random.default_rng(0)
hard = np.flatnonzero(it > 100)
print("hard shots (>100 it):", hard.size, hard.size / N0)
sel = rng.choice(hard, size=min(NH, hard.size), replace=False)
easy = rng.choice(np.flatnonzero(it <= 100), size=max(1, NH // 4), replace=False)
sel = np.concatenate([sel, easy])
T = np.zeros((sel.size, R), np.int64); V = np.zeros((sel.size, R), bool); C = np.zeros((sel.size, R))
t0 = time.time()
for k, s in enumerate(sel):
    o = dec.decode_batch(np.repeat(det[s:s + 1], R, axis=0), shots=np.arange(10_000_000 + 1000 * k, 10_000_000 + 1000 * k + R))
    T[k] = o["iterations"]; V[k] = o["valid"]; C[k] = o["prior_cost"]
    if k % 20 == 0: print(k, "%.0fs" % (time.time() - t0), flush=True)
np.savez(OUT / f"escape_{code}_N{N0}_H{NH}_R{R}.npz", sel=sel, n_hard_total=hard.size, N0=N0, T=T, V=V, C=C, it0=it[sel], valid0=valid[sel], it_all=it, valid_all=valid, weight=det.sum(axis=1))
print("saved")
