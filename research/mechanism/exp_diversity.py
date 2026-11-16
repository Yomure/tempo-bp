"""Parameter diversity versus seed multiplicity at equal budget (gross code, p = 0.4%).

A: the 15 frozen ensemble members (different controller parameters), 1,205 iterations each.
B: 15 replicas of member 1 (the single-trajectory parameters) that differ only in the random seed.
Same syndromes, same per-member cap, minimum-weight selection in both. Diagnostics, not a benchmark.
"""
import sys, time, json
from pathlib import Path
import numpy as np, stim
import tempo_ablate as ta

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
code, ens = "bb144", "bb144-m15"
c = stim.Circuit.from_file(str(ROOT / f"examples/circuits/{code}_memory_x_p0.004.stim"))
m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
det, obs = c.compile_detector_sampler(seed=20261114).sample(N, separate_observables=True)
O = m.observables_matrix.tocsr()
members, cap = ta.load_ensemble(ens)

def decode(prm):
    o = ta.TempoBP(m.check_matrix, m.priors, prm).decode_batch(det)
    wrong = ((O.dot(o["decoding"].T).T % 2).astype(np.uint8) != obs).any(axis=1)
    return dict(valid=np.asarray(o["valid"]), wrong=wrong, it=np.asarray(o["iterations"]), cost=np.asarray(o["prior_cost"]))

def nested(runs):
    V = np.stack([r["valid"] for r in runs]); W = np.stack([r["wrong"] for r in runs])
    C = np.stack([r["cost"] for r in runs]); I = np.stack([r["it"] for r in runs])
    rows = []
    col = np.arange(V.shape[1])
    for k in range(1, len(runs) + 1):
        v, w, cst, it = V[:k], W[:k], C[:k], I[:k]
        win = np.argmin(np.where(v, cst, np.inf), axis=0); win = np.where(v.any(axis=0), win, 0)
        fail = ~(v[win, col] & ~w[win, col])
        oracle = ~(v & ~w).any(axis=0)
        rows.append(dict(m=k, unconverged=int((~v.any(axis=0)).sum()), failures=int(fail.sum()), oracle_failures=int(oracle.sum()),
                         mean_depth=float(it.max(axis=0).mean())))
    distinct = np.array([len(np.unique(np.round(C[:, j][V[:, j]], 6))) for j in range(V.shape[1])])
    return rows, distinct

t0 = time.time()
A = [decode(p.replace(total_iter=cap)) for p in members]
print("A done %.0fs" % (time.time() - t0), flush=True)
B = [decode(members[0].replace(total_iter=cap, seed=1000 + r)) for r in range(len(members))]
print("B done %.0fs" % (time.time() - t0), flush=True)
ra, da = nested(A); rb, db = nested(B)
out = dict(shots=N, cap=cap, diverse=ra, replicas=rb,
           distinct_median=dict(diverse=float(np.median(da)), replicas=float(np.median(db))),
           distinct_hist=dict(diverse=np.bincount(da, minlength=16).tolist(), replicas=np.bincount(db, minlength=16).tolist()),
           single_member_failures=dict(diverse=[int((~(r["valid"] & ~r["wrong"])).sum()) for r in A],
                                       replicas=[int((~(r["valid"] & ~r["wrong"])).sum()) for r in B]))
(OUT / f"diversity_{code}_N{N}.json").write_text(json.dumps(out, indent=1))
np.savez_compressed(OUT / f"diversity_{code}_N{N}.npz",
                    A_valid=np.stack([r["valid"] for r in A]), A_wrong=np.stack([r["wrong"] for r in A]), A_it=np.stack([r["it"] for r in A]), A_cost=np.stack([r["cost"] for r in A]),
                    B_valid=np.stack([r["valid"] for r in B]), B_wrong=np.stack([r["wrong"] for r in B]), B_it=np.stack([r["it"] for r in B]), B_cost=np.stack([r["cost"] for r in B]))
for k in (1, 2, 4, 8, 15):
    print("m=%2d  diverse: unconv %4d fail %4d oracle %4d depth %.0f | replicas: unconv %4d fail %4d oracle %4d depth %.0f" %
          (k, ra[k-1]["unconverged"], ra[k-1]["failures"], ra[k-1]["oracle_failures"], ra[k-1]["mean_depth"],
           rb[k-1]["unconverged"], rb[k-1]["failures"], rb[k-1]["oracle_failures"], rb[k-1]["mean_depth"]))
print("median distinct solutions: diverse %.0f, replicas %.0f" % (np.median(da), np.median(db)))
