"""Controller diagnostics on hard gross-code shots: saturation, proportional-law identity, belief scale."""
import numpy as np, time
from sim import *
circuit, pb = problem_from_circuit(ROOT/"examples/circuits/bb144_memory_x_p0.004.stim")
prm = load_profile("bb144")
det, obs = circuit.compile_detector_sampler(seed=11).sample(3000, separate_observables=True)
# pick hard shots with a quick BP pre-pass (unconverged after 60 iterations)
sim = Sim(pb, prm, mode="bp"); rng = np.random.default_rng(0)
sim.run(det[:1500], 60, rng)
hard = np.flatnonzero(sim.active)[:48]
S = det[:1500][hard]
print("hard shots:", hard.size)
stats = dict(n=0, sat_lo=0, sat_hi=0, inside=0, flip_pred=0, kappa=[], err=[], rho_pos=0, maxR=[], absR_med=[], gam=[])
def rec(sim, info):
    stats["maxR"].append(np.abs(sim.R[sim.active]).max() if sim.active.any() else np.nan)
    if "ctrl" in info:
        c = info["ctrl"]; u = c["upd"]
        stats["n"] += int(u.sum()); stats["sat_lo"] += int((c["sat_lo"] & u).sum()); stats["sat_hi"] += int((c["sat_hi"] & u).sum())
        inside = u & ~c["sat_lo"] & ~c["sat_hi"]; stats["inside"] += int(inside.sum())
        stats["kappa"].append(c["kappa"][u]); stats["rho_pos"] += int((u & (c["rho"] > 0)).sum())
        # proportional law: pred_new == (1-kappa) pred_old + kappa U when unsaturated
        lhs = c["pred_new"][inside]; rhs = ((1 - c["kappa"]) * c["pred_old"] + c["kappa"] * c["U"])[inside]
        stats["err"].append(np.abs(lhs - rhs).max() if lhs.size else 0.0)
        stats["flip_pred"] += int((u & (np.sign(c["pred_new"]) != np.sign(c["pred_old"]))).sum())
        stats["gam"].append(sim.gamma[sim.active].ravel()[::50])
        stats.setdefault("pending", []).append((c["pred_new"].copy(), sim.active.copy()))
    elif stats.get("pending"):
        pred, act = stats["pending"].pop()
        a = act  # iteration right after a control step: realized belief must equal the prediction
        stats.setdefault("real_err", []).append(np.abs(sim.R[a] - pred[a]).max() / max(1.0, np.abs(pred[a]).max()))
t0 = time.time()
sim = Sim(pb, prm, mode="tempo"); out = sim.run(S, 400, np.random.default_rng(1), record=rec)
print("tempo: converged %d/%d in 400 its, %.0fs" % (out["converged"].sum(), S.shape[0], time.time() - t0))
n = stats["n"]; k = np.concatenate(stats["kappa"])
print("updates:", n, " sat_lo %.3f sat_hi %.3f inside %.3f" % (stats["sat_lo"]/n, stats["sat_hi"]/n, stats["inside"]/n))
print("kappa quantiles", np.quantile(k, [.1,.5,.9,.99]), " share with unsatisfied neighbour %.4f" % (stats["rho_pos"]/n))
print("sign of predicted belief changed by update: %.4f" % (stats["flip_pred"]/n))
print("proportional-law max abs error (unsaturated):", max(stats["err"]))
print("realized vs predicted next belief, max rel error:", max(stats["real_err"]))
print("max|R| over time (tempo): start %.1f, median %.1f, max %.1f" % (stats["maxR"][0], np.nanmedian(stats["maxR"]), np.nanmax(stats["maxR"])))
g = np.concatenate(stats["gam"]); print("gamma quantiles during run", np.quantile(g, [.01,.1,.5,.9,.99]), "at bounds lo %.3f hi %.3f" % (np.mean(g <= prm["gamma_min"]+1e-12), np.mean(g >= prm["gamma_max"]-1e-12)))
# open loop growth
for mode, kw in (("bp", {}), ("const", dict(gamma0=0.15)), ("static", {})):
    mr = []
    sim = Sim(pb, prm, mode=mode, **kw)
    out = sim.run(S, 400, np.random.default_rng(1), record=lambda s, i: mr.append(np.abs(s.R[s.active]).max(axis=1) if s.active.any() else np.array([np.nan])))
    last = mr[-1]; mid = mr[199]
    print(mode, "converged", int(out["converged"].sum()), " max|R| per shot at t=200: med %.3g max %.3g ; t=400: med %.3g max %.3g" % (np.median(mid), np.max(mid), np.median(last), np.max(last)))
