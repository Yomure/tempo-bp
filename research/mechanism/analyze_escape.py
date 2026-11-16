"""Per-syndrome escape statistics from escape_*.npz."""
import sys, numpy as np
from scipy import stats
f = sys.argv[1]
d = np.load(f)
T, V, it0 = d["T"].astype(float), d["V"], d["it0"]
N0 = int(d["N0"]); nh = int(d["n_hard_total"])
CAP = 10000
nsel = T.shape[0]
hard = it0 > 100
print("syndromes:", nsel, "hard:", hard.sum(), "easy:", (~hard).sum(), "seeds per syndrome:", T.shape[1])
print("population: P(T>100) = %.4f" % (nh / N0))
# censored shifted-exponential MLE per syndrome
t0 = T.min(axis=1)                       # onset
conv = V.sum(axis=1)
lam = conv / np.maximum((np.minimum(T, CAP) - t0[:, None]).sum(axis=1), 1.0)
mean = np.where(V, T, np.nan)
cv = np.nanstd(mean, axis=1) / np.nanmean(mean, axis=1)
print("fraction of seeds converged per hard syndrome: min %.2f, share of syndromes with all seeds converged %.2f, with none %.3f" %
      ((conv[hard] / T.shape[1]).min(), np.mean(conv[hard] == T.shape[1]), np.mean(conv[hard] == 0)))
print("CV of T within syndrome (hard, fully converged): quantiles", np.round(np.nanquantile(cv[hard & (conv == T.shape[1])], [.1, .25, .5, .75, .9]), 2))
# data collapse: x = lam * (T - t0) for converged runs of fully converged hard syndromes
ok = hard & (conv == T.shape[1])
x = (lam[ok, None] * (T[ok] - t0[ok, None])).ravel()
x = x[x > 0]
for q in (0.5, 1, 2, 3, 4):
    print("  collapse: P(x > %.1f) = %.4f   exp(-x) = %.4f" % (q, np.mean(x > q), np.exp(-q)))
print("KS distance to Exp(1) after collapse: %.3f (n=%d)" % (stats.kstest(x, "expon").statistic, x.size))
# hardness spectrum
lh = lam[hard]
print("escape rate lambda over hard syndromes: quantiles", np.quantile(lh, [.01, .05, .1, .25, .5, .75, .9, .99]))
print("1/lambda (mean escape time): median %.0f, 90%% %.0f, max %.0f; ratio q90/q10 of lambda: %.1f" % (np.median(1 / lh), np.quantile(1 / lh, .9), (1 / lh).max(), np.quantile(lh, .9) / np.quantile(lh, .1)))
# small-lambda exponent: P(lambda <= x | hard) ~ x^alpha ; Hill-type estimate on the lower tail
for frac in (0.5, 0.3, 0.2):
    k = int(frac * lh.size); s = np.sort(lh)[:k + 1]
    alpha = k / np.sum(np.log(s[-1] / s[:-1]))
    print("  lower-tail exponent alpha (lowest %d%%): %.2f" % (100 * frac, alpha))
# reconstruct the population tail from per-syndrome exponentials
ts = np.array([200, 500, 1000, 2000, 5000, 10000])
S_emp = np.array([np.mean(d["it_all"] > t) | 0 if False else np.mean(~(d["valid_all"] & (d["it_all"] <= t))) for t in ts])
S_seed = (nh / N0) * np.array([np.mean(~(V[hard] & (T[hard] <= t))) for t in ts])
S_model = (nh / N0) * np.array([np.mean(np.exp(-lh * np.maximum(t - t0[hard], 0))) for t in ts])
print("t        ", ts)
print("S(t) one run per shot (N0 shots):   ", np.round(S_emp, 5))
print("S(t) resampled seeds, hard only:    ", np.round(S_seed, 5))
print("S(t) mixture of exponentials model: ", np.round(S_model, 5))
sl = lambda S: np.round(np.log(S[1:] / S[:-1]) / np.log(ts[1:] / ts[:-1]), 2)
print("local slopes emp / seeds / model:", sl(S_emp), sl(S_seed), sl(S_model))
# does single-run time predict the rate?  and syndrome weight
w = d["weight"][d["sel"]]
print("Spearman(lambda, 1/it0) hard: %.2f ; Spearman(lambda, syndrome weight) all selected: %.2f" %
      (stats.spearmanr(lh, 1 / it0[hard]).correlation, stats.spearmanr(lam, w).correlation))
# m-member portfolio vs serial for identical members: resample
rng = np.random.default_rng(0)
for m in (2, 4, 8):
    tau = 1205
    idx = rng.integers(0, T.shape[1], size=(hard.sum(), 200, m))
    Th = T[hard]; Vh = V[hard]
    tt = np.take_along_axis(Th[:, None, :].repeat(200, 1), idx, axis=2); vv = np.take_along_axis(Vh[:, None, :].repeat(200, 1), idx, axis=2)
    par = np.mean(~((vv & (tt <= tau)).any(axis=2)))
    ser = np.mean(~(Vh & (Th <= m * tau))) if m * tau <= CAP else np.nan
    print("identical members m=%d cap %d: parallel unconverged %.4f | serial cap %d: %.4f (within hard set)" % (m, tau, par, m * tau, ser))
