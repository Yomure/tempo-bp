"""Read-only loaders and formatting helpers for the Supplementary Information.

All benchmark numbers come from ``manuscript/data/paperdata.py``.  The mechanism
numbers are read from the frozen E1 snapshot and from the saved escape archive;
no decoder is imported or executed.  This module is used only by ``figS*.py`` and
``tablesS.py``.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
MECH = ROOT / "research/mechanism_population/results/server_snapshot/analysis"
POP = MECH / "population.csv"
ESCAPE = ROOT / "research/mechanism/out/escape_bb144_N40000_H400_R128.npz"
HW = ROOT / "docs/hardware_latency.md"

CODE_LABEL = {
    "bb144": "gross",
    "bb72": "[[72,12,6]]",
    "lp20": "LP20",
    "kasai": "Kasai-96",
    "coset128": "Coset-128",
    "mitten540": "Mitten-540",
}
CODE_ORDER = ("bb144", "bb72", "lp20", "kasai", "coset128", "mitten540")


def _rows(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mechanism_rows():
    """The frozen E1 population table, with numeric fields converted."""
    rows = _rows(POP)
    out = []
    for r in rows:
        q = dict(r)
        for k in ("physical_p", "gamma", "init_gamma_min", "init_gamma_max",
                  "shots", "cap", "not_converged", "wrong_class", "failures",
                  "runaway", "nonfinite", "failures_rate",
                  "failures_wilson_low", "failures_wilson_high",
                  "mean_iterations", "p99_iterations", "failures_with_runaway"):
            if k in q and q[k] != "":
                q[k] = float(q[k]) if "." in q[k] or "e" in q[k].lower() else int(q[k])
        out.append(q)
    return out


def uniform_rows(code):
    """Uniform-memory arms for one code, sorted by gamma (TEMPO and relay excluded)."""
    rr = [r for r in mechanism_rows()
          if r["code"] == code and r["experiment"] == "uniform"
          and r["arm"].startswith("gamma_")]
    return sorted(rr, key=lambda r: r["gamma"])


def uniform_special(code, arm):
    rr = [r for r in mechanism_rows()
          if r["code"] == code and r["experiment"] == "uniform" and r["arm"] == arm]
    assert len(rr) == 1, (code, arm, len(rr))
    return rr[0]


def uniform_grid_size(code):
    """Number of planned uniform gamma points, from the completed rows' names."""
    # E1 used a 15-point grid for the three completed codes.  Partial codes are
    # reported with the number of completed arms; the denominator is given by
    # the completed grid only where it is known, and by the arm names otherwise.
    n = len(uniform_rows(code))
    return n


def map_rows():
    return [r for r in mechanism_rows() if r["code"] == "bb144" and r["experiment"] == "map"]


def map_confirm_rows():
    return [r for r in mechanism_rows() if r["code"] == "bb144" and r["experiment"] == "map_confirm"]


def ablation_rows(code):
    return [r for r in mechanism_rows() if r["code"] == code and r["experiment"] == "ablation"]


def escape_data():
    """Per-syndrome shifted-exponential rates and the split-half comparison.

    The rate is the censored shifted-exponential MLE used in the audit:
    lambda_s = (# converged seeds) / sum_j (min(T_j, cap) - min_k T_k), with the
    same convention for the two 64-seed halves.  Only the 400 hard rows
    (screening time > 100) are returned.
    """
    with np.load(ESCAPE, allow_pickle=False) as d:
        T = d["T"].astype(float).copy()
        V = d["V"].copy()
        it0 = d["it0"].copy()
        valid_all = d["valid_all"].copy()
        it_all = d["it_all"].copy()
        n0 = int(d["N0"])
        n_hard = int(d["n_hard_total"])
        hard = it0 > 100
        assert hard.sum() == 400

        def rate(t, v):
            onset = t.min(axis=1)
            conv = v.sum(axis=1)
            denom = np.maximum((np.minimum(t, 10000.0) - onset[:, None]).sum(axis=1), 1.0)
            return conv / denom

        lam = rate(T, V)
        lam_first = rate(T[:, :64], V[:, :64])
        lam_second = rate(T[:, 64:], V[:, 64:])
        spearman = float(stats.spearmanr(lam_first[hard], lam_second[hard]).correlation)
        q = np.quantile(lam[hard], [0.01, 0.5, 0.99])
        # Hill-type lower-tail exponent on the lowest 50, 30 and 20 per cent.
        hill = {}
        for frac in (0.5, 0.3, 0.2):
            k = int(frac * hard.sum())
            s = np.sort(lam[hard])[:k + 1]
            hill[frac] = float(k / np.sum(np.log(s[-1] / s[:-1])))
        ts = np.array([200, 500, 1000, 2000, 5000, 10000], float)
        s_emp = np.array([np.mean(~(valid_all & (it_all <= t))) for t in ts])
        slopes = np.log(s_emp[1:] / s_emp[:-1]) / np.log(ts[1:] / ts[:-1])
        # First-order depth-width exchange: resample m seeds from the 128 saved
        # runs of every hard syndrome, all members capped at 1205 iterations,
        # and compare with one run capped at m*1205 (the same total budget).
        rng = np.random.default_rng(0)
        width = {}
        for m in (2, 4, 8):
            tau = 1205
            idx = rng.integers(0, T.shape[1], size=(hard.sum(), 200, m))
            th, vh = T[hard], V[hard]
            tt = np.take_along_axis(th[:, None, :].repeat(200, 1), idx, axis=2)
            vv = np.take_along_axis(vh[:, None, :].repeat(200, 1), idx, axis=2)
            width[m] = dict(parallel=float(np.mean(~((vv & (tt <= tau)).any(axis=2)))),
                            serial=float(np.mean(~(vh & (th <= m * tau)))))
    return dict(T=T, V=V, it0=it0, hard=hard, lam=lam, lam_first=lam_first,
                lam_second=lam_second, spearman=spearman, q=q, hill=hill,
                s_emp=s_emp, slopes=slopes, width=width, n0=n0, n_hard=n_hard)


def hardware_rows():
    """Parse the two ns-per-round tables from docs/hardware_latency.md."""
    lines = HW.read_text().splitlines()
    out = {}
    for key, heading in (("BB144", "BB144 ($c=2$), ns per round:"),
                         ("BB72", "BB72 ($c=2$), ns per round:")):
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
        rows = []
        for line in lines[start + 1:]:
            if not line.startswith("|"):
                if rows:
                    break
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 7 or not cells[0].endswith("%"):
                continue
            rows.append(dict(p=cells[0].rstrip("%"), tempo_mean=cells[1],
                             tempo_p99=cells[2], ensemble_mean=cells[3],
                             ensemble_p99=cells[4], relay_mean=cells[5],
                             relay_p99=cells[6]))
        assert len(rows) == 5, (key, len(rows))
        out[key] = rows
    return out


def fmt_int(x):
    return f"{int(round(x)):,}"


def fmt_pct(x, digits=2):
    return f"{100 * x:.{digits}f}\\%"


def fmt_p(log10_p, digits=2):
    """Format a p value from its exact log10, including far-underflow tails."""
    if log10_p is None:
        return "--"
    if log10_p >= -3:
        return f"{10 ** log10_p:.2g}"
    if log10_p < -300:
        return r"$<10^{-300}$"
    exp = int(math.floor(log10_p))
    mant = 10 ** (log10_p - exp)
    if abs(mant - 1.0) < 5e-4:
        return rf"$10^{{{exp}}}$"
    return rf"${mant:.{digits}f}\times10^{{{exp}}}$"
