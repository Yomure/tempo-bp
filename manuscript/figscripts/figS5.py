"""Supplementary Fig. S5: cross-code growth rates and the growing fraction.

Run: python manuscript/figscripts/figS5.py

The two panels use only the saved E2b growth-branch table (metric max); no
decoder or shot is regenerated here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/figscripts"))
import style
import si_common as sc

OUT = ROOT / "manuscript/figures"
SOURCE = ROOT / "research/loop_gain_population/results/growth_branch.csv"
GATE = ROOT / "research/loop_gain_population/validation/growth_gate.json"
CODES = ("bb144", "bb72", "lp20", "kasai", "coset128", "mitten540")


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def compute():
    gate = json.loads(GATE.read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == gate["result_hashes"]["growth_branch.csv"]
    raw = [r for r in rows(SOURCE) if r["metric"] == "max"]
    assert len(raw) == 6 * 19
    out = []
    for r in raw:
        code = r["code"]
        n_target = int(r["n_target_nonconverged"])
        n_growing = int(r["n_growing"])
        fraction = float(r["fraction_growing_all_unconverged"])
        assert np.isclose(fraction, n_growing / n_target)
        median = r["growing_median"]
        q25, q75 = r["growing_p25"], r["growing_p75"]
        if median:
            median, q25, q75 = float(median), float(q25), float(q75)
            assert 0 <= q25 <= median <= q75
        else:
            median = q25 = q75 = np.nan
        out.append(dict(code=code, code_label=sc.CODE_LABEL[code],
                        gamma=float(r["gamma"]), n_unconverged=n_target,
                        n_growing=n_growing, fraction_growing=fraction,
                        median_rate=median, rate_q25=q25, rate_q75=q75,
                        plotted_a=bool(float(r["gamma"]) >= 0 and n_growing >= 5),
                        plotted_b=True, source=str(SOURCE.relative_to(ROOT))))
    assert len(out) == 114
    # The exact-law curve is computed, not typed.
    g = np.linspace(0, .43, 500)
    lam = (1 + g + np.sqrt((1 + g) ** 2 + 4 * g)) / 2
    theory = [dict(gamma=x, lambda_plus=l, log_growth=float(np.log(l))) for x, l in zip(g, lam)]
    return out, theory


def export(rows_data, theory):
    d = OUT / "data"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "figS5_growth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_data[0]))
        w.writeheader()
        w.writerows(rows_data)
    with (d / "figS5_theory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(theory[0]))
        w.writeheader()
        w.writerows(theory)


def build(rows_data, theory):
    style.apply()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.W2, 78 * style.MM))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.16, top=0.84, wspace=0.28)

    ax.plot([r["gamma"] for r in theory], [r["log_growth"] for r in theory],
            color=style.BLACK, lw=.8, zorder=1)
    for code in CODES:
        rr = [r for r in rows_data if r["code"] == code and r["plotted_a"]]
        x = np.asarray([r["gamma"] for r in rr])
        y = np.asarray([r["median_rate"] for r in rr])
        lo = np.asarray([r["rate_q25"] for r in rr])
        hi = np.asarray([r["rate_q75"] for r in rr])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=style.CODES[sc.CODE_LABEL[code]],
                    color=style.GREY_DARK, mfc=style.GREY_DARK, mec=style.GREY_DARK,
                    ms=3.4, elinewidth=.5, capsize=1.1, capthick=.45, ls="none", zorder=3)
    ax.set(xlim=(-.015, .43), ylim=(0, .55), xlabel="Memory strength, γ",
           ylabel="Median growth rate per iteration")
    ax.set_xticks([0, .1, .2, .3, .4]); ax.set_yticks([0, .1, .2, .3, .4, .5])
    ax.text(.24, .505, "exact law", fontsize=style.TICK_PT, color=style.BLACK)
    style.panel_letter(ax, "a")

    for code in CODES:
        rr = sorted((r for r in rows_data if r["code"] == code), key=lambda r: r["gamma"])
        ax_x = np.asarray([r["gamma"] for r in rr])
        ax_y = np.asarray([r["fraction_growing"] for r in rr])
        bx.plot(ax_x, ax_y, color=style.GREY_DARK, lw=.6,
                marker=style.CODES[sc.CODE_LABEL[code]], ms=3.0,
                mfc=style.GREY_DARK, mec=style.GREY_DARK, zorder=3)
    bx.set(xlim=(-.315, .415), ylim=(0, 1.02), xlabel="Memory strength, γ",
           ylabel="Fraction of unconverged trajectories growing")
    bx.set_xticks([-.3, -.2, -.1, 0, .2, .4]); bx.set_yticks([0, .25, .5, .75, 1])
    style.panel_letter(bx, "b")

    handles = [Line2D([], [], color=style.GREY_DARK, marker=style.CODES[sc.CODE_LABEL[c]],
                      ls="none", ms=3.2,
                      label="BB-72" if c == "bb72" else sc.CODE_LABEL[c]) for c in CODES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.995),
               ncol=len(handles), borderaxespad=0, borderpad=0, handlelength=1.0,
               handletextpad=0.35, columnspacing=1.0, fontsize=style.TICK_PT)
    style.save(fig, str(OUT / "figS5"))


def main():
    rows_data, theory = compute()
    export(rows_data, theory)
    build(rows_data, theory)
    print("Wrote figures/figS5.pdf, figS5.png and data/figS5_{growth,theory}.csv")


if __name__ == "__main__":
    main()
