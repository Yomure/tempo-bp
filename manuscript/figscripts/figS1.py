"""Supplementary Fig. S1: uniform-memory failure curves on all six codes.

Run: python manuscript/figscripts/figS1.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import beta

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/figscripts"))
import style
import si_common as sc

OUT = ROOT / "manuscript/figures"


def cp_interval(r):
    k, n = int(r["failures"]), int(r["shots"])
    return (float(beta.ppf(0.025, k, n-k+1)) if k else 0.0,
            float(beta.ppf(0.975, k+1, n-k)) if k < n else 1.0)


def expected_grid():
    """The planned uniform grid, read at run time from the experiment plan."""
    plan = json.loads((ROOT / "research/mechanism_population/plan.json").read_text())
    return tuple(float(x) for x in plan["uniform_gamma"])


def compute():
    rows = []
    planned = expected_grid()
    for code in sc.CODE_ORDER:
        ur = sc.uniform_rows(code)
        tempo = sc.uniform_special(code, "tempo")
        relay = sc.uniform_special(code, "relay_interval")
        present = [float(r["gamma"]) for r in ur]
        missing = [g for g in planned if not any(np.isclose(g, p, atol=1e-12) for p in present)]
        partial = bool(missing)
        common = dict(grid_expected=len(planned), grid_present=len(ur),
                      grid_missing=len(missing), partial=partial)
        for r in ur:
            rows.append(dict(code=code, code_label=sc.CODE_LABEL[code],
                             p=r["physical_p"], gamma=r["gamma"], shots=r["shots"],
                             cap=r["cap"], failures=r["failures"],
                             failure_rate=r["failures_rate"],
                             ci_low=cp_interval(r)[0],
                             ci_high=cp_interval(r)[1],
                             series="uniform", source=str(sc.POP.relative_to(ROOT)), **common))
        for r, series in ((tempo, "tempo"), (relay, "relay_interval")):
            rows.append(dict(code=code, code_label=sc.CODE_LABEL[code],
                             p=r["physical_p"], gamma=np.nan, shots=r["shots"],
                             cap=r["cap"], failures=r["failures"],
                             failure_rate=r["failures_rate"],
                             ci_low=cp_interval(r)[0],
                             ci_high=cp_interval(r)[1],
                             series=series, source=str(sc.POP.relative_to(ROOT)), **common))
    return rows


def export(rows):
    d = OUT / "data"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "figS1_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build(rows):
    style.apply()
    fig, axes = plt.subplots(2, 3, figsize=(style.W2, 110 * style.MM))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.14, top=0.855,
                        wspace=0.28, hspace=0.64)
    # Keep every interval visible, including the low-count Mitten-540 band.
    common_ymin = min(r["ci_low"] for r in rows if r["series"] != "relay_interval") * 0.8
    assert common_ymin > 0
    for panel_index, (ax, code) in enumerate(zip(axes.ravel(), sc.CODE_ORDER)):
        rr = [r for r in rows if r["code"] == code and r["series"] == "uniform"]
        tempo = next(r for r in rows if r["code"] == code and r["series"] == "tempo")
        x = np.array([r["gamma"] for r in rr])
        y = np.array([r["failure_rate"] for r in rr])
        lo = np.array([r["ci_low"] for r in rr])
        hi = np.array([r["ci_high"] for r in rr])
        ax.errorbar(x, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], color=style.GREY_DARK,
                    marker="o", ms=3.2, lw=0.9, elinewidth=0.4,
                    markerfacecolor=style.GREY_DARK, markeredgecolor=style.GREY_DARK,
                    zorder=3)
        ax.axhspan(tempo["ci_low"], tempo["ci_high"], color=style.ACCENT_LIGHT,
                   alpha=0.55, lw=0, zorder=1)
        ax.axhline(tempo["failure_rate"], color=style.ACCENT, lw=1.0, zorder=2)
        ax.set(yscale="log", xlabel=r"Memory strength, $\gamma$",
               ylabel="Logical failure rate per shot",
               xlim=(min(expected_grid()) - 0.03, max(expected_grid()) + 0.03),
               ylim=(common_ymin, 1.25))
        style.decade_ticks(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: "10" + str(int(round(np.log10(v)))).translate(
                str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))))
        code_lbl = "BB-72" if code == "bb72" else sc.CODE_LABEL[code]
        ax.set_title(f"{code_lbl}, $p$ = {100*tempo['p']:.4g}%",
                     fontsize=style.LABEL_PT, pad=3)
        expected = int(rr[0]["grid_expected"])
        partial = any(r["partial"] for r in rows if r["code"] == code)
        note = (f"{len(rr)}/{expected} grid points; {int(tempo['shots']):,} shots, "
                f"\ncap {int(tempo['cap']):,}")
        if partial:
            missing = [g for g in expected_grid() if not np.any(np.isclose(g, x))]
            note += "; partial, γ missing: " + ", ".join(f"{g:.1f}" for g in missing)
        note_y = -0.27
        ax.text(0.5, note_y, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=style.TICK_PT, color=style.GREY_MID, clip_on=False)
        style.panel_letter(ax, "abcdef"[list(sc.CODE_ORDER).index(code)])
    handles = [Line2D([], [], color=style.GREY_DARK, marker="o", lw=0.9, ms=3.2,
                      label="uniform memory"),
               Line2D([], [], color=style.ACCENT, lw=1.2, label="TEMPO-BP")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.975),
               ncol=2, borderaxespad=0, borderpad=0, columnspacing=1.6)
    OUT.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig, json_out=OUT / "figS1.alignment.json", require_panel_labels=True, strict=True)
    style.save(fig, str(OUT / "figS1"))


def main():
    rows = compute()
    export(rows)
    build(rows)
    print("Wrote figures/figS1.pdf, figS1.png and data/figS1_data.csv")


if __name__ == "__main__":
    main()
