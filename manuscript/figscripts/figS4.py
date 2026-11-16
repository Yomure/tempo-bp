"""Supplementary Fig. S4: accuracy and latency of all decoders on [[72,12,6]].

Run: python manuscript/figscripts/figS4.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/figscripts"))
sys.path.insert(0, str(ROOT / "manuscript/data"))
import style
import si_common as sc
import paperdata as pd

OUT = ROOT / "manuscript/figures"
MEMORY = ("BP", "Mem-BP", "DMem-BP", "DMem-warm", "TEMPO-static", "TEMPO-BP")
RELAY = ("BP+OSD+CS-10", "Relay-BP-1", "Relay-BP-5", "TEMPO ensemble", "TEMPO-BP")
LATENCY = ("BP", "Mem-BP", "DMem-warm", "Relay-BP-1", "TEMPO-BP", "Relay-BP-5", "TEMPO ensemble")
ALL = ("BP", "Mem-BP", "DMem-BP", "DMem-warm", "TEMPO-static", "BP+OSD+CS-10",
       "Relay-BP-1", "Relay-BP-5", "TEMPO-BP", "TEMPO ensemble")


def decade_label(value, _):
    return "10" + str(int(round(np.log10(value)))).translate(
        str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def compute():
    acc = pd.bb_accuracy()
    rows = []
    for method in ALL:
        for p in pd.BB_P:
            if ("BB72", p, method) not in acc:
                continue
            c = acc[("BB72", p, method)]
            lo, hi = c.per_round_ci
            rows.append(dict(method=method, p=p, p_percent=100 * p, shots=c.shots,
                             failures=c.failures, invalid=c.invalid,
                             wrong_class=c.valid_logical, per_round=c.per_round,
                             ci_low=lo, ci_high=hi,
                             mean_iterations=c.mean_iterations,
                             p99_iterations=c.p99_iterations,
                             mean_depth=c.mean_depth, p99_depth=c.p99_depth,
                             source=c.source))
    return rows


def export(rows):
    d = OUT / "data"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "figS4_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(ax, x, row, **over):
    kw = style.method_style(row["method"])
    kw.update(markerfacecolor=kw["color"], **over)
    y = row["per_round"]
    lo, hi = row["ci_low"], row["ci_high"]
    bars = ax.errorbar([x], [y], yerr=[[max(0, y - lo)], [max(0, hi - y)]], elinewidth=0.4, **kw)
    for artist in bars[2]:
        artist.set_alpha(0.55)


def build(rows):
    style.apply()
    fig, axes = plt.subplots(2, 3, figsize=(style.W2, 132 * style.MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.11, top=0.79,
                        wspace=0.32, hspace=0.85)
    accuracy_groups = (
        ("BP", "Mem-BP", "DMem-BP", "TEMPO-BP"),
        ("DMem-warm", "TEMPO-static", "TEMPO-BP"),
        RELAY,
    )
    latency_groups = (("BP", "Mem-BP"), ("DMem-warm", "Relay-BP-1", "TEMPO-BP"),
                      ("Relay-BP-5", "TEMPO ensemble"))
    accuracy_ylim = (10**np.floor(np.log10(min(r["ci_low"] for r in rows))),
                     max(r["ci_high"] for r in rows) * 1.3)
    for ax, methods, letter in zip(axes[0], accuracy_groups, "abc"):
        for method in methods:
            rr = [r for r in rows if r["method"] == method]
            kw = style.method_style(method)
            kw["linestyle"] = "-"
            ax.plot([r["p_percent"] for r in rr], [r["per_round"] for r in rr], **kw)
            for r in rr:
                interval(ax, r["p_percent"], r, linestyle="none")
        ax.set(ylabel="Logical failure rate per round", yscale="log", ylim=accuracy_ylim)
        handles = []
        for m in methods:
            kw = style.method_style(m)
            kw["linestyle"] = "-"
            handles.append(Line2D([], [], label=m, **kw))
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.08, 1.02), fontsize=style.TICK_PT,
                  handlelength=1.2, labelspacing=0.25)
        style.panel_letter(ax, letter)
    for ax, methods, letter in zip(axes[1], latency_groups, "def"):
        for method in methods:
            for field, ls in (("mean_depth", "-"), ("p99_depth", "--")):
                rr = [r for r in rows if r["method"] == method and r[field] is not None]
                kw = style.method_style(method)
                kw["linestyle"] = ls
                ax.plot([r["p_percent"] for r in rr], [r[field] for r in rr], **kw)
        ax.set(ylabel="Iteration depth", yscale="log", ylim=(5, 3e4))
        handles = []
        for m in methods:
            kw = style.method_style(m)
            kw["linestyle"] = "none"
            handles.append(Line2D([], [], label=m, **kw))
        handles += [Line2D([], [], color=style.GREY_DARK, ls=ls, label=label)
                    for ls, label in (("-", "mean"), ("--", "99th percentile"))]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.08, 1.02), fontsize=style.TICK_PT,
                  handlelength=1.4, labelspacing=0.25)
        style.panel_letter(ax, letter)
    for ax in axes.ravel():
        ax.set(xlabel="Physical error rate, p (%)", xlim=(0.185, 0.615))
        ax.set_xticks(np.asarray(pd.BB_P) * 100)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
        style.decade_ticks(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(decade_label))
    fig.text(0.075, 0.97, "BB-72", fontsize=style.LABEL_PT)
    fig.text(0.985, 0.97, "ensemble: ideal parallel depth", ha="right",
             fontsize=style.TICK_PT, color=style.GREY_MID)
    require_matplotlib_panel_alignment(
        fig, json_out=OUT / "figS4.alignment.json", require_panel_labels=True, strict=True)
    style.save(fig, str(OUT / "figS4"))


def main():
    rows = compute()
    export(rows)
    build(rows)
    print("Wrote figures/figS4.pdf, figS4.png and data/figS4_data.csv")


if __name__ == "__main__":
    main()
