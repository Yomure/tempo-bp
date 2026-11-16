"""Supplementary Fig. S3: per-syndrome convergence-time statistics.

Run: python manuscript/figscripts/figS3.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/figscripts"))
import style
import si_common as sc

OUT = ROOT / "manuscript/figures"


def decade_label(value, _):
    return "10" + str(int(round(np.log10(value)))).translate(
        str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def source_context():
    """Read the escape producer's circuit declaration; never execute it."""
    producer = ROOT / "research/mechanism/escape.py"
    code = sc.ESCAPE.name.split("_")[1]
    match = re.search(r"examples/circuits/\{code\}_memory_x_p([0-9.]+)\.stim", producer.read_text())
    assert match is not None
    p = float(match.group(1))
    circuit = ROOT / f"examples/circuits/{code}_memory_x_p{match.group(1)}.stim"
    reset_rates = {float(v) for v in re.findall(r"Z_ERROR\(([^)]+)\)", circuit.read_text())}
    assert reset_rates == {p}
    return dict(code=code, code_label=sc.CODE_LABEL[code], p=p,
                circuit_source=str(circuit.relative_to(ROOT)),
                producer_source=str(producer.relative_to(ROOT)))


def compute():
    d = sc.escape_data()
    lam = d["lam"][d["hard"]]
    first = d["lam_first"][d["hard"]]
    second = d["lam_second"][d["hard"]]
    mean_time = 1.0 / lam
    q_lo, q_hi = np.quantile(mean_time, [0.01, 0.99])
    rows = [dict(hard_index=i, lambda_full=l, lambda_first64=f, lambda_second64=s,
                 mean_convergence_time=1.0 / l) for i, (l, f, s) in
            enumerate(zip(lam, first, second))]
    stats = [dict(syndromes=len(lam), seeds=d["T"].shape[1], spearman=d["spearman"],
                  **source_context(),
                  rate_q01=d["q"][0], rate_q99=d["q"][2],
                  mean_time_q01=q_lo, mean_time_q99=q_hi,
                  mean_time_ratio=q_hi / q_lo,
                  hill_50=d["hill"][0.5], hill_30=d["hill"][0.3], hill_20=d["hill"][0.2],
                  population_slopes=";".join(f"{x:.4f}" for x in d["slopes"]))]
    return rows, stats, d, mean_time, q_lo, q_hi


def histogram_data(mean_time):
    assert np.all(mean_time > 0)
    bins = np.logspace(np.log10(mean_time.min() / 1.15), np.log10(mean_time.max() * 1.15), 34)
    counts, edges = np.histogram(mean_time, bins=bins)
    assert counts.sum() == len(mean_time)
    return [dict(left=lo, right=hi, count=int(n)) for lo, hi, n in zip(edges[:-1], edges[1:], counts)]


def export(rows, stats):
    d = OUT / "data"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "figS3_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (d / "figS3_stats.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    histogram = histogram_data(np.asarray([r["mean_convergence_time"] for r in rows]))
    with (d / "figS3_histogram.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(histogram[0]))
        w.writeheader()
        w.writerows(histogram)


def build(rows, stats, d, mean_time, q_lo, q_hi):
    style.apply()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.W2, 74 * style.MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.86, wspace=0.30)
    x = np.array([r["lambda_first64"] for r in rows])
    y = np.array([r["lambda_second64"] for r in rows])
    ax.scatter(x, y, s=6, facecolor=style.GREY_DARK, edgecolor="none", alpha=0.55, zorder=3)
    lim = (1.5e-5, 0.12)
    ax.plot(lim, lim, color=style.GREY_LIGHT, lw=0.6, zorder=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel=f"Convergence rate, first {stats[0]['seeds']//2} seeds",
           ylabel=f"Convergence rate, second {stats[0]['seeds']//2} seeds")
    style.decade_ticks(ax, "x")
    style.decade_ticks(ax)
    ax.xaxis.set_major_formatter(FuncFormatter(decade_label))
    ax.yaxis.set_major_formatter(FuncFormatter(decade_label))
    ax.text(0.04, 0.94, f"Spearman $\\rho$ = {d['spearman']:.3f}", transform=ax.transAxes,
            fontsize=style.LABEL_PT, va="top")
    ax.text(0.04, 0.86, f"{stats[0]['syndromes']:,} hard syndromes", transform=ax.transAxes,
            fontsize=style.TICK_PT, color=style.GREY_MID, va="top")
    style.panel_letter(ax, "a")

    histogram = histogram_data(mean_time)
    bins = [r["left"] for r in histogram] + [histogram[-1]["right"]]
    bx.hist(mean_time, bins=bins, color=style.GREY_LIGHT, edgecolor="white", linewidth=0.4, zorder=2)
    for q, label in ((q_lo, "1st"), (q_hi, "99th")):
        bx.axvline(q, color=style.GREY_DARK, lw=0.9, ls="--", zorder=3)
        bx.annotate(f"{label} percentile", (q, 0.97), xycoords=bx.get_xaxis_transform(),
                    xytext=(5 if label == "1st" else -5, 0), textcoords="offset points",
                    ha="left" if label == "1st" else "right", va="top",
                    fontsize=style.TICK_PT, color=style.GREY_DARK)

    bx.set(xscale="log", xlabel="Effective time scale (iterations)",
           ylabel="Syndromes")
    style.decade_ticks(bx, "x")
    bx.xaxis.set_major_formatter(FuncFormatter(decade_label))
    bx.set_xlim(10, 30000)
    bx.set_ylim(0, 52)
    bx.text(0.40, 0.94, f"99th/1st = {q_hi/q_lo:.0f}×", transform=bx.transAxes,
            fontsize=style.LABEL_PT, va="top")
    bx.text(0.40, 0.86, f"{stats[0]['syndromes']:,} hard syndromes", transform=bx.transAxes,
            fontsize=style.TICK_PT, color=style.GREY_MID, va="top")
    style.panel_letter(bx, "b")
    for panel in (ax, bx):
        panel.text(1.0, 1.05, f"{stats[0]['code_label']}, p = {100*stats[0]['p']:.1f}%",
                   transform=panel.transAxes, ha="right", va="bottom", fontsize=style.TICK_PT, clip_on=False)
    require_matplotlib_panel_alignment(
        fig, json_out=OUT / "figS3.alignment.json", require_panel_labels=True, strict=True)
    style.save(fig, str(OUT / "figS3"))


def main():
    rows, stats, d, mean_time, q_lo, q_hi = compute()
    export(rows, stats)
    build(rows, stats, d, mean_time, q_lo, q_hi)
    print("Wrote figures/figS3.pdf, figS3.png and data/figS3_{data,stats}.csv")


if __name__ == "__main__":
    main()
