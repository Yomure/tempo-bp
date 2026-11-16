#!/usr/bin/env python3
"""Main Fig. 4 (v3) — one parameter set across code families.

a-d, logical failure rate per round vs p on LP20, Kasai-96, Coset-128, Mitten-540
     (BP, Relay-BP-5, TEMPO-BP, TEMPO ensemble).
e,   mean single-core time per shot at the centre p of each code (TEMPO-BP, Relay-BP-5),
     plus the archived 20-shot BP+OSD+CS-10 cost sample on LP20 only.

Accuracy and the TEMPO-BP/Relay-BP-5 timings are ``fig5.compute_data()`` (paperdata);
the BP+OSD+CS-10 time is ``extra_loaders.lp20_osd_cost()`` and is cross-checked
against figures/data/fig5_e_osd_shots.csv. Nothing is decoded.

Run: python manuscript/figscripts/main_fig4.py [--round N]
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import style
import mainfig_common as mc
sys.path.insert(0, str(mc.MANUSCRIPT / "data"))
import paperdata as pd
import fig5
from extra_loaders import lp20_osd_cost

STEM = "main_fig4"
H = 98  # mm
CODES = fig5.CODES          # LP20, Kasai-96, Coset-128, Mitten-540
METHODS = fig5.METHODS      # BP, Relay-BP-5, TEMPO-BP, TEMPO ensemble
DECADES = 5                 # every transfer panel shows the same number of decades (same scale)
OSD = "BP+OSD+CS-10"


def compute_data():
    tables = fig5.compute_data()
    osd = lp20_osd_cost()
    lp20_centre = next(r for r in tables["fig5_e"] if r["code"] == "LP20")["p"]
    assert osd["p"] == lp20_centre and osd["code"] == "LP20" and osd["scope"] == "single_worker_timing"
    # The archived per-shot export must equal the loader (same shots, same seconds).
    shots = mc.read_csv("fig5_e_osd_shots.csv")
    assert [int(r["shot_id"]) for r in shots] == osd["shot_ids"].tolist()
    assert np.array_equal([float(r["seconds"]) for r in shots], osd["seconds"])
    data = {f"{k}": rows for k, rows in tables.items()}
    tempo = next(r for r in tables["fig5_e"] if r["code"] == "LP20" and r["method"] == "TEMPO-BP")
    data["fig5_e"] = [dict(r, osd_to_tempo_ratio="", median_seconds="") for r in tables["fig5_e"]] + [dict(
        panel="e", code="LP20", method=OSD, p=osd["p"], shots=osd["shots"], mean_seconds=osd["mean_seconds"],
        relay_to_tempo_ratio="", ratio_label="", osd_to_tempo_ratio=osd["mean_seconds"] / tempo["mean_seconds"],
        median_seconds=osd["median_seconds"], scope=osd["scope"], source=osd["summary_source"])]
    return data


def export(data):
    for key, rows in data.items():
        mc.write_csv(f"{STEM}_{key.split('_')[-1]}.csv", rows)


def tick_text(values):
    """Fewest decimals (in %) that represent every tick exactly, at most four; shared by the axis."""
    for d in range(1, 5):
        q = Decimal(1).scaleb(-d)
        if all(Decimal(str(round(v, 12))) == Decimal(str(round(v, 12))).quantize(q) for v in values):
            break
    q = Decimal(1).scaleb(-d)
    return [format(Decimal(str(round(v, 12))).quantize(q, rounding=ROUND_HALF_UP), "f") for v in values]


def panel_limits(rows):
    """A window of exactly DECADES decades, centred (to half a decade) on everything drawn, never above 1."""
    lo = min([r["ci95_low"] for r in rows if r["ci95_low"] > 0] +
             [r["plotted_rate"] / 2.5 for r in rows if r["upper_limit"]])
    hi = max(r["ci95_high"] for r in rows)
    a, b = np.log10(lo), np.log10(hi)
    bottom = np.round(2 * ((a + b) / 2 - DECADES / 2)) / 2
    bottom = min(bottom, -DECADES)        # top of the window never above 1
    assert bottom <= a and bottom + DECADES >= b, (rows[0]["code"], a, b, bottom)
    return 10 ** bottom, 10 ** (bottom + DECADES)


def transfer(ax, code, rows, limits):
    ax.set_yscale("log"); ax.set_ylim(*limits); mc.decades(ax)
    xs = sorted({r["p_percent"] for r in rows})
    span = max(xs) - min(xs)
    ax.set_xlim(min(xs) - span * .14, max(xs) + span * .14)
    ax.set_xticks(xs, tick_text(xs))
    for method in METHODS:
        pts = [r for r in rows if r["method"] == method]
        x = np.array([r["plotted_p_percent"] for r in pts])
        y = np.array([r["rate_per_round"] for r in pts])
        lo = np.array([r["ci95_low"] for r in pts]); hi = np.array([r["ci95_high"] for r in pts])
        nz = y > 0
        st = mc.mstyle(method)
        ax.plot(x, np.where(nz, y, np.nan), **st)
        ax.errorbar(x[nz], y[nz], yerr=[y[nz] - lo[nz], hi[nz] - y[nz]], fmt="none", color=st["color"],
                    alpha=.6, zorder=st["zorder"] - 1, elinewidth=.5)
        for i in np.flatnonzero(~nz):
            bound = pts[i]["plotted_rate"]
            # zero failures: a short downward arrow from the one-sided 95% limit, cap of marker width
            ax.annotate("", xy=(x[i], bound / 2.5), xytext=(x[i], bound),
                        arrowprops=dict(arrowstyle="-|>", color=st["color"], lw=.6, mutation_scale=5,
                                        shrinkA=0, shrinkB=0), zorder=12)
            ax.plot(x[i], bound, marker="_", ms=3.4, color=st["color"], mew=.6, ls="none", zorder=12)
            ax.annotate(f"0/{pts[i]['shots']:,}", (x[i], np.sqrt(bound * bound / 2.5)), xytext=(3, 0),
                        textcoords="offset points", color=st["color"], fontsize=style.TICK_PT,
                        ha="left", va="center")
    mc.title(ax, code)
    ax.set_xlabel("Physical error rate, $p$ (%)")
    ax.set_ylabel("Logical failure rate per round")


def cost(ax, rows):
    order = list(CODES)
    means = [r["mean_seconds"] for r in rows]
    ax.set_xscale("log")
    ax.set_xlim(10 ** np.floor(np.log10(min(means) * .7)), 10 ** np.ceil(np.log10(max(means) * 1.4)))
    for pos, code in enumerate(order):
        relay = next(r for r in rows if r["code"] == code and r["method"] == "Relay-BP-5")
        tempo = next(r for r in rows if r["code"] == code and r["method"] == "TEMPO-BP")
        ax.plot([tempo["mean_seconds"], relay["mean_seconds"]], [pos, pos], color=mc.GUIDE, lw=.6, zorder=1)
        for r in (relay, tempo):
            ax.plot(r["mean_seconds"], pos, **mc.mstyle(r["method"], linestyle="none", zorder=4))
        label = fig5.ratio_label(relay["relay_to_tempo_ratio"])
        assert label == relay["ratio_label"]
        ax.annotate(label, (np.sqrt(tempo["mean_seconds"] * relay["mean_seconds"]), pos), xytext=(0, 2.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=style.TICK_PT,
                    color=style.GREY_DARK)
    osd = [r for r in rows if r["method"] == OSD]
    assert len(osd) == 1 and osd[0]["code"] == "LP20"
    r = osd[0]; pos = order.index("LP20")
    c, m = style.METHODS[OSD][:2]
    ax.plot(r["mean_seconds"], pos, marker=m, ms=mc.MS[OSD], mfc="white", mec=mc.AUX, mew=.6, ls="none", zorder=5)
    ax.annotate(f"{OSD} ({r['shots']} shots)", (r["mean_seconds"], pos), xytext=(4, -4),
                textcoords="offset points", ha="right", va="top", fontsize=style.TICK_PT, color=mc.AUX)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(order) - .45, -.6)
    mc.decades(ax, "x", one=True)
    ax.set_xlabel("Mean time per shot, one core (s)")


def draw(data):
    style.apply()
    fig = plt.figure(figsize=(style.W2, H * style.MM))
    lefts = (15, 77, 139)
    axes = [mc.axes_mm(fig, H, x, 57, 42, 31) for x in lefts]
    axes.append(mc.axes_mm(fig, H, 15, 10, 42, 31))
    ax_e = mc.axes_mm(fig, H, 83.6, 10, 97.4, 31)   # letter e on the column of letter b
    for ax, k, code in zip(axes, "abcd", CODES):
        assert {r["code"] for r in data[f"fig5_{k}"]} == {code}
        transfer(ax, code, data[f"fig5_{k}"], panel_limits(data[f"fig5_{k}"]))
    cost(ax_e, data["fig5_e"])
    mc.title_at(ax_e, "centre $p$ of each code", x_mm=-13)
    for ax, s in zip(axes, "abcd"):
        mc.letter(ax, s, dx=-24)
    mc.letter(ax_e, "e", dx=-13 / 25.4 * 72 - 6)
    handles = [Line2D([], [], label=m, **mc.mstyle(m)) for m in METHODS]
    mc.fig_legend(fig, handles, H)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    print(STEM, mc.save(draw(data), STEM, args.round))


if __name__ == "__main__":
    main()
