#!/usr/bin/env python3
"""Supplementary Fig. S6 (v3) — certified temporal doubling time (old Fig. 1c).

Iterations per doubling of the strictly positive belief cone versus the number of
syndrome-extraction rounds T, for 22 stored certificates on six codes, with the exact
relation (T+1) ln 2 / ln m for m = 2 and m = 3. Reads only the frozen tables
figures/data/fig1_temporal_channel.csv and fig1_temporal_theory.csv (hash-checked by
fig1.check_data()). Nothing is decoded.

Run: python manuscript/figscripts/figS6.py [--round N]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import style
import mainfig_common as mc

STEM = "figS6"
W, H = 89, 60  # mm
# Concentric sizes keep exactly coincident certificates (same T and rate) visible.
SIZE = {"gross": 7.6, "[[72,12,6]]": 5.0, "Kasai-96": 6.2, "LP20": 5.6, "Mitten-540": 3.7, "Coset-128": 3.7}
REBUILT = ("LP20", "Mitten-540", "Coset-128")
ORIGINAL = ("gross", "[[72,12,6]]", "Kasai-96")


def compute_data():
    cert = mc.read_csv("fig1_temporal_channel.csv")
    theory = mc.read_csv("fig1_temporal_theory.csv")
    assert len(cert) == 22 and all(float(r["T_offset"]) == 0 for r in cert)
    for r in cert:
        assert np.isclose(float(r["iterations_per_doubling"]), np.log(2) / np.log(float(r["b"])), rtol=1e-12)
    return {"certificates": cert, "theory": theory}


def export(data):
    for k, rows in data.items():
        mc.write_csv(f"{STEM}_{k}.csv", rows)


def draw(data):
    style.apply()
    fig = plt.figure(figsize=(W * style.MM, H * style.MM))
    ax = mc.axes_mm(fig, H, 13, 10, 72, 48)
    theory = data["theory"]
    for m in sorted({int(r["m"]) for r in theory}):
        rr = [r for r in theory if int(r["m"]) == m]
        x = [float(r["T"]) for r in rr]; y = [float(r["iterations_per_doubling"]) for r in rr]
        ax.plot(x, y, color=style.BLACK, lw=.75, zorder=1)
        ax.annotate(f"$m$ = {m}", (x[-1], y[-1]), xytext=(-2, 4), textcoords="offset points", ha="right",
                    va="bottom", fontsize=style.TICK_PT, color=style.GREY_DARK)
    order = {c: i for i, c in enumerate(SIZE)}
    for r in sorted(data["certificates"], key=lambda r: order[r["code"]]):
        original = r["original_graph"] == "True"
        assert original == (r["code"] in ORIGINAL)
        ax.plot(float(r["plotted_T"]), float(r["iterations_per_doubling"]), marker=style.CODES[r["code"]],
                ms=SIZE[r["code"]], mfc="none" if original else style.GREY_DARK,
                mec=style.GREY_DARK if original else "white", mew=.65 if original else .4, ls="none",
                zorder=2 + order[r["code"]])
    T = [float(r["T"]) for r in data["certificates"]]
    Y = [float(r["iterations_per_doubling"]) for r in data["certificates"]]
    ax.set(xlim=(0, max(T) + 2), ylim=(0, max(Y) * 1.45),
           xlabel="Syndrome-extraction rounds, $T$", ylabel="Iterations per doubling\nof belief amplitude")
    ax.yaxis.label.set_linespacing(1.3)
    ax.set_xticks(np.arange(0, max(T) + 1, 8))
    # Filled: certificates on rebuilt detector graphs; open: the three original graphs.
    for codes, filled, title, x in ((REBUILT, True, "rebuilt graphs", .02), (ORIGINAL, False, "original graphs", .40)):
        handles = [Line2D([], [], marker=style.CODES[c], ms=4, ls="none",
                          label="BB-72" if c == "[[72,12,6]]" else c,
                          mfc=style.GREY_DARK if filled else "none", mec="white" if filled else style.GREY_DARK,
                          mew=.4 if filled else .65) for c in codes]
        leg = ax.legend(handles=handles, title=title, loc="upper left", borderpad=0, handletextpad=.3,
                        labelspacing=.3, bbox_to_anchor=(x, 1.0), title_fontsize=style.TICK_PT,
                        alignment="left")
        if filled:
            ax.add_artist(leg)  # keep the first key when the second legend replaces ax.legend_
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    print(STEM, mc.save(draw(data), STEM, args.round))


if __name__ == "__main__":
    main()
