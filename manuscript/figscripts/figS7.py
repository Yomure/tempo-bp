#!/usr/bin/env python3
"""Supplementary Fig. S7 (v3) — one control action, kept versus replaced (old Fig. 2e).

Belief (LLR) of one variable in the iterations after a single TEMPO-BP control step on one
stored gross-code trajectory: the applied action kept versus replaced by the lower action.
Values are the exact rationals of the hashed certificate, frozen in
figures/data/fig2_causal_escape.csv (checked by fig2.check_data()). Nothing is decoded.

Run: python manuscript/figscripts/figS7.py [--round N]
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import style
import mainfig_common as mc

STEM = "figS7"
W, H = 89, 60  # mm
MINUS = "−"


def compute_data():
    rows = mc.read_csv("fig2_causal_escape.csv")
    from fractions import Fraction
    for r in rows:
        assert float(Fraction(r["belief_exact_fraction"])) == float(r["belief"])
    p = json.loads((mc.DATA / "fig2_trajectory_provenance.json").read_text())["physical_error_rate"]
    return {"escape": rows, "_p": p}


def export(data):
    mc.write_csv(f"{STEM}_escape.csv", data["escape"])


def draw(data):
    style.apply()
    fig = plt.figure(figsize=(W * style.MM, H * style.MM))
    ax = mc.axes_mm(fig, H, 15, 10, 68, 44)
    rows = data["escape"]
    last = max(float(r["step_after_control"]) for r in rows)
    branches = [("lower_replacement", "action replaced", style.GREY_DARK, "s", 3.4),
                ("upper_kept", "action kept", style.ACCENT, "o", mc.MS["TEMPO-BP"])]
    ax.axhline(0, color=mc.GUIDE, lw=mc.GUIDE_LW, zorder=0)
    for branch, label, color, marker, ms in branches:
        rr = sorted([r for r in rows if r["branch"] == branch], key=lambda r: float(r["step_after_control"]))
        x = np.array([float(r["step_after_control"]) for r in rr]); y = np.array([float(r["belief"]) for r in rr])
        ax.plot(x, y, color=color, marker=marker, ms=ms, mec="white", mew=mc.MEW_FILLED, lw=1, zorder=3)
        ax.annotate(f"{y[-1]:.2f}".replace("-", MINUS), (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=style.TICK_PT, color=color)
        # Series label next to its second point (direct labelling, no legend).
        ax.annotate(label, (x[1], y[1]), xytext=(6, 2 if branch == "lower_replacement" else -8),
                    textcoords="offset points", ha="left", va="bottom", fontsize=style.TICK_PT, color=color)
    ax.text(.97, .04, "> 0: no fault   ≤ 0: fault", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=style.TICK_PT, color=mc.AUX)
    ys = [float(r["belief"]) for r in rows]
    span = max(ys) - min(ys)
    ax.set(xlim=(.75, last + .6), ylim=(min(ys) - .12 * span, max(ys) + .12 * span),
           xlabel="Iterations after the control step", ylabel="Belief of one variable (LLR)")
    ax.set_xticks(np.arange(1, last + 1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS)))
    mc.title(ax, f"gross, $p$ = {mc.pct_label(data['_p'])}, one shot")
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    print(STEM, mc.save(draw(data), STEM, args.round))


if __name__ == "__main__":
    main()
