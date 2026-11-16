#!/usr/bin/env python3
"""Main Fig. 5 (v3) — why feedback helps: memory strength as a loop gain.

a, loop schematic and the unit circle (qualitative; from the old Fig. 1a).
b, growth rate of unconverged gross-code trajectories vs uniform γ, with the exact law.
c, logical failure rate per shot vs uniform γ, with the TEMPO-BP level.
d, exact one-step linear response of two variables: target, interval Γ, brake and hold.
e, belief magnitude in time for one shot: BP, γ = ±0.1 and TEMPO-BP.
f, controller ablations (failures per 10,000 shots), one facet per code.

Only the frozen figure tables written by fig1.py --freeze-data and fig2.py are read
(see figures/README.md for their source hashes). Nothing is sampled or decoded.

Run: python manuscript/figscripts/main_fig5.py [--round N]
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import OffsetFrom
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

import style
import mainfig_common as mc

STEM = "main_fig5"
H = 118  # mm
CODES = (("gross", "gross"), ("bb72", "BB-72"), ("coset128", "Coset-128"))
MINUS = "−"


def num(r, k):
    return float(r[k])


def signed(v):
    return f"{v:+.1f}".replace("-", MINUS)


# ----------------------------------------------------------------------------- data
def compute_data():
    population = mc.read_csv("fig1_population.csv")
    uniform = sorted([r for r in population if r["experiment"] == "uniform" and r["arm"].startswith("gamma_")],
                     key=lambda r: float(r["gamma"]))
    tempo = [r for r in population if r["experiment"] == "uniform" and r["arm"] == "tempo"]
    assert len(tempo) == 1
    p = {float(r["physical_p"]) for r in population}
    assert len(p) == 1
    growth = mc.read_csv("fig1_growth_points.csv")
    theory = mc.read_csv("fig1_theory.csv")
    response = mc.read_csv("fig2_response_parameters.csv")
    lines = mc.read_csv("fig2_response_lines.csv")
    traj = mc.read_csv("fig2_trajectory_display.csv")
    raw_ablation = [r for r in mc.read_csv("fig2_ablation_plot.csv") if r["arm"] != "stale_field"]
    arm_order = ["tempo"] + [a for a in dict.fromkeys(r["arm"] for r in raw_ablation) if a != "tempo"]
    rank = {a: i for i, a in enumerate(arm_order)}
    ablation = sorted(raw_ablation, key=lambda r: rank[r["arm"]])
    prov = json.loads((mc.DATA / "fig2_trajectory_provenance.json").read_text())
    assert prov["physical_error_rate"] == p.copy().pop()
    return {"b_growth": growth, "b_theory": theory,
            "c_failure": uniform + tempo,
            "d_response_parameters": response, "d_response_lines": lines,
            "e_trajectories": traj, "f_ablation": ablation,
            "_p": p.pop()}


def export(data):
    for key, rows in data.items():
        if not key.startswith("_"):
            mc.write_csv(f"{STEM}_{key}.csv", rows)


def tag(ax, p, extra=""):
    mc.title(ax, f"gross, $p$ = {mc.pct_label(p)}{extra}")


# ----------------------------------------------------------------------------- a
def schematic(ax):
    """Old Fig. 1a primitives, drawn in physical millimetres (axes are 29.6 x 43 mm)."""
    ax.set(xlim=(0, 29.6), ylim=(1.0, 43)); ax.axis("off")     # 1 data unit = 1 mm (axes 29.6 x 42 mm)
    cx, cy, radius = 13.0, 31.0, 7.3
    angles = np.deg2rad(np.arange(6) * 60 + 90)
    pts = np.column_stack((cx + radius * np.cos(angles), cy + radius * np.sin(angles)))
    ax.plot(*np.vstack((pts, pts[0])).T, color=style.GREY_LIGHT, lw=.5, zorder=1)
    for i, (x, y) in enumerate(pts):
        if i % 2 == 0:
            ax.add_patch(Circle((x, y), .85, facecolor="white", edgecolor=style.GREY_DARK, lw=.65, zorder=4))
        else:
            ax.add_patch(Rectangle((x - .65, y - .65), 1.3, 1.3, facecolor="white", edgecolor=style.GREY_MID,
                                   lw=.6, zorder=4))
    ax.annotate("variable", xy=pts[0], xytext=(1.0, 40.6), fontsize=style.TICK_PT, ha="left",
                color=style.GREY_DARK, arrowprops=dict(arrowstyle="-", color=mc.GUIDE, lw=.35, shrinkA=1, shrinkB=1.5))
    ax.text(.2, 36.0, "check", fontsize=style.TICK_PT, ha="left", color=style.GREY_DARK)
    theta = np.linspace(np.deg2rad(120), np.deg2rad(420), 180)
    route = np.column_stack((cx + 8.12 * np.cos(theta), cy + 8.12 * np.sin(theta)))
    ax.add_patch(FancyArrowPatch(path=MplPath(route), arrowstyle="->", mutation_scale=5, color=style.GREY_MID,
                                 lw=.6, zorder=2))
    x, y = pts[0]
    loop = MplPath([(x - .5, y + .65), (x - 3.7, y + 4.8), (x + 3.7, y + 4.8), (x + .5, y + .65)],
                   [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(FancyArrowPatch(path=loop, arrowstyle="->", mutation_scale=4.5, color=style.BLACK, lw=.6, zorder=3))
    ax.text(x + 3.1, y + 2.2, "γ", va="center", fontsize=style.TICK_PT, color=style.GREY_DARK)
    x0, y0, r = 10.0, 10.3, 5.3
    ax.add_patch(Circle((x0, y0), r, fill=False, edgecolor=style.GREY_MID, lw=.5))
    ax.annotate("", xy=(28.4, y0), xytext=(x0 - r - 1.0, y0),
                arrowprops=dict(arrowstyle="->", color=style.GREY_LIGHT, lw=.5, mutation_scale=5))
    ax.text(2.5, y0 + r + 1.6, "unit circle", fontsize=style.TICK_PT, color=mc.AUX)
    for val, label, xytext in [(.6, "damped", (3.0, 3.0)), (1, "marginal", (22.4, 18.5)),
                               (1.65, "amplifying", (20.1, 3.0))]:
        xx = x0 + r * val
        ax.plot(xx, y0, marker="x", color=style.GREY_DARK, ms=3, mew=.7)
        ax.annotate(label, xy=(xx, y0), xytext=xytext, ha="center", va="center", fontsize=style.TICK_PT,
                    color=style.GREY_DARK,
                    arrowprops=dict(arrowstyle="-", color=mc.GUIDE, lw=.35, shrinkA=2, shrinkB=3))


# ----------------------------------------------------------------------------- b
def law(ax, data, p):
    th = data["b_theory"]
    ax.plot([num(r, "gamma") for r in th], [num(r, "log_growth") for r in th], color=style.BLACK, lw=.8, zorder=4)
    ax.axhline(0, color=style.GREY_MID, lw=.4, zorder=1)
    rr = data["b_growth"]
    for growing, color in ((False, style.GREY_LIGHT), (True, style.GREY_DARK)):
        ss = [r for r in rr if (r["growing"] == "True") == growing]
        ax.scatter([num(r, "plotted_gamma") for r in ss], [num(r, "rate") for r in ss], s=3.0, facecolor=color,
                   edgecolors="none", zorder=3 if growing else 2)
    tag(ax, p)
    ax.set(xlim=(-.015, .43), ylim=(-.05, .55), xlabel="Memory strength, γ", ylabel="Growth rate per iteration")
    ax.set_xticks([0, .1, .2, .3, .4]); ax.set_yticks([0, .1, .2, .3, .4, .5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    # direct label on the upper-left side of the theory curve, clear of the data
    ax.text(.135, .255, "exact law", fontsize=style.TICK_PT, color=style.BLACK, ha="right", va="bottom")
    for yy, color, label in [(.94, style.GREY_DARK, "growing"), (.86, style.GREY_LIGHT, "not growing")]:
        ax.plot(.05, yy, marker="o", ms=2.2, color=color, transform=ax.transAxes, ls="none")
        ax.text(.09, yy, label, transform=ax.transAxes, fontsize=style.TICK_PT, va="center", color=style.GREY_DARK)


# ----------------------------------------------------------------------------- c
def failure(ax, data, p):
    rows = data["c_failure"]
    rr = [r for r in rows if r["arm"] != "tempo"]
    tempo = next(r for r in rows if r["arm"] == "tempo")
    x = np.array([num(r, "gamma") for r in rr]); y = np.array([num(r, "failure_rate") for r in rr])
    lo = np.array([num(r, "ci_low") for r in rr]); hi = np.array([num(r, "ci_high") for r in rr])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="-", color=style.GREY_DARK, elinewidth=.5, lw=1,
                marker="o", ms=2.8, mec="white", mew=.3)
    ax.axhspan(num(tempo, "ci_low"), num(tempo, "ci_high"), facecolor=style.ACCENT_LIGHT, alpha=.6, lw=0)
    ax.axhline(num(tempo, "failure_rate"), color=style.ACCENT, lw=1)
    ax.annotate("TEMPO-BP", (.97, num(tempo, "ci_high")), xycoords=ax.get_yaxis_transform(), xytext=(0, 1.5),
                textcoords="offset points", color=style.ACCENT, fontsize=style.TICK_PT, ha="right", va="bottom")
    best = min(rr, key=lambda r: num(r, "failure_rate"))
    ax.annotate(f"best uniform: {100 * num(best, 'failure_rate'):.1f}%",
                xy=(num(best, "gamma"), num(best, "ci_low")), xytext=(0, -9), textcoords="offset points",
                fontsize=style.TICK_PT, ha="center", va="top", color=style.GREY_DARK,
                arrowprops=dict(arrowstyle="-", lw=.35, color=mc.AUX, shrinkA=0, shrinkB=1))
    tag(ax, p)
    ax.set(xlim=(-.33, .53), ylim=(.004, 1.2), yscale="log", xlabel="Memory strength, γ (uniform)",
           ylabel="Logical failure rate per shot")
    ax.set_xticks([-.2, 0, .2, .4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace("-", MINUS)))
    mc.decades(ax, one=True)


# ----------------------------------------------------------------------------- d
def response(ax, data, p):
    params = data["d_response_parameters"]
    lo, hi, zeta = num(params[0], "gamma_min"), num(params[0], "gamma_max"), num(params[0], "zeta")
    assert all(num(r, "gamma_min") == lo and num(r, "gamma_max") == hi for r in params)
    ax.axhspan(-zeta, zeta, color=style.GREY_FILL, zorder=0, lw=0)
    for index, r in enumerate(params, 1):
        icpt, slope = num(r, "intercept"), num(r, "slope")
        old, new, raw = num(r, "gamma_old"), num(r, "gamma_chosen_actual"), num(r, "raw_target_gamma")
        marker = "o" if r["role"] == "lower" else "s"
        rr = [v for v in data["d_response_lines"] if v["role"] == r["role"]]
        gx = np.array([num(v, "gamma") for v in rr]); gy = np.array([num(v, "R_next") for v in rr])
        ax.plot(gx, gy, color=style.GREY_DARK, lw=.9, zorder=2)
        ax.plot(raw, icpt + slope * raw, marker="x", color=style.GREY_DARK, ms=3.2, mew=.7, ls="none", zorder=4)
        ax.plot(old, icpt + slope * old, marker=marker, mfc=style.GREY_MID, mec="white", mew=.35, ms=4,
                ls="none", zorder=4)
        ax.annotate("", xy=(new, icpt + slope * new), xytext=(old, icpt + slope * old),
                    arrowprops=dict(arrowstyle="->", color=style.ACCENT, lw=1, shrinkA=0, shrinkB=0,
                                    mutation_scale=6), zorder=5)
        ax.plot(new, icpt + slope * new, marker=marker, color=style.ACCENT, mec="white", mew=.35, ms=3.6,
                ls="none", zorder=6)
        # Direct line label at the right end of each response line.
        ax.annotate(f"variable {index}", (gx[-1], gy[-1]), xytext=(-2, 4 if r["role"] == "lower" else -7),
                    textcoords="offset points", ha="right", va="bottom" if r["role"] == "lower" else "top",
                    fontsize=style.TICK_PT, color=style.GREY_DARK)
        action = "brake" if r["role"] == "lower" else "hold"
        ax.annotate(action, ((old + new) / 2, icpt + slope * (old + new) / 2),
                    xytext=(0, 5 if r["role"] == "lower" else -5), textcoords="offset points", ha="center",
                    va="bottom" if r["role"] == "lower" else "top", color=style.ACCENT, fontsize=style.TICK_PT)
    ax.annotate("target", (-.1, zeta), xytext=(0, 1), textcoords="offset points", color=mc.AUX,
                fontsize=style.TICK_PT, va="bottom", ha="left")
    trans = ax.get_xaxis_transform()
    ax.plot([lo, hi], [0, 0], color=style.GREY_DARK, lw=3, transform=trans, clip_on=False, solid_capstyle="butt")
    ax.text((lo + hi) / 2, .03, "Γ", ha="center", va="bottom", transform=trans, fontsize=style.TICK_PT)
    ax.set(xlim=(-.5, 1.25), ylim=(-1.9, 4.2), ylabel="Next belief (LLR)")
    ax.set_xlabel("Memory strength, γ", labelpad=11)
    ax.set_xticks([lo, hi], ["", ""])
    for value, suffix in [(lo, "min"), (hi, "max")]:
        # γ at 7 pt with a 6-pt subscript drawn as plain text (no mathtext glyphs below 6 pt).
        g = ax.annotate("γ", (value, 0), xycoords=trans, xytext=(-4, -5), textcoords="offset points",
                        ha="center", va="top", fontsize=style.LABEL_PT)
        ax.annotate(suffix, (1, 0), xycoords=g, xytext=(.3, -1.2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=style.TICK_PT)
    ax.set_yticks([0, 2, 4])
    handles = [Line2D([], [], marker="o", color=style.GREY_MID, mec="white", mew=.35, ms=4, ls="none",
                      label="previous γ"),
               Line2D([], [], marker="o", color=style.ACCENT, mec="white", mew=.35, ms=3.6, ls="none",
                      label="applied γ"),
               Line2D([], [], marker="x", color=style.GREY_DARK, ms=3.2, mew=.7, ls="none", label="target γ")]
    ax.legend(handles=handles, loc="upper left", borderpad=0, handletextpad=.2, labelspacing=.25,
              handlelength=1.0, bbox_to_anchor=(.02, 1.0))
    tag(ax, p, ", one step")


# ----------------------------------------------------------------------------- e
def trajectory(ax, data, p):
    rows = data["e_trajectories"]
    styles = {"BP": (style.GREY_DARK, "-"), "uniform_positive": (style.GREY_MID, "--"),
              "uniform_negative": (style.GREY_MID, ":"), "TEMPO-BP": (style.ACCENT, "-")}
    ends = {}
    for mode, (c, ls) in styles.items():
        rr = [r for r in rows if r["mode"] == mode]
        x = np.array([num(r, "iteration") for r in rr]); y = np.array([num(r, "median_abs_R") for r in rr])
        assert np.all(y > 0)
        ax.plot(x, y, color=c, ls=ls, lw=1 if mode in ("BP", "TEMPO-BP") else .9, zorder=3 if mode == "TEMPO-BP" else 2)
        ends[mode] = (x[-1], y[-1])
        if mode == "uniform_positive":
            assert rr[-1]["interpolated_exit"] == "True"
    ymax = ends["uniform_positive"][1]
    ax.set(yscale="log", xlim=(0, 300), ylim=(1, ymax), xlabel="Iteration", ylabel="Median belief magnitude")
    ax.yaxis.set_major_locator(FixedLocator([10 ** k for k in range(0, int(np.log10(ymax)) + 1, 2)]))
    ax.yaxis.set_major_formatter(FuncFormatter(mc.power_label)); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0, 100, 200, 300])
    ux, uy = ends["uniform_positive"]
    ax.annotate("", xy=(ux, uy), xytext=(ux - 4, uy / 2), annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color=style.GREY_MID, lw=.7, mutation_scale=6))
    ax.text(ux + 10, uy / 3, f"γ = {UNIFORM_LABEL['uniform_positive']}\nruns away", fontsize=style.TICK_PT,
            color=style.GREY_DARK, va="top")
    bx, by = ends["BP"]
    ax.text(bx, by * 1.7, "BP", fontsize=style.TICK_PT, color=style.GREY_DARK, ha="right", va="bottom")
    nx, ny = ends["uniform_negative"]
    ax.text(nx, ny / 1.7, f"γ = {UNIFORM_LABEL['uniform_negative']}", fontsize=style.TICK_PT,
            color=style.GREY_DARK, ha="right", va="top")
    tx, ty = ends["TEMPO-BP"]
    ax.plot(tx, ty, **mc.mstyle("TEMPO-BP", linestyle="none", zorder=5))
    ax.annotate("TEMPO-BP\nconverges", (tx, ty), xytext=(-14, -17), textcoords="offset points", ha="center",
                va="top", fontsize=style.TICK_PT, color=style.ACCENT, linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=.4, color=style.ACCENT, shrinkA=1, shrinkB=2.5))
    tag(ax, p, ", one shot")


# ----------------------------------------------------------------------------- f
def ablation(axes, data):
    rows = data["f_ablation"]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    labels = {r["arm"]: r["label"] for r in rows}
    pos = {a: i for i, a in enumerate(arms)}
    for k, (ax, (code, name)) in enumerate(zip(axes, CODES)):
        rr = [r for r in rows if r["code"] == code]
        assert len(rr) == len(arms)
        for a in arms:
            ax.axhline(pos[a], color="#F1F1F1", lw=.35, zorder=0)
        for r in rr:
            c = style.ACCENT if r["arm"] == "tempo" else style.GREY_DARK
            x = num(r, "failures_per_10000")
            ax.errorbar(x, pos[r["arm"]], xerr=[[x - num(r, "ci_low")], [num(r, "ci_high") - x]], fmt="o",
                        color=c, ms=3.2, mec="white", mew=.3, elinewidth=.6, capsize=0, zorder=4)
        # One common log range for the three facets (all 95% intervals, 25% margin), decade ticks.
        vals = [num(r, "ci_low") for r in rows] + [num(r, "ci_high") for r in rows]
        lo, hi = min(vals) / 1.25, max(vals) * 1.25
        ax.set_xscale("log"); ax.set_xlim(lo, hi)
        ticks = [10 ** e for e in range(0, 7) if lo <= 10 ** e <= hi]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(len(arms) - .5, -.5)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if k == 0:
            ax.set_yticks(range(len(arms)), [labels[a] for a in arms])
            ax.get_yticklabels()[arms.index("tempo")].set_color(style.ACCENT)
        else:
            ax.set_yticks(range(len(arms)), [""] * len(arms))
        mc.title(ax, name)
    fig = axes[0].figure
    fig.canvas.draw()
    x0 = axes[0].get_position().x0; x1 = axes[-1].get_position().x1
    y0 = axes[0].get_position().y0
    fig.text((x0 + x1) / 2, y0 - 6.0 / H, "Logical failures per 10,000 shots", ha="center", va="top",
             fontsize=style.LABEL_PT)


UNIFORM_LABEL = {}


def draw(data):
    style.apply()
    p = data["_p"]
    # The +/-0.1 uniform-γ labels of panel e come from the trajectory provenance record.
    prov = json.loads((mc.DATA / "fig2_trajectory_provenance.json").read_text())
    for mode in ("uniform_positive", "uniform_negative"):
        UNIFORM_LABEL[mode] = signed(uniform_gamma(prov, mode))
    fig = plt.figure(figsize=(style.W2, H * style.MM))
    top, bot, h = 69.5, 11.0, 42.0          # two rows of equal height
    ax_a = mc.axes_mm(fig, H, 3, top, 29.6, h)
    ax_b = mc.axes_mm(fig, H, 45, top, 32, h)
    ax_c = mc.axes_mm(fig, H, 90, top, 32, h)
    ax_d = mc.axes_mm(fig, H, 136, top, 45, h)
    ax_e = mc.axes_mm(fig, H, 15, bot, 46, h)
    ax_f = [mc.axes_mm(fig, H, x, bot, 24, h) for x in (103, 130, 157)]
    schematic(ax_a); law(ax_b, data, p); failure(ax_c, data, p); response(ax_d, data, p)
    trajectory(ax_e, data, p); ablation(ax_f, data)
    mc.letter(ax_a, "a", dx=(6.5 - 3) / 25.4 * 72)          # same letter column as every other figure
    for ax, s in ((ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e")):
        mc.letter(ax, s, dx=-24)
    mc.letter(ax_f[0], "f", dx=(90 - 103) / 25.4 * 72 - 24)  # on the column of letter c
    return fig


def uniform_gamma(prov, mode):
    """γ of the fixed-memory runs, read from the arm table of the producer script (never typed here)."""
    import ast
    tree = ast.parse((mc.HERE / "extract_fig2_trajectories.py").read_text())
    hits = [ast.literal_eval(n.elts[2]) for n in ast.walk(tree)
            if isinstance(n, ast.Tuple) and len(n.elts) == 3
            and isinstance(n.elts[0], ast.Constant) and n.elts[0].value == mode
            and isinstance(n.elts[1], ast.Constant) and n.elts[1].value == "const"]
    hits = [h for h in hits if isinstance(h, (int, float))]
    assert len(hits) == 1, (mode, hits)
    assert mode in prov["summaries"]
    return float(hits[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    print(STEM, mc.save(draw(data), STEM, args.round))


if __name__ == "__main__":
    main()
