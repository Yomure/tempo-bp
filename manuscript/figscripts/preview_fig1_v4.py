#!/usr/bin/env python3
"""PREVIEW of main Fig. 1, version 4 (does not replace main_fig1.py or main_fig1.{pdf,png}).

a  Concept schematic (copied from main_fig1.py, unchanged).
b  One recorded gross-code shot (copied from main_fig1.py, unchanged; reads main_fig1_b_trajectories.csv).
c  Accuracy-depth plane on the gross code at p = 0.4% (replaces the fixed-memory plane, which stays in Fig. 2a):
   logical failure rate per round against decoding iterations, marker at the mean, bar to the 99th percentile,
   for every single-path decoder and both ensembles; ensemble depth is the per-shot maximum over members
   (ideal parallel depth). BP+OSD+CS-10 is a horizontal reference (its iterations are not comparable).
   Every value from paperdata.bb_accuracy().
d  Three tiles that echo the title: accurate, shallow, transferable. Every numeral computed here from
   paperdata.py and cross-checked against manuscript/figures/data/main_fig1_d_numbers.csv (never typed).

Outputs: manuscript/figures/preview/main_fig1_v4.{pdf,png}; plotted data in
manuscript/figures/data/preview_fig1_v4_*.csv. No decoder is run.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon
from matplotlib.ticker import FuncFormatter, NullLocator

import style
import mainfig_common as mc

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "manuscript/figures"
DATA = FIG / "data"
OUT = FIG / "preview"
sys.path.insert(0, str(ROOT / "manuscript/data"))
import paperdata as P  # noqa: E402

style.apply()
MM = style.MM
FW, FH = 183.0, 104.0         # figure size in mm
DY = FH - 90.0                # the top row (a, b) keeps its main_fig1 geometry, shifted up by DY
INK = "#222222"
DIAL_DX = 9.2
RIGHT_DX = 58.5
GAMMA_DX = 4.6
FS = style.TICK_PT


# ============================================================================ helpers (copied from main_fig1.py)
def letter(cv, x, y, s):
    cv.text(x, y, s, fontsize=style.PANEL_PT, fontweight="bold", ha="right", va="top", color="black")


def knob(cv, x, y, u, r=2.5, fill=style.GREY_DARK, track="#D9D9D9", lw=0.6, edge=INK, z=5):
    a_min, a_max = 225.0, -45.0
    ang = a_min - 270.0 * u
    cv.add_patch(Circle((x, y), r, facecolor="white", edgecolor=edge, lw=lw, zorder=z))
    rt = r + 0.95
    cv.add_patch(Arc((x, y), 2 * rt, 2 * rt, theta1=a_max, theta2=a_min, color=track, lw=1.3, zorder=z - 1,
                     capstyle="butt"))
    cv.add_patch(Arc((x, y), 2 * rt, 2 * rt, theta1=ang, theta2=a_min, color=fill, lw=1.3, zorder=z,
                     capstyle="butt"))
    t = np.deg2rad(ang)
    cv.plot([x + 0.15 * r * np.cos(t), x + 0.78 * r * np.cos(t)], [y + 0.15 * r * np.sin(t), y + 0.78 * r * np.sin(t)],
            color=fill, lw=1.0, solid_capstyle="round", zorder=z + 1)
    return ang


def check(cv, x, y, s=3.0, edge=INK, face="white", lw=0.6, z=5):
    cv.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, facecolor=face, edgecolor=edge, lw=lw, zorder=z))


def tanner(cv, xs_v, y_v, xs_c, y_c, edges, color="#C9C9C9", lw=0.45):
    for (c, v) in edges:
        p0, p1 = np.array([xs_c[c], y_c]), np.array([xs_v[v], y_v])
        p1 = p1 - 3.75 * (p1 - p0) / np.linalg.norm(p1 - p0)
        cv.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, zorder=1, solid_capstyle="round")


EDGES = [(0, 0), (0, 1), (0, 3), (1, 1), (1, 2), (1, 4), (2, 0), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4)]


# ============================================================================ panel a (copied)
def panel_a(cv, x0, y_top):
    dx = DIAL_DX
    y_title = y_top
    y_v, y_c = y_top - 22.0, y_top - 34.0
    xl = x0
    xs_v = [xl + i * dx for i in range(5)]
    xs_c = [xl + dx / 2 + i * dx for i in range(4)]
    cv.text(np.mean(xs_v), y_title, "fixed memory", ha="center", va="top", fontsize=7, color=style.GREY_DARK)
    tanner(cv, xs_v, y_v, xs_c, y_c, EDGES)
    for x, u in zip(xs_v, [0.62, 0.15, 0.83, 0.38, 0.55]):
        knob(cv, x, y_v, u, fill=style.GREY_MID)
    for x in xs_c:
        check(cv, x, y_c)
    cv.text(xs_v[0] - GAMMA_DX, y_v + 2.4, "γ", fontsize=7, fontstyle="italic", color=style.GREY_DARK, ha="right")
    y_r = y_v + 9.8
    run_w, gap = 7.6, 4.2
    xr = np.mean(xs_v) - (3 * run_w + 2 * gap) / 2
    for k in range(3):
        cv.add_patch(FancyBboxPatch((xr, y_r - 1.6), run_w, 3.2, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor="white", edgecolor="#BDBDBD", lw=0.5, zorder=4))
        cv.text(xr + run_w / 2, y_r - 0.05, f"run {k + 1}", ha="center", va="center", fontsize=6, color=mc.AUX,
                zorder=5)
        if k < 2:
            cv.add_patch(FancyArrowPatch((xr + run_w + 0.6, y_r), (xr + run_w + gap - 0.6, y_r), arrowstyle="-|>",
                                         mutation_scale=4.5, lw=0.5, color=mc.AUX, zorder=4, shrinkA=0, shrinkB=0))
        xr += run_w + gap

    xr0 = x0 + RIGHT_DX
    xs_v = [xr0 + i * dx for i in range(5)]
    xs_c = [xr0 + dx / 2 + i * dx for i in range(4)]
    cv.text(np.mean(xs_v), y_title, "feedback on memory", ha="center", va="top", fontsize=7, color=style.ACCENT)
    BRAKE, HOLD = 1, 3
    MSG = {BRAKE: 0, HOLD: 2}
    tanner(cv, xs_v, y_v, xs_c, y_c, EDGES)
    for i, (x, u) in enumerate(zip(xs_v, [0.52, 0.28, 0.62, 0.80, 0.40])):
        knob(cv, x, y_v, u, fill=style.ACCENT if i in (BRAKE, HOLD) else "#E7AE9F")
    for x in xs_c:
        check(cv, x, y_c)
    cv.text(xs_v[0] - GAMMA_DX, y_v + 2.4, "γ", fontsize=7, fontstyle="italic", color=style.GREY_DARK, ha="right")
    for v, c in MSG.items():
        p0 = np.array([xs_c[c], y_c]); p1 = np.array([xs_v[v], y_v])
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        cv.add_patch(FancyArrowPatch(p0 + 2.0 * d, p1 - 3.7 * d, arrowstyle="-|>", mutation_scale=5.5, lw=0.9,
                                     color=style.ACCENT, zorder=6, shrinkA=0, shrinkB=0))
    for v, sgn in [(BRAKE, +1), (HOLD, -1)]:
        x, r = xs_v[v], 5.1
        th1, th2 = 62, 118
        cv.add_patch(Arc((x, y_v), 2 * r, 2 * r, theta1=th1, theta2=th2, color=style.ACCENT, lw=0.7, zorder=6))
        t = np.deg2rad(th2 if sgn > 0 else th1)
        tan = np.array([-np.sin(t), np.cos(t)]) * sgn
        tipxy = np.array([x + r * np.cos(t), y_v + r * np.sin(t)])
        cv.add_patch(FancyArrowPatch(tipxy - 0.9 * tan, tipxy + 0.25 * tan, arrowstyle="-|>", mutation_scale=5,
                                     lw=0.0, color=style.ACCENT, zorder=7, shrinkA=0, shrinkB=0))

    def glyph(xc, yb, kind):
        w, h = 7.0, 4.0
        xs = np.linspace(xc - w / 2, xc + w / 2 - 1.8, 5)
        if kind == "brake":
            y0 = yb
            ys = yb + 0.4 + 2.4 * (np.exp(np.linspace(0, 1.5, 5)) - 1) / (np.exp(1.5) - 1)
            yp = yb + h
        else:
            y0 = yb + 1.3
            ys = yb + np.array([3.9, 3.7, 3.25, 2.6, 1.9])
            yp = yb + 0.2
        cv.plot([xc - w / 2 - 0.5, xc + w / 2 + 0.5], [y0, y0], color="#BDBDBD", lw=0.4, zorder=2)
        cv.plot(xs, ys, color=INK, lw=0.7, zorder=4, solid_capstyle="round")
        xp = xc + w / 2
        cv.plot([xs[-1], xp], [ys[-1], yp], color=style.ACCENT, lw=0.7, ls=(0, (1.4, 0.9)), zorder=4)
        cv.add_patch(Circle((xp, yp), 0.55, facecolor="white", edgecolor=style.ACCENT, lw=0.6, zorder=5))
    gy = y_v + 7.8
    glyph(xs_v[BRAKE], gy, "brake")
    glyph(xs_v[HOLD], gy, "hold")
    cv.text(xs_v[BRAKE], gy + 5.6, "brake", ha="center", va="bottom", fontsize=7, color=style.ACCENT)
    cv.text(xs_v[HOLD], gy + 5.6, "hold", ha="center", va="bottom", fontsize=7, color=style.ACCENT)
    cv.text(np.mean(xs_v), y_c - 3.2, "next check update, already computed by BP", ha="center", va="top",
            fontsize=6, color=style.ACCENT)


# ============================================================================ panel b (copied)
B_RECT = (126.5, 52.0 + DY, 44.0, 33.0)
B_ORDER = ("Mem-BP", "BP", "Relay-BP-1", "TEMPO-BP")
B_LW = {"Mem-BP": 0.6, "BP": 0.4, "Relay-BP-1": 0.7, "TEMPO-BP": 1.1}
B_TEXT = {"BP": style.GREY_DARK, "Mem-BP": "#A9A9A9"}


def b_traces():
    rows = mc.read_csv("main_fig1_b_trajectories.csv")
    out = {}
    for name in ("BP", "Mem-BP", "Relay-BP-1", "TEMPO-BP"):
        rs = [r for r in rows if r["decoder"] == name]
        out[name] = dict(it=np.array([int(r["iteration"]) for r in rs]),
                         u=np.array([int(r["unsatisfied_checks"]) for r in rs]),
                         leg=np.array([int(r["leg"]) for r in rs]),
                         ok=np.array([int(r["logically_correct"]) for r in rs]),
                         valid=np.array([int(r["converged"]) for r in rs]))
        assert np.array_equal(out[name]["it"], np.arange(len(rs)))
    return out


def panel_b(fig):
    T = b_traces()
    ax = mc.axes_mm(fig, FH, *B_RECT)
    relay, bp, mem, tp = T["Relay-BP-1"], T["BP"], T["Mem-BP"], T["TEMPO-BP"]
    restart = int(np.argmax(relay["leg"] > 0))
    assert np.array_equal(relay["u"][:restart], mem["u"][:restart])
    assert tp["ok"][-1] == 1 and relay["ok"][-1] == 1 and tp["u"][-1] == 0 and relay["u"][-1] == 0
    drawn = {"Mem-BP": slice(None), "BP": slice(None), "Relay-BP-1": slice(restart - 1, None), "TEMPO-BP": slice(None)}
    halo = [pe.Stroke(linewidth=B_LW["TEMPO-BP"] + 1.2, foreground="white"), pe.Normal()]
    rows = []
    for k, name in enumerate(B_ORDER):
        t = T[name]
        line, = ax.plot(t["it"][drawn[name]], t["u"][drawn[name]], color=style.METHODS[name][0], lw=B_LW[name],
                        zorder=3 + k, solid_joinstyle="round", solid_capstyle="round")
        if name == "TEMPO-BP":
            line.set_path_effects(halo)
        rows += [dict(panel="b", decoder=name, iteration=int(i), unsatisfied_checks=int(u),
                      source="manuscript/figures/data/main_fig1_b_trajectories.csv")
                 for i, u in zip(t["it"][drawn[name]], t["u"][drawn[name]])]
    ax.axhline(0, color=mc.GUIDE, lw=mc.GUIDE_LW, zorder=1)
    for name, t, txt in (("TEMPO-BP", tp, f"TEMPO-BP, {tp['it'][-1]}"), ("Relay-BP-1", relay, f"{relay['it'][-1]}")):
        c = style.METHODS[name][0]
        ax.plot(t["it"][-1], 0, marker="o", ms=3.2 if name == "TEMPO-BP" else 2.7, mfc=c, mec="white", mew=0.4,
                zorder=20, clip_on=False)
        ax.annotate(txt, xy=(t["it"][-1], 0), xytext=(2.6, 1.0), textcoords="offset points", fontsize=FS,
                    color=c, ha="left", va="bottom", zorder=21)
    ax.annotate("valid correction", xy=(1, 0), xycoords=("axes fraction", "data"), xytext=(0, 1.0),
                textcoords="offset points", fontsize=FS, color=mc.AUX, ha="right", va="bottom")
    top = relay["u"][restart:].max()
    ri = restart + int(np.nonzero(relay["u"][restart:] >= 0.95 * top)[0].max())
    ax.annotate("Relay-BP-1 restarts", xy=(relay["it"][ri], relay["u"][ri]), xytext=(3.0, 0.5),
                textcoords="offset points", fontsize=FS, color=style.RELAY_LIGHT, ha="left", va="center")
    for name, t, va in (("BP", bp, "bottom"), ("Mem-BP", mem, "top")):
        c, mk = style.METHODS[name][0], style.METHODS[name][1]
        if mk == "x":
            ax.plot(t["it"][-1], t["u"][-1], marker=mk, ms=mc.MS[name] - 0.6, mec=c, mew=0.8, zorder=20, clip_on=False)
        else:
            ax.plot(t["it"][-1], t["u"][-1], marker=mk, ms=mc.MS[name], mfc=c, mec="white", mew=0.3, zorder=20,
                    clip_on=False)
        ax.annotate(f"{name}\n{t['u'][-1]} left", xy=(t["it"][-1], t["u"][-1]),
                    xytext=(3.5, -1.8 if va == "bottom" else 1.8), textcoords="offset points", fontsize=FS,
                    color=B_TEXT[name], ha="left", va=va, linespacing=1.05, annotation_clip=False)
    ax.set_yscale("symlog", linthresh=1, linscale=0.6)
    ax.set_ylim(-0.3, 900)
    ax.set_yticks([0, 1, 10, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Iteration"); ax.set_ylabel("Unsatisfied checks")
    mc.title(ax, "gross, $p$ = 0.4%, one shot")
    return ax, rows


# ============================================================================ panel c (accuracy-depth plane)
C_CODE, C_P = "BB144", 0.004
C_ORDER = ("TEMPO-static", "BP", "Mem-BP", "DMem-warm", "Relay-BP-5", "Relay-BP-1", "TEMPO-BP", "TEMPO ensemble")
C_LABEL = {"TEMPO ensemble": "TEMPO ensemble"}
C_GREY_TEXT = {"Mem-BP": "#A9A9A9", "DMem-warm": "#A9A9A9", "TEMPO-static": style.GREY_MID, "BP": style.GREY_DARK}


def c_cells():
    acc = P.bb_accuracy()
    cells = {m: acc[(C_CODE, C_P, m)] for m in C_ORDER + ("BP+OSD+CS-10",)}
    for m in C_ORDER:
        assert cells[m].mean_depth is not None and cells[m].p99_depth is not None, m
    return cells


def panel_c(ax):
    cells = c_cells()
    rows = []
    for m in C_ORDER:
        c = cells[m]
        col, mk = style.METHODS[m][0], style.METHODS[m][1]
        y, x0, x1 = c.per_round, c.mean_depth, c.p99_depth
        hi = m in ("TEMPO-BP", "TEMPO ensemble")
        z = 8 if hi else 4
        ax.plot([x0, x1], [y, y], color=col, lw=0.9 if hi else 0.7, solid_capstyle="butt", zorder=z - 1,
                alpha=1 if hi else 0.9)
        ax.plot([x1], [y], marker="|", ms=3.2, mew=0.7 if hi else 0.6, color=col, zorder=z)
        kw = mc.mstyle(m) if m in mc.MS else dict(marker=mk, markersize=3.4, color=col, markerfacecolor=col,
                                                   markeredgecolor="white", markeredgewidth=mc.MEW_FILLED)
        kw.update(linestyle="none", zorder=z + 1)
        if m == "TEMPO-static":     # open circle keeps it apart from TEMPO-BP in greyscale
            kw.update(markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.6)
        ax.plot([x0], [y], **kw)
        lo, hi_ = c.per_round_ci
        rows.append(dict(panel="c", decoder=m, code=C_CODE, p=C_P, rounds=c.rounds, shots=c.shots,
                         failures=c.failures, failure_rate_per_shot=c.rate, failure_rate_per_round=y,
                         per_round_cp95_low=lo, per_round_cp95_high=hi_, mean_iterations_drawn=x0,
                         p99_iterations_drawn=x1,
                         depth_definition=("per-shot max over members (ideal parallel depth)"
                                           if m == "TEMPO ensemble" else "iterations of the single path"),
                         source=c.source))
    osd = cells["BP+OSD+CS-10"]
    ax.axhline(osd.per_round, color=style.GREY_MID, lw=0.6, ls=(0, (3, 2)), zorder=2)
    rows.append(dict(panel="c", decoder="BP+OSD+CS-10", code=C_CODE, p=C_P, rounds=osd.rounds, shots=osd.shots,
                     failures=osd.failures, failure_rate_per_shot=osd.rate, failure_rate_per_round=osd.per_round,
                     per_round_cp95_low=osd.per_round_ci[0], per_round_cp95_high=osd.per_round_ci[1],
                     mean_iterations_drawn="", p99_iterations_drawn="",
                     depth_definition="reference line (iterations not comparable)", source=osd.source))
    ax.set(xscale="log", yscale="log", xlim=(40, 4e4), ylim=(1.15e-4, 2.5e-2))
    mc.decades(ax, "x"); mc.decades(ax)
    ax.set_xticks([100, 1000, 10000]); ax.set_yticks([1e-3, 1e-2])
    ax.set_xlabel("Decoding iterations")
    # key: marker = mean, bar end = 99th percentile (bottom-right corner, away from the grey decoders)
    ky, kx0, kx1 = 2.0e-4, 2600, 13000
    ax.plot([kx0, kx1], [ky, ky], color=mc.AUX, lw=0.7, solid_capstyle="butt")
    ax.plot([kx1], [ky], marker="|", ms=3.2, mew=0.6, color=mc.AUX)
    ax.plot([kx0], [ky], marker="o", ms=3.2, color=mc.AUX, mec="white", mew=mc.MEW_FILLED)
    for x, t in ((kx0, "mean"), (kx1, "99th pct.")):
        ax.annotate(t, xy=(x, ky), xytext=(0, -2.6), textcoords="offset points", fontsize=FS, color=mc.AUX,
                    ha="center", va="top")
    ax.set_ylabel("Logical failure rate per round")
    return cells, rows


def label_c(ax, cells):
    """Direct labels: the fixed-memory group stacked right of their common bar end; the feedback group by marker."""
    tr = ax.transData
    # upper (fixed-memory) group: all end at the same 99th percentile; stack labels with a minimum spacing
    grp = sorted(("TEMPO-static", "BP", "Mem-BP", "DMem-warm"), key=lambda m: -cells[m].per_round)
    nudge = {"TEMPO-static": 1.3, "BP": -1.0, "Mem-BP": -0.6, "DMem-warm": 0.0}   # pt; keeps 6-pt labels apart
    for m in grp:
        c = cells[m]
        ax.annotate(m, xy=(c.p99_depth, c.per_round), xytext=(3.0, nudge[m]), textcoords="offset points", fontsize=FS,
                    color=C_GREY_TEXT[m], ha="left", va="center")
    for m, (dx, dy, ha, xy) in {
        "Relay-BP-5": (3.0, 0, "left", "p99"),
        "Relay-BP-1": (3.0, 0, "left", "p99"),
        "TEMPO-BP": (-2.0, 3.2, "left", "mean"),
        "TEMPO ensemble": (-2.0, -3.4, "left", "mean"),
    }.items():
        c = cells[m]
        x = c.p99_depth if xy == "p99" else c.mean_depth
        col = style.METHODS[m][0]
        ax.annotate(m, xy=(x, c.per_round), xytext=(dx, dy), textcoords="offset points", fontsize=FS, color=col,
                    ha=ha, va="center" if dy == 0 else ("bottom" if dy > 0 else "top"))
    osd = cells["BP+OSD+CS-10"]
    ax.annotate("BP+OSD+CS-10", xy=(1, osd.per_round), xycoords=("axes fraction", "data"), xytext=(0, 1.2),
                textcoords="offset points", fontsize=FS, color=mc.AUX, ha="right", va="bottom")


# ============================================================================ panel d (three tiles)
def tile_numbers():
    """Copied from main_fig1.tile_numbers, plus the mean iterations of TEMPO-BP and Relay-BP-1."""
    acc = P.bb_accuracy()
    bp, tp = acc[("BB144", 0.004, "BP")], acc[("BB144", 0.004, "TEMPO-BP")]
    ens, rel = acc[("BB144", 0.004, "TEMPO ensemble")], acc[("BB144", 0.004, "Relay-BP-5")]
    r1 = acc[("BB144", 0.004, "Relay-BP-1")]
    gross = P.CODES["BB144"]
    bb_pts = [(c, p) for (c, p, m) in acc if m == "TEMPO ensemble"]
    ens_ok = sum(acc[(c, p, "TEMPO ensemble")].failures <= acc[(c, p, "Relay-BP-5")].failures for c, p in bb_pts)
    t = P.timing("LP20")
    wins = total = 0
    for code in P.TRANSFER_CODES:
        a = P.transfer_accuracy(code)
        for p in P.transfer_points(code):
            total += 1
            wins += a[(p, "TEMPO-BP")].failures < a[(p, "Relay-BP-5")].failures
    N = dict(bp_rate=bp.rate, tempo_rate=tp.rate, ens_fail=ens.failures, relay_fail=rel.failures,
             member_cap=gross.member_cap, members=gross.members, relay_cap=P.RELAY5_CAP,
             cap_ratio=P.RELAY5_CAP / gross.member_cap, ens_no_more_points=ens_ok, ens_points=len(bb_pts),
             lp20_ratio=t["Relay-BP-5"].mean_seconds / t["TEMPO-BP"].mean_seconds,
             transfer_wins=wins, transfer_points=total, transfer_codes=len(P.TRANSFER_CODES),
             tempo_mean_iter=tp.mean_iterations, relay1_mean_iter=r1.mean_iterations)
    S = dict(bp_rate=bp.source, tempo_rate=tp.source, ens_fail=ens.source, relay_fail=rel.source,
             member_cap="paperdata.CODES['BB144'].member_cap", members="paperdata.CODES['BB144'].members",
             relay_cap=P.BUDGET_SOURCE, cap_ratio="derived: relay_cap / member_cap",
             ens_no_more_points="paperdata.bb_accuracy(): ensemble <= Relay-BP-5 failures", ens_points="same",
             lp20_ratio=t["Relay-BP-5"].source + " ; " + t["TEMPO-BP"].source,
             transfer_wins="paperdata.transfer_accuracy(code)", transfer_points="same", transfer_codes="same",
             tempo_mean_iter=tp.source, relay1_mean_iter=r1.source)
    assert ens_ok == len(bb_pts) and wins == total
    # cross-check against the frozen main_fig1 export
    ref = {r["key"]: r["value"] for r in csv.DictReader((DATA / "main_fig1_d_numbers.csv").open())
           if r["key"] != "tile_text"}
    for k in ("bp_rate", "tempo_rate", "ens_fail", "relay_fail", "member_cap", "members", "relay_cap", "cap_ratio",
              "lp20_ratio", "transfer_wins", "transfer_points", "transfer_codes"):
        assert abs(float(ref[k]) - float(N[k])) < 1e-9 * max(1, abs(float(N[k]))), (k, ref[k], N[k])
    return N, S


def icon(cv, kind, x, y, s=4.6, color=style.GREY_DARK, lw=0.7):
    """Minimal line icons on an s x s mm box whose lower-left corner is (x, y); one stroke weight for all."""
    cx, cy = x + s / 2, y + s / 2
    k = dict(color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    if kind == "accurate":                      # bullseye
        for r in (s / 2, s / 2 * 0.55):
            cv.add_patch(Circle((cx, cy), r, fill=False, edgecolor=color, lw=lw, zorder=5))
        cv.add_patch(Circle((cx, cy), s * 0.08, facecolor=color, edgecolor="none", zorder=5))
    elif kind == "shallow":                     # layered depth, descent stops at the first layer
        ys = [y + s * f for f in (0.64, 0.42, 0.21, 0.0)]
        for i, yy in enumerate(ys):
            cv.plot([x, x + s], [yy, yy], **{**k, "color": color if i == 0 else "#C8C8C8"})
        cv.add_patch(FancyArrowPatch((cx, y + s * 1.12), (cx, ys[0] + 0.2), arrowstyle="-|>", mutation_scale=4.2,
                                     lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=6))
    elif kind == "transferable":                # one code shape carried to another
        a = s * 0.42
        cv.add_patch(Rectangle((x, y + 0.1), a, a, fill=False, edgecolor=color, lw=lw, zorder=5))
        hx, hy, hr = x + s - a / 2, y + 0.1 + a / 2, a / 2 * 1.12
        hexv = [(hx + hr * np.cos(t), hy + hr * np.sin(t)) for t in np.deg2rad(np.arange(0, 360, 60) + 30)]
        cv.add_patch(Polygon(hexv, closed=True, fill=False, edgecolor=color, lw=lw, zorder=5))
        cv.add_patch(FancyArrowPatch((x + a / 2, y + a + 0.7), (hx, y + a + 0.7), connectionstyle="arc3,rad=-0.6",
                                     arrowstyle="-|>", mutation_scale=4.2, lw=lw, color=color, shrinkA=0,
                                     shrinkB=0, zorder=6))


def panel_d(cv, x0, y_top, col_w, N):
    pct = lambda v: f"{100 * v:.2f}%"
    tiles = [
        ("accurate", pct(N["tempo_rate"]), ["logical failures,", "one run"], ["gross code, $p$ = 0.4%"],
         (pct(N["bp_rate"]), ["BP on the", "same shots"])),
        ("shallow", f"{N['cap_ratio']:.0f}×", ["lower iteration limit", "than Relay-BP-5"],
         [f"{N['member_cap']:,} vs {N['relay_cap']:,}; {N['members']} runs,", "no more failures"],
         (f"{N['tempo_mean_iter']:.0f} vs {N['relay1_mean_iter']:.0f}", ["mean iterations,", "TEMPO-BP vs Relay-BP-1"])),
        ("transferable", f"{N['transfer_wins']}/{N['transfer_points']}", ["points with fewer", "failures than Relay-BP-5"],
         [f"{N['transfer_codes']} other code families,", "gross-code parameters"],
         (f"{N['lp20_ratio']:.0f}×", ["faster on LP20,", "one CPU core"])),
    ]
    for k, (word, big, desc, note, (num2, txt2)) in enumerate(tiles):
        cx = x0 + k * col_w
        icon(cv, word, cx, y_top - 4.6)
        cv.text(cx + 6.6, y_top - 2.3, word, fontsize=style.LABEL_PT, color=INK, ha="left", va="center")
        cv.plot([cx, cx + col_w - 3.0], [y_top - 7.0, y_top - 7.0], color="#D6D6D6", lw=0.5)
        cv.text(cx, y_top - 8.6, big, fontsize=14, color=style.ACCENT, ha="left", va="top")
        cv.text(cx, y_top - 15.2, "\n".join(desc), fontsize=style.LABEL_PT, color=INK, ha="left", va="top",
                linespacing=1.15)
        cv.text(cx, y_top - 21.4, "\n".join(note), fontsize=FS, color=mc.AUX, ha="left", va="top", linespacing=1.2)
        y2 = y_top - 29.2
        cv.text(cx, y2, num2, fontsize=9, color=INK, ha="left", va="top")
        cv.text(cx, y2 - 4.3, "\n".join(txt2), fontsize=FS, color=mc.AUX, ha="left", va="top", linespacing=1.2)
    tiles = [(w, b, d + n, [n2] + t2) for w, b, d, n, (n2, t2) in tiles]
    return tiles


# ============================================================================ build
def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    cv = fig.add_axes([0, 0, 1, 1], zorder=-1)
    cv.set_xlim(0, FW); cv.set_ylim(0, FH); cv.axis("off")
    LX = 6.5
    TOP = FH - 1.5
    panel_a(cv, 13.5, TOP - 0.6)
    letter(cv, LX, TOP, "a")
    axb, brows = panel_b(fig)
    letter(cv, 118.0, TOP, "b")

    # c: bottom-left accuracy-depth plane
    C_BOT, C_TOP = 9.0, 51.0
    axc = mc.axes_mm(fig, FH, 15.0, C_BOT, 58.0, C_TOP - C_BOT)
    axc.patch.set_visible(False)          # direct labels run past the right spine; no fill to clip them
    cells, crows = panel_c(axc)
    label_c(axc, cells)
    mc.letter(axc, "c", dx=-24)
    mc.title(axc, "gross, $p$ = 0.4%")

    # d: bottom-right, three tiles
    N, S = tile_numbers()
    D_X0 = 92.0
    tiles = panel_d(cv, D_X0, C_TOP + 0.4, (FW - D_X0 - 1.0) / 3, N)
    mc.letter(axc, "d", x=(D_X0 - 15.0) / 58.0, dx=-2.0)   # same baseline as c

    stem = OUT / "main_fig1_v4"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)

    write_csv(DATA / "preview_fig1_v4_b_trajectories.csv", brows)
    write_csv(DATA / "preview_fig1_v4_c_accuracy_depth.csv", crows)
    drows = [dict(key=k, value=v, source=S[k]) for k, v in N.items()]
    drows += [dict(key="tile_text", value=" | ".join([w, b, " ".join(d), " ".join(s)]),
                   source="rendered from the values above") for w, b, d, s in tiles]
    write_csv(DATA / "preview_fig1_v4_d_numbers.csv", drows)

    audit = mc.SKILL / "audit_figure_collisions.py"
    if audit.exists():
        res = subprocess.run([sys.executable, str(audit), f"{stem}.pdf"], capture_output=True, text=True)
        print("\n".join(l for l in res.stdout.splitlines() if l.startswith(("summary", "verdict", "-", "  "))
                        )[:3000])


if __name__ == "__main__":
    build()
