#!/usr/bin/env python3
"""Main Fig. 1 (next to the Introduction): feedback on memory, at a glance.

a  Concept schematic (vector primitives, unchanged).  Left: open loop, memory strengths fixed before decoding and
   runs chained in series.  Right: closed loop, each variable reads the next check update that BP computes anyway
   and turns its own memory knob: brake when its belief is being reinforced, hold when its decision is about to flip.
b  Projection landscape of one recorded gross-code shot (p = 0.4%) from main_fig1_b_trajectories.csv: every dot or
   vertex is a recorded iterate projected on the first two principal components of the recorded beliefs.  The grey
   relief is main_fig1_b_surface_zoom.npz (interpolation of the recorded unsatisfied-check counts on the PC plane),
   smoothed for display only and faded to paper outside the interpolation hull.  BP and Mem-BP are shown as their
   iterates from iteration B_LATE_FROM on; the common start and the common first step are drawn once; Relay-BP-1's
   warm-up leg equals Mem-BP state for state (asserted) and is drawn once, as Mem-BP.  The PC plane is shown
   through a separable monotone asinh compression centred on the valid correction (B_LENS; see caption).  Text is
   kept to the decoder names, "start", the named goal ring and one number (TEMPO-BP's iterations); the other counts
   are in the caption (manuscript/figures/CAPTION_fig1_final.md).
c  Speed-failure plane on the gross code at p = 0.4% from manuscript/figures/data/fig2_tradeoff.csv (unchanged).
d  Three lockups (accurate, shallow, transferable): one icon set on light discs, the title word and one metric with
   its reference, every numeral computed here from paperdata.py; all text on one baseline grid.
e  Accuracy-depth plane on the gross code at p = 0.4% from paperdata.bb_accuracy(): failure rate per round against
   decoding iterations (marker = mean, bar end = 99th percentile, keyed on the tag line; ensemble depth = per-shot
   maximum over members), BP+OSD+CS-10 as a dashed reference, and the FPGA iteration budget of one 12-round window
   (Supplementary Note 5).

Outputs: manuscript/figures/main_fig1.{pdf,png}; plotted data in manuscript/figures/data/main_fig1_*.csv.
No decoder is run by this plotting script; extract_main_fig1_landscape.py froze the native diagnostic.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, NullLocator
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

import style
import mainfig_common as mc

ROOT = mc.ROOT
FIG = mc.FIGURES
DATA = mc.DATA
sys.path.insert(0, str(mc.MANUSCRIPT / "data"))
import paperdata as P  # noqa: E402

style.apply()
MM = style.MM
FW, FH = 183.0, 99.0         # figure size in mm
INK = "#222222"
FS = style.TICK_PT
DIAL_DX = 9.2                 # spacing of the dials in panel a (mm)
RIGHT_DX = 54.0               # offset of the closed-loop half from the open-loop half (mm)
GAMMA_DX = 4.6                # gamma label left of the first dial (mm)


# ============================================================================ helpers
def sup(e: int) -> str:
    return "10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def letter(cv, x, y, s):
    cv.text(x, y, s, fontsize=style.PANEL_PT, fontweight="bold", ha="right", va="top", color="black")


def knob(cv, x, y, u, r=2.5, fill=style.GREY_DARK, track="#D9D9D9", lw=0.6, edge=INK, z=5):
    """A variable node drawn as a dial: grey track from min (7 o'clock) to max (5 o'clock), filled arc up to u."""
    a_min, a_max = 225.0, -45.0                     # degrees, clockwise sweep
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


def tanner(cv, xs_v, y_v, xs_c, y_c, edges, color="#C9C9C9", lw=0.45, hi=None):
    hi = hi or {}
    for (c, v) in edges:
        col, w = hi.get((c, v), (color, lw))
        p0, p1 = np.array([xs_c[c], y_c]), np.array([xs_v[v], y_v])
        p1 = p1 - 3.75 * (p1 - p0) / np.linalg.norm(p1 - p0)       # stop outside the dial track
        cv.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=w, zorder=1 if (c, v) not in hi else 3,
                solid_capstyle="round")


# ============================================================================ panel a
EDGES = [(0, 0), (0, 1), (0, 3), (1, 1), (1, 2), (1, 4), (2, 0), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4)]


def panel_a(cv, x0, y_top):
    """Concept schematic in mm coordinates of the canvas axes."""
    dx = DIAL_DX
    y_title = y_top
    y_v, y_c = y_top - 22.0, y_top - 34.0
    # ---------------------------------------------------------------- open loop (left)
    xl = x0
    xs_v = [xl + i * dx for i in range(5)]
    xs_c = [xl + dx / 2 + i * dx for i in range(4)]
    cv.text(np.mean(xs_v), y_title, "fixed memory", ha="center", va="top", fontsize=7, color=style.GREY_DARK)
    tanner(cv, xs_v, y_v, xs_c, y_c, EDGES)
    fixed_u = [0.62, 0.15, 0.83, 0.38, 0.55]
    for x, u in zip(xs_v, fixed_u):
        knob(cv, x, y_v, u, fill=style.GREY_MID)
    for x in xs_c:
        check(cv, x, y_c)
    cv.text(xs_v[0] - GAMMA_DX, y_v + 2.4, "γ", fontsize=7, fontstyle="italic", color=style.GREY_DARK, ha="right")
    # fixed memory needs repeated runs: three small labelled steps on the same band as the belief glyphs
    y_r = y_v + 9.8
    run_w, gap = 7.6, 4.2
    xr = np.mean(xs_v) - (3 * run_w + 2 * gap) / 2
    for k in range(3):
        cv.add_patch(FancyBboxPatch((xr, y_r - 1.6), run_w, 3.2, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor="white", edgecolor="#BDBDBD", lw=0.5, zorder=4))
        cv.text(xr + run_w / 2, y_r - 0.05, f"leg {k + 1}", ha="center", va="center", fontsize=6, color=mc.AUX,
                zorder=5)
        if k < 2:
            cv.add_patch(FancyArrowPatch((xr + run_w + 0.6, y_r), (xr + run_w + gap - 0.6, y_r), arrowstyle="-|>",
                                         mutation_scale=4.5, lw=0.5, color=mc.AUX, zorder=4, shrinkA=0, shrinkB=0))
        xr += run_w + gap

    # ---------------------------------------------------------------- closed loop (right)
    xr0 = x0 + RIGHT_DX
    xs_v = [xr0 + i * dx for i in range(5)]
    xs_c = [xr0 + dx / 2 + i * dx for i in range(4)]
    cv.text(np.mean(xs_v), y_title, "feedback on memory", ha="center", va="top", fontsize=7, color=style.ACCENT)
    BRAKE, HOLD = 1, 3          # variable indices
    MSG = {BRAKE: 0, HOLD: 2}   # check whose next update each active variable reads
    tanner(cv, xs_v, y_v, xs_c, y_c, EDGES)
    live_u = [0.52, 0.28, 0.62, 0.80, 0.40]
    for i, (x, u) in enumerate(zip(xs_v, live_u)):
        active = i in (BRAKE, HOLD)
        knob(cv, x, y_v, u, fill=style.ACCENT if active else "#E7AE9F")
    for x in xs_c:
        check(cv, x, y_c)
    cv.text(xs_v[0] - GAMMA_DX, y_v + 2.4, "γ", fontsize=7, fontstyle="italic", color=style.GREY_DARK, ha="right")

    # the next check-to-variable message (computed by BP anyway) is read by the variable
    for v, c in MSG.items():
        p0 = np.array([xs_c[c], y_c]); p1 = np.array([xs_v[v], y_v])
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        a, b = p0 + 2.0 * d, p1 - 3.7 * d
        cv.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5.5, lw=0.9, color=style.ACCENT,
                                     zorder=6, shrinkA=0, shrinkB=0))
    # rotation cue over the active knobs: counter-clockwise = lower gamma (brake), clockwise = raise (hold)
    for v, sgn in [(BRAKE, +1), (HOLD, -1)]:
        x, r = xs_v[v], 5.1
        th1, th2 = 62, 118
        cv.add_patch(Arc((x, y_v), 2 * r, 2 * r, theta1=th1, theta2=th2, color=style.ACCENT, lw=0.7, zorder=6))
        tip = th2 if sgn > 0 else th1
        t = np.deg2rad(tip)
        tan = np.array([-np.sin(t), np.cos(t)]) * sgn
        tipxy = np.array([x + r * np.cos(t), y_v + r * np.sin(t)])
        cv.add_patch(FancyArrowPatch(tipxy - 0.9 * tan, tipxy + 0.25 * tan, arrowstyle="-|>", mutation_scale=5,
                                     lw=0.0, color=style.ACCENT, zorder=7, shrinkA=0, shrinkB=0))

    # belief glyphs above the active variables: past belief (solid) and one-step prediction (dashed, open)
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
    return dict(BRAKE=BRAKE, HOLD=HOLD)


# ============================================================================ panel b (projection landscape)
# Honesty rules: every dot / vertex is a recorded iterate (no resampling, no smoothing of paths); the relief is the
# exported interpolation of recorded unsatisfied-check counts, display-smoothed (NaN-aware Gaussian, stays an
# average) and faded to paper outside the interpolation hull; BP / Mem-BP iterates before B_LATE_FROM are omitted,
# not moved; nothing is shifted to separate the clouds from the valid correction.
B_NAMES = ("BP", "Mem-BP", "Relay-BP-1", "TEMPO-BP")
B_LATE_FROM = 10                    # BP / Mem-BP iterates drawn from this iteration on (both settled by then)
B_XLIM = (-1.75, 1.9)               # PC1 window: all drawn TEMPO and late BP / Mem-BP iterates inside (asserted);
                                    # extends right of the clouds to hold their labels
B_SIGMA = 3.0                       # extra display smoothing of the relief, grid pixels
B_RELIEF = ("#F8F8F8", "#CDCDCD")   # fewest -> most unsatisfied checks: neutral greys of the house palette
B_TONE = 0.9
B_CONTOUR = "#9C9C9C"
B_LENS = dict(on=True, sx=0.45, sy=0.15)   # asinh compression scales in PC units (on=False: linear PC axes)
B_RELAY_SETTLE = 20                 # Relay drawn as a line until its first state with <= this many checks
B_ARROWS = {1: (0.08, 0.22), 3: (0.40, 0.62)}   # TEMPO-BP arrowheads: segment end iteration -> span fraction
B_MEM_TEXT = "#9A9A9A"              # Mem-BP grey darkened for 6-pt text
B_RELAY_TEXT = "#6290BC"            # Relay-BP-1 light blue (same hue as style.RELAY_LIGHT) darkened for 6-pt text
B_GOAL_MS = 9.0                     # ring around the valid correction (pt)
B_GOAL_TEXT = (-2.5, -21.5)         # "valid correction": offset (pt) of its upper-left corner from the goal
B_CLOUD_PAD = 3.0                   # gap (pt) between a cloud's rightmost iterate and its name


def b_traces():
    """Recorded iterates (PC1, PC2, unsatisfied checks) of the four decoders, exactly as exported."""
    rows = mc.read_csv("main_fig1_b_trajectories.csv")
    T = {}
    for n in B_NAMES:
        rs = [r for r in rows if r["decoder"] == n]
        T[n] = dict(it=np.array([int(r["iteration"]) for r in rs]),
                    x=np.array([float(r["pc1"]) for r in rs]), y=np.array([float(r["pc2"]) for r in rs]),
                    u=np.array([int(r["unsatisfied_checks"]) for r in rs]),
                    leg=np.array([int(r["leg"]) for r in rs]),
                    valid=np.array([int(r["converged"]) for r in rs]),
                    ok=np.array([int(r["logically_correct"]) for r in rs]))
        assert np.array_equal(T[n]["it"], np.arange(len(rs)))
    rel, mem, tp = T["Relay-BP-1"], T["Mem-BP"], T["TEMPO-BP"]
    restart = int(np.argmax(rel["leg"] > 0))
    assert np.allclose(rel["x"][:restart], mem["x"][:restart]) and np.allclose(rel["y"][:restart], mem["y"][:restart])
    assert np.array_equal(rel["u"][:restart], mem["u"][:restart])
    for n in ("TEMPO-BP", "Relay-BP-1"):
        assert T[n]["valid"][-1] == 1 and T[n]["ok"][-1] == 1 and T[n]["u"][-1] == 0 and (T[n]["u"][:-1] > 0).all()
    for n in ("BP", "Mem-BP"):
        assert T[n]["valid"][-1] == 0 and (T[n]["u"][B_LATE_FROM:] > 0).all()
    for n in B_NAMES:   # iteration 0 and the first step are common to all four decoders
        for k in (0, 1):
            assert np.isclose(T[n]["x"][k], tp["x"][k]) and np.isclose(T[n]["y"][k], tp["y"][k])
    return T, restart


def b_relief():
    d = np.load(DATA / "main_fig1_b_surface_zoom.npz")
    x, y, h = d["x"], d["y"], d["height"]
    m = np.isfinite(h)
    w = gaussian_filter(m.astype(float), B_SIGMA)
    hs = gaussian_filter(np.where(m, h, 0.0), B_SIGMA) / np.maximum(w, 1e-12)
    hs[w < 0.02] = np.nan
    assert np.nanmin(hs) >= np.nanmin(h) - 1e-9 and np.nanmax(hs) <= np.nanmax(h) + 1e-9   # stays an average
    alpha = np.clip((w - 0.15) / 0.6, 0, 1)
    return x, y, hs, alpha


class Lens:
    """Separable, monotone asinh compression of the PC plane centred on the valid correction (display only).
    Order along each PC is preserved; the end basin is magnified and the far approach compressed."""
    def __init__(self, cx, cy, on=True, sx=1.0, sy=1.0):
        self.cx, self.cy, self.on, self.sx, self.sy = cx, cy, on, sx, sy

    def x(self, v):
        return np.arcsinh((np.asarray(v) - self.cx) / self.sx) if self.on else np.asarray(v, float)

    def y(self, v):
        return np.arcsinh((np.asarray(v) - self.cy) / self.sy) if self.on else np.asarray(v, float)

    def ix(self, w):
        return self.cx + self.sx * np.sinh(w) if self.on else w

    def iy(self, w):
        return self.cy + self.sy * np.sinh(w) if self.on else w


def _in(x, y, xl, yl):
    return (xl[0] <= x) & (x <= xl[1]) & (yl[0] <= y) & (y <= yl[1])


def _mm_scale(ax):
    bb = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    xl, yl = ax.get_xlim(), ax.get_ylim()
    return (xl[1] - xl[0]) / (bb.width / MM), (yl[1] - yl[0]) / (bb.height / MM)


def _faded_path(ax, xs, ys, color, lw, fade_mm=5.0, z=4):
    """Straight display-space connectors between recorded iterates; pieces running out of the window fade."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    sx, sy = _mm_scale(ax)
    rgb = np.array(to_rgb(color))
    segs, cols = [], []
    for (x0, y0, x1, y1) in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]):
        t = np.linspace(0, 1, 301)
        px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        mx, my = (px[1:] + px[:-1]) / 2, (py[1:] + py[:-1]) / 2
        dmm = np.minimum.reduce([(mx - xl[0]) / sx, (xl[1] - mx) / sx, (my - yl[0]) / sy, (yl[1] - my) / sy])
        al = np.clip(dmm / fade_mm, 0, 1) ** 1.3
        for a in np.nonzero(dmm > 0)[0]:
            segs.append([(px[a], py[a]), (px[a + 1], py[a + 1])])
            cols.append((*rgb, al[a]))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=z, capstyle="butt"))


def _kde_tint(ax, x, y, color, levels=(0.5, 0.9), alphas=(0.08, 0.06), z=2, bw=0.6):
    """Kernel-density tint (highest-density regions holding the given fractions) of recorded iterates."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    nx, ny = (x - xl[0]) / (xl[1] - xl[0]), (y - yl[0]) / (yl[1] - yl[0])
    k = gaussian_kde(np.vstack([nx, ny]), bw_method=bw)
    g = np.linspace(0, 1, 300)
    gx, gy = np.meshgrid(g, g)
    dens = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    s = np.sort(dens.ravel())[::-1]
    cum = np.cumsum(s) / s.sum()
    X = xl[0] + gx * (xl[1] - xl[0]); Y = yl[0] + gy * (yl[1] - yl[0])
    for q, a in zip(levels, alphas):
        ax.contourf(X, Y, dens, levels=[s[np.searchsorted(cum, q)], dens.max() * 1.01], colors=[color], alpha=a,
                    zorder=z)


def _pt(ax, xy, dx_pt, dy_pt):
    """Data point offset by (dx, dy) points, back in data coordinates."""
    d = ax.transData.transform(xy) + np.array([dx_pt, dy_pt]) * ax.figure.dpi / 72
    return ax.transData.inverted().transform(d)


def panel_b(ax):
    """Relief, clouds, start, TEMPO-BP path and goal.  Relay-BP-1's line is drawn by b_relay_line once the label
    boxes are known (it is interrupted under labels instead of running through them)."""
    T, restart = b_traces()
    bp, mem, rel, tp = (T[n] for n in B_NAMES)
    L = Lens(tp["x"][-1], tp["y"][-1], **B_LENS)
    # PC2 window: the earlier display window, extended down just far enough to hold Relay's return state
    disp = json.loads((DATA / "main_fig1_b_display.json").read_text())
    yl0 = list(disp["zoom_ylim"])
    after = rel["y"][restart:]
    back = after[(after > -1.0) & (after < yl0[0])]
    if back.size:
        yl0[0] = float(back.min()) - 0.04 * (yl0[1] - yl0[0])
    xl = (float(L.x(B_XLIM[0])), float(L.x(B_XLIM[1])))
    yl = (float(L.y(yl0[0])), float(L.y(yl0[1])))
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_visible(False)

    # ---- relief: exported interpolation, display-smoothed, resampled onto the display grid; the iso-count lines
    # are baked into the same raster (anti-aliased by distance to the level), so they never cross labels as strokes
    gx, gy, hs, alpha = b_relief()
    wx = np.linspace(*xl, 1100); wy = np.linspace(*yl, 800)
    WX, WY = np.meshgrid(wx, wy)
    q = np.column_stack([L.iy(WY).ravel(), L.ix(WX).ravel()])
    H = RegularGridInterpolator((gy, gx), hs, bounds_error=False, fill_value=np.nan)(q).reshape(WX.shape)
    A = RegularGridInterpolator((gy, gx), alpha, bounds_error=False, fill_value=0.0)(q).reshape(WX.shape)
    A = np.where(np.isfinite(H), A, 0.0)
    sx, sy = _mm_scale(ax)
    dmm = np.minimum.reduce([(WX - xl[0]) / sx, (xl[1] - WX) / sx, (WY - yl[0]) / sy, (yl[1] - WY) / sy])
    A *= np.clip(dmm / 3.0, 0, 1) ** 1.5
    gb = np.minimum.reduce([(WX - L.x(gx[0])) / sx, (L.x(gx[-1]) - WX) / sx,
                            (WY - L.y(gy[0])) / sy, (L.y(gy[-1]) - WY) / sy])
    A *= np.clip(gb / 2.5, 0, 1) ** 1.5
    lo, hi = np.log(np.nanmin(hs)), np.log(np.nanmax(hs))
    Hf = np.where(np.isfinite(H), H, np.exp(lo))
    t = np.clip((np.log(Hf) - lo) / (hi - lo), 0, 1) ** B_TONE
    c0, c1 = np.array(to_rgb(B_RELIEF[0])), np.array(to_rgb(B_RELIEF[1]))
    rgb = c0 + (c1 - c0) * t[..., None]
    # iso-count lines: pixel distance to each level from the local gradient, 0.3 pt wide
    px_mm = np.ptp(wx) / sx / (len(wx) - 1)            # mm per raster pixel (x; y is within 10%)
    gyy, gxx = np.gradient(Hf)
    grad = np.hypot(gxx, gyy) + 1e-12
    lw_px = (0.3 / 72 * 25.4) / px_mm
    line = np.zeros_like(Hf)
    for lev in disp["label_levels"]:
        line = np.maximum(line, np.clip(1 - np.abs(Hf - lev) / grad / lw_px, 0, 1))
    line *= (A > 0.5) * 0.65
    lc = np.array(to_rgb(B_CONTOUR))
    rgb = rgb * (1 - line[..., None]) + lc * line[..., None]
    rgba = np.empty(H.shape + (4,))
    rgba[..., :3] = np.clip(rgb, 0, 1)
    rgba[..., 3] = np.clip(A, 0, 1)
    ax.imshow(rgba, origin="lower", extent=(*xl, *yl), aspect="auto", interpolation="bilinear", zorder=0)
    ax.set_xlim(*xl); ax.set_ylim(*yl)

    def Pp(n, s=slice(None)):
        return L.x(T[n]["x"][s]), L.y(T[n]["y"][s])

    rows = []

    def rec(n, its, role):
        for i in its:
            rows.append(dict(panel="b", decoder=n, iteration=int(T[n]["it"][i]), pc1=float(T[n]["x"][i]),
                             pc2=float(T[n]["y"][i]), display_x=float(L.x(T[n]["x"][i])),
                             display_y=float(L.y(T[n]["y"][i])), unsatisfied_checks=int(T[n]["u"][i]), role=role,
                             source="manuscript/figures/data/main_fig1_b_trajectories.csv"))

    # ---- trapped: BP and Mem-BP late iterates as clouds with a light density tint
    CLOUD = {"BP": (style.GREY_DARK, 0.45, 1.0), "Mem-BP": ("#9E9E9E", 0.6, 1.0)}
    late = slice(B_LATE_FROM, None)
    for n in ("Mem-BP", "BP"):
        c, a, sz = CLOUD[n]
        x, y = Pp(n, late)
        assert _in(x, y, xl, yl).all(), n
        _kde_tint(ax, x, y, c)
        ax.scatter(x, y, s=sz, c=c, alpha=a, lw=0, zorder=3)
        rec(n, range(B_LATE_FROM, len(T[n]["it"])), "late iterate (cloud)")

    # ---- common start (iteration 0 is the same state for all four decoders, as is the first step)
    sx0, sy0 = Pp("TEMPO-BP", slice(0, 1))
    ax.plot(sx0[0], sy0[0], marker="o", ms=4.2, mfc="white", mec=INK, mew=0.7, zorder=15)

    # ---- Relay-BP-1 after its restart: ring at its last warm-up state, dots once it is back among few checks
    rx, ry = Pp("Relay-BP-1", slice(restart - 1, None))
    ru = rel["u"][restart - 1:]
    settle = int(np.nonzero((np.arange(len(ru)) > 1) & (ru <= B_RELAY_SETTLE))[0][0])
    ins = _in(rx, ry, xl, yl)
    ins[0] = ins[-1] = False
    ax.scatter(rx[ins], ry[ins], s=1.6, c=style.RELAY_LIGHT, lw=0, zorder=5)
    ax.plot(rx[0], ry[0], marker="o", ms=3.6, mfc="white", mec=B_RELAY_TEXT, mew=0.6, zorder=9)
    ax.plot(rx[-1], ry[-1], marker="o", ms=2.8, mfc=style.RELAY_LIGHT, mec="white", mew=0.3, zorder=13)
    rec("Relay-BP-1", range(restart - 1, len(rel["it"])), "after restart (line until settled, then dots)")

    # ---- goal: the valid correction reached by TEMPO-BP, ringed so it stays distinct from the nearby clouds
    tx, ty = Pp("TEMPO-BP")
    assert _in(tx, ty, xl, yl).all()
    ax.plot(tx[-1], ty[-1], marker="o", ms=B_GOAL_MS, mfc="none", mec=INK, mew=0.6, zorder=13)   # open: hides nothing

    # ---- TEMPO-BP: accent path, dots at iterates, arrowhead, filled end marker
    halo = [pe.Stroke(linewidth=1.9, foreground="white", alpha=0.85), pe.Normal()]
    ax.plot(tx, ty, color=style.ACCENT, lw=1.0, zorder=10, solid_joinstyle="round", solid_capstyle="round",
            path_effects=halo)
    ax.scatter(tx[1:-1], ty[1:-1], s=3.0, c=style.ACCENT, edgecolors="white", linewidths=0.3, zorder=11)
    for k, (f0, f1) in B_ARROWS.items():      # direction cues on the shared first step and on the approach
        p0 = np.array([tx[k - 1], ty[k - 1]]); p1 = np.array([tx[k], ty[k]])
        ax.add_patch(FancyArrowPatch(p0 + f0 * (p1 - p0), p0 + f1 * (p1 - p0), arrowstyle="-|>",
                                     mutation_scale=7, lw=0, color=style.ACCENT, zorder=12, shrinkA=0, shrinkB=0))
    ax.plot(tx[-1], ty[-1], marker="o", ms=4.4, mfc=style.ACCENT, mec="white", mew=0.6, zorder=14)
    rec("TEMPO-BP", range(0, len(tp["it"])), "path (iterations 0 and 1 identical for all four decoders)")

    info = dict(L=L, xl=xl, yl=yl, P=Pp, rx=rx, ry=ry, tx=tx, ty=ty, T=T, restart=restart, settle=settle)
    info["texts"] = b_labels(ax, info)
    return info, rows


def _box_data(ax, artist, pad_pt):
    """Window extent of an artist, padded by pad_pt, in data coordinates."""
    r = ax.figure.canvas.get_renderer()
    bb = artist.get_window_extent(renderer=r).expanded(1, 1)
    p = pad_pt * ax.figure.dpi / 72
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(bb.x0 - p, bb.y0 - p), (bb.x1 + p, bb.y1 + p)])
    return x0, y0, x1, y1


def b_relay_line(ax, info, pad_pt=1.6, fade_mm=5.0):
    """Relay-BP-1 from the restart ring until it is back among few checks: straight display-space connectors
    between recorded iterates, faded where they run out of the window and interrupted under labels."""
    xs, ys = info["rx"][:info["settle"] + 1], info["ry"][:info["settle"] + 1]
    boxes = [_box_data(ax, t, pad_pt) for t in info["texts"]]
    xl, yl = ax.get_xlim(), ax.get_ylim()
    sx, sy = _mm_scale(ax)
    rgb = np.array(to_rgb(style.RELAY_LIGHT))
    segs, cols = [], []
    for (x0, y0, x1, y1) in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]):
        t = np.linspace(0, 1, 401)
        px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        mx, my = (px[1:] + px[:-1]) / 2, (py[1:] + py[:-1]) / 2
        dmm = np.minimum.reduce([(mx - xl[0]) / sx, (xl[1] - mx) / sx, (my - yl[0]) / sy, (yl[1] - my) / sy])
        al = np.clip(dmm / fade_mm, 0, 1) ** 1.3
        keep = dmm > 0
        for (bx0, by0, bx1, by1) in boxes:
            keep &= ~((bx0 <= mx) & (mx <= bx1) & (by0 <= my) & (my <= by1))
        # merge consecutive kept pieces with equal-ish alpha into short polylines (fewer PDF objects)
        idx = np.nonzero(keep)[0]
        for a in idx:
            segs.append([(px[a], py[a]), (px[a + 1], py[a + 1])])
            cols.append((*rgb, al[a]))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.7, zorder=5, capstyle="butt"))


def b_labels(ax, I):
    """Names only, each beside its own marks; one number (TEMPO-BP's iterations); the goal ring is named.
    The counts left unsatisfied, Relay-BP-1's restart and its iterations are given in the caption."""
    T, Pp, tx, ty, rx, ry = I["T"], I["P"], I["tx"], I["ty"], I["rx"], I["ry"]
    tp = T["TEMPO-BP"]
    bx, by = Pp("BP", slice(B_LATE_FROM, None)); mx, my = Pp("Mem-BP", slice(B_LATE_FROM, None))
    texts = []
    kw = dict(textcoords="offset points", fontsize=FS, linespacing=1.15, zorder=15, annotation_clip=False)
    # the two clouds: names just right of the clouds, each at the median height of its own iterates
    xr = max(bx.max(), mx.max())
    tr = ax.transData
    ys = {"Mem-BP": np.median(my), "BP": np.median(by)}
    ypt = np.array([tr.transform((xr, v))[1] for v in ys.values()]) * 72 / ax.figure.dpi
    dy = _spread(ypt, 9.0)
    texts.append(ax.annotate("Mem-BP", xy=(xr, ys["Mem-BP"]), xytext=(B_CLOUD_PAD, dy[0]), color=B_MEM_TEXT,
                             ha="left", va="center", **kw))
    texts.append(ax.annotate("BP", xy=(xr, ys["BP"]), xytext=(B_CLOUD_PAD, dy[1]), color=style.GREY_DARK,
                             ha="left", va="center", **kw))
    # start, shared by all four decoders
    texts.append(ax.annotate("start", xy=(tx[0], ty[0]), xytext=(4.5, 1.0), color=INK, ha="left", va="center",
                             **kw))
    # TEMPO-BP along its approach, with its one number: the recorded iterations to the valid correction
    texts.append(ax.annotate(f"TEMPO-BP\n{tp['it'][-1]} iterations", xy=(tx[3], ty[3]), xytext=(2, -4.5),
                             color=style.ACCENT, ha="left", va="top", **kw))
    # Relay-BP-1 beside its long return leg
    xl, yl = I["xl"], I["yl"]
    inside = [j for j in range(1, I["settle"]) if _in(rx[j], ry[j], xl, yl) and _in(rx[j + 1], ry[j + 1], xl, yl)]
    j = max(inside, key=lambda j: ry[j + 1])          # the leg rising to the highest return state, clear of TEMPO
    a, b = np.array([rx[j], ry[j]]), np.array([rx[j + 1], ry[j + 1]])
    m = a + 0.55 * (b - a)
    texts.append(ax.annotate("Relay-BP-1", xy=m, xytext=(-4, 0), color=B_RELAY_TEXT, ha="right", va="center", **kw))
    # goal: the ring around TEMPO-BP's valid correction, named below it on a short leader
    tpos = _pt(ax, (tx[-1], ty[-1]), B_GOAL_TEXT[0], B_GOAL_TEXT[1])
    texts.append(ax.annotate("valid correction", xy=(tx[-1], ty[-1]), xytext=tpos, textcoords="data", color=INK,
                             fontsize=FS, ha="left", va="top", zorder=15,
                             arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.8, relpos=(0.15, 1.0),
                                             shrinkB=B_GOAL_MS / 2 + 0.3)))
    return texts


# ============================================================================ panel c (data)
def pareto_rows():
    rows = list(csv.DictReader((DATA / "fig2_tradeoff.csv").open()))
    uni = sorted([r for r in rows if r["experiment"] == "uniform" and r["arm"].startswith("gamma_")],
                 key=lambda r: float(r["gamma"]))
    dis = [r for r in rows if r["experiment"] == "map" and r["arm"] != "tempo"]
    tempo = next(r for r in rows if r["experiment"] == "uniform" and r["arm"] == "tempo")
    return uni, dis, tempo


def panel_c(ax):
    uni, dis, tempo = pareto_rows()
    f = lambda rs, k: np.array([float(r[k]) for r in rs])
    x, y = f(dis, "iter_median"), f(dis, "failure_rate")
    ax.plot(x, y, ls="none", marker="o", ms=2.2, mfc=style.GREY_LIGHT, mec="none", zorder=1)
    x, y = f(uni, "iter_median"), f(uni, "failure_rate")
    lo, hi = f(uni, "ci_low"), f(uni, "ci_high")
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=style.GREY_DARK, lw=0.8, elinewidth=0.4, marker="o", ms=2.4,
                mec="white", mew=0.3, zorder=3)
    bp = next(r for r in uni if float(r["gamma"]) == 0.0)
    bx, by = float(bp["iter_median"]), float(bp["failure_rate"])
    ax.plot(bx, by, marker="o", ms=4.6, mfc="none", mec=INK, mew=0.5, zorder=4)
    ax.annotate("BP", xy=(bx, by), xytext=(bx * 1.7, by * 0.48), fontsize=style.TICK_PT, color=INK, ha="left",
                va="top", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.5, shrinkB=2.6))
    tx, ty = float(tempo["iter_median"]), float(tempo["failure_rate"])
    tl, th = float(tempo["ci_low"]), float(tempo["ci_high"])
    ax.errorbar(tx, ty, yerr=[[ty - tl], [th - ty]], color=style.ACCENT, marker="o", ms=mc.MS["TEMPO-BP"],
                mec="white", mew=mc.MEW_FILLED, elinewidth=0.6, zorder=6)
    ax.text(tx * 1.3, ty, "TEMPO-BP", color=style.ACCENT, fontsize=style.TICK_PT, va="center", ha="left")
    ax.text(260, 0.15, "fixed memory", color=style.GREY_DARK, fontsize=style.TICK_PT, ha="left", va="center")
    ax.text(19, 0.95, "disordered", color=mc.AUX, fontsize=style.TICK_PT, ha="left", va="center")
    ax.set(xscale="log", yscale="log", xlim=(10, 3500), ylim=(0.004, 1.3),
           xlabel="Median iterations to converge", ylabel="Logical failure rate")
    mc.decades(ax, "x"); mc.decades(ax)
    ax.set_xticks([10, 100, 1000]); ax.set_yticks([0.01, 0.1, 1])
    # export exactly what is drawn
    with (DATA / "main_fig1_c_pareto.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "experiment", "arm", "gamma", "init_gamma_min", "init_gamma_max", "shots", "cap",
                    "failures", "failure_rate", "cp95_low", "cp95_high", "median_iterations_converged", "source"])
        for series, rs in (("uniform fixed memory", uni), ("disordered fixed field", dis), ("TEMPO-BP", [tempo])):
            for r in rs:
                w.writerow([series, r["experiment"], r["arm"], r["gamma"], r["init_gamma_min"], r["init_gamma_max"],
                            r["n"], r["cap"], r["failures"], r["failure_rate"], r["ci_low"], r["ci_high"],
                            r["iter_median"], "manuscript/figures/data/fig2_tradeoff.csv"])
    return uni, dis, tempo


# ============================================================================ panel d (numbers)
def tile_numbers():
    acc = P.bb_accuracy()
    bp, tp = acc[("BB144", 0.004, "BP")], acc[("BB144", 0.004, "TEMPO-BP")]
    osd = acc[("BB144", 0.004, "BP+OSD+CS-10")]
    ens, rel = acc[("BB144", 0.004, "TEMPO ensemble")], acc[("BB144", 0.004, "Relay-BP-5")]
    gross = P.CODES["BB144"]
    # ensemble has no more failures than Relay-BP-5 at all ten BB points
    bb_pts = [(c, p) for (c, p, m) in acc if m == "TEMPO ensemble"]
    ens_ok = sum(acc[(c, p, "TEMPO ensemble")].failures <= acc[(c, p, "Relay-BP-5")].failures for c, p in bb_pts)
    t = P.timing("LP20")
    speed = t["Relay-BP-5"].mean_seconds / t["TEMPO-BP"].mean_seconds
    wins, total = 0, 0
    for code in P.TRANSFER_CODES:
        a = P.transfer_accuracy(code)
        for p in P.transfer_points(code):
            total += 1
            wins += a[(p, "TEMPO-BP")].failures < a[(p, "Relay-BP-5")].failures
    cap_ratio = P.RELAY5_CAP / gross.member_cap
    assert bp.shots == tp.shots == osd.shots          # same shots, so the ratio of failures is the ratio of failure rates
    nums = dict(
        fail_ratio_bp_tempo=bp.failures / tp.failures,
        fail_ratio_osd_tempo=osd.failures / tp.failures, osd_fail=osd.failures, osd_src=osd.source,
        bp_rate=bp.rate, bp_fail=bp.failures, bp_shots=bp.shots, bp_src=bp.source,
        tempo_rate=tp.rate, tempo_fail=tp.failures, tempo_shots=tp.shots, tempo_src=tp.source,
        ens_fail=ens.failures, ens_shots=ens.shots, ens_src=ens.source, relay_fail=rel.failures,
        relay_shots=rel.shots, relay_src=rel.source, member_cap=gross.member_cap, members=gross.members,
        relay_cap=P.RELAY5_CAP, cap_ratio=cap_ratio, cap_src=P.BUDGET_SOURCE,
        ens_no_more_points=ens_ok, ens_points=len(bb_pts),
        lp20_p=t["TEMPO-BP"].p, lp20_tempo_s=t["TEMPO-BP"].mean_seconds, lp20_relay_s=t["Relay-BP-5"].mean_seconds,
        lp20_shots=t["TEMPO-BP"].shots, lp20_ratio=speed, lp20_src=t["Relay-BP-5"].source + " ; " + t["TEMPO-BP"].source,
        transfer_wins=wins, transfer_points=total, transfer_codes=len(P.TRANSFER_CODES),
    )
    assert ens_ok == len(bb_pts) == 10 and wins == total == 12
    return nums



# ============================================================================ panel d (icons)
# One icon set: every icon sits on the same light disc; inside, 0.65-pt ink strokes with round ends and joins,
# white-filled shapes of matched optical size, and exactly one accent element (the hit, the short bar, the carried
# arrow).  Icons are symbols, not data: the two bars of "shallow" are not drawn to scale.
D_DISC = 8.4                  # disc diameter (mm)
D_DISC_FC = "#EFEFEF"         # disc fill (house light grey)
D_LW = 0.65                   # icon stroke (pt)
D_GAP = 2.2                   # disc to text (mm)
D_ROWS = (2, 2)               # empty baseline-grid lines between consecutive lockups


def _iline(cv, p, q, color=INK, lw=D_LW, z=6, ls="-"):
    cv.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=ls, solid_capstyle="round", dash_capstyle="butt",
            zorder=z)


def icon(cv, kind, cx, cy, d, lw=D_LW):
    """Icon on a light disc of diameter d centred at (cx, cy); unit coordinates u, v in disc diameters."""
    U = lambda u, v: (cx + u * d, cy + v * d)
    cv.add_patch(Circle((cx, cy), d / 2, facecolor=D_DISC_FC, edgecolor="none", zorder=4))
    if kind == "accurate":                      # bullseye with an accent hit
        cv.add_patch(Circle((cx, cy), 0.29 * d, facecolor="white", edgecolor=INK, lw=lw, zorder=6))
        cv.add_patch(Circle((cx, cy), 0.165 * d, facecolor="none", edgecolor=INK, lw=lw, zorder=6))
        cv.add_patch(Circle((cx, cy), 0.07 * d, facecolor=style.ACCENT, edgecolor="none", zorder=7))
    elif kind == "shallow":                     # a short accent bar beside a tall dashed bar (the deep cap)
        y0, y1, w = -0.185, 0.235, 0.17          # floor and cap heights (optically centred on the disc)
        xa, xb = -0.195, 0.025                  # left edges: tall dashed bar, short accent bar
        cv.add_patch(Rectangle(U(xa, y0), w * d, (y1 - y0) * d, facecolor="white", edgecolor="none", zorder=5))
        cv.plot([U(xa, y0)[0], U(xa, y1)[0], U(xa + w, y1)[0], U(xa + w, y0)[0]],
                [U(xa, y0)[1], U(xa, y1)[1], U(xa + w, y1)[1], U(xa + w, y0)[1]], color=INK, lw=lw * 0.9,
                ls=(0, (1.5, 0.95)), dash_capstyle="butt", solid_joinstyle="miter", zorder=6)
        cv.add_patch(Rectangle(U(xb, y0), w * d, 0.10 * d, facecolor=style.ACCENT, edgecolor="none", zorder=7))
        _iline(cv, U(-0.265, y0), U(0.265, y0))                                             # floor
    elif kind == "transferable":                # one code shape carried to another
        dy = 0.05
        a = 0.235
        cv.add_patch(Rectangle(U(-0.30, -0.20 + dy), a * d, a * d, facecolor="white", edgecolor=INK, lw=lw, zorder=6,
                               joinstyle="round"))
        hx, hy, hr = 0.175, -0.0825 + dy, 0.142
        cv.add_patch(Polygon([U(hx + hr * np.cos(t), hy + hr * np.sin(t)) for t in np.deg2rad(np.arange(30, 390, 60))],
                             closed=True, facecolor="white", edgecolor=INK, lw=lw, zorder=6, joinstyle="round"))
        cv.add_patch(FancyArrowPatch(U(-0.185, 0.085 + dy), U(0.17, 0.085 + dy), connectionstyle="arc3,rad=-0.62",
                                     arrowstyle="-|>", mutation_scale=4.0, lw=lw, color=style.ACCENT, shrinkA=0,
                                     shrinkB=0, zorder=7, capstyle="round", joinstyle="round"))


def d_lockups(N):
    """(word, numeral, phrase, second line) for the three lockups; every numeral is rendered from N (paperdata)."""
    return [
        ("accurate", f"{N['fail_ratio_osd_tempo']:.1f}×", "fewer failures", "than BP+OSD"),
        ("shallow", f"{N['cap_ratio']:.0f}×", "lower iteration cap", "than Relay-BP-5"),
        ("transferable", f"{N['transfer_codes']}", "code families", "beat Relay-BP-5, no retuning"),
    ]


def _baseline_mm(fig, text):
    """Baseline of a rendered (single-line) text artist, in canvas millimetres."""
    r = fig.canvas.get_renderer()
    desc = float(text._get_layout(r)[1][-1][1][2])
    return (text.get_window_extent(renderer=r).y0 + desc) / fig.dpi * 25.4


def panel_d(fig, cv, x0, y_cap_top, y_last_base, N):
    """Three lockups in a narrow column, every text line on one baseline grid: title word (7 pt), metric (accent
    numeral, grey phrase), reference (grey); D_ROWS empty grid lines between lockups.  The grid runs from the first
    title's cap height (= top of the c and e plots) to the last baseline (= baseline of their x-axis labels); each
    disc is centred on its text block (cap height to last baseline)."""
    items = d_lockups(N)
    r = fig.canvas.get_renderer()
    fp7 = matplotlib.font_manager.FontProperties(size=style.LABEL_PT)
    _, h7, d7 = r.get_text_width_height_descent("H", fp7, ismath=False)
    cap7 = (h7 - d7) / fig.dpi * 25.4                    # cap height of the 7-pt title
    n_lines = 3 * len(items) + sum(D_ROWS)              # grid lines from first to last baseline, inclusive
    span = y_cap_top - cap7 - y_last_base
    pitch = min(span / (n_lines - 1), 3.0)              # line pitch in mm: tight text, not stretched to fill
    tx = x0 + D_DISC + D_GAP
    base = y_cap_top - cap7 - (span - (n_lines - 1) * pitch) / 2   # centre the column vertically
    for k, (word, num, phrase, sub) in enumerate(items):
        y0, y1, y2 = base, base - pitch, base - 2 * pitch
        icon(cv, word, x0 + D_DISC / 2, (y0 + cap7 + y2) / 2, D_DISC)
        cv.text(tx, y0, word, fontsize=style.LABEL_PT, color=INK, ha="left", va="baseline")
        t = cv.text(tx, y1, num, fontsize=style.LABEL_PT, color=style.ACCENT, ha="left", va="baseline")
        w_mm = t.get_window_extent(renderer=r).width / fig.dpi / MM
        cv.text(tx + w_mm + 0.75, y1, phrase, fontsize=FS, color=mc.AUX, ha="left", va="baseline")
        cv.text(tx, y2, sub, fontsize=FS, color=mc.AUX, ha="left", va="baseline")
        base = y2 - (D_ROWS[k] + 1) * pitch if k < len(D_ROWS) else y2
    return items, pitch


# ============================================================================ panel e (accuracy-depth plane)
E_CODE, E_P = "BB144", 0.004
E_ORDER = ("TEMPO-static", "BP", "Mem-BP", "DMem-warm", "Relay-BP-5", "Relay-BP-1", "TEMPO-BP", "TEMPO ensemble")
E_GREY_TEXT = {"Mem-BP": "#A9A9A9", "DMem-warm": "#A9A9A9", "TEMPO-static": style.GREY_MID, "BP": style.GREY_DARK}

# FPGA iteration budget of one decoding window (Supplementary Note 5, section 5.1 and eq. si-tempo-time):
# the published fully parallel FPGA Relay-BP decoder takes 2 clock cycles of 12 ns per message-passing iteration
# (24 ns); TEMPO-BP adds c_hw = 2 controller cycles once every K = 4 iterations (gross code), so
# tau_TEMPO = tau_iter (1 + c_hw / (2 K)) = 30 ns.  At a syndrome period of 1 us a 12-round window spans 12 us.
FPGA_CLOCK_NS = 12.0          # Note 5: 12 ns clock of the reference implementation
FPGA_CYCLES_PER_ITER = 2      # Note 5: check update + variable update, one cycle each
FPGA_C_HW = 2                 # Note 5: nominal extra controller cycles
FPGA_K = 4                    # Note 5: controller update interval, gross code
SYNDROME_PERIOD_US = 1.0      # Note 5, section 5.2: 1 us syndrome period


def fpga_budget():
    tau_iter = FPGA_CLOCK_NS * FPGA_CYCLES_PER_ITER                    # 24 ns
    tau_tempo = tau_iter * (1 + FPGA_C_HW / (2 * FPGA_K))              # 30 ns
    rounds = P.CODES[E_CODE].rounds                                   # 12 rounds per window (gross code)
    span_ns = rounds * SYNDROME_PERIOD_US * 1000.0                     # 12 us
    return dict(tau_iter_ns=tau_iter, tau_tempo_ns=tau_tempo, window_rounds=rounds, window_span_ns=span_ns,
                iterations=span_ns / tau_tempo)


def e_cells():
    acc = P.bb_accuracy()
    cells = {m: acc[(E_CODE, E_P, m)] for m in E_ORDER + ("BP+OSD+CS-10",)}
    for m in E_ORDER:
        assert cells[m].mean_depth is not None and cells[m].p99_depth is not None, m
        assert cells[m].rounds == P.CODES[E_CODE].rounds
    return cells


def panel_e(ax):
    cells = e_cells()
    F = fpga_budget()
    rows = []
    for m in E_ORDER:
        c = cells[m]
        col, mk = style.METHODS[m][0], style.METHODS[m][1]
        y, x0, x1 = c.per_round, c.mean_depth, c.p99_depth
        hi = m in ("TEMPO-BP", "TEMPO ensemble")
        z = 8 if hi else 4
        ax.plot([x0, x1], [y, y], color=col, lw=0.9 if hi else 0.7, solid_capstyle="butt", zorder=z - 1)
        ax.plot([x1], [y], marker="|", ms=3.2, mew=0.7 if hi else 0.6, color=col, zorder=z)
        kw = mc.mstyle(m) if m in mc.MS else dict(marker=mk, markersize=3.4, color=col, markerfacecolor=col,
                                                   markeredgecolor="white", markeredgewidth=mc.MEW_FILLED)
        kw.update(linestyle="none", zorder=z + 1)
        if m == "TEMPO-static":     # open circle keeps it apart from TEMPO-BP in greyscale
            kw.update(markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.6)
        ax.plot([x0], [y], **kw)
        lo, hi_ = c.per_round_ci
        rows.append(dict(panel="e", decoder=m, code=E_CODE, p=E_P, rounds=c.rounds, shots=c.shots,
                         failures=c.failures, failure_rate_per_shot=c.rate, failure_rate_per_round=y,
                         per_round_cp95_low=lo, per_round_cp95_high=hi_, mean_iterations_drawn=x0,
                         p99_iterations_drawn=x1,
                         depth_definition=("per-shot max over members (ideal parallel depth)"
                                           if m == "TEMPO ensemble" else "iterations of the single path"),
                         source=c.source))
    osd = cells["BP+OSD+CS-10"]
    ax.axhline(osd.per_round, color=style.GREY_MID, lw=0.6, ls=(0, (3, 2)), zorder=2)
    rows.append(dict(panel="e", decoder="BP+OSD+CS-10", code=E_CODE, p=E_P, rounds=osd.rounds, shots=osd.shots,
                     failures=osd.failures, failure_rate_per_shot=osd.rate, failure_rate_per_round=osd.per_round,
                     per_round_cp95_low=osd.per_round_ci[0], per_round_cp95_high=osd.per_round_ci[1],
                     mean_iterations_drawn="", p99_iterations_drawn="",
                     depth_definition="reference line (iterations not comparable)", source=osd.source))
    # FPGA budget of one 12-round window: light guide line (drawn by e_fpga_line once the labels are placed)
    rows.append(dict(panel="e", decoder="FPGA window budget (estimate)", code=E_CODE, p=E_P,
                     rounds=F["window_rounds"], mean_iterations_drawn=F["iterations"],
                     depth_definition=(f"window span {F['window_rounds']} x {SYNDROME_PERIOD_US:g} us / "
                                       f"tau_TEMPO {F['tau_tempo_ns']:g} ns; tau_TEMPO = {F['tau_iter_ns']:g} ns x "
                                       f"(1 + {FPGA_C_HW}/(2 x {FPGA_K}))"),
                     source="manuscript/si/note5_hardware.tex, section 5.1, eq. (si-tempo-time); section 5.2"))
    ax.set(xscale="log", yscale="log", xlim=(40, 4e4), ylim=(1.15e-4, 2.5e-2))
    mc.decades(ax, "x"); mc.decades(ax)
    ax.set_xticks([100, 1000, 10000]); ax.set_yticks([1e-3, 1e-2])
    ax.set_xlabel("Decoding iterations")
    ax.set_ylabel("Logical failure rate per round")
    return cells, F, rows


E_KEY = dict(bar_mm=5.6, gap_mm=1.15, ms=2.8, color=mc.AUX)  # key on the tag line: mean -o----| 99th percentile


def e_key(fig, cv, ax):
    """Key on the tag line of e, right-aligned with the plot's right edge, baseline-aligned with the tag:
    'mean', an open-ended sample bar (marker = mean, end tick = 99th percentile), '99th percentile'.
    Drawn in canvas millimetres, so it scales with the figure, not with the axes data."""
    r = fig.canvas.get_renderer()
    bb = ax.get_window_extent(renderer=r)
    x_right = bb.x1 / fig.dpi * 25.4
    tag = ax.texts[-1]                                    # the context tag, just drawn by mc.title
    desc = float(tag._get_layout(r)[1][-1][1][2])         # descent of the tag's (single) line, pixels
    base = (tag.get_window_extent(renderer=r).y0 + desc) / fig.dpi * 25.4      # the tag's baseline (mm)
    fp6 = matplotlib.font_manager.FontProperties(size=FS)
    _, hx, dx = r.get_text_width_height_descent("x", fp6, ismath=False)
    xh = (hx - dx) / fig.dpi * 25.4                       # x-height of the 6-pt key text
    k = E_KEY
    t_end = cv.text(x_right, base, "99th percentile", fontsize=FS, color=k["color"], ha="right", va="baseline")
    w_end = t_end.get_window_extent(renderer=r).width / fig.dpi * 25.4
    x1 = x_right - w_end - k["gap_mm"]                    # end tick
    x0 = x1 - k["bar_mm"]                                 # mean marker
    yc = base + xh / 2
    cv.plot([x0, x1], [yc, yc], color=k["color"], lw=0.7, solid_capstyle="butt", zorder=5)
    cv.plot([x1], [yc], marker="|", ms=3.2, mew=0.6, color=k["color"], zorder=6)
    cv.plot([x0], [yc], marker="o", ms=k["ms"], color=k["color"], mec="white", mew=mc.MEW_FILLED, zorder=6)
    cv.text(x0 - k["gap_mm"] - 0.2, base, "mean", fontsize=FS, color=k["color"], ha="right", va="baseline")


def _spread(y_pt, gap):
    """Smallest symmetric shifts that keep sorted label centres at least ``gap`` points apart."""
    y = np.array(y_pt, float)
    order = np.argsort(y)
    ys = y[order].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(ys)):
            d = ys[i] - ys[i - 1]
            if d < gap - 1e-6:
                ys[i - 1] -= (gap - d) / 2; ys[i] += (gap - d) / 2; moved = True
        if not moved:
            break
    out = np.empty_like(ys); out[order] = ys
    return out - y


def label_e(ax, cells, F):
    tr = ax.transData
    # fixed-memory group: all bars end at the same 99th percentile; labels stacked with 6.4-pt spacing
    grp = ("TEMPO-static", "BP", "Mem-BP", "DMem-warm")
    ypt = [tr.transform((cells[m].p99_depth, cells[m].per_round))[1] * 72 / ax.figure.dpi for m in grp]
    dy = _spread(ypt, 6.6)
    for m, d in zip(grp, dy):
        c = cells[m]
        ax.annotate(m, xy=(c.p99_depth, c.per_round), xytext=(3.0, d), textcoords="offset points", fontsize=FS,
                    color=E_GREY_TEXT[m], ha="left", va="center")
    for m, (dx, dy_, ha, xy) in {
        "Relay-BP-5": (3.0, -0.6, "left", "p99"),
        "Relay-BP-1": (3.0, 0.8, "left", "p99"),
        "TEMPO-BP": (-2.0, 3.2, "left", "mean"),
        "TEMPO ensemble": (-2.0, -3.4, "left", "mean"),
    }.items():
        c = cells[m]
        x = c.p99_depth if xy == "p99" else c.mean_depth
        ax.annotate(m, xy=(x, c.per_round), xytext=(dx, dy_), textcoords="offset points", fontsize=FS,
                    color=style.METHODS[m][0], ha=ha,
                    va="center" if abs(dy_) < 1 else ("bottom" if dy_ > 0 else "top"))
    osd = cells["BP+OSD+CS-10"]
    ax.annotate("BP+OSD+CS-10", xy=(1, osd.per_round), xycoords=("axes fraction", "data"), xytext=(0, 1.2),
                textcoords="offset points", fontsize=FS, color=mc.AUX, ha="right", va="bottom")
    texts = [t for t in ax.texts]
    texts.append(ax.annotate(f"FPGA, {F['window_rounds']}-round\nwindow (est.)", xy=(F["iterations"], 1),
                             xycoords=("data", "axes fraction"), xytext=(-2.0, -1.0), textcoords="offset points",
                             fontsize=FS, color=mc.AUX, ha="right", va="top", linespacing=1.15))
    return texts


def e_fpga_line(ax, F, texts, pad_pt=1.6):
    """Vertical guide at the FPGA iteration budget, interrupted where it would run through a label."""
    from matplotlib.transforms import blended_transform_factory
    r = ax.figure.canvas.get_renderer()
    xd = ax.transData.transform((F["iterations"], 1))[0]
    to_ax = ax.transAxes.inverted()
    gaps = []
    p = pad_pt * ax.figure.dpi / 72
    for t in texts:
        bb = t.get_window_extent(renderer=r)
        if bb.x0 - p <= xd <= bb.x1 + p:
            gaps.append((to_ax.transform((0, bb.y0 - p))[1], to_ax.transform((0, bb.y1 + p))[1]))
    edges, y = [], 0.0
    for g0, g1 in sorted(gaps):
        if g0 > y:
            edges.append((y, g0))
        y = max(y, g1)
    if y < 1:
        edges.append((y, 1.0))
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for y0, y1 in edges:
        ax.plot([F["iterations"]] * 2, [y0, y1], transform=tr, color=mc.GUIDE, lw=mc.GUIDE_LW, zorder=1,
                solid_capstyle="butt")


# ============================================================================ build
# Layout (mm): top row a (schematic, left two thirds) | b (landscape); bottom row c | d (icon column) | e, so the
# panel letters read in order. c and e share one plot-area row; d's column spans the same height.
B_RECT = (120.5, 52.5, 61.5, 41.5)
ROW_BOT, ROW_H = 10.0, 37.0
C_RECT = (15.0, ROW_BOT, 42.0, ROW_H)
D_X0 = 63.0
E_RECT = (108.0, ROW_BOT, 62.0, ROW_H)
LX = 6.5                               # right edge of the left-column panel letters (= Figs 2-5)


def build(stem=str(FIG / "main_fig1")):
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    cv = fig.add_axes([0, 0, 1, 1], zorder=-1)
    cv.set_xlim(0, FW); cv.set_ylim(0, FH); cv.axis("off")
    TOP = FH - 1.5

    # a: top-left (unchanged schematic)
    panel_a(cv, 13.5, TOP - 0.6)
    letter(cv, LX, TOP, "a")

    # b: top-right, projection landscape
    axb = mc.axes_mm(fig, FH, *B_RECT)
    binfo, brows = panel_b(axb)
    mc.title(axb, "gross, $p$ = 0.4%, one shot")
    mc.letter(axb, "b", dx=-6)

    # c: bottom-left (unchanged content)
    axc = mc.axes_mm(fig, FH, *C_RECT)
    panel_c(axc)
    mc.letter(axc, "c", dx=-24)
    mc.title(axc, "gross, $p$ = 0.4%")

    # e: bottom-right, accuracy-depth plane with the FPGA window budget
    axe = mc.axes_mm(fig, FH, *E_RECT)
    axe.patch.set_visible(False)          # direct labels run past the right spine; no fill to clip them
    cells, F, erows = panel_e(axe)
    etexts = label_e(axe, cells, F)
    mc.letter(axe, "e", dx=-24)
    mc.title(axe, "gross, $p$ = 0.4%")
    e_key(fig, cv, axe)

    fig.canvas.draw()                     # label boxes are final: draw the lines that are interrupted under them
    # d: narrow lockup column between c and e, on a baseline grid from the top of the c/e plots to the baseline of
    # their x-axis labels (known only after the draw above)
    N = tile_numbers()
    items, d_pitch = panel_d(fig, cv, D_X0, ROW_BOT + ROW_H, _baseline_mm(fig, axc.xaxis.label), N)
    assert abs(_baseline_mm(fig, axc.xaxis.label) - _baseline_mm(fig, axe.xaxis.label)) < 0.01
    mc.letter(axc, "d", x=(D_X0 - C_RECT[0]) / C_RECT[2], dx=-1.0)
    b_relay_line(axb, binfo)
    e_fpga_line(axe, F, etexts)
    fig.canvas.draw()
    sys.path.insert(0, str(mc.SKILL))
    import audit_panel_alignment as apa
    manifest = apa.matplotlib_layout_manifest(
        fig, axes=[axb, axc, axe], panel_ids=["b", "c", "e"], row_groups=[dict(id="bottom-row", panels=["c", "e"])],
        exemptions=[dict(panels=["b"], checks=["row", "column"],
                         reason="b is a projection landscape beside the canvas schematic a; d is a canvas drawing")])
    report = apa.audit_layout_manifest(manifest)
    apa.write_json_report(report, FIG / "qa/s4/main_fig1_alignment.json")
    assert report["summary"]["fail"] == 0 and report["summary"].get("warn", 0) == 0, report["summary"]
    audit = mc.save(fig, Path(stem).name, qa_round=os.environ.get("S4_QA_ROUND"))
    print("collision audit:", audit)
    export(N, items, brows, erows, F)


def export(N, items, brows, erows, F):
    mc.write_csv("main_fig1_b_projection.csv", brows)
    mc.write_csv("main_fig1_e_accuracy_depth.csv", erows)
    with (DATA / "main_fig1_d_numbers.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value", "source"])
        src = {"bp": N["bp_src"], "tempo": N["tempo_src"], "ens": N["ens_src"], "relay": N["relay_src"],
               "member_cap": "paperdata.CODES['BB144'].member_cap", "relay_cap": N["cap_src"],
               "cap_ratio": "derived: relay_cap / member_cap", "members": "paperdata.CODES['BB144'].members",
               "lp20": N["lp20_src"], "transfer": "paperdata.transfer_accuracy(code), TEMPO-BP vs Relay-BP-5 failures",
               "fail_ratio_bp_tempo": "derived: bp_fail / tempo_fail (same shots)",
               "fail_ratio_osd_tempo": "derived: osd_fail / tempo_fail (same shots)",
               "ens_no_more": "paperdata.bb_accuracy(), ensemble <= Relay-BP-5 failures at every BB point"}
        for k, v in N.items():
            if k.endswith("_src"):
                continue
            s = next((src[p] for p in sorted(src, key=len, reverse=True) if k.startswith(p)), "paperdata.py")
            if k.startswith("ens_no_more") or k == "ens_points":
                s = src["ens_no_more"]
            w.writerow([k, v, s])
        for word, num, phrase, sub in items:
            w.writerow(["icon_text", f"{word} | {num} {phrase} | {sub}", "rendered from the values above"])


if __name__ == "__main__":
    build()
