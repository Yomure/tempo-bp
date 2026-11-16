#!/usr/bin/env python3
"""PREVIEW ONLY: Fig. 1b redrawn as a projection 'landscape' (one recorded gross-code shot, p = 0.4%).

Reads (never writes) the frozen exports
    manuscript/figures/data/main_fig1_b_trajectories.csv   recorded iterates projected on PC1/PC2
    manuscript/figures/data/main_fig1_b_surface_zoom.npz    interpolated unsatisfied-check counts on the PC plane
    manuscript/figures/data/main_fig1_b_display.json        earlier display window (used for the y range)
and writes only
    manuscript/figures/preview/fig1b_projection.{png,pdf}            standalone panel, 60 mm x 55 mm
    manuscript/figures/preview/main_fig1_with_projection.{png,pdf}   current Fig. 1 with b replaced

Honesty rules kept here:
* every dot / vertex drawn is a recorded iterate (no resampling, no smoothing of paths);
* BP and Mem-BP are drawn as their recorded iterates from iteration LATE_FROM on (both are inside the end basin
  from then on) plus a kernel-density tint of exactly those points; earlier iterates are omitted, not moved;
* the grey relief is the exported interpolation of recorded counts, smoothed only for display (NaN-aware
  Gaussian); outside the interpolation hull it fades to paper instead of being extrapolated;
* the PC plane is shown through a separable, monotone asinh lens centred on the valid correction (Lens; set
  lens_on=False for linear PCs): order along each PC is kept, the end basin is magnified, the far approach
  compressed; PC axes carry no ticks, so the caption must say the axes are compressed;
* iteration 0 and the first step 0 -> 1 are identical for all four decoders (asserted) and drawn once, neutral;
* Relay-BP-1's warm-up leg equals Mem-BP state for state (asserted) and is drawn once, as Mem-BP; Relay is drawn
  from its last warm-up state (ring = restart) and its 460-check excursion leaves the window and fades.
No decoder is run.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import mainfig_common as mc  # noqa: E402

style.apply()
MM = style.MM
DATA = mc.DATA
OUT = mc.FIGURES / "preview"

NAMES = ("BP", "Mem-BP", "Relay-BP-1", "TEMPO-BP")
LATE_FROM = 10                     # BP / Mem-BP iterates drawn from this iteration on (both settled by then)
XLIM = (-1.75, 1.25)               # PC1 window: all drawn TEMPO and late BP / Mem-BP iterates inside (asserted)
DISPLAY_SIGMA = 3.0                # extra display smoothing of the relief, grid pixels
RELIEF_LO, RELIEF_HI = "#F1F0EC", "#B9B8B4"   # fewest -> most unsatisfied checks (lightest is not paper)
TONE_GAMMA = 0.9
CONTOURS = (20, 40, 80, 160)       # hairline iso-count levels (unsatisfied checks)
CONTOUR_C = "#9C9B97"
LENS_SX, LENS_SY = 0.45, 0.15      # asinh lens scales in PC1 / PC2 units (display only; Lens(on=False) = linear)
RELAY_SETTLE = 20                  # Relay drawn as a line until its first state with <= this many checks
ARROW_SEG = 3                      # TEMPO-BP arrowhead on the segment ending at this iteration
INK = "#222222"


# ---------------------------------------------------------------------------------------------- data
def traces():
    rows = mc.read_csv("main_fig1_b_trajectories.csv")
    T = {}
    for n in NAMES:
        rs = [r for r in rows if r["decoder"] == n]
        T[n] = dict(it=np.array([int(r["iteration"]) for r in rs]),
                    x=np.array([float(r["pc1"]) for r in rs]), y=np.array([float(r["pc2"]) for r in rs]),
                    u=np.array([int(r["unsatisfied_checks"]) for r in rs]),
                    leg=np.array([int(r["leg"]) for r in rs]),
                    valid=np.array([int(r["converged"]) for r in rs]),
                    ok=np.array([int(r["logically_correct"]) for r in rs]))
        assert np.array_equal(T[n]["it"], np.arange(len(rs)))
    rel, mem = T["Relay-BP-1"], T["Mem-BP"]
    restart = int(np.argmax(rel["leg"] > 0))
    assert np.allclose(rel["x"][:restart], mem["x"][:restart]) and np.allclose(rel["y"][:restart], mem["y"][:restart])
    for n in ("TEMPO-BP", "Relay-BP-1"):
        assert T[n]["valid"][-1] == 1 and T[n]["ok"][-1] == 1 and T[n]["u"][-1] == 0
    for n in ("BP", "Mem-BP"):
        assert T[n]["valid"][-1] == 0
    return T, restart


def relief():
    d = np.load(DATA / "main_fig1_b_surface_zoom.npz")
    x, y, h = d["x"], d["y"], d["height"]
    m = np.isfinite(h)
    w = gaussian_filter(m.astype(float), DISPLAY_SIGMA)
    hs = gaussian_filter(np.where(m, h, 0.0), DISPLAY_SIGMA) / np.maximum(w, 1e-12)
    hs[w < 0.02] = np.nan
    assert np.nanmin(hs) >= np.nanmin(h) - 1e-9 and np.nanmax(hs) <= np.nanmax(h) + 1e-9   # stays an average
    alpha = np.clip((w - 0.15) / 0.6, 0, 1)                 # fade to paper at the edge of the interpolation hull
    return x, y, hs, alpha


# ---------------------------------------------------------------------------------------------- drawing
class Lens:
    """Separable, monotone asinh compression of the PC plane centred on the valid correction (display only).
    Order along each PC is preserved; the end basin is magnified and the far approach compressed."""
    def __init__(self, cx, cy, on=True):
        self.cx, self.cy, self.on = cx, cy, on

    def x(self, v):
        return np.arcsinh((np.asarray(v) - self.cx) / LENS_SX) if self.on else np.asarray(v, float)

    def y(self, v):
        return np.arcsinh((np.asarray(v) - self.cy) / LENS_SY) if self.on else np.asarray(v, float)

    def ix(self, w):
        return self.cx + LENS_SX * np.sinh(w) if self.on else w

    def iy(self, w):
        return self.cy + LENS_SY * np.sinh(w) if self.on else w


def _in(x, y, xl, yl):
    return (xl[0] <= x) & (x <= xl[1]) & (yl[0] <= y) & (y <= yl[1])


def _mm_scale(ax):
    bb = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    xl, yl = ax.get_xlim(), ax.get_ylim()
    return (xl[1] - xl[0]) / (bb.width / MM), (yl[1] - yl[0]) / (bb.height / MM)


def faded_path(ax, xs, ys, color, lw, fade_mm=5.0, z=4, dashes=None):
    """Straight display-space connectors between recorded iterates; pieces that run out of the window fade
    towards its edge. xs, ys are display (lens) coordinates."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    sx, sy = _mm_scale(ax)
    rgb = np.array(to_rgb(color))
    segs, cols = [], []
    for (x0, y0, x1, y1) in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]):
        n = 300
        t = np.linspace(0, 1, n + 1)
        px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        mx, my = (px[1:] + px[:-1]) / 2, (py[1:] + py[:-1]) / 2
        dmm = np.minimum.reduce([(mx - xl[0]) / sx, (xl[1] - mx) / sx, (my - yl[0]) / sy, (yl[1] - my) / sy])
        al = np.clip(dmm / fade_mm, 0, 1) ** 1.3
        for a in np.nonzero(dmm > 0)[0]:
            segs.append([(px[a], py[a]), (px[a + 1], py[a + 1])])
            cols.append((*rgb, al[a]))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=z, capstyle="butt"))


def kde_tint(ax, x, y, color, levels=(0.3, 0.55, 0.8, 0.95), alphas=(0.05, 0.05, 0.05, 0.04), z=2, bw=0.6):
    """Kernel-density tint (nested highest-density regions holding the given fractions of the points) of recorded iterates,
    in display coordinates."""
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
        t = s[np.searchsorted(cum, q)]
        ax.contourf(X, Y, dens, levels=[t, dens.max() * 1.01], colors=[color], alpha=a, zorder=z)


def draw(ax, T, restart, labels=True, cue=True, lens_on=True):
    bp, mem, rel, tp = (T[n] for n in NAMES)
    L = Lens(tp["x"][-1], tp["y"][-1], on=lens_on)
    # PC2 window: the earlier display window, extended down just far enough to hold Relay's return state
    yl0 = list(json.loads((DATA / "main_fig1_b_display.json").read_text())["zoom_ylim"])
    after = rel["y"][restart:]
    back = after[(after > -1.0) & (after < yl0[0])]            # returning states just below the old window
    if back.size:
        yl0[0] = float(back.min()) - 0.04 * (yl0[1] - yl0[0])
    xl = (float(L.x(XLIM[0])), float(L.x(XLIM[1])))
    yl = (float(L.y(yl0[0])), float(L.y(yl0[1])))
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # ---- relief: exported interpolation, display-smoothed, resampled onto the lens grid
    gx, gy, hs, alpha = relief()
    from scipy.interpolate import RegularGridInterpolator
    wx = np.linspace(*xl, 500); wy = np.linspace(*yl, 460)
    WX, WY = np.meshgrid(wx, wy)
    q = np.column_stack([L.iy(WY).ravel(), L.ix(WX).ravel()])
    H = RegularGridInterpolator((gy, gx), hs, bounds_error=False, fill_value=np.nan)(q).reshape(WX.shape)
    A = RegularGridInterpolator((gy, gx), alpha, bounds_error=False, fill_value=0.0)(q).reshape(WX.shape)
    A = np.where(np.isfinite(H), A, 0.0)
    sx, sy = _mm_scale(ax)                                     # soft vignette at the window edge (3 mm)
    dmm = np.minimum.reduce([(WX - xl[0]) / sx, (xl[1] - WX) / sx, (WY - yl[0]) / sy, (yl[1] - WY) / sy])
    A *= np.clip(dmm / 3.0, 0, 1) ** 1.5
    gb = np.minimum.reduce([(WX - L.x(gx[0])) / sx, (L.x(gx[-1]) - WX) / sx,     # and at the edge of the grid
                            (WY - L.y(gy[0])) / sy, (L.y(gy[-1]) - WY) / sy])
    A *= np.clip(gb / 2.5, 0, 1) ** 1.5
    lo, hi = np.log(np.nanmin(hs)), np.log(np.nanmax(hs))
    t = np.clip((np.log(np.where(np.isfinite(H), H, np.exp(lo))) - lo) / (hi - lo), 0, 1) ** TONE_GAMMA
    c0, c1 = np.array(to_rgb(RELIEF_LO)), np.array(to_rgb(RELIEF_HI))
    rgba = np.empty(H.shape + (4,))
    rgba[..., :3] = c0 + (c1 - c0) * t[..., None]
    rgba[..., 3] = A
    ax.imshow(rgba, origin="lower", extent=(*xl, *yl), aspect="auto", interpolation="bilinear", zorder=0)
    cs = ax.contour(WX, WY, np.where(A > 0.6, H, np.nan), levels=CONTOURS, colors=[CONTOUR_C],
                    linewidths=0.25, alpha=0.7, zorder=1)
    ax.set_xlim(*xl); ax.set_ylim(*yl)

    def P(n, s=slice(None)):
        return L.x(T[n]["x"][s]), L.y(T[n]["y"][s])

    # ---- trapped: BP and Mem-BP late iterates as a cloud with a density tint
    CLOUD = {"BP": ("#4D4D4D", 0.40, 1.1), "Mem-BP": ("#A3A3A3", 0.55, 1.1)}
    late = slice(LATE_FROM, None)
    for n in ("Mem-BP", "BP"):
        c, a, sz = CLOUD[n]
        x, y = P(n, late)
        assert _in(x, y, xl, yl).all(), n
        kde_tint(ax, x, y, c)
        ax.scatter(x, y, s=sz, c=c, alpha=a, lw=0, zorder=3)

    # ---- shared start (iteration 0 is the same state for every decoder)
    for n in NAMES:
        assert np.isclose(T[n]["x"][0], tp["x"][0]) and np.isclose(T[n]["y"][0], tp["y"][0])
    # the first step (iteration 0 -> 1) is also common to all four decoders: drawn once, neutral
    for n in NAMES:
        assert np.isclose(T[n]["x"][1], tp["x"][1]) and np.isclose(T[n]["y"][1], tp["y"][1])
    sx0, sy0 = P("TEMPO-BP", slice(0, 2))
    ax.plot(sx0, sy0, color=INK, lw=0.45, ls=(0, (2.0, 1.4)), zorder=9)
    ax.plot(sx0[0], sy0[0], marker="o", ms=3.0, mfc="white", mec=INK, mew=0.5, zorder=12)

    # ---- Relay-BP-1: from its last warm-up state; ring marks the restart, excursion fades out of frame
    # path (line) from the restart until Relay is back among the low-count states (first state with at most
    # RELAY_SETTLE unsatisfied checks); from there on its wandering iterates are dots, like the clouds
    rx, ry = P("Relay-BP-1", slice(restart - 1, None))
    ru = rel["u"][restart - 1:]
    back = int(np.nonzero((np.arange(len(ru)) > 1) & (ru <= RELAY_SETTLE))[0][0])
    faded_path(ax, rx[:back + 1], ry[:back + 1], style.RELAY_LIGHT, 0.6, z=5)
    ins = _in(rx, ry, xl, yl)
    ins[0] = ins[-1] = False
    ax.scatter(rx[ins], ry[ins], s=1.6, c=style.RELAY_LIGHT, lw=0, zorder=5)
    ax.plot(rx[0], ry[0], marker="o", ms=4.0, mfc="white", mec=style.RELAY, mew=0.55, zorder=9)
    ax.plot(rx[-1], ry[-1], marker="o", ms=2.8, mfc=style.RELAY_LIGHT, mec="white", mew=0.3, zorder=9)

    # ---- TEMPO-BP: accent path, dots at iterates, arrowhead, filled end marker
    tx, ty = P("TEMPO-BP")
    assert _in(tx, ty, xl, yl).all()
    halo = [pe.Stroke(linewidth=1.7, foreground="white", alpha=0.8), pe.Normal()]
    ax.plot(tx[1:], ty[1:], color=style.ACCENT, lw=0.9, zorder=10, solid_joinstyle="round", solid_capstyle="round",
            path_effects=halo)
    ax.scatter(tx[1:-1], ty[1:-1], s=3.2, c=style.ACCENT, edgecolors="white", linewidths=0.3, zorder=11)
    k = ARROW_SEG
    p0 = np.array([tx[k - 1], ty[k - 1]]); p1 = np.array([tx[k], ty[k]])
    ax.add_patch(FancyArrowPatch(p0 + 0.42 * (p1 - p0), p0 + 0.62 * (p1 - p0), arrowstyle="-|>",
                                 mutation_scale=7, lw=0, color=style.ACCENT, zorder=12, shrinkA=0, shrinkB=0))
    ax.plot(tx[-1], ty[-1], marker="o", ms=4.6, mfc=style.ACCENT, mec="white", mew=0.6, zorder=13)

    info = dict(L=L, xl=xl, yl=yl, P=P, rx=rx, ry=ry, tx=tx, ty=ty)
    if labels:
        place_labels(ax, T, info)
    if cue:
        place_cue(ax)
    return info


def place_labels(ax, T, I):
    fs = style.TICK_PT
    P = I["P"]
    bx, by = P("BP", slice(LATE_FROM, None)); mx, my = P("Mem-BP", slice(LATE_FROM, None))
    ax.annotate("BP", xy=(bx.max(), np.median(by)), xytext=(3, -1), textcoords="offset points",
                color=style.GREY_DARK, fontsize=fs, ha="left", va="center", zorder=14)
    ax.annotate("Mem-BP", xy=(mx.max(), np.median(my)), xytext=(3, 1), textcoords="offset points",
                color="#8A8A8A", fontsize=fs, ha="left", va="center", zorder=14)
    tx, ty = I["tx"], I["ty"]
    ax.annotate("TEMPO-BP", xy=(tx[3], ty[3]), xytext=(3, -4), textcoords="offset points",
                color=style.ACCENT, fontsize=fs, ha="left", va="top", zorder=14)
    # Relay label: horizontal, just left of the highest vertex of its returning line inside the window
    rx, ry = I["rx"], I["ry"]
    xl, yl = I["xl"], I["yl"]
    ru = T["Relay-BP-1"]["u"][-len(rx):]
    back = int(np.nonzero((np.arange(len(ru)) > 1) & (ru <= RELAY_SETTLE))[0][0])
    seg = np.arange(1, back + 1)
    seg = seg[_in(rx[seg], ry[seg], xl, yl)]
    j = seg[np.argmax(ry[seg])]
    ax.annotate("Relay-BP-1", xy=(rx[j], ry[j]), xytext=(-3, 1.5), textcoords="offset points",
                color=style.RELAY, fontsize=fs, ha="right", va="bottom", zorder=14)
    # below the clouds, its leader dropping almost vertically from the end marker
    tpos = ax.transData.inverted().transform(ax.transData.transform((tx[-1], by.min())) + np.array([0.0, -9.0])
                                             * ax.figure.dpi / 72)
    ax.annotate("valid correction", xy=(tx[-1], ty[-1]), xytext=(tpos[0] - 0.02 * np.ptp(ax.get_xlim()), tpos[1]),
                textcoords="data", color=INK, fontsize=fs, ha="left", va="top", zorder=14,
                arrowprops=dict(arrowstyle="-", lw=0.35, color=INK, shrinkA=0.5, shrinkB=2.6))


def place_cue(ax):
    axc = ax.inset_axes([0.035, 0.935, 0.10, 0.03])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("relief", [RELIEF_LO, RELIEF_HI])
    axc.imshow(np.linspace(1, 0, 64)[None, :] ** TONE_GAMMA, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    axc.set_axis_off()
    ax.text(0.155, 0.95, "fewer checks", transform=ax.transAxes, fontsize=5.5, color=mc.AUX, ha="left",
            va="center")


# ---------------------------------------------------------------------------------------------- outputs
def standalone(T, restart):
    W, H = 60.0, 55.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([1.0 / W, 1.0 / H, (W - 2.0) / W, (H - 2.0) / H])
    draw(ax, T, restart)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1b_projection.pdf")
    fig.savefig(OUT / "fig1b_projection.png", dpi=300)
    plt.close(fig)


def in_place(T, restart):
    """Current Fig. 1 with panel b swapped, built from main_fig1's own panel functions (nothing of it is saved)."""
    import main_fig1 as m1
    tmp = Path(tempfile.mkdtemp())
    (tmp / "fig2_tradeoff.csv").symlink_to(m1.DATA / "fig2_tradeoff.csv")
    m1.DATA = tmp                                  # panel_c re-exports its csv: send that copy to a temp dir
    fig = plt.figure(figsize=(m1.FW * MM, m1.FH * MM))
    cv = fig.add_axes([0, 0, 1, 1], zorder=-1)
    cv.set_xlim(0, m1.FW); cv.set_ylim(0, m1.FH); cv.axis("off")
    TOP = m1.FH - 1.5
    m1.panel_a(cv, 13.5, TOP - 0.6)
    m1.letter(cv, 6.5, TOP, "a")
    # b: plot area spans the old b block (letter at 118 mm); top aligned with the old title line
    axb = mc.axes_mm(fig, m1.FH, 120.0, 46.5, 61.0, 37.5)
    draw(axb, T, restart)
    mc.title(axb, "gross, $p$ = 0.4%, one shot")
    m1.letter(cv, 118.0, TOP, "b")
    C_BOT, C_TOP, COL2 = 9.0, 38.0, 66.0
    axc = fig.add_axes([15.0 / m1.FW, C_BOT / m1.FH, 42.0 / m1.FW, (C_TOP - C_BOT) / m1.FH])
    m1.panel_c(axc)
    mc.letter(axc, "c", dx=-24)
    mc.title(axc, "gross, $p$ = 0.4%")
    N = m1.tile_numbers()
    m1.panel_d(cv, COL2 + 2.5, C_BOT + 0.5, 2 * 50.0, C_TOP - C_BOT - 0.5, N)
    mc.letter(axc, "d", dx=(COL2 - 15.0) / 25.4 * 72, dy=4.0)
    fig.savefig(OUT / "main_fig1_with_projection.pdf")
    fig.savefig(OUT / "main_fig1_with_projection.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    T, restart = traces()
    standalone(T, restart)
    in_place(T, restart)
    print("wrote", OUT / "fig1b_projection.png", OUT / "main_fig1_with_projection.png")
