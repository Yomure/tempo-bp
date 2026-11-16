"""Supplementary Fig. S2: the 42-cell disordered-memory scan and its confirmation.

Run: python manuscript/figscripts/figS2.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import beta

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/figscripts"))
import style
import si_common as sc

OUT = ROOT / "manuscript/figures"
GRID_ROWS = [r for r in sc.map_rows() if r["arm"].startswith("c")]
CENTRES = tuple(sorted({round((r["init_gamma_min"] + r["init_gamma_max"]) / 2, 12) for r in GRID_ROWS}))
WIDTHS = tuple(sorted({round(r["init_gamma_max"] - r["init_gamma_min"], 12) for r in GRID_ROWS}))


def cp_interval(r):
    k, n = int(r["failures"]), int(r["shots"])
    return (float(beta.ppf(0.025, k, n-k+1)) if k else 0.0,
            float(beta.ppf(0.975, k+1, n-k)) if k < n else 1.0)


def cell_coords(r):
    lo, hi = r["init_gamma_min"], r["init_gamma_max"]
    centre = (lo + hi) / 2
    width = hi - lo
    return min(CENTRES, key=lambda x: abs(x - centre)), min(WIDTHS, key=lambda x: abs(x - width))


def compute():
    disc = {}
    for r in sc.map_rows():
        if not r["arm"].startswith("c"):
            continue
        disc[cell_coords(r)] = r
    conf = {}
    for r in sc.map_confirm_rows():
        if not r["arm"].startswith("c"):
            continue
        conf[cell_coords(r)] = r
    tempo_disc = next(r for r in sc.map_rows() if r["arm"] == "tempo")
    tempo_conf = next(r for r in sc.map_confirm_rows() if r["arm"] == "tempo")
    assert len(disc) == len(CENTRES) * len(WIDTHS), len(disc)
    assert set(conf).issubset(disc)
    rows = []
    for (c, w), r in sorted(disc.items()):
        rows.append(dict(stage="discovery", centre=c, width=w, shots=r["shots"],
                         cap=r["cap"], failures=r["failures"],
                         failure_rate=r["failures_rate"],
                         ci_low=cp_interval(r)[0], ci_high=cp_interval(r)[1],
                         source=str(sc.POP.relative_to(ROOT))))
    for (c, w), r in sorted(conf.items()):
        rows.append(dict(stage="confirmation", centre=c, width=w, shots=r["shots"],
                         cap=r["cap"], failures=r["failures"],
                         failure_rate=r["failures_rate"],
                         ci_low=cp_interval(r)[0], ci_high=cp_interval(r)[1],
                         source=str(sc.POP.relative_to(ROOT))))
    for stage, r in (("discovery", tempo_disc), ("confirmation", tempo_conf)):
        rows.append(dict(stage=stage + "-tempo", centre=np.nan, width=np.nan,
                         shots=r["shots"], cap=r["cap"], failures=r["failures"],
                         failure_rate=r["failures_rate"], ci_low=cp_interval(r)[0],
                         ci_high=cp_interval(r)[1],
                         source=str(sc.POP.relative_to(ROOT))))
    return rows, disc, conf, tempo_disc, tempo_conf


def export(rows):
    d = OUT / "data"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "figS2_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build(rows, disc, conf, tempo_disc, tempo_conf):
    style.apply()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.W2, 78 * style.MM),
                                 gridspec_kw=dict(width_ratios=[1.45, 1.0]))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.24, top=0.83, wspace=0.32)
    fig.text(0.095, 0.965, f"gross, p = {100*tempo_conf['physical_p']:.1f}%", fontsize=style.LABEL_PT)
    cmap = LinearSegmentedColormap.from_list("tempo_grey", ["#FFFFFF", style.GREY_LIGHT, style.GREY_DARK])
    mat = np.zeros((len(CENTRES), len(WIDTHS)))
    ann = np.empty_like(mat, dtype=object)
    for (c, w), r in disc.items():
        i, j = CENTRES.index(c), WIDTHS.index(w)
        mat[i, j] = r["failures"]
        ann[i, j] = f"{r['failures']}"
    # Vector cells preserve an editable PDF; no bitmap heatmap is embedded.
    im = ax.pcolormesh(np.arange(len(WIDTHS) + 1) - 0.5,
                       np.arange(len(CENTRES) + 1) - 0.5, mat,
                       cmap=cmap, vmin=0, vmax=tempo_disc["shots"],
                       shading="flat", rasterized=False, linewidth=0, antialiased=False)
    for i in range(len(CENTRES)):
        for j in range(len(WIDTHS)):
            val = mat[i, j]
            ax.text(j, i, ann[i, j], ha="center", va="center", fontsize=style.TICK_PT - 0.3,
                    color="white" if val > tempo_disc["shots"] * 0.55 else style.BLACK)
    for c, w in conf:
        i, j = CENTRES.index(c), WIDTHS.index(w)
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                               edgecolor=style.BLACK, lw=1.1, zorder=5))
    ax.set_xticks(range(len(WIDTHS)), [f"{w:.2f}" for w in WIDTHS])
    ax.set_yticks(range(len(CENTRES)), [f"{c:+.2f}" for c in CENTRES])
    ax.set(xlabel="Interval width, $w$", ylabel="Interval centre, $c$")
    ax.set_title(f"{len(disc)} disordered fields, {int(tempo_disc['shots']):,} shots each", fontsize=style.LABEL_PT, pad=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.solids.set_rasterized(False)
    cb.set_label(f"Failures / {int(tempo_disc['shots']):,}", fontsize=style.LABEL_PT)
    cb.ax.tick_params(labelsize=style.TICK_PT)
    cb.outline.set_linewidth(0.4)
    ax.text(0.0, -0.25, f"outlined: confirmed on an independent {int(tempo_conf['shots']):,}-shot sample",
            transform=ax.transAxes, fontsize=style.TICK_PT, color=style.GREY_DARK)
    style.panel_letter(ax, "a", dx=-0.08, dy=1.02)

    for index, ((c, w), r) in enumerate(sorted(conf.items())):
        d = disc[(c, w)]
        x, y = d["failures_rate"] * 100, r["failures_rate"] * 100
        bx.errorbar(x, y, xerr=[[x - 100 * cp_interval(d)[0]],
                                [100 * cp_interval(d)[1] - x]],
                    yerr=[[y - 100 * cp_interval(r)[0]],
                          [100 * cp_interval(r)[1] - y]],
                    fmt="o", color=style.GREY_DARK, ms=4, elinewidth=0.45,
                    markeredgewidth=0.5, zorder=4)
        offset = ((8, -16), (15, 4), (-14, -26))[index]
        bx.annotate(f"c = {c:+g}, w = {w:g}", (x, y), xytext=offset,
                    textcoords="offset points", fontsize=style.TICK_PT, color=style.GREY_DARK)
    lim = (5.8, 9.8)
    bx.plot(lim, lim, color=style.GREY_LIGHT, lw=0.6, zorder=1)
    bx.set(xlim=lim, ylim=(lim[0], 9.6), xlabel="Discovery failure rate per shot (%)",
           ylabel="Confirmation failure rate per shot (%)")
    bx.set_title("Three cells re-evaluated on fresh shots", fontsize=style.LABEL_PT, pad=5)
    bx.text(1.0, 1.22, f"gross, p = {100*tempo_conf['physical_p']:.1f}%",
            transform=bx.transAxes, ha="right", fontsize=style.LABEL_PT, clip_on=False)
    bx.text(0.03, 0.95, "1:1", transform=bx.transAxes, fontsize=style.TICK_PT,
            color=style.GREY_MID, va="top")
    # The TEMPO-BP confirmation rate is below the axis range: its separate
    # below-axis annotation must not suggest a quantitative position.
    bx.text(0.03, -0.31, f"TEMPO-BP: {int(tempo_conf['failures']):,} of {int(tempo_conf['shots']):,}",
            transform=bx.transAxes, color=style.ACCENT, fontsize=style.TICK_PT, va="top", clip_on=False)
    style.panel_letter(bx, "b", dx=-0.02, dy=1.02)
    require_matplotlib_panel_alignment(
        fig, axes=[ax, bx], panel_ids=["a", "b"],
        row_groups=[["a", "b"]], json_out=OUT / "figS2.alignment.json", strict=True)
    style.save(fig, str(OUT / "figS2"))


def main():
    rows, disc, conf, td, tc = compute()
    export(rows)
    build(rows, disc, conf, td, tc)
    print("Wrote figures/figS2.pdf, figS2.png and data/figS2_data.csv")


if __name__ == "__main__":
    main()
