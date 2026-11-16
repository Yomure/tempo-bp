"""Shared helpers for the v3 main figures (main_fig2 ... main_fig5) and S6/S7.

Only layout, axis formatting, export and QA helpers live here; every plotted
number is read by the individual figure scripts from paperdata, the checked
loaders or the frozen figure tables. Nothing here decodes or samples.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator, LogLocator
import numpy as np

import style

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parent
ROOT = MANUSCRIPT.parent
FIGURES = MANUSCRIPT / "figures"
DATA = FIGURES / "data"
QA = FIGURES / "qa" / "v3"
SKILL = Path(os.environ.get("NATURE_FIGURE_SCRIPTS", HERE))

SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
MINUS = "−"

# --- cross-figure art constants (one value each, used by every main figure and S6/S7) -------------------------
AUX = style.GREY_MID          # the one grey for auxiliary text (limits, notes, "schematic", minor labels)
GUIDE = "#C8C8C8"             # reference / guide lines (limits, connectors, facet guides)
GUIDE_LW = 0.5
LIMIT_PAD = 2.6               # pt between a "limit ..." label and its line (clears markers sitting on the line)
# marker size per decoder, identical in every panel and legend of the paper
MS = {"TEMPO-BP": 4.0, "TEMPO ensemble": 3.4, "Relay-BP-5": 3.2, "Relay-BP-1": 3.2,
      "BP+OSD+CS-10": 3.6, "BP": 3.4, "Mem-BP": 3.6}
MEW_FILLED = 0.3              # white rim on filled markers


def mstyle(name, **extra):
    """``style.method_style`` plus the shared marker size and white rim (crosses keep their stroke)."""
    kw = style.method_style(name)
    kw["markersize"] = MS.get(name, 3.4)
    if kw["marker"] not in ("x", "+"):
        kw.update(markeredgecolor="white", markeredgewidth=MEW_FILLED)
    kw.update(extra)
    return kw


def power_label(value, _pos=None):
    """'10⁻³' style decade labels in the text font (no mathtext glyph shrinkage); 10⁰ is written '1'."""
    if value <= 0:
        return ""
    exponent = int(round(np.log10(value)))
    if exponent == 0:
        return "1"
    return "10" + str(exponent).translate(SUPERSCRIPT)


def decades(ax, axis="y", one=True):
    """Decade ticks only, labelled 10ⁿ; 10⁰ is always written '1' (one convention for the whole paper)."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10, numticks=12))
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(power_label))


def decade_window(lo, hi, n=5):
    """Exactly ``n`` decades (same decade length in every accuracy panel), centred to half a decade on
    [lo, hi] and never above 1."""
    a, b = np.log10(lo), np.log10(hi)
    top = min(np.ceil(b), 0.0)
    bottom = min(top - n, np.floor(a))
    assert bottom <= a and top >= b, (a, b, bottom, top)
    return 10 ** bottom, 10 ** top


def fig_legend(fig, handles, height_mm, ncol=None, left_mm=15.0, **kw):
    """The one legend style: a single line above the top row, left-aligned with the left edge of panel a."""
    opts = dict(ncol=ncol or len(handles), loc="upper left", bbox_to_anchor=(left_mm / 183, 1 - 1.2 / height_mm),
                frameon=False, borderpad=0, borderaxespad=0, handlelength=1.8, handletextpad=.5, columnspacing=1.6,
                fontsize=style.LABEL_PT)
    opts.update(kw)
    return fig.legend(handles=handles, **opts)


def axes_mm(fig, height_mm, left, bottom, width, height, **kw):
    """Add an axes from millimetre coordinates (origin bottom-left)."""
    width_mm = fig.get_figwidth() / style.MM
    return fig.add_axes((left / width_mm, bottom / height_mm, width / width_mm, height / height_mm), **kw)


def letter(ax, s, dx=-2.0, dy=4.0, x=0.0):
    """Bold lower-case panel letter just outside the top-left plot corner."""
    ax.annotate(s, xy=(x, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                fontsize=style.PANEL_PT, fontweight="bold", ha="right", va="bottom", annotation_clip=False)


def letter_fig(fig, s, x_mm, y_mm, height_mm):
    """Panel letter at an absolute position (used where the letter is not tied to one axes)."""
    fig.text(x_mm / (fig.get_figwidth() / style.MM), y_mm / height_mm, s, fontsize=style.PANEL_PT,
             fontweight="bold", ha="left", va="bottom")


def title(ax, text, loc="left"):
    """Small context tag (code, p) at the top-left of a panel; plain 7-pt text."""
    title_at(ax, text, 0)


def title_at(ax, text, x_mm):
    """Context tag whose left edge sits ``x_mm`` from the plot's left edge (negative = further left)."""
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory
    fig = ax.figure
    trans = ax.transAxes + ScaledTranslation(x_mm / 25.4, 4 / 72, fig.dpi_scale_trans)
    ax.text(0, 1, text, transform=trans, ha="left", va="bottom", fontsize=style.LABEL_PT)


def pct_label(p):
    """'0.4%' from a probability, derived from the value itself."""
    text = f"{p * 100:.4f}".rstrip("0").rstrip(".")
    return text + "%"


def write_csv(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (DATA / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return DATA / name


def read_csv(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def save(fig, stem, qa_round=None):
    """Write the final PDF/PNG (and an optional numbered QA copy), then run the collision audit."""
    QA.mkdir(parents=True, exist_ok=True)
    if qa_round:
        fig.savefig(QA / f"{stem}_{qa_round}.png", dpi=300)
    style.save(fig, str(FIGURES / stem))
    return collision_audit(stem)


def collision_audit(stem):
    script = SKILL / "audit_figure_collisions.py"
    if not script.exists():
        return "collision audit unavailable"
    result = subprocess.run([sys.executable, str(script), str(FIGURES / f"{stem}.pdf"),
                             "--json-out", str(QA / f"{stem}_collisions.json")],
                            capture_output=True, text=True)
    (QA / f"{stem}_collisions.txt").write_text(result.stdout + result.stderr)
    summary = [line for line in result.stdout.splitlines() if line.startswith(("summary", "verdict"))]
    return " | ".join(summary)


def cp_one_sided_upper(shots, level=0.95):
    """Exact one-sided upper limit for zero observed failures."""
    return float(-np.expm1(np.log(1 - level) / shots))
