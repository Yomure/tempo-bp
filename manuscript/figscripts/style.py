"""House style for all manuscript figures (Nature Communications).

Import this module in every figure script and call ``apply()`` once.  Do not override fonts, sizes or colours in
individual scripts; extend this file instead so that all figures stay consistent.

Design rules (see manuscript/STORYBOARD.md section 4):
* widths: 89 mm (one column) or 183 mm (two columns); height chosen per figure, never above 170 mm;
* sans-serif (Helvetica/Arial), 7 pt labels, 6 pt ticks, bold lowercase 8 pt panel letters;
* axes 0.5 pt, data lines 1 pt, markers 3.5 pt, no gridlines, no legend frames, top/right spines removed;
* one accent colour (TEMPO-BP); comparators in blue-grey and greys; theory curves black;
* every decoder has one colour and one marker everywhere in the paper.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
W1 = 89 * MM    # single column width in inches
W2 = 183 * MM   # double column width in inches

# --- palette -------------------------------------------------------------------------------------------------------
ACCENT = "#C8452C"       # TEMPO-BP (single path)
ACCENT_DARK = "#8E2A19"  # TEMPO ensemble
ACCENT_LIGHT = "#F0C9BE"  # fills and intervals for TEMPO
RELAY = "#2F5D8A"        # Relay-BP-5
RELAY_LIGHT = "#8FB0CF"  # Relay-BP-1
GREY_DARK = "#4D4D4D"    # BP
GREY_MID = "#8C8C8C"     # BP+OSD+CS-10 and other baselines
GREY_LIGHT = "#BFBFBF"   # Mem-BP / DMem-BP, background series
GREY_FILL = "#EDEDED"    # shaded regions
BLACK = "#000000"        # theory

# decoder -> (colour, marker, linestyle, zorder).  Marker shapes also separate series in greyscale.
METHODS = {
    "TEMPO-BP":       (ACCENT,      "o", "-",  6),
    "TEMPO ensemble": (ACCENT_DARK, "D", "-",  7),
    "Relay-BP-5":     (RELAY,       "s", "-",  5),
    "Relay-BP-1":     (RELAY_LIGHT, "s", "-",  4),
    "BP+OSD+CS-10":   (GREY_MID,    "^", "-",  3),
    "BP":             (GREY_DARK,   "x", "-",  2),
    "Mem-BP":         (GREY_LIGHT,  "v", "-",  1),
    "DMem-BP":        (GREY_LIGHT,  "<", ":",  1),
    "DMem-warm":      (GREY_LIGHT,  ">", ":",  1),
    "TEMPO-static":   (GREY_MID,    "o", ":",  1),
}

# code -> marker, for panels where the series are codes rather than decoders (all drawn in grey or black)
CODES = {
    "gross": "o", "[[72,12,6]]": "s", "LP20": "^", "Kasai-96": "v", "Coset-128": "D", "Mitten-540": "P",
}

LABEL_PT, TICK_PT, PANEL_PT = 7, 6, 8


def apply() -> None:
    """Set matplotlib rcParams for the house style."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": LABEL_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": LABEL_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": TICK_PT,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.labelpad": 2.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.35, "ytick.minor.width": 0.35,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.6,
        "errorbar.capsize": 0,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.transparent": False,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,   # embed TrueType so text stays editable
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def method_style(name: str) -> dict:
    """Keyword arguments for ``ax.plot``/``ax.errorbar`` for a decoder."""
    c, m, ls, z = METHODS[name]
    kw = dict(color=c, marker=m, linestyle=ls, zorder=z, markerfacecolor=c, markeredgecolor=c)
    if m == "x":
        kw.update(markerfacecolor="none", markeredgewidth=0.8)
    return kw


def panel_letter(ax, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    """Bold lowercase panel letter at the top-left corner, outside the axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=PANEL_PT, fontweight="bold", va="bottom", ha="right")


def direct_label(ax, x, y, text: str, color: str, dx: float = 3, dy: float = 0, ha: str = "left", va: str = "center") -> None:
    """Label a series next to its last point instead of using a legend."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color, fontsize=TICK_PT, ha=ha, va=va)


def decade_ticks(ax, axis: str = "y") -> None:
    """Log axis with labelled decades only and unlabelled minor ticks."""
    from matplotlib.ticker import LogLocator, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=100))
    a.set_minor_formatter(NullFormatter())


def save(fig, stem: str) -> None:
    """Write ``<stem>.pdf`` (vector) and ``<stem>.png`` (300 dpi preview) without changing the figure size."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
