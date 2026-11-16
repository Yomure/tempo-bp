#!/usr/bin/env python3
"""Main Fig. 2 (manuscript Option A) — a single decoding trajectory without restarts.

a, gross: logical failure rate per round vs p for six single-trajectory decoders.
b, [[72,12,6]]: the same.
c, gross, centre p: fraction of shots not yet converged vs iteration budget (BP, DMem-warm, TEMPO-BP).
d, gross: mean and 99th-percentile iterations vs p (DMem-warm, TEMPO-BP), with the iteration limit.
e, gross, centre p: mean single-core time per shot (Relay-BP-1 is moved to Fig. 3 under multi-field search).

Run: python manuscript/figscripts/main_fig2.py [--round N]
"""
from __future__ import annotations

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np

import style
import mainfig_common as mc
sys.path.insert(0, str(mc.MANUSCRIPT / "data"))
import paperdata as pd

STEM = "main_fig2"
H = 112  # mm
METHODS = ("TEMPO-BP", "BP+OSD+CS-10", "Mem-BP", "DMem-BP", "DMem-warm", "BP")
SURVIVAL_METHODS = ("BP", "DMem-warm", "TEMPO-BP")
ITER_METHODS = ("DMem-warm", "TEMPO-BP")
CODE_NAME = {"BB144": "gross", "BB72": "BB-72"}


def compute_data():
    """The exact rows plotted for strictly single-trajectory (non-restarted) decoding."""
    data = {}
    accuracy = pd.bb_accuracy()
    for panel, code in (("a", "BB144"), ("b", "BB72")):
        rows = []
        for method in METHODS:
            for p in pd.BB_P:
                c = accuracy[code, p, method]
                low, high = c.per_round_ci
                rows.append(dict(code=code, p=p, x_percent=p * 100, method=method,
                    shots=c.shots, failures=c.failures, rounds=c.rounds, rate=c.per_round,
                    low=low, high=high, y_plot=high if c.failures == 0 else c.per_round,
                    cohort=c.cohort, source=c.source))
        data[panel] = rows
    from extra_loaders import bb_single_path_raw
    raw = bb_single_path_raw("BB144")
    centre = pd.BB_P[len(pd.BB_P) // 2]
    rows = []
    for method in SURVIVAL_METHODS:
        a = raw[centre, method]
        it = a["iterations"]
        valid = a["valid"]
        n = len(it)
        budgets = np.unique(np.r_[1, it[valid & (it >= 1)], it.max()]).astype(int)
        sorted_valid = np.sort(it[valid])
        counts = n - np.searchsorted(sorted_valid, budgets, side="right")
        for b, k in zip(budgets, counts):
            lo, hi = pd.clopper_pearson(int(k), n)
            rows.append(dict(code="BB144", p=centre, method=method, budget=int(b), unconverged=int(k), shots=n,
                             fraction=k / n, low=lo, high=hi, cohort=a["cohort"], source=a["source"]))
    data["c"] = rows
    rows = []
    for method in ITER_METHODS:
        cap, cap_source = pd.SINGLE_CAP, pd.BUDGET_SOURCE
        for p in pd.BB_P:
            a = raw[p, method]
            it = a["iterations"]
            c = accuracy["BB144", p, method]
            assert it.max() <= cap
            p99 = float(np.quantile(it, .99))
            rows.append(dict(code="BB144", p=p, x_percent=p * 100, method=method,
                             shots=len(it), mean=float(it.mean()), median=float(np.quantile(it, .5)),
                             p99=p99, iteration_limit=cap, p99_at_limit=bool(p99 == cap),
                             limit_source=cap_source, cohort=c.cohort, source=a["source"]))
    data["d"] = rows
    timing = pd.timing("BB144")
    data["e"] = []
    for method in (*METHODS, "TEMPO-static"):
        if method not in timing:
            continue
        t = timing[method]
        assert t.is_latency and t.p == centre
        data["e"].append(dict(code=t.code, p=t.p, method=method, shots=t.shots,
            mean_seconds=t.mean_seconds, mean_ms=t.mean_seconds * 1000,
            scope=t.scope, note=t.note, source=t.source))
    data["e"].sort(key=lambda row: row["mean_seconds"])
    return data


def comparison_rows():
    """Lead's table: all accuracy points and centre iteration statistics, directly from paperdata."""
    accuracy = pd.bb_accuracy()
    centre = pd.BB_P[len(pd.BB_P) // 2]
    rows = []
    for code in CODE_NAME:
        for method in ("DMem-BP", "DMem-warm", "Relay-BP-1", "TEMPO-BP"):
            for p in pd.BB_P:
                c = accuracy[code, p, method]
                rows.append(dict(code=code, method=method, p=p, p_percent=p * 100,
                    failures=c.failures, shots=c.shots, rate_per_shot=c.rate,
                    mean_iterations_at_centre=c.mean_depth if p == centre else None,
                    p99_iterations_at_centre=c.p99_depth if p == centre else None,
                    cohort=c.cohort, source=c.source))
    return rows


def export(data):
    for panel, rows in data.items():
        mc.write_csv(f"{STEM}_{panel}.csv", rows)
    mc.write_csv(f"{STEM}_dmem_comparison.csv", comparison_rows())


def accuracy(ax, rows, ylim):
    for method in reversed(METHODS):
        r = [x for x in rows if x["method"] == method]
        p = np.array([x["x_percent"] for x in r])
        y = np.array([x["rate"] for x in r])
        lo = np.array([x["low"] for x in r]); hi = np.array([x["high"] for x in r])
        assert all(x["failures"] > 0 for x in r), "zero-failure cells would need an upper-limit marker"
        kw = mc.mstyle(method)
        ax.plot(p, y, **kw)
        ax.errorbar(p, y, yerr=[y - lo, hi - y], fmt="none", color=kw["color"], alpha=.6,
                    elinewidth=.5, zorder=kw["zorder"] - .1)
    ax.set_yscale("log"); ax.set_ylim(*ylim); mc.decades(ax)
    if np.log10(ylim[1] / ylim[0]) < 2:
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([q * 100 for q in pd.BB_P])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_xlim(min(pd.BB_P) * 100 - .03, max(pd.BB_P) * 100 + .03)
    ax.set_xlabel("Physical error rate, $p$ (%)")


def survival(ax, rows):
    for method in SURVIVAL_METHODS:
        r = [x for x in rows if x["method"] == method]
        b = np.array([x["budget"] for x in r]); y = np.array([x["fraction"] for x in r])
        lo = np.array([x["low"] for x in r]); hi = np.array([x["high"] for x in r])
        kw = mc.mstyle(method)
        # Markers identify the series in greyscale; skip the common start at budget 1.
        mark = np.unique(np.round(np.geomspace(len(r) / 40, len(r), 5) - 1).astype(int))
        ax.step(b, y, where="post", **kw, markevery=list(mark))
        ax.fill_between(b, lo, hi, step="post", color=kw["color"], alpha=.15, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    mc.decades(ax, "x", one=True); mc.decades(ax, one=True)
    ax.set_xlim(1, max(x["budget"] for x in rows) * 1.25)
    ax.set_ylim(10 ** np.floor(np.log10(min(x["low"] for x in rows if x["low"] > 0))), 1.25)
    ax.set_xlabel("Iteration budget")
    ax.set_ylabel("Fraction not yet converged")


def iterations(ax, rows):
    limits = {}
    for method in ITER_METHODS:
        r = [x for x in rows if x["method"] == method]
        x = np.array([q["x_percent"] for q in r])
        kw = mc.mstyle(method)
        ax.plot(x, [q["mean"] for q in r], **{**kw, "linestyle": "-"})
        ax.plot(x, [q["p99"] for q in r], color=kw["color"], ls="--", lw=.8, zorder=kw["zorder"],
                marker=kw["marker"], ms=2.6, mfc="white", mec=kw["color"], mew=.6)
        limits[method] = r[0]["iteration_limit"]
        assert len({q["iteration_limit"] for q in r}) == 1
    ax.set_yscale("log"); mc.decades(ax)
    lo = min(q["mean"] for q in rows) / 1.8
    hi = max(limits.values()) * 2.6
    ax.set_ylim(lo, hi)
    ax.set_xlim(min(pd.BB_P) * 100 - .03, max(pd.BB_P) * 100 + .03)
    ax.set_xticks([q * 100 for q in pd.BB_P])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    caps = sorted(set(limits.values()))
    for cap in caps:
        ax.axhline(cap, color=mc.GUIDE, lw=mc.GUIDE_LW, zorder=0)
        above = len(caps) == 1 or cap == max(caps)
        ax.annotate(f"limit {cap:,}", (0.02, cap), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, mc.LIMIT_PAD if above else -mc.LIMIT_PAD), textcoords="offset points",
                    ha="left", va="bottom" if above else "top", fontsize=style.TICK_PT, color=mc.AUX)
    ax.set_xlabel("Physical error rate, $p$ (%)")
    ax.set_ylabel("Iterations")
    handles = [Line2D([], [], color=style.GREY_DARK, lw=1, label="mean"),
               Line2D([], [], color=style.GREY_DARK, lw=.8, ls="--", marker="o", ms=2.6, mfc="white",
                      mec=style.GREY_DARK, label="99th percentile")]
    ax.legend(handles=handles, loc="lower right", borderpad=0, handlelength=1.8, handletextpad=.4,
              labelspacing=.25)


def timing(ax, rows):
    """Same idiom as the timing panel of Fig. 4e: thin guide from zero, one decoder marker, direct value label."""
    for i, r in enumerate(rows):
        ax.plot([0, r["mean_ms"]], [i, i], color=mc.GUIDE, lw=.6, zorder=1, solid_capstyle="butt")
        ax.plot(r["mean_ms"], i, **mc.mstyle(r["method"], linestyle="none", zorder=4))
        ax.annotate(f"{r['mean_ms']:.1f}", (r["mean_ms"], i), xytext=(0, 2.5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=style.TICK_PT, color=style.GREY_DARK)
    ax.set_yticks(range(len(rows)), [r["method"] for r in rows])
    ax.tick_params(axis="y", length=0, pad=3)
    top = max(r["mean_ms"] for r in rows)
    ax.set_xlim(0, top * 1.28)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_ylim(len(rows) - .45, -.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean time (ms)")


def draw(data, qa_round=None):
    style.apply()
    fig = plt.figure(figsize=(style.W2, H * style.MM))
    # Accuracy gets the broad top row; the narrow timing panel releases width to a–d.
    h = 38
    ax_a, ax_b = (mc.axes_mm(fig, H, x, 64, 73, h) for x in (15, 108))
    ax_c, ax_d = (mc.axes_mm(fig, H, x, 10, 48, h) for x in (15, 82))
    ax_e = mc.axes_mm(fig, H, 155, 10, 26, h)

    for ax, rows in ((ax_a, data["a"]), (ax_b, data["b"])):
        # Fit each code to all its 95% intervals; equal plot areas do not force equal data ranges.
        lows = [x["low"] for x in rows if x["low"] > 0]; highs = [x["high"] for x in rows]
        assert lows and all(x > 0 for x in highs)
        bounds = np.log10([min(lows), max(highs)])
        pad = np.diff(bounds)[0] * .04
        accuracy(ax, rows, 10 ** (bounds + [-pad, pad]))
        ax.set_ylabel("Logical failure rate per round")
    mc.title(ax_a, CODE_NAME[data["a"][0]["code"]])
    mc.title(ax_b, CODE_NAME[data["b"][0]["code"]])

    centre = data["c"][0]["p"]
    assert {r["p"] for r in data["c"]} == {centre} and {r["p"] for r in data["e"]} == {centre}
    survival(ax_c, data["c"])
    mc.title(ax_c, f"gross, $p$ = {mc.pct_label(centre)}")
    iterations(ax_d, data["d"])
    mc.title(ax_d, "gross")
    timing(ax_e, data["e"])
    mc.title_at(ax_e, f"gross, $p$ = {mc.pct_label(centre)}, one core", x_mm=-20)

    for ax, s in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        mc.letter(ax, s, dx=-24)
    mc.letter(ax_e, "e", dx=-20 / 25.4 * 72 - 6)
    handles = [Line2D([], [], label=m, **mc.mstyle(m)) for m in METHODS]
    mc.fig_legend(fig, handles, H)
    fig.canvas.draw()
    sys.path.insert(0, str(mc.SKILL))
    from audit_panel_alignment import (audit_layout_manifest, require_matplotlib_panel_alignment,
                                       write_json_report)
    qa = mc.FIGURES / "qa" / "s4_fig2"
    qa.mkdir(parents=True, exist_ok=True)
    axes = [ax_a, ax_b, ax_c, ax_d, ax_e]
    report = require_matplotlib_panel_alignment(fig, axes=axes,
        panel_ids=list("abcde"), row_groups=[["a", "b"], ["c", "d", "e"]],
        exemptions=[dict(panels=["e"], checks=["panel-width", "horizontal-gutter"],
            reason="Requested narrow timing panel; decoder labels occupy its larger left gutter")],
        require_panel_labels=False)
    # Panel e's letter sits beyond the automatic detector's search box because its
    # decoder labels occupy the left gutter. Measure the known letter artists directly.
    for panel, ax in zip(report["layout"]["panels"], axes):
        letter = next(t for t in ax.texts if t.get_text() == panel["id"])
        display = letter.get_transform().transform(letter.get_position())
        panel["panel_label"] = panel["id"]
        panel["panel_label_anchor_pt"] = (fig.dpi_scale_trans.inverted().transform(display) * 72).tolist()
    report = audit_layout_manifest(report["layout"], require_panel_labels=True)
    assert not report["summary"]["fail"] and not report["summary"]["warn"], report
    write_json_report(report, qa / f"{STEM}_alignment.json")
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    fig = draw(data)
    print(STEM, mc.save(fig, STEM, args.round))


if __name__ == "__main__":
    main()
