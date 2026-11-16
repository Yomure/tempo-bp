#!/usr/bin/env python3
"""Main Fig. 3 (manuscript) — multi-field search: serial restarts vs parallel ensembles.

a, gross: convergence-time survival of hard syndromes (pooled + 12 single syndromes).
b, gross: failure rate per shot vs prefix members S, with Relay-BP-5 on the same shots.
c, gross: failure rate per round vs p (TEMPO-BP, TEMPO ensemble, Relay-BP-5).
d, [[72,12,6]]: the same.
e, gross: 99th-percentile depth vs p, with the iteration limits (1,205; 10,000; 18,080).
f, [[72,12,6]]: the same (1,808; 10,000; 18,080).

Codes are never mixed within one panel. Panel b uses a checksummed export of
saved benchmark returns; all other values come from ``fig4.compute_data()``,
``paperdata``, and checked caps. This script does not decode or sample.

Run: python manuscript/figscripts/main_fig3.py [--round N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np

import style
import mainfig_common as mc
sys.path.insert(0, str(mc.MANUSCRIPT / "data"))
import paperdata as pd
import fig4
from audit_panel_alignment import require_matplotlib_panel_alignment
from extra_loaders import bb_single_path_caps

STEM = "main_fig3"
H = 112  # mm
METHODS = ("TEMPO-BP", "TEMPO ensemble", "Relay-BP-5")
CODE_NAME = {"BB144": "gross", "BB72": "BB-72"}
LIMIT_LABEL = {
    ("BB144", 18080): (.03, True),
    ("BB144", 10000): (.03, False),
    ("BB144", 1205): (.97, False),
    ("BB72", 18080): (.03, True),
    ("BB72", 10000): (.03, False),
    ("BB72", 1808): (.03, False),
}


def _benchmark_rows():
    """Accuracy and 99th-percentile depth rows for multi-branch and reference single-path decoders."""
    src = fig4.compute_data()
    points = list(src["fig4_d_accuracy"])
    acc = pd.bb_accuracy()
    caps = bb_single_path_caps()
    for code in CODE_NAME:
        for p in pd.BB_P:
            for method in ("TEMPO-BP",):
                cell = acc[(code, p, method)]
                lo, hi = cell.per_round_ci
                cap, cap_source = caps[method]
                points.append(dict(
                    code=code, code_parameters=pd.CODES[code].params,
                    p=cell.p, p_percent=cell.p * 100, method=method,
                    shots=cell.shots, failures=cell.failures, rounds=cell.rounds,
                    rate=cell.rate, per_round=cell.per_round,
                    ci_low=lo, ci_high=hi, p99_depth=cell.p99_depth,
                    maximum_iterations=cap,
                    cohort=cell.cohort, source=cell.source, depth_source=cap_source,
                ))
    return src, points


def compute_data():
    """Rows exactly as plotted; panels c-f compare ensemble and serial-restart decoders."""
    src, points = _benchmark_rows()
    centre = src["fig4_b_metadata"][0]["p"]
    prefixes, references, crossings = prefix_data(centre)
    data = {"a_survival": src["fig4_a_survival"], "a_metadata": src["fig4_a_metadata"],
            "b_width": [r for r in prefixes if r["code"] == "BB144"],
            "b_reference": [r for r in references if r["code"] == "BB144"],
            "b_all_code_prefixes": prefixes, "b_all_code_references": references,
            "b_crossings": crossings,
            "b_metadata": [dict(code="BB144", p=centre,
                                members=pd.CODES["BB144"].members,
                                cap_per_member=pd.CODES["BB144"].member_cap,
                                shots=references[0]["shots"],
                                first_better_members=crossings[0]["members"],
                                selection="minimum prior cost among valid prefix members",
                                cohort="centre ensemble cohort; same shots as Relay-BP-5")]}
    for letter, code in (("c", "BB144"), ("d", "BB72")):
        data[f"{letter}_accuracy"] = [dict(r) for r in points if r["code"] == code]
    for letter, code in (("e", "BB144"), ("f", "BB72")):
        data[f"{letter}_depth"] = [dict(r) for r in points if r["code"] == code]
    return data


def prefix_data(centre):
    """Reconstruct prefixes from saved returns, not individual-member failure rates."""
    path = mc.DATA / "main_fig3_prefix_source.npz"
    provenance = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == provenance["source_sha256"]
    accuracy, member_cells = pd.bb_accuracy(), pd.bb_members()
    rows, references, crossings = [], [], []
    with np.load(path, allow_pickle=False) as arrays:
        for code in CODE_NAME:
            seeds = sorted(r["seed"] for r in provenance["cells"] if r["code"] == code)
            names = sorted(m for c, p, m in member_cells if c == code and p == centre)
            valid, correct, costs, ids = [], [], [], []
            relay_failure = []
            for seed in seeds:
                tag = f"{code}_seed{seed}"
                ids.append(arrays[f"{tag}:shot_id"])
                valid.append(np.stack([arrays[f"{tag}:{m}:valid"] for m in names]).astype(bool))
                correct.append(np.stack([arrays[f"{tag}:{m}:correct"] for m in names]))
                costs.append(np.stack([arrays[f"{tag}:{m}:prior_cost"] for m in names]))
                arm = pd.METHOD_KEY["Relay-BP-5"]
                relay_failure.append(~(arrays[f"{tag}:{arm}:valid"].astype(bool) & arrays[f"{tag}:{arm}:correct"]))
            valid, correct, costs = (np.concatenate(parts, axis=1) for parts in (valid, correct, costs))
            shots = sum(len(part) for part in ids)
            reference = accuracy[(code, centre, "Relay-BP-5")]
            assert shots == reference.shots
            assert np.count_nonzero(np.concatenate(relay_failure)) == reference.failures
            for index, name in enumerate(names):
                member = member_cells[(code, centre, name)]
                assert np.count_nonzero(~(valid[index] & correct[index])) == member.failures
            low, high = map(float, pd.clopper_pearson(reference.failures, shots))
            references.append(dict(code=code, p=centre, reference="Relay-BP-5", shots=shots,
                                   failures=reference.failures, rate=reference.rate, ci_low=low, ci_high=high,
                                   cohort=reference.cohort, source=reference.source))
            col = np.arange(shots)
            code_rows = []
            for count in range(1, len(names) + 1):
                vv, cc = valid[:count], costs[:count]
                assert np.all(np.isfinite(cc[vv]))
                winner = np.argmin(np.where(vv, cc, np.inf), axis=0)
                failures = int(np.count_nonzero(~(vv[winner, col] & correct[winner, col])))
                low, high = map(float, pd.clopper_pearson(failures, shots))
                code_rows.append(dict(code=code, p=centre, arm="different members", members=count,
                                      shots=shots, failures=failures, rate=failures / shots,
                                      ci_low=low, ci_high=high, cap_per_member=pd.CODES[code].member_cap,
                                      source=str(path.relative_to(mc.ROOT)),
                                      selection="minimum prior cost among valid prefix members; first member on ties"))
            assert code_rows[-1]["failures"] == accuracy[(code, centre, "TEMPO ensemble")].failures
            first = next(r for r in code_rows if r["failures"] < reference.failures)
            previous = next((r for r in code_rows if r["members"] == first["members"] - 1), None)
            crossings.append(dict(code=code, p=centre, shots=shots, members=first["members"],
                                  prefix_failures=first["failures"], relay5_failures=reference.failures,
                                  previous_prefix_failures=previous["failures"] if previous else None,
                                  criterion="strictly fewer failures; descriptive crossover, not a significance threshold"))
            rows.extend(code_rows)
    return rows, references, crossings


def export(data):
    for key, rows in data.items():
        mc.write_csv(f"{STEM}_{key}.csv", rows)


def p_axis(ax):
    ax.set_xlim(min(pd.BB_P) * 100 - .04, max(pd.BB_P) * 100 + .04)
    ax.set_xticks([q * 100 for q in pd.BB_P])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_xlabel("Physical error rate, $p$ (%)")


def survival(ax, rows, meta):
    labels = list(dict.fromkeys(r["series"] for r in rows))
    pooled, singles = labels[0], labels[1:]
    assert pooled == "Hard population" and len(singles) == 12
    for label in singles:
        rr = [r for r in rows if r["series"] == label]
        x = np.array([r["iterations"] for r in rr]); y = np.array([r["survival"] for r in rr])
        ax.step(x, np.where(y > 0, y, np.nan), where="post", color=style.GREY_LIGHT, lw=.5, zorder=2)
    rr = [r for r in rows if r["series"] == pooled]
    ax.step([r["iterations"] for r in rr], [r["survival"] for r in rr], where="post",
            color=style.ACCENT, lw=1.1, zorder=4)
    floor = min(r["survival"] for r in rows if r["survival"] > 0)
    ax.set(xscale="log", yscale="log", xlim=(10, meta["cap"]), ylim=(floor / 1.8, 1.6))
    mc.decades(ax, "x"); mc.decades(ax, one=True)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Fraction not yet converged")
    ax.text(.97, .93, f"all {meta['hard_syndromes']} hard syndromes", transform=ax.transAxes,
            ha="right", va="top", color=style.ACCENT, fontsize=style.TICK_PT)
    ax.text(.03, .05, "single syndromes", transform=ax.transAxes, ha="left", va="bottom",
            color=mc.AUX, fontsize=style.TICK_PT)


def width(ax, rows, meta, reference):
    S = meta["members"]
    x = np.array([r["members"] for r in rows]); y = np.array([r["rate"] for r in rows])
    low = np.array([r["ci_low"] for r in rows]); high = np.array([r["ci_high"] for r in rows])
    ax.plot(x, y, **mc.mstyle("TEMPO ensemble"))
    ax.errorbar(x, y, yerr=[y - low, high - y], fmt="none", color=style.ACCENT_DARK,
                elinewidth=.5, alpha=.6, zorder=3)
    relay_color = style.method_style("Relay-BP-5")["color"]
    ax.axhspan(reference["ci_low"], reference["ci_high"], color=relay_color, alpha=.10, lw=0, zorder=0)
    ax.axhline(reference["rate"], color=relay_color, lw=1, zorder=1)
    ax.text(.97, reference["ci_high"] * 1.1, "Relay-BP-5", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", color=relay_color, fontsize=style.TICK_PT)
    ax.text(.97, low[-1] / 1.08, "TEMPO ensemble", transform=ax.get_yaxis_transform(),
            ha="right", va="top", color=style.ACCENT_DARK, fontsize=style.TICK_PT)
    ax.set(yscale="log", xlim=(.4, S + .6))
    ax.set_xticks(sorted({1, 5, 10, S, meta["first_better_members"]}))
    lo = min(r["ci_low"] for r in rows); hi = max(r["ci_high"] for r in rows)
    ticks = [t for t in (.001, .002, .005, .01, .02, .05) if lo / 1.6 <= t <= hi * 1.6]
    ax.set_ylim(min(ticks[0], lo / 1.4), max(ticks[-1], hi * 1.15))
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Parallel members, $S$")
    ax.set_ylabel("Logical failure rate per shot")
    ax.text(.97, .93, f"limit {meta['cap_per_member']:,} iterations per member", transform=ax.transAxes,
            ha="right", va="top", fontsize=style.TICK_PT, color=mc.AUX)


def accuracy(ax, rows):
    for method in METHODS:
        rr = [r for r in rows if r["method"] == method]
        assert all(r["failures"] > 0 for r in rr)
        x = np.array([r["p_percent"] for r in rr]); y = np.array([r["per_round"] for r in rr])
        lo = np.array([r["ci_low"] for r in rr]); hi = np.array([r["ci_high"] for r in rr])
        kw = mc.mstyle(method)
        ax.plot(x, y, **kw)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", color=kw["color"], alpha=.6, elinewidth=.5,
                    zorder=kw["zorder"] - .1)
    lows = [r["ci_low"] for r in rows]; highs = [r["ci_high"] for r in rows]
    fitted = rows[0]["code"] == "BB72"
    limits = (min(lows) / 1.25, max(highs) * 1.25) if fitted else mc.decade_window(min(lows), max(highs))
    ax.set(yscale="log", ylim=limits)
    mc.decades(ax)
    if fitted and np.log10(limits[1] / limits[0]) < 2:
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    p_axis(ax)


def depth(ax, rows):
    limits = {}
    for method in METHODS:
        rr = [r for r in rows if r["method"] == method]
        kw = mc.mstyle(method)
        ax.plot([r["p_percent"] for r in rr], [r["p99_depth"] for r in rr], **kw)
        assert len({r["maximum_iterations"] for r in rr}) == 1
        limits[method] = rr[0]["maximum_iterations"]
    lo = min(r["p99_depth"] for r in rows)
    top = max(limits.values())
    # e and f use the same limits: half the smallest P99 depth over both codes, 3.2x the largest limit.
    ax.set(yscale="log", ylim=(DEPTH_FLOOR / 2, top * 3.2))
    mc.decades(ax)
    code = rows[0]["code"]
    for cap in sorted(set(limits.values())):
        ax.axhline(cap, color=mc.GUIDE, lw=mc.GUIDE_LW, zorder=0)
        x, above = LIMIT_LABEL[(code, cap)]
        ax.annotate(f"limit {cap:,}", (x, cap), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, mc.LIMIT_PAD if above else -mc.LIMIT_PAD), textcoords="offset points",
                    ha="left" if x < .5 else "right", va="bottom" if above else "top",
                    fontsize=style.TICK_PT, color=mc.AUX)
    p_axis(ax)


def draw(data):
    global DEPTH_FLOOR
    DEPTH_FLOOR = min(r["p99_depth"] for k in ("e_depth", "f_depth") for r in data[k])
    style.apply()
    fig = plt.figure(figsize=(style.W2, H * style.MM))
    # Both rows have the same panel height (38 mm) and the vertical grid of Figs 2 and 4; e sits on the column of b.
    ax_a = mc.axes_mm(fig, H, 15, 64, 77, 38)
    ax_b = mc.axes_mm(fig, H, 104, 64, 77, 38)
    xs = (15, 60, 104, 149.5)
    ax_c, ax_d, ax_e, ax_f = (mc.axes_mm(fig, H, x, 10, 31.5, 38) for x in xs)

    meta_a = data["a_metadata"][0]; meta_b = data["b_metadata"][0]
    centre = meta_b["p"]
    survival(ax_a, data["a_survival"], meta_a)
    mc.title(ax_a, f"gross, $p$ = {mc.pct_label(centre)}, single path")
    width(ax_b, data["b_width"], meta_b, data["b_reference"][0])
    mc.title(ax_b, f"gross, $p$ = {mc.pct_label(centre)}, {meta_b['shots']:,} common shots")
    for ax, key in ((ax_c, "c_accuracy"), (ax_d, "d_accuracy")):
        accuracy(ax, data[key]); mc.title(ax, CODE_NAME[data[key][0]["code"]])
        ax.set_ylabel("Logical failure rate per round")
    for ax, key in ((ax_e, "e_depth"), (ax_f, "f_depth")):
        depth(ax, data[key]); mc.title(ax, CODE_NAME[data[key][0]["code"]])
    # e and f share one y range (same limits and decades), so only e carries the label.
    assert ax_e.get_ylim() == ax_f.get_ylim()
    ax_e.set_ylabel("99th-percentile depth\n(iterations)")
    for ax, s in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "abcdef"):
        mc.letter(ax, s, dx=-24 if s != "f" else -14)
    handles = [Line2D([], [], label=m, **mc.mstyle(m)) for m in METHODS]
    mc.fig_legend(fig, handles, H)
    mc.QA.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig, json_out=mc.QA / f"{STEM}_S4_alignment.json",
        panel_ids=list("abcdef"), row_groups=[list("ab"), list("cdef")],
        column_groups=[], require_panel_labels=True, strict=True,
        exemptions=[dict(panels=list("cdef"), checks=["horizontal-gutter"],
                         reason="Preserve the existing house grid: lower-row gutters reserve different widths for axis labels.")],
    )
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round")
    args = ap.parse_args()
    data = compute_data(); export(data)
    print(STEM, mc.save(draw(data), STEM, args.round))


if __name__ == "__main__":
    main()
