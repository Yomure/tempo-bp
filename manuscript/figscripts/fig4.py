"""Figure 4: empirical convergence times and depth-for-width benchmarks.

Run with python manuscript/figscripts/fig4.py.
All plotted arrays are also exported as CSV; compute_data() reconstructs them
from the benchmark API and checked read-only mechanism loaders.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paperdata as pd
import style
from extra_loaders import fig4_escape, fig4_diversity

OUT = Path(__file__).resolve().parents[1] / "figures"
QA = OUT / "qa" / "s2d"
METHODS = ("TEMPO ensemble", "Relay-BP-5")
CODE_ORDER = ("BB144", "BB72")


def compute_data():
    escape, escape_meta = fig4_escape()
    diversity, tests, diversity_meta = fig4_diversity()
    for r in diversity:
        r["ci_low"], r["ci_high"] = map(float, pd.clopper_pearson(r["failures"], r["shots"]))
        r["plotted_members"] = r["members"] + (-.12 if r["arm"] == "replicas" else .12)
    acc = pd.bb_accuracy()
    points = []
    for code in CODE_ORDER:
        for p in pd.BB_P:
            for method in METHODS:
                cell = acc[(code, p, method)]
                lo, hi = cell.per_round_ci
                points.append(dict(code=code, code_parameters=pd.CODES[code].params,
                                   p=cell.p, p_percent=cell.p * 100, method=method,
                                   shots=cell.shots, failures=cell.failures, rounds=cell.rounds,
                                   rate=cell.rate, per_round=cell.per_round,
                                   ci_low=lo, ci_high=hi, p99_depth=cell.p99_depth,
                                   maximum_iterations=(pd.CODES[code].member_cap if method == "TEMPO ensemble" else pd.RELAY5_CAP),
                                   cohort=cell.cohort, source=cell.source,
                                   depth_source=(pd.METADATA_SOURCES[code] if method == "TEMPO ensemble" else pd.BUDGET_SOURCE)))
    assert len(points) == len(CODE_ORDER) * len(pd.BB_P) * len(METHODS)
    return {"fig4_a_survival": escape,
            "fig4_a_metadata": [escape_meta],
            "fig4_b_width": diversity,
            "fig4_b_tests": tests,
            "fig4_b_metadata": [diversity_meta],
            "fig4_c_depth": [r.copy() for r in points],
            "fig4_d_accuracy": [r.copy() for r in points]}


def export_data(data):
    folder = OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        with (folder / f"{key}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def log_ticks(ax, axis="y"):
    style.decade_ticks(ax, axis)
    superscript = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    def label(x, _):
        if x <= 0:
            return ""
        exponent = int(round(np.log10(x)))
        return "10" + str(exponent).translate(superscript)
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(FuncFormatter(label))
    target.set_minor_locator(NullLocator())


def interval(ax, x, row, *, linestyle="-", open_marker=False, label=None):
    kw = style.method_style(row["method"])
    kw.update(linestyle=linestyle, markerfacecolor="white" if open_marker else kw["color"])
    y = row["per_round"]
    lo, hi = row["ci_low"], row["ci_high"]
    if row["failures"]:
        bars = ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], label=label,
                           elinewidth=0.5, **kw)
        for artist in bars[2]:
            artist.set_alpha(0.6)
        return bars
    # An exact upper bound, with a downward arrow, represents zero failures.
    artist = ax.plot(x, hi, label=label, **kw)
    ax.annotate("", (x, hi / 1.7), (x, hi), arrowprops=dict(arrowstyle="-|>",
                color=kw["color"], lw=0.5, mutation_scale=4))
    return artist


def make_figure(data, revision="final"):
    style.apply()
    fig, grid = plt.subplots(2, 2, figsize=(style.W2, 108 * style.MM))
    axes = grid.ravel()
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.095, top=0.92, wspace=0.24, hspace=0.47)
    for letter, ax in zip("abcd", axes):
        style.panel_letter(ax, letter, dx=-0.02, dy=1.035)

    meta = data["fig4_b_metadata"][0]
    tag = "gross, $p$ = " + pd.pct(meta["p"])
    ax = axes[0]
    ax.set_title(tag,pad=6)
    rows = data["fig4_a_survival"]
    labels = list(dict.fromkeys(r["series"] for r in rows))
    for label in labels[1:]:
        rr = [r for r in rows if r["series"] == label]
        xx = np.array([r["iterations"] for r in rr])
        yy = np.array([r["survival"] for r in rr])
        ax.step(xx, np.where(yy > 0, yy, np.nan), where="post", color=style.GREY_LIGHT,
                lw=0.5, zorder=2)
    rr = [r for r in rows if r["series"] == labels[0]]
    ax.step([r["iterations"] for r in rr], [r["survival"] for r in rr],
            where="post", color=style.ACCENT, lw=1.0, zorder=4)
    ax.set(xscale="log", yscale="log", xlabel="Iterations", ylabel="Fraction not yet converged (zoom)",
           xlim=(10, data["fig4_a_metadata"][0]["cap"]), ylim=(0.003, 1.9))
    log_ticks(ax, "x"); log_ticks(ax)
    ax.text(0.03, 0.06, "single syndromes", transform=ax.transAxes,
            color=style.GREY_MID, fontsize=style.TICK_PT)
    count = data["fig4_a_metadata"][0]["hard_syndromes"]
    ax.text(0.98, 0.97, f"all {count} hard syndromes; {data["fig4_a_metadata"][0]["seeds_per_syndrome"]} seeds each", transform=ax.transAxes,
            ha="right", va="top", color=style.ACCENT, fontsize=style.TICK_PT)

    ax = axes[1]
    ax.set_title(tag,pad=6)
    roster_size = data["fig4_b_metadata"][0]["members"]
    for arm, label, color, marker, ls in [("replicas", "same parameters", style.GREY_MID, "o", "-"),
                                         ("diverse", f"{roster_size} different members", style.ACCENT_DARK, "D", "-")]:
        rr = [r for r in data["fig4_b_width"] if r["arm"] == arm]
        x, y = np.array([r["plotted_members"] for r in rr]), np.array([r["rate"] for r in rr])
        low, high = np.array([r["ci_low"] for r in rr]), np.array([r["ci_high"] for r in rr])
        bars = ax.errorbar(x, y, yerr=[y-low, high-y], color=color, marker=marker, ls=ls,
                    markerfacecolor=color,
                    markersize=3, elinewidth=0.5, label=label)
        for artist in bars[2]:
            artist.set_alpha(0.6)
        label_y = high[-1] * 1.18 if arm == "replicas" else low[-1] / 1.03
        ax.annotate(label, (x[-1], y[-1]), (x[-1] + 0.2, label_y),
                    color=color, fontsize=style.TICK_PT,
                    ha="right", va="bottom" if arm == "replicas" else "top")
    ax.set(xlabel="Parallel members, $S$", ylabel="Logical failure rate per shot", yscale="log",
           xlim=(0.5, roster_size + 0.5), ylim=(0.002, 0.02))
    ax.set_xticks([1, 5, 10, roster_size])
    ax.set_yticks([0.002, 0.005, 0.01, 0.02])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    cap = data["fig4_b_metadata"][0]["cap_per_member"]
    ax.text(0.97, 0.94, f"{cap:,} iterations/member", ha="right", va="top",
            transform=ax.transAxes, fontsize=style.TICK_PT, color=style.GREY_DARK)

    ax = axes[2]
    points = data["fig4_c_depth"]
    for code in CODE_ORDER:
        for p in pd.BB_P:
            pair = {r["method"]: r for r in points if r["code"] == code and r["p"] == p}
            relay, ensemble = pair["Relay-BP-5"], pair["TEMPO ensemble"]
            rightward = ensemble["p99_depth"] > relay["p99_depth"]
            ax.annotate("", (ensemble["p99_depth"], ensemble["per_round"]),
                        (relay["p99_depth"], relay["per_round"]),
                        arrowprops=dict(arrowstyle="-|>", color=style.GREY_MID, lw=0.5,
                                        mutation_scale=4.2, shrinkA=0.6 if rightward else 1.8,
                                        shrinkB=0.6 if rightward else 1.8,
                                        connectionstyle="arc3,rad=0"),
                        zorder=8 if rightward else 2)
            # Attach each label to a pair without displacing either measurement.
            mx=np.sqrt(ensemble["p99_depth"]*relay["p99_depth"])
            my=np.sqrt(ensemble["per_round"]*relay["per_round"])
            if code=="BB72" and p>min(pd.BB_P):
                label_point=(min(ensemble["p99_depth"],relay["p99_depth"]),my)
                offset=(-12,1.5) if p==pd.BB_P[-2] else (-6,0);ha="right"
            else:
                label_point=(mx,my)
                offset=(0,7 if code=="BB144" and p==min(pd.BB_P) else -9);ha="center"
            ax.annotate(f"$p$ = {p * 100:.1f}%",label_point,
                        xytext=offset,textcoords="offset points",ha=ha,va="center",
                        fontsize=style.TICK_PT,color=style.GREY_MID)
            for row in (relay, ensemble):
                interval(ax, row["p99_depth"], row, linestyle="none", open_marker=code == "BB72")
    ax.set(xscale="log", yscale="log", xlabel="99th-percentile depth (iterations)",
           ylabel="Logical failure rate per round",
           xlim=(min(r["p99_depth"] for r in points) / 1.3, pd.RELAY5_CAP * 1.45),
           ylim=(1e-6, 0.07))
    log_ticks(ax, "x"); log_ticks(ax)
    caps = [pd.CODES["BB144"].member_cap,pd.CODES["BB72"].member_cap,pd.RELAY5_CAP]
    for cap in caps:
        ax.axvline(cap,ymax=.20,color=style.GREY_LIGHT,lw=.7,zorder=0)
        ax.annotate(f"{cap:,}",(cap,.03),xycoords=ax.get_xaxis_transform(),
                    xytext=(-3,0),textcoords="offset points",rotation=90,
                    ha="right",va="bottom",fontsize=style.TICK_PT,color=style.GREY_MID)
    ax.text(.74,.03,"iteration limits",transform=ax.transAxes,ha="center",va="bottom",
            fontsize=style.TICK_PT,color=style.GREY_MID)
    code_handles=[Line2D([],[],color=style.GREY_DARK,marker="o",ls="none",label="gross (filled)"),
                  Line2D([],[],color=style.GREY_DARK,marker="o",markerfacecolor="white",
                         ls="none",label="[[72,12,6]] (open)")]
    ax.legend(handles=code_handles,loc="upper left",borderpad=0,handletextpad=.5)

    ax = axes[3]
    for code in CODE_ORDER:
        for method in METHODS:
            rr = [r for r in data["fig4_d_accuracy"] if r["code"] == code and r["method"] == method]
            kw = style.method_style(method)
            kw.update(linestyle="-", marker=None)
            ax.plot([r["p_percent"] for r in rr], [r["per_round"] for r in rr], **kw)
            for row in rr:
                interval(ax, row["p_percent"], row, linestyle="none", open_marker=code == "BB72")
        rr = [r for r in data["fig4_d_accuracy"] if r["code"] == code]
        if code == "BB72":
            ax.text(0.34, 0.025, pd.CODES[code].params, color=style.GREY_DARK,
                    fontsize=style.TICK_PT, ha="center")
        else:
            ax.text(0.5, 0.00027, "gross", color=style.GREY_DARK,
                    fontsize=style.TICK_PT, ha="center")
    ax.set(xlabel="Physical error rate, $p$ (%)", ylabel="Logical failure rate per round", yscale="log",
           xlim=(min(pd.BB_P)*100 - 0.025, max(pd.BB_P)*100 + 0.025), ylim=(1e-6, 0.07))
    ax.set_xticks(np.asarray(pd.BB_P) * 100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
    log_ticks(ax)
    handles = [Line2D([], [], label=method, **style.method_style(method)) for method in METHODS]
    ax.legend(handles=code_handles,loc="lower right",borderpad=0,handletextpad=.5)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=2,
               borderaxespad=0, borderpad=0, handlelength=1.5, columnspacing=1.4)
    # Final physical plot-area checks precede every export. The existing house
    # style remains authoritative; this helper records geometry only.
    from audit_panel_alignment import require_matplotlib_panel_alignment
    QA.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(fig, json_out=QA / f"fig4_{revision}_alignment.json",
                                      overlay_svg=QA / f"fig4_{revision}_alignment.svg",
                                      require_panel_labels=True, strict=True)
    stem = OUT / "fig4" if revision == "final" else QA / f"fig4_{revision}"
    style.save(fig, str(stem))
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default="final", help="Save an inspection pass in figures/qa")
    args = parser.parse_args()
    data = compute_data()
    export_data(data)
    make_figure(data, args.revision)


if __name__ == "__main__":
    main()
