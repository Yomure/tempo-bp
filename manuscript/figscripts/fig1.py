#!/usr/bin/env python3
"""S2b-r2 Fig. 1: memory gain and the certified temporal channel.

Use --freeze-data to refresh the figure tables from saved E1 summaries,
the E2b per-shot growth export and the certified temporal-channel receipts.
No simulation or decoder call is run here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import NullLocator, FuncFormatter
import numpy as np
from scipy.stats import beta

import style
from audit_panel_alignment import require_matplotlib_panel_alignment

MANUSCRIPT = Path(__file__).resolve().parents[1]
ROOT = MANUSCRIPT.parent
DATA = MANUSCRIPT / "figures/data"
OUT = MANUSCRIPT / "figures"
QA = OUT / "qa/s2d"
GROWTH_SOURCE = ROOT / "research/loop_gain_population/results/per_shot_growth_gross.csv"
GROWTH_GATE = ROOT / "research/loop_gain_population/validation/growth_gate.json"


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def write_csv(path, records):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def decade_label(value, pos):
    assert value > 0
    exponent = int(round(np.log10(value)))
    return "10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def freeze_data():
    """Record all plotted values and the precise marker-classification rule."""
    population = rows(ROOT / "research/mechanism_population/results/server_snapshot/analysis/population.csv")
    medians = json.loads((DATA / "fig1_e1_medians.json").read_text())
    lookup = {(r["experiment"], r["arm"]): r for r in medians}
    selected = []
    for r in population:
        if r["code"] != "bb144" or r["experiment"] not in ("uniform", "map", "map_confirm"):
            continue
        if r["arm"] == "relay_interval":
            continue
        m = lookup[r["experiment"], r["arm"]]
        assert m["raw_sha256"] == r["raw_sha256"]
        assert m["n"] == int(r["shots"]) and m["cap"] == int(r["cap"])
        assert m["n_converged"] == int(r["shots"]) - int(r["not_converged"])
        failure_runaway = int(r["failures_with_runaway"])
        failures = int(r["failures"])
        assert 0 <= failure_runaway <= failures
        n=int(r["shots"])
        cp_low=0. if failures==0 else float(beta.ppf(.025,failures,n-failures+1))
        cp_high=1. if failures==n else float(beta.ppf(.975,failures+1,n-failures))
        selected.append(dict(experiment=r["experiment"], arm=r["arm"],
            gamma=r["gamma"], n=int(r["shots"]), cap=int(r["cap"]),
            failures=failures, failure_rate=float(r["failures_rate"]),
            ci_low=cp_low, ci_high=cp_high,
            wilson_low=float(r["failures_wilson_low"]),wilson_high=float(r["failures_wilson_high"]),physical_p=float(r["physical_p"]),
            failures_with_runaway=failure_runaway,
            failure_runaway_fraction=failure_runaway / failures,
            filled_marker=failure_runaway * 2 >= failures,
            n_converged=m["n_converged"], iter_median=m["iter_median"],
            init_gamma_min=r["init_gamma_min"], init_gamma_max=r["init_gamma_max"],
            raw_sha256=r["raw_sha256"], cohort_sha256=r["cohort_sha256"],
            sample_seed=r["sample_seed"]))
    write_csv(DATA / "fig1_population.csv", selected)
    # Panel b: every unconverged gross-code trajectory at gamma >= 0, using
    # the amplitude metric max.  The hash is the one recorded by the E2b gate;
    # no value is copied from prose.
    gate = json.loads(GROWTH_GATE.read_text())
    assert hashlib.sha256(GROWTH_SOURCE.read_bytes()).hexdigest() == gate["result_hashes"]["per_shot_growth_gross.csv"]
    source = [r for r in rows(GROWTH_SOURCE)
              if r["metric"] == "max" and float(r["gamma"]) >= 0]
    assert source and all(r["code"] == "bb144" for r in source)
    assert all(r["target_valid"] == "0" for r in source)
    branch = [r for r in rows(ROOT / "research/loop_gain_population/results/growth_branch.csv")
              if r["metric"] == "max"]
    thresholds = {float(r["threshold"]) for r in branch}
    assert thresholds == {1e-3}
    threshold = thresholds.pop()
    assert all((r["growing"] == "1") == (float(r["rate"]) > threshold)
               for r in source)
    source_rows = []
    rng = np.random.default_rng(20261113)
    plotted = []
    for r in source:
        g, rate = float(r["gamma"]), float(r["rate"])
        assert np.isfinite(rate) and 0 <= g <= .4
        jitter = float(rng.uniform(-.0006, .0006))
        record = dict(code="gross", shot_id=int(r["shot_id"]), gamma=g,
                      metric=r["metric"], rate=rate, growing=r["growing"] == "1",
                      target_valid=int(r["target_valid"]),
                      population_weight=float(r["population_weight"]),
                      jitter=jitter, plotted_gamma=g + jitter, source=str(GROWTH_SOURCE.relative_to(ROOT)))
        source_rows.append(dict(record))
        plotted.append(dict(record))
    write_csv(DATA / "fig1_growth_shots.csv", source_rows)
    write_csv(DATA / "fig1_growth_points.csv", plotted)
    summary = []
    for g in sorted({r["gamma"] for r in plotted}):
        rr = [r for r in plotted if r["gamma"] == g]
        growing = np.asarray([r["rate"] for r in rr if r["growing"]])
        assert growing.size
        q25, q50, q75 = np.quantile(growing, [.25, .5, .75])
        summary.append(dict(gamma=g, n_trajectories=len(rr), n_growing=int(growing.size),
                            median_growth=float(q50), iqr_low=float(q25),
                            iqr_high=float(q75), iqr_width=float(q75 - q25)))
    assert sum(r["n_trajectories"] for r in summary) == len(plotted)
    assert sum(r["n_growing"] for r in summary) == sum(r["growing"] for r in plotted)
    write_csv(DATA / "fig1_growth_summary.csv", summary)
    g = np.linspace(0, .43, 500)
    lam = (1+g+np.sqrt((1+g)**2+4*g))/2
    write_csv(DATA / "fig1_theory.csv", [dict(gamma=x, b=1, lambda_plus=l, log_growth=np.log(l)) for x,l in zip(g,lam)])
    freeze_temporal_data()


def freeze_temporal_data():
    """Read stored certificate rates; use the formula only as a checked reference."""
    base = ROOT / "research/temporal_channel"
    names = {"lp20": "LP20", "mitten540": "Mitten-540", "coset128": "Coset-128",
             "bb144": "gross", "bb72": "[[72,12,6]]", "kasai": "Kasai-96"}
    records = []

    def append(code, T, m, b, source, key, certificate, expected_hash, original):
        # Mark coordinates always come from the saved b, never from the reference law.
        assert np.isfinite(b) and b > 1
        expected_b = m ** (1 / (T + 1))
        error = abs(b - expected_b)
        assert error < 1e-9, (code, T, b, expected_b)
        actual_hash = hashlib.sha256(certificate.read_bytes()).hexdigest()
        assert actual_hash == expected_hash
        with np.load(certificate, allow_pickle=False) as cert:
            assert int(cert["period"]) == T + 1
            assert int(cert["multiplier"]) == m
        offset = 0.0  # Certificate coordinates are never displaced.
        records.append(dict(code=names[code], source_code=code, T=T, m=m,
            b=b, iterations_per_doubling=float(np.log(2) / np.log(b)),
            reference_b=expected_b, b_abs_error=error, within_1e_9=True,
            original_graph=original, marker=style.CODES[names[code]],
            T_offset=offset, plotted_T=T+offset,
            source=str(source.relative_to(ROOT)), source_key=key,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            certificate=str(certificate.relative_to(ROOT)), certificate_sha256=actual_hash))

    for code in ("lp20", "mitten540", "coset128"):
        Ts = (4, 8, 12, 16, 18, 20, 24) if code == "mitten540" else (4, 8, 12, 16, 20, 24)
        for T in Ts:
            source = base / "scan/certificates" / f"{code}_T{T}" / "result.json"
            r = json.loads(source.read_text())
            assert r["code"] == code and r["T"] == T and r["period"] == T + 1
            assert r["exact_period_pass"] and r["positive_seed_min"] > 0
            m = r["multiplier"]
            assert m == (3 if code == "coset128" else 2)
            append(code, T, m, r["b"], source, "b", source.with_name("positive_cycle.npz"),
                   r["certificate_sha256"], False)
    source = base / "marginal/analysis.json"
    originals = {r["code"]: r for r in json.loads(source.read_text())}
    for code, T in (("bb144", 12), ("bb72", 6), ("kasai", 12)):
        r = originals[code]
        assert r["rounds"] == T and [T+1, 2] in r["periodic_relations"]
        append(code, T, 2, r["cone_rate"], source, f"{code}.cone_rate",
               source.parent/r["certificate"], r["certificate_sha256"], True)
    assert len(records) == 22
    write_csv(DATA / "fig1_temporal_channel.csv", records)
    # These are theory lines, separate from the certificate-derived markers.
    lines = [dict(T=float(T), m=m, iterations_per_doubling=float((T+1)*np.log(2)/np.log(m)))
             for m in (2, 3) for T in (min(r["T"] for r in records), max(r["T"] for r in records))]
    write_csv(DATA / "fig1_temporal_theory.csv", lines)
    (QA / "S2d_temporal_validation.json").write_text(json.dumps(dict(
        graphs=22, rebuilt=19, originals=3, tolerance=1e-9,
        maximum_b_absolute_error=max(r["b_abs_error"] for r in records),
        source="stored certificate b / cone_rate; formula used only for validation",
        scope="full strictly positive cone, not sampled signed BP trajectories",
        decoder_calls=0, records=records), indent=2)+"\n")


def schematic(ax):
    """Draw schematic primitives in physical millimetres, without distortion."""
    ax.set(xlim=(0, 29.6), ylim=(0, 43))
    ax.axis("off")
    cx, cy, radius = 13.0, 31.0, 7.3
    angles = np.deg2rad(np.arange(6)*60 + 90)
    points = np.column_stack((cx+radius*np.cos(angles), cy+radius*np.sin(angles)))
    # A short alternating Tanner cycle, with no labels inside nodes.
    ax.plot(*np.vstack((points, points[0])).T, color=style.GREY_LIGHT, lw=.5, zorder=1)
    for i, (x,y) in enumerate(points):
        if i % 2 == 0:
            ax.add_patch(Circle((x,y), .85, facecolor="white",
                edgecolor=style.GREY_DARK, lw=.65, zorder=4))
        else:
            ax.add_patch(Rectangle((x-.65,y-.65),1.3,1.3, facecolor="white",
                edgecolor=style.GREY_MID, lw=.6, zorder=4))
    ax.annotate("variable", xy=points[0], xytext=(2.1, 40.6), fontsize=style.TICK_PT,
        ha="left", arrowprops=dict(arrowstyle="-", color=style.GREY_MID, lw=.4))
    ax.text(.2,36.0,"check",fontsize=style.TICK_PT,ha="left")
    # The returning signal is a 300-degree arc just outside the node ring.  The
    # 60-degree gap at the highlighted node keeps it from reading as a second
    # circle and leaves room for the local gamma self-loop.
    theta = np.linspace(np.deg2rad(120), np.deg2rad(420), 180)
    route = np.column_stack((cx+8.12*np.cos(theta), cy+8.12*np.sin(theta)))
    ax.add_patch(FancyArrowPatch(path=MplPath(route), arrowstyle="->", mutation_scale=5,
        color=style.GREY_MID, lw=.6, zorder=2))
    x,y=points[0]
    loop = MplPath([(x-.5,y+.65),(x-3.7,y+4.8),(x+3.7,y+4.8),(x+.5,y+.65)],
        [MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
    ax.add_patch(FancyArrowPatch(path=loop,arrowstyle="->",mutation_scale=4.5,
        color=style.BLACK,lw=.6,zorder=3))
    ax.text(x+3.1,y+2.2,"γ",va="center",fontsize=style.TICK_PT)
    # Illustrative real poles: all use the same mark; position carries the regime.
    x0,y0,r=10.0,10.3,5.3
    ax.add_patch(Circle((x0,y0),r,fill=False,edgecolor=style.GREY_MID,lw=.5))
    ax.annotate("",xy=(28.4,y0),xytext=(x0-r-1.0,y0),
        arrowprops=dict(arrowstyle="->",color=style.GREY_LIGHT,lw=.5,mutation_scale=5))
    ax.text(2.5, y0+r+1.6, "unit circle", fontsize=style.TICK_PT, color=style.GREY_MID)
    for val,label,xytext in [(.6,"damped",(3.0,3.0)),(1,"marginal",(22.4,18.5)),
                             (1.65,"amplifying",(20.1,3.0))]:
        xx=x0+r*val
        ax.plot(xx,y0,marker="x",color=style.GREY_DARK,ms=3,mew=.7)
        ax.annotate(label,xy=(xx,y0),xytext=xytext,ha="center",va="center",
            fontsize=style.TICK_PT,arrowprops=dict(arrowstyle="-",color=style.GREY_MID,
            lw=.4,shrinkA=2,shrinkB=3))


def gross_tag():
    physical_p={float(r["physical_p"]) for r in rows(DATA/"fig1_population.csv")}
    assert len(physical_p)==1
    return f'gross, p = {100*physical_p.pop():.1f}%'


def law(ax):
    th=rows(DATA / "fig1_theory.csv")
    ax.plot([float(r["gamma"]) for r in th],[float(r["log_growth"]) for r in th],color=style.BLACK,lw=.75)
    ax.axhline(0,color=style.BLACK,lw=.4)
    rr=rows(DATA / "fig1_growth_points.csv")
    for growing,color in ((False,style.GREY_LIGHT),(True,style.GREY_DARK)):
        ss=[r for r in rr if (r["growing"]=="True")==growing]
        ax.scatter([float(r["plotted_gamma"]) for r in ss],[float(r["rate"]) for r in ss],
            s=3.2,facecolor=color,edgecolors="none",alpha=1,zorder=3 if growing else 2)
    assert all((r["growing"]=="True") == (float(r["rate"]) > 1e-3) for r in rr)
    ax.text(.03,1.01,gross_tag(),transform=ax.transAxes,fontsize=style.TICK_PT,va="bottom")
    ax.set(xlim=(-.015,.43),ylim=(-.05,.55),xlabel="Memory strength, γ",ylabel="Growth rate per iteration")
    ax.set_xticks([0,.1,.2,.3,.4]);ax.set_yticks([0,.1,.2,.3,.4,.5])
    ax.text(.11,.39,"exact law",fontsize=style.TICK_PT,color=style.BLACK)
    for yy,color,label in [(.93,style.GREY_DARK,"growing (> 10⁻³)"),(.84,style.GREY_LIGHT,"not growing")]:
        ax.plot(.07,yy,marker="o",ms=2.2,color=color,transform=ax.transAxes,ls="none")
        ax.text(.12,yy,label,transform=ax.transAxes,fontsize=style.TICK_PT,va="center",color=style.GREY_DARK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.1f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.1f}"))


def temporal_channel(ax):
    """Equivalent doubling time of certified positive-cone growth, not a shot fit."""
    for m in (2, 3):
        rr = [r for r in rows(DATA / "fig1_temporal_theory.csv") if int(r["m"]) == m]
        ax.plot([float(r["T"]) for r in rr], [float(r["iterations_per_doubling"]) for r in rr],
                color=style.BLACK, lw=.75, zorder=1)
    data = rows(DATA / "fig1_temporal_channel.csv")
    # Concentric symbols preserve exact certificate coordinates even at T=12.
    marker_sizes = {"gross":8.0,"[[72,12,6]]":5.2,"Kasai-96":6.5,
                    "LP20":5.1,"Mitten-540":3.8,"Coset-128":3.8}
    order={code:i for i,code in enumerate(marker_sizes)}
    for r in sorted(data,key=lambda r:order[r["code"]]):
        original=r["original_graph"]=="True"
        ax.plot(float(r["T"]),float(r["iterations_per_doubling"]),
            marker=style.CODES[r["code"]],ms=marker_sizes[r["code"]],
            mfc="none" if original else style.GREY_DARK,
            mec=style.GREY_DARK if original else "white",mew=.65 if original else .4,
            ls="none",zorder=2+order[r["code"]])
    ax.set(xlim=(0,26),ylim=(0,38),xlabel="Syndrome-extraction rounds, T",
           ylabel="Iterations per doubling\nof belief amplitude")
    ax.set_xticks([0,8,16,24]);ax.set_yticks([0,10,20,30]);ax.yaxis.label.set_linespacing(1.3)
    ax.text(16,24,"m = 2",fontsize=style.TICK_PT)
    ax.text(18,9,"m = 3",fontsize=style.TICK_PT)
    for xx,codes,open_mark in [(.07,["LP20","Mitten-540","Coset-128"],False),
                              (.56,["gross","[[72,12,6]]","Kasai-96"],True)]:
        for yy,code in zip([.95,.86,.77],codes):
            ax.plot(xx,yy,marker=style.CODES[code],ms=3.5,
                mfc="white" if open_mark else style.GREY_DARK,mec=style.GREY_DARK,
                mew=.55,transform=ax.transAxes,ls="none")
            ax.text(xx+.055,yy,code,transform=ax.transAxes,fontsize=style.TICK_PT,va="center")


def uniform_rows(population):
    return sorted([r for r in population if r["experiment"]=="uniform" and r["arm"].startswith("gamma_")],key=lambda r:float(r["gamma"]))


def fail_curve(ax,population):
    rr=uniform_rows(population)
    x=np.array([float(r["gamma"]) for r in rr]);y=np.array([float(r["failure_rate"]) for r in rr])
    lo=np.array([float(r["ci_low"]) for r in rr]);hi=np.array([float(r["ci_high"]) for r in rr])
    ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="-",color=style.GREY_DARK,elinewidth=.5,lw=1)
    for r in rr:
        ax.plot(float(r["gamma"]),float(r["failure_rate"]),marker="o",ms=3,
            mfc=style.GREY_DARK if r["filled_marker"]=="True" else "white",mec=style.GREY_DARK,zorder=3)
    tempo=next(r for r in population if r["experiment"]=="uniform" and r["arm"]=="tempo")
    ax.axhspan(float(tempo["ci_low"]),float(tempo["ci_high"]),facecolor=style.ACCENT_LIGHT,alpha=.5,lw=0)
    ax.axhline(float(tempo["failure_rate"]),color=style.ACCENT,lw=1)
    ax.text(.30,.010,"TEMPO-BP",color=style.ACCENT,fontsize=style.TICK_PT,ha="center")
    ax.text(.03,1.01,gross_tag(),transform=ax.transAxes,fontsize=style.TICK_PT,va="bottom")
    ax.text(.04,.40,"Failed shots above 10¹²",transform=ax.transAxes,fontsize=style.TICK_PT,va="center")
    for xx,filled,label in [(.08,False,"< 50%"),(.57,True,"≥ 50%")]:
        ax.plot(xx,.30,marker="o",ms=3,mfc=style.GREY_DARK if filled else "white",
                mec=style.GREY_DARK,transform=ax.transAxes,ls="none")
        ax.text(xx+.07,.30,label,transform=ax.transAxes,fontsize=style.TICK_PT,va="center")
    best=min(rr,key=lambda r:float(r["failure_rate"]))
    ax.annotate(f'{100*float(best["failure_rate"]):.1f}%',
        xy=(float(best["gamma"]),float(best["failure_rate"])),xytext=(-12,9),
        textcoords="offset points",fontsize=style.TICK_PT,ha="right",
        arrowprops=dict(arrowstyle="-",lw=.4,color=style.GREY_MID))
    ax.set(xlim=(-.33,.53),ylim=(.004,1.2),yscale="log",xlabel="Memory strength, γ",ylabel="Logical failure rate per shot")
    ax.set_xticks([-.2,0,.2,.4]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.1f}"));style.decade_ticks(ax)
    ax.yaxis.set_minor_locator(NullLocator());ax.yaxis.set_major_formatter(FuncFormatter(decade_label))


def tradeoff(ax,population):
    rr=[r for r in uniform_rows(population) if r["iter_median"]]
    for group,color,marker in [("map",style.GREY_LIGHT,"."),("uniform",style.GREY_DARK,"o")]:
        rs=[r for r in population if r["experiment"]==group and r["arm"]!="tempo" and r["iter_median"]]
        if group=="uniform":rs=rr
        x=np.array([float(r["iter_median"]) for r in rs]);y=np.array([float(r["failure_rate"]) for r in rs])
        lo=np.array([float(r["ci_low"]) for r in rs]);hi=np.array([float(r["ci_high"]) for r in rs])
        ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ms=3,
            linestyle="-" if group=="uniform" else "none",elinewidth=.45,lw=.7,zorder=2 if group=="uniform" else 1)
    r=next(r for r in population if r["experiment"]=="uniform" and r["arm"]=="tempo")
    ax.errorbar(float(r["iter_median"]),float(r["failure_rate"]),
        yerr=[[float(r["failure_rate"])-float(r["ci_low"])],[float(r["ci_high"])-float(r["failure_rate"])]],
        color=style.ACCENT,marker="o",ms=3.5,elinewidth=.6,zorder=4)
    ax.text(25,.0072,"TEMPO-BP",color=style.ACCENT,fontsize=style.TICK_PT,va="center")
    # Direction is decreasing x on this arm: -0.2 -> -0.1 -> -0.05 -> 0.
    first,second=rr[:2]
    p0=np.log([float(first["iter_median"]),float(first["failure_rate"])])
    p1=np.log([float(second["iter_median"]),float(second["failure_rate"])])
    tail,tip=np.exp(p0+.40*(p1-p0)),np.exp(p0+.65*(p1-p0))
    ax.annotate("",xy=tip,xytext=tail,
        arrowprops=dict(arrowstyle="->",color=style.GREY_DARK,lw=.65,mutation_scale=5))
    ax.text(240,.31,"γ increasing",fontsize=style.TICK_PT,color=style.GREY_DARK)
    ax.text(155,.17,"disordered",fontsize=style.TICK_PT,color=style.GREY_MID)
    ax.set(xscale="log",yscale="log",xlim=(10,4000),ylim=(.004,1.2),xlabel="Median iterations to converge")
    style.decade_ticks(ax);style.decade_ticks(ax,"x")
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(decade_label));ax.tick_params(axis="y",labelleft=False)


def check_data():
    """Read-only source checks for every numeric export used in Fig. 1."""
    source_population=rows(ROOT/"research/mechanism_population/results/server_snapshot/analysis/population.csv")
    source_lookup={(r["experiment"],r["arm"]):r for r in source_population if r["code"]=="bb144"}
    medians={(r["experiment"],r["arm"]):r for r in json.loads((DATA/"fig1_e1_medians.json").read_text())}
    population=rows(DATA/"fig1_population.csv")
    selected=[r for r in source_population if r["code"]=="bb144" and r["experiment"] in ("uniform","map","map_confirm") and r["arm"]!="relay_interval"]
    assert len(population)==len(selected)
    for r in population:
        src=source_lookup[r["experiment"],r["arm"]]; median=medians[r["experiment"],r["arm"]]
        n,k=int(src["shots"]),int(src["failures"])
        assert int(r["n"])==n and int(r["failures"])==k and int(r["cap"])==int(src["cap"])
        for key in ("gamma","init_gamma_min","init_gamma_max","raw_sha256","cohort_sha256","sample_seed"):
            assert r[key]==str(src[key]),(key,r[key],src[key])
        assert float(r["physical_p"])==float(src["physical_p"])
        assert float(r["failure_rate"])==k/n
        cp_lo=0. if k==0 else beta.ppf(.025,k,n-k+1)
        cp_hi=1. if k==n else beta.ppf(.975,k+1,n-k)
        np.testing.assert_allclose([float(r["ci_low"]),float(r["ci_high"])],[cp_lo,cp_hi],rtol=1e-13)
        assert float(r["wilson_low"])==float(src["failures_wilson_low"])
        assert float(r["wilson_high"])==float(src["failures_wilson_high"])
        runaway=int(src["failures_with_runaway"])
        assert int(r["failures_with_runaway"])==runaway
        assert float(r["failure_runaway_fraction"])==runaway/k
        assert (r["filled_marker"]=="True")== (runaway*2>=k)
        assert int(r["n_converged"])==median["n_converged"]==n-int(src["not_converged"])
        assert r["iter_median"]==("" if median["iter_median"] is None else str(median["iter_median"]))
        assert median["raw_sha256"]==src["raw_sha256"]
    gate=json.loads(GROWTH_GATE.read_text())
    assert hashlib.sha256(GROWTH_SOURCE.read_bytes()).hexdigest()==gate["result_hashes"][GROWTH_SOURCE.name]
    source_growth=[r for r in rows(GROWTH_SOURCE) if r["metric"]=="max" and float(r["gamma"])>=0]
    growth=rows(DATA/"fig1_growth_points.csv")
    assert rows(DATA/"fig1_growth_shots.csv")==growth and len(growth)==len(source_growth)
    threshold={float(r["threshold"]) for r in rows(ROOT/"research/loop_gain_population/results/growth_branch.csv") if r["metric"]=="max"}
    assert len(threshold)==1
    threshold=threshold.pop()
    for r,src in zip(growth,source_growth):
        for key in ("shot_id","gamma","rate","target_valid","population_weight"):
            assert float(r[key])==float(src[key]),(key,r,src)
        assert (r["growing"]=="True")== (src["growing"]=="1")== (float(src["rate"])>threshold)
        assert abs(float(r["jitter"]))<=.0006
        assert float(r["plotted_gamma"])==float(r["gamma"])+float(r["jitter"])
    for r in rows(DATA/"fig1_growth_summary.csv"):
        rs=[v for v in growth if float(v["gamma"])==float(r["gamma"])]
        rates=[float(v["rate"]) for v in rs if v["growing"]=="True"]
        assert int(r["n_trajectories"])==len(rs) and int(r["n_growing"])==len(rates)
        q=np.quantile(rates,[.25,.5,.75])
        np.testing.assert_allclose([float(r["iqr_low"]),float(r["median_growth"]),float(r["iqr_high"])],q,rtol=1e-13)
        assert float(r["iqr_width"])==q[2]-q[0]
    for r in rows(DATA/"fig1_theory.csv"):
        gamma=float(r["gamma"]);lam=(1+gamma+np.sqrt((1+gamma)**2+4*gamma))/2
        assert float(r["b"])==1 and float(r["lambda_plus"])==lam and float(r["log_growth"])==np.log(lam)
    temporal=rows(DATA/"fig1_temporal_channel.csv")
    assert len(temporal)==22
    for r in temporal:
        source=ROOT/r["source"];certificate=ROOT/r["certificate"]
        assert hashlib.sha256(source.read_bytes()).hexdigest()==r["source_sha256"]
        assert hashlib.sha256(certificate.read_bytes()).hexdigest()==r["certificate_sha256"]
        raw=json.loads(source.read_text())
        original=r["original_graph"]=="True"
        b=next(v["cone_rate"] for v in raw if v["code"]==r["source_code"]) if original else raw["b"]
        assert float(r["b"])==b and float(r["iterations_per_doubling"])==np.log(2)/np.log(b)
        T,m=int(r["T"]),int(r["m"])
        assert float(r["T_offset"])==0 and float(r["plotted_T"])==T
        expected=m**(1/(T+1))
        assert float(r["reference_b"])==expected and float(r["b_abs_error"])==abs(b-expected)<1e-9
        assert r["within_1e_9"]=="True" and r["marker"]==style.CODES[r["code"]]
        with np.load(certificate,allow_pickle=False) as z:
            assert int(z["period"])==T+1 and int(z["multiplier"])==m
    for r in rows(DATA/"fig1_temporal_theory.csv"):
        assert float(r["iterations_per_doubling"])==(float(r["T"])+1)*np.log(2)/np.log(int(r["m"]))
    return dict(population=len(population),growth_trajectories=len(growth),certificates=len(temporal),intervals="exact CP")


def build(stem):
    style.apply()
    QA.mkdir(exist_ok=True,parents=True)
    fig=plt.figure(figsize=(style.W2,62*style.MM))
    widths=[29.6,35,35,35];lefts=[5,46.6,93.6,140.6]
    axes={letter:fig.add_axes([left/183,11/62,width/183,43/62],label=letter)
          for letter,left,width in zip("abcd",lefts,widths)}
    schematic(axes["a"]);law(axes["b"])
    population=rows(DATA / "fig1_population.csv")
    temporal_channel(axes["c"]);fail_curve(axes["d"],population)
    for letter,ax in axes.items():
        ax.annotate(letter,xy=(0,1),xycoords="axes fraction",xytext=(-2,4),
            textcoords="offset points",fontsize=style.PANEL_PT,fontweight="bold",va="bottom",ha="right")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=list(axes.values()),panel_ids=list("abcd"),
        row_groups=[list("abcd")],column_groups=[],
        exemptions=[dict(panels=["a"],checks=["panel-width"],reason="Requested schematic-to-plot width ratio 0.8:1; b,c,d have identical widths.")],
        json_out=QA/f"{stem.name}.alignment.json",overlay_svg=QA/f"{stem.name}.alignment.svg",strict=True)
    style.save(fig,str(stem))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--freeze-data",action="store_true")
    ap.add_argument("--tag",default="")
    args=ap.parse_args()
    if args.freeze_data:freeze_data()
    name="fig1"+args.tag
    stem=(QA if args.tag else OUT) / name
    build(stem)
    print(stem)


if __name__=="__main__":main()
