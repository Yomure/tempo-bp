#!/usr/bin/env python3
"""E2b growth-branch and candidate-channel analysis from saved traces only.

This script reads the same raw arrays as analyze_traces.py.  It does not call a
decoder or sampler and does not alter the pre-existing E2 tables.  It writes:

  results/growth_branch.csv
  results/growth_branch_hist.csv
  results/candidate_rates.csv
  results/candidate_assignment.csv
  results/unexplained_clusters.csv
  results/below_zero_growth.csv
  results/per_shot_growth_gross.csv
  results/per_shot_growth_coset128.csv
  results/per_shot_growth_lp20.csv

The primary "growing" threshold is rate > 0.001 per iteration on the late
three-quarter-to-end secant; sensitivity fractions at other thresholds are
reported in the same row.  Candidate assignments are descriptive nearest-rate
labels, not proofs that a trajectory lies on a certified channel.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_traces as at  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODES = ["bb144", "bb72", "lp20", "kasai", "mitten540", "coset128"]
GAMMAS = [-.3, -.2, -.15, -.1, -.075, -.05, -.03, -.02, -.01, 0., .0125, .025,
          .05, .075, .1, .15, .2, .3, .4]
THRESHOLDS = [5e-4, 1e-3, 2e-3, 5e-3]
PRIMARY_THRESHOLD = 1e-3
HIST_WIDTH = .005
CLUSTER_WIDTH = .01
MIN_CLUSTER_SHOTS = 5
UNIT_RAY = {"bb144": -1/38, "bb72": -1/20, "lp20": -1/62, "kasai": -1/38,
            "mitten540": -1/56, "coset128": -1/25}
TEMPORAL = {
    "bb144": [("channel_b_temporal_positive_cone", math.log(2)/13)],
    "bb72": [("channel_b_temporal_positive_cone", math.log(2)/7)],
    "kasai": [("channel_b_temporal_positive_cone", math.log(2)/13)],
    "lp20": [("channel_b_temporal_positive_cone", math.log(2)/21)],
    "mitten540": [("channel_b_temporal_positive_cone", math.log(2)/19)],
    "coset128": [("channel_b_temporal_positive_cone", math.log(3)/13),
                 ("channel_b_temporal_signed_orbit", math.log(2)/13)],
}
CERTIFIED_01 = {"lp20": [("channel_b_certified_gamma_0.1", math.log(1.2207))],
                "mitten540": [("channel_b_certified_gamma_0.1", math.log(1.2241))]}
PER_SHOT = {"bb144": "per_shot_growth_gross.csv",
            "coset128": "per_shot_growth_coset128.csv",
            "lp20": "per_shot_growth_lp20.csv"}

DEFS = {
    "code": "code identifier",
    "arm": "uniform-gamma arm",
    "gamma": "uniform memory strength",
    "metric": "max=max over free variables of abs(R); median=median over free variables of abs(R)",
    "sample_n": "number of shot records in the arm",
    "cap": "target iteration cap",
    "seed": "Stim common-syndrome sample seed",
    "decoder_seed": "decoder initialization seed",
    "selection": "diagnostic shot-selection rule",
    "source": "input provenance recorded by runner",
    "weighting": "population weighting rule",
    "n_target_nonconverged": "shots nonconverged at target cap",
    "n_rate_available": "target-nonconverged shots with a late-time rate estimate",
    "n_rate_missing": "target-nonconverged shots without a late-time rate estimate",
    "n_growing": "target-nonconverged rated shots with late-time rate above threshold",
    "threshold": "primary growing threshold in log-amplitude per iteration",
    "fraction_growing": "n_growing divided by n_rate_available (IPW weighted)",
    "fraction_growing_all_unconverged": "n_growing divided by all n_target_nonconverged; rate-missing shots remain in denominator",
    "fraction_growing_t0.0005": "IPW fraction with rate above 0.0005",
    "fraction_growing_t0.001": "IPW fraction with rate above 0.001 (primary)",
    "fraction_growing_t0.002": "IPW fraction with rate above 0.002",
    "fraction_growing_t0.005": "IPW fraction with rate above 0.005",
    "growing_mean": "IPW mean rate within the growing branch",
    "growing_p01": "1st percentile of rate within growing branch",
    "growing_p25": "25th percentile of rate within growing branch",
    "growing_median": "median rate within growing branch",
    "growing_p75": "75th percentile of rate within growing branch",
    "growing_p99": "99th percentile of rate within growing branch",
    "growing_iqr": "growing_p75 minus growing_p25",
    "growing_min": "minimum rate within growing branch",
    "growing_max": "maximum rate within growing branch",
    "n_stable_growing": "growing shots whose two late windows differ within the curve tolerance",
    "n_other": "growing shots whose nearest candidate residual exceeds that candidate's tolerance",
    "n_unexplained_clusters": "number of clustered unexplained rate groups meeting the stated minimum count",
    "candidate": "nearest-rate candidate label, or other",
    "candidate_rate": "candidate log growth rate; empty for other",
    "candidate_kind": "channel_a=tied minimum quadratic root; channel_b=temporal/certified rate",
    "n_assigned": "growing shots for which this candidate is nearest (for other: no candidate within tolerance)",
    "fraction_of_growing": "n_assigned divided by n_growing",
    "residual_median": "median of observed rate minus candidate rate for assigned shots",
    "residual_p90": "90th percentile of absolute residual for assigned shots",
    "residual_max": "maximum absolute residual for assigned shots",
    "matching_tolerance": "absolute tolerance max(0.001, 0.05*max(candidate rate,0)) for a match",
    "rate_center": "IPW mean rate of the unexplained cluster",
    "rate_low": "lower histogram edge of the unexplained cluster",
    "rate_high": "upper histogram edge of the unexplained cluster",
    "n_shots": "raw number of shots in the unexplained cluster",
    "cluster_width": "histogram bin width used to group contiguous unexplained rates",
    "nearest_candidate": "nearest candidate label to the cluster or shot",
    "nearest_candidate_rate": "nearest candidate rate",
    "abs_residual": "absolute difference between observed rate and nearest candidate rate",
    "nearest_tolerance": "tolerance of the nearest candidate",
    "unit_ray_gamma0": "exact temporal unit-ray gamma for this code from T3",
    "gamma_minus_unit_ray": "gamma minus the code's unit-ray gamma",
    "near_unit_ray": "1 if |gamma-gamma0| <= 0.005",
    "rate_median_all_rated": "median rate over all rated unconverged shots",
    "rated_weight_sum": "sum of population weights over rated unconverged shots",
    "growing_weight_sum": "sum of population weights over the growing branch",
    "shot_id": "zero-based shot identifier in the common cohort",
    "target_valid": "complete local target-cap result: 1=converged, 0=nonconverged",
    "trace_valid": "diagnostic trace returned syndrome-valid convergence",
    "diagnostic_stopped": "diagnostic safety stop before target cap",
    "population_weight": "inverse diagnostic selection probability; 1 for an unstratified prefix",
    "rate": "late quarter-to-end log-amplitude secant rate per iteration",
    "growing": "1 if rate > 0.001",
    "amplitude_window1": "selected amplitude at the half-time checkpoint",
    "amplitude_window2": "selected amplitude at the three-quarter-time checkpoint",
    "window1_start": "actual recorded iteration of amplitude_window1",
    "window2_start": "actual recorded iteration of amplitude_window2",
    "end_iteration": "last finite positive recorded amplitude iteration",
    "matched_candidate": "candidate label if the nearest candidate residual lies within tolerance; otherwise other",
    "requested_metric": "metric requested for a per-shot panel row",
    "rate_bin_low": "lower edge of the fine histogram bin",
    "rate_bin_high": "upper edge of the fine histogram bin",
    "count": "raw number of growing shots in the bin",
    "weighted_count": "sum of population weights in the bin",
    "fraction_of_growing": "weighted bin mass divided by weighted growing mass",
    "definition": "short provenance of the candidate rate",
}


def fmt_gamma(g):
    return f"{g:+.4f}"


def candidate_rows(code, gamma):
    out = []
    a = at.predicted_rate(gamma, 1.)
    if np.isfinite(a):
        out.append(("channel_a_tied_minimum", float(a), "channel_a",
                    "larger real root of lambda^2-(1+gamma)lambda-gamma=0"))
    if abs(gamma) < 1e-15:
        for label, rate in TEMPORAL[code]:
            out.append((label, float(rate), "channel_b",
                        "certified plain-BP temporal growth factor at gamma=0"))
    if abs(gamma - .1) < 1e-15 and code in CERTIFIED_01:
        for label, rate in CERTIFIED_01[code]:
            out.append((label, float(rate), "channel_b",
                        "certified gamma=0.1 growth factor from T2"))
    return out


def tolerance(candidate):
    return max(.001, .05 * max(candidate, 0.))


def weighted_mean(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    return float(np.average(values, weights=weights)) if len(values) else math.nan


def quantile(values, weights, q):
    return at.weighted_quantile(values, weights, q)


def load_rows(directory, meta):
    """Load only rate/checkpoint fields; no tail or ACF computation."""
    b = 1.
    pred = at.predicted_rate(meta["gamma"], b)
    rows = []
    for path in sorted(directory.glob("trace*.npz")):
        with np.load(path, allow_pickle=False) as z:
            ids = z["shot_id"]
            n = len(ids)
            valid = z["valid"].astype(bool)
            stopped = at._field(z, "diagnostic_stopped", n, False).astype(bool)
            nonfinite = at._field(z, "nonfinite", n, False).astype(bool)
            iterations = z["iterations"]
            target = (z["target_valid"].astype(int) if "target_valid" in z
                      else z["cohort_valid_at3000"].astype(int))
            weights = at._field(z, "population_weight", n, 1.).astype(float)
            e1 = at._field(z, "e1_valid_at3000", n, -1).astype(int)
            for i, sid in enumerate(ids):
                for metric in ("max", "median"):
                    trace = z["trace_" + metric][i]
                    r = at.estimate_rate(trace, pred)
                    rows.append(dict(
                        shot_id=int(sid), metric=metric,
                        target_valid=int(target[i]), trace_valid=int(valid[i]),
                        diagnostic_stopped=int(stopped[i]),
                        nonfinite=int(nonfinite[i]), iterations=int(iterations[i]),
                        population_weight=float(weights[i]), e1_valid=int(e1[i]),
                        **r))
    return rows


def summary_row(meta, metric, rows):
    nonconv = [r for r in rows if r["metric"] == metric and r["target_valid"] == 0]
    rated = [r for r in nonconv if not r["trace_valid"] and np.isfinite(r["rate"])]
    rates = np.array([r["rate"] for r in rated], float)
    weights = np.array([r["population_weight"] for r in rated], float)
    growing = rates > PRIMARY_THRESHOLD
    grow_rates = rates[growing]
    grow_weights = weights[growing]
    cands = candidate_rows(meta["code"], float(meta["gamma"]))
    assignments = []
    for r in rated:
        if not cands:
            assignments.append(("other", math.nan, False))
            continue
        label, c, kind, _ = min(cands, key=lambda item: abs(r["rate"] - item[1]))
        tol = tolerance(c)
        if abs(r["rate"] - c) <= tol:
            assignments.append((label, c, True))
        else:
            assignments.append(("other", c, False))
    other = [r for r, (lab, c, ok) in zip(rated, assignments)
             if r["rate"] > PRIMARY_THRESHOLD and lab == "other"]
    clusters = cluster_unexplained(other, grow_weights, cands)
    context = {k: meta.get(k, "") for k in
               ("code", "arm", "gamma", "sample_n", "cap", "seed", "decoder_seed",
                "selection", "source", "weighting")}
    context["gamma"] = float(meta["gamma"])
    row = dict(context, metric=metric,
               n_target_nonconverged=len(nonconv), n_rate_available=len(rated),
               n_rate_missing=len(nonconv) - len(rated), n_growing=int(growing.sum()),
               threshold=PRIMARY_THRESHOLD,
               fraction_growing=weighted_mean(growing, weights) if len(rated) else math.nan,
               fraction_growing_all_unconverged=(float(growing.sum()) / len(nonconv)
                                                 if len(nonconv) else math.nan),
               n_stable_growing=int(sum(r["stable"] and r["rate"] > PRIMARY_THRESHOLD for r in rated)),
               n_other=len(other), n_unexplained_clusters=len(clusters),
               rated_weight_sum=float(np.sum(weights)) if len(rated) else math.nan,
               growing_weight_sum=float(np.sum(grow_weights)) if len(grow_weights) else math.nan)
    for t in THRESHOLDS:
        row["fraction_growing_t" + f"{t:g}"] = (weighted_mean(rates > t, weights)
                                                 if len(rated) else math.nan)
    if len(grow_rates):
        q = {label: quantile(grow_rates, grow_weights, qq)
             for label, qq in (("p01", .01), ("p25", .25), ("median", .5),
                               ("p75", .75), ("p99", .99))}
        row.update(growing_mean=weighted_mean(grow_rates, grow_weights),
                   growing_min=float(np.min(grow_rates)),
                   growing_max=float(np.max(grow_rates)),
                   **{"growing_" + k: v for k, v in q.items()},
                   growing_iqr=q["p75"] - q["p25"])
    else:
        for k in ("growing_mean", "growing_p01", "growing_p25", "growing_median",
                  "growing_p75", "growing_p99", "growing_iqr", "growing_min",
                  "growing_max"):
            row[k] = math.nan
    return row, rated, growing, weights, cands, assignments, clusters


def cluster_unexplained(other_rows, growing_weights, cands):
    if not other_rows:
        return []
    rates = np.array([r["rate"] for r in other_rows], float)
    weights = np.array([r["population_weight"] for r in other_rows], float)
    order = np.argsort(rates)
    rates, weights = rates[order], weights[order]
    bins = {}
    for r, w in zip(rates, weights):
        key = int(math.floor(r / CLUSTER_WIDTH))
        bins.setdefault(key, []).append((r, w))
    keys = sorted(bins)
    groups, current = [], [keys[0]]
    for key in keys[1:]:
        if key <= current[-1] + 1:
            current.append(key)
        else:
            groups.append(current)
            current = [key]
    groups.append(current)
    result = []
    total_weight = float(np.sum(growing_weights)) if len(growing_weights) else math.nan
    for group in groups:
        vals = [v for k in group for v in bins[k]]
        count = len(vals)
        if count < MIN_CLUSTER_SHOTS:
            continue
        rr = np.array([v[0] for v in vals], float)
        ww = np.array([v[1] for v in vals], float)
        center = weighted_mean(rr, ww)
        nearest_label, nearest_rate, nearest_tol = None, math.nan, math.nan
        if cands:
            nearest_label, nearest_rate, _, _ = min(cands, key=lambda item: abs(center - item[1]))
            nearest_tol = tolerance(nearest_rate)
            if abs(center - nearest_rate) <= nearest_tol:
                continue
        result.append(dict(rate_center=center, rate_low=group[0] * CLUSTER_WIDTH,
                           rate_high=(group[-1] + 1) * CLUSTER_WIDTH,
                           n_shots=count, cluster_width=CLUSTER_WIDTH,
                           nearest_candidate=nearest_label or "none",
                           nearest_candidate_rate=nearest_rate,
                           abs_residual=abs(center - nearest_rate) if np.isfinite(nearest_rate) else math.nan,
                           nearest_tolerance=nearest_tol,
                           fraction_of_growing=float(np.sum(ww) / total_weight) if total_weight else math.nan))
    return result


def write_csv(path, rows, defs=DEFS):
    path = Path(path)
    if not rows:
        path.write_text("# No eligible observations; no data rows.\n", encoding="utf-8")
        return
    keys = list(rows[0])
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    missing = [key for key in keys if key not in defs]
    if missing:
        raise ValueError(f"Missing CSV column definitions: {missing}")
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# E2b growth-branch diagnostics; mechanism only, no benchmark-table changes.\n")
        f.write("# Empty numeric fields denote unavailable/not applicable, never zero.\n")
        f.write("# Fractions use population_weight where stated; n counts actual observed shots.\n")
        for key in keys:
            f.write(f"# {key}: {defs[key]}\n")
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                        for k, v in row.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--codes", nargs="+", choices=CODES, default=CODES)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, hist, cand_rows, assign_rows, cluster_rows, below = [], [], [], [], [], []
    per_shot = {code: [] for code in PER_SHOT}
    for code in args.codes:
        for gamma in GAMMAS:
            folder = args.raw / code / ("gamma_" + fmt_gamma(gamma))
            meta_path = folder / "metadata.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            if not meta.get("complete") or not meta.get("local_target_verified"):
                continue
            rows = load_rows(folder, meta)
            if not rows:
                continue
            for metric in ("max", "median"):
                row, rated, growing_mask, weights, cands, assignments, clusters = summary_row(meta, metric, rows)
                summary.append(row)
                grow_rates = np.array([r["rate"] for r, g in zip(rated, growing_mask) if g], float)
                grow_weights = np.array([r["population_weight"] for r, g in zip(rated, growing_mask) if g], float)
                if len(grow_rates):
                    low = math.floor(float(np.min(grow_rates)) / HIST_WIDTH) * HIST_WIDTH
                    high = math.ceil(float(np.max(grow_rates)) / HIST_WIDTH) * HIST_WIDTH
                    if high <= low:
                        high = low + HIST_WIDTH
                    edges = np.arange(low, high + HIST_WIDTH * .5, HIST_WIDTH)
                    counts, _ = np.histogram(grow_rates, bins=edges)
                    wcounts, _ = np.histogram(grow_rates, bins=edges, weights=grow_weights)
                    total_w = float(np.sum(grow_weights))
                    for i, count in enumerate(counts):
                        if count:
                            hist.append(dict(code=code, gamma=gamma, metric=metric,
                                             rate_bin_low=float(edges[i]), rate_bin_high=float(edges[i + 1]),
                                             count=int(count), weighted_count=float(wcounts[i]),
                                             fraction_of_growing=float(wcounts[i] / total_w) if total_w else math.nan))
                # Candidate definitions and assignment shares.
                for label, rate, kind, definition in cands:
                    matched = [(r, a) for r, a in zip(rated, assignments)
                               if a[0] == label and r["rate"] > PRIMARY_THRESHOLD]
                    residual = np.array([r["rate"] - rate for r, _ in matched], float)
                    assign_rows.append(dict(code=code, gamma=gamma, metric=metric, candidate=label,
                                            candidate_rate=rate, candidate_kind=kind,
                                            n_assigned=len(matched),
                                            fraction_of_growing=(len(matched) / row["n_growing"] if row["n_growing"] else math.nan),
                                            residual_median=float(np.median(residual)) if len(residual) else math.nan,
                                            residual_p90=float(np.quantile(np.abs(residual), .9)) if len(residual) else math.nan,
                                            residual_max=float(np.max(np.abs(residual))) if len(residual) else math.nan,
                                            matching_tolerance=tolerance(rate), definition=definition))
                    cand_rows.append(dict(code=code, gamma=gamma, metric=metric, candidate=label,
                                          candidate_rate=rate, candidate_kind=kind, definition=definition,
                                          matching_tolerance=tolerance(rate)))
                other_matched = [(r, a[1]) for r, a in zip(rated, assignments)
                                 if r["rate"] > PRIMARY_THRESHOLD and a[0] == "other"]
                if other_matched:
                    ore = np.array([r["rate"] - c for r, c in other_matched], float)
                    assign_rows.append(dict(code=code, gamma=gamma, metric=metric, candidate="other",
                                            candidate_rate=math.nan, candidate_kind="other",
                                            n_assigned=len(other_matched),
                                            fraction_of_growing=(len(other_matched) / row["n_growing"] if row["n_growing"] else math.nan),
                                            residual_median=float(np.median(ore)),
                                            residual_p90=float(np.quantile(np.abs(ore), .9)),
                                            residual_max=float(np.max(np.abs(ore))),
                                            matching_tolerance=math.nan,
                                            definition="no available candidate lies within its stated tolerance"))
                for cl in clusters:
                    cluster_rows.append(dict(code=code, gamma=gamma, metric=metric,
                                             n_shots=cl["n_shots"], rate_low=cl["rate_low"],
                                             rate_high=cl["rate_high"], rate_center=cl["rate_center"],
                                             cluster_width=cl["cluster_width"],
                                             fraction_of_growing=cl["fraction_of_growing"],
                                             nearest_candidate=cl["nearest_candidate"],
                                             nearest_candidate_rate=cl["nearest_candidate_rate"],
                                             abs_residual=cl["abs_residual"],
                                             nearest_tolerance=cl["nearest_tolerance"],
                                             unit_ray_gamma0=UNIT_RAY[code],
                                             gamma_minus_unit_ray=gamma - UNIT_RAY[code],
                                             near_unit_ray=int(abs(gamma - UNIT_RAY[code]) <= .005)))
                if code in PER_SHOT:
                    for r, (label, c, ok) in zip(rated, assignments):
                        per_shot[code].append(dict(
                            code=code, shot_id=r["shot_id"], gamma=gamma, metric=metric,
                            rate=r["rate"], growing=int(r["rate"] > PRIMARY_THRESHOLD),
                            amplitude_window1=r["amp_window1"], amplitude_window2=r["amp_window2"],
                            window1_start=r["window1_start"], window2_start=r["window2_start"],
                            end_iteration=r["end_iteration"], target_valid=r["target_valid"],
                            population_weight=r["population_weight"],
                            nearest_candidate=label if ok else "other",
                            nearest_candidate_rate=c,
                            abs_residual=abs(r["rate"] - c) if np.isfinite(c) else math.nan,
                            matched_candidate=label if ok else "other"))
            # below-zero comparison for this arm, both metrics
            if gamma in (-.01, -.02, -.03, -.05, -.075, -.1):
                for metric in ("max", "median"):
                    r = next(x for x in summary if x["code"] == code and x["gamma"] == gamma and x["metric"] == metric)
                    below.append(dict(code=code, gamma=gamma, metric=metric,
                                      n_target_nonconverged=r["n_target_nonconverged"],
                                      n_rate_available=r["n_rate_available"],
                                      n_growing=r["n_growing"],
                                      threshold=PRIMARY_THRESHOLD,
                                      fraction_growing=r["fraction_growing"],
                                      fraction_growing_all_unconverged=r["fraction_growing_all_unconverged"],
                                      rate_median_all_rated=quantile(
                                          [x["rate"] for x in rows if x["metric"] == metric and x["target_valid"] == 0
                                           and not x["trace_valid"] and np.isfinite(x["rate"])],
                                          [x["population_weight"] for x in rows if x["metric"] == metric and x["target_valid"] == 0
                                           and not x["trace_valid"] and np.isfinite(x["rate"])], .5),
                                      unit_ray_gamma0=UNIT_RAY[code],
                                      gamma_minus_unit_ray=gamma - UNIT_RAY[code],
                                      near_unit_ray=int(abs(gamma - UNIT_RAY[code]) <= .005)))
    write_csv(args.out / "growth_branch.csv", summary)
    write_csv(args.out / "growth_branch_hist.csv", hist)
    write_csv(args.out / "candidate_rates.csv", cand_rows)
    write_csv(args.out / "candidate_assignment.csv", assign_rows)
    write_csv(args.out / "unexplained_clusters.csv", cluster_rows)
    write_csv(args.out / "below_zero_growth.csv", below)
    for code, name in PER_SHOT.items():
        write_csv(args.out / name, per_shot[code])
    receipt = dict(arms=len({(r["code"], r["gamma"]) for r in summary}),
                   growth_branch_rows=len(summary), histogram_rows=len(hist),
                   candidate_definition_rows=len(cand_rows), assignment_rows=len(assign_rows),
                   unexplained_cluster_rows=len(cluster_rows), below_zero_rows=len(below),
                   per_shot_rows={code: len(rows) for code, rows in per_shot.items()},
                   native_calls=0, sampling_calls=0)
    (args.out / "growth_branch_summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
