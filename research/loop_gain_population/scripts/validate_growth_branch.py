#!/usr/bin/env python3
"""Independent saved-data audit of the E2b growth-branch deliverables.

No decoder/sampler calls.  Reads only results/*.csv and checks row keys,
count identities, threshold monotonicity, candidate shares, histogram masses
and per-shot flags.  Exit 0 only if every check passes.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODES = ["bb144", "bb72", "lp20", "kasai", "mitten540", "coset128"]
GAMMAS = [-.3, -.2, -.15, -.1, -.075, -.05, -.03, -.02, -.01, 0., .0125, .025,
          .05, .075, .1, .15, .2, .3, .4]
BELOW = [-.01, -.02, -.03, -.05, -.075, -.1]
PER_SHOT = {"bb144": "per_shot_growth_gross.csv",
            "coset128": "per_shot_growth_coset128.csv",
            "lp20": "per_shot_growth_lp20.csv"}


RESULTS = ROOT / "results"


def read(name):
    path = RESULTS / name
    lines = path.read_text().splitlines()
    definitions = {line[2:].split(":", 1)[0] for line in lines if line.startswith("# ") and ":" in line}
    reader = csv.DictReader(line for line in lines if line.strip() and not line.startswith("#"))
    rows = list(reader)
    fields = set(reader.fieldnames or [])
    assert fields <= definitions, ("undefined columns", name, sorted(fields - definitions))
    assert all(None not in row and all(v is not None for v in row.values()) for row in rows), ("ragged", name)
    return rows, fields


def num(row, key):
    value = float(row[key])
    assert math.isfinite(value), (key, row.get(key))
    return value


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1., abs(float(a)), abs(float(b)))


def main():
    global RESULTS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--validation", type=Path, default=ROOT / "validation")
    ap.add_argument("--codes", nargs="+", choices=CODES, default=CODES)
    args = ap.parse_args()
    RESULTS = args.results
    codes = args.codes
    branch, _ = read("growth_branch.csv")
    hist, _ = read("growth_branch_hist.csv")
    assignment, _ = read("candidate_assignment.csv")
    clusters, _ = read("unexplained_clusters.csv")
    below, _ = read("below_zero_growth.csv")
    receipt = dict(native_calls=0, sampling_calls=0)
    keys = {(r["code"], float(r["gamma"]), r["metric"]) for r in branch}
    assert len(branch) == len(keys) == len(codes) * len(GAMMAS) * 2, (len(branch), len(keys))
    indexed = {(r["code"], float(r["gamma"]), r["metric"]): r for r in branch}
    assert set(keys) == {(c, g, m) for c in codes for g in GAMMAS for m in ("max", "median")}
    for key, r in indexed.items():
        n = int(r["n_target_nonconverged"])
        avail = int(r["n_rate_available"])
        grow = int(r["n_growing"])
        miss = int(r["n_rate_missing"])
        assert 0 <= grow <= avail <= n and miss == n - avail, (key, n, avail, grow, miss)
        assert 0 <= num(r, "fraction_growing") <= 1 + 1e-12
        assert 0 <= num(r, "fraction_growing_all_unconverged") <= 1 + 1e-12
        vals = [num(r, "fraction_growing_t" + str(t)) for t in ("0.0005", "0.001", "0.002", "0.005")]
        assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:])), (key, vals)
        assert close(vals[1], r["fraction_growing"], 1e-9), (key, vals[1], r["fraction_growing"])
        if grow:
            gq = [num(r, k) for k in ("growing_p01", "growing_p25", "growing_median", "growing_p75", "growing_p99")]
            assert all(a <= b + 1e-12 for a, b in zip(gq, gq[1:])), (key, gq)
            assert close(r["growing_iqr"], gq[3] - gq[1], 1e-9)
            assert num(r, "growing_min") <= gq[0] + 1e-12 and gq[-1] <= num(r, "growing_max") + 1e-12
    # Histogram counts fill exactly the growing branch, both metrics.
    hist_counts = {}
    for r in hist:
        key = (r["code"], float(r["gamma"]), r["metric"])
        hist_counts[key] = hist_counts.get(key, 0) + int(r["count"])
        assert num(r, "rate_bin_high") > num(r, "rate_bin_low")
        assert int(r["count"]) > 0 and num(r, "weighted_count") >= 0
        assert 0 <= num(r, "fraction_of_growing") <= 1 + 1e-12
    for key, r in indexed.items():
        assert hist_counts.get(key, 0) == int(r["n_growing"]), (key, hist_counts.get(key, 0), r["n_growing"])
    # Candidate assignment shares sum to the growing count; residuals use the named rate.
    groups = {}
    for r in assignment:
        key = (r["code"], float(r["gamma"]), r["metric"])
        groups.setdefault(key, []).append(r)
        if r["candidate"] != "other":
            assert math.isfinite(num(r, "candidate_rate"))
            assert num(r, "matching_tolerance") >= .001
        assert int(r["n_assigned"]) >= 0
        if int(r["n_assigned"]):
            assert 0 <= num(r, "fraction_of_growing") <= 1 + 1e-12
            if r["candidate"] != "other" or r["candidate_rate"]:
                for k in ("residual_median", "residual_p90", "residual_max"):
                    assert math.isfinite(float(r[k]))
                assert num(r, "residual_p90") >= 0 and num(r, "residual_max") >= num(r, "residual_p90") - 1e-12
    for key, r in indexed.items():
        rows = groups.get(key, [])
        total = sum(int(x["n_assigned"]) for x in rows)
        assert total == int(r["n_growing"]), (key, total, r["n_growing"])
        if total:
            present = [num(x, "fraction_of_growing") for x in rows if x["fraction_of_growing"]]
            assert close(sum(present), 1., 1e-9), (key, sum(present))
        other_total = sum(int(x["n_assigned"]) for x in rows if x["candidate"] == "other")
        assert other_total == int(r["n_other"]), (key, other_total, r["n_other"])
    # Unexplained clusters are at least the stated minimum and outside tolerance.
    for r in clusters:
        assert int(r["n_shots"]) >= 5
        assert num(r, "rate_center") > .001
        if r["nearest_candidate"] != "none":
            assert num(r, "abs_residual") >= num(r, "nearest_tolerance") - 1e-12, r
        assert 0 < num(r, "fraction_of_growing") <= 1 + 1e-12
    # Below-zero table covers every code at every requested gamma and metric.
    bkeys = {(r["code"], float(r["gamma"]), r["metric"]) for r in below}
    assert len(below) == len(bkeys) == len(codes) * len(BELOW) * 2
    assert bkeys == {(c, g, m) for c in codes for g in BELOW for m in ("max", "median")}
    for r in below:
        assert -1e-12 <= num(r, "fraction_growing") <= 1 + 1e-12
        assert -1e-12 <= num(r, "fraction_growing_all_unconverged") <= 1 + 1e-12
        assert num(r, "near_unit_ray") in (0, 1)
        assert close(num(r, "gamma_minus_unit_ray"), num(r, "gamma") - num(r, "unit_ray_gamma0"), 1e-9)
    # Per-shot files are exactly the rated nonconverged rows for their code.
    expected = {}
    for r in branch:
        if r["code"] in PER_SHOT and r["code"] in codes:
            expected[r["code"]] = expected.get(r["code"], 0) + int(r["n_rate_available"])
    receipt["per_shot_expected"] = expected
    for code, name in PER_SHOT.items():
        if code not in codes:
            continue
        rows, fields = read(name)
        assert len(rows) == expected[code], (name, len(rows), expected[code])
        assert {"code", "shot_id", "gamma", "metric", "rate", "growing",
                "amplitude_window1", "amplitude_window2", "nearest_candidate"} <= fields
        for r in rows:
            assert r["code"] == code
            rate = num(r, "rate")
            assert int(r["growing"]) == int(rate > .001)
            if int(r["growing"]):
                assert rate > .001
            assert num(r, "amplitude_window1") > 0 and num(r, "amplitude_window2") > 0
            assert num(r, "window2_start") > num(r, "window1_start")
            assert num(r, "end_iteration") >= num(r, "window2_start")
    receipt.update(passed=True, growth_branch_rows=len(branch), histogram_rows=len(hist),
                   assignment_rows=len(assignment), unexplained_cluster_rows=len(clusters),
                   below_zero_rows=len(below), per_shot_rows={c: expected[c] for c in PER_SHOT if c in codes})
    (args.validation / "growth_branch_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
