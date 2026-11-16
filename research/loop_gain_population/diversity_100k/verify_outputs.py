#!/usr/bin/env python3
"""Check delivered rows and exact paired tests from saved shot-level masks.

This does not import the experiment runner or call a decoder. McNemar p-values
are independently evaluated by an integer binomial-tail sum, without SciPy.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(output_dir, mask_path):
    output_dir = Path(output_dir)
    data = json.loads((output_dir / "results.json").read_text())
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert data["spec"] == manifest["spec"]
    n = data["spec"]["shots"]
    assert n == 100000 and data["spec"]["cap_per_member"] == 1205
    assert data["spec"]["sample_seed"] == 2026111303
    assert data["spec"]["member_seeds"] == list(range(1000, 1015))
    assert len(data["rows"]) == 30 and len(data["paired_tests"]) == 1
    assert data["paired_tests"][0]["m"] == 15 and data["paired_tests"][0]["outcome"] == "failures"
    assert data["paired_tests"][0]["role"] == "single_prespecified_primary"
    assert len(manifest["completed_members"]) == 30
    outcomes = ("not_converged", "wrong_class", "failures", "oracle_failures")
    with np.load(mask_path) as stored:
        masks = {k: stored[k] for k in stored.files}
    for arm in ("diverse", "replicas"):
        for name in outcomes:
            value = masks[arm + "_" + name]
            assert value.shape == (15, n) and value.dtype == bool
        assert np.array_equal(masks[arm + "_failures"],
                              masks[arm + "_not_converged"] | masks[arm + "_wrong_class"])
        assert not np.any(masks[arm + "_not_converged"] & masks[arm + "_wrong_class"])
        assert not np.any(masks[arm + "_oracle_failures"] & ~masks[arm + "_failures"])
        for name in ("not_converged", "oracle_failures"):
            value = masks[arm + "_" + name]
            assert not np.any(value[1:] & ~value[:-1])
        for name in ("depth", "distinct"):
            assert np.all(np.diff(masks[arm + "_" + name], axis=0) >= 0)
    for key in masks:
        if key.startswith("diverse_"):
            assert np.array_equal(masks[key][0], masks[key.replace("diverse_", "replicas_")][0])
    for row in data["rows"]:
        arm, m = row["arm"], row["m"] - 1
        assert row["shots"] == n
        for name in outcomes:
            count = int(masks[arm + "_" + name][m].sum())
            assert row[name] == count and row[name + "_rate"] == count / n
            assert 0 <= row[name + "_wilson_low"] <= count / n <= row[name + "_wilson_high"] <= 1
        assert row["mean_depth"] == float(masks[arm + "_depth"][m].mean())
        assert row["mean_distinct_corrections"] == float(masks[arm + "_distinct"][m].mean())
    for pair in data["paired_tests"]:
        outcome, m = pair["outcome"], pair["m"] - 1
        a, b = masks["diverse_" + outcome][m], masks["replicas_" + outcome][m]
        a_only, b_only = int((a & ~b).sum()), int((b & ~a).sum())
        assert pair["diverse_only"] == a_only and pair["replicas_only"] == b_only
        assert pair["both"] == int((a & b).sum()) and pair["neither"] == int((~a & ~b).sum())
        discordant = a_only + b_only
        exact = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1)) / (1 << discordant))
        assert math.isclose(pair["exact_mcnemar_p"], exact, rel_tol=1e-12, abs_tol=1e-15)
    for filename, expected in (("nested_curves.csv", data["rows"]), ("paired_tests.csv", data["paired_tests"])):
        with (output_dir / filename).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(expected)
        for actual, reference in zip(rows, expected):
            for key, value in reference.items():
                assert actual[key] == str(value)
    return {"passed": True, "shots": n, "nested_rows_checked": 30, "paired_tests_checked": 1,
            "method": "Counts and nested invariants from saved per-shot masks; exact integer binomial tail for McNemar; CSV/JSON equality.",
            "scope": "No decoder reruns; does not independently reconstruct all physical corrections or recheck the frozen cohort.",
            "nested_masks_sha256": digest(mask_path),
            "output_sha256": {name: digest(output_dir / name)
                              for name in ("results.json", "manifest.json", "nested_curves.csv", "paired_tests.csv", "RESULTS.md")},
            "verification_script_sha256": digest(__file__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = verify(args.output_dir, args.masks)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("passed", "shots", "nested_rows_checked", "paired_tests_checked")}))
