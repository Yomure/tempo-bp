#!/usr/bin/env python3
"""Summarise the E3b look-ahead ablation from per-shot arrays."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

SUMMARY_FIELDS = [
    "code",
    "label",
    "arm",
    "shots",
    "cap",
    "partial",
    "not_converged",
    "wrong_class",
    "failures",
    "failure_rate",
    "ci95_low",
    "ci95_high",
    "mean_iterations",
    "p99_iterations",
    "nonfinite",
    "runaway",
    "seconds",
]
PAIR_FIELDS = [
    "code",
    "arm",
    "shots",
    "lookahead_failures",
    "arm_failures",
    "both_fail",
    "lookahead_only_fail",
    "arm_only_fail",
    "neither_fail",
    "mcnemar_p",
    "holm_p",
]
CONS_FIELDS = [
    "code",
    "label",
    "local_lookahead_failures",
    "stored_failures",
    "shots_compared",
    "outcome_diff",
    "failure_status_diff",
    "valid_diff",
    "wrong_diff",
    "iteration_diff",
]
PLACE_FIELDS = ["code", "rank", "arm", "source", "failures", "not_converged", "wrong_class"]


def category(valid, wrong):
    valid = np.asarray(valid, bool)
    wrong = np.asarray(wrong, bool)
    cat = np.zeros(len(valid), np.int8)
    cat[~valid] = 1
    cat[valid & wrong] = 2
    return cat


def analyse_code(code):
    cfg = C.CODES[code]
    ref = C.load_reference(code)
    rows, pairs, placement = [], [], []
    local = {}
    for arm in C.ARM_ORDER:
        out = C.load_per_shot(code, arm)
        if out is None:
            continue
        n = len(out["valid"])
        local[arm] = out
        fail = C.failure_flags(out["valid"], out["wrong"])
        k = int(fail.sum())
        lo, hi = C.exact_binomial_ci(k, n)
        row = {
            "code": code,
            "label": cfg["label"],
            "arm": arm,
            "shots": n,
            "cap": cfg["cap"],
            "partial": bool(n != cfg["shots"]),
            "not_converged": int((~np.asarray(out["valid"], bool)).sum()),
            "wrong_class": int((np.asarray(out["valid"], bool) & np.asarray(out["wrong"], bool)).sum()),
            "failures": k,
            "failure_rate": k / n,
            "ci95_low": lo,
            "ci95_high": hi,
            "mean_iterations": float(np.mean(out["iterations"])),
            "p99_iterations": float(np.quantile(out["iterations"], 0.99)),
            "nonfinite": int(np.asarray(out["nonfinite"], bool).sum()),
            "runaway": int((np.asarray(out["final_abs_posterior"]) > 1e12).sum()),
            "seconds": float(np.asarray(out["seconds"]).reshape(-1)[0]),
        }
        rows.append(row)

    la = local.get("lookahead")
    if la is not None:
        n = len(la["valid"])
        la_fail = C.failure_flags(la["valid"], la["wrong"])
        # Stored-run consistency.
        m = min(n, len(ref["valid"]))
        rcat = category(ref["valid"][:m], ref["wrong"][:m])
        lcat = category(la["valid"][:m], la["wrong"][:m])
        cons = {
            "code": code,
            "label": cfg["label"],
            "local_lookahead_failures": int(la_fail.sum()),
            "stored_failures": int(cfg["stored_failures"]),
            "shots_compared": m,
            "outcome_diff": int(np.sum(lcat != rcat)),
            "failure_status_diff": int(np.sum(la_fail[:m] != C.failure_flags(ref["valid"][:m], ref["wrong"][:m]))),
            "valid_diff": int(np.sum(np.asarray(la["valid"], bool)[:m] != np.asarray(ref["valid"], bool)[:m])),
            "wrong_diff": int(np.sum(np.asarray(la["wrong"], bool)[:m] != np.asarray(ref["wrong"], bool)[:m])),
            "iteration_diff": int(np.sum(np.asarray(la["iterations"])[:m] != np.asarray(ref["iterations"])[:m])),
        }
        # Paired comparisons for the two new arms.
        for arm in ["current_field", "stale_field"]:
            if arm not in local:
                continue
            af = C.failure_flags(local[arm]["valid"], local[arm]["wrong"])
            both = int(np.sum(la_fail & af))
            la_only = int(np.sum(la_fail & ~af))
            arm_only = int(np.sum(~la_fail & af))
            neither = int(np.sum(~la_fail & ~af))
            n01, n10, p = C.mcnemar_exact(la_fail, af)
            # n01 = lookahead success, arm failure; n10 = lookahead failure, arm success.
            pairs.append(
                {
                    "code": code,
                    "arm": arm,
                    "shots": n,
                    "lookahead_failures": int(la_fail.sum()),
                    "arm_failures": int(af.sum()),
                    "both_fail": both,
                    "lookahead_only_fail": la_only,
                    "arm_only_fail": arm_only,
                    "neither_fail": neither,
                    "mcnemar_p": p,
                    "holm_p": p,
                }
            )

    # Stored arm placement (stored rows plus any local arms available).
    stored = C.load_stored_arms(code)
    for name, r in stored.items():
        placement.append(
            {
                "code": code,
                "arm": name,
                "source": "stored",
                "failures": int(r["failures"]),
                "not_converged": int(r["not_converged"]),
                "wrong_class": int(r["wrong_class"]),
            }
        )
    for name, out in local.items():
        fail = C.failure_flags(out["valid"], out["wrong"])
        placement.append(
            {
                "code": code,
                "arm": name,
                "source": "local",
                "failures": int(fail.sum()),
                "not_converged": int((~np.asarray(out["valid"], bool)).sum()),
                "wrong_class": int((np.asarray(out["valid"], bool) & np.asarray(out["wrong"], bool)).sum()),
            }
        )
    placement.sort(key=lambda r: (r["failures"], r["not_converged"], r["arm"]))
    for i, r in enumerate(placement, 1):
        r["rank"] = i
    return rows, pairs, [cons] if "cons" in locals() else [], placement


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def main():
    all_rows, all_pairs, all_cons, all_place = [], [], [], []
    for code in C.CODE_ORDER:
        rows, pairs, cons, place = analyse_code(code)
        all_rows += rows
        all_pairs += pairs
        all_cons += cons
        all_place += place
    if all_pairs:
        adj = C.holm([p["mcnemar_p"] for p in all_pairs])
        for p, a in zip(all_pairs, adj):
            p["holm_p"] = float(a)
    out = C.ABL / "results"
    write_csv(out / "summary.csv", SUMMARY_FIELDS, all_rows)
    write_csv(out / "paired_tests.csv", PAIR_FIELDS, all_pairs)
    write_csv(out / "consistency.csv", CONS_FIELDS, all_cons)
    write_csv(out / "stored_arm_placement.csv", PLACE_FIELDS, all_place)
    (out / "analysis.json").write_text(
        json.dumps(
            {
                "summary": all_rows,
                "paired": all_pairs,
                "consistency": all_cons,
                "placement": all_place,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(all_rows)} summary rows, {len(all_pairs)} paired tests, {len(all_cons)} consistency rows")


if __name__ == "__main__":
    main()
