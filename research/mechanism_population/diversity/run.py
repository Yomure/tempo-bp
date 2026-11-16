#!/usr/bin/env python3
"""Paired frozen-parameter diversity versus seed multiplicity; E1 experiment 4.

Run with --help for explicit input/output paths. Arrays are retained under --raw-dir.
No decoder, circuit, frozen parameter, or benchmark input is modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.stats import binomtest


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def npz_write(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def wilson(count, shots):
    z = 1.959963984540054
    p = count / shots
    den = 1 + z * z / shots
    center = (p + z * z / (2 * shots)) / den
    half = z * math.sqrt(p * (1 - p) / shots + z * z / (4 * shots**2)) / den
    return [0.0 if count == 0 else max(0.0, center - half),
            1.0 if count == shots else min(1.0, center + half)]


def rate_columns(name, mask):
    count, n = int(np.count_nonzero(mask)), len(mask)
    low, high = wilson(count, n)
    return {name: count, name + "_rate": count / n,
            name + "_wilson_low": low, name + "_wilson_high": high}


def mcnemar(a, b):
    """Two-sided exact test; True means an adverse outcome."""
    a_only = int(np.count_nonzero(a & ~b))
    b_only = int(np.count_nonzero(b & ~a))
    discordant = a_only + b_only
    p = float(binomtest(a_only, discordant, 0.5).pvalue) if discordant else 1.0
    return {"diverse_only": a_only, "replicas_only": b_only,
            "both": int(np.count_nonzero(a & b)), "neither": int(np.count_nonzero(~a & ~b)),
            "discordant": discordant, "exact_mcnemar_p": p,
            "diverse_minus_replicas_rate": float(np.mean(a) - np.mean(b))}


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * pvalues[i]))
        adjusted[i] = previous
    return adjusted.tolist()


def core_sources(core_dir):
    root = Path(core_dir)
    files = []
    for folder in ("crates", "python"):
        files.extend(p for p in (root / folder).rglob("*")
                     if p.is_file() and p.suffix in (".rs", ".py", ".json", ".toml"))
    files.extend(p for p in (root / "Cargo.toml", root / "Cargo.lock", root / "pyproject.toml") if p.exists())
    return {str(p.relative_to(root)): sha256(p) for p in sorted(set(files))}


def initialize(args):
    import stim
    import tempo_ablate as ta
    import tempo_ablate._core as core

    receipt = json.loads(args.identity_json.read_text())
    if receipt.get("passed") is not True:
        raise RuntimeError("This build needs a successful identity receipt with passed:true")
    binary_sha = sha256(core.__file__)
    if receipt.get("research_binary_sha256") != binary_sha:
        raise RuntimeError("The imported research binary differs from the identity-checked build")
    frozen = json.loads(args.profile_json.read_text())
    if len(frozen["members"]) != 15 or int(frozen["member_iter"]) != 1205:
        raise RuntimeError("Expected the frozen bb144-m15 roster and cap 1205")
    members = [ta.TempoParams(**p).replace(total_iter=1205, seed=args.member_seed + j)
               for j, p in enumerate(frozen["members"])]
    replicas = [members[0].replace(seed=args.member_seed + j) for j in range(15)]
    # At position j the same seed couples the uniform random variates. The
    # frozen diverse members retain their different initialization intervals.
    if members[0].as_dict() != replicas[0].as_dict():
        raise AssertionError("The first member must be identical")
    allowed = set(frozen["members"][0])
    differences = []
    for j, (a, b) in enumerate(zip(members, replicas)):
        diff = {k: [a.as_dict()[k], b.as_dict()[k]] for k in a.as_dict()
                if a.as_dict()[k] != b.as_dict()[k]}
        if set(diff) - allowed:
            raise AssertionError("Unexpected arm differences: " + str(diff))
        differences.append({"member": j + 1, "paired_seed": a.seed, "parameter_differences": diff})
    c = stim.Circuit.from_file(str(args.circuit))
    m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
    source_hashes = core_sources(args.core_dir)
    spec = {
        "schema_version": 1, "code": "gross_bb144", "p": 0.004, "shots": args.shots,
        "sample_seed": args.sample_seed, "member_seeds": [p.seed for p in members],
        "cap_per_member": 1205, "members": 15,
        "circuit_sha256": sha256(args.circuit), "profile_sha256": sha256(args.profile_json),
        "runner_sha256": sha256(__file__), "research_sources_sha256": source_hashes,
        "core_binary_sha256": binary_sha, "identity_receipt_sha256": sha256(args.identity_json),
        "num_detectors": c.num_detectors, "num_observables": c.num_observables,
        "num_dem_faults": m.check_matrix.shape[1],
        "diverse_params": [p.as_dict() for p in members],
        "replica_params": [p.as_dict() for p in replicas],
    }
    manifest_file = args.raw_dir / "manifest.json"
    cohort_file = args.raw_dir / "cohort.npz"
    if cohort_file.exists() and not manifest_file.exists():
        raise RuntimeError("Refusing orphan cohort without its sampling manifest")
    if manifest_file.exists() and not cohort_file.exists():
        raise RuntimeError("Saved manifest exists but its frozen cohort is missing")
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        if manifest["spec"] != spec:
            changed = [k for k in spec if manifest["spec"].get(k) != spec[k]]
            raise RuntimeError("Resume configuration changed: " + ", ".join(changed))
    else:
        # Check same underlying uniforms through normalized initialization.
        # Finite precision prevents requiring bit equality after affine scaling.
        coupling = []
        for j, (a, b) in enumerate(zip(members, replicas)):
            da, db = ta.TempoBP(m.check_matrix, m.priors, a), ta.TempoBP(m.check_matrix, m.priors, b)
            max_diff = 0.0
            for shot in (0, 1, max(0, args.shots - 1)):
                ga, gb = da.initial_memory(shot), db.initial_memory(shot)
                ua = (ga - a.init_gamma_min) / (a.init_gamma_max - a.init_gamma_min)
                ub = (gb - b.init_gamma_min) / (b.init_gamma_max - b.init_gamma_min)
                max_diff = max(max_diff, float(np.max(np.abs(ua - ub))))
                if not np.allclose(ua, ub, rtol=0, atol=2e-14):
                    raise AssertionError("Paired random initialization mismatch")
            coupling.append({"member": j + 1, "normalized_uniform_max_abs_difference": max_diff})
        versions = {}
        for package in ("numpy", "scipy", "stim", "tempo-bp", "tempo-ablate"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not registered"
        manifest = {
            "spec": spec, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "machine": {"hostname": platform.node(), "platform": platform.platform(),
                        "python": sys.version, "executable": sys.executable,
                        "logical_cpus": os.cpu_count(), "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
                        "versions": versions},
            "input_paths": {k: str(getattr(args, k).resolve())
                            for k in ("circuit", "profile_json", "core_dir", "identity_json")},
            "bit_identity_check": receipt, "arm_parameter_audit": differences,
            "initialization_coupling_check": coupling,
            "method": {
                "random_pairing": "Same per-position seed and global shot index; same underlying uniform variates.",
                "initial_fields": "Different frozen initialization intervals give different actual gamma fields for members 2-15.",
                "selection": "Minimum prior LLR cost among valid corrections; exact ties choose earliest member.",
                "invalid_fallback": "Member 1 when all members are invalid; always counted as failure.",
                "oracle": "At least one valid correction has the true observable class; diagnostic only.",
                "depth": "Per-shot maximum executed iterations over prefix; ideal parallel iteration depth, not wall time.",
                "distinct": "Exact byte equality of packed complete DEM-fault correction vectors, valid members only.",
                "confidence": "Marginal rate intervals are 95% Wilson; paired tests are two-sided exact McNemar.",
                "multiplicity": "Holm correction separately across m=2,4,8,15 within each outcome; failures is primary.",
            },
        }
        json_write(manifest_file, manifest)
    if not cohort_file.exists():
        det, obs = c.compile_detector_sampler(seed=args.sample_seed).sample(args.shots, separate_observables=True)
        npz_write(cohort_file, detectors=det.astype(np.uint8), observables=obs.astype(np.uint8))
    with np.load(cohort_file) as cohort:
        det, obs = cohort["detectors"], cohort["observables"]
    if det.shape != (args.shots, c.num_detectors) or obs.shape != (args.shots, c.num_observables):
        raise RuntimeError("Cohort shape mismatch")
    cohort_sha = sha256(cohort_file)
    if "cohort_sha256" in manifest and manifest["cohort_sha256"] != cohort_sha:
        raise RuntimeError("Cohort contents changed")
    manifest["cohort_sha256"] = cohort_sha
    json_write(manifest_file, manifest)
    return ta, m, det, obs, members, replicas, manifest


def decode_member(ta, m, det, obs, params, path, batch_size):
    start = time.monotonic()
    decoder = ta.TempoBP(m.check_matrix, m.priors, params)
    h, o = m.check_matrix.tocsr(), m.observables_matrix.tocsr()
    records = []
    for first in range(0, len(det), batch_size):
        stop = min(first + batch_size, len(det))
        out = decoder.decode_batch(det[first:stop], shot_offset=first)
        correction = np.asarray(out["decoding"], dtype=np.uint8)
        valid = np.asarray(out["valid"], dtype=bool)
        syndrome_valid = np.all((h @ correction.T).T % 2 == det[first:stop], axis=1)
        if not np.array_equal(valid, syndrome_valid):
            raise AssertionError("Returned validity disagrees with independently reconstructed syndrome")
        wrong = np.any((o @ correction.T).T % 2 != obs[first:stop], axis=1)
        record = {"valid": valid, "wrong": wrong, "iterations": np.asarray(out["iterations"]),
                  "cost": np.asarray(out["prior_cost"]), "nonfinite": np.asarray(out["nonfinite"]),
                  "packed_correction": np.packbits(correction, axis=1, bitorder="little")}
        if np.any(valid & ~np.isfinite(record["cost"])):
            raise AssertionError("Valid correction has nonfinite selection cost")
        records.append(record)
    joined = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    npz_write(path, **joined)
    return {"sha256": sha256(path), "seconds": time.monotonic() - start,
            "failures": int(np.count_nonzero(~joined["valid"] | joined["wrong"])),
            "not_converged": int(np.count_nonzero(~joined["valid"])),
            "nonfinite": int(np.count_nonzero(joined["nonfinite"]))}


def run(args):
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    ta, m, det, obs, members, replicas, manifest = initialize(args)
    completed = manifest.setdefault("completed_members", {})
    for j in range(args.first_member - 1, args.last_member):
        for arm, roster in (("diverse", members), ("replicas", replicas)):
            key = f"{arm}_{j + 1:02d}"
            path = args.raw_dir / (key + ".npz")
            if key in completed:
                if not path.exists() or completed[key]["sha256"] != sha256(path):
                    raise RuntimeError("Saved member is missing or corrupted: " + key)
                print("RESUME", key, flush=True)
                continue
            if arm == "replicas" and j == 0:
                # Member 1 is an exactly identical decoder call, so share the
                # immutable output via a local hard link rather than rerun it.
                source = args.raw_dir / "diverse_01.npz"
                if path.exists():
                    path.unlink()
                path.hardlink_to(source)
                completed[key] = dict(completed["diverse_01"], reused_identical_member="diverse_01", seconds=0.0)
            else:
                completed[key] = decode_member(ta, m, det, obs, roster[j], path, args.batch_size)
            json_write(args.raw_dir / "manifest.json", manifest)
            print(key, json.dumps(completed[key]), flush=True)
    if all(f"{arm}_{j:02d}" in completed for arm in ("diverse", "replicas") for j in range(1, 16)):
        analyze(args)


def nested(records, arm):
    n = len(records[0]["valid"])
    rows, masks = [], []
    any_valid = np.zeros(n, bool)
    any_correct = np.zeros(n, bool)
    winner = np.zeros(n, np.int16)
    best_cost = np.full(n, np.inf)
    selected_wrong = np.ones(n, bool)
    depth = np.zeros(n, np.int64)
    total_iterations = np.zeros(n, np.int64)
    distinct = np.zeros(n, np.int16)
    nonfinite_any = np.zeros(n, bool)
    for j, r in enumerate(records):
        valid, wrong = r["valid"], r["wrong"]
        # Strict < preserves exact ties in the frozen member order.
        choose = valid & ((r["cost"] < best_cost) | ~any_valid)
        winner[choose] = j
        best_cost[choose] = r["cost"][choose]
        selected_wrong[choose] = wrong[choose]
        any_valid |= valid
        any_correct |= valid & ~wrong
        depth = np.maximum(depth, r["iterations"])
        total_iterations += r["iterations"]
        nonfinite_any |= r["nonfinite"]
        duplicate = np.zeros(n, bool)
        for previous in records[:j]:
            candidate = valid & previous["valid"] & ~duplicate
            indices = np.flatnonzero(candidate)
            duplicate[indices] |= np.all(r["packed_correction"][indices] == previous["packed_correction"][indices], axis=1)
        distinct += (valid & ~duplicate).astype(np.int16)
        outcomes = {"not_converged": ~any_valid, "wrong_class": any_valid & selected_wrong,
                    "failures": ~any_valid | selected_wrong, "oracle_failures": ~any_correct}
        row = {"arm": arm, "m": j + 1, "shots": n, "cap_per_member": 1205,
               "mean_depth": float(depth.mean()), "p99_depth": float(np.quantile(depth, .99)),
               "mean_total_iterations": float(total_iterations.mean()),
               "mean_distinct_corrections": float(distinct.mean()),
               "median_distinct_corrections": float(np.median(distinct)),
               "p99_distinct_corrections": float(np.quantile(distinct, .99)),
               "nonfinite_any_member": int(np.count_nonzero(nonfinite_any))}
        for key, mask in outcomes.items():
            row.update(rate_columns(key, mask))
        if row["failures"] != row["not_converged"] + row["wrong_class"]:
            raise AssertionError("Failure composition mismatch")
        if row["oracle_failures"] > row["failures"]:
            raise AssertionError("Oracle bound violated")
        rows.append(row)
        masks.append(dict(outcomes, depth=depth.copy(), winner=winner.copy(), distinct=distinct.copy()))
    return rows, masks


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(args):
    manifest = json.loads((args.raw_dir / "manifest.json").read_text())
    records, rows, masks = {}, {}, {}
    for arm in ("diverse", "replicas"):
        records[arm] = []
        for j in range(1, 16):
            key = f"{arm}_{j:02d}"
            path = args.raw_dir / (key + ".npz")
            if sha256(path) != manifest["completed_members"][key]["sha256"]:
                raise RuntimeError("Saved member checksum mismatch: " + key)
            with np.load(path) as r:
                records[arm].append({k: r[k] for k in r.files})
        rows[arm], masks[arm] = nested(records[arm], arm)
    for key in records["diverse"][0]:
        if not np.array_equal(records["diverse"][0][key], records["replicas"][0][key]):
            raise AssertionError("m=1 must match exactly: " + key)
    pairs = []
    for outcome in ("failures", "not_converged", "oracle_failures"):
        family = []
        for m in (2, 4, 8, 15):
            family.append({"m": m, "outcome": outcome, "shots": manifest["spec"]["shots"],
                           **mcnemar(masks["diverse"][m - 1][outcome], masks["replicas"][m - 1][outcome])})
        for pair, adjusted in zip(family, holm([p["exact_mcnemar_p"] for p in family])):
            pair["holm_p_within_outcome"] = adjusted
            pairs.append(pair)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = rows["diverse"] + rows["replicas"]
    results = {"spec": manifest["spec"], "analysis_script_sha256": sha256(__file__),
               "source_manifest_sha256": sha256(args.raw_dir / "manifest.json"),
               "rows": all_rows, "paired_tests": pairs,
               "distinct_histograms": {
                   arm: {str(m): np.bincount(masks[arm][m - 1]["distinct"], minlength=m + 1).tolist()
                         for m in range(1, 16)} for arm in ("diverse", "replicas")},
               "limitations": [
                   "The frozen roster varies both controller parameters and initialization intervals; this is total parameter diversity.",
                   "Seeds are paired by member position, but actual initial gamma fields differ when intervals differ.",
                   "Distinct solutions are complete DEM-fault vectors; physical-qubit Pauli operators are not reconstructed.",
                   "Depth is ideal parallel iteration depth; it is not measured hardware or software latency.",
                   "Oracle uses true observable labels only for diagnosis, never for the returned correction.",
                   "Nested prefixes have increasing total iteration budgets; at each prefix the two arms have equal caps and member counts.",
                   "Both arms use independent per-member seeds, so the diverse arm is a mechanism experiment, not the published shared-seed ensemble benchmark.",
               ]}
    json_write(args.out_dir / "results.json", results)
    json_write(args.out_dir / "manifest.json", manifest)
    write_csv(args.out_dir / "nested_curves.csv", all_rows)
    write_csv(args.out_dir / "paired_tests.csv", pairs)
    npz_write(args.raw_dir / "nested_outcomes.npz", **{
        arm + "_" + key: np.stack([m[key] for m in masks[arm]])
        for arm in ("diverse", "replicas") for key in masks[arm][0]})
    lines = ["# Parameter diversity versus seed multiplicity", "",
             f"{manifest['spec']['shots']:,} common gross-code shots at p = 0.4%; cap 1,205 per member. "
             "The two arms share each position's seed. The frozen roster retains its initialization intervals.", "",
             "| m | arm | shots | not converged | wrong class | failures [95% Wilson %] | oracle failures | mean depth | mean distinct fault corrections |",
             "|---:|---|---:|---:|---:|---|---:|---:|---:|"]
    for m in (1, 2, 4, 8, 15):
        for arm in ("diverse", "replicas"):
            r = rows[arm][m - 1]
            lines.append(f"| {m} | {arm} | {r['shots']} | {r['not_converged']} | {r['wrong_class']} | "
                         f"{r['failures']} [{100*r['failures_wilson_low']:.3f}, {100*r['failures_wilson_high']:.3f}] | "
                         f"{r['oracle_failures']} | {r['mean_depth']:.2f} | {r['mean_distinct_corrections']:.3f} |")
    lines.extend(["", "All 30 prefix/arm rows, all rate intervals, and distinct-count histograms are in the machine-readable files.", "",
                  "| m | failures only in diverse | failures only in replicas | exact McNemar p | Holm p (four failure comparisons) |",
                  "|---:|---:|---:|---:|---:|"])
    for p in pairs[:4]:
        lines.append(f"| {p['m']} | {p['diverse_only']} | {p['replicas_only']} | {p['exact_mcnemar_p']:.6g} | {p['holm_p_within_outcome']:.6g} |")
    a, b = rows["diverse"][-1], rows["replicas"][-1]
    primary = next(p for p in pairs if p["m"] == 15 and p["outcome"] == "failures")
    lines.extend(["", f"At m = 15, diverse parameters give {a['failures']}/{a['shots']} failures and seed replicas give "
                  f"{b['failures']}/{b['shots']} (two-sided exact McNemar p = {primary['exact_mcnemar_p']:.6g}; "
                  f"Holm p = {primary['holm_p_within_outcome']:.6g}). "
                  f"The corresponding oracle counts are {a['oracle_failures']} and {b['oracle_failures']}; "
                  "the difference between selected and oracle failures measures the unresolved selection gap.", "",
                  "This comparison measures the full frozen parameter roster, including different initialization intervals. "
                  "It does not isolate the controller parameters from initialization, and its depth assumes all members run in parallel.", "",
                  "## Mixed or negative checks", ""])
    contrary = []
    for m in (2, 4, 8, 15):
        a, b = rows["diverse"][m - 1], rows["replicas"][m - 1]
        if a["failures"] >= b["failures"]:
            contrary.append(f"At m = {m}, diverse failures ({a['failures']}) are not lower than seed-replica failures ({b['failures']}).")
    for arm in ("diverse", "replicas"):
        rises = [(i + 2, rows[arm][i + 1]["failures"] - rows[arm][i]["failures"])
                 for i in range(14) if rows[arm][i + 1]["failures"] > rows[arm][i]["failures"]]
        if rises:
            contrary.append(f"Minimum-prior-cost failures are nonmonotone for {arm}: " + ", ".join(f"m={m} (+{delta})" for m, delta in rises) + ".")
    if primary["holm_p_within_outcome"] >= .05:
        contrary.append("The m = 15 failure comparison is not significant at 0.05 after the four-comparison Holm adjustment.")
    if not contrary:
        contrary.append("No reversal of the parameter-diversity prediction appears at the four prespecified comparison sizes. This experiment alone does not test the full memory dilemma.")
    lines.extend("- " + text for text in contrary)
    lines.extend(["", "## Method boundaries", ""] + ["- " + t for t in results["limitations"]])
    (args.out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("ANALYSIS", args.out_dir, flush=True)


def self_check():
    # A deliberately lower-cost wrong-class candidate can worsen selected
    # failure despite adding an oracle-correct candidate on another shot.
    records = [
        {"valid": np.array([1, 1, 0, 1], bool), "wrong": np.array([0, 1, 0, 0], bool),
         "cost": np.array([3., 2., np.inf, 2.]), "iterations": np.array([3, 4, 8, 2]),
         "nonfinite": np.zeros(4, bool), "packed_correction": np.array([[1], [2], [4], [1]], np.uint8)},
        {"valid": np.array([1, 1, 1, 1], bool), "wrong": np.array([1, 0, 0, 0], bool),
         "cost": np.array([2., 3., 1., 2.]), "iterations": np.array([5, 2, 4, 6]),
         "nonfinite": np.zeros(4, bool), "packed_correction": np.array([[2], [3], [1], [1]], np.uint8)},
    ]
    rows, masks = nested(records, "check")
    assert rows[0]["failures"] == 2 and rows[1]["failures"] == 2
    assert rows[1]["oracle_failures"] == 0 and rows[1]["not_converged"] == 0
    assert masks[1]["winner"].tolist() == [1, 0, 1, 0]
    assert masks[1]["distinct"].tolist() == [2, 2, 1, 1]
    assert rows[1]["mean_depth"] == 5.75
    pair = mcnemar(np.array([1, 1, 0, 0], bool), np.array([0, 0, 0, 0], bool))
    assert pair["diverse_only"] == 2 and pair["exact_mcnemar_p"] == .5
    assert np.allclose(holm([.01, .04, .03, .9]), [.04, .09, .09, .9])
    assert wilson(0, 100)[0] == 0 and wilson(100, 100)[1] == 1
    print("self-check passed: exact correction equality, tie selection, oracle, depth, Wilson, McNemar, Holm")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run", "analyze", "self-check"))
    p.add_argument("--circuit", type=Path)
    p.add_argument("--profile-json", type=Path)
    p.add_argument("--core-dir", type=Path)
    p.add_argument("--identity-json", type=Path)
    p.add_argument("--raw-dir", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--shots", type=int, default=20000)
    p.add_argument("--sample-seed", type=int, default=20261114)
    p.add_argument("--member-seed", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--first-member", type=int, default=1)
    p.add_argument("--last-member", type=int, default=15)
    args = p.parse_args()
    if args.command == "self-check":
        self_check()
        return
    required = ["raw_dir", "out_dir"]
    if args.command == "run":
        required += ["circuit", "profile_json", "core_dir", "identity_json"]
    for name in required:
        if getattr(args, name) is None:
            p.error("--" + name.replace("_", "-") + " is required")
    if not 1 <= args.first_member <= args.last_member <= 15 or args.shots <= 0 or args.batch_size <= 0:
        p.error("Invalid member range, shots, or batch size")
    if args.command == "run":
        run(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
