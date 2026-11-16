#!/usr/bin/env python3
"""Verify the paper's exact certificates in an isolated working copy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
CHECKS = [
    ("reinforcing", "research/memory_dilemma_theory/verify_reinforcing.py", ["--check-dem"]),
    ("lookahead", "research/memory_dilemma_theory/lookahead/verify_exact.py", []),
    ("obstructions", "research/memory_dilemma_theory/reversing/verify_obstructions.py", []),
    ("loop_algebra", "research/loop_gain_theory/law/verify_exact.py", []),
    ("transfer_algebra", "research/loop_gain_theory/law/verify_transfer.py", []),
    ("lp20", "research/loop_gain_theory/lp20/verify_certificates.py", []),
    ("mitten_integer", "research/loop_gain_theory/mitten/verify_integer.py", []),
    ("mitten_positive", "research/loop_gain_theory/mitten/verify_algebraic.py", []),
    ("mitten_negative", "research/loop_gain_theory/mitten/verify_algebraic.py",
     ["--gamma=-209/2500", "--branch=1", "--guess=0.847450347724127"]),
    ("coset", "research/loop_gain_theory/coset/verify_exact.py", []),
    ("temporal_cone", "research/temporal_channel/scan/verify.py", []),
    ("temporal_signed", "research/temporal_channel/scan/verify_signed.py", []),
    ("temporal_structure", "research/temporal_channel/theory/verify_theory.py", []),
    ("original_graphs", "research/temporal_channel/marginal/verify.py", []),
    ("unit_rays", "research/temporal_channel/memory/verify.py", []),
    ("positive_bounds", "research/temporal_channel/memory/verify_positive.py", []),
    ("temporal_algebra", "research/temporal_channel/memory/analytic.py", []),
    ("second_branch", "research/open_problem/branch/certify.py", []),
    ("causal_subsets", "research/tempo_causal_escape_20261112/escape_conditions_checks.py", []),
    ("causal_intervals", "research/tempo_causal_escape_20261112/proof_checks.py", []),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/certificate-checks")
    args = parser.parse_args()
    if sys.flags.optimize:
        raise RuntimeError("Run verification with assertions enabled, without python -O.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((ROOT / "research/certificate_sources.json").read_text())
    for row in source_manifest["files"]:
        actual = hashlib.sha256((ROOT / row["path"]).read_bytes()).hexdigest()
        if actual != row["published_sha256"]:
            raise ValueError(f"Certificate file hash mismatch: {row['path']}")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    results = []
    with tempfile.TemporaryDirectory(prefix="tempo-certificates-") as temporary:
        work = Path(temporary).resolve()
        shutil.copytree(ROOT / "research", work / "research")
        for relative in ("python/tempo_bp/dem.py", "python/tempo_bp/profiles/bb144.json",
                         "examples/circuits/bb144_memory_x_p0.004.stim",
                         "examples/circuits/bb72_memory_x_p0.004.stim"):
            target = work / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        for name, script, options in CHECKS:
            started = time.monotonic()
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.run([sys.executable, "-B", str(work / script), *options],
                                         cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
            result = {"check": name, "exit_code": process.returncode,
                      "seconds": round(time.monotonic() - started, 3)}
            results.append(result)
            print(json.dumps(result), flush=True)
            if process.returncode:
                (output / "summary.json").write_text(json.dumps({"passed": False, "checks": results}, indent=2) + "\n")
                raise RuntimeError(f"Certificate verification failed: {name}. See {output / (name + '.log')}")
        negative = json.loads((work / "research/loop_gain_theory/mitten/algebraic_-209_2500.json").read_text())
        if negative["passed"] or len(negative["failed_checks"]) != 432:
            raise ValueError("The recorded negative Mitten branch must fail at exactly 432 checks.")
        causal = json.loads((work / "research/tempo_causal_escape_20261112/escape_conditions_checks.json").read_text())
        prior_matches = (causal["reconstructed_prior_L_binary64_sha256"] ==
                         source_manifest["original_causal_log_prior_sha256"])
        summary = {"passed": True, "checks": results,
                   "expected_negative_mitten_failed_checks": 432,
                   "causal_reconstructed_log_prior_matches_source": prior_matches,
                   "source_files_verified": len(source_manifest["files"]),
                   "scope": "Exact saved-state certificate checks and algebra. Zero syndrome sampling and zero native decoder calls."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        # Keep generated verification records available after the isolated copy is removed.
        for path in work.glob("research/**/*.json"):
            source = ROOT / path.relative_to(work)
            if not source.exists() or source.read_bytes() != path.read_bytes():
                target = output / "records" / path.relative_to(work / "research")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
