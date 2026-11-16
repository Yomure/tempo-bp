#!/usr/bin/env python3
"""Run the three arms in cohort order, refreshing the report after each cohort."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def run(cmd, log):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    with open(log, "a") as f:
        f.write("+ " + " ".join(str(x) for x in cmd) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"command failed with {rc}: {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", choices=C.CODE_ORDER, default=C.CODE_ORDER)
    ap.add_argument("--arms", nargs="+", choices=C.ARM_ORDER, default=C.ARM_ORDER)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--lp20-shots", type=int, default=None, help="optional partial LP20 cap")
    a = ap.parse_args()
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    log = C.ABL / "logs" / "run.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    for code in a.codes:
        for arm in a.arms:
            path = C.ABL / "results" / "per_shot" / f"{code}_{arm}.npz"
            expected = C.CODES[code]["shots"]
            if code == "lp20" and a.lp20_shots:
                expected = min(expected, a.lp20_shots)
            if path.exists() and not a.force:
                try:
                    import numpy as np

                    with np.load(path) as z:
                        n = len(z["valid"])
                    if n == expected:
                        print(f"skip existing {path.name} ({n} shots)", flush=True)
                        continue
                except Exception:
                    pass
            cmd = [py, str(C.ABL / "scripts" / "run_arm.py"), "--code", code, "--arm", arm]
            if code == "lp20" and a.lp20_shots:
                cmd += ["--stop", str(a.lp20_shots)]
            run(cmd, log)
        # Refresh partial analysis/report after the cohort.
        run([py, str(C.ABL / "scripts" / "analyze.py")], log)
        run([py, str(C.ABL / "scripts" / "render_readme.py")], log)


if __name__ == "__main__":
    main()
