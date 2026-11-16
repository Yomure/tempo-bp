#!/usr/bin/env python3
"""Decode one arm on one cohort and write per-shot arrays."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=C.CODE_ORDER, required=True)
    ap.add_argument("--arm", choices=C.ARM_ORDER, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    cfg = C.CODES[a.code]
    chunk = a.chunk or {"gross": 1000, "bb72": 1000, "coset128": 500, "lp20": 100}[a.code]
    out_path = a.out or (C.ABL / "results" / "per_shot" / f"{a.code}_{a.arm}.npz")
    out = C.decode_arm(a.code, a.arm, a.start, a.stop, chunk=chunk)
    C.save_per_shot(out_path, out)
    fail = C.failure_flags(out["valid"], out["wrong"])
    rec = {
        "code": a.code,
        "arm": a.arm,
        "shots": int(len(fail)),
        "start": int(a.start),
        "stop": int(a.start + len(fail)),
        "failures": int(fail.sum()),
        "not_converged": int((~out["valid"]).sum()),
        "wrong_class": int((out["valid"] & out["wrong"]).sum()),
        "nonfinite": int(out["nonfinite"].sum()),
        "mean_iterations": float(out["iterations"].mean()),
        "p99_iterations": float(np.quantile(out["iterations"], 0.99)),
        "seconds": float(out["seconds"]),
        "out": str(out_path),
    }
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
