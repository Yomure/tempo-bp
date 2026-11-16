#!/usr/bin/env python3
"""Write manifest.json with settings, inputs and result hashes."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def cmd_version(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except Exception:
        return None


def main():
    inputs = {"cohorts": {}, "references": {}, "stored_summaries": {}, "circuits": {}, "matrices": {}, "profiles": {}}
    for code in C.CODE_ORDER:
        cfg = C.CODES[code]
        inputs["cohorts"][code] = {"path": str(cfg["cohort"]), "sha256": C.sha256_file(cfg["cohort"]), "shots": cfg["shots"]}
        inputs["references"][code] = {
            "path": str(cfg["reference"]),
            "sha256": C.sha256_file(cfg["reference"]),
            "stored_failures": cfg["stored_failures"],
        }
        inputs["stored_summaries"][code] = {"path": str(cfg["stored_summary"]), "sha256": C.sha256_file(cfg["stored_summary"])}
        inputs["circuits"][code] = {"path": str(cfg["circuit"]), "sha256": C.sha256_file(cfg["circuit"])}
        m = C.load_matrices(code)
        entry = {"content_hashes": C.matrix_hashes(m), "shape": list(m.check_matrix.shape), "nnz": int(m.check_matrix.nnz)}
        if cfg["matrices_dir"] is not None:
            d = Path(cfg["matrices_dir"])
            entry["files"] = {n: C.sha256_file(d / n) for n in ["H.npz", "O.npz", "priors.npy", "build.json"]}
        inputs["matrices"][code] = entry
        prof = C.ABL / "research_core" / "python" / "tempo_ablate" / "profiles" / f"{cfg['profile']}.json"
        inputs["profiles"][cfg["profile"]] = {"path": str(prof), "sha256": C.sha256_file(prof)}

    core_dir = C.ABL / "research_core"
    src_files = sorted((core_dir / "crates").rglob("*.rs")) + [
        core_dir / "Cargo.toml",
        core_dir / "Cargo.lock",
        core_dir / "pyproject.toml",
    ]
    scripts = sorted((C.ABL / "scripts").glob("*.py"))
    per_shot = sorted((C.ABL / "results" / "per_shot").glob("*.npz"))
    res_files = sorted((C.ABL / "results").glob("*.csv")) + sorted((C.ABL / "results").glob("*.json"))
    ver = C.ABL / "results" / "verification.json"
    manifest = {
        "experiment": "E3b look-ahead ablation, local same-build rerun",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": "Bit-identity with the stored runs is not required and was not pursued; all paired comparisons use local arms.",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "stim": __import__("stim").__version__,
            "rustc": cmd_version(["rustc", "--version"]),
            "cargo": cmd_version(["cargo", "--version"]),
        },
        "settings": {
            "sample_seed": 20261113,
            "decoder_seed": 0,
            "order": C.CODE_ORDER,
            "worker_processes": 1,
            "rayon_threads": 8,
            "codes": {
                code: {
                    "shots": C.CODES[code]["shots"],
                    "cap": C.CODES[code]["cap"],
                    "profile": C.CODES[code]["profile"],
                    "stored_failures": C.CODES[code]["stored_failures"],
                }
                for code in C.CODE_ORDER
            },
            "arms": C.ARM_FIELD_MODE,
        },
        "verification": json.loads(ver.read_text()) if ver.exists() else None,
        "inputs": inputs,
        "core": {
            "source_sha256": {str(p.relative_to(C.ABL)): C.sha256_file(p) for p in src_files},
            "binary_sha256": C.sha256_file(CORE_BIN)
            if (CORE_BIN := core_dir / "python" / "tempo_ablate" / "_core.cpython-312-darwin.so").exists()
            else None,
        },
        "scripts_sha256": {str(p.relative_to(C.ABL)): C.sha256_file(p) for p in scripts},
        "results": {
            "files_sha256": {str(p.relative_to(C.ABL)): C.sha256_file(p) for p in res_files},
            "per_shot_sha256": {str(p.relative_to(C.ABL)): C.sha256_file(p) for p in per_shot},
        },
    }
    out = C.ABL / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
