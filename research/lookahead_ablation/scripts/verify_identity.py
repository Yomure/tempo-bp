#!/usr/bin/env python3
"""Local implementation checks required before the full cohort runs.

1. On 200 gross-code shots, with the controller disabled, lookahead,
   current_field and stale_field must give bit-identical trajectories.
2. The new lookahead mode must equal the unmodified research decoder
   (research/mechanism/ablation_core) exactly on this machine.
3. The cheap current_field implementation (skip early check pass) must equal
   the explicit Q^(t) implementation.
4. Chunked decoding with global shot indices must equal one batch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

N = 200
KEYS = [
    "valid",
    "iterations",
    "prior_cost",
    "max_abs_posterior",
    "final_abs_posterior",
    "nonfinite",
    "ctrl_events",
    "ctrl_dgamma",
    "decoding",
]


def equal(a, b):
    return {k: bool(np.array_equal(np.asarray(a[k]), np.asarray(b[k]))) for k in KEYS}


def old_decoder(out_path: Path):
    old_py = C.REPO / "research" / "mechanism" / "ablation_core" / "python"
    if not old_py.exists():
        raise RuntimeError(f"unmodified decoder package not found: {old_py}")
    code = f"""
import json, numpy as np, stim
import tempo_ablate as ta
circuit = {str(C.CODES['gross']['circuit'])!r}
cohort = {str(C.CODES['gross']['cohort'])!r}
out = {str(out_path)!r}
c = stim.Circuit.from_file(circuit)
m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
z = np.load(cohort)
det, obs = z['det'][:{N}], z['obs'][:{N}]
base = ta.load_profile('bb144').replace(total_iter=10000, seed=0)
o = ta.TempoBP(m.check_matrix, m.priors, base).decode_batch(det)
O = m.observables_matrix.tocsr()
wrong = ((O @ o['decoding'].T).T % 2 != obs).any(axis=1)
keys = {KEYS!r}
np.savez(out, **{{k: o[k] for k in keys}}, wrong=wrong)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(old_py)
    env.setdefault("RAYON_NUM_THREADS", "8")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def main():
    C.ABL.joinpath("results").mkdir(parents=True, exist_ok=True)
    cfg = C.CODES["gross"]
    det, obs = C.load_cohort("gross")
    det = det[:N]
    obs = obs[:N]
    m = C.load_matrices("gross")

    # 1. Controller disabled: the three field modes must be identical.
    disabled = {}
    for arm in C.ARM_ORDER:
        disabled[arm] = C.decode_arm("gross", arm, 0, N, chunk=100, adapt=False, return_decoding=True)
    disabled_cmp = {
        "current_field_vs_lookahead": equal(disabled["lookahead"], disabled["current_field"]),
        "stale_field_vs_lookahead": equal(disabled["lookahead"], disabled["stale_field"]),
    }

    # 2. New lookahead vs the unmodified research decoder.
    new_la = C.decode_arm("gross", "lookahead", 0, N, chunk=100, adapt=True, return_decoding=True)
    with tempfile.TemporaryDirectory() as td:
        old_path = Path(td) / "old.npz"
        old_decoder(old_path)
        old = {k: np.asarray(v) for k, v in np.load(old_path).items()}
    old_cmp = equal(new_la, old)
    old_cmp["wrong"] = bool(np.array_equal(C.failure_flags(new_la["valid"], new_la["wrong"]), old["wrong"]))
    old_fail = int(old["wrong"].sum() + (~old["valid"]).sum() - (old["wrong"] & ~old["valid"]).sum())
    new_fail = int(C.failure_flags(new_la["valid"], new_la["wrong"]).sum())

    # 3. Cheap current_field vs explicit Q^(t).
    explicit = C.decode_arm("gross", "current_field", 0, N, chunk=100, adapt=True, field_mode=3, return_decoding=True)
    explicit_cmp = equal(C.decode_arm("gross", "current_field", 0, N, chunk=100, adapt=True, return_decoding=True), explicit)

    # 4. Chunking invariance.
    a = C.decode_arm("gross", "lookahead", 0, N // 2, chunk=50, adapt=True, return_decoding=True)
    b = C.decode_arm("gross", "lookahead", N // 2, N, chunk=50, adapt=True, return_decoding=True)
    joined = {k: np.concatenate([a[k], b[k]], axis=0) for k in KEYS}
    chunk_cmp = equal(new_la, joined)

    # Stored gross reference first 200 (same locally generated cohort).
    ref = C.load_reference("gross")
    ref_fail = C.failure_flags(ref["valid"][:N], ref["wrong"][:N])
    new_fail_mask = C.failure_flags(new_la["valid"], new_la["wrong"])
    ref_cmp = {
        "valid": bool(np.array_equal(new_la["valid"], ref["valid"][:N])),
        "wrong": bool(np.array_equal(new_la["wrong"], ref["wrong"][:N])),
        "iterations": bool(np.array_equal(new_la["iterations"], ref["iterations"][:N])),
        "failure_status": bool(np.array_equal(new_fail_mask, ref_fail)),
    }

    old_bin = C.REPO / "research" / "mechanism" / "ablation_core" / "python" / "tempo_ablate" / "_core.cpython-312-darwin.so"
    rec = {
        "n_shots": N,
        "cohort": "gross",
        "controller_disabled_identical": disabled_cmp,
        "lookahead_equals_unmodified_decoder": old_cmp,
        "unmodified_decoder_binary_sha256": C.sha256_file(old_bin) if old_bin.exists() else None,
        "lookahead_failures_200": new_fail,
        "unmodified_failures_200": old_fail,
        "current_field_skip_vs_explicit": explicit_cmp,
        "chunked_equals_single_batch": chunk_cmp,
        "gross_stored_reference_first_200": ref_cmp,
        "stored_reference_failures_200": int(ref_fail.sum()),
    }
    all_ok = (
        all(disabled_cmp.values())
        and all(old_cmp.values())
        and all(explicit_cmp.values())
        and all(chunk_cmp.values())
        and all(ref_cmp.values())
    )
    rec["all_checks_pass"] = bool(all_ok)
    out = C.ABL / "results" / "verification.json"
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
