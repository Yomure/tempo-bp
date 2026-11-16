"""Shared configuration and I/O for the E3b look-ahead ablation."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

ABL = Path(__file__).resolve().parents[1]
REPO = ABL.parents[1]
CORE_PY = ABL / "research_core" / "python"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

import tempo_ablate as ta  # noqa: E402

ARM_FIELD_MODE = {"lookahead": 0, "current_field": 1, "stale_field": 2}
ARM_ORDER = ["lookahead", "current_field", "stale_field"]
CODE_ORDER = ["gross", "coset128", "bb72", "lp20"]

CODES = {
    "gross": {
        "label": "gross (BB144)",
        "shots": 10000,
        "cap": 10000,
        "profile": "bb144",
        "circuit": REPO / "examples/circuits/bb144_memory_x_p0.004.stim",
        "matrices_dir": None,
        "cohort": ABL / "data/cohorts/gross.npz",
        "reference": ABL / "data/reference/tempo_gross.npz",
        "stored_summary": ABL / "data/stored_arms/gross.json",
        "stored_failures": 75,
    },
    "coset128": {
        "label": "Coset-128",
        "shots": 10000,
        "cap": 3000,
        "profile": "bb144",
        "circuit": REPO / "tmp/mechanism_population/transfer/circuits/coset128/circuit.stim",
        "matrices_dir": REPO / "tmp/mechanism_population/transfer/circuits/coset128",
        "cohort": ABL / "data/cohorts/coset128.npz",
        "reference": ABL / "data/reference/tempo_coset128.npz",
        "stored_summary": ABL / "data/stored_arms/coset128.json",
        "stored_failures": 509,
    },
    "bb72": {
        "label": "[[72,12,6]] (BB72)",
        "shots": 10000,
        "cap": 10000,
        "profile": "bb72",
        "circuit": REPO / "examples/circuits/bb72_memory_x_p0.004.stim",
        "matrices_dir": None,
        "cohort": ABL / "data/cohorts/bb72.npz",
        "reference": ABL / "data/reference/tempo_bb72.npz",
        "stored_summary": ABL / "data/stored_arms/bb72.json",
        "stored_failures": 454,
    },
    "lp20": {
        "label": "LP20",
        "shots": 2000,
        "cap": 3000,
        "profile": "bb144",
        "circuit": REPO / "tmp/mechanism_population/transfer/circuits/lp20/circuit.stim",
        "matrices_dir": REPO / "tmp/mechanism_population/transfer/circuits/lp20",
        "cohort": ABL / "data/cohorts/lp20.npz",
        "reference": ABL / "data/reference/tempo_lp20.npz",
        "stored_summary": ABL / "data/stored_arms/lp20.json",
        "stored_failures": 38,
    },
}

# Content hashes recorded by the stored E1 study for the two transfer codes.
EXPECTED_MATRIX_HASHES = {
    "coset128": {
        "check_matrix": "d6e621e9b21bf7ccf1e38444a0175660da0114085a997b7c0ba82ecf900d74e3",
        "observables_matrix": "71ee0f28f1a52211a6adb894792f897f56f6b6ab6a5a9cb980f13861b83ece23",
        "priors": "35291ade11c0d6975385e2cde4aea77bd8db0192010f1e952de9e6c25e1eb2f2",
    },
    "lp20": {
        "check_matrix": "fccde8c0bd3bbb9082f4e597d0d001d7e0bcedf512295456cedf611387ce04cf",
        "observables_matrix": "607471dd9a5e8a3fca7713133b8f1fc09f764bc6d6510b387c9d2a832e19d75e",
        "priors": "56b7aa577f4b6a5a2c8b9c513f0d1e75cf4368d6945129b1d3454a8e127effbd",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matrix_hashes(m) -> dict:
    out = {}
    for key in ["check_matrix", "observables_matrix"]:
        x = sparse.csr_matrix(getattr(m, key))
        x.sum_duplicates()
        x.eliminate_zeros()
        h = hashlib.sha256()
        for arr in [
            np.array(x.shape, dtype="<i8"),
            x.indptr.astype("<i8"),
            x.indices.astype("<i8"),
            x.data.astype("u1"),
        ]:
            h.update(arr.tobytes())
        out[key] = h.hexdigest()
    out["priors"] = hashlib.sha256(np.asarray(m.priors, dtype="<f8").tobytes()).hexdigest()
    return out


@lru_cache(maxsize=None)
def load_matrices(code: str):
    cfg = CODES[code]
    if cfg["matrices_dir"] is not None:
        d = Path(cfg["matrices_dir"])
        H = sparse.load_npz(d / "H.npz").tocsr()
        O = sparse.load_npz(d / "O.npz").tocsr()
        priors = np.load(d / "priors.npy")
        m = SimpleNamespace(check_matrix=H, observables_matrix=O, priors=priors)
        got = matrix_hashes(m)
        if code in EXPECTED_MATRIX_HASHES:
            for k, v in EXPECTED_MATRIX_HASHES[code].items():
                if got[k] != v:
                    raise RuntimeError(f"{code}: matrix hash mismatch for {k}: {got[k]} != {v}")
    else:
        import stim

        c = stim.Circuit.from_file(str(cfg["circuit"]))
        m = ta.dem_to_matrices(c.detector_error_model(decompose_errors=False))
    return m


@lru_cache(maxsize=None)
def load_cohort(code: str):
    z = np.load(CODES[code]["cohort"])
    det = np.ascontiguousarray(z["det"], dtype=np.uint8)
    obs = np.ascontiguousarray(z["obs"], dtype=np.uint8)
    if det.shape[0] != CODES[code]["shots"]:
        raise RuntimeError(f"{code}: cohort has {det.shape[0]} shots, expected {CODES[code]['shots']}")
    return det, obs


@lru_cache(maxsize=None)
def load_reference(code: str):
    z = np.load(CODES[code]["reference"])
    out = {k: np.asarray(z[k]) for k in z.files}
    if "max_abs_posterior" not in out and "max_abs" in out:
        out["max_abs_posterior"] = out["max_abs"]
    if "final_abs_posterior" not in out and "final_abs" in out:
        out["final_abs_posterior"] = out["final_abs"]
    return out


@lru_cache(maxsize=None)
def load_stored_arms(code: str) -> dict:
    d = json.loads(Path(CODES[code]["stored_summary"]).read_text())
    rows = d if isinstance(d, list) else d["rows"]
    out = {}
    for r in rows:
        r = dict(r)
        r["arm"] = r.get("arm") or r.get("name")
        r["not_converged"] = r.get("not_converged", r.get("unconverged"))
        r["wrong_class"] = r.get("wrong_class")
        out[r["arm"]] = r
    return out


def failure_flags(valid, wrong):
    valid = np.asarray(valid, dtype=bool)
    wrong = np.asarray(wrong, dtype=bool)
    return (~valid) | wrong


def base_params(code: str, arm: str, adapt: bool = True):
    cfg = CODES[code]
    return ta.load_profile(cfg["profile"]).replace(
        total_iter=cfg["cap"], seed=0, field_mode=ARM_FIELD_MODE[arm], adapt=adapt
    )


def decode_arm(
    code: str,
    arm: str,
    start: int = 0,
    stop: int | None = None,
    chunk: int = 500,
    field_mode: int | None = None,
    adapt: bool = True,
    return_decoding: bool = False,
):
    """Decode a shot range with global shot indices (batching-independent RNG)."""
    cfg = CODES[code]
    det, obs = load_cohort(code)
    stop = len(det) if stop is None else int(stop)
    start = int(start)
    if not (0 <= start < stop <= len(det)):
        raise ValueError(f"invalid range {start}:{stop} for {len(det)} shots")
    m = load_matrices(code)
    p = base_params(code, arm, adapt=adapt)
    if field_mode is not None:
        p = p.replace(field_mode=int(field_mode))
    decoder = ta.TempoBP(m.check_matrix, m.priors, p)
    O = sparse.csr_matrix(m.observables_matrix)

    keys = [
        "valid",
        "iterations",
        "prior_cost",
        "max_abs_posterior",
        "final_abs_posterior",
        "nonfinite",
        "ctrl_events",
        "ctrl_dgamma",
    ]
    acc = {k: [] for k in keys}
    wrong_parts = []
    decoding_parts = []
    t0 = time.monotonic()
    for a in range(start, stop, chunk):
        b = min(stop, a + chunk)
        o = decoder.decode_batch(det[a:b], shots=np.arange(a, b, dtype=np.uint64))
        for k in keys:
            acc[k].append(np.asarray(o[k]))
        logical = (O @ np.asarray(o["decoding"], dtype=np.uint8).T).T % 2
        if return_decoding:
            decoding_parts.append(np.asarray(o["decoding"], dtype=np.uint8))
        wrong_parts.append((logical.astype(np.uint8) != obs[a:b]).any(axis=1))
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    out["wrong"] = np.concatenate(wrong_parts, axis=0).astype(bool)
    if return_decoding:
        out["decoding"] = np.concatenate(decoding_parts, axis=0)
    out["shots"] = np.arange(start, stop, dtype=np.int64)
    out["seconds"] = np.array(time.monotonic() - t0, dtype=np.float64)
    return out


def save_per_shot(path: Path, out: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(
        tmp,
        valid=out["valid"],
        wrong=out["wrong"],
        iterations=out["iterations"],
        prior_cost=out["prior_cost"],
        max_abs_posterior=out["max_abs_posterior"],
        final_abs_posterior=out["final_abs_posterior"],
        nonfinite=out["nonfinite"],
        ctrl_events=out["ctrl_events"],
        ctrl_dgamma=out["ctrl_dgamma"],
        shots=out["shots"],
        seconds=out["seconds"],
    )
    tmp.replace(path)


def load_per_shot(code: str, arm: str) -> dict | None:
    p = ABL / "results" / "per_shot" / f"{code}_{arm}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: np.asarray(z[k]) for k in z.files}


def exact_binomial_ci(k: int, n: int, level: float = 0.95):
    """Clopper-Pearson exact interval."""
    from scipy.stats import beta

    alpha = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def mcnemar_exact(lookahead_fail, arm_fail):
    """Two-sided exact McNemar P from discordant counts."""
    from scipy.stats import binomtest

    a = np.asarray(lookahead_fail, dtype=bool)
    b = np.asarray(arm_fail, dtype=bool)
    n01 = int(np.sum(~a & b))  # lookahead success, arm failure
    n10 = int(np.sum(a & ~b))  # lookahead failure, arm success
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(min(n01, n10), n, 0.5, alternative="two-sided").pvalue)
    return n01, n10, p


def holm(pvals):
    """Holm adjusted p-values; input is a sequence, output same order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj
