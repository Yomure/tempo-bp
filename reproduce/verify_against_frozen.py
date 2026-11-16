"""Check that tempo_bp reproduces the frozen decoder core shot by shot.

Requires the unpacked BB archive (data/bb/raw) and the frozen core installed as
`relay_bp` in the same environment (see reproduce/README.md). For every shot it
compares tempo_bp with the frozen core (same machine) and with the saved
server outputs:

    python reproduce/verify_against_frozen.py --raw <unpacked BB archive> --shots 3000
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from tempo_bp import TempoBP, TempoParams, load_ensemble, load_profile

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "runners/bb_main/manifest-v7.json"
RENAME = {
    "adaptive_gamma_gamma_min": "gamma_min",
    "adaptive_gamma_gamma_max": "gamma_max",
    "adaptive_gamma_initial_gamma_min": "init_gamma_min",
    "adaptive_gamma_initial_gamma_max": "init_gamma_max",
    "adaptive_gamma_kappa0": "kappa0",
    "adaptive_gamma_confidence_temperature": "confidence_temperature",
    "adaptive_gamma_beta": "beta",
    "adaptive_gamma_zeta": "zeta",
    "adaptive_gamma_target_temperature": "target_temperature",
    "adaptive_gamma_denominator_delta": "denominator_eps",
    "adaptive_gamma_update_interval": "update_interval",
    "pre_iter": "warmup_iter",
    "total_iter": "total_iter",
    "seed": "seed",
}
ARMS = [
    ("BB72-p004-single", "SGAM"),
    ("BB72-p004-single", "SGAM-off"),  # TEMPO-static
    ("BB144-p004-single", "SGAM"),
    ("BB144-p004-ensemble-seed1", "M01"),
    ("BB144-p004-ensemble-seed1", "M08"),
    ("BB144-p004-ensemble-seed1", "M15"),
    ("BB72-p004-ensemble-seed1", "M07"),  # K = 1
    ("BB72-p004-ensemble-seed1", "M08"),  # K = 80
    ("BB72-p004-ensemble-seed1", "M09"),  # P = 80 warm-up, K = 16
]


def frozen_kwargs(manifest, cell, arm):
    c = next(c for c in manifest["cells"] if c["id"] == cell)
    return next(a for a in c["arms"] if a["id"] == arm)["kwargs"]


def to_params(kw):
    p = {RENAME[k]: v for k, v in kw.items() if k in RENAME}
    return TempoParams().replace(**p, alpha=float(kw["alpha"]), adapt=kw["family"] == "sgam")


def load_bank(raw, n):
    d = raw / f"repo/tmp/bb_ablation/banks/BB{n}-X-p004/structure_member_selection"
    z = np.load(d / "H.npz")
    h = sparse.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return h, np.load(d / "samples.npz")["priors"]


def load_saved(cell_dir, arm, cols):
    parts = [np.load(f) for f in sorted((cell_dir / "arms" / arm).glob("*.npz"))]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    corr = np.unpackbits(cat("corrections"), axis=1, bitorder="little")[:, :cols]
    return cat("iterations"), corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="unpacked data/bb/raw archive")
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--no-frozen", action="store_true", help="skip the same-machine frozen comparison")
    a = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    cells = a.raw / "results/sgam-first-paper-v5-20261030-recovery1/cells"
    frozen = None
    if not a.no_frozen:
        from relay_bp import _relay_bp

        frozen = _relay_bp._bp.SgamStandaloneExperimentDecoderF64

    # The packaged profiles are the formal-run kwargs.
    assert load_profile("bb72") == to_params(frozen_kwargs(manifest, "BB72-p004-single", "SGAM"))
    assert load_profile("bb144") == to_params(frozen_kwargs(manifest, "BB144-p004-single", "SGAM"))
    members, cap = load_ensemble("bb144-m15")
    for i, m in enumerate(members):
        kw = frozen_kwargs(manifest, "BB144-p004-ensemble-seed1", f"M{i + 1:02d}")
        assert m.replace(total_iter=cap, seed=1) == to_params(kw)

    failed = False
    for cell, arm in ARMS:
        n = 72 if cell.startswith("BB72") else 144
        h, priors = load_bank(a.raw, n)
        s = np.load(cells / cell / "samples.npz")
        det = np.ascontiguousarray(s["detectors"][: a.shots], dtype=np.uint8)
        shots = s["shot_id"][: a.shots]
        kw = frozen_kwargs(manifest, cell, arm)
        ours = TempoBP(h, priors, to_params(kw)).decode_batch(det, shots)
        it_saved, corr_saved = load_saved(cells / cell, arm, h.shape[1])
        saved_diff = int(np.sum((it_saved[: a.shots] != ours["iterations"])
                                | np.any(corr_saved[: a.shots] != ours["decoding"], axis=1)))
        line = f"{cell:28s} {arm:9s} shots={a.shots}  differs from saved server output: {saved_diff}"
        if frozen is not None:
            ref = frozen(h.tocsr().astype(np.uint8), np.asarray(priors, dtype=np.float64), **kw)
            diff = 0
            for k in range(a.shots):
                r = ref.decode_candidates(det[k], global_shot_id=int(shots[k]))
                cost = r["decoding_quality"] if r["success"] else np.inf
                diff += (r["iterations"] != ours["iterations"][k]
                         or not np.array_equal(r["decoding"], ours["decoding"][k])
                         or np.float64(cost).tobytes() != np.float64(ours["prior_cost"][k]).tobytes())
            failed |= diff > 0
            line += f"  differs from frozen core (same machine): {diff}"
        print(line)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
