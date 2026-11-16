"""Finite same-machine comparison; not a performance experiment."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
import stim
import tempo_bp
import tempo_bp._core
import relay_bp._relay_bp as frozen

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("frozen_check", ROOT / "reproduce/verify_against_frozen.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
manifest = json.loads(v.MANIFEST.read_text())
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--shots', type=int, default=8, help='fresh test inputs per BB circuit')
ap.add_argument('--output', type=Path, help='optional JSON receipt')
a = ap.parse_args()
if a.shots <= 0:
    ap.error('--shots must be positive')
rows = []
started = time.time()

def check(label, h, priors, syndromes, kw):
    ours = tempo_bp.TempoBP(h, priors, v.to_params(kw))
    ref = frozen._bp.SgamStandaloneExperimentDecoderF64(h.tocsr().astype(np.uint8), priors, **kw)
    counts = dict(shots=len(syndromes), valid=0, warmup_failed=0, updates=0, posterior_bit_mismatches=0)
    for k, syndrome in enumerate(syndromes):
        a = ours.decode(syndrome, shot=k)
        b = ref.decode_candidates(syndrome, global_shot_id=k)
        for ak, bk in [("valid", "success"), ("iterations", "iterations"), ("gamma_updates", "gamma_updates"),
                       ("warmup_iterations", "prepass_iterations"), ("main_iterations", "main_iterations")]:
            assert a[ak] == b[bk], (label, k, ak, a[ak], b[bk])
        assert np.array_equal(a["decoding"], b["decoding"]), (label, k, "decoding")
        cost = b["decoding_quality"] if b["success"] else np.inf
        assert np.float64(a["prior_cost"]).tobytes() == np.float64(cost).tobytes(), (label, k, "cost")
        fixed = np.asarray(b["fixed_mask"], bool)
        # Frozen core and public API use different markers for peeled variables.
        equal = np.array_equal(a["posterior"][~fixed].view(np.uint64), b["posterior_ratios"][~fixed].view(np.uint64))
        counts["posterior_bit_mismatches"] += int(not equal)
        assert equal, (label, k, "free posterior bits")
        counts["valid"] += int(a["valid"])
        counts["warmup_failed"] += int(a["warmup_iterations"] > 0 and a["main_iterations"] > 0)
        counts["updates"] += a["gamma_updates"]
    row = dict(label=label, total_iter=kw["total_iter"], warmup=kw["pre_iter"],
               K=kw["adaptive_gamma_update_interval"], **counts)
    print(json.dumps(row), flush=True)
    rows.append(row)

banks = {}
for n in (72, 144):
    c = stim.Circuit.from_file(str(ROOT / f"examples/circuits/bb{n}_memory_x_p0.004.stim"))
    m = tempo_bp.dem_to_matrices(c.detector_error_model(decompose_errors=False))
    syndromes = c.compile_detector_sampler(seed=20261116).sample(a.shots).astype(np.uint8)
    banks[n] = m, syndromes
for cell, arm in v.ARMS:
    m, syndromes = banks[72 if cell.startswith("BB72") else 144]
    check(cell + "/" + arm, m.check_matrix, m.priors, syndromes, v.frozen_kwargs(manifest, cell, arm))

# An inconsistent graph forces every update boundary, including a failed warm-up.
for warmup, interval in [(0, 1), (0, 4), (0, 80), (80, 1), (80, 16), (80, 80)]:
    kw = dict(v.frozen_kwargs(manifest, *v.ARMS[0]))
    kw.update(total_iter=257, pre_iter=warmup, adaptive_gamma_update_interval=interval)
    h = sparse.csr_matrix([[1, 1], [1, 1]], dtype=np.uint8)
    check(f"forced-invalid/W{warmup}/K{interval}", h, np.array([.1, .2]), np.tile([0, 1], (8, 1)).astype(np.uint8), kw)

summary = dict(passed=True, scope="Same-machine finite identity, regenerated smoke syndromes, no saved Linux-output comparison",
               shots=sum(r["shots"] for r in rows), rows=rows, seconds=time.time()-started,
               python_version=sys.version.split()[0], versions={"numpy":np.__version__, "stim":stim.__version__},
               binaries={name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for name,p in [("tempo_bp",tempo_bp._core.__file__), ("relay_bp",frozen.__file__)]})
if a.output:
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + "\n")
print(f"PASS: {summary['shots']} configuration/input comparisons")
