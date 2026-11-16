"""Rebuild the four paper transfer circuits using byte-preserved frozen sources.

Only Python imports and the legacy noise import are routed to vendored copies.
No code matrices, schedule, boundary rule, noise rule, or DEM conversion is edited.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(code, output):
    import numpy as np
    import scipy
    import stim
    from scipy import sparse

    reference = json.loads((HERE / "references.json").read_text())[code]
    source_manifest = json.loads((HERE / "source_manifest.json").read_text())
    for rel, info in source_manifest.items():
        assert digest(HERE / rel) == info["sha256"], f"frozen source changed: {rel}"
    vendor = HERE / "vendor"
    noise = load("transfer_frozen_noise", vendor / "noise.py")
    converter = load("transfer_production_dem", vendor / "dem.py")
    if code == "mitten540":
        modules = vendor / "mitten/scripts"
        adapter_name = "mitten540_circuit_adapter"
    else:
        modules = vendor / ("coset128" if code == "coset128" else "lp20_kasai")
        adapter_name = "sgam_qldpc_circuit_codes"
    load("sgam_qldpc_pilot_codes", modules / "sgam_qldpc_pilot_codes.py")
    adapter = load(adapter_name, modules / (adapter_name + ".py"))
    adapter._noise_function = lambda: noise.insert_uniform_academic_circuit_noise
    started = time.time()
    circuit, metadata = adapter.build_circuit(code, reference["p"], reference["rounds"])
    dem = circuit.detector_error_model(decompose_errors=False)
    matrices = converter.dem_to_matrices(dem)
    output = Path(output) / code
    output.mkdir(parents=True, exist_ok=True)
    (output / "circuit.stim").write_text(str(circuit))
    (output / "model.dem").write_text(str(dem))
    sparse.save_npz(output / "H.npz", matrices.check_matrix)
    sparse.save_npz(output / "O.npz", matrices.observables_matrix)
    np.save(output / "priors.npy", matrices.priors)
    actual = dict(H_shape=list(matrices.check_matrix.shape),
                  O_shape=list(matrices.observables_matrix.shape),
                  H_nnz=int(matrices.check_matrix.nnz))
    expected = reference["original_input_metadata"]
    checks = {key: actual[key] == expected[key] for key in actual}
    circuit_sha = digest(output / "circuit.stim")
    original_sha = reference.get("original_circuit_sha256")
    if original_sha:
        checks["circuit_sha256_exact"] = circuit_sha == original_sha
    result = dict(code=code, p=reference["p"], rounds=reference["rounds"],
                  machine=platform.platform(), python=sys.version,
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, stim=stim.__version__),
                  circuit_metadata=metadata, **actual,
                  checks=checks, structure_pass=all(checks.values()),
                  hashes={p.name: digest(p) for p in output.iterdir() if p.is_file()},
                  reference=reference, build_seconds=time.time() - started)
    (output / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("code", "p", "H_shape", "H_nnz", "checks", "structure_pass", "build_seconds")}), flush=True)
    if not result["structure_pass"]:
        raise RuntimeError(f"{code}: paper circuit/DEM reproduction failed; stop transfer experiments")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=["lp20", "kasai", "coset128", "mitten540", "all"], default="all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    codes = ("lp20", "kasai", "coset128", "mitten540") if args.code == "all" else (args.code,)
    for code in codes:
        build(code, args.out)


if __name__ == "__main__":
    main()
