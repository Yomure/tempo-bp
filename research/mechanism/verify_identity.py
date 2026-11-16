"""Mode 0 of the research core must reproduce the production decoder exactly."""
import numpy as np, stim, time
from pathlib import Path
import tempo_bp, tempo_ablate
ROOT = Path(__file__).resolve().parents[2]
for code, n in (("bb144", 3000), ("bb72", 3000)):
    c = stim.Circuit.from_file(str(ROOT / f"examples/circuits/{code}_memory_x_p0.004.stim"))
    m = tempo_bp.dem_to_matrices(c.detector_error_model(decompose_errors=False))
    det, obs = c.compile_detector_sampler(seed=5).sample(n, separate_observables=True)
    prm = tempo_bp.load_profile(code)
    a = tempo_bp.TempoBP(m.check_matrix, m.priors, prm).decode_batch(det)
    b = tempo_ablate.TempoBP(m.check_matrix, m.priors, tempo_ablate.TempoParams(**prm.as_dict())).decode_batch(det)
    same = all(np.array_equal(a[k], b[k]) for k in ("decoding", "valid", "iterations", "gamma_updates", "prior_cost"))
    ev = b["ctrl_events"].sum(axis=0)
    print(code, "identical:", same, "| unconverged", (~a["valid"]).mean(), "| ctrl events lower/upper/interior share", np.round(ev / ev.sum(), 5),
          "| dgamma share", np.round(b["ctrl_dgamma"].sum(axis=0) / b["ctrl_dgamma"].sum(), 4), "| max|R| quantiles", np.quantile(b["max_abs_posterior"], [.5, .99, 1.0]).round(1), "nonfinite", int(b["nonfinite"].sum()))
    # static (adapt off) agreement too
    a = tempo_bp.TempoBP(m.check_matrix, m.priors, prm, adapt=False, total_iter=3000).decode_batch(det[:600])
    b = tempo_ablate.TempoBP(m.check_matrix, m.priors, tempo_ablate.TempoParams(**prm.as_dict()), adapt=False, total_iter=3000).decode_batch(det[:600])
    print("   static identical:", all(np.array_equal(a[k], b[k]) for k in ("decoding", "valid", "iterations")), "unconverged", (~a["valid"]).mean(), "nonfinite", int(b["nonfinite"].sum()))
