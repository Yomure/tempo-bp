"""Finite-trajectory identity against current production, plus trace consistency."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import tempo_bp as prod
import tempo_loop as diag
import stim

ROOT = Path(__file__).resolve().parents[3]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT/'research/loop_gain_population/validation/identity.json')
    a = ap.parse_args()
    start = time.time()
    rows = []
    for code in ('bb144', 'bb72'):
        circuit_path = ROOT/f'examples/circuits/{code}_memory_x_p0.004.stim'
        c = stim.Circuit.from_file(str(circuit_path))
        m = prod.dem_to_matrices(c.detector_error_model(decompose_errors=False))
        syndromes = c.compile_detector_sampler(seed=2026111302).sample(1000)
        for adapt in (True, False):
            params = prod.load_profile(code).replace(adapt=adapt, total_iter=300)
            production = prod.TempoBP(m.check_matrix, m.priors, params)
            research = diag.TempoBP(m.check_matrix, m.priors, diag.TempoParams(**params.as_dict()))
            fields = ['decoding', 'valid', 'iterations', 'gamma_updates', 'prior_cost', 'warmup_iterations', 'main_iterations']
            equal = dict.fromkeys(fields, True)
            for offset in range(0, 1000, 100):
                x = production.decode_batch(syndromes[offset:offset+100], shot_offset=offset)
                y = research.decode_batch(syndromes[offset:offset+100], shot_offset=offset)
                for key in fields:
                    equal[key] &= bool(np.array_equal(x[key], y[key]))
            initial_equal = all(np.array_equal(production.initial_memory(i), research.initial_memory(i)) for i in (0,1,17,999))
            # Trace observability cannot alter decisions, iteration counts, costs or controller updates.
            x = production.decode_batch(syndromes[:64])
            z = research.decode_batch_trace(syndromes[:64], amplitude_limit=1e300, median_stride=50, tail=200)
            trace_equal = {k: bool(np.array_equal(x[k], z[k])) for k in fields if k != 'decoding'}
            assert not np.any(z['diagnostic_stopped'])
            assert np.all(z['gamma_counts'].sum(axis=1) == z['n_free'])
            assert np.all(z['gamma_exact_counts'].sum(axis=1) == z['n_free'])
            for i in (0,1,17):
                for cap in (30,75,150,300):
                    short = diag.TempoBP(m.check_matrix, m.priors, diag.TempoParams(**params.replace(total_iter=cap).as_dict()))
                    o = short.decode(syndromes[i], shot=i)
                    t = o['iterations'] - 1
                    assert o['final_abs_posterior'] == z['trace_max'][i,t]
                    if np.isfinite(z['trace_median'][i,t]):
                        r = np.asarray(o['posterior'])
                        assert np.median(np.abs(r[np.isfinite(r)])) == z['trace_median'][i,t]
            row = dict(code=code, adapt=adapt, control_mode=0, shots=1000, cap=300,
                       sample_seed=2026111302, decoder_seed=params.seed, fields=equal,
                       initial_memory_identical=initial_equal, trace_fields=trace_equal,
                       trace_check_shots=64, trace_cap_checkpoint_consistency=True,
                       circuit_sha256=sha(circuit_path))
            assert all(equal.values()) and initial_equal and all(trace_equal.values()), row
            rows.append(row)
            print(json.dumps(row), flush=True)
    # Explicit large-amplitude threshold stop is a diagnostic censoring flag.
    p = diag.load_profile('bb72').replace(total_iter=100, adapt=False, init_gamma_min=.4, init_gamma_max=.4)
    dec = diag.TempoBP(m.check_matrix,m.priors,p)
    z = dec.decode_batch_trace(syndromes[:32],amplitude_limit=20)
    assert np.all(z['valid'] | z['diagnostic_stopped'] | (z['iterations']==100))
    assert not np.any(z['valid'] & z['diagnostic_stopped'])
    out = dict(passed=True, rows=rows, seconds=time.time()-start,
               production_binary=str(prod._core.__file__), research_binary=str(diag._core.__file__),
               production_binary_sha256=sha(prod._core.__file__), research_binary_sha256=sha(diag._core.__file__),
               threshold_stop_passed=True, threshold_stopped_shots=int(z['diagnostic_stopped'].sum()),
               python=platform.python_version(), machine=platform.uname()._asdict(),
               threads=os.environ.get('RAYON_NUM_THREADS'),
               note='Finite tested trajectories only; inherited E1 nonfinite handling differs from production assertions.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__ == '__main__':
    main()
