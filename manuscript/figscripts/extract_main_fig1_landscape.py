"""S4 single-shot native diagnostic; plotting never executes a decoder.

Copies the research TEMPO and frozen baseline sources into tmp/s4_landscape,
adds observational binary trace writes only, and compiles OFFLINE. Original
sources and installed packages are untouched. Run --prepare, then --extract.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'manuscript/figures/data'
WORK = ROOT / 'tmp/s4_landscape'
TEMPO = ROOT / 'research/mechanism_population/research_core'
RELAY = ROOT / 'reproduce/frozen_core'
CONFIG = OUT / 'main_fig1_b_config.json'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    for source, target in [(TEMPO, WORK/'tempo'), (RELAY, WORK/'relay')]:
        shutil.copytree(source, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('target', 'venv', '.venv', 'wheels', '__pycache__', '*.so', '*.dylib'))
    p = WORK/'tempo/crates/tempo_bp/src/decoder.rs'
    s = p.read_text()
    anchor = '            self.track_amplitude();'
    hook = '''
            // S4 observational trace only; no decoder state is changed.
            if let Ok(path) = std::env::var("S4_TRACE") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
                for v in 0..self.posterior.len() {
                    let r = if self.problem.plan.fixed[v] {
                        if self.fixed_values[v] == 0 { f64::INFINITY } else { f64::NEG_INFINITY }
                    } else { self.posterior[v] };
                    f.write_all(&r.to_le_bytes()).unwrap();
                }
            }
'''
    assert s.count(anchor) == 1
    p.write_text(s.replace(anchor, anchor+hook))
    p = WORK/'relay/crates/relay_bp/src/bp/min_sum.rs'
    s = p.read_text()
    anchor = '        debug!("Iteration {:?} end", self.current_iteration);'
    hook = '''
        // S4 modified copy: observational trace only, using public-output LLR convention.
        if let Ok(path) = std::env::var("S4_TRACE") {
            use std::io::Write;
            let r = self.build_result(detectors, self.current_iteration);
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
            for value in r.posterior_ratios.iter() { f.write_all(&value.to_le_bytes()).unwrap(); }
        }
'''
    assert s.count(anchor) == 1
    p.write_text(s.replace(anchor, anchor+hook))
    env = {**os.environ, 'PYO3_PYTHON': sys.executable, 'CARGO_NET_OFFLINE': 'true',
           'RUSTFLAGS': '-C link-arg=-undefined -C link-arg=dynamic_lookup'}
    for name, package in [('tempo', 'tempo_bp_py'), ('relay', 'relay-bp-py')]:
        with (WORK/f'{name}_build.log').open('w') as log:
            subprocess.run(['cargo','build','--offline','--release','-p',package,'--features','pyo3/extension-module'], cwd=WORK/name,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.copy2(WORK/'tempo/target/release/lib_core.dylib', WORK/'tempo/python/tempo_ablate/_core.so')
    shutil.copy2(WORK/'relay/target/release/lib_relay_bp.dylib', WORK/'relay/src/relay_bp/_relay_bp.so')
    print('Offline native trace copies ready')

def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def extract():
    import stim
    from scipy.spatial import Delaunay, cKDTree
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import gaussian_filter
    sys.path[:0] = [str(WORK/'tempo/python'), str(WORK/'relay/src')]
    from tempo_ablate import TempoBP, load_profile
    from tempo_ablate.dem import dem_to_matrices
    from relay_bp.bp import MinSumBPDecoderF64, RelayDecoderF64
    cfg=json.loads(CONFIG.read_text())
    circuit_path=ROOT/cfg['circuit']
    circuit=stim.Circuit.from_file(str(circuit_path))
    matrices=dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    H=matrices.check_matrix.tocsr().astype(np.uint8); O=matrices.observables_matrix.tocsr()
    priors=matrices.priors
    det, obs=circuit.compile_detector_sampler(seed=cfg['sampler_seed']).sample(cfg['sample_batch_size'], separate_observables=True)
    index=cfg['sample_index_zero_based']; syndrome=det[index].astype(np.uint8); observed=obs[index].astype(np.uint8)
    manifest=json.loads((ROOT/'data/bb/provenance/relay1/manifest.json').read_text())
    # Exact public Relay-1 arm, including its warm-up and random-memory interval.
    cell=next(c for c in manifest['cells'] if c['id'].startswith('BB144') and float(c['p'])==cfg['physical_error_rate'])
    relay_kw=dict(cell['arms'][0]['kwargs'])
    relay_kw['gamma_dist_interval']=tuple(relay_kw['gamma_dist_interval'])
    relay_kw['seed']=cfg['decoder_seed']
    relay_kw.update(logging=True, logging_path=str(OUT/'main_fig1_b_relay_legs.txt'))
    params=load_profile('bb144').replace(seed=cfg['decoder_seed'])
    decoders={
        'BP': MinSumBPDecoderF64(H, priors, max_iter=cfg['diagnostic_cap'], alpha=relay_kw['alpha'], gamma0=None),
        'Mem-BP': MinSumBPDecoderF64(H, priors, max_iter=cfg['diagnostic_cap'], alpha=relay_kw['alpha'], gamma0=relay_kw['gamma0']),
        'Relay-BP-1': RelayDecoderF64(H, priors, **relay_kw),
        'TEMPO-BP': TempoBP(H, priors, params.replace(total_iter=cfg['diagnostic_cap'])),
    }
    traces={}; results={}; t0=time.monotonic()
    for name, decoder in decoders.items():
        path=WORK/(name+'.bin'); path.unlink(missing_ok=True); os.environ['S4_TRACE']=str(path)
        if name=='TEMPO-BP':
            result=decoder.decode(syndrome, shot=cfg['decoder_shot_id'])
            summary={k:result[k] for k in ['iterations','valid']}
        else:
            result=decoder.decode_detailed(syndrome)
            summary={'iterations':int(result.iterations), 'valid':bool(result.success)}
        os.environ.pop('S4_TRACE')
        R=np.fromfile(path, dtype='<f8').reshape(-1,H.shape[1])
        assert len(R)==summary['iterations'], (name,len(R),summary)
        # Shared iteration zero: prior LLR plus exact parity-conditioned variables.
        initial=np.log((1-priors)/priors)
        fixed=np.isinf(R[0]); initial[fixed]=R[0,fixed]
        R=np.vstack([initial,R]); traces[name]=R
        decisions=(R<=0).astype(np.uint8)
        native_decision=result['decoding'] if name=='TEMPO-BP' else result.decoding
        assert np.array_equal(decisions[-1], native_decision)
        unsat=np.count_nonzero((H@decisions.T).T%2 != syndrome,axis=1)
        matches=np.all((O@decisions.T).T%2 == observed,axis=1)
        summary.update(final_unsatisfied_checks=int(unsat[-1]),logically_correct=bool(unsat[-1]==0 and matches[-1]),
                       final_observable_match=bool(matches[-1]), max_abs_free_R=float(np.max(np.abs(R[:,~fixed]))))
        assert summary['valid'] == (unsat[-1] == 0)
        results[name]=summary
        print(name,summary,flush=True)
    elapsed=time.monotonic()-t0
    assert not results['BP']['valid']
    assert results['TEMPO-BP']['valid']
    assert (results['Mem-BP']['iterations'], results['Mem-BP']['final_unsatisfied_checks']) != (results['Relay-BP-1']['iterations'], results['Relay-BP-1']['final_unsatisfied_checks'])
    # Equal weight per observed state, including each method's iteration zero.
    pooled=np.vstack(list(traces.values())); X=np.tanh(pooled/2); center=X.mean(axis=0); X-=center
    # Economy PCA from the smaller state Gram matrix, with deterministic axis signs.
    gram=X@X.T; eig,U=np.linalg.eigh(gram); order=np.argsort(eig)[::-1]; eig=eig[order]; U=U[:,order]
    components=(X.T@U[:,:2]/np.sqrt(eig[:2])).T
    for comp in components:
        if comp[np.argmax(np.abs(comp))]<0: comp*=-1
    xy=X@components.T
    legrows=[]
    for line in (OUT/'main_fig1_b_relay_legs.txt').read_text().splitlines():
        if not line.startswith('#'):
            fields=[int(x.strip()) for x in line.split(',')]
            if len(fields)==4: legrows.append(fields)
    leg_at=np.zeros(len(traces['Relay-BP-1']),dtype=int); offset=1
    for leg,steps,conv,best in legrows:
        leg_at[offset:offset+steps]=leg+1; offset+=steps
    assert offset==len(leg_at)
    rows=[]; offset=0
    for name,R in traces.items():
        dec=(R<=0).astype(np.uint8); unsat=np.count_nonzero((H@dec.T).T%2!=syndrome,axis=1)
        matches=np.all((O@dec.T).T%2==observed,axis=1)
        for t,(pc1,pc2) in enumerate(xy[offset:offset+len(R)]):
            rows.append(dict(decoder=name,iteration=t,pc1=float(pc1),pc2=float(pc2),unsatisfied_checks=int(unsat[t]),
                             converged=int(unsat[t]==0),logically_correct=int(unsat[t]==0 and matches[t]),
                             observable_match=int(matches[t]),leg=int(leg_at[t]) if name=='Relay-BP-1' else 0))
        offset+=len(R)
    write_csv('main_fig1_b_trajectories.csv',rows)
    np.savez_compressed(OUT/'main_fig1_b_beliefs.npz', **{k.replace('-','_'):v for k,v in traces.items()},
                        syndrome=syndrome,observables=observed,priors=priors,pca_center=center,pca_components=components)
    # A bounded linear scattered interpolant followed by positive-kernel smoothing.
    # No values outside the sampled convex hull; no extrapolation or shaped valleys.
    z=np.array([r['unsatisfied_checks'] for r in rows],float)
    unique,inverse=np.unique(xy,axis=0,return_inverse=True)
    z_unique=np.bincount(inverse,weights=z)/np.bincount(inverse)
    grid_n=cfg['surface_grid_size']; xg=np.linspace(xy[:,0].min(),xy[:,0].max(),grid_n); yg=np.linspace(xy[:,1].min(),xy[:,1].max(),grid_n)
    xx,yy=np.meshgrid(xg,yg); grid=np.c_[xx.ravel(),yy.ravel()]
    raw=LinearNDInterpolator(unique,z_unique)(grid).reshape(xx.shape); mask=np.isfinite(raw)
    sigma=cfg['surface_smoothing_sigma_pixels']
    weights=gaussian_filter(mask.astype(float),sigma)
    smoothed=gaussian_filter(np.nan_to_num(raw),sigma)/np.maximum(weights,np.finfo(float).tiny)
    smoothed[~mask]=np.nan
    assert np.nanmin(smoothed)>=z.min() and np.nanmax(smoothed)<=z.max()
    np.savez_compressed(OUT/'main_fig1_b_surface.npz',x=xg,y=yg,height=smoothed,raw_linear_height=raw)
    source_paths=[circuit_path,TEMPO/'crates/tempo_bp/src/decoder.rs',TEMPO/'python/tempo_ablate/profiles/bb144.json',
                  RELAY/'crates/relay_bp/src/bp/min_sum.rs',RELAY/'crates/relay_bp/src/bp/relay.rs',
                  ROOT/'data/bb/provenance/relay1/manifest.json',Path(__file__),CONFIG]
    provenance=dict(config=cfg,results=results,decode_seconds=elapsed,stim_version=stim.__version__,numpy_version=np.__version__,
                    python=sys.version,shape=list(H.shape),syndrome_weight=int(syndrome.sum()),
                    syndrome_sha256=hashlib.sha256(syndrome.tobytes()).hexdigest(),
                    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_paths},
                    instrumented_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [WORK/'tempo/crates/tempo_bp/src/decoder.rs',WORK/'relay/crates/relay_bp/src/bp/min_sum.rs']},
                    profiles={'TEMPO-BP':params.replace(total_iter=cfg['diagnostic_cap']).as_dict(),'Relay-BP-1':relay_kw,
                              'BP':{'alpha':relay_kw['alpha'],'gamma':None,'cap':cfg['diagnostic_cap']},
                              'Mem-BP':{'alpha':relay_kw['alpha'],'gamma':relay_kw['gamma0'],'cap':cfg['diagnostic_cap']}},
                    pca={'normalization':'tanh(R/2), then per-variable pooled mean subtraction; no variance scaling; every saved state equal weight',
                         'explained_variance_ratio':(eig[:2]/eig.sum()).tolist(),'rows':len(rows),
                         'fixed_variables':'Exact parity-conditioned +/-infinity maps to +/-1; constant columns contribute zero variance.'},
                    surface={'method':'Delaunay piecewise-linear interpolation of mean heights at identical coordinates, then masked normalized Gaussian smoothing with positive weights; outside convex hull remains blank',
                             'interpretation':'Descriptive interpolated residual-check count, not energy, objective function, or unobserved decoder evaluations; projected heights need not be single-valued.',
                             'unique_points':len(unique),'range':[float(np.nanmin(smoothed)),float(np.nanmax(smoothed))]},
                    selection='Old shot 59 lacks sampler seed/syndrome/full beliefs. Reuse the previously frozen diagnostic seed and shot index; one deliberately selected hard example, not a typicality or performance estimate.',
                    artifacts={p.name:sha(p) for p in OUT.glob('main_fig1_b_*') if p.suffix in ['.csv','.npz','.txt']})
    (OUT/'main_fig1_b_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--prepare',action='store_true'); parser.add_argument('--extract',action='store_true'); args=parser.parse_args()
    if args.prepare: prepare()
    if args.extract: extract()
