"""Chunked, resumable common-syndrome mechanism experiments; no production writes."""
import argparse, csv, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.stats import binomtest
import stim
import tempo_ablate as ta

GAMMAS=[-.3,-.2,-.1,-.05,0,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5]
RELAY=(-.22628432386414646,.6216020925981884)
CONFIRM_CELLS=[]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def matrix_hashes(m):
    result={}
    for key in ['check_matrix','observables_matrix']:
        x=getattr(m,key).tocsr(); h=hashlib.sha256()
        for arr in [np.array(x.shape,dtype='<i8'),x.indptr.astype('<i8'),x.indices.astype('<i8'),x.data.astype('u1')]:h.update(arr.tobytes())
        result[key]=h.hexdigest()
    result['priors']=hashlib.sha256(np.asarray(m.priors,dtype='<f8').tobytes()).hexdigest()
    return result
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)
def wilson(k,n):
    z=1.959963984540054; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den; delta=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-delta),min(1.,mid+delta)]
def quantiles(x):
    # Empirical inverse-CDF quantiles avoid inf-inf interpolation. Infinity
    # remains explicitly labeled, never replaced by a large finite surrogate.
    values=np.quantile(x,[.5,.9,.95,.99,1],method='inverted_cdf')
    return {q:('inf' if np.isposinf(v) else 'nan' if np.isnan(v) else float(v)) for q,v in zip(['q50','q90','q95','q99','max'],values)}
def fixed(base,g):
    return base.replace(adapt=False,gamma_min=min(g,base.gamma_min),gamma_max=max(g,base.gamma_max),init_gamma_min=g,init_gamma_max=g)
def interval(base,lo,hi):
    return base.replace(adapt=False,gamma_min=min(lo,base.gamma_min),gamma_max=max(hi,base.gamma_max),init_gamma_min=lo,init_gamma_max=hi)
def arms(base,experiment):
    if experiment=='uniform':
        # Start reference/control arms before expensive negative-gamma arms.
        return [('tempo',base),('gamma_+0.100',fixed(base,.1)),('gamma_+0.000',fixed(base,0)),('relay_interval',interval(base,*RELAY))]+[(f'gamma_{g:+.3f}',fixed(base,g)) for g in GAMMAS if g not in [0,.1]]
    if experiment=='ablation':
        return [('tempo',base),('always_lower',base.replace(control_mode=1)),('blind_decay',base.replace(control_mode=2)),
                ('nonnegative',base.replace(gamma_min=0.,init_gamma_min=max(0.,base.init_gamma_min))),
                ('no_residual_gate',base.replace(beta=0.,kappa0=base.kappa0*(1-base.beta))),('always_upper',base.replace(control_mode=3)),
                ('static',base.replace(adapt=False)),('bp',fixed(base,0))]
    if experiment=='map':
        return [('tempo',base)]+[(f'c{c:+.2f}_w{w:.2f}',interval(base,c-w/2,c+w/2)) for c in [-.1,0,.1,.2,.3,.4,.5] for w in [0,.2,.4,.6,.85,1.2]]
    if experiment=='sign':
        return [('tempo',base)]+[(name,interval(base,lo,hi)) for name,lo,hi in [('relay_interval',*RELAY),('shifted_nonnegative',0.,RELAY[1]-RELAY[0]),('clipped_nonnegative',0.,RELAY[1]),('narrow_mixed',-.1,.3),('narrow_nonnegative',0.,.4),('negative_only',-.3,0.)]]
    if experiment=='map_confirm':
        return [('tempo',base)]+[(cell['arm'],interval(base,cell['lo'],cell['hi'])) for cell in CONFIRM_CELLS]
    raise ValueError(experiment)
def paired(a,b):
    # a=arm, b=TEMPO. Only discordant shots enter the exact test.
    ab=int((a&~b).sum()); ba=int((~a&b).sum()); n=len(a)
    return dict(arm_only_failure=ab,tempo_only_failure=ba,both_failure=int((a&b).sum()),
                exact_mcnemar_p=1. if ab+ba==0 else float(binomtest(ab,ab+ba,.5).pvalue),
                difference=float(a.mean()-b.mean()),ratio=float(a.sum()/b.sum()) if b.sum() else None,
                ratio_reportable=bool(a.sum()>=20 and b.sum()>=20),shots=n)
def summarize(name,p,raw,n,cap,elapsed):
    v=raw['valid'].astype(bool); w=raw['wrong'].astype(bool); fail=~v|w; run=raw['final_abs_posterior']>1e12
    metrics=dict(not_converged=~v,wrong_class=v&w,failures=fail,runaway=run,nonfinite=raw['nonfinite'].astype(bool),
                 runaway_not_converged=run&~v,final_below_threshold_not_converged=~run&~v,runaway_converged=run&v,
                 strict_bounded_not_converged=(raw['max_abs_posterior']<=1e12)&~raw['nonfinite'].astype(bool)&~v,
                 nonfinite_success=raw['nonfinite'].astype(bool)&v&~w,
                 strict_failure_including_nonfinite=fail|raw['nonfinite'].astype(bool))
    r=dict(arm=name,shots=n,cap=cap,params=p.as_dict(),seconds=elapsed,
           mean_iterations=float(raw['iterations'].mean()),p99_iterations=float(np.quantile(raw['iterations'],.99,method='inverted_cdf')),
           max_abs_quantiles=quantiles(raw['max_abs_posterior']),final_abs_quantiles=quantiles(raw['final_abs_posterior']),
           finite_max_abs_quantiles=quantiles(raw['max_abs_posterior'][np.isfinite(raw['max_abs_posterior'])]) if np.isfinite(raw['max_abs_posterior']).any() else None,
           ctrl_events=raw['ctrl_events'].sum(axis=0).tolist(),ctrl_dgamma=raw['ctrl_dgamma'].sum(axis=0).tolist())
    for k,b in metrics.items(): r[k]=int(b.sum()); r[k+'_wilson95']=wilson(r[k],n)
    return r
def main():
    ap=argparse.ArgumentParser()
    for x in ['circuit','raw-dir','out-dir','identity-json']: ap.add_argument('--'+x,type=Path,required=True)
    ap.add_argument('--code',required=True); ap.add_argument('--profile',default='bb144'); ap.add_argument('--experiment',choices=['uniform','ablation','map','sign','map_confirm'],required=True)
    ap.add_argument('--shots',type=int,required=True); ap.add_argument('--cap',type=int,required=True); ap.add_argument('--sample-seed',type=int,default=20261113)
    ap.add_argument('--decoder-seed',type=int,default=0); ap.add_argument('--chunk',type=int,default=128); ap.add_argument('--only',nargs='*')
    ap.add_argument('--cells-json',type=Path); ap.add_argument('--matrices-dir',type=Path); ap.add_argument('--validation-json',type=Path); a=ap.parse_args()
    global CONFIRM_CELLS
    if a.experiment=='map_confirm':
        assert a.cells_json; CONFIRM_CELLS=json.loads(a.cells_json.read_text())['cells']; assert len(CONFIRM_CELLS)==3
    identity=json.loads(a.identity_json.read_text()); assert identity['passed']
    assert identity['research_binary_sha256']==sha(ta._core.__file__),'identity receipt belongs to different binary'
    a.raw_dir.mkdir(parents=True,exist_ok=True); a.out_dir.mkdir(parents=True,exist_ok=True)
    circuit=stim.Circuit.from_file(str(a.circuit))
    if a.code not in ['bb72','bb144']:
        assert a.validation_json and a.matrices_dir,'transfer code requires its passed paper-rate gate and identical matrices'
        gate=json.loads(a.validation_json.read_text()); assert gate['passed'] and gate['complete']
        assert gate['circuit_sha256']==sha(a.circuit) and gate['identity_sha256']==sha(a.identity_json)
    if a.matrices_dir:
        from types import SimpleNamespace
        build=json.loads((a.matrices_dir/'build.json').read_text())
        assert build['structure_pass']
        for name in ['H.npz','O.npz','priors.npy']: assert sha(a.matrices_dir/name)==build['hashes'][name],name
        m=SimpleNamespace(check_matrix=sparse.load_npz(a.matrices_dir/'H.npz'),observables_matrix=sparse.load_npz(a.matrices_dir/'O.npz'),priors=np.load(a.matrices_dir/'priors.npy'))
    else:
        m=ta.dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    O=m.observables_matrix.tocsr()
    base=ta.load_profile(a.profile).replace(total_iter=a.cap,seed=a.decoder_seed)
    config=dict(code=a.code,experiment=a.experiment,shots=a.shots,cap=a.cap,sample_seed=a.sample_seed,decoder_seed=a.decoder_seed,
                chunk=a.chunk,runner_sha256=sha(__file__),arm_params={n:p.as_dict() for n,p in arms(base,a.experiment)},
                matrices_sha256=matrix_hashes(m),python_package_sha256={str(p.relative_to(Path(ta.__file__).parent)):sha(p) for p in sorted(Path(ta.__file__).parent.rglob('*.py'))},
                circuit_sha256=sha(a.circuit),identity_sha256=sha(a.identity_json),core_binary_sha256=sha(ta._core.__file__),
                matrix_shape=list(m.check_matrix.shape),nnz=m.check_matrix.nnz,profile=a.profile,
                machine=platform.uname()._asdict(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,stim=stim.__version__,
                threads={k:os.environ.get(k) for k in ['RAYON_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']})
    configpath=a.raw_dir/'config.json'
    cohort=a.raw_dir/'cohort.npz'
    if configpath.exists():
        old=json.loads(configpath.read_text())
        for k in ['code','experiment','shots','cap','sample_seed','decoder_seed','circuit_sha256','core_binary_sha256','matrix_shape','profile','chunk','runner_sha256','arm_params','matrices_sha256','python_package_sha256']: assert old[k]==config[k],k
        assert cohort.exists(),'saved cohort missing; refuse resampling over existing blocks'
    else:
        assert not cohort.exists(),'orphan cohort has no validated config'
    if cohort.exists():
        assert configpath.exists()
        assert old.get('cohort_sha256')==sha(cohort),'cohort integrity'
        with np.load(cohort) as z: det=z['det']; obs=z['obs']
    else:
        det,obs=circuit.compile_detector_sampler(seed=a.sample_seed).sample(a.shots,separate_observables=True)
        np.savez_compressed(cohort,det=det,obs=obs)
    assert det.shape==(a.shots,m.check_matrix.shape[0]); assert obs.shape==(a.shots,m.observables_matrix.shape[0])
    config['cohort_sha256']=sha(cohort); dump(configpath,config); dump(a.out_dir/'config.json',config)
    selected=arms(base,a.experiment)
    if a.only: selected=[(n,p) for n,p in selected if n in a.only]
    rows=[]
    for name,p in selected:
        outpath=a.out_dir/(name+'.json'); folder=a.raw_dir/name; folder.mkdir(exist_ok=True)
        decoder=ta.TempoBP(m.check_matrix,m.priors,p); blocks=[]; elapsed=0.
        for start in range(0,a.shots,a.chunk):
            stop=min(a.shots,start+a.chunk); path=folder/f'{start:07d}.npz'
            if path.exists():
                with np.load(path) as z: raw={k:z[k] for k in z.files}
            else:
                t0=time.monotonic(); o=decoder.decode_batch(det[start:stop],shot_offset=start)
                wrong=((O@o['decoding'].T).T%2!=obs[start:stop]).any(axis=1)
                raw={k:o[k] for k in ['valid','iterations','prior_cost','max_abs_posterior','final_abs_posterior','nonfinite','ctrl_events','ctrl_dgamma']}
                raw['wrong']=wrong; raw['seconds']=np.array(time.monotonic()-t0)
                temp=path.with_suffix('.part.npz'); np.savez_compressed(temp,**raw); temp.replace(path)
            elapsed+=float(raw['seconds']); blocks.append({k:v for k,v in raw.items() if k!='seconds'})
            assert all(len(v)==stop-start for k,v in raw.items() if k!='seconds'),'block length mismatch'
            print(json.dumps(dict(code=a.code,experiment=a.experiment,arm=name,done=stop,total=a.shots,seconds=elapsed)),flush=True)
        raw={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        assert all(len(v)==a.shots for v in raw.values()),'shot count mismatch'
        full=a.raw_dir/(name+'.npz'); np.savez_compressed(full,**raw)
        r=summarize(name,p,raw,a.shots,a.cap,elapsed); r.update(raw_sha256=sha(full),cohort_sha256=config['cohort_sha256']); dump(outpath,r); rows.append(r)
    # Collect completed arms, including separate/resumed processes.
    allrows=[]
    for name,p in arms(base,a.experiment):
        path=a.out_dir/(name+'.json')
        if path.exists():
            row=json.loads(path.read_text())
            assert row['params']==p.as_dict() and row['cohort_sha256']==config['cohort_sha256']
            assert row['raw_sha256']==sha(a.raw_dir/(name+'.npz'))
            allrows.append(row)
    tempofile=a.raw_dir/'tempo.npz'
    if tempofile.exists():
        with np.load(tempofile) as z: b=~z['valid']|z['wrong']
        for r in allrows:
            with np.load(a.raw_dir/(r['arm']+'.npz')) as z: f=~z['valid']|z['wrong']
            r['paired_vs_tempo']=paired(f,b)
    dump(a.out_dir/'results.json',dict(config=config,complete=len(allrows)==len(arms(base,a.experiment)),rows=allrows))
    fields=['arm','shots','cap','not_converged','wrong_class','failures','runaway','nonfinite','runaway_not_converged','final_below_threshold_not_converged','runaway_converged','strict_bounded_not_converged','nonfinite_success','mean_iterations','p99_iterations']
    with (a.out_dir/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(allrows)

if __name__=='__main__': main()
