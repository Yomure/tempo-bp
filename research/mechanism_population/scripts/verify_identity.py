"""Assert production equivalence on both BB graphs on the executing build."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import scipy, stim, tempo_bp, tempo_ablate as ta

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--circuits',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); rows=[]; t0=time.time()
    for code in ('bb144','bb72'):
        path=a.circuits/f'{code}_memory_x_p0.004.stim'; c=stim.Circuit.from_file(str(path))
        m=tempo_bp.dem_to_matrices(c.detector_error_model(decompose_errors=False))
        d=c.compile_detector_sampler(seed=5).sample(3000)
        for adapt,n,cap in ((True,3000,10000),(False,600,3000)):
            p=tempo_bp.load_profile(code).replace(adapt=adapt,total_iter=cap)
            prod=tempo_bp.TempoBP(m.check_matrix,m.priors,p)
            new=ta.TempoBP(m.check_matrix,m.priors,ta.TempoParams(**p.as_dict()))
            keys=['decoding','valid','iterations','gamma_updates','prior_cost','warmup_iterations','main_iterations']
            eq={k:True for k in keys}; initial=True
            for start in range(0,n,128):
                x=prod.decode_batch(d[start:min(start+128,n)],shot_offset=start)
                y=new.decode_batch(d[start:min(start+128,n)],shot_offset=start)
                for k in keys: eq[k] &= bool(np.array_equal(x[k],y[k]))
            for shot in (0,1,17,2999): initial &= bool(np.array_equal(prod.initial_memory(shot),new.initial_memory(shot)))
            row=dict(code=code,adapt=adapt,shots=n,cap=cap,fields=eq,initial_memory_identical=initial,circuit_sha256=sha(path))
            rows.append(row); print(json.dumps(row),flush=True)
            assert initial and all(eq.values()),row
        for g in [-.3,-.2,-.1,-.05,0,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5]:
            p=ta.load_profile(code).replace(adapt=False,init_gamma_min=g,init_gamma_max=g,gamma_min=min(-.4,g),gamma_max=max(1.,g))
            dec=ta.TempoBP(m.check_matrix,m.priors,p)
            assert np.all(dec.initial_memory(123)==g)
        # Check global shot indices make chunking invariant.
        dec=ta.TempoBP(m.check_matrix,m.priors,ta.load_profile(code))
        full=dec.decode_batch(d[:32]); split=[dec.decode_batch(d[:13]),dec.decode_batch(d[13:32],shot_offset=13)]
        for k in full: assert np.array_equal(full[k],np.concatenate([v[k] for v in split])),k
    out=dict(passed=True,rows=rows,exact_uniform_fields_passed=True,chunking_passed=True,seconds=time.time()-t0,
             machine=platform.uname()._asdict(),python=platform.python_version(),versions=dict(numpy=np.__version__,scipy=scipy.__version__,stim=stim.__version__),
             production_binary_sha256=sha(tempo_bp._core.__file__),research_binary_sha256=sha(ta._core.__file__))
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
