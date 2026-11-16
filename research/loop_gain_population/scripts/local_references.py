"""Same local binary/inputs BP references for pairing new negative-memory arms."""
import argparse,time,numpy as np
from run_measurements import inputs,tl,ROOT,dump,sha
import hashlib
p=argparse.ArgumentParser();p.add_argument('--codes',nargs='+',required=True);p.add_argument('--n',type=int,required=True);a=p.parse_args()
for code in a.codes:
 folder=ROOT/'local_references'/code;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'metadata.json').exists():continue
 d,o,h,pri,cfg,c=inputs(code);n=min(a.n,len(d));par=tl.load_profile('bb72' if code=='bb72' else 'bb144').replace(total_iter=3000,adapt=False,init_gamma_min=0,init_gamma_max=0,seed=0);dec=tl.TempoBP(h,pri,par);result=[];t=time.monotonic()
 for start in range(0,n,64):
  end=min(start+64,n);r=dec.decode_batch(d[start:end],shot_offset=start);result.append({k:r[k] for k in ['valid','iterations','final_abs_posterior','nonfinite']})
 raw={'shot_id':np.arange(n)}
 for k in result[0]:raw['target_'+k]=np.concatenate([x[k] for x in result])
 np.savez_compressed(folder/'bp.npz',**raw)
 dump(folder/'metadata.json',dict(code=code,complete=True,n=n,seed=cfg.get('sample_seed',20261113),decoder_seed=0,cap=3000,cohort_sha256=sha(ROOT/'e1_snapshot/raw'/('uniform_'+code)/'cohort.npz'),circuit_sha256=sha(c),profile='bb72' if code=='bb72' else 'bb144',core_binary_sha256=sha(tl._core.__file__),priors_sha256=hashlib.sha256(np.asarray(pri,dtype='<f8').tobytes()).hexdigest(),seconds=time.monotonic()-t,params=par.as_dict(),source='E2 full prefix local BP reference'))
 print(code,n,time.monotonic()-t,flush=True)
