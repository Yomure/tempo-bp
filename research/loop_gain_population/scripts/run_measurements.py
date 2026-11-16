"""E2 private decoder runs. Read E1 snapshots; write only this study directory."""
import argparse, hashlib, json, os, time, fcntl
from pathlib import Path
import numpy as np
from scipy import sparse
import stim
import tempo_loop as tl

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
GAMMAS=[-.3,-.2,-.15,-.1,-.075,-.05,-.03,-.02,-.01,0.,.0125,.025,.05,.075,.1,.15,.2,.3,.4]
CODES=['bb144','bb72','lp20','kasai','mitten540','coset128']
SMALL={'bb144','bb72','coset128'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.part.json');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def arm_name(g):return 'tempo' if g is None else f'gamma_{g:+.4f}'
def e1_path(code,g):return ROOT/'e1_snapshot'/'raw'/('uniform_'+code)/('tempo.npz' if g is None else f'gamma_{g:+.3f}.npz') if g!=.0125 else ROOT/'none'
def inputs(code):
 base=ROOT/'e1_snapshot'/'raw'/('uniform_'+code)
 config=json.loads((base/'config.json').read_text())
 z=np.load(base/'cohort.npz');det=z['det'];obs=z['obs']
 if code in ['bb144','bb72']:
  circuit=REPO/'examples'/'circuits'/f'{code}_memory_x_p0.004.stim'
  exact=ROOT/'e1_snapshot'/'matrices_exact'/code;h=sparse.load_npz(exact/'H.npz');p=np.load(exact/'priors.npy')
 else:
  d=REPO/'tmp'/'mechanism_population'/'transfer'/'circuits'/code
  circuit=d/'circuit.stim';h=sparse.load_npz(d/'H.npz');p=np.load(d/'priors.npy')
 return det,obs,h,p,config,circuit

def run(code,g,missing_n,nonconv_n,conv_n,cap,batch,median_stride,tail,limit,override=False):
 identity=json.loads((ROOT/'validation'/'identity.json').read_text());assert identity['passed'];assert cap==3000
 det,obs,h,priors,config,circuit=inputs(code)
 folder=ROOT/'raw'/code/arm_name(g);folder.mkdir(parents=True,exist_ok=True)
 old=e1_path(code,g)
 frozen=json.loads((folder/'metadata.json').read_text()) if (folder/'metadata.json').exists() else None
 if frozen and frozen['selection']=='prefix':old=ROOT/'none'
 # A single per-code ordering is used across all arms; stratification is only on E1 valid-at-3000.
 rank=np.random.default_rng(202611130+ CODES.index(code)).permutation(len(det))
 target_valid=None;target_iter=None
 if old.exists():
  with np.load(old) as z:
   target_iter=z['iterations'];target_valid=z['valid'].astype(bool)&(target_iter<=3000)
  target_nc=min(nonconv_n,64) if code not in SMALL and g is not None and g<-.03 else nonconv_n
  ii=np.sort(np.r_[rank[~target_valid[rank]][:target_nc],rank[target_valid[rank]][:conv_n]])
  selection='stratified_e1_cap3000';available=int((~target_valid).sum())
  source='E1 completed arrays + E2 private trace';selected_nonconv=int((~target_valid[ii]).sum())
 else:
  ii=np.arange(min(max(missing_n,128) if code not in SMALL and g in [-.03,-.02,-.01] else missing_n,len(det)),dtype=np.int64);selection='prefix';available=None
  source='E2 new trace on prefix of E1 saved cohort';selected_nonconv=None
 if frozen:ii=np.asarray(frozen['shot_ids'],dtype=np.int64)
 profile='bb72' if code=='bb72' else 'bb144'
 p=tl.load_profile(profile).replace(total_iter=cap,seed=0)
 if g is not None:p=p.replace(adapt=False,gamma_min=min(g,p.gamma_min),gamma_max=max(g,p.gamma_max),init_gamma_min=g,init_gamma_max=g)
 meta=dict(code=code,arm=arm_name(g),gamma=g,seed=config.get('sample_seed',20261113),decoder_seed=0,profile=profile,cap=cap,target_cap=3000,
  cohort_n=len(det),n_available=available,sample_n=len(ii),selection=selection,source=source,n_selected_nonconv=selected_nonconv,
  n_selected_conv=None if selected_nonconv is None else len(ii)-selected_nonconv,shot_ids=ii.tolist(),selection_seed=202611130+CODES.index(code),
  median_stride=median_stride,tail=tail,amplitude_limit=limit,params=p.as_dict(),cohort_sha256=sha(ROOT/'e1_snapshot'/'raw'/('uniform_'+code)/'cohort.npz'),circuit_sha256=sha(circuit),
  priors_sha256=hashlib.sha256(np.asarray(priors,dtype='<f8').tobytes()).hexdigest(),input_source='E1 server exact matrices',runner_current_source_sha256=sha(__file__),core_binary_sha256=sha(tl._core.__file__),identity_sha256=sha(ROOT/'validation'/'identity.json'),threads=os.environ.get('RAYON_NUM_THREADS'),target_outcomes_local=True,local_target_verified=True,weighting='E1_stratified_IPW' if selection=='stratified_e1_cap3000' else 'unit',complete=False)
 if (folder/'metadata.json').exists():
  previous=json.loads((folder/'metadata.json').read_text())
  for key in ['shot_ids','cap','params','median_stride','tail','amplitude_limit','core_binary_sha256','cohort_sha256']:assert previous[key]==meta[key],key
  if previous.get('complete'):return previous
 else:dump(folder/'metadata.json',meta)
 dec=tl.TempoBP(h,priors,p);seconds=0;actual_nonconv=0;disagreements=[];n_stopped=0
 for start in range(0,len(ii),batch):
  ids=ii[start:start+batch];path=folder/f'trace_{start:06d}.npz'
  if path.exists():
   with np.load(path) as z:o={k:z[k] for k in z.files}
  else:
   t=time.monotonic();o=dec.decode_batch_trace(det[ids],shots=ids.astype(np.uint64),median_stride=median_stride,tail=tail,amplitude_limit=limit)
   o['shot_id']=ids
   # Native local cap outcomes, independently of the E1 sampling stratum.
   o['target_valid']=o['valid'].copy();o['target_iterations']=o['iterations'].copy()
   o['target_final_abs_posterior']=o['final_abs_posterior'].copy();o['target_nonfinite']=o['nonfinite'].copy()
   stopped=np.flatnonzero(o['diagnostic_stopped'])
   if len(stopped):
    full=dec.decode_batch(det[ids[stopped]],shots=ids[stopped].astype(np.uint64))
    for dest,src in [('target_valid','valid'),('target_iterations','iterations'),('target_final_abs_posterior','final_abs_posterior'),('target_nonfinite','nonfinite')]:o[dest][stopped]=full[src]
   o['cohort_valid_at3000']=o['target_valid']
   if target_valid is not None:
    o['e1_valid_at3000']=target_valid[ids];o['e1_iterations']=target_iter[ids]
    nneg=int((~target_valid[ii]).sum());npos=int(target_valid[ii].sum())
    o['population_weight']=np.where(target_valid[ids],target_valid.sum()/max(npos,1),(~target_valid).sum()/max(nneg,1))
   else:o['population_weight']=np.ones(len(ids))
   o['seconds']=np.asarray(time.monotonic()-t)
   temp=path.with_suffix('.part.npz');np.savez_compressed(temp,**o);temp.replace(path)
  seconds+=float(o['seconds']);actual_nonconv+=int((~o['target_valid'].astype(bool)).sum());n_stopped+=int(o['diagnostic_stopped'].sum())
  if target_valid is not None:
   eligible=~o['diagnostic_stopped'].astype(bool)&((cap>=3000)|o['valid'].astype(bool))
   bad=eligible & ((o['valid'].astype(bool)!=target_valid[ids]) | (o['valid'].astype(bool)&(o['iterations']!=target_iter[ids])))
   disagreements.extend(ids[bad].tolist())
  print(json.dumps(dict(code=code,arm=arm_name(g),done=min(start+batch,len(ii)),n=len(ii),seconds=round(seconds,2),nonconv=actual_nonconv,diagnostic_stopped=n_stopped)),flush=True)
 meta.update(complete=True,seconds=seconds,n_observed_unconverged=actual_nonconv,n_diagnostic_stopped=n_stopped,e1_local_disagreements=disagreements)
 if meta['n_available'] is None:meta['n_available']=actual_nonconv
 dump(folder/'metadata.json',meta)
 return meta

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--code',required=True,choices=CODES);ap.add_argument('--gammas',nargs='+',default=['all']);ap.add_argument('--missing-n',type=int,default=128);ap.add_argument('--nonconv-n',type=int,default=200);ap.add_argument('--conv-n',type=int,default=128);ap.add_argument('--cap',type=int,default=3000);ap.add_argument('--batch',type=int,default=16);ap.add_argument('--median-stride',type=int,default=50);ap.add_argument('--tail',type=int,default=200);ap.add_argument('--limit',type=float,default=1e200);a=ap.parse_args()
 gs=[None]+GAMMAS if a.gammas==['all'] else [None if s=='tempo' else float(s) for s in a.gammas]
 for g in gs:
  lockdir=ROOT/'raw'/a.code;lockdir.mkdir(parents=True,exist_ok=True)
  with (lockdir/(arm_name(g)+'.lock')).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   run(a.code,g,a.missing_n,a.nonconv_n,a.conv_n,a.cap,a.batch,a.median_stride,a.tail,a.limit)
if __name__=='__main__':main()
