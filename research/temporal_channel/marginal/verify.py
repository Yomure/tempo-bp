"""Independent certificate verifier: explicit row loops and Python integers.
Does not import extraction, structural-test, or a decoder implementation.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy import sparse
import stim
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def step(u,H,syndrome=None):
 p=H.indptr;ev=H.indices;z=[0]*H.nnz
 for row in range(H.shape[0]):
  lo,hi=int(p[row]),int(p[row+1]);x=u[lo:hi];two=sorted(abs(int(t)) for t in x)[:2]
  assert len(two)==2
  sign=(-1 if syndrome is not None and int(syndrome[row]) else 1)
  for t in x:
   if t<0:sign=-sign
  for e in range(lo,hi):z[e]=sign*(-1 if u[e]<0 else 1)*(two[1] if abs(u[e])==two[0] else two[0])
 totals=[0]*H.shape[1]
 for e,v in enumerate(ev):totals[int(v)]+=z[e]
 return [totals[int(v)]-z[e] for e,v in enumerate(ev)]
results=[]
for item in json.loads((HERE/'analysis.json').read_text()):
 code=item['code'];hp=HERE/(code+'_H.npz');assert sha(hp)==item['H_sha256'];assert sha(ROOT/item['source'])==item['source_sha256'];H=sparse.load_npz(hp).tocsr();H.sort_indices();source_path=ROOT/item['source']
 if source_path.suffix=='.npz':
  original=sparse.load_npz(source_path).tocsr();original.sort_indices();assert (H!=original).nnz==0
 else:
  circuit=stim.Circuit.from_file(source_path);columns={}
  for instruction in circuit.detector_error_model(decompose_errors=False).flattened():
   if instruction.type!='error':continue
   assert 0<instruction.args_copy()[0]<0.5
   dets=set();observables=set()
   for target in instruction.targets_copy():
    if target.is_relative_detector_id():dets.symmetric_difference_update([target.val])
    elif target.is_logical_observable_id():observables.symmetric_difference_update([target.val])
    else:assert target.is_separator()
   key=(frozenset(dets),frozenset(observables))
   if key not in columns:columns[key]=len(columns)
  assert len(columns)==H.shape[1];hc=H.tocsc()
  for (dets,observables),col in columns.items():assert set(hc.indices[hc.indptr[col]:hc.indptr[col+1]])==dets
 cert=HERE/item['certificate'];assert sha(cert)==item['certificate_sha256'];z=np.load(cert);u=[int(a) for a in z['u']];v=u[:];period=int(z['period']);mult=int(z['multiplier']);assert min(u)>0
 for k in range(period):v=step(v,H)
 assert v==[mult*a for a in u]
 results.append(dict(code=code,period=period,multiplier=mult,strictly_positive=True,checked_messages=period*H.nnz,exact=True,rate=mult**(1/period)))
 print(code,'verified',period,mult,flush=True)
# Reuse the T1 C1 certificate to show how a boundary face can be marginal even
# though the strictly positive cone has a temporal amplifier.
source=ROOT/'research/tempo_mechanism_followup_20261112/evidence/spectra_integer_ray.npz';graph=ROOT/'research/tempo_mechanism_followup_20261112/evidence/bb144_dem_matrix.npz';old=np.load(graph);H=sparse.load_npz(HERE/'bb144_H.npz').tocsr();H.sort_indices();assert np.array_equal(H.indptr,old['indptr']) and np.array_equal(H.indices,old['indices']);z=np.load(source);u=z['a']+z['b'];s=z['syndrome'];v=step([int(t) for t in u],H,s);assert v==u.tolist();mag=[abs(int(t)) for t in u];assert step(mag,H)==mag
p=H.indptr;mins=np.array([min(mag[p[a]:p[a+1]]) for a in range(H.shape[0])]);counts=np.array([sum(mag[e]==0 for e in range(p[a],p[a+1])) for a in range(H.shape[0])]);assert np.all(counts!=1)
np.savez_compressed(HERE/'bb144_marginal_face.npz',u=u,syndrome=s,check_minimum=mins,zero_input_count=counts)
face=dict(code='bb144',source=str(source.relative_to(ROOT)),source_sha256=sha(source),fixed_signed=True,fixed_absolute=True,zero_edges=int(np.sum(u==0)),positive_edges=int(np.sum(u!=0)),zero_checks=int(np.sum(mins==0)),active_checks=int(np.sum(mins>0)),zero_boundary_checks_first=int(np.sum(mins[:72]==0)),zero_boundary_checks_last=int(np.sum(mins[-72:]==0)),all_zero_checks_have_at_least_two_zero_inputs=bool(np.all(counts[counts>0]>=2)),certificate='bb144_marginal_face.npz')
(HERE/'verification.json').write_text(json.dumps(dict(cycles=results,marginal_face=face),indent=2)+'\n');print(json.dumps(face,indent=2))
