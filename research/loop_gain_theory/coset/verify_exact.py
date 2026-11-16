"""Independent Python-integer check of every min-sum output and period.
Does not import extraction code, a decoder, or a floating-point eigensolver.
"""
from pathlib import Path
import numpy as np,json,hashlib,math
from scipy import sparse
B=Path(__file__).resolve().parent;root=B.parents[2]
z=np.load(B/'periodic_certificate.npz');ip=z['indptr'].tolist();ev=z['indices'].tolist();s=z['syndrome'].tolist();M,N=map(int,z['shape']);u=z['mu'].tolist();u0=u[:]
H=sparse.load_npz(root/'research/inputs/transfer/coset128/H.npz').tocsr();H.sort_indices()
assert list(H.shape)==[M,N] and H.indices.tolist()==ev and H.indptr.tolist()==ip
assert len(u)==H.nnz and any(u)
checks=0;sign_changes=0;maxint=0;phase_minima=[];opposed_outputs=0
for t in range(int(z['period'])):
 msg=[0]*len(u)
 for a in range(M):
  es=list(range(ip[a],ip[a+1]));assert len(es)>=2
  # independently sort magnitudes once, handle exclusion explicitly.
  ordered=sorted((abs(u[e]),e) for e in es)
  parity=int(s[a])
  for e in es:parity^=int(u[e]<0)
  for e in es:
   magnitude=ordered[0][0] if ordered[0][1]!=e else ordered[1][0]
   msg[e]=(-1 if parity^int(u[e]<0) else 1)*magnitude;checks+=1
 opposed_outputs+=sum(x*y<0 for x,y in zip(u,msg))
 R=[0]*N
 for e,i in enumerate(ev):R[i]+=msg[e]
 un=[R[i]-msg[e] for e,i in enumerate(ev)]
 sign_changes+=sum((x>0)-(x<0)!=(y>0)-(y<0) for x,y in zip(u,un))
 maxint=max(maxint,max(map(abs,un)));u=un
assert u==[int(z['multiplier'])*x for x in u0]
# exact support invariance and sign coherence in all phases checked by independent outputs above.
assert sign_changes==0 and opposed_outputs==0
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
out={'passed':True,'arithmetic':'Python arbitrary precision integers','period':int(z['period']),'multiplier':int(z['multiplier']),'root_equation':'b^13=2','b':2**(1/13),'check_outputs_verified':checks,'sign_changes':sign_changes,'opposed_check_outputs':opposed_outputs,'zero_edges':sum(x==0 for x in u0),'max_integer':maxint,'H_shape':[M,N],'H_nnz':H.nnz,'H_sha256':sha(root/'research/inputs/transfer/coset128/H.npz'),'certificate_sha256':sha(B/'periodic_certificate.npz'),'source_shot':70,'source_stopped_before_decode':True,'source_trajectory_iterations':526,'scope':'homogeneous periodic orbit extracted from a finite real-prior runaway; not exact affine orbit or asymptotic attraction proof'}
# Further independently verified channels on the same named graph.
c1=np.load(B/'c1_certificate.npz');q=c1['q'].tolist();w=list(map(abs,q));ss=c1['syndrome'].tolist();tt=[];tot=[0]*N
for a in range(M):
 vs=ev[ip[a]:ip[a+1]];m=min(w[i] for i in vs);assert sum(w[i]==m for i in vs)>=2
 if m:assert (int(ss[a])+sum(q[i]<0 for i in vs))%2==0
 tt.append(m)
 for i in vs:tot[i]+=m
assert any(w) and tot==[2*x for x in w]
deg=[0]*N
for i in ev:deg[i]+=1
up=[deg[i]-1 for i in ev];u_start=up[:]
for _ in range(13):
 mm=[0]*len(up)
 for a in range(M):
  es=list(range(ip[a],ip[a+1]));ordered=sorted((up[e],e) for e in es)
  for e in es:mm[e]=ordered[0][0] if ordered[0][1]!=e else ordered[1][0]
 rr=[0]*N
 for e,i in enumerate(ev):rr[i]+=mm[e]
 up=[rr[i]-mm[e] for e,i in enumerate(ev)]
assert all(x>0 for x in u_start) and up==[3*x for x in u_start]
out['C1']={'passed':True,'b':1,'nonzero_variables':sum(x>0 for x in w),'q_max':max(w),'certificate_sha256':sha(B/'c1_certificate.npz'),'source':'LP rational reconstruction from gamma0.1 shot50 minimum pairs; trajectory alignment not certified'}
out['positive_cone']={'passed':True,'period':13,'multiplier':3,'seed':'u_e=degree(variable(e))-1','root_equation':'b^13=3','b':3**(1/13),'scope':'zero syndrome unsigned homogeneous map; strictly positive vector implies cone spectral radius by order squeeze'}
(B/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
