"""Independent exact min-sum verifier. No imports of exploratory C++ or diagnose.py."""
from pathlib import Path
import numpy as np,json,hashlib
from scipy import sparse
D=Path(__file__).resolve().parent;ROOT=D.parents[2];DATA=ROOT/'research/inputs/transfer/mitten540';H=sparse.load_npz(DATA/'H.npz').tocsr();H.sort_indices();p=H.indptr;v=H.indices;M,N=H.shape;starts=p[:-1];row=np.repeat(np.arange(M),np.diff(p));E=len(v)
def check(mu,s):
 assert mu.dtype==np.int64 and np.max(np.abs(mu))<2**50
 mag=np.abs(mu);m1=np.minimum.reduceat(mag,starts);arg=np.maximum.reduceat(np.where(mag==m1[row],np.arange(E),-1),starts);mag2=mag.copy();mag2[arg]=2**62;m2=np.minimum.reduceat(mag2,starts)
 phase=(1-2*s.astype(np.int64))*(1-2*(np.add.reduceat(mu<0,starts)%2));return np.where(np.arange(E)==arg[row],m2[row],m1[row])*phase[row]*np.where(mu<0,-1,1)
def summ(c):
 assert int(np.max(np.bincount(v,minlength=N)))*int(np.max(np.abs(c)))<2**62
 q=np.zeros(N,np.int64);np.add.at(q,v,c);return q
def bp(mu,s):
 c=check(mu,s);q=summ(c);return q[v]-c,q
results={}
for name,T,k in [('positive_integer_seed.npz',19,2),('actual_pre_stop_integer_cycle.npz',38,4),('actual_integer_cycle.npz',38,4)]:
 z=np.load(D/name);mu=z['mu'];start=mu.copy();s=z['s'];mx=0
 for t in range(T):
  mu,R=bp(mu,s);mx=max(mx,int(np.max(np.abs(mu))))
  if T==38 and t==18:assert not np.array_equal(mu,2*start)
 assert np.array_equal(mu,k*start),(name,np.max(abs(mu-k*start)))
 results[name]={'passed':True,'period':T,'multiplier':k,'checked_messages':T*E,'largest_integer':mx,'support_edges':int(np.count_nonzero(start)),'zero_edges':int(np.sum(start==0))}
z=np.load(D/'critical_rational.npz');mu=z['mu'];R=z['R'];c=check(mu,z['s']);assert np.array_equal(c,z['check']);assert np.all(R%56==0);Rn=summ(c)-R//56;assert np.array_equal(Rn,R);assert np.array_equal(Rn[v]-c,mu);assert np.all(mu>0)
results['critical_rational.npz']={'passed':True,'lambda':'1','gamma':'-1/56','checked_messages':E,'minimum_mu':int(mu.min()),'maximum_mu':int(mu.max()),'full_support':True}
results['input_H_sha256']=hashlib.sha256((DATA/'H.npz').read_bytes()).hexdigest();(D/'integer_verification.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
