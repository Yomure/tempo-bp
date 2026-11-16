"""Independent exact inequality verification of small-positive memory states."""
from pathlib import Path
from fractions import Fraction
import hashlib,json,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy import sparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
rows=[]
for file in sorted((HERE/'positive_certificates').glob('*/result.json')):
 r=json.loads(file.read_text());hp=ROOT/r['H_path'];cp=file.with_name('state.npz')
 assert hashlib.sha256(hp.read_bytes()).hexdigest()==r['H_sha256']
 assert hashlib.sha256(cp.read_bytes()).hexdigest()==r['certificate_sha256']
 H=sparse.load_npz(hp).tocsr();H.sort_indices();z=np.load(cp);u=z['u'];R=z['R'];gn=int(z['g_num']);gd=int(z['g_den'])
 assert gn>0 and gd>0 and min(u.min(),R.min())>0
 degree=np.bincount(H.indices,minlength=H.shape[1]);assert gd*int(degree.max())*int(u.max())+gn*int(R.max())<2**62
 checks=np.empty_like(u)
 for a in range(H.shape[0]):
  lo,hi=H.indptr[a:a+2];x=u[lo:hi];j=int(np.argmin(x));checks[lo:hi]=x[j]
  checks[lo+j]=min(int(x[:j].min()) if j else 2**62,int(x[j+1:].min()) if j+1<len(x) else 2**62)
 sums=np.zeros(H.shape[1],np.int64);np.add.at(sums,H.indices,checks)
 lower,upper=Fraction(r['exact_lower']),Fraction(r['exact_upper'])
 for new,old in [(gd*(sums[H.indices]-checks)+gn*R[H.indices],gd*u),(gd*sums+gn*R,gd*R)]:
  for a,b in zip(new,old):
   a,b=int(a),int(b)
   assert a*lower.denominator>=lower.numerator*b
   assert a*upper.denominator<=upper.numerator*b
 rows.append(dict(code=r['code'],passed=True,lower=str(lower),upper=str(upper),checked_coordinates=H.nnz+H.shape[1]))
out=dict(passed=True,certificates=rows)
(HERE/'positive_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
