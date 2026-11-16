"""Exact obstruction to the next-slice boundary branch at lambda=1.
Read-only inputs; writes only this directory. No decoder execution.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json
import numpy as np
from scipy import sparse
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def certify(meta):
    path=ROOT/meta['H_path']; H=sparse.load_npz(path).tocsr(); H.sort_indices()
    T,m=meta['T'],meta['m']; width=H.shape[0]//(T+1)
    assert width*(T+1)==H.shape[0]
    C=H.tocsc(); degree=np.diff(C.indptr)
    g=Q(-(m-1),(m+1)*T-2*(m-1)); k=1-g
    B1=(m+g)/k; B2=(m*k+g)/(k+m*g)
    assert k+m*g !=0 and B2>m>B1>0
    # Transfer at lambda=1: U_j=B2+j*g*(B2+1), V_j=1-j*g*(B2+1).
    U=[B2+j*g*(B2+1) for j in range(T+1)]
    V=[1-j*g*(B2+1) for j in range(T+1)]
    assert min(U+V)>0 and V[T]==B2*U[T]
    assert all(k*U[j+1]==U[j]+g*V[j+1] and
               k*V[j]==V[j+1]+g*U[j] for j in range(T))
    endpoints=[]
    for a in list(range(width))+list(range(T*width,(T+1)*width)):
        cols=H.indices[H.indptr[a]:H.indptr[a+1]]
        temporal=[int(i) for i in cols if degree[i]==2]
        assert len(temporal)==1
        ti=temporal[0]; support=C.indices[C.indptr[ti]:C.indptr[ti+1]].tolist()
        assert abs(support[1]-support[0])==width
        witnesses=[]
        for i in cols:
            ss=C.indices[C.indptr[i]:C.indptr[i+1]]
            if degree[i]==m+1 and np.all(ss//width==a//width): witnesses.append(int(i))
        assert witnesses, (meta['code'],T,a)
        i=witnesses[0]; ss=C.indices[C.indptr[i]:C.indptr[i+1]].tolist()
        endpoints.append(dict(detector=a,temporal_fault=ti,temporal_support=support,
                              witness_fault=i,witness_support=ss))
    # All integers in the record are exact; fractions serialize as numerator/denominator.
    return dict(code=meta['code'],T=T,m=m,H_path=meta['H_path'],
       H_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
       gamma=str(g),B2=str(B2),forced_witness_input=str(B1),gap=str(B2-B1),
       positive_transfer_profile=True,endpoint_count=len(endpoints),
       conclusion='excluded by same-slice endpoint witness',endpoints=endpoints)

if __name__=='__main__':
    inputs=json.loads((ROOT/'research/temporal_channel/memory/results.json').read_text())
    # The memory results omit two additional rebuilt graphs; include their saved certificates.
    known={(x['code'],x['T']) for x in inputs}
    for p in sorted((ROOT/'research/temporal_channel/memory/certificates').glob('*/result.json')):
        x=json.loads(p.read_text())
        if (x['code'],x['T']) not in known:
            inputs.append(x); known.add((x['code'],x['T']))
    rows=[certify(x) for x in inputs]
    (HERE/'exclusion_certificates.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps([ {k:v for k,v in row.items() if k!='endpoints'} for row in rows],indent=2))
    print('PASS:',len(rows),'graphs;',sum(x['endpoint_count'] for x in rows),'endpoint witnesses')
