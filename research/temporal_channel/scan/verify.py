"""Independent exact certificate verifier; does not import builder or extractor.

Checks use another min implementation: remove exactly one argmin and reduce.
All sums are int64 with explicit conservative overflow bounds.
"""
import hashlib,json,os,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy import sparse
HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(path):
    meta=json.loads((path/'result.json').read_text());inp=HERE/'circuits'/path.name
    assert sha(inp/'H.npz')==meta['H_sha256']
    assert sha(path/'positive_cycle.npz')==meta['certificate_sha256']
    H=sparse.load_npz(inp/'H.npz').tocsr();H.sort_indices();p=H.indptr;v=H.indices
    row=np.repeat(np.arange(H.shape[0]),np.diff(p));idx=np.arange(H.nnz)
    degree=np.bincount(v,minlength=H.shape[1]);z=np.load(path/'positive_cycle.npz')
    initial=z['u'];x=initial.copy();assert np.all(x>0);period=int(z['period']);m=int(z['multiplier'])
    assert period==meta['T']+1
    for phase in range(period):
        assert int(x.max())*int(degree.max())<2**62
        first=np.minimum.reduceat(x,p[:-1])
        chosen=np.maximum.reduceat(np.where(x==first[row],idx,-1),p[:-1])
        exc=x.copy();exc[chosen]=2**62
        second=np.minimum.reduceat(exc,p[:-1])
        check=first[row].copy();check[chosen]=second
        posterior=np.zeros(H.shape[1],np.int64);np.add.at(posterior,v,check)
        x=posterior[v]-check
    passed=np.array_equal(x,m*initial)
    assert passed,(path.name,'period equality failed')
    return dict(case=path.name,passed=passed,period=period,multiplier=m,
                checked_edge_outputs=period*H.nnz,H_sha256=sha(inp/'H.npz'),
                certificate_sha256=sha(path/'positive_cycle.npz'))

if __name__=='__main__':
    started=time.time()
    expected = {
        f'{code}_T{rounds}'
        for code in ('lp20', 'mitten540', 'coset128')
        for rounds in (4, 8, 12, 16, 20, 24)
    } | {'mitten540_T18'}
    paths = sorted(path for path in (HERE / 'certificates').iterdir() if path.is_dir())
    actual = {path.name for path in paths}
    if actual != expected:
        raise ValueError(
            f'Certificate inventory mismatch: missing={sorted(expected - actual)}, '
            f'unexpected={sorted(actual - expected)}'
        )
    results=[verify(p) for p in paths]
    result=dict(passed=all(r['passed'] for r in results),cases=results,seconds=time.time()-started)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
