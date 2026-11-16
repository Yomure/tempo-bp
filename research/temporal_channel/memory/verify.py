"""Independent integer verification: explicit row min exclusion, np.add.at sums.
Does not import generators, extractor or memory/certify.py.
"""
from pathlib import Path
import hashlib,json,os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy import sparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
expected = {
    f'{code}_T{rounds}'
    for code in ('lp20', 'mitten540', 'coset128')
    for rounds in (4, 8, 12, 16, 20, 24)
} | {
    'mitten540_T18', 'bb144_T12', 'bb72_T6',
    'original_coset128_T12', 'original_kasai_T12',
    'original_lp20_T20', 'original_mitten540_T18',
}
paths = sorted(path for path in (HERE / 'certificates').iterdir() if path.is_dir())
actual = {path.name for path in paths}
if actual != expected:
    raise ValueError(
        f'Unit-ray certificate inventory mismatch: missing={sorted(expected - actual)}, '
        f'unexpected={sorted(actual - expected)}'
    )
rows=[]
for case in paths:
    pth = case / 'result.json'
    meta=json.loads(pth.read_text());hpath=ROOT/meta['H_path']
    assert hashlib.sha256(hpath.read_bytes()).hexdigest()==meta['H_sha256']
    cpath=pth.with_name('unit_ray.npz');assert hashlib.sha256(cpath.read_bytes()).hexdigest()==meta['certificate_sha256']
    H=sparse.load_npz(hpath).tocsr();H.sort_indices();z=np.load(cpath)
    u=z['u'];R=z['R'];gn=int(z['g_num']);gd=int(z['g_den'])
    assert np.min(u)>0 and np.min(R)>0 and gd>0
    degree=np.bincount(H.indices,minlength=H.shape[1]);assert int(degree.max())*int(u.max())*gd+abs(gn)*int(R.max())<2**62
    check=np.empty_like(u)
    for a in range(H.shape[0]):
        lo,hi=H.indptr[a:a+2];x=u[lo:hi];j=int(np.argmin(x));least=int(x[j]);check[lo:hi]=least
        check[lo+j]=min(int(x[:j].min()) if j else 2**62,int(x[j+1:].min()) if j+1<len(x) else 2**62)
    sums=np.zeros(H.shape[1],np.int64);np.add.at(sums,H.indices,check)
    assert np.array_equal(gd*sums+gn*R,gd*R)
    assert np.array_equal(gd*(sums[H.indices]-check)+gn*R[H.indices],gd*u)
    rows.append(dict(case=pth.parent.name,status='PASS',gamma=f'{gn}/{gd}',checked_edges=H.nnz,H_sha256=meta['H_sha256']))
result=dict(status='PASS',certificates=len(rows),rows=rows)
(HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
