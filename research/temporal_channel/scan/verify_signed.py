"""Independent signed-cycle verifier; no trajectory/extraction imports."""
import os,hashlib,json,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy import sparse
HERE=Path(__file__).resolve().parent
SIGNED_CASES = {
    'lp20_T16', 'lp20_T20', 'lp20_T24',
    'mitten540_T12', 'mitten540_T18', 'mitten540_T20',
    'coset128_T12',
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(path):
    result=json.loads((path/'result.json').read_text());inp=HERE/'circuits'/path.name
    if result['certificate'] is not (path.name in SIGNED_CASES):
        raise ValueError(f'Signed certificate inventory mismatch for {path.name}')
    assert sha(inp/'H.npz')==result['H_sha256']
    assert sha(path/'probe.npz')==result['probe_sha256']
    probe=np.load(path/'probe.npz');assert probe['logs'].shape[0]==result['used']
    assert float(probe['logs'][-1,0])==result['peak']
    assert int(probe['logs'][-1,1])==result['unsatisfied']
    if not result['certificate']:
        return dict(case=path.name,certificate=False,status='finite probe only',passed=True)
    assert sha(path/'cycle.npz')==result['cycle_sha256']
    H=sparse.load_npz(inp/'H.npz').tocsr();H.sort_indices();p=H.indptr;v=H.indices
    row=np.repeat(np.arange(H.shape[0]),np.diff(p));degree=np.bincount(v,minlength=H.shape[1])
    z=np.load(path/'cycle.npz');initial=z['u'];s=z['s'];x=initial.copy()
    assert np.any(initial)
    assert np.array_equal(s,probe['s']);period=int(z['period']);mult=int(z['multiplier'])
    half=None;initial_belief=None;half_belief=None
    for t in range(period):
        assert int(np.max(np.abs(x)))*int(degree.max())<2**62
        absx=np.abs(x);first=np.minimum.reduceat(absx,p[:-1]);ties=absx==first[row]
        count=np.add.reduceat(ties.astype(np.int64),p[:-1])
        second=np.minimum.reduceat(np.where(ties,2**62,absx),p[:-1])
        mag=np.where(ties&(count[row]==1),second[row],first[row])
        parity=(s.astype(np.int64)+np.add.reduceat((x<0).astype(np.int64),p[:-1]))%2
        check=mag*(1-2*parity[row])*(1-2*(x<0).astype(np.int64))
        sums=np.zeros(H.shape[1],np.int64);np.add.at(sums,v,check)
        if t==0:initial_belief=sums.copy()
        if t==period//2:half_belief=sums.copy()
        x=sums[v]-check
        if t+1==period//2:half=x.copy()
    assert np.array_equal(x,mult*initial)
    return dict(case=path.name,passed=True,certificate=True,period=period,multiplier=mult,
                half_period_factor2_pass=bool(np.array_equal(half,2*initial)),
                message_magnitude_half_period_factor2_pass=bool(np.array_equal(np.abs(half),2*np.abs(initial))),
                message_magnitude_half_period_mismatch_count=int(np.count_nonzero(np.abs(half)!=2*np.abs(initial))),
                posterior_half_period_factor2_pass=bool(np.array_equal(half_belief,2*initial_belief)),
                posterior_half_period_mismatch_count=int(np.count_nonzero(half_belief!=2*initial_belief)),
                posterior_half_period_max_abs_mismatch=int(np.max(np.abs(half_belief-2*initial_belief))),
                posterior_magnitude_half_period_factor2_pass=bool(np.array_equal(np.abs(half_belief),2*np.abs(initial_belief))),
                posterior_magnitude_half_period_mismatch_count=int(np.count_nonzero(np.abs(half_belief)!=2*np.abs(initial_belief))),
                checked_edge_outputs=period*H.nnz,zero_edges=int(np.sum(initial==0)))

if __name__=='__main__':
    started=time.time()
    expected = {
        f'{code}_T{rounds}'
        for code in ('lp20', 'mitten540', 'coset128')
        for rounds in (4, 8, 12, 16, 20, 24)
    } | {'mitten540_T18'}
    paths = sorted(path for path in (HERE / 'signed').iterdir() if path.is_dir())
    actual = {path.name for path in paths}
    if actual != expected:
        raise ValueError(
            f'Signed probe inventory mismatch: missing={sorted(expected - actual)}, '
            f'unexpected={sorted(actual - expected)}'
        )
    results=[verify(p) for p in paths]
    out=dict(passed=all(r['passed'] for r in results),cases=results,seconds=time.time()-started)
    (HERE/'signed_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
