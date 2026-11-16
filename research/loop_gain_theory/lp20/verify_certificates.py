"""Read-only independent verifier: row-loop check pass, exact integers/rationals."""
from pathlib import Path
from fractions import Fraction
import numpy as np,json,hashlib
from scipy import sparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];INPUT=ROOT/'research/inputs/transfer/lp20'
H=sparse.load_npz(INPUT/'H.npz').tocsr();H.sort_indices();ev=H.indices;cp=H.indptr;E=H.nnz;N=H.shape[1]
EXPECTED='7d5729b86956a6fa5f535ed1efca8ff97666bd13997e56723bae8e912a041b60'
assert hashlib.sha256((INPUT/'H.npz').read_bytes()).hexdigest()==EXPECTED
C=sparse.csr_matrix((np.ones(E,np.int64),(ev,np.arange(E))),shape=(N,E))
DEGMAX=int(np.max(np.diff(H.tocsc().indptr)))

def integer_size(x):
    lo,hi=int(np.min(x)),int(np.max(x));assert -2**62<lo and hi<2**62
    return max(abs(lo),abs(hi))

def sums(m):
    assert DEGMAX*integer_size(m)<2**62
    return np.asarray(C@m)

def check(u,s):
    integer_size(u)
    z=np.empty_like(u)
    for a in range(H.shape[0]):
        lo,hi=cp[a:a+2];x=u[lo:hi];mag=abs(x);two=np.partition(mag,1)[:2];sgn=-1 if (int(s[a])+np.count_nonzero(x<0))%2 else 1
        z[lo:hi]=np.where(mag==two[0],two[1],two[0])*sgn*np.where(x<0,-1,1)
    return z

def main():
    results={}
    for filename in ['integer_orbit_certificate.npz','shot3_integer_certificate.npz']:
        z=np.load(HERE/filename);u=z['u'];s=z['syndrome'] if 'syndrome' in z else np.zeros(H.shape[0],np.uint8);v=u.copy();period=int(z['period']);mult=int(z['multiplier']);supports=[];half=False
        for t in range(period):
            m=check(v,s);assert (DEGMAX+1)*integer_size(m)<2**62
            v=sums(m)[ev]-m;assert max(abs(v))<2**55;supports.append(int(np.count_nonzero(v)))
            if t+1==period//2 and mult==4:half=np.array_equal(v,2*u)
        assert np.array_equal(v,mult*u),filename
        results[filename]=dict(period=period,multiplier=mult,exact=True,half_period_factor2=bool(half),support_min=min(supports),support_max=max(supports))
    z=np.load(HERE/'negative_fixed_certificate.npz');u=z['u'];R=z['R'];m=check(u,np.zeros(H.shape[0],np.uint8));S=sums(m)
    assert 62*(DEGMAX+1)*integer_size(m)+integer_size(R)<2**62
    assert np.array_equal(m,z['m']);assert np.array_equal(62*(S[ev]-m)-R[ev],62*u);assert np.array_equal(62*S-R,62*R)
    results['negative_fixed_certificate.npz']=dict(gamma='-1/62',exact=True,minimum_u=int(u.min()),minimum_R=int(R.min()))
    cw=[]
    for filename in sorted(HERE.glob('cw_g*.npz')):
        z=np.load(filename);u=z['u'];R=z['R'];p=int(z['g_num']);q=int(z['g_den']);m=check(u,np.zeros(H.shape[0],np.uint8));S=sums(m)
        assert q*(DEGMAX+1)*integer_size(m)+abs(p)*integer_size(R)<2**62
        assert q*max(integer_size(u),integer_size(R))<2**62
        nn=np.r_[q*(S[ev]-m)+p*R[ev],q*S+p*R];dd=q*np.r_[u,R];assert dd.min()>0
        vals=nn/dd;jlo=np.argmin(vals);jhi=np.argmax(vals);nlo,dlo=int(nn[jlo]),int(dd[jlo]);nhi,dhi=int(nn[jhi]),int(dd[jhi])
        # Verify all coordinates by arbitrary precision cross multiplication.
        for n,d in zip(nn,dd):
            n,d=int(n),int(d);assert n*dlo>=nlo*d;assert n*dhi<=nhi*d
        cw.append(dict(file=filename.name,gamma=str(Fraction(p,q)),lower=str(Fraction(nlo,dlo)),upper=str(Fraction(nhi,dhi)),lower_float=nlo/dlo,upper_float=nhi/dhi,exact=True))
    results['cw']=cw;results['H_sha256']=EXPECTED
    (HERE/'independent_verification.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))

if __name__=='__main__':main()
