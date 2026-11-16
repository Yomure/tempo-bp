"""Exact polynomial-field and rational-interval verifier of full positive eigenrays.
The only floating calculation selects an isolating bracket; every accepted identity,
root existence, positivity and branch inequality is checked with rationals.
"""
from pathlib import Path
from fractions import Fraction as F
import numpy as np,sympy as S,mpmath as mp,json,hashlib,argparse,time
from scipy import sparse
D=Path(__file__).resolve().parent;ROOT=D.parents[2];DATA=ROOT/'research/inputs/transfer/mitten540';H=sparse.load_npz(DATA/'H.npz').tocsr();H.sort_indices();M,N=H.shape;ptr=H.indptr;vi=H.indices;ec=np.repeat(np.arange(M),np.diff(ptr));C=H.tocsc();deg=np.diff(C.indptr)
# Check output labels q_j=v_j=u_(18-j), j=0..18.
a=ec//216;lab=np.minimum(a,18-a)
for v in np.flatnonzero(deg==2):
 ch=C.indices[C.indptr[v]:C.indptr[v+1]];u,w=ch//216;assert w==u+1 and ch[1]-ch[0]==216
 for chk,label in [(ch[0],18-u),(ch[1],w)]:lab[ptr[chk]+np.searchsorted(vi[ptr[chk]:ptr[chk+1]],v)]=label
counts=np.zeros((N,19),np.int16);np.add.at(counts,(vi,lab),1);unique,inverse=np.unique(counts,axis=0,return_inverse=True);types,edge_type=np.unique(np.column_stack((inverse[vi],lab)),axis=0,return_inverse=True)
x=S.Symbol('x')
def prove(gtext,branch,guess):
 start=time.time();g=S.Rational(gtext);k=x-g;h=g/x;Dden=x*x*k
 bn,bd=((2*x+g,x*k) if branch==1 else (2*x*k+g,x*k+2*g));U=S.Poly(bn,x);V=S.Poly(bd,x)
 A=S.Poly(x*x-g*g,x);B=S.Poly(g*x*k,x);CC=S.Poly(x*x*k*k,x)
 for _ in range(9):U,V=A*U+B*V,-B*U+CC*V
 fac=S.factor_list(U-V)[1];polys=[p for p,n in fac if p.degree()>0];P=min(polys,key=lambda p:abs(float(p.eval(guess)))/max(1.,max(abs(float(c)) for c in p.all_coeffs())));P=P.monic();degree=P.degree()
 def rem(p):return p.rem(P)
 zero=S.Poly(0,x,domain=S.QQ);one=S.Poly(1,x,domain=S.QQ)
 xi=S.invert(S.Poly(x,x),P);ki=S.invert(S.Poly(k,x),P);hf=rem(g*xi);bnf=S.Poly(bn,x);bdi=S.invert(S.Poly(bd,x),P);u=rem(bnf*bdi);v=one;us=[u];vs=[v]
 af=rem((one-rem(hf*hf))*ki);kf=S.Poly(k,x)
 for _ in range(9):u,v=rem(af*u+hf*v),rem(-hf*u+kf*v);us.append(u);vs.append(v)
 assert us[9]==vs[9]
 qs=vs[:10]+[us[18-j] for j in range(10,19)]
 Qs=[]
 for row in unique:
  z=zero
  for j,n in enumerate(row):
   if n:z+=int(n)*qs[j]
  Qs.append(rem(ki*z))
 vals=[rem(Qs[int(c)]-rem(xi*qs[int(l)])) for c,l in types]
 # isolate the selected root with exact rational sign change
 mp.mp.dps=100;coeff=[mp.mpf(str(c)) for c in P.all_coeffs()];polyval=lambda t:mp.polyval(coeff,t)
 root=mp.findroot(polyval,(mp.mpf(str(guess))-.00001,mp.mpf(str(guess))+.00001))
 scale=10**60;lo=F(int(mp.floor(root*scale)),scale);hi=lo+F(1,scale)
 def evalq(poly,t):
  z=F(0)
  for c in poly.all_coeffs():z=z*t+F(int(c.p),int(c.q))
  return z
 assert evalq(P,lo)*evalq(P,hi)<0
 def interval(poly):
  low=high=F(0)
  for c in poly.all_coeffs():
   vs0=[low*lo,low*hi,high*lo,high*hi];cc=F(int(c.p),int(c.q));low=min(vs0)+cc;high=max(vs0)+cc
  return low,high
 derivative_interval=interval(P.diff());assert derivative_interval[0]>0 or derivative_interval[1]<0
 # Partition equal field elements exactly, then prove their total numerical order.
 allpoly=vals+qs;keys=[tuple(p.all_coeffs()) for p in allpoly];distinct={k:p for k,p in zip(keys,allpoly)}
 ordered=sorted(distinct,key=lambda key:float(evalq(distinct[key],(lo+hi)/2)))
 bounds=[interval(distinct[key]) for key in ordered];assert bounds[0][0]>0
 for j in range(len(bounds)-1):assert bounds[j][1]<bounds[j+1][0],('unseparated',j)
 rank={key:j for j,key in enumerate(ordered)};ranks=np.array([rank[k] for k in keys],np.int64);mu_rank=ranks[:len(vals)][edge_type];target_rank=ranks[len(vals):][lab]
 # Independent scalar loop over checks; rank preserves exact algebraic ordering.
 bad=[];tie_counts=[]
 for chk in range(M):
  b,e=ptr[chk],ptr[chk+1];r=mu_rank[b:e];tie_counts.append(int(np.sum(r==r.min())));i=int(np.argmin(r));first=int(r[i]);second=int(np.min(np.delete(r,i)));out=np.full(e-b,first);out[i]=second
  if not np.array_equal(out,target_rank[b:e]):bad.append(chk)
 result={'passed':not bad,'failed_checks':bad,'root_unique_in_bracket':True,'minimum_multiplicity_histogram':{str(t):tie_counts.count(t) for t in sorted(set(tie_counts))},'gamma':str(g),'branch':branch,'lambda_interval':[str(lo),str(hi)],'lambda_decimal':mp.nstr(root,30),'minimal_polynomial_degree':degree,'polynomial_coefficients':[str(c) for c in P.all_coeffs()],'variables':N,'messages_checked':len(vi),'distinct_field_values':len(ordered),'unique_variable_count_types':len(unique),'positive':True,'algebraic_check_map_exact':not bad,'seconds':time.time()-start}
 name='algebraic_'+gtext.replace('/','_')+'.json';(D/name).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['passed','gamma','branch','lambda_decimal','minimal_polynomial_degree','distinct_field_values','seconds']}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--gamma',default='1/10');ap.add_argument('--branch',type=int,default=2);ap.add_argument('--guess',type=float,default=1.224080272500746);args=ap.parse_args();prove(args.gamma,args.branch,args.guess)
