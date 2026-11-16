"""Symbolic and scalar checks of the temporal transfer pencil (no graph fitting)."""
from pathlib import Path
import json,os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import sympy as s
import numpy as np
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent
l,g,m,t=s.symbols('lambda gamma m T',real=True)
k=l-g;h=g/l
A=s.Matrix([[(1-h*h)/k,h],[-h,k]]);B=(m+h)/k
N=s.Matrix([[1,1],[-1,-1]])
assert N*N==s.zeros(2)
assert s.simplify(A.det()-1)==0
assert s.simplify(A.subs(l,1)-s.eye(2)-g*N)==s.zeros(2)
B0=B.subs(l,1)
F1=s.factor((s.Matrix([[-B0,1]])*(s.eye(2)+t*g*N)*s.Matrix([B0,1]))[0])
expected=(m+1)*(1-m-g*((m+1)*t+2))/(1-g)**2
assert s.simplify(F1-expected)==0
critical=-(m-1)/((m+1)*t+2)
assert s.simplify(F1.subs(g,critical))==0
assert s.simplify(B0.subs(g,critical)-(m*t+1)/(t+1))==0
slope=(t+(m+1)/m+(m*m-l*l)/(m*(l*l-1)))/(t+1)
# Low-order direct symbolic products independently check the general geometric-sum derivation.
for length in (1,2,3,4):
    F=(s.Matrix([[-B,1]])*A**length*s.Matrix([B,1]))[0]
    actual=(-s.diff(F,g)/s.diff(F,l)).subs(g,0).subs(m,l**(length+1))
    assert s.simplify(actual-slope.subs(t,length).subs(m,l**(length+1)))==0

def transfer_root(T,m,gamma):
    b=m**(1/(T+1));a=(T+(m+1)/m+(m*m-b*b)/(m*(b*b-1)))/(T+1)
    def f(lam):
        k=lam-gamma;h=gamma/lam;B=(m+h)/k
        A=np.array([[(1-h*h)/k,h],[-h,k]])
        u,v=np.linalg.matrix_power(A,T)@np.array([B,1.])
        return v-B*u
    lam=brentq(f,b+gamma*(a-.1),b+gamma*(a+.1),xtol=5e-15)
    return lam

rows=[]
for mult in (2,3):
    for T in (4,8,12,16,18,20,24):
        b=mult**(1/(T+1));a=float(slope.subs({t:T,m:mult,l:b}));derivatives=[]
        for gamma in (1e-4,1e-5):
            lam=transfer_root(T,mult,gamma);derivatives.append(dict(gamma=gamma,lambda_value=lam,quotient=(lam-b)/gamma))
        rows.append(dict(T=T,m=mult,b=b,gamma0=str(critical.subs({t:T,m:mult})),derivative=a,scalar_checks=derivatives))
payload=dict(status='PASS',unit_ray_formula=str(critical),positive_derivative=str(slope),
             proof='determinant, nilpotence and exact rational unit ray; derivative by general geometric series, checked directly at T=1,2,3,4',
             scope='numerical roots are diagnostic; algebra and graph certificates determine claims',rows=rows)
(HERE/'analytic.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2))
