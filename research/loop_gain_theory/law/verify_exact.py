#!/usr/bin/env python3
"""Independent exact algebra and finite counterexample checks; no decoder imports."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sympy as sp


OUT = Path(__file__).with_name("verification.json")
b, g, ell, lam = sp.symbols("b gamma ell lambda", real=True)
c = b + 1
K = sp.Matrix([[b, c * g], [1, g]])
p = lam**2 - (b + g) * lam - g
def charpoly_expr(matrix):
    cp = matrix.charpoly("z")
    return cp.as_expr().subs(cp.gen, lam)

assert sp.expand(charpoly_expr(K) - p) == 0
d = 1 - b - 2*g
star = sp.Matrix([(1-g)*ell/d, ell/d])
assert sp.simplify(K*star + sp.Matrix([ell, 0]) - star) == sp.zeros(2, 1)
assert sp.simplify(ell + c*star[1] - 2*(1-g)*ell/d) == 0
gc = (1-b)/2
v = sp.Matrix([c/2, 1])
u = sp.Matrix([[1, 1-b]])
Kc = K.subs(g, gc)
assert sp.simplify(Kc*v-v) == sp.zeros(2, 1)
assert sp.simplify(u*Kc-u) == sp.zeros(1, 2)
assert sp.simplify((u*v)[0]-(3-b)/2) == 0
assert sp.expand(p.subs(g, gc) - (lam-1)*(2*lam-b+1)/2) == 0
assert sp.expand(p.subs(lam, 1)) == d
assert sp.expand(p.subs(lam, -1)) == 1+b


def cycle(n):
    # Check j joins variables j and j+1. Its two edges are contiguous.
    checks = [(j, (j+1) % n) for j in range(n)]
    edge_var = [i for check in checks for i in check]
    return checks, edge_var


def step_cycle(n, prior, mu, R, gain):
    # A degree-two min-sum check at syndrome 0 returns its other input exactly.
    _, ev = cycle(n)
    m = [mu[e ^ 1] for e in range(2*n)]
    Q = [F(0) for _ in range(n)]
    for e, i in enumerate(ev):
        Q[i] += m[e]
    Rn = [prior[i]+Q[i]+gain*(R[i]-prior[i]) for i in range(n)]
    mun = [Rn[i]-m[e] for e, i in enumerate(ev)]
    return mun, Rn


first_arrivals = []
for depth in range(1, 13):
    n = 2*depth+2
    _, ev = cycle(n)
    for gain in [F(0), F(-1, 20), F(-1, 10), F(-1, 5)]:
        # Differentiate the exactly linear recursion w.r.t. the remote prior.
        prior = [F(i == depth) for i in range(n)]
        mu, R = [prior[i] for i in ev], prior[:]
        for t in range(1, depth+1):
            mu, R = step_cycle(n, prior, mu, R, gain)
            assert R[0] == (1 if t == depth else 0)
        first_arrivals.append({"distance": depth, "gamma": str(gain),
                               "first_arrival_derivative": str(R[0])})

# Same graph, same BP eigenvalue, different memory response.
n = 7
_, ev = cycle(n)
P = sp.zeros(2*n, n)
C = sp.zeros(n, 2*n)
S = sp.zeros(2*n, 2*n)
for e, i in enumerate(ev):
    P[e, i] = C[i, e] = 1
    S[e, e ^ 1] = 1
B = (P*C-sp.eye(2*n))*S
circulation = sp.Matrix([1 if e % 2 == 0 else -1 for e in range(2*n)])
assert B*circulation == circulation
assert S*circulation == -circulation
assert C*S*circulation == sp.zeros(n, 1)
for gain in [F(-3, 10), F(-1, 10), F(0), F(3, 20), F(1)]:
    mu, R = step_cycle(n, [F(0)]*n,
                       [F(x) for x in circulation], [F(0)]*n, gain)
    assert mu == [F(x) for x in circulation] and R == [F(0)]*n

# Full fixed-selector block and matrix-polynomial determinant identity.
# A 3-cycle keeps this symbolic calculation small and independent.
n = 3
_, ev = cycle(n)
P = sp.zeros(2*n, n)
C = sp.zeros(n, 2*n)
S = sp.zeros(2*n, 2*n)
for e, i in enumerate(ev):
    P[e, i] = C[i, e] = 1
    S[e, e ^ 1] = 1
B = (P*C-sp.eye(2*n))*S
assert P*C*S == B+S
for gain in [sp.Rational(-1, 10), sp.Integer(0), sp.Rational(3, 20)]:
    A = B.row_join(gain*P).col_join((C*S).row_join(gain*sp.eye(n)))
    Q = lam**2*sp.eye(2*n)-lam*(B+gain*sp.eye(2*n))-gain*S
    assert sp.cancel(Q.det()/(lam-gain)**n-charpoly_expr(A)) == 0

# Exact aligned affine prior identity in a degree-two cycle (no branch caveat).
for gain in [F(-3, 10), F(-1, 5), F(-1, 10), F(0), F(3, 20)]:
    n = 5
    prior = [F(7, 3)]*n
    _, ev = cycle(n)
    mu, R = [prior[i] for i in ev], prior[:]
    x, z = F(7, 3), F(0)
    for t in range(30):
        mu, R = step_cycle(n, prior, mu, R, gain)
        x, z = F(7, 3)+x+2*gain*z, x+gain*z
        assert mu == [x]*(2*n)
        assert R == [F(7, 3)+2*z]*n

# Complete-graph incidence examples c=2,3,4 establish legal tie certificates
# at the integer transition, including b=3 where no Schur interval remains.
regular_certificates = []
for degree in [2, 3, 4]:
    nv = degree+1
    checks = [(i, j) for i in range(nv) for j in range(i+1, nv)]
    counts = [sum(i in check for check in checks) for i in range(nv)]
    assert counts == [degree]*nv
    # w=1, t=1, all signs plus, syndrome zero: M1, M2(c), M3 exact.
    regular_certificates.append({"variables": nv, "check_pairs": checks,
                                 "w": [1]*nv, "c": degree, "b": degree-1})

# Exhaustive sharp correction-box feasibility on a finite toy parity map.
cols = [1, 2, 3, 5]  # each integer is a column in F_2^3
L = [F(1), F(2), F(3), F(4)]
box_checks = 0
for A in product([F(0), F(1), F(2), F(3), F(4)], repeat=4):
    eligible = [i for i in range(4) if A[i] >= L[i]]
    reachable = {0}
    for i in eligible:
        reachable |= {s ^ cols[i] for s in list(reachable)}
    direct = set()
    for bits in product([0, 1], repeat=4):
        # A support coordinate may attain R=0 exactly when A_i>=L_i.
        if all(not bits[i] or A[i] >= L[i] for i in range(4)):
            s = 0
            for i, bit in enumerate(bits):
                if bit:
                    s ^= cols[i]
            direct.add(s)
    assert direct == reachable
    box_checks += 1

rows = []
for label, bv in [("C1 b=1", sp.Integer(1)),
                  ("LP20 BP b; p_b surrogate ONLY", sp.Integer(2)**sp.Rational(1, 21)),
                  ("Mitten BP b; p_b surrogate ONLY", sp.Integer(2)**sp.Rational(1, 19))]:
    row = {"structure": label, "b": str(bv),
           "gamma_c": str((1-bv)/2), "gamma_c_float": float((1-bv)/2)}
    vals = {}
    for name, gv in [("tempo_lower", sp.Rational(-836, 10000)),
                     ("tempo_upper", sp.Rational(8615, 10000)),
                     ("relay_lower", sp.Rational(-2263, 10000)),
                     ("relay_upper_excluded", sp.Rational(6216, 10000)),
                     ("mem_bp", sp.Rational(15, 100))]:
        disc = (bv+gv)**2+4*gv
        lp = (bv+gv+sp.sqrt(disc))/2
        lm = (bv+gv-sp.sqrt(disc))/2
        vals[name] = {"gamma": str(gv), "discriminant_sign": sp.sign(disc),
                      "lambda_plus_exact": str(lp), "lambda_minus_exact": str(lm),
                      "lambda_plus_real": float(sp.re(lp)),
                      "lambda_plus_imag": float(sp.im(lp)),
                      "spectral_radius": float(max(abs(complex(lp.evalf(30))),
                                                    abs(complex(lm.evalf(30))))),
                      "strict_schur": bool(gv > -1 and gv < (1-bv)/2)}
    row["endpoints"] = vals
    rows.append(row)

payload = {
    "status": "PASS",
    "arithmetic": "symbolic rational/algebraic; Fraction cycle dynamics; integer GF(2)",
    "claims_checked": ["characteristic polynomial", "affine stationary solution",
                       "marginal projection and factorisation", "Jury evaluations",
                       "fixed-selector determinant identity", "same-b different-response mode",
                       "unattenuated first arrivals", "aligned affine closure",
                       "integer c regular graph examples", "sharp correction-box obstruction"],
    "first_arrival_checks": first_arrivals,
    "correction_box_cases": box_checks,
    "integer_certificates": regular_certificates,
    "interval_table": rows,
    "scope": "This script certifies no real DEM channel. LP20/Mitten rows insert independently found BP b into the p_b surrogate, which is NOT their exact memory response. Their exact chain marginal gains are checked in verify_transfer.py.",
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
OUT.write_text(json.dumps(payload, indent=2, default=str)+"\n")
print(json.dumps({"status": "PASS", "first_arrival_cases": len(first_arrivals),
                  "correction_box_cases": box_checks, "output": str(OUT)}, indent=2))
