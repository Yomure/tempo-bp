#!/usr/bin/env python3
"""Independent exact symbolic audit of the temporal-chain transfer algebra."""
from pathlib import Path
import hashlib
import json
import sympy as s

lam, g, r = s.symbols("lambda gamma r", real=True)
k, h = lam-g, g/lam
T = s.Matrix([[(1-h*h)/k, h], [-h, k]])
assert s.simplify(T.det()-1) == 0
assert s.simplify(T[0, 0]-(lam+g)/lam**2) == 0
N = s.Matrix([[1, 1], [-1, -1]])
assert N*N == s.zeros(2)
assert s.simplify(T.subs(lam, 1)-s.eye(2)-g*N) == s.zeros(2)
Tr = s.eye(2)+r*g*N
Tp = s.simplify(T.diff(lam).subs(lam, 1))
# Differentiate T^r as sum_j T^j T' T^(r-1-j), then sum the polynomial j.
Trp = (r*Tp + g*r*(r-1)/2*(N*Tp+Tp*N)
       +g*g*r*(r-1)*(r-2)/6*N*Tp*N)
boundary = [(2+h)/k, (2*k+h)/(k+2*h)]
for index, B in enumerate(boundary):
    B0 = s.factor(B.subs(lam, 1))
    v, w = s.Matrix([B0, 1]), s.Matrix([[-B0, 1]])
    F = s.factor((w*Tr*v)[0])
    target = (-3*(1+(3*r+2)*g)/(1-g)**2 if index == 0
              else -3*(1+(3*r-2)*g)/(1+g)**2)
    assert s.simplify(F-target) == 0
    if index == 0:
        gc = -1/(3*r+2)
        Bp = s.diff(B, lam).subs(lam, 1)
        Fl = s.factor((s.Matrix([[-Bp, 0]])*Tr*v
                       +w*Trp*v+w*Tr*s.Matrix([Bp, 0]))[0])
        Flc = s.factor(Fl.subs(g, gc))
        Fgc = s.factor(s.diff(F, g).subs(g, gc))
        assert s.simplify(Flc-(13*r**3+21*r**2+11*r+2)/(3*(r+1)**2)) == 0
        assert s.simplify(Fgc+(3*r+2)**3/(3*(r+1)**2)) == 0
        slope = s.factor(-Fgc/Flc)
        assert s.simplify(slope-(3*r+2)**3/(13*r**3+21*r**2+11*r+2)) == 0

rows = []
for name, length in [("LP20", 20), ("Mitten-540", 18)]:
    gain = -s.Rational(1, 3*length+2)
    Tv = s.simplify(T.subs({lam: 1, g: gain}))
    Bv = s.simplify(boundary[0].subs({lam: 1, g: gain}))
    current = s.Matrix([Bv, 1])
    states = []
    for j in range(length+1):
        expected = s.Matrix([s.Rational(2*length+1-j, length+1),
                             s.Rational(length+1+j, length+1)])
        assert current == expected
        assert all(x>0 for x in current)
        states.append([str(x) for x in current])
        if j < length:
            current = Tv*current
    assert current[1] == Bv*current[0]
    b = s.Integer(2)**s.Rational(1, length+1)
    rows.append({"code": name, "links": length, "gamma_critical": str(gain),
                 "gamma_critical_float": float(gain), "bp_b_exact": str(b),
                 "bp_b_float": float(b), "scalar_extrapolated_gamma": float((1-b)/2),
                 "local_root_slope_exact": str(slope.subs(r, length)),
                 "local_root_slope_float": float(slope.subs(r, length)),
                 "link_states_at_critical": states,
                 "scope": "Chain algebra only. Full DEM certificate required separately."})

out = Path(__file__).with_name("transfer_verification.json")
payload = {"status": "PASS", "arithmetic": "exact SymPy rational symbolic algebra",
           "identities": ["det(T)=1", "both boundary F(1,gamma)", "critical derivative",
                          "positive critical chain states"], "structures": rows,
           "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out.write_text(json.dumps(payload, indent=2)+"\n")
print(json.dumps({"status": "PASS", "output": str(out), "structures": len(rows)}, indent=2))
