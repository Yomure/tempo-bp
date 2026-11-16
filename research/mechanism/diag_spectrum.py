"""Linearization of memory min-sum along trapped trajectories (gross code, p = 0.4%).

In a linear region sigma the variable-to-check messages obey
    mu^{t+1} = (B_sigma + Gamma) mu^t + Gamma S_sigma' mu^{t-1} + const,
with S the signed min-selection operator on directed edges and B = (N_v - I) S a signed sub-operator
of the non-backtracking matrix of the Tanner graph. We compute dominant eigenvalues of B (gamma = 0)
and Floquet multipliers of two-step products, then compare measured growth under uniform memory.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from sim import *
circuit, pb = problem_from_circuit(ROOT/"examples/circuits/bb144_memory_x_p0.004.stim")
prm = load_profile("bb144")
det, _ = circuit.compile_detector_sampler(seed=11).sample(1500, separate_observables=True)
E = pb.E
Nv = (pb.A_ev.T @ pb.A_ev).tocsr()            # edge-edge, same variable
Nv_minus_I = Nv - sp.identity(E, format="csr")

def selection(sim, b):
    """Signed min-selection operator S for shot b at the current messages."""
    v2c = sim.v2c[b:b+1]
    mag = np.abs(v2c); neg = v2c < 0; rs = pb.row_start; rowid = pb.rowid
    min1 = np.minimum.reduceat(mag, rs, axis=1)
    eidx = np.where(mag == min1[:, rowid], np.arange(E)[None, :], -1)
    arg = np.maximum.reduceat(eidx, rs, axis=1)[0]
    mag2 = mag.copy(); mag2[0, arg] = np.inf
    second = mag2[0].copy()
    eidx2 = np.where(mag2 == np.minimum.reduceat(mag2, rs, axis=1)[:, rowid], np.arange(E)[None, :], -1)
    arg2 = np.maximum.reduceat(eidx2, rs, axis=1)[0]
    par = (np.add.reduceat(neg, rs, axis=1) % 2)[0]
    tot = sim.sgn_s[b, pb.nonempty] * (1 - 2 * par)
    sgn = (1 - 2 * neg[0]).astype(float)
    e = np.arange(E)
    src = np.where(e == arg[rowid], arg2[rowid], arg[rowid])   # edge supplying the minimum for e
    eps = tot[rowid] * sgn * sgn[src]
    return sp.csr_matrix((eps, (e, src)), shape=(E, E))

def top(op, k=6):
    vals = sla.eigs(op, k=k, which="LM", return_eigenvectors=False, maxiter=5000, tol=1e-6)
    return vals[np.argsort(-np.abs(vals))]

sim = Sim(pb, prm, mode="bp"); rng = np.random.default_rng(0)
sim.init(det, rng)
for _ in range(300): sim.step()
trapped = np.flatnonzero(sim.active)
print("BP: trapped after 300 its:", trapped.size, "of", det.shape[0])
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for b in trapped[:8]:
    S0 = selection(sim, b)
    B0 = Nv_minus_I @ S0
    ev = top(B0)
    print(f"shot {b}: unsat={int(sim.residual(sim.decision())[b].sum())}  top eig of B: ", np.round(ev[:5], 3), " |.|", np.round(np.abs(ev[:5]), 3))
# period structure of hard decisions for trapped shots
hist = []
for _ in range(64):
    sim.step(); hist.append(sim.decision()[trapped].copy())
hist = np.array(hist)                          # t, shot, N
for j, b in enumerate(trapped[:8]):
    h = hist[:, j, :]
    per = next((q for q in range(1, 33) if np.array_equal(h[q:], h[:-q])), None)
    flips = (h[1:] != h[:-1]).any(axis=0).sum()
    print(f"shot {b}: hard-decision period {per}, variables that ever flip in 64 its: {int(flips)}")
