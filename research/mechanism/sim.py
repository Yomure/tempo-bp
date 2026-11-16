"""Vectorized, instrumented memory min-sum BP with the TEMPO controller (diagnostics only).

Mathematically identical to docs/theory.md (alpha = 1, peeling of weight-one checks, look-ahead reuse),
but batched over shots in NumPy and with hooks that record the trajectory. Floating-point summation
order differs from the Rust core, so individual chaotic trajectories can differ in the last bits; the
statistics agree (see validate.py).
"""
from __future__ import annotations

import importlib.util
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]


def load_dem_module():
    spec = importlib.util.spec_from_file_location("tempo_dem", ROOT / "python/tempo_bp/dem.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_profile(name):
    return json.loads((ROOT / f"python/tempo_bp/profiles/{name}.json").read_text())["params"]


@dataclass
class Problem:
    H: sparse.csr_matrix
    O: sparse.csr_matrix
    priors: np.ndarray
    # derived
    L: np.ndarray = field(init=False)
    free: np.ndarray = field(init=False)
    steps: list = field(init=False)
    edge_var: np.ndarray = field(init=False)
    edge_chk: np.ndarray = field(init=False)
    row_start: np.ndarray = field(init=False)
    nonempty: np.ndarray = field(init=False)

    def __post_init__(self):
        H = sparse.csr_matrix(self.H).astype(np.uint8)
        H.sort_indices()
        self.H = H
        self.O = sparse.csr_matrix(self.O).astype(np.uint8)
        M, N = H.shape
        self.L = np.log((1 - self.priors) / self.priors)
        rows = [list(H.indices[H.indptr[a]:H.indptr[a + 1]]) for a in range(M)]
        cols = [[] for _ in range(N)]
        for a, r in enumerate(rows):
            for v in r:
                cols[v].append(a)
        degree = [len(r) for r in rows]
        queue = deque(a for a in range(M) if degree[a] == 1)
        fixed = np.zeros(N, bool)
        steps = []
        while queue:
            a = queue.popleft()
            if degree[a] != 1:
                continue
            v = next(v for v in rows[a] if not fixed[v])
            fixed[v] = True
            steps.append((v, a))
            for b in cols[v]:
                degree[b] -= 1
                if degree[b] == 1:
                    queue.append(b)
        self.free = ~fixed
        self.steps = steps
        ev, ec = [], []
        for a, r in enumerate(rows):
            for v in r:
                if not fixed[v]:
                    ev.append(v)
                    ec.append(a)
        self.edge_var = np.array(ev, np.int64)
        self.edge_chk = np.array(ec, np.int64)
        counts = np.bincount(self.edge_chk, minlength=M)
        self.nonempty = np.flatnonzero(counts > 0)
        self.row_start = np.concatenate([[0], np.cumsum(counts)])[:-1][self.nonempty]
        self.cols = cols
        self.rows = rows
        self.deg_free = np.bincount(self.edge_var, minlength=N)
        E = self.edge_var.size
        self.A_ev = sparse.csr_matrix((np.ones(E), (self.edge_var, np.arange(E))), shape=(N, E))
        self.A_cv = sparse.csr_matrix((np.ones(E), (self.edge_var, self.edge_chk)), shape=(N, M))
        self.rowid = np.repeat(np.arange(self.nonempty.size), counts[self.nonempty])

    @property
    def M(self):
        return self.H.shape[0]

    @property
    def N(self):
        return self.H.shape[1]

    @property
    def E(self):
        return self.edge_var.size

    def peel(self, S):
        """Fixed-variable values and reduced syndromes for a batch S (B x M)."""
        S = S.astype(np.uint8).copy()
        B = S.shape[0]
        fixed_val = np.zeros((B, self.N), np.uint8)
        for v, a in self.steps:
            val = S[:, a].copy()
            fixed_val[:, v] = val
            for b in self.cols[v]:
                S[:, b] ^= val
        return fixed_val, S


def problem_from_circuit(path):
    import stim
    dem_mod = load_dem_module()
    circuit = stim.Circuit.from_file(str(path))
    m = dem_mod.dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    return circuit, Problem(m.check_matrix, m.observables_matrix, m.priors)


class Sim:
    """Batched decoder. gamma_mode: 'tempo' (controller on), 'static' (same init, no control),
    'const' (uniform gamma0), 'bp' (gamma = 0)."""

    def __init__(self, prob: Problem, params: dict, mode="tempo", gamma0=0.0, gamma_interval=None):
        self.pb, self.p, self.mode, self.gamma0 = prob, dict(params), mode, gamma0
        self.interval = gamma_interval or (params["init_gamma_min"], params["init_gamma_max"])

    def init(self, S, rng):
        pb = self.pb
        B = S.shape[0]
        self.S = S.astype(np.uint8)
        self.fixed_val, self.Sred = pb.peel(self.S)
        self.sgn_s = 1.0 - 2.0 * self.Sred  # +1 / -1 per check
        self.c2v = np.zeros((B, pb.E))
        self.v2c = np.broadcast_to(pb.L[pb.edge_var], (B, pb.E)).copy()
        self.R = np.broadcast_to(pb.L, (B, pb.N)).copy()
        if self.mode == "bp":
            self.gamma = np.zeros((B, pb.N))
        elif self.mode == "const":
            self.gamma = np.full((B, pb.N), self.gamma0)
        else:
            lo, hi = self.interval
            self.gamma = rng.uniform(lo, hi, size=(B, pb.N))
        self.t = 0
        self.cached = False
        self.active = np.ones(B, bool)       # not yet converged
        self.iters = np.zeros(B, np.int64)
        self.last_ctrl = None

    # ------------------------------------------------------------------ passes
    def check_pass(self, v2c):
        pb = self.pb
        mag = np.abs(v2c)
        neg = v2c < 0
        rs = pb.row_start
        min1 = np.minimum.reduceat(mag, rs, axis=1)
        rowid = pb.rowid
        is_min = mag == min1[:, rowid]
        eidx = np.where(is_min, np.arange(pb.E)[None, :], -1)
        arg = np.maximum.reduceat(eidx, rs, axis=1)          # last edge attaining the minimum
        mag2 = mag.copy()
        np.put_along_axis(mag2, arg, np.inf, axis=1)
        min2 = np.minimum.reduceat(mag2, rs, axis=1)
        par = np.add.reduceat(neg, rs, axis=1) % 2
        out = np.where(np.arange(pb.E)[None, :] == arg[:, rowid], min2[:, rowid], min1[:, rowid])
        sign_tot = self.sgn_s[:, pb.nonempty][:, rowid] * (1 - 2 * par[:, rowid])
        sign_self = 1 - 2 * neg
        return out * sign_tot * sign_self, arg, rowid

    def field_sum(self, c2v):
        return np.asarray(self.pb.A_ev.dot(c2v.T)).T

    def decision(self):
        d = (self.R <= 0).astype(np.uint8)
        d[:, ~self.pb.free] = self.fixed_val[:, ~self.pb.free]
        return d

    def residual(self, d):
        return (self.pb.H.dot(d.T).T % 2).astype(np.uint8) ^ self.S

    # ------------------------------------------------------------------ one iteration
    def step(self, record=None):
        """Advance all still-active shots by one iteration (converged shots are frozen)."""
        pb, p = self.pb, self.p
        act = self.active
        if not self.cached:
            c2v, _, _ = self.check_pass(self.v2c)
            self.c2v = np.where(act[:, None], c2v, self.c2v)
        self.cached = False
        Q = self.field_sum(self.c2v)
        lam = pb.L[None, :] * (1 - self.gamma) + self.R * self.gamma
        Rn = lam + Q
        Rn[:, ~pb.free] = 0.0
        self.Rprev = self.R
        self.R = np.where(act[:, None], Rn, self.R)
        v2c = self.R[:, pb.edge_var] - self.c2v
        self.v2c = np.where(act[:, None], v2c, self.v2c)
        self.t += 1
        self.iters[act] += 1
        d = self.decision()
        r = self.residual(d)
        nun = r.sum(axis=1)
        conv = nun == 0
        self.active = act & ~conv
        info = dict(t=self.t, unsat=nun, d=d, r=r)
        K = p["update_interval"]
        if self.mode == "tempo" and self.t % K == 0 and self.active.any():
            info["ctrl"] = self.control(r)
        if record is not None:
            record(self, info)
        return info

    def control(self, r):
        pb, p = self.pb, self.p
        act = self.active
        c2v_next, _, _ = self.check_pass(self.v2c)
        self.c2v = np.where(act[:, None], c2v_next, self.c2v)
        self.cached = True
        Qn = self.field_sum(self.c2v)
        uns = np.asarray(pb.A_cv.dot(r.T.astype(np.float64))).T
        rho = np.where(pb.deg_free > 0, uns / np.maximum(pb.deg_free, 1), 0.0)
        conf = np.tanh(np.abs(self.R) / p["confidence_temperature"])
        gate = (1 - p["beta"]) + p["beta"] * rho
        kappa = np.clip(p["kappa0"] * conf * gate, 0, 1)
        D = self.R - pb.L[None, :]
        U = -p["zeta"] * np.tanh(self.R / p["target_temperature"])
        ok = np.abs(D) >= p["denominator_eps"]
        raw = np.where(ok, (U - pb.L[None, :] - Qn) / np.where(ok, D, 1.0), self.gamma)
        proj = np.clip(raw, p["gamma_min"], p["gamma_max"])
        new = np.clip((1 - kappa) * self.gamma + kappa * proj, p["gamma_min"], p["gamma_max"])
        upd = act[:, None] & pb.free[None, :] & (kappa > 0)
        old = self.gamma
        self.gamma = np.where(upd, new, old)
        pred_old = pb.L[None, :] + Qn + old * D      # next belief without the update
        pred_new = pb.L[None, :] + Qn + self.gamma * D
        return dict(raw=raw, kappa=kappa, rho=rho, U=U, D=D, pred_old=pred_old, pred_new=pred_new,
                    sat_lo=raw < p["gamma_min"], sat_hi=raw > p["gamma_max"], upd=upd, gamma_old=old)

    def run(self, S, T, rng, record=None, stop_when_done=True):
        self.init(S, rng)
        for _ in range(T):
            self.step(record)
            if stop_when_done and not self.active.any():
                break
        d = self.decision()
        return dict(converged=~self.active, iters=self.iters.copy(), decision=d)
