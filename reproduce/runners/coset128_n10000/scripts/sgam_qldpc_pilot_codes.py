"""Fixed LP20/Kasai/Coset CSS codes and LP20/Kasai phenomenological models.

Sources: arxiv.org/html/2603.28627v1 Appendix A.1 (LP20),
arxiv.org/html/2604.16209v1 Appendix A/Table A1 (Kasai), and
arxiv.org/html/2610.40490v1 Methods IV.5 (noise and round counts).
LP20/Kasai distances in these sources are upper bounds. Coset128 uses the
author Coset2BGACodes JSON (source pinned below), which reports exact static
distance 12; this module does not certify any distance.

``sector='x'`` means X *errors*, detected by Hz and observed by logical Z.
Fault columns are round-major data increments, then round-major measurement
flips. There are r noisy measurements and a final perfect measurement, without
an additional data-noise interval. Detector rows are adjacent measurement XORs,
starting from a known zero syndrome. All logical labels retain all k bits.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Code:
    name: str
    n: int
    k: int
    hx: sparse.csr_matrix
    hz: sparse.csr_matrix
    lx: np.ndarray
    lz: np.ndarray


@dataclass(frozen=True)
class SectorModel:
    code: Code
    sector: str
    rounds: int
    h: sparse.csr_matrix
    observables: sparse.csr_matrix
    prior: np.ndarray


@dataclass(frozen=True)
class PhysicalSamples:
    data_x: np.ndarray
    data_z: np.ndarray
    measurement_x: np.ndarray
    measurement_z: np.ndarray
    shot_ids: np.ndarray


def _binary_csr(matrix):
    matrix = sparse.csr_matrix(matrix, dtype=np.uint8)
    matrix.sum_duplicates()
    matrix.data %= 2
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def _int_rows(matrix):
    a = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    return [int.from_bytes(row.tobytes(), "little")
            for row in np.packbits(a.astype(np.uint8) % 2, axis=1,
                                   bitorder="little")]


def _array_rows(rows, n):
    if not rows:
        return np.zeros((0, n), dtype=np.uint8)
    size = (n + 7) // 8
    packed = np.frombuffer(b"".join(row.to_bytes(size, "little") for row in rows),
                           dtype=np.uint8).reshape(len(rows), size)
    return np.unpackbits(packed, axis=1, count=n, bitorder="little")


def _insert_row(basis, row):
    while row:
        pivot = (row & -row).bit_length() - 1
        if pivot not in basis:
            basis[pivot] = row
            return True
        row ^= basis[pivot]
    return False


def _rref_rows(rows):
    basis = {}
    for row in rows:
        _insert_row(basis, row)
    pivots = sorted(basis)
    for pivot in reversed(pivots):
        for earlier in pivots:
            if earlier >= pivot:
                break
            if (basis[earlier] >> pivot) & 1:
                basis[earlier] ^= basis[pivot]
    return [basis[p] for p in pivots], pivots


def gf2_rank(matrix):
    """Exact GF(2) rank; Python integer bitsets avoid floating-point ranks."""
    return len(_rref_rows(_int_rows(matrix))[1])


def _kernel_rows(matrix):
    n = matrix.shape[1]
    rows, pivots = _rref_rows(_int_rows(matrix))
    free = sorted(set(range(n)) - set(pivots))
    return [(1 << f) | sum(((row >> f) & 1) << p
                          for row, p in zip(rows, pivots)) for f in free]


def _quotient_basis(checks, stabilizers):
    basis = {}
    for row in _int_rows(stabilizers):
        _insert_row(basis, row)
    logicals = [row for row in _kernel_rows(checks) if _insert_row(basis, row)]
    return _array_rows(logicals, checks.shape[1])


def _inverse_binary(matrix):
    n = matrix.shape[0]
    rows = [row | (1 << (n + i)) for i, row in enumerate(_int_rows(matrix))]
    reduced, pivots = _rref_rows(rows)
    if pivots != list(range(n)):
        raise ValueError("Singular logical pairing matrix")
    return _array_rows([row >> n for row in reduced], n)


def _paired_logicals(hx, hz):
    lx = _quotient_basis(hz, hx)
    lz = _quotient_basis(hx, hz)
    pairing = (lx @ lz.T) % 2
    lz = (_inverse_binary(pairing).T @ lz) % 2
    return lx, lz


def _permutation(a, b, size):
    col = np.arange(size)
    return sparse.csr_matrix((np.ones(size, dtype=np.uint8),
                              ((a * col + b) % size, col)), shape=(size, size))


def _lp20_checks():
    exponents = np.array([[0, 0, 0, 0, 0],
                          [0, 14, 19, 11, 26],
                          [0, 13, 2, 15, 21]])
    shifts = [_permutation(1, exponent, 33) for exponent in range(33)]
    hx = [[None] * 34 for _ in range(15)]
    hz = [[None] * 34 for _ in range(15)]
    # Tensor products are over F2[x]/(x^33+1), before binary expansion.
    for i in range(3):
        for j in range(5):
            for a in range(5):
                hx[5 * i + a][5 * j + a] = shifts[exponents[i, j]]
            for b in range(3):
                hx[5 * i + j][25 + 3 * i + b] = shifts[-exponents[b, j] % 33]
                for a in range(5):
                    hz[3 * j + b][5 * j + a] = shifts[exponents[b, a]]
            for b in range(3):
                hz[3 * j + b][25 + 3 * i + b] = shifts[-exponents[i, j] % 33]
    return _binary_csr(sparse.bmat(hx)), _binary_csr(sparse.bmat(hz))


def _kasai_checks():
    # Exactly the P=96 row of Table A1, not another same-size Kasai instance.
    f = [(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)]
    g = [(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)]
    fs = [_permutation(a, b, 96) for a, b in f]
    gs = [_permutation(a, b, 96) for a, b in g]
    hx = [[blocks[(j - i) % 6] for blocks in (fs, gs) for j in range(6)]
          for i in range(3)]
    hz = [[blocks[(i - j) % 6].T for blocks in (gs, fs) for j in range(6)]
          for i in range(3)]
    return _binary_csr(sparse.bmat(hx)), _binary_csr(sparse.bmat(hz))


COSET128_FIXTURE = Path(__file__).resolve().parent / 'data/coset128_author_code.json'
COSET128_FIXTURE_SHA256 = 'b027f5074b43e0e114eb83afd4fadf03bc96b2efbe5d72465d7e7ff05d58c033'
COSET128_SOURCE = ('https://github.com/aaydinnnn/Coset2BGACodes/blob/main/code_dict/'
    'code_n128_k16_d12_l128_m10_s1_a1_47_75_88_b1_8_12_19.json')


def coset128_blocks():
    """Load the author's fixed binary permutation matrices without a code search.

    The exact source bytes are pinned; d=12 is the author's reported static
    distance, not a distance certificate computed by this module.
    """
    payload = COSET128_FIXTURE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != COSET128_FIXTURE_SHA256:
        raise ValueError('Coset128 author fixture hash differs')
    source = json.loads(payload)
    expected = dict(n=128, k=16, d=12, is_exact_distance=True, l=128, m=10, s=1,
                    a=[1, 47, 75, 88], b=[1, 8, 12, 19])
    if source['metadata'] != expected:
        raise ValueError('Coset128 author metadata differs')
    blocks = {}
    for name in [f'{letter}{i}' for letter in 'AB' for i in range(1, 5)]:
        item = source['building_blocks'][name]
        rows, columns = item['rows'], item['cols']
        if sorted(rows) != list(range(64)) or sorted(columns) != list(range(64)):
            raise ValueError('Coset128 building block is not a permutation')
        blocks[name] = sparse.csr_matrix((np.ones(64, dtype=np.uint8),
                                         (rows, columns)), shape=(64, 64))
    return blocks


def _coset128_checks():
    blocks = coset128_blocks()
    a = _binary_csr(sum(blocks[f'A{i}'] for i in range(1, 5)))
    b = _binary_csr(sum(blocks[f'B{i}'] for i in range(1, 5)))
    return _binary_csr(sparse.hstack([a, b])), _binary_csr(sparse.hstack([b.T, a.T]))


@lru_cache(maxsize=3)
def build_code(name):
    """Build and validate the fixed code and a full paired CSS logical basis."""
    name = name.lower()
    if name == "lp20":
        hx, hz = _lp20_checks()
        expected_n, expected_k = 1122, 148
    elif name == "kasai":
        hx, hz = _kasai_checks()
        expected_n, expected_k = 1152, 580
    elif name == "coset128":
        hx, hz = _coset128_checks()
        expected_n, expected_k = 128, 16
    else:
        raise ValueError("name must be 'lp20', 'kasai' or 'coset128'")
    if hx.shape[1] != expected_n or hz.shape[1] != expected_n:
        raise ValueError("Unexpected physical code size")
    if _binary_csr(hx @ hz.T).nnz:
        raise ValueError("CSS checks do not commute")
    k = expected_n - gf2_rank(hx) - gf2_rank(hz)
    if k != expected_k:
        raise ValueError(f"Unexpected code dimension: {k}, expected {expected_k}")
    lx, lz = _paired_logicals(hx, hz)
    if lx.shape != (k, expected_n) or lz.shape != (k, expected_n):
        raise ValueError("Incomplete logical basis")
    if np.any((hz @ lx.T) % 2) or np.any((hx @ lz.T) % 2):
        raise ValueError("Logicals do not commute with the checks")
    if not np.array_equal((lx @ lz.T) % 2, np.eye(k, dtype=np.uint8)):
        raise ValueError("Logical X/Z pairs are not canonical")
    return Code(name, expected_n, k, hx, hz, lx, lz)


def build_sector(code, sector, p, rounds=None):
    """Binary spacetime model; sector names denote the physical error type."""
    if code.name not in ("lp20", "kasai"):
        raise ValueError("phenomenological model is only defined for lp20/kasai")
    if sector not in ("x", "z"):
        raise ValueError("sector must be 'x' or 'z'")
    if not 0 <= p <= 0.75:
        raise ValueError("p must be in [0, 0.75]")
    rounds = (5 if code.name == "lp20" else 8) if rounds is None else rounds
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    checks, logicals = ((code.hz, code.lz) if sector == "x"
                        else (code.hx, code.lx))
    m, n = checks.shape
    data_time = sparse.vstack([sparse.eye(rounds, dtype=np.uint8),
                               sparse.csr_matrix((1, rounds), dtype=np.uint8)])
    measurement_time = sparse.diags([np.ones(rounds), np.ones(rounds)],
                                    [0, -1], shape=(rounds + 1, rounds),
                                    dtype=np.uint8)
    h = _binary_csr(sparse.hstack([sparse.kron(data_time, checks),
                                  sparse.kron(measurement_time,
                                              sparse.eye(m, dtype=np.uint8))]))
    observables = _binary_csr(sparse.hstack([
        sparse.csr_matrix(np.tile(logicals, (1, rounds))),
        sparse.csr_matrix((code.k, rounds * m), dtype=np.uint8)]))
    data_p = p if code.name == "lp20" else 2 * p / 3
    measurement_p = p if code.name == "lp20" else 4 * p / 3
    prior = np.concatenate([np.full(rounds * n, data_p),
                            np.full(rounds * m, measurement_p)])
    return SectorModel(code, sector, rounds, h, observables, prior)


def sample_physical(code, p, rounds=None, seed=0, start=0, count=1):
    """Shot-indexed physical RNG, invariant under splitting batches/workers.

    measurement_x/z label the measured X/Z *checks*. Thus an X error sector
    uses measurement_z. Kasai samples I/X/Y/Z jointly, retaining shared Y.
    """
    model = build_sector(code, "x", p, rounds)
    rounds = model.rounds
    if start < 0 or count < 0 or seed < 0:
        raise ValueError("seed, start and count must be nonnegative")
    shape = (count, rounds, code.n)
    data_x, data_z = np.empty(shape, dtype=np.bool_), np.empty(shape, dtype=np.bool_)
    mx = np.empty((count, rounds, code.hx.shape[0]), dtype=np.bool_)
    mz = np.empty((count, rounds, code.hz.shape[0]), dtype=np.bool_)
    shot_ids = np.arange(start, start + count, dtype=np.int64)
    q = p if code.name == "lp20" else 4 * p / 3
    code_id = 1122 if code.name == "lp20" else 1152
    for offset, shot_id in enumerate(shot_ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, code_id, int(shot_id)]))
        u = rng.random((rounds, code.n))
        if code.name == "lp20":
            data_x[offset] = u < p
            data_z[offset] = rng.random((rounds, code.n)) < p
        else:
            # Consecutive intervals X, Y, Z, I; marginal X/Z rate is 2p/3.
            data_x[offset] = u < 2 * p / 3
            data_z[offset] = (u >= p / 3) & (u < p)
        mx[offset] = rng.random(mx.shape[1:]) < q
        mz[offset] = rng.random(mz.shape[1:]) < q
    return PhysicalSamples(data_x, data_z, mx, mz, shot_ids)


def sector_faults(model, physical):
    """Return the exact binary fault trajectories in the model column order."""
    data, measurement = ((physical.data_x, physical.measurement_z)
                         if model.sector == "x"
                         else (physical.data_z, physical.measurement_x))
    count = len(physical.shot_ids)
    m = model.code.hz.shape[0] if model.sector == "x" else model.code.hx.shape[0]
    if data.shape != (count, model.rounds, model.code.n) or measurement.shape != (
            count, model.rounds, m):
        raise ValueError("Physical sample shape does not match sector model")
    return np.concatenate([data.reshape(count, model.rounds * model.code.n),
                           measurement.reshape(count, model.rounds * m)],
                          axis=1).astype(np.uint8)


def sector_samples(model, physical):
    """Return detector syndromes [N,m(r+1)] and all logical labels [N,k]."""
    faults = sector_faults(model, physical)
    return ((model.h @ faults.T).T % 2,
            (model.observables @ faults.T).T % 2)
