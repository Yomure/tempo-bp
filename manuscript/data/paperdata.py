"""Verified data layer for the TEMPO-BP manuscript.

Every number the paper may quote is loaded here from the committed tables under
``data/`` (never from prose, never by running a decoder).  The module supersedes
``paper/figscripts/paperdata.py`` and adds Mitten-540, Relay-BP-1, paired tests
with Holm families, per-seed results, convergence-versus-budget tables, isolated
single-worker timing and an internal-consistency self-test.

    python manuscript/data/paperdata.py          # self-test + write numbers.md
    python manuscript/data/paperdata.py --check  # self-test only

Conventions (paper_brief.md section 1.3/1.4, data/README.md)
-----------------------------------------------------------
* Method names in the API are the paper names of brief section 1.3
  (``TEMPO-BP``, ``TEMPO ensemble``, ``Relay-BP-5`` ...).  ``METHOD_KEY`` maps them
  to the run-time keys stored in ``data/`` (``SGAM``, ``SGAM-ensemble``/``M15``, ``Relay`` ...).
* Code names: ``BB72`` = [[72,12,6]], ``BB144`` = gross [[144,12,12]], ``LP20``,
  ``Kasai-96``, ``Coset-128``, ``Mitten-540``.
* logical failure = ``invalid`` (did not converge) + ``valid_logical`` (converged,
  >= 1 logical observable wrong).
* Ensemble latency = ideal parallel depth (per shot, max over members).  Ensemble
  seconds are sums of serial member API times and are *never* returned as latency.
* Per-round rate: 1 - (1 - P)^(1/T).  95% intervals are exact Clopper-Pearson.
* Timing: only isolated single-worker timing is exposed by ``timing()``:
  ``data/bb/timing.csv``, ``data/bb/relay1-timing.csv``, LP20/Kasai/Mitten summary
  rows with ``time_scope == single_worker_timing``, Mitten ``timing.csv`` and the
  Coset-128 ``timing.csv`` (single CPU, 100 reused inputs).  Accuracy-phase
  ``mean_decoder_seconds`` / ``concurrent_accuracy_api_not_latency`` rows are excluded.

Dependencies: numpy, scipy, csv, json (standard library otherwise).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUILD = Path(__file__).resolve().parents[1] / "build"

# ----------------------------------------------------------------------------- names
#: paper name -> data key (brief section 1.3).  ``M15`` is the Coset-128 display key of the ensemble.
METHOD_KEY = {
    "BP": "BP",
    "Mem-BP": "Mem",
    "DMem-BP": "DMem",
    "DMem-warm": "DMem-warm",
    "TEMPO-static": "SGAM-off",
    "TEMPO-BP": "SGAM",
    "TEMPO ensemble": "SGAM-ensemble",
    "Relay-BP-1": "Relay1",
    "Relay-BP-5": "Relay",
    "BP+OSD+CS-10": "BP_OSD",
}
KEY_METHOD = {v: k for k, v in METHOD_KEY.items()}
KEY_METHOD.update({"M15": "TEMPO ensemble", "TEMPO-BP": "TEMPO-BP", "Relay-BP-1": "Relay-BP-1"})

SINGLE_PATH = ("BP", "Mem-BP", "DMem-BP", "DMem-warm", "TEMPO-static", "TEMPO-BP", "BP+OSD+CS-10", "Relay-BP-1")
TRANSFER_METHODS = ("BP", "TEMPO-BP", "TEMPO ensemble", "Relay-BP-5")


@dataclass(frozen=True)
class Code:
    name: str
    params: str
    rounds: int
    folder: str
    data_key: object  # n for BB, code string for transfer
    member_cap: int   # per-member iteration limit of the ensemble
    members: int



def pkey(p) -> float:
    """Canonical float key for a physical error rate (absorbs 0.0011250000000000001 etc.)."""
    return round(float(p), 10)


def pct(p) -> str:
    """Display of p in percent with all significant digits: 0.0009843750 -> '0.0984375%'."""
    s = f"{float(p) * 100:.7f}".rstrip("0").rstrip(".")
    return s + "%"


# ----------------------------------------------------------------------------- statistics
def clopper_pearson(k: int, n: int, level: float = 0.95):
    if not (isinstance(k, (int, np.integer)) and isinstance(n, (int, np.integer))
            and n > 0 and 0 <= k <= n and 0 < level < 1):
        raise ValueError("Require integer 0 <= k <= n, n > 0, and 0 < level < 1")
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def per_round(P, T: int):
    P = np.asarray(P, float)
    if T <= 0 or np.any((P < 0) | (P > 1)):
        raise ValueError("Require probabilities in [0, 1] and T > 0")
    with np.errstate(divide="ignore"):
        return -np.expm1(np.log1p(-P) / T)


def mcnemar_exact_log10(b: int, c: int) -> float:
    """log10 of the exact two-sided McNemar p (binomial on discordant pairs)."""
    if b < 0 or c < 0 or int(b) != b or int(c) != c:
        raise ValueError("Discordant counts must be nonnegative integers")
    n = b + c
    if n == 0:
        return 0.0
    # scipy binom.logcdf underflows for the strongest comparisons.
    lc = float(logsumexp(binom.logpmf(np.arange(min(b, c) + 1), n, 0.5))) + math.log(2.0)
    return min(0.0, lc / math.log(10))


def holm_log10(log10_ps):
    """Holm step-down adjusted p values, in log10, preserving input order."""
    m = len(log10_ps)
    order = sorted(range(m), key=lambda i: log10_ps[i])
    out = [0.0] * m
    running = -math.inf
    for rank, i in enumerate(order):
        v = min(0.0, math.log10(m - rank) + log10_ps[i])
        running = max(running, v)
        out[i] = running
    return out


def quantile_from_hist(values, counts, q: float):
    """Smallest value whose empirical CDF is >= q (lower quantile; median for q = 0.5)."""
    v = np.asarray(values, float)
    c = np.asarray(counts, float)
    o = np.argsort(v)
    v, c = v[o], c[o]
    cdf = np.cumsum(c) / c.sum()
    return float(v[np.searchsorted(cdf, q - 1e-12)])


# ----------------------------------------------------------------------------- io helpers
def _rows(path: Path):
    with open(path, newline="") as f:
        return [dict(r, _row=i) for i, r in enumerate(csv.DictReader(f), 2)]


def _source(path, row):
    """CSV physical line (header is line 1), or unambiguous JSON row selector."""
    if "_row" in row:
        return f"{_rel(path)}:row {row['_row']}"
    keys = ("code", "n", "p", "arm", "method", "seed", "cap", "budget", "phase")
    return _rel(path) + " [" + ", ".join(f"{k}={row[k]}" for k in keys if k in row) + "]"


def _json(path: Path):
    with open(path) as f:
        return json.load(f)


def _f(x):
    if x is None or x == "":
        return None
    return float(x)


def _i(x):
    if x is None or x == "":
        return None
    return int(float(x))


def _rel(path: Path) -> str:
    return str(Path(path).relative_to(ROOT))


def _metadata():
    """Load structured run metadata; BB identifiers/rounds from the data catalogue.

    The data README's code table is metadata, not a source of measured outcomes.
    BB member caps follow the equal-budget allocation, checked against the stored
    iteration histograms. F1 separately verified both caps against the archived
    configured BB manifest; the routine loader does not require ignored archives.
    """
    codes, sources = {}, {}
    design_path = DATA / "lp20/provenance/combined-run/design.json"
    design = _json(design_path)
    protocol = design["scientific_protocol"]
    single, relay = protocol["sgam_iteration_cap"], protocol["relay_iteration_cap"]
    catalogue = DATA / "README.md"
    line_no, bb_line = next((i, line) for i, line in enumerate(catalogue.read_text().splitlines(), 1)
                            if line.startswith("| `bb/`"))
    summary = _rows(DATA / "bb/summary.csv")
    for match in re.finditer(r"(BB\d+) \[\[(\d+),(\d+),(\d+)\]\] \((\d+) rounds\)", bb_line):
        name, n, k, d, rounds = match.groups()
        members = len({r["method"] for r in summary if int(r["n"]) == int(n) and re.fullmatch(r"M\d\d", r["method"])})
        codes[name] = Code(name, f"[[{n},{k},{d}]]", int(rounds), "bb", int(n), relay//members, members)
        sources[name] = (f"data/README.md:row {line_no} (code metadata); data/bb/summary.csv "
                         f"[n={n}, method=Mxx] (member count); {_rel(design_path)} "
                         "scientific_protocol.relay_iteration_cap / member count, floored (equal-budget cap allocation)")
    for i, r in enumerate(design["codes"]):
        name = {"lp20": "LP20", "kasai": "Kasai-96"}[r["id"]]
        members = protocol["ensemble_total_cap"] // protocol["ensemble_member_cap"]
        codes[name] = Code(name, f"[[{r['n']},{r['k']},<={r['distance_upper_bound']}]]", r["rounds"], r["id"], r["id"],
                           protocol["ensemble_member_cap"], members)
        sources[name] = f"{_rel(design_path)} codes[{i}], scientific_protocol"
    for name, folder, dk in (("Coset-128", "coset128", "reported_exact_distance"),
                              ("Mitten-540", "mitten", "author_reported_distance")):
        pp = DATA / folder / "provenance" / ("original2000/design.json" if folder == "coset128" else "design.json")
        dd = _json(pp)
        c, members = dd["code"], dd["ensemble"]["members"]
        assert len({m["cap"] for m in members}) == 1
        codes[name] = Code(name, f"[[{c['n']},{c['k']},{c[dk]}]]", c["rounds"], folder, c["id"], members[0]["cap"], len(members))
        sources[name] = f"{_rel(pp)} code, ensemble.members[*].cap"
    return codes, sources, single, relay, f"{_rel(design_path)} scientific_protocol"


CODES, METADATA_SOURCES, SINGLE_CAP, RELAY5_CAP, BUDGET_SOURCE = _metadata()
BB_CODES = tuple(c for c in CODES if c.startswith("BB"))
TRANSFER_CODES = tuple(c for c in CODES if c not in BB_CODES)
BB_P = tuple(sorted({float(r["p"]) for r in _rows(DATA / "bb/accuracy.csv")}))

# ----------------------------------------------------------------------------- result cell
@dataclass
class Cell:
    """One (code, p, method, cohort) accuracy result."""
    code: str
    p: float
    method: str              # paper name
    shots: int
    failures: int
    invalid: int
    valid_logical: int
    nonfinite: int | None = None          # shots with a non-finite posterior
    mean_iterations: float | None = None  # per-path mean (ensemble: sum over members; do not quote)
    p99_iterations: float | None = None
    mean_depth: float | None = None       # latency to quote: ideal parallel depth (= mean_iterations for single paths)
    p99_depth: float | None = None
    origin: str = ""                      # e.g. new / reused_center / post_observation_pooled10000
    reused_centre: bool = False
    cohort: str = ""                      # which shots (BB: main / ensemble48k / timing)
    source: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.failures / self.shots

    @property
    def ci(self):
        return clopper_pearson(self.failures, self.shots)

    @property
    def rounds(self) -> int:
        return CODES[self.code].rounds

    @property
    def per_round(self) -> float:
        return float(per_round(self.rate, self.rounds))

    @property
    def per_round_ci(self):
        lo, hi = self.ci
        return float(per_round(lo, self.rounds)), float(per_round(hi, self.rounds))

    def as_dict(self):
        d = asdict(self)
        d.update(rate=self.rate, ci=self.ci, per_round=self.per_round, per_round_ci=self.per_round_ci)
        return d


# ============================================================================= BB codes
BB_N = {72: "BB72", 144: "BB144"}


def _bb_cell(r, src, cohort):
    m = KEY_METHOD[r["method"]]
    single = m != "TEMPO ensemble"
    c = Cell(
        code=BB_N[int(r["n"])], p=pkey(r["p"]), method=m,
        shots=int(r["shots"]), failures=int(r["strict"]), invalid=int(r["invalid"]),
        valid_logical=int(r["valid_logical"]), nonfinite=_i(r["numeric_nonfinite_shots"]),
        mean_iterations=_f(r["mean_iterations"]), p99_iterations=_f(r["p99_iterations"]),
        mean_depth=_f(r["mean_ideal_parallel_iterations"]), p99_depth=_f(r["p99_ideal_parallel_iterations"]),
        origin=r["phase"], cohort=cohort, source=_source(src, r),
        extra=dict(replicates=r["replicates"], decoder_seconds_scope=r["decoder_seconds_scope"],
                   unknown_iteration_shots=_i(r["unknown_iteration_shots"]),
                   numeric_nonfinite_valid_shots=_i(r["numeric_nonfinite_valid_shots"]),
                   numeric_nonfinite_invalid_shots=_i(r["numeric_nonfinite_invalid_shots"]),
                   numeric_failures=_i(r["numeric_failures"])),
    )
    if single and c.mean_depth is not None:
        assert abs(c.mean_depth - c.mean_iterations) < 1e-9
    return c


def _bb_cohort(p, key, shots, replicates):
    """Which shot cohort a BB accuracy row belongs to (brief 3.2; relay1 README)."""
    if pkey(p) == 0.004 and key in ("Relay", "SGAM-ensemble", "Relay1"):
        return f"centre ensemble cohort ({shots} shots, {replicates} seeds)"
    if pkey(p) == 0.004:
        return f"centre single-path cohort ({shots} shots)"
    return "side-point shared cohort"


def bb_accuracy():
    """{(code, p, method): Cell} for BB72/BB144 accuracy rows, Relay-BP-1 included."""
    out = {}
    for path in (DATA / "bb/accuracy.csv", DATA / "bb/relay1-accuracy.csv"):
        for r in _rows(path):
            assert r["phase"] == "accuracy"
            c = _bb_cell(r, path, _bb_cohort(r["p"], r["method"], r["shots"], r["replicates"]))
            assert (c.code, c.p, c.method) not in out, f"Duplicate BB cell: {c.source}"
            out[(c.code, c.p, c.method)] = c
    return out


def bb_members():
    """{(code, p, 'M01'..): Cell} ensemble members (accuracy phase) from bb/summary.csv."""
    out = {}
    path = DATA / "bb/summary.csv"
    for r in _rows(path):
        if r["phase"] != "accuracy" or not re.fullmatch(r"M\d\d", r["method"]):
            continue
        c = Cell(code=BB_N[int(r["n"])], p=pkey(r["p"]), method=r["method"], shots=int(r["shots"]),
                 failures=int(r["strict"]), invalid=int(r["invalid"]), valid_logical=int(r["valid_logical"]),
                 nonfinite=_i(r["numeric_nonfinite_shots"]), mean_iterations=_f(r["mean_iterations"]),
                 p99_iterations=_f(r["p99_iterations"]), mean_depth=_f(r["mean_iterations"]),
                 p99_depth=_f(r["p99_iterations"]), cohort="accuracy member",
                 origin="accuracy member", source=_source(path, r))
        out[(c.code, c.p, c.method)] = c
    return out


def bb_paired():
    """Pre-declared paired tests at p = 0.4% (data/bb/paired.csv): one Holm family of 10."""
    path = DATA / "bb/paired.csv"
    out = []
    for r in _rows(path):
        out.append(dict(
            family="bb-main-10", code=BB_N[int(r["n"])], p=pkey(r["p"]),
            method=KEY_METHOD[r["method"]], reference=KEY_METHOD[r["reference"]], shots=int(r["shots"]),
            method_errors=int(r["method_errors"]), reference_errors=int(r["reference_errors"]),
            method_only=int(r["method_only_error"]), reference_only=int(r["reference_only_error"]),
            both=int(r["both_error"]), neither=int(r["neither_error"]),
            relative_reduction=float(r["relative_reduction_percent"]) / 100,
            log10_p=float(r["mcnemar_log10_p"]), log10_holm=float(r["holm_log10_p"]),
            holm_reject=r["holm_reject_005"] == "True", family_size=int(r["holm_family_size"]),
            source=_source(path, r)))
    return out


def relay1_paired():
    """Relay-BP-1 vs Relay-BP-5 and vs TEMPO ensemble (data/bb/relay1-paired.csv): one Holm family of 20.

    Shots are the ensemble/Relay-BP-5 cohorts (centre: 48,000 = 3 x 16,000)."""
    path = DATA / "bb/relay1-paired.csv"
    out = []
    for r in _rows(path):
        p = float(r["mcnemar_exact_two_sided_p"])
        out.append(dict(
            family="bb-relay1-20", code=BB_N[int(r["n"])], p=pkey(r["p"]),
            method=KEY_METHOD[r["method"]], reference=KEY_METHOD[r["reference"]], shots=int(r["shots"]),
            method_errors=int(r["method_errors"]), reference_errors=int(r["reference_errors"]),
            method_only=int(r["method_only_error"]), reference_only=int(r["reference_only_error"]),
            both=int(r["both_error"]), neither=int(r["neither_error"]),
            relative_reduction=1 - int(r["method_errors"]) / int(r["reference_errors"]),
            log10_p=math.log10(p) if p > 0 else -math.inf,
            log10_holm=math.log10(float(r["holm_adjusted_p"])), holm_reject=r["holm_reject_005"] == "True",
            family_size=int(r["holm_family_size"]), source=_source(path, r)))
    return out


def relay1_vs_tempo_paired():
    """TEMPO-BP vs Relay-BP-1, post-hoc, one Holm family of 10 (8 side points on the
    same accuracy cohort + 2 matched centre timing subsets of 10,000 / 5,000 inputs)."""
    path = DATA / "bb/relay1-vs-tempo-paired.csv"
    out = []
    for r in _rows(path):
        p = float(r["mcnemar_exact_two_sided_p"])
        out.append(dict(
            family="bb-tempo-vs-relay1-10", code=BB_N[int(r["n"])], p=pkey(r["p"]),
            method="TEMPO-BP", reference="Relay-BP-1", scope=r["comparison_scope"], cell_id=r["cell_id"],
            shots=int(r["shots"]), method_errors=int(r["method_errors"]), reference_errors=int(r["reference_errors"]),
            method_only=int(r["method_only_error"]), reference_only=int(r["reference_only_error"]),
            both=int(r["both_error"]), neither=int(r["neither_error"]),
            relative_reduction=1 - int(r["method_errors"]) / int(r["reference_errors"]),
            log10_p=math.log10(p), log10_holm=math.log10(float(r["holm_adjusted_p"])),
            holm_reject=r["holm_reject_005"] == "True", family_size=int(r["holm_family_size"]),
            source=_source(path, r)))
    return out


def relay1_vs_tempo_accuracy():
    """{(code, p): row} of data/bb/relay1-vs-tempo-accuracy.csv (each method's own sample count)."""
    path = DATA / "bb/relay1-vs-tempo-accuracy.csv"
    return {(BB_N[int(r["n"])], pkey(r["p"])): r for r in _rows(path)}


def bb_seeds():
    """{(code, method, seed): Cell} for the p = 0.4% ensemble-cohort seeds (Relay-BP-5, ensemble, Relay-BP-1)."""
    out = {}
    for path in (DATA / "bb/seed-results.csv", DATA / "bb/relay1-seed-results.csv"):
        for r in _rows(path):
            c = _bb_cell(r, path, r["cell_id"])
            out[(c.code, c.method, int(r["seed"]))] = c
    return out


def bb_convergence():
    """{(code, method, seed): [(budget, unconverged, strict_at_budget|None, shots)]} at p = 0.4%.

    Single-path rows: main centre cohort.  Relay-BP-1 rows: first-valid convergence on the
    48k ensemble cohort, strict columns unsupported (None)."""
    out = defaultdict(list)
    for path in (DATA / "bb/convergence.csv", DATA / "bb/relay1-convergence.csv"):
        for r in _rows(path):
            out[(BB_N[int(r["n"])], KEY_METHOD[r["method"]], int(r["seed"]))].append(
                (int(r["budget"]), int(r["unconverged"]), _i(r["strict_failures_at_budget"]), int(r["shots"])))
    return {k: sorted(v) for k, v in out.items()}


def bb_iteration_hist():
    """{(code, method, quantity): (values, counts, shots)} at p = 0.4% (data/bb/iterations-p004.csv).

    quantity = 'iterations' (single paths; ensemble: member sum) or 'ideal_parallel_iterations' (ensemble depth)."""
    acc = defaultdict(lambda: [[], [], None])
    for r in _rows(DATA / "bb/iterations-p004.csv"):
        k = (BB_N[int(r["n"])], KEY_METHOD[r["method"]], r["quantity"])
        acc[k][0].append(float(r["iterations"]))
        acc[k][1].append(int(r["count"]))
        acc[k][2] = int(r["shots"])
    return {k: (np.array(v[0]), np.array(v[1]), v[2]) for k, v in acc.items()}


def bb_latency_quantiles(code, method, q=0.5):
    """Quantile of iterations (single path) or ideal depth (ensemble) at p = 0.4%. Only p = 0.4% is available."""
    h = bb_iteration_hist()
    quantity = "ideal_parallel_iterations" if method == "TEMPO ensemble" else "iterations"
    v, c, _ = h[(code, method, quantity)]
    return quantile_from_hist(v, c, q)


# ----------------------------------------------------------------------------- timing
@dataclass
class Timing:
    code: str
    p: float
    method: str
    shots: int
    mean_seconds: float
    median_seconds: float | None
    p99_or_p95_seconds: float | None
    mean_iterations: float | None   # iterations on the *timing* inputs when available
    scope: str
    source: str
    is_latency: bool                # False for ensemble (sum of serial member APIs)
    note: str = ""


def bb_timing():
    """Isolated single-worker timing at p = 0.4% (bb/timing.csv + bb/relay1-timing.csv)."""
    out = {}
    for path in (DATA / "bb/timing.csv", DATA / "bb/relay1-timing.csv"):
        for r in _rows(path):
            assert r["phase"] == "timing"
            m = KEY_METHOD[r["method"]]
            out[(BB_N[int(r["n"])], m)] = Timing(
                code=BB_N[int(r["n"])], p=pkey(r["p"]), method=m, shots=int(r["shots"]),
                mean_seconds=float(r["mean_decoder_seconds"]), median_seconds=None,
                p99_or_p95_seconds=float(r["p99_decoder_seconds"]),
                mean_iterations=_f(r["mean_iterations"]), scope=r["decoder_seconds_scope"], source=_source(path, r),
                is_latency=m != "TEMPO ensemble",
                note=("Relay-BP-1: separate later single-worker session on the same fixed inputs"
                      if m == "Relay-BP-1" else ""))
    return out


def bb_timing_cells():
    """{(code, method): Cell} accuracy counts on the fixed timing inputs (10,000 BB72 / 5,000 BB144)."""
    out = {}
    for path in (DATA / "bb/timing.csv", DATA / "bb/relay1-timing.csv"):
        for r in _rows(path):
            c = _bb_cell(r, path, "timing subset")
            out[(c.code, c.method)] = c
    return out


def transfer_timing(code):
    """{method: Timing} isolated single-worker timing at the transfer centre point.

    LP20 / Kasai-96: summary.csv rows with time_scope == single_worker_timing, seed == pooled
    (seconds from the first 50 inputs per seed = 100 inputs; the row's mean_iterations is the
    2,000-shot accuracy mean, not the timing-subset mean).  Mitten-540: timing.csv pooled rows.
    Coset-128: timing.csv pooled rows (single CPU, original 2,000-shot run, 100 reused inputs)."""
    c = CODES[code]
    out = {}
    if code in ("LP20", "Kasai-96", "Mitten-540"):
        path = DATA / c.folder / "summary.csv"
        for r in _rows(path):
            if r["time_scope"] == "single_worker_timing" and r["seed"] == "pooled":
                m = KEY_METHOD[r["arm"]]
                out[m] = Timing(code, pkey(r["p"]), m, int(r["timing_shots"]), float(r["mean_api_seconds"]),
                                _f(r["median_api_seconds"]), _f(r["p95_api_seconds"]), None,
                                "single_worker_timing" + (" (sum of 15 serial member APIs)" if m == "TEMPO ensemble" else ""),
                                _source(path, r), m != "TEMPO ensemble", "P95 column is descriptive p95")
    if code in ("Mitten-540", "Coset-128"):
        path = DATA / c.folder / "timing.csv"
        tt = {}
        for r in _rows(path):
            if r["seed"] != "pooled":
                continue
            assert r["timing_workers"] == "1" and r["cpu_affinity_count"] == "1"
            m = KEY_METHOD[r["method"]]
            tt[m] = Timing(code, pkey(r["p"]), m, int(r["timing_shots"]), float(r["mean_api_seconds"]),
                           float(r["median_api_seconds"]), float(r["descriptive_p95_api_seconds"]), None,
                           r["timing_scope"], _source(path, r), m != "TEMPO ensemble", r["origin"])
        if code == "Mitten-540":   # cross-check with summary.csv, then prefer timing.csv
            for m, t in tt.items():
                assert abs(out[m].mean_seconds - t.mean_seconds) < 1e-12, (m, out[m].mean_seconds, t.mean_seconds)
        out.update(tt)
    return out


def timing(code):
    """{method: Timing} for any code (isolated single-worker timing only)."""
    if code in BB_CODES:
        return {m: t for (c, m), t in bb_timing().items() if c == code}
    return transfer_timing(code)


# ============================================================================= transfer codes
def _transfer_depth_rows(code):
    """Pooled summary rows carrying mean_iterations / mean_ideal_depth for each transfer point."""
    c = CODES[code]
    if code == "Coset-128":
        path = DATA / "coset128/pooled10000-summary.json"
        rows = [r for r in _json(path)["rows"] if r["seed"] == "pooled"]
    else:
        path = DATA / c.folder / "summary.csv"
        rows = [r for r in _rows(path) if r["seed"] == "pooled"]
    out = {}
    for r in rows:
        if r["arm"] in ("BP", "SGAM", "Relay", "SGAM-ensemble"):
            out[(pkey(r["p"]), KEY_METHOD[r["arm"]])] = (r, path)
    return out


def transfer_accuracy(code):
    """{(p, method): Cell} for a transfer code (BP, TEMPO-BP, TEMPO ensemble, Relay-BP-5).

    Failures/N/invalid/valid_logical from accuracy-rates.csv; mean iterations and mean ideal
    depth from the pooled summary rows (Coset-128: pooled10000-summary.json).  No P99 or
    median iteration counts exist in data/ for the transfer codes."""
    c = CODES[code]
    path = DATA / c.folder / "accuracy-rates.csv"
    depth = _transfer_depth_rows(code)
    out = {}
    for r in _rows(path):
        m = KEY_METHOD[r["method"]]
        p = pkey(r["p"])
        s, spath = depth[(p, m)]
        cell = Cell(
            code=code, p=p, method=m, shots=int(r["N"]), failures=int(r["failures"]),
            invalid=int(r["invalid"]), valid_logical=int(r["valid_logical"]), nonfinite=int(r["numeric_nonfinite"]),
            mean_iterations=float(s["mean_iterations"]), mean_depth=float(s["mean_ideal_depth"]),
            origin=r["origin"], reused_centre=r["origin"] == "reused_center",
            cohort=r["origin"], source=f"{_source(path, r)} + {_source(spath, s)}",
            extra=dict(summary_shots=int(s["shots"]), summary_failures=int(s["strict_failures"]),
                       summary_invalid=int(s["invalid"]), summary_valid_logical=int(s["valid_logical"]),
                       observable_mismatch=_i(r.get("observable_mismatch", s.get("observable_mismatch")))))
        assert (p, m) not in out, f"Duplicate transfer cell: {cell.source}"
        out[(p, m)] = cell
    return out


def transfer_points(code):
    return sorted({p for p, _ in transfer_accuracy(code)})


def reused_centres():
    """{code: p} of transfer centre points reused from earlier runs (outside the Holm families)."""
    out = {}
    for code in TRANSFER_CODES:
        for (p, m), c in transfer_accuracy(code).items():
            if c.reused_centre:
                out[code] = p
    return out


def transfer_paired():
    """All pooled paired tests of the transfer codes with their Holm family.

    Families: LP20 + Kasai-96 new points (12), Coset-128 new 8,000 shots (9), Mitten-540 (9).
    LP20/Kasai reused centres carry raw exact p only (family=None).  Underflowed p values are
    kept in log10 (Coset-128 BP comparisons)."""
    out = []
    specs = (
        ("LP20", DATA / "lp20/paired-pooled.csv", "holm_p_12", "lp20+kasai-12"),
        ("Kasai-96", DATA / "kasai/paired-pooled.csv", "holm_p_12", "lp20+kasai-12"),
        ("Mitten-540", DATA / "mitten/paired-pooled.csv", "holm_p_9", "mitten-9"),
        ("Coset-128", DATA / "coset128/new8000-paired-pooled.csv", "holm_p_9", "coset128-new8000-9"),
    )
    for code, path, hcol, fam in specs:
        for r in _rows(path):
            if "log10_exact_mcnemar_p_two_sided" in r:
                l10 = float(r["log10_exact_mcnemar_p_two_sided"])
                lh = float(r["log10_holm_p_9"])
                rej = r["holm_reject_0_05"] == "True"
                family = fam
                origin = "new8000"
            else:
                pr = float(r["exact_mcnemar_p_two_sided"])
                l10 = math.log10(pr)
                family = fam if r[hcol] != "" else None
                lh = math.log10(float(r[hcol])) if family else None
                rej = (lh < math.log10(0.05)) if family else None
                origin = r["origin"]
            out.append(dict(
                family=family, code=code, p=pkey(r["p"]), method=KEY_METHOD[r["candidate"]],
                reference=KEY_METHOD[r["baseline"]], shots=int(r["shots"]), origin=origin,
                method_errors=int(r["candidate_failures"]), reference_errors=int(r["baseline_failures"]),
                method_only=int(r["candidate_only_failure"]), reference_only=int(r["baseline_only_failure"]),
                both=int(r["both_failure"]), neither=int(r["neither_failure"]),
                relative_reduction=float(r["relative_failure_reduction"]),
                log10_p=l10, log10_holm=lh, holm_reject=rej, source=_source(path, r)))
    return out


def transfer_seeds(code):
    """Per-seed Cells (descriptive, no Holm claims).

    LP20/Kasai: summary.csv per-seed rows.  Mitten: seed-results.csv.
    Coset-128: component-seed-results.csv (4 components per point: 2 original + 2 new seeds)."""
    c = CODES[code]
    out = []
    if code == "Coset-128":
        path = DATA / "coset128/component-seed-results.csv"
        for r in _rows(path):
            out.append(Cell(code, pkey(r["p"]), KEY_METHOD[r["method"]], int(r["N"]), int(r["failures"]),
                            int(r["invalid"]), int(r["valid_logical"]), int(r["numeric_nonfinite"]),
                            origin=r["origin"], cohort=f"data_seed {r['data_seed']}", source=_source(path, r)))
        return out
    path = DATA / c.folder / ("seed-results.csv" if code == "Mitten-540" else "summary.csv")
    for r in _rows(path):
        if r["seed"] == "pooled" or r["arm"] not in ("BP", "SGAM", "Relay", "SGAM-ensemble"):
            continue
        out.append(Cell(code, pkey(r["p"]), KEY_METHOD[r["arm"]], int(r["shots"]), int(r["strict_failures"]),
                        int(r["invalid"]), int(r["valid_logical"]), int(r["numeric_nonfinite"]),
                        mean_iterations=float(r["mean_iterations"]), mean_depth=float(r["mean_ideal_depth"]),
                        origin=r["stage"], cohort=f"seed {r['seed']}", source=_source(path, r)))
    return out


def transfer_convergence(code):
    """{(p, method): [(cap, strict_failures, shots)]} pooled over seeds (TEMPO-BP and BP only)."""
    c = CODES[code]
    if code == "Coset-128":
        rows = [r for r in _json(DATA / "coset128/pooled10000-convergence.json") if r["seed"] == "pooled"]
    else:
        rows = _json(DATA / c.folder / "convergence.json")
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        k = (pkey(r["p"]), KEY_METHOD[r["arm"]])
        acc[k][int(r["cap"])][0] += int(r["strict_failures"])
        acc[k][int(r["cap"])][1] += int(r["shots"])
    return {k: sorted((cap, v[0], v[1]) for cap, v in d.items()) for k, d in acc.items()}


def coset_stages():
    """{stage: {(p, method): (failures, N, invalid, valid_logical)}} for original2000 / new8000 / pooled10000."""
    out = {}
    for stage, fn in (("original2000", "original2000-accuracy-rates.csv"), ("new8000", "new8000-accuracy-rates.csv"),
                      ("pooled10000", "accuracy-rates.csv")):
        out[stage] = {(pkey(r["p"]), KEY_METHOD[r["method"]]): (int(r["failures"]), int(r["N"]), int(r["invalid"]),
                                                               int(r["valid_logical"]))
                      for r in _rows(DATA / "coset128" / fn)}
    return out


# ============================================================================= self-test
class Check:
    def __init__(self):
        self.n = 0
        self.warnings = []

    def ok(self, cond, msg):
        self.n += 1
        if not cond:
            raise AssertionError(msg)

    def warn(self, msg):
        self.warnings.append(msg)


def _check_pair_row(ck, r, tag):
    ck.ok(r["method_only"] + r["both"] == r["method_errors"], f"{tag}: method marginal")
    ck.ok(r["reference_only"] + r["both"] == r["reference_errors"], f"{tag}: reference marginal")
    ck.ok(r["method_only"] + r["reference_only"] + r["both"] + r["neither"] == r["shots"], f"{tag}: 2x2 sums to shots")
    l10 = mcnemar_exact_log10(r["method_only"], r["reference_only"])
    ck.ok(math.isfinite(l10) and math.isfinite(r["log10_p"]), f"{tag}: finite exact log p")
    ck.ok(abs(l10 - r["log10_p"]) <= max(1e-6, 1e-6 * abs(l10)), f"{tag}: exact McNemar recompute {l10} vs {r['log10_p']}")


def _check_family(ck, rows, tag, size):
    ck.ok(len(rows) == size, f"{tag}: family size {len(rows)} != {size}")
    adj = holm_log10([r["log10_p"] for r in rows])
    for r, a in zip(rows, adj):
        ck.ok(math.isfinite(a) and math.isfinite(r["log10_holm"]), f"{tag}: finite Holm log p")
        ck.ok(abs(a - r["log10_holm"]) <= max(1e-6, 1e-6 * abs(a)), f"{tag}: Holm recompute {a} vs {r['log10_holm']} ({r})")
        ck.ok((a < math.log10(0.05)) == r["holm_reject"], f"{tag}: Holm decision")


def _crosscheck_tables(ck, acc):
    """Cross-file redundancy and statistical checks beyond individual row identities."""
    count_cols = ("shots", "strict", "invalid", "valid_logical", "numeric_nonfinite_shots",
                  "numeric_nonfinite_valid_shots", "numeric_nonfinite_invalid_shots", "numeric_failures")
    def key(r):
        return r["phase"], int(r["n"]), pkey(r["p"]), r["method"]
    summaries = {}
    for file in ("summary.csv", "relay1-summary.csv"):
        for r in _rows(DATA / "bb" / file):
            ck.ok(key(r) not in summaries, f"duplicate pooled summary {key(r)}")
            summaries[key(r)] = r
    for file in ("accuracy.csv", "timing.csv", "relay1-accuracy.csv", "relay1-timing.csv", "numeric.csv"):
        for r in _rows(DATA / "bb" / file):
            s = summaries[key(r)]
            ck.ok(tuple(_i(r[k]) for k in count_cols) == tuple(_i(s[k]) for k in count_cols), f"{file}: counts vs summary {key(r)}")
            ck.ok(int(r["numeric_nonfinite_shots"]) == int(r["numeric_nonfinite_valid_shots"]) + int(r["numeric_nonfinite_invalid_shots"]), f"{file}: nonfinite split")
            ck.ok(int(r["numeric_nonfinite_valid_shots"]) == int(r["numeric_nonfinite_valid_correct_shots"]) + int(r["numeric_nonfinite_valid_logical_errors"]), f"{file}: valid nonfinite split")
            ck.ok(abs(float(r["strict_rate"]) - int(r["strict"])/int(r["shots"])) < 1e-14, f"{file}: stored rate")
            for field in ("mean_iterations", "mean_ideal_parallel_iterations", "p99_iterations", "p99_ideal_parallel_iterations"):
                ck.ok(_f(r[field]) == _f(s[field]), f"{file}: {field} vs summary")
    for c in list(acc.values()) + [c for code in TRANSFER_CODES for c in transfer_accuracy(code).values()]:
        lo, hi = c.ci
        ck.ok(0 <= lo <= c.rate <= hi <= 1, f"CP containment {c.source}")
        if c.failures:
            ck.ok(abs(binom.sf(c.failures-1,c.shots,lo)-.025) < 1e-9, f"CP lower tail {c.source}")
        if c.failures < c.shots:
            ck.ok(abs(binom.cdf(c.failures,c.shots,hi)-.025) < 1e-9, f"CP upper tail {c.source}")
        ck.ok(abs(-math.expm1(c.rounds * math.log1p(-c.per_round))-c.rate) < 1e-12, f"round-rate inversion {c.source}")
    for k,n in ((0,2000),(2000,2000),(1,500000)):
        lo,hi=clopper_pearson(k,n)
        ck.ok(0 <= lo <= k/n <= hi <= 1, "CP boundary cases")
    ck.ok(float(per_round(1e-20,12)) > 0, "per-round stable at tiny probability")
    ck.ok(math.isfinite(mcnemar_exact_log10(0,10000)), "McNemar finite far below double probability range")
    for code in TRANSFER_CODES:
        folder = DATA / CODES[code].folder
        if code != "Coset-128":
            js = {(pkey(r["p"]), r["arm"], str(r["seed"])):r for r in _json(folder / "summary.json")["rows"]}
            for r in _rows(folder / "summary.csv"):
                s=js[(pkey(r["p"]),r["arm"],r["seed"])]
                ck.ok(tuple(_i(r[k]) for k in ("shots","strict_failures","invalid","valid_logical")) == tuple(int(s[k]) for k in ("shots","strict_failures","invalid","valid_logical")), f"{code} summary CSV/JSON counts")
        # Per-seed paired 2x2 cells must sum to the independent pooled pair table.
        pp=folder / ("pooled10000-paired.json" if code == "Coset-128" else "paired.json")
        raw=_json(pp)
        for r in raw:
            counts=[int(r[k]) for k in ("candidate_only_failure","baseline_only_failure","both_failure","neither_failure")]
            ck.ok(sum(counts)==int(r["shots"]), f"{pp}: 2x2 counts")
            if str(r["seed"]) == "pooled":
                rs=[s for s in raw if pkey(s["p"])==pkey(r["p"]) and s["candidate"]==r["candidate"] and s["baseline"]==r["baseline"] and str(s["seed"])!="pooled"]
                ck.ok(tuple(sum(int(s[k]) for s in rs) for k in ("shots","candidate_only_failure","baseline_only_failure","both_failure","neither_failure")) == tuple(int(r[k]) for k in ("shots","candidate_only_failure","baseline_only_failure","both_failure","neither_failure")), f"{pp}: per-seed paired sum")
                a=transfer_accuracy(code)
                candidate=a[(pkey(r["p"]),KEY_METHOD[r["candidate"]])]
                baseline=a[(pkey(r["p"]),KEY_METHOD[r["baseline"]])]
                ck.ok((counts[0]+counts[2],counts[1]+counts[2],int(r["shots"])) == (candidate.failures,baseline.failures,candidate.shots), f"{pp}: pooled marginals vs accuracy")
        if code in ("Coset-128", "Mitten-540"):
            rr=_rows(folder / "timing.csv")
            for t in transfer_timing(code).values():
                parts=[r for r in rr if KEY_METHOD[r["method"]]==t.method and r["seed"]!="pooled"]
                n=sum(int(r["timing_shots"]) for r in parts)
                mean=sum(int(r["timing_shots"])*float(r["mean_api_seconds"]) for r in parts)/n
                ck.ok(n==t.shots and math.isclose(mean,t.mean_seconds,rel_tol=1e-12), f"{code}: weighted timing mean")
    # Independent Coset extension / pooled seed tables reproduce the appropriate counts.
    stages=coset_stages()
    for filename,stage in (("new8000-seed-results.csv","new8000"),("pooled10000-seed-results.csv","pooled10000")):
        totals=defaultdict(lambda:np.zeros(4,dtype=int))
        for r in _rows(DATA / "coset128" / filename):
            totals[(pkey(r["p"]),KEY_METHOD[r["method"]])] += [int(r[k]) for k in ("failures","N","invalid","valid_logical")]
        for k,v in totals.items():
            ck.ok(tuple(v)==stages[stage][k], f"{filename}: seed sum vs independent accuracy")
    csv_conv=_rows(DATA / "coset128/convergence.csv")
    js_conv=_json(DATA / "coset128/pooled10000-convergence.json")
    ck.ok(len(csv_conv)==len(js_conv), "Coset convergence CSV/JSON coverage")
    j={(pkey(r["p"]),r["arm"],str(r["seed"]),int(r["cap"])):r for r in js_conv}
    for r in csv_conv:
        s=j[(pkey(r["p"]),r["arm"],r["seed"],int(r["cap"]))]
        ck.ok((int(r["shots"]),int(r["strict_failures"]))==(s["shots"],s["strict_failures"]), "Coset convergence CSV/JSON counts")


def self_test(verbose=True):
    ck = Check()
    acc = bb_accuracy()

    # --- BB accuracy: decomposition, coverage
    for k, c in acc.items():
        ck.ok(c.failures == c.invalid + c.valid_logical, f"BB {k}: failures != invalid + valid_logical")
    for code in BB_CODES:
        for p in BB_P:
            for m in ("BP", "Mem-BP", "DMem-BP", "DMem-warm", "TEMPO-BP", "BP+OSD+CS-10", "Relay-BP-5",
                      "TEMPO ensemble", "Relay-BP-1"):
                ck.ok((code, pkey(p), m) in acc, f"missing BB cell {code} {p} {m}")
            # Relay-BP-5 and ensemble share shots; Relay-BP-1 has the same shots as them at every point
            n5 = acc[(code, pkey(p), "Relay-BP-5")].shots
            ck.ok(acc[(code, pkey(p), "TEMPO ensemble")].shots == n5, f"{code} {p}: ensemble/Relay5 shots")
            ck.ok(acc[(code, pkey(p), "Relay-BP-1")].shots == n5, f"{code} {p}: Relay1/Relay5 shots")
            if pkey(p) != 0.004:
                ck.ok(acc[(code, pkey(p), "TEMPO-BP")].shots == n5, f"{code} {p}: side points share one cohort")
    ck.ok(all(acc[(c, 0.004, "TEMPO-static")] for c in BB_CODES), "TEMPO-static p=0.4%")
    ck.ok(sum(1 for k in acc if k[2] == "TEMPO-static") == 2, "TEMPO-static only at p = 0.4%")

    # --- BB paired (main family) agrees with accuracy table
    pr = bb_paired()
    for r in pr:
        _check_pair_row(ck, r, f"bb-main {r['code']} {r['method']} vs {r['reference']}")
        ck.ok(acc[(r["code"], r["p"], r["method"])].failures == r["method_errors"], "paired vs accuracy (method)")
        ck.ok(acc[(r["code"], r["p"], r["reference"])].failures == r["reference_errors"], "paired vs accuracy (ref)")
        ck.ok(acc[(r["code"], r["p"], r["method"])].shots == r["shots"], "paired shots")
    _check_family(ck, pr, "bb-main", 10)

    r1 = relay1_paired()
    for r in r1:
        _check_pair_row(ck, r, f"relay1 {r['code']} {r['p']} vs {r['reference']}")
        ck.ok(acc[(r["code"], r["p"], "Relay-BP-1")].failures == r["method_errors"], "relay1 paired vs acc")
        ck.ok(acc[(r["code"], r["p"], r["reference"])].failures == r["reference_errors"], "relay1 ref vs acc")
    _check_family(ck, r1, "bb-relay1", 20)

    tv = relay1_vs_tempo_paired()
    tcell = bb_timing_cells()
    for r in tv:
        _check_pair_row(ck, r, f"tempo-vs-relay1 {r['cell_id']}")
        if r["scope"] == "fixed_matched_centre_timing_subset":
            ck.ok(tcell[(r["code"], "TEMPO-BP")].failures == r["method_errors"], "timing subset TEMPO count")
            ck.ok(tcell[(r["code"], "Relay-BP-1")].failures == r["reference_errors"], "timing subset Relay1 count")
            ck.ok(tcell[(r["code"], "TEMPO-BP")].shots == r["shots"] == tcell[(r["code"], "Relay-BP-1")].shots, "timing shots")
        else:
            ck.ok(acc[(r["code"], r["p"], "TEMPO-BP")].failures == r["method_errors"], "tempo vs relay1 acc")
            ck.ok(acc[(r["code"], r["p"], "Relay-BP-1")].failures == r["reference_errors"], "relay1 acc")
            ck.ok(acc[(r["code"], r["p"], "TEMPO-BP")].shots == r["shots"], "tempo-vs-relay1 shots")
    _check_family(ck, tv, "bb-tempo-vs-relay1", 10)
    for (code, p), r in relay1_vs_tempo_accuracy().items():
        t, q = acc[(code, p, "TEMPO-BP")], acc[(code, p, "Relay-BP-1")]
        ck.ok((t.shots, t.failures, t.invalid, t.valid_logical) ==
              (int(r["tempo_shots"]), int(r["tempo_failures"]), int(r["tempo_invalid"]), int(r["tempo_valid_logical"])),
              f"relay1-vs-tempo-accuracy TEMPO {code} {p}")
        ck.ok((q.shots, q.failures) == (int(r["relay1_shots"]), int(r["relay1_failures"])), f"relay1-vs-tempo Relay1 {code} {p}")
        ck.ok((r["paired_main_accuracy"] == "True") == (p != 0.004), "paired flag only off at centre")

    # --- BB timing cells, timing comparison file
    for k, c in tcell.items():
        ck.ok(c.failures == c.invalid + c.valid_logical, f"timing cell {k}")
    for r in _rows(DATA / "bb/relay1-vs-tempo-timing.csv"):
        code = BB_N[int(r["n"])]
        bt = bb_timing()
        ck.ok(abs(bt[(code, "TEMPO-BP")].mean_seconds - float(r["tempo_mean_seconds"])) < 1e-15, "tempo timing copy")
        ck.ok(abs(bt[(code, "Relay-BP-1")].mean_seconds - float(r["relay1_mean_seconds"])) < 1e-15, "relay1 timing copy")
        ratio = bt[(code, "TEMPO-BP")].mean_seconds / bt[(code, "Relay-BP-1")].mean_seconds
        ck.ok(abs(ratio - float(r["tempo_seconds_over_relay1"])) < 1e-12, "timing ratio")

    # --- BB seeds sum to pooled centre cells
    seeds = bb_seeds()
    for code in BB_CODES:
        for m in ("Relay-BP-5", "TEMPO ensemble", "Relay-BP-1"):
            ss = [seeds[(code, m, s)] for s in (1, 2, 3)]
            a = acc[(code, 0.004, m)]
            ck.ok(sum(x.shots for x in ss) == a.shots, f"seed shots {code} {m}")
            ck.ok(sum(x.failures for x in ss) == a.failures, f"seed failures {code} {m}")
            ck.ok(sum(x.invalid for x in ss) == a.invalid, f"seed invalid {code} {m}")
            mean = sum(x.mean_depth * x.shots for x in ss) / a.shots
            ck.ok(abs(mean - a.mean_depth) < 1e-6, f"seed mean depth {code} {m}")

    # --- BB members: shots match the ensemble
    mem = bb_members()
    for (code, p, m), c in mem.items():
        ck.ok(c.shots == acc[(code, p, "TEMPO ensemble")].shots, f"member shots {code} {p} {m}")
        ck.ok(c.failures == c.invalid + c.valid_logical, f"member split {code} {p} {m}")
    for code in BB_CODES:
        for p in BB_P:
            ck.ok(sum(1 for k in mem if k[0] == code and k[1] == pkey(p)) == CODES[code].members, f"member count {code} {p}")

    # --- iteration histograms reproduce shots, means and P99 of the accuracy table
    hist = bb_iteration_hist()
    for (code, m, qn), (v, c, shots) in hist.items():
        a = acc[(code, 0.004, m)]
        ck.ok(c.sum() == shots == a.shots, f"hist shots {code} {m} {qn}")
        mean = float((v * c).sum() / c.sum())
        ref = a.mean_depth if qn == "ideal_parallel_iterations" else a.mean_iterations
        ck.ok(abs(mean - ref) < 1e-6, f"hist mean {code} {m} {qn}: {mean} vs {ref}")

        # Verify producer P99 without expanding histograms to shot arrays.
        rank = .99 * (shots - 1)
        cum = np.cumsum(c[np.argsort(v)])
        vals = np.sort(v)
        low = vals[np.searchsorted(cum, math.floor(rank), side="right")]
        high = vals[np.searchsorted(cum, math.ceil(rank), side="right")]
        q99 = low + (high - low) * (rank - math.floor(rank))
        ref99 = a.p99_depth if qn == "ideal_parallel_iterations" else a.p99_iterations
        ck.ok(abs(q99 - ref99) < 1e-6, f"hist P99 {code} {m} {qn}")

    # --- BB convergence: final budget equals the accuracy table
    conv = bb_convergence()
    for (code, m, seed), pts in conv.items():
        if m == "Relay-BP-1":
            s = seeds[(code, m, seed)]
            ck.ok(pts[-1][1] == s.invalid and pts[-1][3] == s.shots, f"relay1 convergence final unconverged {code} seed {seed}")
            ck.ok(all(v[2] is None and v[3] == s.shots for v in pts), "Relay1 cutoff scope and shots")
            ck.ok(all(x[1] >= y[1] for x,y in zip(pts,pts[1:])), "Relay1 first-valid monotonicity")
            continue
        a = acc[(code, 0.004, m)]
        b, unc, strict, n = pts[-1]
        ck.ok(n == a.shots and unc == a.invalid and strict == a.failures,
              f"convergence final {code} {m}: {pts[-1]} vs {a.invalid}/{a.failures}")
        ck.ok(all(x[1] >= y[1] for x, y in zip(pts, pts[1:])), f"convergence monotone {code} {m}")
    if (DATA / "bb/convergence.csv").read_bytes() == (DATA / "bb/convergence-p004.csv").read_bytes():
        ck.warn("data/bb/convergence.csv and convergence-p004.csv are byte-identical duplicates (p = 0.4% only).")

    # --- per-iteration time spread (brief 1.4: < 2x between message-passing decoders)
    for code in BB_CODES:
        t = bb_timing()
        per = {m: x.mean_seconds / x.mean_iterations for (c, m), x in t.items()
               if c == code and x.is_latency and x.mean_iterations}
        ck.ok(max(per.values()) / min(per.values()) < 2, f"per-iteration spread {code}")

    # --- transfer codes
    for code in TRANSFER_CODES:
        A = transfer_accuracy(code)
        ps = transfer_points(code)
        ck.ok(len(ps) == 3, f"{code}: three points")
        for (p, m), c in A.items():
            ck.ok(c.failures == c.invalid + c.valid_logical, f"{code} {p} {m}: split")
            ck.ok((c.shots, c.failures, c.invalid, c.valid_logical) ==
                  (c.extra["summary_shots"], c.extra["summary_failures"], c.extra["summary_invalid"],
                   c.extra["summary_valid_logical"]), f"{code} {p} {m}: accuracy-rates vs summary")
            ck.ok(c.nonfinite == 0, f"{code} {p} {m}: non-finite")
        for p in ps:
            ck.ok(len({A[(p, m)].shots for m in TRANSFER_METHODS}) == 1, f"{code} {p}: shots equal across methods")
        # seeds sum to pooled
        sd = defaultdict(lambda: [0, 0, 0, 0])
        for s in transfer_seeds(code):
            x = sd[(s.p, s.method)]
            x[0] += s.shots; x[1] += s.failures; x[2] += s.invalid; x[3] += s.valid_logical
        for (p, m), c in A.items():
            ck.ok(tuple(sd[(p, m)]) == (c.shots, c.failures, c.invalid, c.valid_logical), f"{code} {p} {m}: seeds vs pooled {sd[(p, m)]}")
        # convergence final cap equals accuracy
        for (p, m), pts in transfer_convergence(code).items():
            cap, f, n = pts[-1]
            ck.ok(cap == SINGLE_CAP and n == A[(p, m)].shots and f == A[(p, m)].failures,
                  f"{code} {p} {m}: convergence final {pts[-1]} vs {A[(p, m)].failures}")
    # Mitten seed-results.csv vs summary.csv per-seed rows
    srow = {(pkey(r["p"]), r["arm"], r["seed"]): r for r in _rows(DATA / "mitten/summary.csv")}
    for r in _rows(DATA / "mitten/seed-results.csv"):
        s = srow[(pkey(r["p"]), r["arm"], r["seed"])]
        ck.ok((r["shots"], r["strict_failures"], r["invalid"]) == (s["shots"], s["strict_failures"], s["invalid"]),
              "mitten seed-results vs summary")
    # Coset stages
    st = coset_stages()
    for k, pooled in st["pooled10000"].items():
        o, n = st["original2000"][k], st["new8000"][k]
        ck.ok(tuple(a + b for a, b in zip(o, n)) == pooled, f"coset stages {k}")
    # transfer paired rows vs accuracy (Coset vs new8000 stage)
    tp = transfer_paired()
    for r in tp:
        _check_pair_row(ck, r, f"transfer {r['code']} {r['p']} {r['method']} vs {r['reference']}")
        if r["code"] == "Coset-128":
            f, n = st["new8000"][(r["p"], r["method"])][:2]
            g = st["new8000"][(r["p"], r["reference"])][0]
        else:
            A = transfer_accuracy(r["code"])
            f, n, g = A[(r["p"], r["method"])].failures, A[(r["p"], r["method"])].shots, A[(r["p"], r["reference"])].failures
        ck.ok((f, n, g) == (r["method_errors"], r["shots"], r["reference_errors"]), f"transfer paired vs accuracy {r}")
    fams = defaultdict(list)
    for r in tp:
        if r["family"]:
            fams[r["family"]].append(r)
    _check_family(ck, fams["lp20+kasai-12"], "lp20+kasai", 12)
    _check_family(ck, fams["mitten-9"], "mitten", 9)
    _check_family(ck, fams["coset128-new8000-9"], "coset", 9)
    rc = reused_centres()
    ck.ok(set(rc) == {"LP20", "Kasai-96"}, f"reused centres {rc}")
    for r in tp:
        if r["code"] in rc and r["p"] == rc[r["code"]]:
            ck.ok(r["family"] is None, "reused centres outside Holm")
    # timing
    for code in TRANSFER_CODES:
        t = transfer_timing(code)
        ck.ok(set(t) == set(TRANSFER_METHODS), f"{code}: timing methods")
        ck.ok(all(x.shots == 100 for x in t.values()), f"{code}: 100 timing inputs")

    _crosscheck_tables(ck, acc)

    # --- known ambiguities recorded as warnings (not failures)
    ck.warn("BB accuracy and timing both say single decoder API; only the timing phase is isolated. File/phase selection is essential.")
    ck.warn("Coset-128 accuracy-rates.csv display_method uses 'SGAM'/'M15', not paper names (cosmetic).")
    ck.warn("LP20/Kasai centre summary rows mix scopes: mean_api_seconds is from 100 timing inputs, "
            "mean_iterations / mean_ideal_depth from the 2,000 accuracy shots.")
    ck.warn("LP20 BP+OSD+CS-10 cost evidence is in data/lp20/osd-cost/ (20 shots); these timings belong to the cost stage, not the accuracy runs.")
    ck.warn("Mitten centre p = 0.1125% was selected by a Relay-BP-5-only locator (data/mitten/provenance/centers.json).")
    if verbose:
        print(f"self-test: {ck.n} checks passed")
        for w in ck.warnings:
            print("  note:", w)
    return ck


# ============================================================================= numbers.md
def _ratio(a, b):
    return None if b == 0 else a / b


def build_numbers(path: Path = BUILD / "numbers.md"):
    """Generate the complete quote inventory, with source rows for every operand.

    Counts are exact integers; floating quantities use 12 significant digits.
    Derived intervals are two-sided 95% CP, never the source Wilson columns.
    """
    L = ["# TEMPO-BP manuscript numbers (generated)", "",
         "Generated by `manuscript/data/paperdata.py`; do not edit. Counts are exact; floating values use 12 significant digits. "
         "CSV row numbers include the header as row 1; JSON sources give row selectors. All experiments are X memory. "
         "Rates describe a failure of any logical observable over the full memory experiment. Per-round rate is "
         "1 − (1 − P)^(1/T), a reporting transformation rather than a measured independent-round hazard. "
         "All intervals here are two-sided exact 95% Clopper–Pearson (CP); source Wilson intervals are not reused. "
         "Depth means iterations for one path and the per-shot maximum over members for an ensemble. "
         "A ratio is descriptive unless its paired test is supplied. A zero-denominator ratio is shown as unavailable, not an estimated infinite gain. Non-significance does not establish equivalence.", ""]
    def w(x=""):
        L.append(x)
    def fmt(x):
        if x is None:
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.12g}"
        return str(x)
    def row(*items):
        w("| " + " | ".join(fmt(x).replace("|", "\\|") for x in items) + " |")
    def table(headers):
        row(*headers)
        row(*(["---"] * len(headers)))
    def src(*cells):
        return "; ".join(dict.fromkeys(c.source for c in cells))
    def interval(x):
        return "[" + ", ".join(fmt(v) for v in x) + "]"
    def accuracy_table(cells):
        table(["code", "p", "method", "N", "failures", "P", "CP95", "P/round", "CP95/round",
               "invalid", "wrong class", "nonfinite", "mean depth", "P99 depth", "cohort", "source rows"])
        for c in cells:
            row(c.code, c.p, c.method, c.shots, c.failures, c.rate, interval(c.ci), c.per_round,
                interval(c.per_round_ci), c.invalid, c.valid_logical, c.nonfinite,
                c.mean_depth, c.p99_depth, c.cohort, c.source)
        w()
    def pairs(rows):
        table(["code", "p", "method", "reference", "N", "method errors", "reference errors",
               "method only", "reference only", "both", "neither", "relative reduction",
               "log10 exact p", "family", "log10 Holm p", "reject .05", "scope", "source row"])
        for r in rows:
            row(r["code"], r["p"], r["method"], r["reference"], r["shots"], r["method_errors"],
                r["reference_errors"], r["method_only"], r["reference_only"], r["both"], r["neither"],
                r["relative_reduction"], r["log10_p"], r["family"], r["log10_holm"], r["holm_reject"],
                r.get("scope", r.get("origin", "matched accuracy")), r["source"])
        w()

    acc = bb_accuracy()
    w("## Code metadata and configured budgets")
    w()
    table(["code", "parameters", "rounds", "ensemble members", "per-member cap", "total ensemble cap", "source"])
    for c in CODES.values():
        row(c.name, c.params, c.rounds, c.members, c.member_cap, c.members*c.member_cap,
            METADATA_SOURCES[c.name])
    w(f"Single-path cap {SINGLE_CAP}; Relay-BP-5 cap {RELAY5_CAP}. Source: {BUDGET_SOURCE}. "
      "Relay-BP-1 has the Relay cap and stops at the first valid candidate; BP+OSD uses its separately configured BP cap.")
    w()
    w("## 1. Single-path accuracy and latency: BB72 and BB144")
    w()
    w("At the centre, Relay-BP-1 and TEMPO-BP have different accuracy cohorts. "
      "Their centre paired tests below use fixed matched timing subsets. Accuracy-phase wall time is never used as latency.")
    w()
    accuracy_table(c for c in acc.values() if c.method in SINGLE_PATH)
    w("### Single-path ratios and reductions at every noise point")
    w()
    table(["code", "p", "reference", "reference/TEMPO failure-rate ratio", "relative reduction", "reference/TEMPO invalid-rate ratio", "reference/TEMPO mean depth", "cohort caveat", "source rows"])
    for code in BB_CODES:
        for p in BB_P:
            t = acc[(code, p, "TEMPO-BP")]
            for m in SINGLE_PATH:
                if m == "TEMPO-BP" or (code, p, m) not in acc:
                    continue
                r = acc[(code, p, m)]
                row(code, p, m, r.rate/t.rate, 1-t.rate/r.rate,
                    _ratio(r.invalid/r.shots, t.invalid/t.shots),
                    r.mean_depth/t.mean_depth if r.mean_depth is not None else None,
                    "different centre cohorts" if r.shots != t.shots else "same cohort", src(r, t))
    w()
    w("### Main predeclared paired family, including ensemble comparisons")
    w()
    pairs(bb_paired())
    w("### TEMPO-BP versus Relay-BP-1: separate post-hoc family")
    w()
    pairs(relay1_vs_tempo_paired())
    tv = relay1_vs_tempo_paired()
    row_sources = "; ".join(r["source"] for r in tv)
    wins = sum(r["holm_reject"] and r["method_errors"] < r["reference_errors"] for r in tv)
    losses = sum(r["holm_reject"] and r["method_errors"] > r["reference_errors"] for r in tv)
    w(f"Holm-significant wins/losses/non-significant: {wins}/{losses}/{len(tv)-wins-losses} over {len(tv)} comparisons. Sources: {row_sources}.")
    w()

    w("## 2. Ensemble versus Relay-BP-5")
    w()
    accuracy_table(c for c in acc.values() if c.method in ("TEMPO ensemble", "Relay-BP-5"))
    table(["code", "p", "N", "ensemble/Relay failures", "relative reduction", "Relay/ensemble mean depth", "Relay/ensemble P99 depth", "source rows"])
    erows = []
    for code in BB_CODES:
        for p in BB_P:
            e, r = acc[(code, p, "TEMPO ensemble")], acc[(code, p, "Relay-BP-5")]
            erows.append((e, r))
            row(code, p, e.shots, f"{e.failures}/{r.failures}", 1-e.rate/r.rate,
                r.mean_depth/e.mean_depth, r.p99_depth/e.p99_depth, src(e, r))
    w()
    for name, count in (("fewer failures", sum(e.rate < r.rate for e, r in erows)),
                        ("equal failures", sum(e.rate == r.rate for e, r in erows)),
                        ("lower mean depth", sum(e.mean_depth < r.mean_depth for e, r in erows)),
                        ("lower P99 depth", sum(e.p99_depth < r.p99_depth for e, r in erows))):
        w(f"- {name}: {count}/{len(erows)}. Sources: " + "; ".join(src(e, r) for e, r in erows) + ".")
    w()
    w("### Centre medians, all available methods")
    w()
    table(["code", "method", "N", "median depth", "source rows"])
    hp = DATA / "bb/iterations-p004.csv"
    hr = _rows(hp)
    for (code, m, q), (v, c, n) in bb_iteration_hist().items():
        if q != ("ideal_parallel_iterations" if m == "TEMPO ensemble" else "iterations"):
            continue
        rr = [r for r in hr if BB_N[int(r["n"])] == code and KEY_METHOD[r["method"]] == m and r["quantity"] == q]
        row(code, m, n, quantile_from_hist(v, c, .5),
            f"{_rel(hp)} rows " + ",".join(str(r["_row"]) for r in rr))
    w()
    w("Median convention: smallest value whose empirical CDF reaches 0.5. Relay-BP-1 has no committed histogram. "
      "P99 is the producer's linear sample quantile; the self-test reconstructs it independently.")
    w()
    w("### Centre seed replication")
    w()
    accuracy_table(bb_seeds().values())
    w("### Individual ensemble members (all points; not prefix-ensemble results)")
    w()
    accuracy_table(bb_members().values())
    w("### Relay-BP-1 versus Relay-BP-5 and ensemble: predeclared supplementary family")
    w()
    pairs(relay1_paired())

    w("## 3. Transfer codes: all noise points and methods")
    w()
    w("Coset pooled accuracy uses the original plus extension shots; its confirmatory paired tests use only the extension. "
      "LP20/Kasai reused centres have no Holm family. Mitten has its own family. Transfer P99 depth is unavailable.")
    w()
    all_transfer = [c for code in TRANSFER_CODES for c in transfer_accuracy(code).values()]
    accuracy_table(all_transfer)
    table(["code", "p", "N", "method", "Relay/method failure ratio", "relative reduction", "Relay/method mean depth", "source rows"])
    for code in TRANSFER_CODES:
        a = transfer_accuracy(code)
        for p in transfer_points(code):
            r = a[(p, "Relay-BP-5")]
            for m in ("TEMPO-BP", "TEMPO ensemble"):
                t = a[(p, m)]
                row(code, p, t.shots, m, _ratio(r.failures, t.failures), 1-t.rate/r.rate,
                    r.mean_depth/t.mean_depth, src(r, t))
    w()
    table(["code", "method", "maximum Relay/method mean depth ratio", "p at maximum", "source rows"])
    for code in TRANSFER_CODES:
        a = transfer_accuracy(code)
        for m in ("TEMPO-BP", "TEMPO ensemble"):
            p = max(transfer_points(code), key=lambda p: a[(p,"Relay-BP-5")].mean_depth/a[(p,m)].mean_depth)
            r, t = a[(p,"Relay-BP-5")], a[(p,m)]
            row(code, m, r.mean_depth/t.mean_depth, p, src(r,t))
    w()
    unique = [c for c in all_transfer if c.method == "TEMPO-BP"]
    w(f"Total formal transfer inputs, counted once across methods: {sum(c.shots for c in unique)}. Sources: {src(*unique)}.")
    for m in ("TEMPO-BP", "TEMPO ensemble"):
        wins = sum(c.failures < transfer_accuracy(c.code)[(c.p,"Relay-BP-5")].failures for c in all_transfer if c.method == m)
        w(f"{m}: numerically fewer failures at {wins}/{len(unique)} points. Sources: {src(*all_transfer)}.")
    w()
    pairs(transfer_paired())
    w("### Transfer per-seed counts")
    w()
    accuracy_table(c for code in TRANSFER_CODES for c in transfer_seeds(code))
    w("### Coset original and extension accuracy (separate inference scopes)")
    w()
    table(["stage", "p", "method", "failures", "N", "invalid", "wrong class", "source row"])
    for stage, fn in (("original2000", "original2000-accuracy-rates.csv"), ("new8000", "new8000-accuracy-rates.csv")):
        pp = DATA / "coset128" / fn
        for r in _rows(pp):
            row(stage, r["p"], KEY_METHOD[r["method"]], r["failures"], r["N"], r["invalid"], r["valid_logical"], _source(pp, r))
    w()

    w("## 4. Isolated single-worker wall-clock timing")
    w()
    w("Seconds below come exclusively from isolated timing records. Ensemble serial member sums are excluded; "
      "no measured parallel ensemble latency is available. LP20/Kasai accuracy iterations must not be divided into timing-subset seconds. "
      "LP20 BP+OSD cost values repeated in archived plan prose are not supported by an eligible timing table and are excluded.")
    w()
    table(["code", "p", "method", "timing N", "mean seconds", "median seconds", "tail seconds", "tail quantile", "mean timing iterations", "seconds/iteration", "method/TEMPO mean seconds", "scope", "source row"])
    for code in CODES:
        tt = timing(code)
        for m, t in tt.items():
            if not t.is_latency:
                continue
            row(code, t.p, m, t.shots, t.mean_seconds, t.median_seconds, t.p99_or_p95_seconds,
                "P99" if code in BB_CODES else "P95 descriptive", t.mean_iterations,
                t.mean_seconds/t.mean_iterations if t.mean_iterations else None,
                t.mean_seconds/tt["TEMPO-BP"].mean_seconds, t.scope, t.source)
    w()
    w("### Spread of message-passing time per iteration at the tested centres")
    w()
    table(["code", "maximum/minimum ratio", "max method", "min method", "source rows"])
    for code in BB_CODES:
        tt={m:t for m,t in timing(code).items() if t.is_latency and t.mean_iterations}
        vals={m:t.mean_seconds/t.mean_iterations for m,t in tt.items()}
        hi,lo=max(vals,key=vals.get),min(vals,key=vals.get)
        row(code,vals[hi]/vals[lo],hi,lo,src(*tt.values()))
    w()
    w("### Accuracy counts on the fixed BB timing inputs (not added to accuracy totals)")
    w()
    accuracy_table(bb_timing_cells().values())

    w("## 5. Convergence versus iteration budget: every stored budget")
    w()
    w("BB unconverged is distinct from strict failure at the cutoff. Relay-BP-1 records first-valid convergence only; "
      "its strict-at-cutoff field is unavailable. Transfer strict-at-cap counts include nonconvergence plus wrong class.")
    w()
    table(["code", "p", "method", "seed", "budget", "N", "unconverged", "strict at budget", "strict rate", "source row"])
    for pp in (DATA / "bb/convergence.csv", DATA / "bb/relay1-convergence.csv"):
        for r in _rows(pp):
            f = _i(r["strict_failures_at_budget"])
            row(BB_N[int(r["n"])], r["p"], KEY_METHOD[r["method"]], r["seed"], r["budget"], r["shots"],
                r["unconverged"], f, f/int(r["shots"]) if f is not None else None, _source(pp,r))
    w()
    table(["code", "p", "method", "cap", "N", "strict at cap", "strict rate", "source rows"])
    for code in TRANSFER_CODES:
        pp = DATA / CODES[code].folder / ("pooled10000-convergence.json" if code == "Coset-128" else "convergence.json")
        raw = _json(pp)
        for (p, m), pts in transfer_convergence(code).items():
            for cap, f, n in pts:
                indices = [i for i,r in enumerate(raw) if pkey(r["p"]) == p and KEY_METHOD[r["arm"]] == m and int(r["cap"]) == cap and (code != "Coset-128" or r["seed"] == "pooled")]
                row(code,p,m,cap,n,f,f/n, f"{_rel(pp)} array indices (0-based): " + ",".join(map(str,indices)))
    w()
    w("### BB convergence ratios (unconverged fractions, main and Relay1 cohorts)")
    w()
    table(["code", "budget", "reference", "reference unconverged/N", "TEMPO unconverged/N", "fraction ratio reference/TEMPO", "source rows"])
    rr=[]
    for pp in (DATA / "bb/convergence.csv", DATA / "bb/relay1-convergence.csv"):
        rr.extend(dict(r, provenance=_source(pp,r)) for r in _rows(pp))
    grouped=defaultdict(list)
    for r in rr:
        grouped[(BB_N[int(r["n"])],int(r["budget"]),KEY_METHOD[r["method"]])].append(r)
    for (code,budget,m),rows in grouped.items():
        if m == "TEMPO-BP" or (code,budget,"TEMPO-BP") not in grouped:
            continue
        tr=grouped[(code,budget,"TEMPO-BP")]
        u,n=sum(int(r["unconverged"]) for r in rows),sum(int(r["shots"]) for r in rows)
        tu,tn=sum(int(r["unconverged"]) for r in tr),sum(int(r["shots"]) for r in tr)
        row(code,budget,m,f"{u}/{n}",f"{tu}/{tn}",_ratio(u/n,tu/tn),"; ".join(r["provenance"] for r in rows+tr))
    w()
    w("### Zero-failure cells: one-sided versus two-sided upper bounds")
    w()
    table(["code","p","method","N","one-sided 95% upper P","two-sided CP95 upper P","two-sided upper P/round","source row"])
    for c in list(acc.values())+all_transfer:
        if c.failures == 0:
            row(c.code,c.p,c.method,c.shots,clopper_pearson(0,c.shots,level=.90)[1],c.ci[1],c.per_round_ci[1],c.source)
    w()
    w("## Evidence limits")
    w()
    w("Per-shot ensemble agreement, oracle selection, prefix-member crossovers, shot #59 dynamics and FPGA latency "
      "are not reconstructible from these committed aggregate tables. See `manuscript/README.md` for the corresponding "
      "saved-evidence and archive scope. Raw archives are not unpacked or treated as table verification by this module. "
      "Observed finite final returns do not certify that every internal Relay leg was finite.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    return path


def summary():
    acc = bb_accuracy()
    print(f"BB cells: {len(acc)}; members: {len(bb_members())}; paired families: main {len(bb_paired())}, "
          f"relay1 {len(relay1_paired())}, tempo-vs-relay1 {len(relay1_vs_tempo_paired())}")
    for code in TRANSFER_CODES:
        A = transfer_accuracy(code)
        print(f"{code}: points {[pct(p) for p in transfer_points(code)]}, "
              + "; ".join(f"{pct(p)} " + "/".join(str(A[(p, m)].failures) for m in TRANSFER_METHODS) for p in transfer_points(code))
              + "  (BP/TEMPO-BP/ensemble/Relay-BP-5)")
    print("reused centres:", {k: pct(v) for k, v in reused_centres().items()})


if __name__ == "__main__":
    self_test()
    summary()
    if "--check" not in sys.argv:
        print("wrote", build_numbers())
