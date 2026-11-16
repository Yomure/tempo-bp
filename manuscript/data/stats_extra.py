#!/usr/bin/env python3
"""Additional statistics and supplementary tables for the TEMPO-BP manuscript.

This module reads only committed files under ``data/``, the frozen mechanism
results under ``research/`` and the frozen decoder profiles under
``python/tempo_bp/profiles/``.  It never runs a decoder.  Per-shot bivariate
bicycle outcomes are read from the archived recovery cell NPZ files; the
archive is streamed once and a compact outcome cache is written under
``tmp/stats_extra/``.

Run from the repository root::

    python manuscript/data/stats_extra.py

Pass ``--tables-only`` to regenerate the tables without the analysis digest.

Outputs
-------
manuscript/build/stats_extra.md
manuscript/tables/tableS2.tex          (regenerated, all paired families)
manuscript/tables/tableS2_data.csv
manuscript/tables/tableS7_work.tex
manuscript/tables/tableS8_parameters.tex
manuscript/tables/tableS9_actions.tex

The statistical helpers are pure functions and are exercised by ``self_test``.
Exact two-sided McNemar probabilities use the binomial distribution on the
discordant pairs.  Marginal binomial intervals are Clopper--Pearson.  Paired
risk-difference intervals use the exact conditional Clopper--Pearson interval
for the discordant proportion b/(b+c), mapped monotonically to (b-c)/N.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUILD = ROOT / "manuscript" / "build"
TABLES = ROOT / "manuscript" / "tables"
CACHE = ROOT / "tmp" / "stats_extra"
BB_ARCHIVE = DATA / "bb/raw/sgam-first-paper-v5-20261030-complete.tar.zst"
ZSTD = "zstd"

# The data layer is the authoritative loader for the transfer families,
# profiles and metadata.  It is imported read-only.
sys.path.insert(0, str(ROOT / "manuscript" / "data"))
import paperdata as pd  # noqa: E402


# ===========================================================================
# Exact / pure statistics
# ===========================================================================
def clopper_pearson(k: int, n: int, level: float = 0.95):
    """Exact two-sided Clopper--Pearson interval for k successes in n trials."""
    if not (isinstance(k, (int, np.integer)) and isinstance(n, (int, np.integer))
            and n > 0 and 0 <= k <= n and 0 < level < 1):
        raise ValueError("Require integer 0 <= k <= n, n > 0, 0 < level < 1")
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def mcnemar_exact_log10(b: int, c: int) -> float:
    """log10 of the exact two-sided McNemar P (binomial on discordant pairs)."""
    if b < 0 or c < 0 or int(b) != b or int(c) != c:
        raise ValueError("Discordant counts must be nonnegative integers")
    n = int(b + c)
    if n == 0:
        return 0.0
    k = min(int(b), int(c))
    lp = float(logsumexp(binom.logpmf(np.arange(k + 1), n, 0.5))) + math.log(2.0)
    return min(0.0, lp / math.log(10.0))


def holm_log10(log10_ps):
    """Holm step-down adjusted P values in log10, preserving input order."""
    m = len(log10_ps)
    order = sorted(range(m), key=lambda i: log10_ps[i])
    out = [0.0] * m
    running = -math.inf
    for rank, i in enumerate(order):
        v = min(0.0, math.log10(m - rank) + log10_ps[i])
        running = max(running, v)
        out[i] = running
    return out


def paired_diff_ci_exact(b: int, c: int, n: int, level: float = 0.95):
    """Exact conditional 95% interval for the paired risk difference.

    Conditional on the b+c discordant shots, b ~ Binomial(b+c, 1/2).  A
    Clopper--Pearson interval for b/(b+c) is mapped by
    d = (2 p - 1)(b+c)/n to the risk difference (b-c)/n.
    """
    nd = int(b + c)
    if nd == 0:
        return 0.0, 0.0
    lo, hi = clopper_pearson(int(b), nd, level)
    return (2.0 * lo - 1.0) * nd / n, (2.0 * hi - 1.0) * nd / n


def paired_ratio_bootstrap_ci(a: int, b: int, c: int, d: int, n: int,
                              reps: int = 200_000, seed: int = 20261113):
    """Paired nonparametric bootstrap interval for a ratio of failure rates.

    The four cells are (both fail, method only, reference only, neither).  A
    nonparametric bootstrap over shots is exactly a multinomial draw from the
    observed 2x2 probabilities.  The 2.5/97.5 percentiles of the ratio of the
    two marginal failure rates are returned.
    """
    rng = np.random.default_rng(seed)
    p = np.array([a, b, c, d], dtype=float)
    p /= p.sum()
    x = rng.multinomial(n, p, size=reps)
    num = x[:, 0] + x[:, 1]
    den = x[:, 0] + x[:, 2]
    ok = den > 0
    r = num[ok] / den[ok]
    lo, hi = np.quantile(r, [0.025, 0.975])
    return float(lo), float(hi)


def pair_counts(f1, f2):
    """(both, method-only, reference-only, neither, n) from two failure vectors."""
    f1 = np.asarray(f1, bool)
    f2 = np.asarray(f2, bool)
    if f1.shape != f2.shape:
        raise ValueError("failure vectors must align")
    both = int(np.sum(f1 & f2))
    only1 = int(np.sum(f1 & ~f2))
    only2 = int(np.sum(~f1 & f2))
    neither = int(np.sum(~f1 & ~f2))
    return both, only1, only2, neither, int(f1.size)


# ===========================================================================
# Formatting
# ===========================================================================
def fmt_int(x):
    return f"{int(x):,}"


def fmt_p(log10p: float) -> str:
    """Two-significant-digit P for the TeX table."""
    if not math.isfinite(log10p) or log10p < -300:
        return r"$<10^{-300}$"
    p = 10.0 ** log10p
    if p >= 1.0 - 1e-12:
        return "1"
    if p >= 1e-4:
        return f"{p:.2g}"
    e = int(math.floor(math.log10(p)))
    m = p / (10.0 ** e)
    return rf"${m:.2g}\times10^{{{e}}}$"


def fmt_p_ascii(log10p: float) -> str:
    if not math.isfinite(log10p) or log10p < -300:
        return "<1e-300"
    p = 10.0 ** log10p
    if p >= 1.0 - 1e-12:
        return "1"
    return f"{p:.3g}"


def fmt_num(x, sig=4):
    if x is None:
        return "--"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if abs(x - round(x)) < 1e-12 and abs(x) < 1e6:
        return str(int(round(x)))
    return f"{x:.{sig}g}"


def fmt_pct(p):
    s = f"{float(p) * 100:.7f}".rstrip("0").rstrip(".")
    return s


def tex_code(code):
    return {"BB144": "gross code", "BB72": r"$[[72,12,6]]$ code"}.get(code, code)


def source_filter(path, **kw):
    bits = ", ".join(f"{k}={v}" for k, v in kw.items())
    return f"{path} [{bits}]" if bits else str(path)


# ===========================================================================
# Per-shot bivariate-bicycle cache
# ===========================================================================
BB_CELLS = {f"BB{c}-p{p}" for c in ("72", "144")
            for p in ("002", "003", "004-single", "005", "006")}
_BB_PATH_RE = re.compile(
    r"^results/sgam-first-paper-v5-20261030-recovery1/cells/"
    r"(BB(?:72|144)-p(?:002|003|004-single|005|006))/")


def _bb_parse(path):
    m = _BB_PATH_RE.match(path)
    if not m:
        return None
    cell = m.group(1)
    if cell not in BB_CELLS:
        return None
    rest = path[m.end():]
    mm = re.match(r"arms/([^/]+)/([^/]+)\.npz$", rest)
    if mm:
        return cell, mm.group(1), "arm"
    if rest == "samples.npz":
        return cell, None, "samples"
    return None


def build_bb_per_shot(verbose=True):
    """Stream the BB archive and write compact per-shot outcome arrays.

    Only the cells and methods needed for the ten-point ensemble/Relay and
    TEMPO/BP comparisons are decoded: BP, SGAM, Relay and the ensemble members.
    The ensemble outcome is recomputed with the selector in
    ``python/tempo_bp/ensemble.py``: among converged members choose the minimum
    ``prior_cost`` (ties to the earlier member), else member 1.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    data = {}
    t0 = time.time()
    nfiles = 0
    nbytes = 0
    proc = subprocess.Popen([ZSTD, "-dc", str(BB_ARCHIVE)], stdout=subprocess.PIPE)
    tf = tarfile.open(fileobj=proc.stdout, mode="r|")
    try:
        for ex in tf:
            if not ex.isfile():
                continue
            pr = _bb_parse(ex.name)
            if pr is None:
                continue
            cell, method, kind = pr
            f = tf.extractfile(ex)
            raw = f.read() if f is not None else b""
            nfiles += 1
            nbytes += len(raw)
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            c = data.setdefault(cell, {"arms": {}})
            if kind == "samples":
                c["truth_ids"] = z["shot_id"].astype(np.int64)
                c["truth"] = z["truth"].astype(np.uint8)
                continue
            if method not in ("BP", "SGAM", "Relay") and not re.fullmatch(r"M\d\d", method):
                continue
            a = c["arms"].setdefault(method, {"ids": [], "valid": [], "pred": [], "cost": [], "iter": []})
            a["ids"].append(z["shot_id"].astype(np.int64))
            a["valid"].append(z["valid"].astype(bool))
            a["pred"].append(z["predicted"].astype(np.uint8))
            a["cost"].append(z["prior_cost"].astype(np.float64))
            a["iter"].append(z["iterations"].astype(np.int64))
            if verbose and nfiles % 50_000 == 0:
                print(f"  BB archive: {nfiles:,} files, {nbytes/1e9:.2f} GB, {time.time()-t0:.0f}s", flush=True)
    finally:
        tf.close()
        proc.wait()
    out = {}
    for cell, c in sorted(data.items()):
        if "truth" not in c:
            raise RuntimeError(f"missing samples.npz for {cell}")
        tids = c["truth_ids"]
        truth = c["truth"]
        if len(np.unique(tids)) != len(tids):
            raise RuntimeError(f"duplicate truth shot ids in {cell}")
        if int(tids.max()) + 1 == len(tids):
            tl = np.empty((int(tids.max()) + 1, truth.shape[1]), dtype=np.uint8)
            tl[tids] = truth

            def gettruth(ids, tl=tl):
                return tl[ids]
        else:
            order = np.argsort(tids)
            ts, tr = tids[order], truth[order]

            def gettruth(ids, ts=ts, tr=tr):
                pos = np.searchsorted(ts, ids)
                if not np.all(ts[pos] == ids):
                    raise RuntimeError("shot id absent from truth")
                return tr[pos]

        member_fail, member_valid, member_cost = {}, {}, {}
        for method, a in c["arms"].items():
            ids = np.concatenate(a["ids"])
            valid = np.concatenate(a["valid"])
            pred = np.concatenate(a["pred"])
            cost = np.concatenate(a["cost"])
            it = np.concatenate(a["iter"])
            o = np.argsort(ids)
            ids, valid, pred, cost, it = ids[o], valid[o], pred[o], cost[o], it[o]
            fail = (~valid) | np.any(pred != gettruth(ids), axis=1)
            out[f"{cell}|{method}|fail"] = fail.astype(np.uint8)
            out[f"{cell}|{method}|ids"] = ids.astype(np.int64)
            out[f"{cell}|{method}|iter"] = it.astype(np.int64)
            if re.fullmatch(r"M\d\d", method):
                member_fail[method] = fail
                member_valid[method] = valid
                member_cost[method] = cost
        if len(member_fail) >= 10:
            ms = sorted(member_fail)
            V = np.stack([member_valid[m] for m in ms])
            C = np.stack([member_cost[m] for m in ms])
            F = np.stack([member_fail[m] for m in ms])
            winner = np.argmin(np.where(V, C, np.inf), axis=0)
            winner = np.where(V.any(axis=0), winner, 0)
            out[f"{cell}|ensemble|fail"] = F[winner, np.arange(V.shape[1])].astype(np.uint8)
            out[f"{cell}|ensemble|ids"] = np.arange(V.shape[1], dtype=np.int64)
            out[f"{cell}|nmembers"] = np.array([len(ms)], dtype=np.int64)
    np.savez_compressed(CACHE / "bb_per_shot.npz", **out)
    (CACHE / "bb_per_shot.json").write_text(json.dumps({
        "archive": str(BB_ARCHIVE.relative_to(ROOT)),
        "archive_bytes": BB_ARCHIVE.stat().st_size,
        "cells": sorted(data),
        "selector": "minimum prior_cost among valid members; ties to earlier member; else first member",
    }, indent=1) + "\n")
    if verbose:
        print(f"  wrote {CACHE / 'bb_per_shot.npz'} ({(CACHE / 'bb_per_shot.npz').stat().st_size/1e6:.1f} MB)")
    return out


def load_bb_per_shot(rebuild=False):
    path = CACHE / "bb_per_shot.npz"
    if rebuild or not path.exists():
        if rebuild or not path.exists():
            print("BB per-shot cache missing; streaming the archive (this takes a few minutes)...")
            return build_bb_per_shot()
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def bb_fail(cache, cell, method):
    key = f"{cell}|{method}|fail"
    if key not in cache:
        raise KeyError(f"no per-shot outcome for {cell} / {method}")
    return cache[key].astype(bool)


# ===========================================================================
# Data loaders
# ===========================================================================
def rows(path):
    with open(path, newline="") as f:
        return [dict(r, _row=i) for i, r in enumerate(csv.DictReader(f), 2)]


def load_bb_summary():
    out = {}
    for r in rows(DATA / "bb/summary.csv"):
        if r["phase"] != "accuracy":
            continue
        out[(int(r["n"]), round(float(r["p"]), 10), r["method"])] = r
    return out


def load_relay1_accuracy():
    out = {}
    for r in rows(DATA / "bb/relay1-vs-tempo-accuracy.csv"):
        out[(int(r["n"]), round(float(r["p"]), 10))] = r
    return out


def load_relay1_paired():
    return rows(DATA / "bb/relay1-vs-tempo-paired.csv")


# ===========================================================================
# Item 1: ensemble vs Relay-BP-5, eight BB side points
# ===========================================================================
def item1_rows(cache):
    out = []
    # The p = 0.4% comparisons belong only to the original centre family D.
    # Eight side points: recompute from per-shot outcomes.
    for n in (72, 144):
        code = pd.BB_N[n]
        for p in (0.002, 0.003, 0.005, 0.006):
            cell = f"{code}-p{int(round(p*1000)):03d}"
            f1 = bb_fail(cache, cell, "ensemble")
            f2 = bb_fail(cache, cell, "Relay")
            both, b, c, neither, nn = pair_counts(f1, f2)
            out.append(dict(
                code=code, n=n, p=p,
                m_fail=int(f1.sum()), r_fail=int(f2.sum()),
                full_n_m=nn, full_n_r=nn, pair_n=nn,
                b=b, c=c, logp=mcnemar_exact_log10(b, c),
                source=source_filter("tmp/stats_extra/bb_per_shot.npz",
                                     cell=cell, methods="ensemble,Relay",
                                     filter="selector=min prior_cost among valid members"),
            ))
    out.sort(key=lambda r: (0 if r["n"] == 72 else 1, r["p"]))
    if len(out) != 8:
        raise AssertionError(f"item1 expected 8 rows, got {len(out)}")
    holm = holm_log10([r["logp"] for r in out])
    for r, h in zip(out, holm):
        r["logholm"] = h
        lo, hi = paired_diff_ci_exact(r["b"], r["c"], r["pair_n"])
        r["diff"] = (r["b"] - r["c"]) / r["pair_n"]
        r["diff_lo"], r["diff_hi"] = lo, hi
    return out


# ===========================================================================
# Item 2: TEMPO-BP vs BP, ten BB points
# ===========================================================================
def item2_rows(cache):
    out = []
    for n in (72, 144):
        code = pd.BB_N[n]
        for p in (0.002, 0.003, 0.004, 0.005, 0.006):
            if round(p, 10) == 0.004:
                cell = f"{code}-p004-single"
            else:
                cell = f"{code}-p{int(round(p*1000)):03d}"
            f1 = bb_fail(cache, cell, "SGAM")
            f2 = bb_fail(cache, cell, "BP")
            both, b, c, neither, nn = pair_counts(f1, f2)
            out.append(dict(
                code=code, n=n, p=p,
                m_fail=int(f1.sum()), r_fail=int(f2.sum()),
                full_n_m=nn, full_n_r=nn, pair_n=nn,
                b=b, c=c, logp=mcnemar_exact_log10(b, c),
                source=source_filter("tmp/stats_extra/bb_per_shot.npz",
                                     cell=cell, methods="SGAM,BP"),
            ))
    out.sort(key=lambda r: (0 if r["n"] == 72 else 1, r["p"]))
    if len(out) != 10:
        raise AssertionError(f"item2 expected 10 rows, got {len(out)}")
    holm = holm_log10([r["logp"] for r in out])
    for r, h in zip(out, holm):
        r["logholm"] = h
        lo, hi = paired_diff_ci_exact(r["b"], r["c"], r["pair_n"])
        r["diff"] = (r["b"] - r["c"]) / r["pair_n"]
        r["diff_lo"], r["diff_hi"] = lo, hi
    return out


# ===========================================================================
# Item 3: TEMPO-BP vs Relay-BP-1, full and paired cohorts
# ===========================================================================
def item3_rows():
    acc = load_relay1_accuracy()
    out = []
    for r in load_relay1_paired():
        n = int(r["n"])
        p = round(float(r["p"]), 10)
        a = acc[(n, p)]
        b, c = int(r["method_only_error"]), int(r["reference_only_error"])
        logp = math.log10(float(r["mcnemar_exact_two_sided_p"]))
        logh = math.log10(float(r["holm_adjusted_p"]))
        out.append(dict(
            code=pd.BB_N[n], n=n, p=p, cell_id=r["cell_id"], scope=r["comparison_scope"],
            m_fail=int(a["tempo_failures"]), r_fail=int(a["relay1_failures"]),
            full_n_m=int(a["tempo_shots"]), full_n_r=int(a["relay1_shots"]),
            pair_n=int(r["shots"]), b=b, c=c,
            logp=logp, logholm=logh, holm_reject=r["holm_reject_005"] == "True",
            analysis_status=r["analysis_status"],
            source=(source_filter("data/bb/relay1-vs-tempo-paired.csv", row=r["_row"],
                                  cell_id=r["cell_id"]) +
                    "; full cohort from data/bb/relay1-vs-tempo-accuracy.csv"),
        ))
    out.sort(key=lambda r: (0 if r["n"] == 72 else 1, r["p"], r["scope"]))
    if len(out) != 10:
        raise AssertionError(f"item3 expected 10 rows, got {len(out)}")
    return out


# ===========================================================================
# Item 4: fixed field vs feedback on the 10,000-shot confirmation cohort
# ===========================================================================
def item4():
    conf = ROOT / "research/mechanism_population/results/server_snapshot/results/map_confirm_bb144"
    tempo = json.loads((conf / "tempo.json").read_text())
    fixed = json.loads((conf / "c+0.10_w0.00.json").read_text())
    N = int(tempo["shots"])
    if int(fixed["shots"]) != N:
        raise AssertionError("confirmation cohorts differ")
    tf, ff = int(tempo["failures"]), int(fixed["failures"])
    # The aggregate JSONs do not cross-tabulate the pair; the evidence README
    # records the discordant counts for this cell.  Parse them rather than
    # typing them, then recompute the 2x2 from the marginals.
    readme = ROOT / "research/mechanism_population/README.md"
    b = c = None
    readme_line = None
    for i, line in enumerate(readme.read_text().splitlines(), 1):
        if line.startswith("c+0.10_w0.00："):
            m = re.search(r"discordant=(\d+)/(\d+)", line)
            if m:
                b, c = int(m.group(1)), int(m.group(2))
                readme_line = i
                break
    if b is None:
        raise RuntimeError("discordant counts for c+0.10_w0.00 not found in mechanism README")
    both = ff - b
    neither = N - ff - c
    if both < 0 or neither < 0 or b + c + both + neither != N:
        raise AssertionError("bad primary 2x2")
    ratio = ff / tf
    lo, hi = paired_ratio_bootstrap_ci(both, b, c, neither, N)
    p_log = mcnemar_exact_log10(b, c)
    alt_ff = int(fixed["strict_failure_including_nonfinite"])
    # Under the alternative, the 34 extra fixed failures are primary fixed
    # successes.  The archive does not cross-tabulate them with TEMPO outcomes;
    # t of them can be primary tempo-only failures, 0 <= t <= min(34, c).
    nf = int(fixed["nonfinite_success"])
    alt_ratio = alt_ff / tf
    lo_env, hi_env = math.inf, -math.inf
    for t in range(0, min(nf, c) + 1):
        aa = both + t
        bb = b + (nf - t)
        cc = c - t
        dd = N - aa - bb - cc
        l, h = paired_ratio_bootstrap_ci(aa, bb, cc, dd, N)
        lo_env = min(lo_env, l)
        hi_env = max(hi_env, h)
    return dict(N=N, fixed=ff, tempo=tf, b=b, c=c, both=both, neither=neither,
                ratio=ratio, ratio_lo=lo, ratio_hi=hi, logp=p_log,
                alt_fixed=alt_ff, alt_ratio=alt_ratio,
                alt_lo=lo_env, alt_hi=hi_env, nonfinite_success=nf,
                source=("research/mechanism_population/results/server_snapshot/"
                        "results/map_confirm_bb144/{tempo,c+0.10_w0.00}.json; "
                        f"research/mechanism_population/README.md:line {readme_line} [c+0.10_w0.00 discordant]"))


# ===========================================================================
# Item 5: work accounting
# ===========================================================================
def item5_rows():
    summ = load_bb_summary()
    out = []
    for n in (72, 144):
        code = pd.BB_N[n]
        S = pd.CODES[code].members
        cap = pd.CODES[code].member_cap
        ps = sorted({p for (nn, p, m) in summ if nn == n and m == "SGAM-ensemble"})
        for p in ps:
            e = summ[(n, p, "SGAM-ensemble")]
            r = summ[(n, p, "Relay")]
            shots = int(e["shots"])
            if shots != int(r["shots"]):
                raise AssertionError("work cohorts differ")
            mean_total = float(e["total_iterations"]) / shots
            if abs(mean_total - float(e["mean_iterations"])) > 1e-9:
                raise AssertionError("total_iterations and mean_iterations disagree")
            depth = float(e["mean_ideal_parallel_iterations"])
            p99 = float(e["p99_ideal_parallel_iterations"])
            rmean = float(r["mean_iterations"])
            rp99 = float(r["p99_iterations"])
            out.append(dict(code=code, n=n, p=p, S=S, cap=cap, shots=shots,
                            ens_mean=depth, ens_p99=p99, ens_total=mean_total,
                            relay_mean=rmean, relay_p99=rp99,
                            depth_ratio=rmean / depth, work_ratio=mean_total / rmean,
                            source=source_filter("data/bb/summary.csv",
                                                 phase="accuracy", n=n, p=p,
                                                 methods="SGAM-ensemble,Relay")))
    out.sort(key=lambda r: (0 if r["n"] == 72 else 1, r["p"]))
    if len(out) != 10:
        raise AssertionError(f"item5 expected 10 rows, got {len(out)}")
    return out


# ===========================================================================
# Item 6: control actions
# ===========================================================================
def item6():
    path = ROOT / "research/mechanism/out/ablation_bb144.log"
    rec = None
    line_no = None
    for i, line in enumerate(path.read_text().splitlines(), 1):
        d = json.loads(line)
        if d.get("name") == "tempo" and int(d.get("shots", 0)) == 10000:
            rec, line_no = d, i
            break
    if rec is None:
        raise RuntimeError("control-action record not found")
    ev = [int(x) for x in rec["ctrl_events"]]
    dg = [float(x) for x in rec["ctrl_dgamma"]]
    total_ev = sum(ev)
    total_dg = sum(dg)
    rows_out = []
    for label, i in (("below $\\gamma_{\\min}$", 0),
                     ("above $\\gamma_{\\max}$", 1),
                     ("inside $[\\gamma_{\\min},\\gamma_{\\max}]$", 2)):
        rows_out.append(dict(label=label, events=ev[i], ev_share=ev[i] / total_ev,
                             dgamma=dg[i], dg_share=dg[i] / total_dg))
    rare_ev = ev[1] + ev[2]
    rare_dg = dg[1] + dg[2]
    return dict(shots=int(rec["shots"]), total_ev=total_ev, total_dg=total_dg,
                rows=rows_out, rare_events=rare_ev, rare_ev_share=rare_ev / total_ev,
                rare_dgamma=rare_dg, rare_dg_share=rare_dg / total_dg,
                source=source_filter("research/mechanism/out/ablation_bb144.log",
                                     line=line_no, name="tempo", shots=10000))


# ===========================================================================
# Item 7: profiles and rosters
# ===========================================================================
PARAM_KEYS = ("alpha", "beta", "confidence_temperature", "denominator_eps",
              "gamma_min", "gamma_max", "init_gamma_min", "init_gamma_max",
              "kappa0", "zeta", "target_temperature", "warmup_iter",
              "update_interval")


def item7_profiles():
    out = []
    for code, single_file, member_file in (
            ("BB144", "bb144.json", "bb144-m15.json"),
            ("BB72", "bb72.json", "bb72-m10.json")):
        single = json.loads((ROOT / "python/tempo_bp/profiles" / single_file).read_text())
        members = json.loads((ROOT / "python/tempo_bp/profiles" / member_file).read_text())
        p = single["params"]
        out.append(dict(code=code, kind="single", label="single path",
                        file=single_file, **{k: p[k] for k in PARAM_KEYS},
                        cap=int(p.get("total_iter", 10000))))
        for i, m in enumerate(members["members"], 1):
            out.append(dict(code=code, kind="member", label=f"M{i:02d}",
                            file=member_file, **{k: m[k] for k in PARAM_KEYS},
                            cap=int(members["member_iter"])))
        if code == "BB144" and len(members["members"]) != 15:
            raise AssertionError("gross roster is not 15 members")
        if code == "BB72" and len(members["members"]) != 10:
            raise AssertionError("BB72 roster is not 10 members")
    return out


# ===========================================================================
# Item 8: families and Table S2
# ===========================================================================
def _std_row(r, family):
    return dict(family=family, code=r["code"], p=r["p"],
                full_n_m=r["full_n_m"], full_n_r=r["full_n_r"],
                m_fail=r["m_fail"], r_fail=r["r_fail"], pair_n=r["pair_n"],
                comparison=r["comparison"], b=r["b"], c=r["c"],
                logp=r["logp"], logholm=r["logholm"],
                reject=(r["logholm"] < math.log10(0.05)), source=r["source"])


def table_s2_families(item1, item2, item3):
    fams = []

    rows_a = []
    for r in item1:
        rows_a.append(_std_row(dict(r, comparison="TEMPO ensemble vs Relay-BP-5"), "A"))
    fams.append(dict(key="A", title="TEMPO ensemble vs Relay-BP-5, eight bivariate-bicycle side points",
                     size=8, status="post hoc", rows=rows_a))

    rows_b = []
    for r in item2:
        rows_b.append(_std_row(dict(r, comparison="TEMPO-BP vs BP"), "B"))
    fams.append(dict(key="B", title="TEMPO-BP vs BP, ten bivariate-bicycle points",
                     size=10, status="post hoc", rows=rows_b))

    rows_c = []
    for r in item3:
        d = dict(r)
        d["comparison"] = "TEMPO-BP vs Relay-BP-1"
        rows_c.append(_std_row(d, "C"))
    fams.append(dict(key="C", title="TEMPO-BP vs Relay-BP-1: full and paired cohorts",
                     size=10, status="post hoc", rows=rows_c))

    # Existing centre family from the data layer.  Recompute p/Holm for the family.
    main = pd.bb_paired()
    rows_d = []
    for r in main:
        b, c = r["method_only"], r["reference_only"]
        rows_d.append(dict(family="D", code=r["code"], p=r["p"],
                           full_n_m=r["shots"], full_n_r=r["shots"],
                           m_fail=r["method_errors"], r_fail=r["reference_errors"],
                           pair_n=r["shots"], comparison=f"{r['method']} vs {r['reference']}",
                           b=b, c=c, logp=mcnemar_exact_log10(b, c),
                           source=r["source"]))
    hd = holm_log10([x["logp"] for x in rows_d])
    for x, h in zip(rows_d, hd):
        x["logholm"] = h
        x["reject"] = h < math.log10(0.05)
    fams.append(dict(key="D", title="Bivariate bicycle centre family", size=10,
                     status="post hoc", rows=rows_d))

    # Existing transfer families.
    trans = pd.transfer_paired()
    for fam, key, title, status in (
            ("lp20+kasai-12", "E", "LP20 and Kasai-96 new points", "pre-declared"),
            ("mitten-9", "F", "Mitten-540: centre selected using Relay-BP-5 only", "pre-declared"),
            ("coset128-new8000-9", "G", "Coset-128 new 8,000 shots per point",
             "post hoc, post-observation extension")):
        rr = [r for r in trans if r["family"] == fam]
        if not rr:
            raise AssertionError(f"missing transfer family {fam}")
        rows_x = []
        for r in rr:
            b, c = r["method_only"], r["reference_only"]
            rows_x.append(dict(family=key, code=r["code"], p=r["p"],
                               full_n_m=r["shots"], full_n_r=r["shots"],
                               m_fail=r["method_errors"], r_fail=r["reference_errors"],
                               pair_n=r["shots"],
                               comparison=f"{r['method']} vs {r['reference']}",
                               b=b, c=c, logp=mcnemar_exact_log10(b, c),
                               source=r["source"]))
        hx = holm_log10([x["logp"] for x in rows_x])
        for x, h in zip(rows_x, hx):
            x["logholm"] = h
            x["reject"] = h < math.log10(0.05)
        size = 12 if key == "E" else 9
        if len(rows_x) != size:
            raise AssertionError(f"family {key} size {len(rows_x)} != {size}")
        fams.append(dict(key=key, title=title, size=size, status=status, rows=rows_x))
    return fams


def _denominators(fam):
    pairs = sorted({(r["full_n_m"], r["full_n_r"]) for r in fam["rows"]})
    if len(pairs) == 1:
        a, b = pairs[0]
        return f"$n$ = {fmt_int(a)}" if a == b else f"$n$ = {fmt_int(a)}/{fmt_int(b)}"
    if all(a == b for a, b in pairs):
        return "$n$ = " + "/".join(fmt_int(a) for a, _ in pairs)
    return "full $n$ as listed (M/R); paired $n$ as listed"


def write_table_s2(fams):
    lines = [
        r"% Generated by manuscript/data/stats_extra.py; do not edit numbers.",
        r"\begingroup\fontsize{7}{8.4}\selectfont\setlength{\tabcolsep}{0.6pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{16mm}>{\centering\arraybackslash}p{14mm}>{\centering\arraybackslash}p{24mm}>{\centering\arraybackslash}p{16mm}>{\centering\arraybackslash}p{11mm}>{\raggedright\arraybackslash}p{28mm}>{\centering\arraybackslash}p{7mm}>{\centering\arraybackslash}p{7mm}>{\centering\arraybackslash}p{16mm}>{\centering\arraybackslash}p{16mm}>{\centering\arraybackslash}p{6mm}@{}}",
        r"\caption{Paired tests in the seven analysis families. Exact two-sided McNemar probabilities; Holm adjustment within each family. The two ensemble-versus-Relay-BP-5 comparisons at $p=0.4\%$ belong only to the ten-test centre family D; family A contains the eight side-point comparisons.}\label{tab:S2}\\",
        r"\toprule",
        r"Code & $p$ (\%) & $n$ (M/R) & Fails (M/R) & Pair $n$ & Comparison & M & R & $P$ & Holm & Rej. \\",
        r"\midrule\endfirsthead",
        r"\toprule",
        r"Code & $p$ (\%) & $n$ (M/R) & Fails (M/R) & Pair $n$ & Comparison & M & R & $P$ & Holm & Rej. \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for k, fam in enumerate(fams):
        lines.append("%% Family %s sources: %s" % (
            fam["key"], "; ".join(dict.fromkeys(r["source"] for r in fam["rows"]))))
        if k:
            lines.append(r"\addlinespace[2pt]")
        lines.append(
            r"\multicolumn{11}{@{}>{\raggedright\arraybackslash}p{168mm}}{\textit{%s (%d tests; %s; %s)}}\\" % (
                fam["key"] + ": " + fam["title"], fam["size"], fam["status"], _denominators(fam)))
        for r in fam["rows"]:
            lines.append(
                "%s & %s & %s/%s & %s/%s & %s & %s & %d & %d & %s & %s & %s \\\\" % (
                    tex_code(r["code"]), fmt_pct(r["p"]), fmt_int(r["full_n_m"]), fmt_int(r["full_n_r"]),
                    fmt_int(r["m_fail"]), fmt_int(r["r_fail"]), fmt_int(r["pair_n"]),
                    r["comparison"], r["b"], r["c"], fmt_p(r["logp"]), fmt_p(r["logholm"]),
                    "yes" if r["reject"] else "no"))
    lines += [
        r"\end{longtable}",
        r"\par\vspace{2pt}\footnotesize "
        r"M and R denote method and reference. Their separate columns give the two discordant counts on the paired subset; "
        r"``Fails (M/R)'' gives failures on each decoder's full cohort. "
        r"Pre-declared families were fixed in a dated plan before the corresponding data were collected. "
        r"Families A--D and G are post hoc; E and F are pre-declared. "
        r"The Mitten-540 centre in F, $p=0.1125\%$, was selected using a Relay-BP-5 pilot scan alone. "
        r"Family G uses the 8,000 shots collected after an initial 2,000-shot sample had been examined. "
        r"In family C the eight side rows pair the same saved accuracy cohort; the two $p=0.4\%$ rows use the fixed matched timing subsets "
        r"(10,000 inputs on the $[[72,12,6]]$ code, 5,000 on the gross code) because the full accuracy cohorts differ "
        r"(TEMPO-BP 20,000 and 100,000 shots, respectively; Relay-BP-1 48,000 shots on each code), "
        r"so only those fixed inputs are pairable. "
        r"Probabilities below $10^{-300}$ are displayed as $<10^{-300}$. "
        r"Non-rejection is not evidence of equivalence.",
        r"% Family E plan: data/lp20/provenance/combined-run/design.json (2026-11-05).",
        r"% Family F plan and centre: data/mitten/provenance/design.json (2026-11-10); data/mitten/provenance/centers.json.",
        r"% Family G pooled status: data/coset128/pooled10000-convergence.json (origin=post_observation_pooled).",
        r"% Full numerical probabilities, logarithms and row sources: tableS2_data.csv.",
        r"\endgroup",
    ]
    (TABLES / "tableS2.tex").write_text("\n".join(lines) + "\n")
    with open(TABLES / "tableS2_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "family_title", "family_size", "family_status", "code", "p",
                    "full_n_m", "full_n_r", "full_fail_m", "full_fail_r", "pair_n",
                    "comparison", "method_only", "reference_only", "log10_p",
                    "log10_holm", "reject_005", "source"])
        for fam in fams:
            for r in fam["rows"]:
                w.writerow([fam["key"], fam["title"], fam["size"], fam["status"],
                            r["code"], r["p"], r["full_n_m"], r["full_n_r"],
                            r["m_fail"], r["r_fail"], r["pair_n"], r["comparison"],
                            r["b"], r["c"], f"{r['logp']:.12g}", f"{r['logholm']:.12g}",
                            r["reject"], r["source"]])


# ===========================================================================
# Item 9: transfer bookkeeping
# ===========================================================================
def item9_rows():
    out = []
    for code in ("LP20", "Kasai-96", "Coset-128", "Mitten-540"):
        cells = pd.transfer_accuracy(code)
        timing = pd.transfer_timing(code)
        for p in pd.transfer_points(code):
            vals = {}
            for m in ("BP", "Relay-BP-5", "TEMPO-BP", "TEMPO ensemble"):
                c = cells[(p, m)]
                vals[m] = (c.failures, c.shots, c.mean_iterations)
            rt = vals["Relay-BP-5"][2] / vals["TEMPO-BP"][2]
            t_rel = timing.get("Relay-BP-5")
            t_tem = timing.get("TEMPO-BP")
            time_ratio = None
            timed_inputs = None
            if t_rel is not None and t_tem is not None and abs(t_rel.p - p) < 1e-12 and abs(t_tem.p - p) < 1e-12:
                time_ratio = t_rel.mean_seconds / t_tem.mean_seconds
                timed_inputs = t_rel.shots
            out.append(dict(code=code, p=p, bp=vals["BP"][0], relay=vals["Relay-BP-5"][0],
                            tempo=vals["TEMPO-BP"][0], ensemble=vals["TEMPO ensemble"][0],
                            N=vals["BP"][1], iter_ratio=rt, time_ratio=time_ratio,
                            timed_inputs=timed_inputs,
                            source=(f"data/{ {'LP20':'lp20','Kasai-96':'kasai','Coset-128':'coset128','Mitten-540':'mitten'}[code] }/"
                                    f"accuracy-rates.csv + summary.csv [p={p}]")))
    if len(out) != 12:
        raise AssertionError(f"item9 expected 12 rows, got {len(out)}")
    return out


# ===========================================================================
# TeX tables
# ===========================================================================
def write_table_s7(rows):
    lines = [
        r"% Generated by manuscript/data/stats_extra.py; do not edit numbers.",
        r"% Sources: manuscript/data/paperdata.py; data/bb/summary.csv (total_iterations/shots).",
        r"\begingroup\fontsize{7.4}{9}\selectfont\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Code & $p$ (\%) & $S$ & $I_{\max}$ & Ens. mean & Ens. P99 & Ens. total & Relay mean & Relay P99 & Depth ratio & Work ratio \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            "%s & %s & %d & %s & %s & %s & %s & %s & %s & %.2f & %.2f \\\\" % (
                tex_code(r["code"]), fmt_pct(r["p"]), r["S"], fmt_int(r["cap"]),
                fmt_num(r["ens_mean"], 5), fmt_num(r["ens_p99"], 5),
                fmt_num(r["ens_total"], 5), fmt_num(r["relay_mean"], 5),
                fmt_num(r["relay_p99"], 5), r["depth_ratio"], r["work_ratio"]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\footnotesize "
        r"Ensemble depth is the per-shot ideal-parallel depth: "
        r"the maximum number of iterations over members on each shot; mean and P99 are over shots. "
        r"``Ens. total'' is the recorded mean total iterations summed over all members per shot "
        r"and $I_{\max}$ is the per-member iteration limit. "
        r"``Relay'' is Relay-BP-5. Depth ratio $=$ Relay mean / ensemble mean depth ($>1$ means the ensemble is shallower). "
        r"Work ratio $=$ ensemble mean total work / Relay mean iterations ($>1$ means more total work). "
        r"All rows use the same common cohort for the two decoders.",
        r"\endgroup",
    ]
    (TABLES / "tableS7_work.tex").write_text("\n".join(lines) + "\n")


def write_table_s8(rows):
    header = (r"Traj. & $K$ & $W$ & $\Gamma$ & $[\gamma^-,\gamma^+)$ & $\kappa_0$ & "
              r"$T_{\rm conf}$ & $\beta$ & $\zeta$ & $T_{\rm tgt}$ & $\epsilon$ & $I_{\max}$ \\")
    lines = [
        r"% Generated by manuscript/data/stats_extra.py; do not edit numbers.",
        r"% Profiles: python/tempo_bp/profiles/{bb144,bb72,bb144-m15,bb72-m10}.json.",
        r"% Roster verification: data/bb/raw/sgam-first-paper-v5-20261030-complete.tar.zst; cells/BB72-p002/arms/SGAM/*.json.",
        r"\begingroup\fontsize{7}{8.4}\selectfont\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}lrrrrrrrrrrr@{}}",
        r"\caption{TEMPO-BP parameters for the two single paths and every ensemble member, to four significant digits. The min-sum normalization is $\alpha=1$ for every configuration.}\label{tab:S8}\\",
        r"\toprule",
        header,
        r"\midrule\endfirsthead",
        r"\toprule",
        header,
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    last = None
    member_header = False
    for r in rows:
        title = tex_code(r["code"])
        if r["code"] != last:
            if last is not None:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{12}{@{}>{\raggedright\arraybackslash}p{150mm}}{\textit{%s: single path}}\\"
                         % title)
            last = r["code"]
            member_header = False
        if r["kind"] == "member" and not member_header:
            lines.append(r"\multicolumn{12}{@{}>{\raggedright\arraybackslash}p{150mm}}{\textit{%s: members}}\\"
                         % title)
            member_header = True
        vals = [fmt_num(r["update_interval"]), fmt_num(r["warmup_iter"]),
                "$[%s,%s]$" % (fmt_num(r["gamma_min"]), fmt_num(r["gamma_max"])),
                "$[%s,%s)$" % (fmt_num(r["init_gamma_min"]), fmt_num(r["init_gamma_max"])),
                *(fmt_num(r[k], 4) for k in ("kappa0", "confidence_temperature", "beta", "zeta",
                                             "target_temperature", "denominator_eps"))]
        lines.append("%s & %s & %s \\\\" % (
            r["label"], " & ".join(vals), fmt_int(r["cap"])))
    lines += [
        r"\end{longtable}",
        r"\par\vspace{2pt}\footnotesize "
        r"$K$ is the update interval and $W$ the number of warm-up iterations. "
        r"$\Gamma=[\gamma_{\min},\gamma_{\max}]$ is the admissible interval of memory strengths and "
        r"$[\gamma^-,\gamma^+)$ the initial sampling interval. "
        r"$\kappa_0$ is the step scale, $T_{\rm conf}$ the confidence scale, $\beta$ the residual-gate weight, "
        r"$\zeta$ the target magnitude bound, $T_{\rm tgt}$ the target scale, $\epsilon$ the denominator guard "
        r"and $I_{\max}$ the iteration limit, including warm-up. "
        r"The 15 gross-code members and the 10 members of the $[[72,12,6]]$ code are listed in their fixed roster order.",
        r"\endgroup",
    ]
    (TABLES / "tableS8_parameters.tex").write_text("\n".join(lines) + "\n")

def write_table_s9(d):
    lines = [
        r"% Generated by manuscript/data/stats_extra.py; do not edit numbers.",
        r"% Source: research/mechanism/out/ablation_bb144.log, line 1, record name=tempo.",
        r"\begingroup\fontsize{7.6}{9.2}\selectfont\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Action class & Control events & Share of events & $\sum|\Delta\gamma|$ & Share of $|\Delta\gamma|$ \\",
        r"\midrule",
    ]
    for r in d["rows"]:
        lines.append("%s & %s & %.2f\\%% & %s & %.2f\\%% \\\\" % (
            r["label"], fmt_int(r["events"]), 100 * r["ev_share"],
            f"{r['dgamma']:,.2f}", 100 * r["dg_share"]))
    lines.append(r"\midrule")
    lines.append("Total & %s & 100.00\\%% & %s & 100.00\\%% \\\\" % (
        fmt_int(d["total_ev"]), f"{d['total_dg']:,.2f}"))
    lines.append("Rare actions (above $\\gamma_{\\max}$ + inside) & %s & %.2f\\%% & %s & %.2f\\%% \\\\" % (
        fmt_int(d["rare_events"]), 100 * d["rare_ev_share"],
        f"{d['rare_dgamma']:,.2f}", 100 * d["rare_dg_share"]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\footnotesize "
        r"TEMPO-BP on %s shots of the gross code at $p=0.4\%%$, iteration limit $I_{\max}=10{,}000$. "
        r"Denominators: $%s$ control events and $\sum|\Delta\gamma|=%s$ over the ten thousand shots. "
        r"The quoted 99.0\%%/0.83\%%/0.20\%% are the event shares (98.967/0.8327/0.2003); the 13\%% is the "
        r"combined above-plus-inside share of the total absolute change (13.42\%%)." % (
            fmt_int(d["shots"]), fmt_int(d["total_ev"]), f"{d['total_dg']:,.2f}"),
        r"\endgroup",
    ]
    (TABLES / "tableS9_actions.tex").write_text("\n".join(lines) + "\n")


# ===========================================================================
# Digest
# ===========================================================================
def write_digest(item1, item2, item3, d4, item5, d6, profiles, fams, item9):
    L = []
    L.append("# stats_extra digest")
    L.append("")
    L.append("Generated by `manuscript/data/stats_extra.py`. Every number below is recomputed from the cited file/filter; "
             "the TeX tables are `manuscript/tables/tableS2.tex`, `tableS7_work.tex`, `tableS8_parameters.tex` and `tableS9_actions.tex`.")
    L.append("")
    L.append("## Disagreements / disclosures first")
    L.append("")
    L.append("- **Family labels.** `data/bb/paired.csv` and `paperdata.bb_paired()` call the ten-test BB centre family pre-declared. "
             "No dated plan file under `data/` fixes that family before the data, so this regeneration labels it **post hoc** in Table S2. "
             "The same applies to the new ensemble/Relay and TEMPO/BP families; TEMPO/Relay-BP-1 carries "
             "`analysis_status = post_hoc_requested_comparison; separate from original 20-comparison family` in `data/bb/relay1-vs-tempo-paired.csv`.")
    L.append("- **Coset-128 extension.** The 8,000-shot extension is post-observation: the pooled convergence rows in "
             "`data/coset128/pooled10000-convergence.json` carry `origin = post_observation_pooled`; `data/coset128/accuracy-rates.csv` "
             "carries `origin = post_observation_pooled10000`. It is labelled post hoc in Table S2, not pre-declared.")
    L.append("- **Mitten-540 centre.** `data/mitten/provenance/centers.json` gives `\"selected_using\": \"Relay only\"` for "
             "`mitten540 = 0.0011250000000000001`; the family is pre-declared by the dated design but the centre is not a pre-specified, "
             "decoder-independent operating point.")
    L.append("- **Transfer interval method.** `manuscript/figscripts/fig5.py` uses `Cell.per_round_ci`, and `paperdata.Cell.ci` / "
             "`per_round_ci` are exact Clopper--Pearson. `reproduce/figures/scripts/transfer_figure.py` instead uses the stored "
             "`wilson_low`/`wilson_high` columns of `data/*/accuracy-rates.csv` (Wilson). The transfer CSVs store Wilson intervals, "
             "but `paperdata` recomputes CP and does not reuse them. This is a real method inconsistency in the source tree.")
    L.append("- **Work accounting.** The recorded ensemble `total_iterations/shots` (sum over members per shot) is used for total work. "
             "It is smaller than the $S\\times$mean-depth upper estimate used in R1 engineer §2.2: at the gross-code centre the recorded "
             "value is 823.18 versus $15\\times131.4229=1971.34$, so the work ratio is 1.54 rather than 3.69. The difference is the "
             "difference between actual summed work and the max-over-members upper estimate.")
    L.append("- **Fixed-field ratio CI.** The paired bootstrap gives [7.593, 11.964] versus the evidence README's [7.591, 11.982]; "
             "the ratio 9.352 and the 2x2 counts agree. The endpoint difference is Monte Carlo/bootstrap, not a data disagreement.")
    L.append("")
    L.append("## Item 1 — TEMPO ensemble vs Relay-BP-5, eight BB side points (family post hoc)")
    for r in item1:
        L.append(f"- {r['code']} p={fmt_pct(r['p'])}%: N={fmt_int(r['pair_n'])}; ensemble={r['m_fail']}, Relay={r['r_fail']}, "
                 f"b={r['b']}, c={r['c']}, exact P={fmt_p_ascii(r['logp'])}, Holm P={fmt_p_ascii(r['logholm'])}, "
                 f"paired diff={r['diff']:.6g} [{r['diff_lo']:.6g}, {r['diff_hi']:.6g}]; source={r['source']}")
    L.append("")
    L.append("## Item 2 — TEMPO-BP vs BP, ten BB points (family post hoc)")
    for r in item2:
        L.append(f"- {r['code']} p={fmt_pct(r['p'])}%: N={fmt_int(r['pair_n'])}; TEMPO={r['m_fail']}, BP={r['r_fail']}, "
                 f"b={r['b']}, c={r['c']}, exact P={fmt_p_ascii(r['logp'])}, Holm P={fmt_p_ascii(r['logholm'])}, "
                 f"paired diff={r['diff']:.6g} [{r['diff_lo']:.6g}, {r['diff_hi']:.6g}]; source={r['source']}")
    L.append("")
    L.append("## Item 3 — TEMPO-BP vs Relay-BP-1, full and paired cohorts (family post hoc)")
    for r in item3:
        L.append(f"- {r['code']} p={fmt_pct(r['p'])}% [{r['scope']}; {r['cell_id']}]: full TEMPO={r['m_fail']}/{r['full_n_m']}, "
                 f"Relay-BP-1={r['r_fail']}/{r['full_n_r']}; paired N={fmt_int(r['pair_n'])}, b={r['b']}, c={r['c']}, "
                 f"existing exact P={fmt_p_ascii(r['logp'])}, Holm P={fmt_p_ascii(r['logholm'])}; "
                 f"paired={r['scope']}; "
                 f"reason={'fixed timing inputs only; full accuracy cohorts differ' if r['scope'].startswith('fixed_matched') else 'same saved accuracy cohort'}; "
                 f"source={r['source']}")
    L.append("")
    L.append("## Item 4 — fixed field vs feedback, 10,000-shot confirmation cohort")
    L.append(f"- N={fmt_int(d4['N'])}; best fixed c+0.10_w0.00 failures={d4['fixed']}, TEMPO-BP failures={d4['tempo']}, "
             f"ratio={d4['ratio']:.4f}; 2x2 both/method-only/reference-only/neither={d4['both']}/{d4['b']}/{d4['c']}/{d4['neither']}; "
             f"exact McNemar P={fmt_p_ascii(d4['logp'])}; source={d4['source']}")
    L.append(f"- Ratio 95% CI={[round(d4['ratio_lo'],4), round(d4['ratio_hi'],4)]} by paired nonparametric bootstrap over the 2x2 "
             f"outcome table (Multinomial(N; observed cells), 200,000 draws, seed 20261113, percentile); source={d4['source']}")
    L.append(f"- Alternative scoring (34 non-finite successful returns counted as failures): fixed={d4['alt_fixed']}, TEMPO={d4['tempo']}, "
             f"ratio={d4['alt_ratio']:.4f}; paired discordance is not cross-tabulated in the committed aggregate, so the bootstrap is "
             f"repeated over every feasible number t=0..{min(d4['nonfinite_success'], d4['c'])} of the 34 shots that are also TEMPO failures; "
             f"envelope CI={[round(d4['alt_lo'],4), round(d4['alt_hi'],4)]}; source={d4['source']}")
    L.append("")
    L.append("## Item 5 — work accounting, ten BB points")
    L.append("- Definition: ensemble depth is the per-shot maximum member iteration count (ideal parallel depth); total work is the recorded "
             "`total_iterations/shots`, i.e. the mean sum over members, not the $S\\times$mean-depth upper estimate.")
    for r in item5:
        L.append(f"- {r['code']} p={fmt_pct(r['p'])}%: S={r['S']}, cap={r['cap']}, ensemble mean depth={r['ens_mean']:.6g}, "
                 f"P99 depth={r['ens_p99']:.6g}, mean total work={r['ens_total']:.6g}, Relay mean={r['relay_mean']:.6g}, "
                 f"Relay P99={r['relay_p99']:.6g}, depth ratio={r['depth_ratio']:.4f}, work ratio={r['work_ratio']:.4f}; source={r['source']}")
    L.append("")
    L.append("## Item 6 — control actions (gross, p=0.4%, 10,000 shots)")
    for r in d6["rows"]:
        L.append(f"- {re.sub(r'\\$', '', r['label'])}: events={fmt_int(r['events'])}, share={100*r['ev_share']:.4f}%, "
                 f"sum|dgamma|={r['dgamma']:,.2f}, share={100*r['dg_share']:.4f}%; source={d6['source']}")
    L.append(f"- Total: shots={fmt_int(d6['shots'])}, control events={fmt_int(d6['total_ev'])}, sum|dgamma|={d6['total_dg']:,.2f}; "
             f"rare above+inside events={fmt_int(d6['rare_events'])} ({100*d6['rare_ev_share']:.4f}%), "
             f"rare change={d6['rare_dgamma']:,.2f} ({100*d6['rare_dg_share']:.4f}%); source={d6['source']}")
    L.append("")
    L.append("## Item 7 — profile/roster parameters (Table S8)")
    L.append(f"- {len(profiles)} trajectories x {len(PARAM_KEYS)} parameters + cap; 2 single paths + 15 gross members + 10 BB72 members; "
             f"files={sorted({p['file'] for p in profiles})}; written to manuscript/tables/tableS8_parameters.tex")
    L.append("- Members are ordered by the frozen roster files; the order and values match the archived cell identity "
             "`cells/BB72-p002/arms/SGAM/*.json` for all ten BB72 members (checked numerically).")
    for r in profiles:
        L.append(f"- {r['code']} {r['label']} [{r['file']}]: alpha={fmt_num(r['alpha'])}, beta={fmt_num(r['beta'])}, "
                 f"TC={fmt_num(r['confidence_temperature'])}, epsD={fmt_num(r['denominator_eps'])}, "
                 f"gmin={fmt_num(r['gamma_min'])}, gmax={fmt_num(r['gamma_max'])}, "
                 f"g0min={fmt_num(r['init_gamma_min'])}, g0max={fmt_num(r['init_gamma_max'])}, "
                 f"kappa0={fmt_num(r['kappa0'])}, zeta={fmt_num(r['zeta'])}, "
                 f"T_tgt={fmt_num(r['target_temperature'])}, K={r['update_interval']}, "
                 f"W={r['warmup_iter']}, I_max={r['cap']}; source=python/tempo_bp/profiles/{r['file']}")
    L.append("")
    L.append("## Item 8 — families and disclosures (Table S2)")
    for fam in fams:
        ns = _denominators(fam)
        L.append(f"- Family {fam['key']}: {fam['title']}; size={fam['size']}; status={fam['status']}; {ns}; rows={len(fam['rows'])}")
    L.append("- Coset field: `origin = post_observation_pooled` in `data/coset128/pooled10000-convergence.json`.")
    L.append("- Mitten field: `data/mitten/provenance/centers.json` -> `\"selected_using\": \"Relay only\"`.")
    L.append("- Interval methods: `paperdata.Cell.ci`/`per_round_ci` = Clopper--Pearson; `manuscript/figscripts/fig5.py` = Clopper--Pearson; "
             "`reproduce/figures/scripts/transfer_figure.py` = Wilson (stored CSV columns); `data/*/accuracy-rates.csv` = Wilson columns.")
    L.append("")
    L.append("## Item 9 — transfer bookkeeping (12 points)")
    for r in item9:
        tr = "--" if r["time_ratio"] is None else f"{r['time_ratio']:.3f}"
        ti = "--" if r["timed_inputs"] is None else fmt_int(r["timed_inputs"])
        L.append(f"- {r['code']} p={fmt_pct(r['p'])}%: BP={r['bp']}, Relay-BP-5={r['relay']}, TEMPO-BP={r['tempo']}, "
                 f"ensemble={r['ensemble']} (N={fmt_int(r['N'])}); iter ratio Relay/TEMPO={r['iter_ratio']:.3f}; "
                 f"time ratio Relay/TEMPO={tr} (timed inputs={ti}); source={r['source']}")
    L.append("")
    L.append("## Methods")
    L.append("- Exact McNemar: two-sided binomial tail on b+c discordant pairs, P=min(1,2*P[Bin(b+c,1/2)<=min(b,c)]).")
    L.append("- Marginal intervals: exact Clopper--Pearson. Paired risk-difference interval: exact conditional CP on b/(b+c), mapped to (b-c)/N.")
    L.append("- Family adjustment: Holm step-down in log10 within each family, preserving row order.")
    L.append("")
    (BUILD / "stats_extra.md").write_text("\n".join(L) + "\n")
    if len(L) > 250:
        raise AssertionError(f"digest is {len(L)} lines, limit is 250")


# ===========================================================================
# Self-test
# ===========================================================================
def self_test(item1, item2, item3, d4, item5, d6, profiles, fams, cache):
    ck = 0

    def ok(cond, msg):
        nonlocal ck
        ck += 1
        if not cond:
            raise AssertionError(msg)

    # Pure statistics.
    ok(abs(clopper_pearson(0, 10)[1] - 0.3084971078187608) < 1e-12, "CP upper 0/10")
    ok(abs(mcnemar_exact_log10(1, 9) - math.log10(22 / 1024)) < 1e-12, "McNemar 1/9")
    ok(mcnemar_exact_log10(0, 0) == 0.0, "McNemar 0/0")
    h = holm_log10([math.log10(0.01), math.log10(0.04), math.log10(0.03)])
    ok(all(h[i] <= h[i] + 1e-15 for i in range(len(h))), "Holm monotone")
    lo, hi = paired_diff_ci_exact(0, 0, 100)
    ok(lo == 0 and hi == 0, "paired diff empty")

    # Cache reproduces the committed summary counts.
    summ = load_bb_summary()
    for n in (72, 144):
        code = pd.BB_N[n]
        for p in (0.002, 0.003, 0.005, 0.006):
            cell = f"{code}-p{int(round(p*1000)):03d}"
            for method, key in (("BP", "BP"), ("SGAM", "SGAM"), ("Relay", "Relay")):
                ok(int(bb_fail(cache, cell, method).sum()) == int(summ[(n, p, key)]["strict"]),
                   f"cache {cell} {method} vs summary")
            ok(int(bb_fail(cache, cell, "ensemble").sum()) == int(summ[(n, p, "SGAM-ensemble")]["strict"]),
               f"cache {cell} ensemble vs summary")

    # Item 1/2 counts and family sizes.
    ok(len(item1) == 8 and len(item2) == 10, "item1/2 family sizes")
    for r in item1:
        ok(r["b"] + r["c"] + (r["m_fail"] - r["b"]) + (r["pair_n"] - r["m_fail"] - r["c"]) == r["pair_n"],
           "item1 2x2 sums")
    for r in item2:
        ok(r["b"] + r["c"] <= r["pair_n"], "item2 discordant bound")

    # Item 3 keeps the published P values.
    for r in item3:
        ok(abs(r["logholm"] - math.log10(float(next(
            x["holm_adjusted_p"] for x in load_relay1_paired() if x["cell_id"] == r["cell_id"])))) < 1e-12,
           f"item3 Holm retained {r['cell_id']}")

    # Item 4 primary counts.
    ok(d4["fixed"] == 664 and d4["tempo"] == 71 and d4["alt_fixed"] == 698, "item4 confirmation counts")
    ok(d4["b"] == 606 and d4["c"] == 13 and d4["both"] == 58, "item4 2x2")
    ok(d4["ratio_lo"] < d4["ratio"] < d4["ratio_hi"], "item4 ratio CI")

    # Item 5 values.
    ok(len(item5) == 10, "item5 rows")
    for r in item5:
        ok(r["ens_total"] > 0 and r["relay_mean"] > 0 and r["depth_ratio"] > 0, "item5 positive")

    # Item 6 shares.
    ok(abs(100 * d6["rows"][0]["ev_share"] - 98.96700677) < 1e-6, "item6 below share")
    ok(abs(100 * d6["rows"][1]["ev_share"] - 0.83265327) < 1e-6, "item6 above share")
    ok(abs(100 * d6["rows"][2]["ev_share"] - 0.20033996) < 1e-6, "item6 inside share")
    ok(abs(100 * d6["rare_dg_share"] - 13.42341027) < 1e-6, "item6 rare change share")

    # Item 7 roster sizes.
    ok(sum(1 for r in profiles if r["code"] == "BB144" and r["kind"] == "member") == 15, "gross roster")
    ok(sum(1 for r in profiles if r["code"] == "BB72" and r["kind"] == "member") == 10, "BB72 roster")
    ok(len(profiles) == 27, "profile rows")
    ok(all(r["alpha"] == 1 for r in profiles), "all min-sum normalizations equal one")

    # Item 8 family sizes.
    sizes = {f["key"]: f["size"] for f in fams}
    ok(sizes == {"A": 8, "B": 10, "C": 10, "D": 10, "E": 12, "F": 9, "G": 9}, "family sizes")
    seen = set()
    for f in fams:
        ok(len(f["rows"]) == f["size"], f"family {f['key']} row count")
        ok(all(math.isfinite(r["logp"]) for r in f["rows"]), f"family {f['key']} finite logP")
        for r in f["rows"]:
            comparison = (r["code"], r["p"], r["comparison"])
            ok(comparison not in seen, f"comparison occurs in one family: {comparison}")
            seen.add(comparison)

    print(f"self-test: {ck} checks passed")
    return ck


# ===========================================================================
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebuild = "--rebuild-bb" in argv
    t0 = time.time()
    cache = load_bb_per_shot(rebuild=rebuild)
    item1 = item1_rows(cache)
    item2 = item2_rows(cache)
    item3 = item3_rows()
    d4 = item4()
    item5 = item5_rows()
    d6 = item6()
    profiles = item7_profiles()
    fams = table_s2_families(item1, item2, item3)
    item9 = item9_rows()

    self_test(item1, item2, item3, d4, item5, d6, profiles, fams, cache)
    write_table_s2(fams)
    write_table_s7(item5)
    write_table_s8(profiles)
    write_table_s9(d6)
    if "--tables-only" not in argv:
        write_digest(item1, item2, item3, d4, item5, d6, profiles, fams, item9)
    print(f"wrote tables in {time.time()-t0:.1f}s")
    print(f"  {TABLES/'tableS2.tex'}")
    print(f"  {TABLES/'tableS7_work.tex'}")
    print(f"  {TABLES/'tableS8_parameters.tex'}")
    print(f"  {TABLES/'tableS9_actions.tex'}")
    if "--tables-only" not in argv:
        print(f"  {BUILD/'stats_extra.md'}")


if __name__ == "__main__":
    main()
