"""Read-only raw-data supplements to manuscript.data.paperdata.

The BB loader extracts only saved inputs/returns into the system temporary
folder. It never imports a decoder. All plotted aggregates are cross-checked
against paperdata before return; archive and per-block checksums are verified.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
import paperdata as pd


def bb_single_path_caps():
    """Configured iteration limits from structured protocol and Relay1 manifest."""
    path=ROOT/'data/bb/provenance/relay1/manifest.json'
    manifest=json.loads(path.read_text())
    caps={arm['cap'] for cell in manifest['cells'] for arm in cell['arms']}
    assert len(caps)==1 and next(iter(caps))>0
    return {'TEMPO-BP': (pd.SINGLE_CAP,pd.BUDGET_SOURCE),
            'Relay-BP-1': (next(iter(caps)),str(path.relative_to(ROOT)))}


def _sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _checked_npz(path):
    receipt = json.loads(Path(path).with_suffix('.json').read_text())
    assert _sha(path) == receipt['npz_sha256'], f'Raw block checksum: {path}'
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ('shot_id', 'truth', 'valid', 'iterations', 'predicted') if k in z}, receipt


def _bb_selected_member(name, code, relay):
    prefix = ('server/results/sgam-bb-relay1-formal-20261109-v1/cells/' if relay else
              'results/sgam-first-paper-v5-20261030-recovery1/cells/')
    if not name.startswith(prefix + code + '-'):
        return False
    tail = name[len(prefix):]
    cell, _, rest = tail.partition('/')
    if 'timing' in cell or (not relay and 'ensemble' in cell):
        return False
    if not name.endswith(('.npz', '.json')):
        return False
    if relay:
        return rest in ('samples.npz', 'samples.json') or rest.startswith('arms/Relay1/')
    return (rest in ('samples.npz', 'samples.json') or rest.startswith('arms/SGAM/')
            or rest.startswith('arms/DMem-warm/')
            or ('single' in cell and rest.startswith('arms/BP/')))


def _bb_extract(archive, dest, code, relay):
    """Stream selected regular files; never extract links or traverse paths."""
    import zstandard
    with archive.open('rb') as raw:
        reader = raw if relay else zstandard.ZstdDecompressor().stream_reader(raw)
        with tarfile.open(fileobj=reader, mode='r|gz' if relay else 'r|') as tf:
            for member in tf:
                if member.isfile() and _bb_selected_member(member.name, code, relay):
                    assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                    target = dest / member.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as source, target.open('wb') as output:
                        shutil.copyfileobj(source, output)
        if not relay:
            reader.close()


def _bb_load_cell(folder, method):
    sample_name = 'samples.npz'
    samples, _ = _checked_npz(folder / sample_name)
    arm = pd.METHOD_KEY[method]
    parts = {k: [] for k in ('shot_id', 'valid', 'iterations', 'predicted')}
    metadata = None
    for block in sorted((folder / 'arms' / arm).glob('*.npz')):
        values, receipt = _checked_npz(block)
        if metadata is None:
            metadata = receipt['identity']['cell']
        assert receipt['identity']['cell'] == metadata
        for k in parts:
            parts[k].append(values[k])
    assert metadata is not None, f'No saved blocks: {folder}/{arm}'
    result = {k: np.concatenate(v) for k, v in parts.items()}
    assert np.array_equal(result['shot_id'], samples['shot_id']), f'Shot order: {folder}/{arm}'
    result['correct'] = np.all(result.pop('predicted') == samples['truth'], axis=1)
    assert len(result['shot_id']) == metadata['shots']
    assert np.all(result['iterations'] >= 0)
    return result, metadata


def bb_single_path_raw(code='BB144'):
    """Load the published gross-code saved-return supplement.

    The NPZ hash and source archive identities are verified before loading.
    Means, linear P99 quantiles, total/invalid/wrong-class counts and saved
    convergence budgets are checked against paperdata for each actual cohort.
    """
    evidence = ROOT / 'data/bb/saved-returns'
    cache = evidence / f'{code}-single-path.npz'
    info = json.loads(cache.with_suffix('.json').read_text())
    assert info['schema'] == 2 and info['sha256'] == _sha(cache)
    expected = dict((line.split()[1], line.split()[0])
                    for line in (ROOT / 'data/bb/raw/SHA256SUMS').read_text().splitlines())
    for name, identity in info['archives'].items():
        assert identity['sha256'] == expected[name], name
    pooled = {}
    with np.load(cache, allow_pickle=False) as z:
        for r in info['records']:
            key = (r['p'], r['method'])
            item = pooled.setdefault(key, dict(parts=[], source=[]))
            item['parts'].append({k: z[f"{r['index']}:{k}"] for k in ('shot_id','valid','iterations','correct')})
            item['source'].append(r['source'])
    api = pd.bb_accuracy()
    out = {}
    for (p, method), item in pooled.items():
        values = {k: np.concatenate([a[k] for a in item['parts']]) for k in item['parts'][0]}
        cell = api[code, p, method]
        valid, correct, it = values['valid'], values['correct'], values['iterations']
        assert len(it) == cell.shots, (code,p,method,'shots')
        assert int((~valid).sum()) == cell.invalid
        assert int((valid & ~correct).sum()) == cell.valid_logical
        assert int((~(valid & correct)).sum()) == cell.failures
        assert np.isclose(it.mean(), cell.mean_depth, rtol=0, atol=1e-9)
        assert np.isclose(np.quantile(it, .99), cell.p99_depth, rtol=0, atol=1e-8)
        values.update(source='; '.join(item['source']), cohort=cell.cohort)
        out[p, method] = values
    centre = pd.BB_P[len(pd.BB_P)//2]
    for method in ('BP','TEMPO-BP','Relay-BP-1'):
        budgets = {}
        for (c,m,seed), rows in pd.bb_convergence().items():
            if (c,m) == (code,method):
                for budget, count, strict, shots in rows:
                    n,k = budgets.get(budget,(0,0)); budgets[budget]=(n+shots,k+count)
        values=out[centre,method]
        for budget,(shots,count) in budgets.items():
            actual=int(np.sum(~values['valid'] | (values['iterations'] > budget)))
            assert (len(values['iterations']),actual)==(shots,count), (method,budget,actual,count)
    return out


# -----------------------------------------------------------------------------
"""Saved graph metadata for Table 1."""
import io
import json
import tarfile
from functools import lru_cache
from pathlib import Path
import numpy as np

_TABLE_ROOT = Path(__file__).resolve().parents[2]


def _table_archive_json(archive, wanted):
    result = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name in wanted:
                result[member.name] = json.load(stream.extractfile(member))
                if result.keys() >= wanted:
                    break
    assert result.keys() >= wanted, (archive, wanted - result.keys())
    return result


@lru_cache(None)
def table_code_shapes():
    """Detector/fault dimensions from saved input metadata, checked against O and n/k/T.

    The BB archive's structure banks are the same fixed detector graphs used in
    the accuracy runs. Only their H/O/manifest files are read, never a decoder.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    import paperdata as pd
    out = {}
    for code in ("LP20", "Kasai-96"):
        folder = pd.CODES[code].folder
        base = _TABLE_ROOT / "data" / folder / "raw"
        cells = json.loads((base / "combined-CELL-MAP.json").read_text())["cells"]
        center = pd.reused_centres()[code]
        selected = next(c for c in cells if c["code"] == pd.CODES[code].data_key
                        and pd.pkey(c["p"]) == center)
        member = selected["archive_raw_cell"] + "/inputs-ready.json"
        archive = base / f"{folder}-transfer-complete.tar.gz"
        data = _table_archive_json(archive, {member})[member]
        out[code] = _table_checked_shape(code, data, f"{archive.relative_to(_TABLE_ROOT)}::{member}")
    code = "Coset-128"
    archive = _TABLE_ROOT / "data/coset128/raw/coset128-complete.tar.gz"
    center = sorted(pd.transfer_points(code))[len(pd.transfer_points(code)) // 2]
    found = []
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name.endswith("inputs-ready.json"):
                data = json.load(stream.extractfile(member))
                spec = data.get("spec", {})
                if spec.get("stage") == "formal" and pd.pkey(spec["p"]) == center:
                    found.append((member.name, data))
    assert len(found) == 1, [(m, d["spec"]) for m, d in found]
    member, data = found[0]
    out[code] = _table_checked_shape(code, data, f"{archive.relative_to(_TABLE_ROOT)}::{member}")
    code = "Mitten-540"
    center = sorted(pd.transfer_points(code))[len(pd.transfer_points(code)) // 2]
    found = []
    for path in (_TABLE_ROOT / "data/mitten/provenance/cells").glob("formal-*/inputs-ready.json"):
        data = json.loads(path.read_text())
        if pd.pkey(data["spec"]["p"]) == center:
            found.append((path, data))
    assert len(found) == 1
    path, data = found[0]
    out[code] = _table_checked_shape(code, data, str(path.relative_to(_TABLE_ROOT)))
    # Stream the compressed archive without extracting unrelated raw results.
    import subprocess
    archive = _TABLE_ROOT / "data/bb/raw/sgam-first-paper-v5-20261030-complete.tar.zst"
    wanted = {}
    for code in ("BB72", "BB144"):
        prefix = f"repo/tmp/bb_ablation/banks/{code}-X-p004/structure_member_selection/"
        for field in ("H", "O"):
            wanted[prefix + field + ".npz"] = (code, field)
    arrays = {}
    process = subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as stream:
            for member in stream:
                if member.name in wanted:
                    with np.load(io.BytesIO(stream.extractfile(member).read()), allow_pickle=False) as d:
                        arrays[wanted[member.name]] = tuple(map(int, d["shape"]))
                    if len(arrays) == len(wanted):
                        break
    finally:
        process.stdout.close()
        process.terminate()
        process.wait()
    assert len(arrays) == len(wanted), arrays
    for code in ("BB72", "BB144"):
        h, o = arrays[(code, "H")], arrays[(code, "O")]
        n, k, _ = map(int, pd.CODES[code].params.strip("[]").split(","))
        assert h[1] == o[1] and o[0] == k
        assert h[0] == (n // 2) * (pd.CODES[code].rounds + 1)
        src = next(m for m, v in wanted.items() if v == (code, "H"))
        out[code] = dict(detectors=h[0], fault_mechanisms=h[1], source=f"{archive.relative_to(_TABLE_ROOT)}::{src}")
    return out


def _table_checked_shape(code, data, source):
    import paperdata as pd
    h, o = data["H_shape"], data["O_shape"]
    meta, spec = data["circuit_metadata"], data["spec"]
    n, k = map(int, pd.CODES[code].params.strip("[]").split(",")[:2])
    assert h[0] == meta["num_detectors"]
    assert h[1] == o[1] and o[0] == k == meta["num_observables"]
    assert meta["n"] == n and meta["k"] == k
    assert spec["rounds"] == pd.CODES[code].rounds
    return dict(detectors=h[0], fault_mechanisms=h[1], source=source)


# -----------------------------------------------------------------------------
"""Read-only Fig. 4 mechanism loaders; no decoder imports or executions.

The benchmark panels use paperdata directly. These two mechanism experiments
are outside its benchmark API and are checked against their structured receipts.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]


def fig4_escape():
    """Empirical survival, restricted to the saved hard-syndrome stratum.

    Hard means more than 100 iterations in the initial screening run, exactly
    as in the generating escape.py. No fitted rate or tail model is used.
    """
    path = ROOT / "research/mechanism/out/escape_bb144_N40000_H400_R128.npz"
    with np.load(path, allow_pickle=False) as d:
        t, valid = d["T"].copy(), d["V"].copy()
        selected, initial = d["sel"].copy(), d["it0"].copy()
        assert t.shape == valid.shape and t.shape[0] == selected.size == initial.size
        assert np.array_equal(initial, d["it_all"][selected])
        assert np.array_equal(d["valid0"], d["valid_all"][selected])
        assert int(d["N0"]) == d["it_all"].size
        assert int(d["n_hard_total"]) == np.count_nonzero(d["it_all"] > 100)
        hard = np.flatnonzero(initial > 100)
        cap = int(t.max())
        assert np.all(t > 0) and np.all(t[~valid] == cap)
        assert len(np.unique(selected)) == selected.size
        # Twelve evenly spaced quantiles of the cap-censored median escape
        # time. Each syndrome is weighted equally; exact ties sort stably.
        quantiles = np.linspace(0.05, 0.95, 12)
        order = np.argsort(np.median(t[hard], axis=1), kind="stable")
        ranks = np.rint(quantiles * (hard.size - 1)).astype(int)
        examples = hard[order[ranks]]
        assert len(np.unique(examples)) == len(quantiles)
        meta = dict(source=str(path.relative_to(ROOT)), screening_shots=int(d["N0"]),
                    hard_screening_shots=int(d["n_hard_total"]),
                    hard_syndromes=int(hard.size), seeds_per_syndrome=int(t.shape[1]),
                    easy_syndromes_excluded=int(selected.size - hard.size), cap=cap,
                    hard_threshold=100)
    budgets = np.unique(np.r_[1, t[hard].ravel(), cap])
    groups = [("Hard population", -1, -1.0, t[hard].ravel(), valid[hard].ravel())]
    groups += [(f"Syndrome {int(selected[i])}", int(selected[i]), float(q), t[i], valid[i])
               for i, q in zip(examples, quantiles)]
    rows = []
    for label, shot_id, quantile, times, good in groups:
        escaped = np.sort(times[good])
        n = times.size
        remaining = n - np.searchsorted(escaped, budgets, side="right")
        assert np.all(np.diff(remaining) <= 0)
        for budget, k in zip(budgets, remaining):
            rows.append(dict(series=label, syndrome_id=shot_id,
                             selection_quantile=quantile, iterations=int(budget),
                             not_converged=int(k), samples=int(n), survival=float(k / n),
                             shown=bool(k > 0), source=meta["source"]))
    return rows, meta


def fig4_diversity():
    """Return every 100,000-shot nested prefix and verify its receipts.

    The source is the E2b diversity study; its 30 rows are checked against the
    JSON table, the saved nested masks receipt and the exact McNemar record.
    """
    folder = ROOT / "research/loop_gain_population/diversity_100k"
    receipt = json.loads((folder / "validation/output_verification.json").read_text())
    assert receipt["passed"] and receipt["nested_rows_checked"] == 30
    for name in ("manifest.json", "results.json", "nested_curves.csv", "paired_tests.csv"):
        path = folder / "results" / name
        assert _sha(path) == receipt["output_sha256"][name], (name, _sha(path))
    manifest = json.loads((folder / "results/manifest.json").read_text())
    results = json.loads((folder / "results/results.json").read_text())
    spec = manifest["spec"]
    assert results["spec"] == spec
    with (folder / "results/nested_curves.csv").open(newline="") as f:
        raw = list(csv.DictReader(f))
    lookup = {(r["arm"], r["m"]): r for r in results["rows"]}
    assert len(raw) == receipt["nested_rows_checked"] == 2 * spec["members"]
    rows = []
    for r in raw:
        expected = lookup[(r["arm"], int(r["m"]))]
        for key, value in expected.items():
            if isinstance(value, str):
                assert r[key] == value
            else:
                assert np.isclose(float(r[key]), value, rtol=1e-13, atol=1e-15), (key, r[key], value)
        n, k = int(r["shots"]), int(r["failures"])
        assert n == spec["shots"]
        assert k == int(r["not_converged"]) + int(r["wrong_class"])
        assert int(r["cap_per_member"]) == spec["cap_per_member"]
        rows.append(dict(arm=r["arm"], members=int(r["m"]), shots=n, failures=k,
                         rate=k / n, cap_per_member=int(r["cap_per_member"]),
                         source=str((folder / "results/nested_curves.csv").relative_to(ROOT))))
    assert [r["members"] for r in rows if r["arm"] == "diverse"] == list(range(1, spec["members"] + 1))
    assert [r["members"] for r in rows if r["arm"] == "replicas"] == list(range(1, spec["members"] + 1))
    first = [r for r in rows if r["members"] == 1]
    assert first[0]["failures"] == first[1]["failures"]
    with (folder / "results/paired_tests.csv").open(newline="") as f:
        tests = [r for r in csv.DictReader(f) if r["outcome"] == "failures"]
    stats = []
    for r in tests:
        m = int(r["m"])
        b, c, both, neither = (int(r[k]) for k in ("diverse_only", "replicas_only", "both", "neither"))
        assert b + c + both + neither == int(r["shots"]) == spec["shots"]
        assert lookup[("diverse", m)]["failures"] == b + both
        assert lookup[("replicas", m)]["failures"] == c + both
        p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        assert np.isclose(p, float(r["exact_mcnemar_p"]), rtol=1e-12)
        stats.append(dict(members=m, shots=int(r["shots"]),
                          diverse_only=b, replicas_only=c, both=both, neither=neither,
                          exact_mcnemar_p=p, holm_p=p,
                          source=str((folder / "results/paired_tests.csv").relative_to(ROOT))))
    assert len(stats) == 1 and stats[0]["members"] == spec["primary_test"]["m"]
    meta = {k: spec[k] for k in ("shots", "cap_per_member", "members", "p", "code")}
    meta["source"] = str(folder.relative_to(ROOT))
    meta["primary_test"] = spec["primary_test"]
    return rows, stats, meta


# -----------------------------------------------------------------------------
"""Read-only Fig. 5 sources absent from the public paperdata API.

The LP20 BP+OSD cost sample is archived machine data, not a prose value.
"""

import hashlib
import io
import json
import tarfile
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def lp20_osd_cost():
    """Reconstruct the archived cost-stage mean and check every input receipt.

    All cost tasks used one worker.  The archived summary explicitly records
    ``time_scope=single_worker_timing``; the run-level worker count applies to
    locator/pilot stages, not this dedicated cost stage.  Individual NPZs are
    read in memory, without extracting or modifying the original archive.
    """
    evidence = ROOT / 'data/lp20/osd-cost'
    source = json.loads((evidence / 'source.json').read_text())
    packed = {}
    for relative, expected_sha256 in source['original_member_sha256'].items():
        blob = (evidence / relative).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == expected_sha256, relative
        packed[relative] = blob
    summary = json.loads(packed['summary.json'])
    completed = json.loads(packed['completed.json'])
    spec = summary['spec']
    assert spec['stage'] == spec['scope'] == 'cost'
    assert completed['spec'] == spec
    rows = [r for r in summary['rows'] if r['arm'] == 'BP_OSD' and r['seed'] == 'pooled']
    assert len(rows) == 1
    row = rows[0]
    assert row['time_scope'] == 'single_worker_timing'
    assert row['stage'] == 'cost' and row['p'] == spec['p']
    seconds, shot_ids, sources = [], [], []
    for name in sorted(n for n in packed if n.endswith('.npz')):
        blob = packed[name]
        receipt = json.loads(packed[name.removesuffix('.npz') + '.json'])
        assert hashlib.sha256(blob).hexdigest() == receipt['npz_sha256']
        identity = receipt['identity']
        assert identity['cell'] == spec['id'] and identity['phase'] == 'accuracy'
        assert identity['arm']['id'] == 'BP_OSD'
        assert receipt['effective_arm']['effective']['omp_thread_count'] == 1
        with np.load(io.BytesIO(blob), allow_pickle=False) as block:
            assert len(block['shot_id']) == identity['stop'] - identity['start']
            assert np.isfinite(block['decoder_seconds']).all()
            assert (block['decoder_seconds'] > 0).all()
            seconds.extend(block['decoder_seconds'].tolist())
            shot_ids.extend(block['shot_id'].tolist())
        sources.append(str((evidence / name).relative_to(ROOT)))
    seconds = np.asarray(seconds, float)
    assert len(seconds) == row['shots'] == spec['shots_per_seed'] * len(spec['data_seeds'])
    assert len(set(shot_ids)) == len(shot_ids)
    np.testing.assert_allclose(seconds.mean(), row['mean_api_seconds'], rtol=1e-13)
    np.testing.assert_allclose(np.median(seconds), row['median_api_seconds'], rtol=1e-13)
    cost = [r for r in summary['arm_costs'] if r['arm'] == 'BP_OSD']
    assert sum(r['calls'] for r in cost) == len(seconds)
    np.testing.assert_allclose(sum(r['total_api_seconds'] for r in cost), seconds.sum(), rtol=1e-13)
    return dict(code='LP20', p=spec['p'], method='BP+OSD+CS-10', shots=len(seconds),
                mean_seconds=float(seconds.mean()), median_seconds=float(np.median(seconds)),
                scope=row['time_scope'], source='; '.join(sources),
                summary_source=f'{evidence.relative_to(ROOT)}/summary.json [arm=BP_OSD, seed=pooled]',
                seconds=seconds, shot_ids=np.asarray(shot_ids))
