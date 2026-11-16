#!/usr/bin/env python3
"""Read completed first-paper arrays; no decoder imports, execution, or fitting.

The manifest selects the main endpoint: strict failure or legacy observable
mismatch. Both are reported separately. Ideal parallel depth is not wall latency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
from scipy.stats import beta, binomtest

SCHEMA = 'sgam_first_paper_summary_v1'
ENDPOINTS = {'observable_mismatch': 'observable_mismatch_including_invalid_hard_decisions',
             'strict_failure': 'invalid_or_valid_logical_mismatch'}
DEFAULT_COMPARISONS = [('SGAM', x) for x in ('SGAM-off', 'Mem', 'DMem-warm', 'BP_OSD')]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def logical_codes(bits):
    bits = np.asarray(bits)
    if bits.ndim == 1:
        require(bits.dtype.kind in 'ui', 'logical codes must be unsigned/integer')
        require(np.all(bits >= 0), 'negative logical code')
        return bits.astype(np.uint64)
    require(bits.ndim == 2 and 0 < bits.shape[1] <= 63, 'logical bits shape')
    require(bits.dtype.kind in 'bui' and np.all((bits == 0) | (bits == 1)), 'logical bits must be binary')
    return np.sum(bits.astype(np.uint64) * (np.uint64(1) << np.arange(bits.shape[1], dtype=np.uint64)), axis=1)


def rate_interval(errors, shots):
    require(type(errors) is int and type(shots) is int and 0 <= errors <= shots and shots > 0, 'invalid binomial counts')
    p = errors / shots
    z = 1.959963984540054
    den = 1 + z*z/shots
    center = (p + z*z/(2*shots)) / den
    half = z * math.sqrt(p*(1-p)/shots + z*z/(4*shots*shots)) / den
    return dict(rate=p, lower_95=max(0., center-half), upper_95=min(1., center+half),
                interval_method='Wilson_two_sided_95',
                zero_one_sided_upper_95=-math.expm1(math.log(.05)/shots) if errors == 0 else None)


def numeric_nonfinite_mask(arm):
    # Historical numeric_failure rows were admitted only when physically invalid.
    # New rows record representation independently from actual correction success.
    n = len(arm['shot_id'])
    mask = np.asarray(arm.get('numeric_nonfinite', arm.get('numeric_failure', np.zeros(n, dtype=bool))))
    require(mask.shape == (n,) and mask.dtype == np.bool_, 'numeric_nonfinite must be a bool mask')
    return mask


def check_arm(arm, shot_ids, obs_count=None, *, require_prior_cost=False):
    require(np.asarray(shot_ids).ndim == 1 and np.asarray(shot_ids).dtype.kind in 'ui', 'sample IDs invalid')
    n = len(shot_ids)
    require(np.array_equal(arm['shot_id'], shot_ids), 'arm/sample shot identity mismatch')
    pred = np.asarray(arm.get('predicted', arm.get('logical_code')))
    if obs_count is not None and pred.ndim == 2:
        require(pred.shape == (n, obs_count), 'prediction width differs from truth')
    codes = logical_codes(pred)
    valid = np.asarray(arm['valid'])
    require(codes.shape == valid.shape == (n,) and valid.dtype == np.bool_, 'prediction/valid shapes or dtype')
    it = np.asarray(arm['iterations'])
    require(it.shape == (n,) and it.dtype.kind in 'iu', 'actual integer iterations required')
    require(np.all(it >= -1), 'unknown iterations must use -1')
    seconds = np.asarray(arm['decoder_seconds'])
    require(seconds.shape == (n,) and np.all(np.isfinite(seconds)) and np.all(seconds >= 0), 'invalid API time')
    quality = np.asarray(arm['prior_cost'])
    require(quality.shape == (n,), 'quality shape differs')
    if require_prior_cost:
        require(np.all(np.isfinite(quality[valid])), 'valid candidate quality must be finite')
    numeric_nonfinite_mask(arm)
    if 'executed' in arm:
        require(np.asarray(arm['executed']).shape == (n,) and np.asarray(arm['executed']).dtype == np.bool_, 'executed mask must be bool')
    return codes


def select_minprior(arms, members):
    """Fixed member order resolves ties; all-invalid uses the first raw output."""
    require(len(members) > 0 and len(members) == len(set(members)), 'unique nonempty ensemble roster required')
    first = arms[members[0]]
    ids = np.asarray(first['shot_id'])
    for name in members:
        check_arm(arms[name], ids, require_prior_cost=True)
        require(np.all(np.asarray(arms[name]['iterations']) >= 0), 'ensemble iterations cannot be unknown')
    valid = np.stack([arms[name]['valid'] for name in members])
    quality = np.stack([arms[name]['prior_cost'] for name in members])
    winner = np.argmin(np.where(valid, quality, np.inf), axis=0)
    any_valid = valid.any(axis=0)
    winner = np.where(any_valid, winner, 0)
    col = np.arange(len(ids))
    pred = np.stack([logical_codes(arms[name].get('predicted', arms[name].get('logical_code'))) for name in members])
    its = np.stack([arms[name]['iterations'] for name in members])
    seconds = np.stack([arms[name]['decoder_seconds'] for name in members])
    # API sum includes all executed branches; no unsupported max-time latency claim.
    return dict(shot_id=ids.copy(), logical_code=pred[winner, col], valid=any_valid,
                iterations=its.sum(axis=0), ideal_parallel_iterations=its.max(axis=0),
                decoder_seconds=seconds.sum(axis=0), prior_cost=quality[winner, col],
                numeric_nonfinite=np.stack([numeric_nonfinite_mask(arms[name]) for name in members])[winner, col],
                selected_member=winner, member_count=len(members))


def metrics(arm, truth, primary_endpoint='observable_mismatch'):
    require(primary_endpoint in ENDPOINTS, 'unknown primary endpoint')
    truth = np.asarray(truth)
    ids = np.asarray(arm['shot_id'])
    require(len(ids) > 0, 'cannot summarize empty dataset')
    codes = check_arm(arm, ids, truth.shape[1] if truth.ndim == 2 else None)
    target = logical_codes(truth)
    require(target.shape == codes.shape, 'truth length mismatch')
    wrong = codes != target
    valid = np.asarray(arm['valid'])
    n = len(ids)
    strict = ~valid | wrong
    primary = strict if primary_endpoint == 'strict_failure' else wrong
    numeric = numeric_nonfinite_mask(arm)
    it = np.asarray(arm['iterations'])
    known = it >= 0
    secs = np.asarray(arm['decoder_seconds'])
    result = dict(shots=n, primary_endpoint=primary_endpoint, errors=int(primary.sum()),
                  observable_errors=int(wrong.sum()), observable_rate=float(wrong.mean()),
                  numeric_nonfinite_shots=int(numeric.sum()), numeric_nonfinite_rate=float(numeric.mean()),
                  numeric_failures=int((numeric & strict).sum()), numeric_failure_rate=float((numeric & strict).mean()),
                  numeric_nonfinite_valid_shots=int((numeric & valid).sum()),
                  numeric_nonfinite_invalid_shots=int((numeric & ~valid).sum()),
                  numeric_nonfinite_valid_correct_shots=int((numeric & valid & ~wrong).sum()),
                  numeric_nonfinite_valid_logical_errors=int((numeric & valid & wrong).sum()),
                  invalid=int((~valid).sum()),
                  valid_logical=int((valid & wrong).sum()), invalid_logical=int((~valid & wrong).sum()),
                  invalid_correct=int((~valid & ~wrong).sum()),
                  strict=int(strict.sum()), **rate_interval(int(primary.sum()), n),
                  total_iterations=int(it.sum()) if known.all() else None,
                  mean_iterations=float(it.mean()) if known.all() else None,
                  p99_iterations=float(np.quantile(it, .99)) if known.all() else None,
                  unknown_iteration_shots=int((~known).sum()),
                  total_decoder_seconds=float(secs.sum()), mean_decoder_seconds=float(secs.mean()),
                  p99_decoder_seconds=float(np.quantile(secs, .99)),
                  decoder_seconds_scope='sum of member API times' if 'member_count' in arm else 'single decoder API')
    result['strict_rate'] = result['strict'] / n
    for key,value in rate_interval(int(wrong.sum()), n).items():
        result['observable_'+key] = value
    depth = np.asarray(arm.get('ideal_parallel_iterations', it))
    require(depth.shape == (n,), 'depth shape differs')
    result.update(mean_ideal_parallel_iterations=float(depth.mean()) if np.all(depth >= 0) else None,
                  p99_ideal_parallel_iterations=float(np.quantile(depth, .99)) if np.all(depth >= 0) else None)
    if 'executed' in arm:
        result.update(new_native_returns=int(np.asarray(arm['executed']).sum()), reused_returns=int((~np.asarray(arm['executed'])).sum()))
    return result


def paired_counts(a, b, truth, primary_endpoint='observable_mismatch'):
    require(primary_endpoint in ENDPOINTS, 'unknown primary endpoint')
    require(np.array_equal(a['shot_id'], b['shot_id']), 'paired IDs differ')
    y = logical_codes(truth)
    ea = check_arm(a, a['shot_id']) != y
    eb = check_arm(b, b['shot_id']) != y
    if primary_endpoint == 'strict_failure':
        ea = ea | ~np.asarray(a['valid'])
        eb = eb | ~np.asarray(b['valid'])
    return dict(shots=len(y), neither_error=int((~ea & ~eb).sum()),
                method_only_error=int((ea & ~eb).sum()), reference_only_error=int((~ea & eb).sum()),
                both_error=int((ea & eb).sum()))


def paired_result(counts):
    n = counts['shots']; a = counts['method_only_error']; b = counts['reference_only_error']
    require(n > 0 and sum(counts[k] for k in ('neither_error', 'method_only_error', 'reference_only_error', 'both_error')) == n, 'invalid paired table')
    e1 = a + counts['both_error']; e2 = b + counts['both_error']
    p = float(binomtest(a, a+b, .5, alternative='two-sided').pvalue) if a+b else 1.
    diff = (a-b)/n
    # Two discordant-cell probabilities share one paired multinomial sample.
    # Bonferroni 97.5% CP marginals give a conservative joint 95% RD interval.
    def bounds(k):
        return (float(beta.ppf(.0125, k, n-k+1)) if k else 0.,
                float(beta.ppf(.9875, k+1, n-k)) if k < n else 1.)
    al, au = bounds(a); bl, bu = bounds(b)
    return dict(counts, method_errors=e1, reference_errors=e2,
                rate_difference=diff, rate_ratio=e1/e2 if e2 else None,
                paired_difference_cp_bonferroni95=[max(-1., al-bu), min(1., au-bl)],
                difference_interval_method='paired discordant-cell Bonferroni Clopper-Pearson; not family simultaneous',
                mcnemar_exact_two_sided_p=p, p_underflow=(p == 0.))


def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    require(values.ndim == 1 and np.all(np.isfinite(values)) and np.all((values >= 0) & (values <= 1)), 'invalid p values')
    order = np.argsort(values, kind='stable')
    out = np.empty(len(values)); floor = 0.
    for j, index in enumerate(order):
        floor = max(floor, min(1., float(values[index])*(len(values)-j)))
        out[index] = floor
    return out.tolist()


def strict_cutoff_supported(config, name):
    if config.get('kind') == 'standalone':
        return True
    kw = config.get('kwargs', {})
    return (name == 'DMem-warm' and config.get('kind') == 'relay' and
            type(kw.get('num_sets')) is int and kw['num_sets'] == 1 and
            type(kw.get('stop_nconv')) is int and kw['stop_nconv'] == 1 and
            kw.get('stopping_criterion') == 'nconv')


def convergence(arm, budgets, strict_cutoff_truth=None):
    """First-valid survival; optional strict cutoff for confirmed first-valid paths.

    No intermediate hard decisions or observable-only cutoff LER are inferred.
    """
    it = np.asarray(arm['iterations']); valid = np.asarray(arm['valid'])
    require(np.all(it >= 0), 'cannot derive convergence with unknown work')
    n = len(it)
    rows = [dict(budget=int(b), unconverged=int((~valid | (it > b)).sum()),
                 unconverged_rate=float((~valid | (it > b)).mean()), shots=n) for b in budgets]
    if strict_cutoff_truth is not None:
        wrong = check_arm(arm, arm['shot_id']) != logical_codes(strict_cutoff_truth)
        for row in rows:
            failures = ~valid | (it > row['budget']) | wrong
            row.update(strict_failures_at_budget=int(failures.sum()),
                       strict_failure_rate_at_budget=float(failures.mean()))
    return rows


def _load_npz(path, fields=None):
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), 'duplicate NPZ names')
        names = data.files if fields is None else [k for k in data.files if k in fields]
        return {k: data[k] for k in names}


def _digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _load_arm(folder, sample_ids):
    chunks=[]; end=0
    for path in sorted(Path(folder).glob('*.npz')):
        require(path.stem.isdecimal() and int(path.stem) == end, 'missing/noncontiguous arm block: '+str(path))
        receipt = path.with_suffix('.json')
        require(receipt.is_file(), 'missing block receipt')
        meta = json.loads(receipt.read_text())
        require(meta.get('npz_sha256') == _digest(path), 'block hash differs: '+str(path))
        data = _load_npz(path, {'shot_id', 'predicted', 'logical_code', 'valid', 'iterations',
                                'decoder_seconds', 'prior_cost', 'executed', 'numeric_failure', 'numeric_nonfinite'})
        count = len(data['shot_id'])
        data['numeric_nonfinite'] = numeric_nonfinite_mask(data)
        data.pop('numeric_failure', None)
        require(count > 0 and end+count <= len(sample_ids), 'unexpected arm block length')
        require(np.array_equal(data['shot_id'], sample_ids[end:end+count]), 'sample/block IDs differ')
        chunks.append(data); end += count
    require(end == len(sample_ids), 'incomplete arm output: '+str(folder))
    fields = set(chunks[0])
    require(all(set(c) == fields for c in chunks), 'block fields differ')
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in fields}


def _write_json(path, value):
    path = Path(path); tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    payload=json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    with tmp.open('x') as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def _write_csv(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    path=Path(path); tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('x', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def finalize(manifest, output_root):
    """Re-read all committed blocks and produce self-contained scientific tables.

    Requires cells/<id>/samples.npz (shot_id, truth); block names are row offsets.
    The caller must finish all phases before calling. Existing summary files are
    derived artifacts and can be atomically recomputed from the same raw arrays.
    """
    primary_endpoint=manifest.get('primary_endpoint','observable_mismatch')
    require(primary_endpoint in ENDPOINTS, 'unknown primary endpoint')
    nonfinite_policy=manifest.get('nonfinite_outcome_policy')
    require(nonfinite_policy in (None,'hard_decision'), 'unsupported nonfinite outcome policy')
    require(nonfinite_policy is None or primary_endpoint=='strict_failure',
            'hard_decision nonfinite policy requires strict primary endpoint')
    root=Path(output_root); rows=[]; ccdf=[]; pairing={}; grouped={}; pending_keys=set()
    deferred=manifest.get('deferred_arms', [])
    require(isinstance(deferred,list) and len(deferred)==len(set(deferred)) and
            all(isinstance(x,str) and x for x in deferred), 'deferred_arms must be explicit unique names')
    deferred=set(deferred)
    comparisons=manifest.get('summary_comparisons', DEFAULT_COMPARISONS)
    for cell in manifest['cells']:
        folder=root/'cells'/cell['id']
        samples=_load_npz(folder/'samples.npz', {'shot_id', 'truth'})
        ids=samples['shot_id']; truth=samples['truth']
        require(len(ids)==cell['shots'] and len(np.unique(ids))==len(ids), 'sample count or IDs differ')
        require(not deferred.intersection(a['id'] for a in cell['arms']), 'deferred arm still scheduled')
        arms={a['id']:_load_arm(folder/'arms'/a['id'],ids) for a in cell['arms']}
        configs={a['id']:a for a in cell['arms']}
        ensemble=cell.get('ensemble')
        if ensemble:
            require(ensemble['id'] not in arms and ensemble['id'] not in deferred, 'ensemble ID aliases a native/deferred arm')
            arms[ensemble['id']]=select_minprior(arms,ensemble['members'])
        phase=cell['phase'];require(phase in ('accuracy','timing'), 'unknown phase')
        cohort=cell.get('cohort',cell.get('group','default'))
        common=dict(cell_id=cell['id'],n=cell['n'],p=cell['p'],phase=phase,cohort=cohort,seed=cell.get('seed'))
        for name,arm in arms.items():
            require(not np.any(numeric_nonfinite_mask(arm) & arm['valid']) or nonfinite_policy=='hard_decision',
                    'valid nonfinite output requires explicit hard_decision policy')
            record=dict(common,method=name,**metrics(arm,truth,primary_endpoint));rows.append(record)
            key=(cell['n'],cell['p'],phase,cohort,name)
            grouped.setdefault(key,[]).append((arm,truth))
            kind=configs.get(name,{}).get('kind','')
            # Only explicit first-valid single trajectories support this curve.
            first_valid=configs.get(name,{}).get('first_valid_stopping',name in ('BP','Mem','DMem','DMem-warm','SGAM','SGAM-off'))
            if phase=='accuracy' and math.isclose(cell['p'],.004,rel_tol=0,abs_tol=1e-12) and first_valid:
                cap=configs[name].get('cap',configs[name].get('total_cap',10000))
                budgets=sorted(set([0,1,2,5,10,20,50,80,100,200,500,1000,2000,3000,5000,int(cap)]))
                for item in convergence(arm,[b for b in budgets if b<=cap],
                        strict_cutoff_truth=truth if strict_cutoff_supported(configs.get(name,{}),name) else None):
                    ccdf.append(dict(common,method=name,**item))
        if phase=='accuracy' and math.isclose(cell['p'],.004,rel_tol=0,abs_tol=1e-12):
            pairs=list(comparisons)
            if ensemble:
                pairs.append((ensemble['id'],cell.get('relay_arm','Relay')))
            for pair in pairs:
                method,reference=pair
                key=(cell['n'],method,reference,cohort)
                if method not in arms or reference not in arms:
                    if ((method in arms and reference in deferred) or
                            (reference in arms and method in deferred)):
                        pending_keys.add(key)
                    continue
                cnt=paired_counts(arms[method],arms[reference],truth,primary_endpoint)
                if key not in pairing:pairing[key]=dict(cnt)
                else:
                    for k,v in cnt.items():pairing[key][k]+=v
    pooled=[]
    for (n,p,phase,cohort,name),pieces in grouped.items():
        # Global IDs may repeat between RNG seeds; concatenate only for statistics,
        # not for physical identity or matching across cells.
        fields=set(pieces[0][0]) - {'member_count'}
        joined={k:np.concatenate([x[k] for x,_ in pieces]) for k in fields}
        if 'member_count' in pieces[0][0]:joined['member_count']=pieces[0][0]['member_count']
        result=metrics(joined,np.concatenate([y for _,y in pieces]),primary_endpoint)
        pooled.append(dict(n=n,p=p,phase=phase,cohort=cohort,method=name,replicates=len(pieces),**result))
    paired=[]
    for (n,method,reference,cohort),counts in pairing.items():
        paired.append(dict(n=n,p=.004,cohort=cohort,method=method,reference=reference,
                           primary_endpoint=primary_endpoint,**paired_result(counts)))
    expected=manifest.get('summary_expected_comparisons',10)
    pending=[dict(n=n,p=.004,cohort=cohort,method=method,reference=reference,
                  status='pending_deferred_arm',shots=None,method_errors=None,reference_errors=None,
                  rate_difference=None,rate_ratio=None,mcnemar_exact_two_sided_p=None,
                  holm_adjusted_p=None,holm_reject_005=None)
             for n,method,reference,cohort in sorted(pending_keys)]
    require(len(paired)+len(pending)==expected,
            f'expected {expected} planned paired comparisons, got {len(paired)} actual and {len(pending)} deferred')
    # Missing tests consume family slots conservatively; 1 is only an internal
    # Holm padding value, never a measured p-value or result of a missing run.
    adjusted=holm([x['mcnemar_exact_two_sided_p'] for x in paired]+[1.]*len(pending))
    for row,adj in zip(paired,adjusted[:len(paired)]):
        row.update(holm_family_size=expected,holm_pending_family_members=len(pending),
                   holm_adjusted_p=adj,holm_reject_005=adj<.05)
    summary=dict(schema=SCHEMA,complete=True,paper_experiment_complete=not deferred,
                 completion_scope='declared non-deferred arms only' if deferred else 'all declared arms',
                 deferred_arms=sorted(deferred),pending_comparisons=pending,
                 holm_planned_family_size=expected,holm_deferred_padding_value=1. if pending else None,
                 primary_endpoint=primary_endpoint,endpoint=ENDPOINTS[primary_endpoint],
                 nonfinite_outcome_policy=nonfinite_policy,
                 failure_definition=('invalid plus valid logical mismatch; nonfinite posterior alone does not determine failure'
                     if primary_endpoint=='strict_failure' else 'observable mismatch including invalid raw hard decisions'),
                 numeric_failure_scope='nonfinite output AND strict failure; determined with truth in summary',
                 numeric_nonfinite_scope='recorded representation anomaly independent of physical validity; selected member for derived ensemble',
                 observable_scope='raw observable mismatch diagnostic; invalid hard decisions are not accepted corrections',
                 raw_rates='per shot; no per-round conversion',
                 timing_scope='isolated timing phase is separate from accuracy queue API times',
                 ideal_depth_scope='max actual member iterations; model, not wall latency',
                 strict_cutoff_scope='first-valid standalone or verified DMem-warm single-set nconv=1 only; invalid or iterations above budget or observable mismatch',
                 cells=rows,pooled=pooled,paired=paired)
    _write_json(root/'summary.json',summary)
    _write_csv(root/'summary.csv',pooled)
    _write_json(root/'paired.json',paired)
    _write_json(root/'paired-pending.json',pending)
    _write_csv(root/'convergence.csv',ccdf)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    finalize(json.loads(args.manifest.read_text()),args.output)


if __name__=='__main__':
    main()
