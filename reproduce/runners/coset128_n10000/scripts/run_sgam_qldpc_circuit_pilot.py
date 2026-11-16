#!/usr/bin/env python3
"""BB-aligned circuit X-memory locator, cost check and two-code pilot only.

Fresh isolated outputs; no formal-curve entry, old-run mutation or automatic
retry. Logical truth stays in the coordinator. Native return handling is the
existing first-paper implementation, including original nonfinite evidence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time
import traceback

import numpy as np
from scipy import sparse
from scipy.stats import beta

import run_sgam_first_paper as paper

shared = paper.shared
STOP = False
WORK = None
RESERVE = 40 * 1024**3
MAIN_METHODS = ('BP', 'Mem', 'DMem', 'DMem-warm', 'BP_OSD', 'SGAM', 'Relay', 'SGAM-ensemble')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def status(root, **payload):
    write(root / 'status.json', dict(time=now(), pid=os.getpid(), **payload))


def safe_resources(root, reserve=RESERVE):
    disk = shutil.disk_usage(root).free
    memory = None
    if Path('/proc/meminfo').exists():
        memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                      if line.startswith('MemAvailable:'))
    return disk >= reserve and (memory is None or memory >= reserve), disk, memory


def arms_for(design, stage, replicate, selected=None):
    arms = copy.deepcopy(design['arms'])
    if stage == 'locator':
        arms = [a for a in arms if a['id'] == 'Relay']
    else:
        arms += [dict(id=m['id'], kind='standalone', kwargs=copy.deepcopy(m['kwargs']),
                      cap=m['cap'], parent_id=m['parent_id'], require_prior_cost=True)
                 for m in design['ensemble']['members']]
        if design.get('control') is not None:
            arms.append(copy.deepcopy(design['control']))
    if selected:
        arms = [a for a in arms if a['id'] in selected]
        shared.require({a['id'] for a in arms} == set(selected), 'unknown smoke arm')
    for arm in arms:
        arm['kwargs']['seed'] = replicate
        if arm['kind'] != 'bp_osd':
            arm.update(numeric_failure_policy=paper.RETURNED_POLICY,
                       numeric_failure_endpoint='strict_failure', nonfinite_outcome_policy='hard_decision')
        else:
            # The pinned BB adapter owns its fixed parameters and accepts no kwargs.
            arm['kwargs'] = {}
    return arms


def next_locator_p(observations, target=.05):
    """The p decision uses Relay failure rates alone, with no SGAM input."""
    ordered = sorted(observations, key=lambda row: row['p'])
    shared.require(ordered and len({r['p'] for r in ordered}) == len(ordered), 'unique observed p required')
    below = [r for r in ordered if r['strict_rate'] < target]
    above = [r for r in ordered if r['strict_rate'] > target]
    if not below:
        candidate = ordered[0]['p'] / 2
    elif not above:
        candidate = ordered[-1]['p'] * 2
    else:
        pairs = [(abs(a['p']-b['p']), min(a['p'], b['p']), max(a['p'], b['p']))
                 for a in below for b in above]
        _, low, high = min(pairs)
        candidate = (low + high) / 2
    shared.require(0 < candidate < .25 and candidate not in {r['p'] for r in ordered},
                   'locator cannot choose a new admissible p')
    return float(candidate)


def choose_center(observations, config):
    low, high = config['admissible_relay_strict']
    eligible = [r for r in observations if low <= r['strict_rate'] <= high]
    return None if not eligible else min(eligible, key=lambda r: (abs(r['strict_rate']-config['target_relay_strict']), r['p']))['p']


def cell_spec(design, code, stage, p, *, trial=0, smoke_shots=0):
    if stage == 'locator':
        offset = 64111000 if code['id'] == 'lp20' else 64111500
        seeds = [offset + 10 * trial + i for i in (1, 2)]
        count = design['locator']['shots_per_seed']
        timing = 0
    elif stage == 'cost':
        seeds = [design['adapter_cost_check']['data_seeds'][code['id']]]
        count = design['adapter_cost_check']['shots_per_code']
        timing = 0
    else:
        seeds = design['pilot']['data_seeds'][code['id']]
        count = design['pilot']['shots_per_seed']
        timing = design['pilot']['timing_shots_per_seed']
    if smoke_shots:
        count = smoke_shots
        timing = smoke_shots
    return dict(id=f'{stage}-{code["id"]}-{trial:02d}-p{round(p*10**9):09d}',
                code=code['id'], p=p, rounds=code['rounds'], data_seeds=seeds,
                shots_per_seed=count, timing_per_seed=timing, stage=stage,
                scope='diagnostic_smoke' if smoke_shots else stage)


def prior_context(design, runtime, stage):
    """Admit one explicitly named prior run, with BP_OSD as the only arm change."""
    reference = runtime.get('prior_run')
    if reference is None:
        return None
    shared.require(reference.get('excluded_arms') == ['BP_OSD'], 'only BP_OSD may be excluded on recovery')
    root = Path(reference['root'])
    shared.require(root.is_absolute() and root.is_dir(), 'absolute existing prior root required')
    shared.require((root / 'stopped.json').is_file() and not (root / 'failed.json').exists()
        and shared.read_json(root / 'status.json')['state'] == 'stopped',
        'prior run must be explicitly stopped without an execution failure')
    old_run = shared.read_json(root / 'run.json')
    old_design = shared.read_json(root / 'design.json')
    shared.require(old_run['identity'] == reference['identity'] and
        old_run['design_sha256'] == reference['design_sha256'], 'prior run identity/design pin differs')
    shared.require(old_run['stage'] == stage and stage in ('all', 'locator', 'pilot'), 'prior run stage differs')
    source_design = Path(old_run['design_path'])
    shared.require(shared.digest(source_design) == reference['design_sha256'] and
        shared.read_json(source_design) == old_design, 'prior source design differs from saved design')
    for key in ('schema', 'codes', 'memory_basis', 'xyz', 'noise', 'schedule', 'core',
                'thread_environment', 'workers', 'control', 'ensemble', 'decoder_seed_policy',
                'numerical_policy', 'locator'):
        shared.require(old_design[key] == design[key], 'recovery changed scientific design: ' + key)
    expected = [arm for arm in old_design['arms'] if arm['id'] != 'BP_OSD']
    shared.require(design['arms'] == expected and len(expected) + 1 == len(old_design['arms']),
                   'recovery may only remove the original BP_OSD arm')
    for section, keys in {
        'adapter_cost_check': ('shots_per_code', 'data_seeds'),
        'pilot': ('p', 'shots_per_code', 'replicates', 'shots_per_seed', 'data_seeds',
                  'timing_shots_per_code', 'timing_shots_per_seed'),
    }.items():
        for key in keys:
            shared.require(old_design[section][key] == design[section][key], 'recovery changed sample budget/seed: ' + section + '/' + key)
    shared.require(old_run['runtime']['core'] == runtime['core'] and
        old_run['runtime'].get('block_shots', 16) == runtime.get('block_shots', 16),
        'recovery requires original core and block boundaries')
    return dict(root=root, identity=reference['identity'], design=old_design, run=old_run,
        run_sha256=shared.digest(root / 'run.json'), design_sha256=reference['design_sha256'],
        excluded_arms=reference['excluded_arms'])


def copy_original(source, destination):
    """Copy evidence bytes to a new root; the prior file is never modified."""
    source, destination = Path(source), Path(destination)
    shared.require(source.is_file(), 'missing prior evidence: ' + str(source))
    if destination.exists():
        shared.require(shared.digest(source) == shared.digest(destination), 'conflicting copied evidence')
        return
    with source.open('rb') as stream:
        shared.atomic(destination, lambda target: shutil.copyfileobj(stream, target))


def prior_cell(prior, spec):
    if prior is None:
        return None
    directory = prior['root'] / spec['id']
    if not directory.exists():
        return None
    ready = shared.read_json(directory / 'inputs-ready.json')
    shared.require(ready['spec'] == spec, 'prior cell physical/sample specification differs')
    return directory


def reuse_completed_cell(root, identity, spec, prior, progress):
    source = prior_cell(prior, spec)
    if source is None or not (source / 'completed.json').exists():
        return None
    completed = shared.read_json(source / 'completed.json')
    summary = shared.read_json(source / 'summary.json')
    shared.require(completed['run_identity'] == prior['identity'] and completed['spec'] == spec
        and summary['spec'] == spec, 'prior completed cell binding differs')
    excluded = set(prior['excluded_arms'])
    filtered = copy.deepcopy(summary)
    for key in ('rows', 'convergence', 'arm_costs'):
        filtered[key] = [row for row in summary[key] if row['arm'] not in excluded]
    filtered['paired'] = [row for row in summary['paired']
        if row['candidate'] not in excluded and row['baseline'] not in excluded]
    reference = dict(root=str(prior['root']), cell=spec['id'], run_identity=prior['identity'],
        summary_sha256=shared.digest(source / 'summary.json'),
        completed_sha256=shared.digest(source / 'completed.json'),
        excluded_arm_costs=[row for row in summary['arm_costs'] if row['arm'] in excluded],
        original_numeric_event_root=str(source / 'numeric-events'),
        new_native_returns=0, unknown_prior_unpublished_native_cost=None)
    filtered['reuse'] = reference
    directory = root / spec['id']
    directory.mkdir(exist_ok=False)
    copy_original(source / 'summary.json', directory / 'prior-summary.json')
    copy_original(source / 'completed.json', directory / 'prior-completed.json')
    shared.save_json(directory / 'summary.json', filtered)
    shared.save_json(directory / 'paired.json', filtered['paired'])
    shared.save_json(directory / 'convergence.json', filtered['convergence'])
    shared.save_json(directory / 'completed.json', dict(time=now(), spec=spec, run_identity=identity,
        reused_completed_cell=True, reuse=reference))
    progress[spec['stage']] += sum(row['calls'] for row in filtered['arm_costs'] if row['arm'] != 'SGAM-ensemble')
    progress['timing'] += sum(row['timing_shots'] for row in filtered['rows']
        if row['seed'] != 'pooled' and row['arm'] != 'SGAM-ensemble')
    return filtered


def reuse_inputs(root, spec, source):
    directory = root / spec['id']
    directory.mkdir(exist_ok=False)
    for name in ('blocks', 'failures', 'numeric-events'):
        (directory / name).mkdir()
    names = ['inputs-ready.json', 'circuit.stim', 'model.dem', 'H.npz', 'O.npz', 'priors-biases.npz']
    names += [f'samples-{seed}.npz' for seed in spec['data_seeds']]
    for name in names:
        copy_original(source / name, directory / name)
    meta = shared.read_json(directory / 'inputs-ready.json')
    h, o = sparse.load_npz(directory / 'H.npz').tocsr(), sparse.load_npz(directory / 'O.npz').tocsr()
    with np.load(directory / 'priors-biases.npz', allow_pickle=False) as arrays:
        physical = {key: arrays[key] for key in arrays.files}
    physical.update(H=h, O=o, dem_text=(directory / 'model.dem').read_text())
    shared.require(list(h.shape) == meta['H_shape'] and list(o.shape) == meta['O_shape']
        and o.shape[0] == (148 if spec['code'] == 'lp20' else 580), 'prior matrix dimensions differ')
    datasets = {}
    for seed in spec['data_seeds']:
        with np.load(directory / f'samples-{seed}.npz', allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        shared.require(data['detectors'].shape == (spec['shots_per_seed'], h.shape[0]) and
            data['truth'].shape == (spec['shots_per_seed'], o.shape[0]) and
            np.array_equal(data['shot_id'], np.arange(spec['shots_per_seed'], dtype=np.uint64)),
            'prior sample dimensions/indices differ')
        datasets[seed] = data
    shared.save_json(directory / 'input-reuse.json', dict(source_directory=str(source),
        source_inputs_ready_sha256=shared.digest(source / 'inputs-ready.json'), files=names,
        new_physical_shots=0, truth_location='coordinator only'))
    return directory, physical, datasets, meta


def require_complete_zero_bias_inputs(physical, metadata):
    """This direct-sampler path accepts only complete, unshifted logical labels."""
    shared.require(physical['O'].shape[0] == metadata['k'] == metadata['num_observables'],
                   'complete logical-X basis required')
    for key, count in (('syndrome_bias', physical['H'].shape[0]),
                       ('observable_bias', physical['O'].shape[0])):
        value = np.asarray(physical[key])
        shared.require(value.shape == (count,) and not np.any(value),
                       'direct detector samples require zero ' + key)


def prepare_cell(root, spec):
    import stim
    import sgam_qldpc_circuit_codes as codes
    from relay_bp.stim import CheckMatrices
    begin = time.monotonic()
    directory = root / spec['id']
    directory.mkdir(exist_ok=False)
    for name in ('blocks', 'failures', 'numeric-events'):
        (directory / name).mkdir()
    circuit, metadata = codes.build_circuit(spec['code'], spec['p'], rounds=spec['rounds'])
    shared.atomic(directory / 'circuit.stim', lambda stream: stream.write(str(circuit).encode()))
    dem = circuit.detector_error_model(decompose_errors=False)
    shared.atomic(directory / 'model.dem', lambda stream: stream.write(str(dem).encode()))
    matrices = CheckMatrices.from_dem(dem, decomposed_hyperedges=False,
                                     prune_decided_errors=True, threshold=0.)
    h, o = matrices.check_matrix.tocsr(), matrices.observables_matrix.tocsr()
    priors = np.asarray(matrices.error_priors, np.float64)
    def bias(value, n):
        return np.zeros(n, np.uint8) if value is None else np.asarray(value, np.uint8)
    physical = dict(H=h, O=o, priors=priors,
        syndrome_bias=bias(matrices.syndrome_bias, h.shape[0]),
        observable_bias=bias(matrices.observables_bias, o.shape[0]), dem_text=str(dem))
    require_complete_zero_bias_inputs(physical, metadata)
    if spec['code'] == 'coset128':
        code = codes.build_code('coset128')
        shared.save_npz(directory / 'code-matrices.npz',
                        dict(Hx=code.hx.toarray(), Hz=code.hz.toarray(), Lx=code.lx, Lz=code.lz))
    sparse.save_npz(directory / 'H.npz', h)
    sparse.save_npz(directory / 'O.npz', o)
    shared.save_npz(directory / 'priors-biases.npz', {k: physical[k] for k in ('priors', 'syndrome_bias', 'observable_bias')})
    datasets = {}
    for seed in spec['data_seeds']:
        detectors, truth = circuit.compile_detector_sampler(seed=seed).sample(spec['shots_per_seed'], separate_observables=True)
        arrays = dict(detectors=np.asarray(detectors, np.uint8), truth=np.asarray(truth, np.uint8),
                      shot_id=np.arange(len(detectors), dtype=np.uint64))
        shared.require(arrays['detectors'].shape[1] == h.shape[0] and arrays['truth'].shape[1] == o.shape[0], 'sample dimensions differ')
        shared.save_npz(directory / f'samples-{seed}.npz', arrays)
        datasets[seed] = arrays
    meta = dict(spec=spec, circuit_metadata=metadata, H_shape=list(h.shape), O_shape=list(o.shape),
                H_nnz=h.nnz, preparation_seconds=time.monotonic()-begin,
                samples={str(seed): dict(shots=len(arrays['shot_id']), file=f'samples-{seed}.npz') for seed, arrays in datasets.items()},
                endpoint='X-memory block strict, all logical-X labels; no X/Z union',
                dem_options=dict(decompose_errors=False, decomposed_hyperedges=False, prune_decided_errors=True, threshold=0.))
    shared.save_json(directory / 'inputs-ready.json', meta)
    return directory, physical, datasets, meta


def init_worker(runtime, physical, directory, timing):
    global WORK
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_IGN)
    if timing and hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    WORK = dict(module=shared.import_core(runtime), physical=physical,
                constraints=shared.load_exact_constraints(runtime['core']['path']),
                directory=Path(directory), decoders={})


def decode_block(task):
    arm, syndromes, ids, token = task
    work = WORK
    key = (arm['id'], hashlib.sha256(shared.canonical(arm['kwargs'])).hexdigest())
    failure_base = work['directory'] / 'failures' / token
    construction_seconds = 0.
    try:
        if key not in work['decoders']:
            work['decoders'].clear()
            start = time.perf_counter()
            work['decoders'][key] = paper.construct(work['module'], arm, work['physical'])
            construction_seconds = time.perf_counter()-start
        arrays = paper.decode_rows(work['decoders'][key], arm, work['physical'], syndromes, ids,
            work['constraints'], failure_base, numeric_event_dir=work['directory'] / 'numeric-events')
    except BaseException as error:
        if not failure_base.with_suffix('.json').exists():
            paper.preserve_failure(failure_base, error, dict(shot_id=ids, syndrome=syndromes,
                                                           native_call_returned=np.array(False)))
        raise
    return arrays, dict(worker_pid=os.getpid(), construction_seconds=construction_seconds,
                        effective_arm=arm)


def tasks_for(directory, identity, spec, datasets, design, phase, block_shots, selected=None):
    for replicate, seed in enumerate(spec['data_seeds'], 1):
        data = datasets[seed]
        size = spec['timing_per_seed'] if phase == 'timing' else len(data['shot_id'])
        for arm in arms_for(design, spec['stage'], replicate, selected):
            for start in range(0, size, block_shots):
                stop = min(start + block_shots, size)
                token = f'{phase}-{arm["id"]}-{seed}-{start:06d}'
                binding = dict(run_identity=identity, cell=spec['id'], phase=phase,
                               arm=arm, data_seed=seed, start=start, stop=stop)
                yield directory / 'blocks' / token, binding, (arm, data['detectors'][start:stop], data['shot_id'][start:stop], token)


def reuse_block(base, binding, task, directory, prior, source):
    if source is None:
        return False
    old_base = source / 'blocks' / base.name
    # A bare NPZ has no publication receipt. Preserve it in the old root and
    # dispatch this block afresh; its earlier native cost remains unknown.
    if not old_base.with_suffix('.json').exists():
        return False
    old_binding = dict(binding, run_identity=prior['identity'])
    saved = shared.saved(old_base, old_binding)
    shared.require(saved is not None, 'prior publication disappeared')
    arrays, metadata = saved
    shared.require(np.array_equal(arrays['shot_id'], task[2]), 'prior published shot indices differ')
    paper.validate_numeric_events(arrays, binding['arm'], source)
    mask = arrays.get('numeric_nonfinite', np.zeros(len(task[2]), bool))
    for index in np.flatnonzero(mask):
        event = Path(str(arrays['numeric_event_path'][index]))
        copy_original(source / event, directory / event)
        copy_original((source / event).with_suffix('.npz'), (directory / event).with_suffix('.npz'))
    copy_original(old_base.with_suffix('.npz'), base.with_suffix('.npz'))
    shared.save_json(base.with_suffix('.json'), dict(identity=binding,
        npz_sha256=metadata['npz_sha256'], actual_native_returns=0, reused_returns=len(task[2]),
        reuse_source=dict(root=str(prior['root']), receipt=str(old_base.with_suffix('.json')),
            receipt_sha256=shared.digest(old_base.with_suffix('.json')),
            npz=str(old_base.with_suffix('.npz')), identity=old_binding,
            numeric_event_root=str(source / 'numeric-events'), original_metadata=metadata)))
    return True


def run_phase(root, directory, identity, spec, datasets, physical, design, runtime, phase, progress, selected=None, prior=None, source=None):
    stage = spec['stage'] if phase != 'timing' else 'timing'
    workers = runtime.get('workers', design['workers']['accuracy_max']) if stage in ('locator', 'pilot', 'formal') else 1
    if phase == 'timing': workers = 1
    pending, cursor, exhausted, error, reason = {}, iter(tasks_for(directory, identity, spec, datasets, design,
        phase, runtime.get('block_shots', 16), selected)), False, None, None
    began = time.monotonic()
    phase_returns = 0
    phase_reused = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
            initializer=init_worker, initargs=(runtime, physical, directory, workers == 1)) as pool:
        while pending or not exhausted:
            while not STOP and not reason and error is None and not exhausted and len(pending) < workers:
                healthy, _, _ = safe_resources(root)
                if not healthy:
                    reason = '40GiB disk/memory reserve; admitted blocks draining'; break
                try: base, binding, task = next(cursor)
                except StopIteration:
                    exhausted = True; break
                if reuse_block(base, binding, task, directory, prior, source):
                    progress[stage] += len(task[2]); phase_returns += len(task[2]); phase_reused += len(task[2])
                    continue
                pending[pool.submit(decode_block, task)] = (base, binding, task)
            if STOP or reason or error: exhausted = True
            if not pending: break
            ready, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in ready:
                base, binding, task = pending.pop(future)
                try:
                    arrays, meta = future.result()
                    shared.require(np.array_equal(arrays['shot_id'], task[2]), 'returned shot indices differ')
                    shared.publish(base, arrays, binding, actual_native_returns=len(task[2]), reused_returns=0, **meta)
                    progress[stage] += len(task[2]); phase_returns += len(task[2])
                except BaseException:
                    error = error or traceback.format_exc()
            healthy, disk, memory = safe_resources(root)
            if not healthy: reason = reason or '40GiB disk/memory reserve; admitted blocks draining'
            elapsed = time.monotonic()-began
            status(root, state='draining' if STOP or reason or error else 'running', active_cell=spec['id'],
                   active_code=spec['code'], phase=phase, published_calls=progress,
                   phase_returns=phase_returns, phase_seconds=elapsed,
                   phase_reused_returns=phase_reused, phase_new_returns=phase_returns-phase_reused,
                   phase_returns_per_second=(phase_returns-phase_reused)/elapsed, inflight_blocks=len(pending),
                   free_disk_bytes=disk, free_memory_bytes=memory)
    if error: raise RuntimeError(error)
    if STOP or reason: raise paper.ControlledStop(reason or 'user signal; admitted blocks drained')


def load_phase(directory, identity, spec, datasets, design, runtime, phase, selected=None):
    parts = {}
    for base, binding, task in tasks_for(directory, identity, spec, datasets, design, phase,
                                        runtime.get('block_shots', 16), selected):
        seed, arm = binding['data_seed'], binding['arm']['id']
        result = shared.saved(base, binding)
        shared.require(result is not None, 'missing published phase block')
        arrays, _ = result
        shared.require(np.array_equal(arrays['shot_id'], task[2]), 'published phase shot indices differ')
        parts.setdefault((seed, arm), []).append(arrays)
    return {key: {name: np.concatenate([p[name] for p in group]) for name in group[0]}
            for key, group in parts.items()}


def minprior(member_rows, member_ids):
    """Choose a real member correction; logical truth is deliberately absent."""
    shared.require(member_ids and all(mid in member_rows for mid in member_ids), 'missing frozen ensemble member')
    rows = [member_rows[mid] for mid in member_ids]
    ids = rows[0]['shot_id']
    shared.require(all(np.array_equal(ids, row['shot_id']) for row in rows), 'member sample indices differ')
    valid = np.stack([row['valid'] for row in rows], axis=1)
    quality = np.stack([row['prior_cost'] for row in rows], axis=1)
    shared.require(np.isfinite(quality[valid]).all(), 'valid member prior cost must be finite')
    index = np.argmin(np.where(valid, quality, np.inf), axis=1)
    any_valid = valid.any(axis=1)
    index[~any_valid] = 0
    selected = {key: np.stack([r[key] for r in rows], axis=1)[np.arange(len(ids)), index]
                for key in ('corrections', 'predicted', 'valid', 'numeric_nonfinite')}
    iterations = np.stack([row['iterations'] for row in rows], axis=1)
    return dict(shot_id=ids.copy(), **selected, iterations=iterations.sum(axis=1),
                ideal_depth=iterations.max(axis=1), sum_iterations=iterations.sum(axis=1),
                decoder_seconds=np.stack([r['decoder_seconds'] for r in rows], axis=1).sum(axis=1),
                chosen_member=index, any_valid=any_valid,
                member_numeric_returns=np.stack([r['numeric_nonfinite'] for r in rows], axis=1).sum(axis=1))


def wilson(errors, n):
    z = 1.959963984540054
    p, z2 = errors/n, z*z
    middle, half = (p+z2/(2*n))/(1+z2/n), z*math.sqrt(p*(1-p)/n+z2/(4*n*n))/(1+z2/n)
    return [max(0., middle-half), min(1., middle+half)]


def cp(errors, n, alpha=.05):
    return [0. if errors == 0 else float(beta.ppf(alpha/2, errors, n-errors+1)),
            1. if errors == n else float(beta.ppf(1-alpha/2, errors+1, n-errors))]


def paired(candidate_failures, baseline_failures, **labels):
    n = len(candidate_failures)
    plus, minus = int((candidate_failures & ~baseline_failures).sum()), int((~candidate_failures & baseline_failures).sum())
    pplus, pminus = cp(plus, n, .025), cp(minus, n, .025)
    return dict(labels, shots=n, candidate_only_failure=plus, baseline_only_failure=minus,
                both_failure=int((candidate_failures & baseline_failures).sum()), neither_failure=int((~candidate_failures & ~baseline_failures).sum()),
                rate_difference=float(candidate_failures.mean()-baseline_failures.mean()),
                conservative_ci95=[pplus[0]-pminus[1], pplus[1]-pminus[0]])


def summarize_cell(root, directory, identity, spec, datasets, design, runtime, selected=None, *, accuracy_only=False):
    raw = load_phase(directory, identity, spec, datasets, design, runtime, 'accuracy', selected)
    timing = load_phase(directory, identity, spec, datasets, design, runtime, 'timing', selected) if spec['timing_per_seed'] and not accuracy_only else {}
    rows, pair_rows, convergence, costs, failures = [], [], [], [], {}
    ensemble_members = [m['id'] for m in design['ensemble']['members']]
    for seed in spec['data_seeds']:
        available = {name: arrays for (s, name), arrays in raw.items() if s == seed}
        if all(mid in available for mid in ensemble_members):
            available['SGAM-ensemble'] = minprior(available, ensemble_members)
            if not accuracy_only:
                shared.save_npz(directory / f'ensemble-{seed}.npz', available['SGAM-ensemble'])
        measured = {name: arrays for (s, name), arrays in timing.items() if s == seed}
        for name, arrays in measured.items():
            source = available[name]; ntime = len(arrays['shot_id'])
            for field in ('shot_id', 'predicted', 'valid', 'iterations', 'numeric_nonfinite'):
                shared.require(np.array_equal(source[field][:ntime], arrays[field]), 'timing changed output: '+name+'/'+field)
        if all(mid in measured for mid in ensemble_members):
            measured['SGAM-ensemble'] = minprior(measured, ensemble_members)
        failures[seed] = {}
        for name, arrays in available.items():
            truth = datasets[seed]['truth']
            wrong = np.any(arrays['predicted'] != truth, axis=1)
            strict = ~arrays['valid'] | wrong
            if name == 'SGAM-ensemble': strict |= ~arrays['any_valid']
            failures[seed][name] = strict
            seconds = measured[name]['decoder_seconds'] if name in measured else arrays['decoder_seconds']
            iterations = arrays['iterations']
            numeric = arrays['numeric_nonfinite']
            rows.append(dict(code=spec['code'], p=spec['p'], stage=spec['stage'], arm=name,
                seed=seed, shots=len(strict), strict_failures=int(strict.sum()), strict_rate=float(strict.mean()),
                strict_ci95=wilson(int(strict.sum()), len(strict)), invalid=int((~arrays['valid']).sum()),
                valid_logical=int((arrays['valid'] & wrong).sum()), observable_mismatch=int(wrong.sum()),
                numeric_nonfinite=int(numeric.sum()), numeric_strict=int((numeric & strict).sum()),
                mean_api_seconds=float(seconds.mean()), median_api_seconds=float(np.median(seconds)),
                p95_api_seconds=float(np.quantile(seconds,.95)), timing_shots=len(seconds) if name in measured else 0,
                time_scope='single_worker_timing' if name in measured or spec['stage']=='cost' else 'concurrent_accuracy_api_not_latency',
                mean_iterations=None if name=='BP_OSD' else float(iterations.mean()),
                mean_ideal_depth=float(arrays.get('ideal_depth',iterations).mean()) if name!='BP_OSD' else None,
                mean_member_numeric_returns=float(arrays['member_numeric_returns'].mean()) if name=='SGAM-ensemble' else None))
            if name not in ensemble_members:
                arm = next((a for a in arms_for(design, spec['stage'], spec['data_seeds'].index(seed)+1, selected) if a['id']==name), None)
                if arm and (arm['kind']=='standalone' or name=='DMem-warm'):
                    for cap in (100,300,1000,3000,10000):
                        if cap <= arm['cap']:
                            fail = strict | (iterations > cap)
                            convergence.append(dict(code=spec['code'], p=spec['p'], arm=name, seed=seed,
                                cap=cap, shots=len(fail), strict_failures=int(fail.sum())))
            costs.append(dict(code=spec['code'], p=spec['p'], arm=name, seed=seed, calls=len(strict),
                total_api_seconds=float(arrays['decoder_seconds'].sum()),
                mean_api_seconds=float(arrays['decoder_seconds'].mean())))
    for name in sorted({row['arm'] for row in rows}):
        group = [row for row in rows if row['arm']==name]
        n = sum(row['shots'] for row in group); f = sum(row['strict_failures'] for row in group)
        pooled = dict(group[0], seed='pooled', shots=n, strict_failures=f, strict_rate=f/n, strict_ci95=wilson(f,n))
        for key in ('invalid','valid_logical','observable_mismatch','numeric_nonfinite','numeric_strict'):
            pooled[key] = sum(row[key] for row in group)
        for key in ('mean_api_seconds','mean_iterations','mean_ideal_depth','mean_member_numeric_returns'):
            pooled[key] = None if group[0][key] is None else sum(row[key]*row['shots'] for row in group)/n
        # Pooled quantiles must come from actual raw arrays, never mean seed quantiles.
        sec = []
        for seed in spec['data_seeds']:
            if name=='SGAM-ensemble':
                source = timing if timing else raw
                ms = {mid: source[(seed,mid)] for mid in ensemble_members}
                sec.append(minprior(ms, ensemble_members)['decoder_seconds'])
            else: sec.append((timing if timing else raw)[(seed,name)]['decoder_seconds'])
        sec = np.concatenate(sec)
        pooled.update(median_api_seconds=float(np.median(sec)),p95_api_seconds=float(np.quantile(sec,.95)),
                      timing_shots=sum(row['timing_shots'] for row in group))
        rows.append(pooled)
    comparisons = [('SGAM',a) for a in ('BP','Relay','Mem','DMem','DMem-warm','BP_OSD','SGAM-off')] + [('SGAM-ensemble','Relay')]
    for candidate, baseline in comparisons:
        if all(candidate in f and baseline in f for f in failures.values()):
            for label, seeds in [(str(s),[s]) for s in spec['data_seeds']] + [('pooled',spec['data_seeds'])]:
                a=np.concatenate([failures[s][candidate] for s in seeds]);b=np.concatenate([failures[s][baseline] for s in seeds])
                pair_rows.append(paired(a,b,code=spec['code'],p=spec['p'],seed=label,candidate=candidate,baseline=baseline))
    summary = dict(spec=spec, rows=rows, paired=pair_rows, convergence=convergence, arm_costs=costs,
                   endpoint='X-memory strict; all logical-X bits, invalid included; nonfinite separate')
    prefix = 'accuracy-' if accuracy_only else ''
    if accuracy_only:
        summary['timing_complete'] = False
    shared.save_json(directory/(prefix+'summary.json'),summary)
    shared.save_json(directory/(prefix+'paired.json'),pair_rows)
    shared.save_json(directory/(prefix+'convergence.json'),convergence)
    if not accuracy_only:
        shared.save_json(directory/'completed.json',dict(time=now(),spec=spec,run_identity=identity))
    return summary


def run_cell(root, identity, design, runtime, spec, progress, selected=None, prior=None):
    if STOP: raise paper.ControlledStop('user signal before new cell preparation')
    if prior is not None:
        reused = reuse_completed_cell(root, identity, spec, prior, progress)
        if reused is not None:
            return reused
    source = prior_cell(prior, spec)
    status(root,state='preparing',active_cell=spec['id'],active_code=spec['code'],phase='circuit_dem_samples',published_calls=progress)
    directory, physical, datasets, meta = reuse_inputs(root,spec,source) if source is not None else prepare_cell(root,spec)
    if STOP: raise paper.ControlledStop('user signal during input preparation; no decoding dispatched')
    run_phase(root,directory,identity,spec,datasets,physical,design,runtime,'accuracy',progress,selected,prior,source)
    if spec['timing_per_seed']:
        run_phase(root,directory,identity,spec,datasets,physical,design,runtime,'timing',progress,selected,prior,source)
    return summarize_cell(root,directory,identity,spec,datasets,design,runtime,selected)


def estimate_pilot_cost(summary, design, runtime):
    # Derived ensemble is not another native call; its fifteen branches already occur in arm_costs.
    native_ids={arm['id'] for arm in arms_for(design, 'pilot', 1)}
    costs=[row for row in summary['arm_costs'] if row['arm'] in native_ids]
    total_per_shot=sum(row['mean_api_seconds'] for row in costs)
    workers=runtime.get('workers',design['workers']['accuracy_max'])
    return dict(mean_sum_native_api_seconds=total_per_shot,
        predicted_accuracy_seconds=design['pilot']['shots_per_code']*total_per_shot/workers,
        predicted_serial_timing_seconds=design['pilot']['timing_shots_per_code']*total_per_shot,
        scope='rough API-only projection; excludes graph construction, IPC, disk and contention')


def aggregate(root, results, progress, *, formal_executed=False):
    rows=[row for result in results for row in result['rows'] if not str(row['arm']).startswith('M0') and row['arm'] not in ('M10','M11','M12','M13','M14','M15')]
    write(root/'summary.json',dict(rows=rows,cells=[r['spec'] for r in results],published_calls=progress,
                                  formal_executed=formal_executed))
    if rows:
        with (root/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(root/'paired.json',[row for r in results for row in r['paired']])
    write(root/'convergence.json',[row for r in results for row in r['convergence']])


def run(args):
    global STOP
    STOP=False
    design=shared.read_json(args.design);runtime=shared.read_json(args.runtime)
    shared.require(runtime.get('scope')=='pilot_locator_cost_only','runtime scope must exclude formal')
    shared.require(shared.digest(args.design)==runtime['design_sha256'],'design bytes changed')
    shared.require(1<=runtime.get('workers',16)<=16 and runtime.get('block_shots',16)>0,'invalid workers/block')
    for key in shared.THREADS: shared.require(os.environ.get(key)=='1',key+' must be 1')
    for path, expected in runtime['source_files'].items(): shared.require(shared.digest(path)==expected,'source changed: '+path)
    shared.import_core(runtime)
    root=args.output.absolute()
    prior=prior_context(design,runtime,args.stage)
    shared.require(prior is None or root.resolve()!=prior['root'].resolve(), 'recovery output must be independent')
    shared.require(not args.arms or args.stage=='smoke','selected arms only permitted in diagnostic smoke')
    shared.require(args.stage!='smoke' or 1 <= args.smoke_shots <= 4, 'diagnostic smoke prefix must be 1..4 shots per seed')
    identity=hashlib.sha256(shared.canonical(dict(design_sha256=runtime['design_sha256'],runtime=runtime,
        stage=args.stage,smoke_shots=args.smoke_shots,arms=args.arms))).hexdigest()
    with Path(runtime['queue_lock']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        root.mkdir(parents=True,exist_ok=False)
        shared.save_json(root/'run.json',dict(identity=identity,time=now(),runtime=runtime,
            design_path=str(args.design),design_sha256=runtime['design_sha256'],stage=args.stage,
            python=sys.version,platform=platform.platform(),formal_authorized=False))
        shared.save_json(root/'design.json',design)
        if prior is not None:
            shared.save_json(root/'recovery.json',dict(prior_run=runtime['prior_run'],
                prior_run_json_sha256=prior['run_sha256'], excluded_arms=prior['excluded_arms'],
                policy='completed cells by read-only references; published NPZ bytes copied and rebound; unpublished blocks dispatched afresh',
                retained_excluded_cost='prior-summary.json in reused completed cells; original prior root retains all other BP_OSD costs',
                unknown_prior_unpublished_native_cost=None, repeated_unpublished_native_work_may_exist=True,
                old_root_modified=False, formal_executed=False))
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,lambda *_:globals().__setitem__('STOP',True))
        progress=dict(locator=0,cost=0,pilot=0,timing=0)
        results=[];centers={};locator_by_code={};unresolved_codes=[];began=time.monotonic()
        try:
            if args.stage=='smoke':
                for code in design['codes']:
                    spec=cell_spec(design,code,'pilot',.001,smoke_shots=args.smoke_shots)
                    results.append(run_cell(root,identity,design,runtime,spec,progress,args.arms,prior))
                    aggregate(root,results,progress)
            else:
                for code in design['codes']:
                    observations=[]
                    if args.stage=='pilot':
                        shared.require(args.centers is not None,'pilot-only needs saved locator center refs')
                        refs=shared.read_json(args.centers)
                        centers[code['id']]=refs['centers'][code['id']]
                    else:
                        for trial in range(1,len(design['locator']['initial_p'])+design['locator']['max_additional_p_per_code']+1):
                            if trial<=len(design['locator']['initial_p']):p=design['locator']['initial_p'][trial-1]
                            else:
                                selected=choose_center(observations,design['locator'])
                                if selected is not None:break
                                p=next_locator_p(observations,design['locator']['target_relay_strict'])
                            spec=cell_spec(design,code,'locator',p,trial=trial)
                            result=run_cell(root,identity,design,runtime,spec,progress,prior=prior)
                            results.append(result)
                            relay=next(row for row in result['rows'] if row['arm']=='Relay' and row['seed']=='pooled')
                            observations.append(dict(p=p,strict_rate=relay['strict_rate'],shots=relay['shots'],cell=spec['id']))
                            aggregate(root,results,progress)
                            locator_by_code[code['id']]=list(observations)
                            write(root/'locator.json',dict(centers=centers,active_code=code['id'],observations_by_code=locator_by_code,unresolved_codes=unresolved_codes))
                        selected=choose_center(observations,design['locator'])
                        if selected is None:
                            unresolved_codes.append(code['id'])
                            write(root/'locator.json',dict(centers=centers,observations_by_code=locator_by_code,unresolved_codes=unresolved_codes))
                            continue
                        centers[code['id']]=selected
                        write(root/'locator.json',dict(centers=centers,observations_by_code=locator_by_code,unresolved_codes=unresolved_codes))
                    if args.stage=='locator':continue
                    cost=run_cell(root,identity,design,runtime,cell_spec(design,code,'cost',centers[code['id']]),progress,prior=prior)
                    results.append(cost);projection=estimate_pilot_cost(cost,design,runtime)
                    shared.save_json(root/f'{code["id"]}-cost-projection.json',projection)
                    aggregate(root,results,progress)
                    limit=runtime.get('max_pilot_estimated_seconds')
                    if limit is not None and projection['predicted_accuracy_seconds']+projection['predicted_serial_timing_seconds']>limit:
                        raise paper.ControlledStop('Cost projection exceeds explicitly declared pilot limit; no arm/N/order silently changed')
                    results.append(run_cell(root,identity,design,runtime,cell_spec(design,code,'pilot',centers[code['id']]),progress,prior=prior))
                    aggregate(root,results,progress)
            if STOP:raise paper.ControlledStop('user signal before final publication')
            if unresolved_codes:raise paper.ControlledStop('No permitted Relay point for '+','.join(unresolved_codes)+'; other independent code results preserved')
            shared.save_json(root/'completed.json',dict(time=now(),identity=identity,stage=args.stage,
                centers=centers,published_calls=progress,wall_seconds=time.monotonic()-began,formal_executed=False))
            status(root,state='completed',published_calls=progress,centers=centers,formal_executed=False)
        except BaseException as error:
            stopped=isinstance(error,paper.ControlledStop)
            shared.save_json(root/('stopped.json' if stopped else 'failed.json'),dict(time=now(),error=str(error),
                traceback=traceback.format_exc(),published_calls=progress,unknown_unpublished_native_cost=None,automatic_retry=False))
            status(root,state='stopped' if stopped else 'failed',error=str(error),published_calls=progress,formal_executed=False)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=('all','locator','pilot','smoke'),default='all')
    parser.add_argument('--smoke-shots',type=int,default=1)
    parser.add_argument('--arms',nargs='+')
    parser.add_argument('--centers',type=Path)
    run(parser.parse_args())
