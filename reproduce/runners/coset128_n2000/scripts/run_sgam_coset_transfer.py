#!/usr/bin/env python3
"""Frozen Coset packed-circuit transfer: Relay locator, 3 x 2000 and timing.

This controller never resumes, retries, retunes, or adds calls after a failure.
All decoding and scoring use the unchanged shared pilot implementation.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
from scipy import sparse

import run_sgam_qldpc_circuit_pilot as pilot

shared, paper = pilot.shared, pilot.paper
TASK_ID = 'sgam-coset128-transfer-packed-uniform-20261107-v2'
ARMS = ['BP', 'SGAM', 'Relay'] + [f'M{i:02d}' for i in range(1, 16)]
METHODS = ['BP', 'SGAM', 'Relay', 'SGAM-ensemble']
STOP_REASON = None


def stop(signum, _frame):
    global STOP_REASON
    STOP_REASON = '64-hour dispatch budget exhausted' if signum == signal.SIGALRM else 'user stop signal'
    pilot.STOP = True


def locator_decision(observations):
    """Only complete Relay trials affect selection; counts include both seeds."""
    seen = set()
    for row in observations:
        shared.require(row['shots'] == 1000 and type(row['strict_failures']) is int and
            0 <= row['strict_failures'] <= 1000 and .00025 <= row['p'] <= .008 and
            row['p'] not in seen, 'invalid or duplicate locator observation')
        seen.add(row['p'])
    for row in observations:
        if 20 <= row['strict_failures'] <= 100:
            return dict(center=row['p'], next_p=None, stop_reason=None)
    if len(observations) >= 6:
        return dict(center=None, next_p=None, stop_reason='six Relay trials did not locate the frozen acceptance band')
    if not observations:
        return dict(center=None, next_p=.002, stop_reason=None)
    below = [r['p'] for r in observations if r['strict_failures'] < 20]
    above = [r['p'] for r in observations if r['strict_failures'] > 100]
    if below and above:
        low, high = max(below), min(above)
        if low >= high:
            return dict(center=None, next_p=None, stop_reason='reversed Relay bracket')
        candidate = (low + high) / 2
    else:
        candidate = observations[-1]['p'] * (2 if below else .5)
    if not .00025 <= candidate <= .008:
        reason = 'Relay proposal outside frozen search domain'
    elif candidate in seen:
        reason = 'Relay proposal repeats a measured point'
    else:
        reason = None
    return dict(center=None, next_p=candidate if reason is None else None, stop_reason=reason)


def proposed_range(center):
    return dict(code='coset128', center=center, proposed_formal_p=[factor * center for factor in (.875, 1., 1.125)],
        factors=[.875, 1., 1.125], shots_per_point=2000, formal_authorized=True,
        formal_executed=False, selected_using='Relay locator only', selection_uses_sgam=False,
        rule='fixed equal-spaced 0.875pc, pc, 1.125pc; freeze before cost or full-arm decoding')


def spec_for(stage, p, index=0):
    if stage == 'locator':
        shared.require(1 <= index <= 6, 'locator trial must be 1..6')
        seeds, shots, timing = [64131000 + 10 * index + i for i in (1, 2)], 500, 0
    elif stage == 'cost':
        seeds, shots, timing = [64132001], 20, 0
    else:
        shared.require(stage == 'formal' and index in (1, 2, 3), 'unknown stage/point')
        seeds, shots, timing = [64133000 + 10 * index + i for i in (1, 2)], 1000, 50 if index == 2 else 0
    return dict(id=f'{stage}-coset128-{index:02d}-p{round(p*10**9):09d}', code='coset128', p=p,
        rounds=12, data_seeds=seeds, shots_per_seed=shots, timing_per_seed=timing,
        stage=stage, scope='frozen_coset_packed_transfer')


def validate_plan(design, parent):
    shared.require(design['task_id'] == TASK_ID and design['run_authorized'] is True and
        design['formal_authorized'] is True, 'explicit frozen Coset formal authorization required')
    code = design['code']
    shared.require(all(code[k] == v for k, v in dict(id='coset128', n=128, k=16, rounds=12).items()),
        'fixed Coset instance required')
    shared.require(design['direct_arm_ids'] == ARMS and design['methods'] == METHODS and
        design['direct_arms_per_physical_shot'] == 18, 'frozen roster changed')
    for replicate in (1, 2):
        shared.require(pilot.arms_for(design, 'formal', replicate, ARMS) ==
            pilot.arms_for(parent, 'formal', replicate, ARMS), 'inherited decoder parameters changed')
    locator = design['locator']
    for key, expected in dict(initial_p=.002, p_search_bounds=[.00025, .008], shots_per_trial=1000,
            shots_per_seed=500, algorithm_seeds=[1, 2], max_trials=6, acceptance_rate_inclusive=[.02, .1],
            accept_first_in_band=True, select_using_sgam=False).items():
        shared.require(locator[key] == expected, 'locator setting changed: ' + key)
    shared.require(locator['trials'] == [dict(index=i, data_seeds=spec_for('locator', .002, i)['data_seeds'])
        for i in range(1, 7)], 'locator seeds changed')
    shared.require(design['grid']['factors'] == [.875, 1, 1.125], 'formal grid factors changed')
    for section, expected in {
        'cost': dict(shots=20, data_seed=64132001, algorithm_seed=1, workers=1, cpu_affinity_count=1,
                     direct_arms=18, new_native_calls=360),
        'accuracy': dict(shots_per_cell=2000, shots_per_seed=1000, algorithm_seeds=[1, 2],
                         execution_order=['low', 'center', 'high'], new_native_calls=108000),
        'timing': dict(shots=100, per_seed_first_shots=50, workers=1, cpu_affinity_count=1,
                       new_physical_shots=0, new_native_calls=1800),
        'execution': dict(max_workers=16, block_shots=8, reserve_bytes=40*1024**3,
                          stop_new_dispatch_hours=64, delivery_target_hours=72),
    }.items():
        for key, value in expected.items():
            shared.require(design[section][key] == value, section + '/' + key + ' changed')
    cells = design['accuracy']['cells']
    shared.require(len(cells) == 3, 'three fixed-N cells required')
    for i, (point, position, factor) in enumerate(zip(cells, ('low', 'center', 'high'), (.875, 1, 1.125)), 1):
        shared.require(point['index'] == i and point['position'] == position and point['p_factor'] == factor and
            point['data_seeds'] == spec_for('formal', .002, i)['data_seeds'] and
            point['new_native_calls'] == 36000, 'formal point/seed/count changed')


def validate(args):
    runtime, design = shared.read_json(args.runtime), shared.read_json(args.design)
    shared.require(runtime['scope'] == 'coset_packed_transfer_formal' and runtime['run_authorized'] is True,
        'runtime formal scope/authorization required')
    shared.require(shared.digest(args.design) == runtime['design_sha256'], 'design bytes changed')
    shared.require(sys.executable == runtime['python'] and runtime['workers'] == 16 and runtime['block_shots'] == 8,
        'interpreter/workers/block changed')
    shared.require(all(os.environ.get(key) == '1' for key in shared.THREADS), 'six thread variables required')
    source = Path(runtime['source_root'])
    shared.require(source.is_absolute() and source.resolve() == source and
        len(runtime['source_commit']) == 40, 'canonical committed source release required')
    for path, expected in runtime['source_files'].items():
        shared.require(Path(path).is_absolute() and Path(path).resolve().is_relative_to(source) and
            shared.digest(path) == expected, 'frozen file changed: ' + path)
    shared.require(str(args.design.absolute()) in runtime['source_files'], 'design must be source-pinned')
    for name in ('sgam_qldpc_circuit_codes.py', 'sgam_qldpc_pilot_codes.py', 'data/coset128_author_code.json'):
        shared.require(str(source/'scripts'/name) in runtime['source_files'], 'circuit source/fixture not source-pinned: ' + name)
    for module in (sys.modules[__name__], pilot, paper, shared):
        shared.require(str(Path(module.__file__).absolute()) in runtime['source_files'], 'loaded helper not source-pinned')
    shared.require(runtime['parent_design'] in runtime['source_files'] and
        shared.digest(runtime['parent_design']) == design['parent_design']['sha256'], 'parent design changed')
    shared.require(runtime['core'] == design['execution']['core'], 'frozen core changed')
    validate_plan(design, shared.read_json(runtime['parent_design']))
    return runtime, design


def load_inputs(directory, spec):
    """Reload the original center for timing without sampling or graph rebuild."""
    ready = shared.read_json(directory / 'inputs-ready.json')
    shared.require(ready['spec'] == spec and ready['O_shape'][0] == 16, 'saved input specification changed')
    h, o = sparse.load_npz(directory / 'H.npz').tocsr(), sparse.load_npz(directory / 'O.npz').tocsr()
    with np.load(directory / 'priors-biases.npz', allow_pickle=False) as arrays:
        physical = {key: arrays[key] for key in arrays.files}
    physical.update(H=h, O=o, dem_text=(directory / 'model.dem').read_text())
    shared.require(list(h.shape) == ready['H_shape'] and list(o.shape) == ready['O_shape'] and
        not np.any(physical['syndrome_bias']) and not np.any(physical['observable_bias']),
        'saved H/O or zero-bias contract changed')
    datasets = {}
    for seed in spec['data_seeds']:
        with np.load(directory / f'samples-{seed}.npz', allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        shared.require(data['detectors'].shape == (spec['shots_per_seed'], h.shape[0]) and
            data['truth'].shape == (spec['shots_per_seed'], 16) and
            np.array_equal(data['shot_id'], np.arange(spec['shots_per_seed'], dtype=np.uint64)),
            'saved sample shape/indices changed')
        datasets[seed] = data
    return physical, datasets


def verify_cost_returns(root, identity, spec, design, runtime):
    """Validate real cost returns once before formal dispatch; zero new native calls."""
    directory = root / spec['id']
    physical, datasets = load_inputs(directory, spec)
    returns = 0
    for base, binding, task in pilot.tasks_for(directory, identity, spec, datasets, design,
            'accuracy', runtime['block_shots'], ARMS):
        saved = shared.saved(base, binding)
        shared.require(saved is not None, 'cost return receipt missing')
        arrays, _ = saved
        paper.validate_rows(arrays, task[0], physical, task[1], task[2], event_root=directory)
        returns += len(task[2])
    shared.require(returns == 360, 'cost return count differs')
    shared.save_json(root / 'cost-return-check.json', dict(time=pilot.now(), cell=spec['id'],
        checked_native_returns=returns, new_native_calls=0, H_O_hard_decision_receipt_checks='passed',
        truth_location='coordinator only', source_inputs_ready_sha256=shared.digest(directory/'inputs-ready.json')))


def cost_projection(summary, runtime, budget):
    costs = [row for row in summary['arm_costs'] if row['arm'] in ARMS]
    shared.require(len(costs) == 18 and {row['arm'] for row in costs} == set(ARMS) and
        all(row['calls'] == 20 for row in costs), 'cost projection requires complete 20 x 18 returns')
    total = sum(row['mean_api_seconds'] for row in costs)
    return dict(mean_sum_native_api_seconds=total, cost_physical_shots=20, cost_native_returns=360,
        predicted_accuracy_seconds=6000*total/runtime['workers'], predicted_serial_timing_seconds=100*total,
        predicted_remaining_api_only_seconds=(6000/runtime['workers']+100)*total,
        measured_single_worker_single_cpu=True, ensemble_selector_included=False,
        scope='rough API-only projection; excludes graph preparation, IPC, disk, contention and final archival; not a guarantee',
        budget=budget)


def publish_formal(root, results, progress):
    ordered = sorted(results, key=lambda r: r['spec']['p'])
    pilot.aggregate(root, ordered, progress, formal_executed=progress['formal'] > 0)


def execute(root, identity, runtime, design, progress, results, budget):
    observations, center = [], None
    while center is None:
        decision = locator_decision(observations)
        if decision['stop_reason']:
            raise paper.ControlledStop(decision['stop_reason'])
        if decision['center'] is not None:
            center = decision['center']; break
        spec = spec_for('locator', decision['next_p'], len(observations)+1)
        result = pilot.run_cell(root, identity, design, runtime, spec, progress, selected=['Relay'])
        relay = next(row for row in result['rows'] if row['arm'] == 'Relay' and row['seed'] == 'pooled')
        observations.append(dict(p=spec['p'], shots=relay['shots'], strict_failures=relay['strict_failures'],
            strict_rate=relay['strict_rate'], cell=spec['id'], data_seeds=spec['data_seeds']))
        pilot.write(root/'locator-history.json', dict(observations=observations,
            decision=locator_decision(observations), included_in_formal_denominator=False))
    proposal = proposed_range(center)
    shared.save_json(root/'p-range-proposal.json', proposal)
    shared.save_json(root/'centers.json', dict(centers={'coset128': center}, selected_using='Relay only'))
    cost_spec = spec_for('cost', center)
    cost = pilot.run_cell(root, identity, design, runtime, cost_spec, progress, selected=ARMS)
    verify_cost_returns(root, identity, cost_spec, design, runtime)
    shared.save_json(root/'cost-projection.json', cost_projection(cost, runtime, budget))
    center_spec = None
    for index, p in enumerate(proposal['proposed_formal_p'], 1):
        spec = spec_for('formal', p, index)
        if spec['timing_per_seed'] == 0:
            results.append(pilot.run_cell(root, identity, design, runtime, spec, progress, selected=ARMS))
        else:
            if pilot.STOP:
                raise paper.ControlledStop('stop before center input preparation')
            pilot.status(root, state='preparing', active_cell=spec['id'], active_code=spec['code'],
                phase='circuit_dem_samples', published_calls=progress)
            directory, physical, datasets, _ = pilot.prepare_cell(root, spec)
            if pilot.STOP:
                raise paper.ControlledStop('stop during center preparation; no decoding dispatched')
            pilot.run_phase(root, directory, identity, spec, datasets, physical, design, runtime,
                'accuracy', progress, selected=ARMS)
            shared.save_json(directory/'accuracy-completed.json', dict(time=pilot.now(), run_identity=identity,
                spec=spec, physical_accuracy_shots=2000, actual_accuracy_returns=36000, timing_complete=False))
            center_spec = spec
            results.append(pilot.summarize_cell(root, directory, identity, spec, datasets, design, runtime,
                selected=ARMS, accuracy_only=True))
            del physical, datasets
        publish_formal(root, results, progress)
    shared.require(center_spec is not None and progress['formal'] == 108000, 'all three accuracy cells must precede timing')
    directory = root / center_spec['id']
    physical, datasets = load_inputs(directory, center_spec)
    pilot.run_phase(root, directory, identity, center_spec, datasets, physical, design, runtime,
        'timing', progress, selected=ARMS)
    final_center = pilot.summarize_cell(root, directory, identity, center_spec, datasets, design, runtime, selected=ARMS)
    results[:] = [final_center if r['spec']['id'] == center_spec['id'] else r for r in results]
    publish_formal(root, results, progress)
    expected = dict(locator=len(observations)*1000, cost=360, formal=108000, timing=1800)
    shared.require(progress == expected and len(results) == 3, 'full native return budget incomplete')
    return observations, proposal


def preserved_counts(root, progress):
    ready = [shared.read_json(path)['spec'] for path in root.glob('*/inputs-ready.json')]
    counts = {stage: sum(len(s['data_seeds'])*s['shots_per_seed'] for s in ready if s['stage'] == stage)
              for stage in ('locator', 'cost', 'formal')}
    return dict(published_calls=dict(progress), published_native_returns=sum(progress.values()),
        complete_prepared_physical_shots=counts, new_timing_physical_shots=0,
        unknown_unpublished_native_cost=None, partial_fixed_N_inference=False)


def run(args):
    global STOP_REASON
    began, started = time.monotonic(), time.time()
    pilot.STOP = False; STOP_REASON = None
    runtime, design = validate(args)
    if args.check:
        shared.import_core(runtime)
        print('Coset packed transfer preflight passed; native calls=0', flush=True)
        return
    root = args.output.absolute()
    shared.require(not root.exists(), 'never overwrite or automatically resume an existing output')
    identity = hashlib.sha256(shared.canonical(dict(runtime=runtime, design_sha256=runtime['design_sha256']))).hexdigest()
    with Path(runtime['queue_lock']).open('a+b') as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shared.require(not shared.current_project_processes(runtime), 'other decoder processes live')
        shared.require(pilot.safe_resources(root.parent)[0], '40GiB reserve unavailable')
        shared.import_core(runtime)
        root.mkdir()
        budget = dict(start_utc=dt.datetime.fromtimestamp(started, dt.timezone.utc).isoformat(),
            stop_dispatch_utc=dt.datetime.fromtimestamp(started+64*3600, dt.timezone.utc).isoformat(),
            delivery_target_utc=dt.datetime.fromtimestamp(started+72*3600, dt.timezone.utc).isoformat(),
            stop_dispatch_hours=64, delivery_hours=72, monotonic_start=began, drain='natural; no worker kill')
        shared.save_json(root/'budget.json', budget)
        shared.save_json(root/'run.json', dict(identity=identity, time=pilot.now(), runtime=runtime,
            design_path=str(args.design), design_sha256=runtime['design_sha256'], formal_authorized=True,
            stage='coset_packed_transfer_formal', budget=budget))
        shared.save_json(root/'design.json', design)
        progress, results = dict(locator=0, cost=0, formal=0, timing=0), []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM): signal.signal(sig, stop)
        remaining = 64*3600 - (time.monotonic()-began)
        if remaining <= 0: stop(signal.SIGALRM, None)
        else: signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            observations, proposal = execute(root, identity, runtime, design, progress, results, budget)
            if pilot.STOP: raise paper.ControlledStop(STOP_REASON)
            counts = preserved_counts(root, progress)
            shared.require(counts['complete_prepared_physical_shots'] ==
                dict(locator=1000*len(observations), cost=20, formal=6000), 'physical sample budget differs')
            pilot.write(root/'actual-counts.json', counts)
            shared.save_json(root/'completed.json', dict(identity=identity, time=pilot.now(),
                published_calls=progress, formal_executed=True, wall_seconds=time.monotonic()-began,
                summary_sha256=shared.digest(root/'summary.json'), physical_accuracy_shots=6000,
                total_new_physical_shots=6020+1000*len(observations), locator_trials=len(observations),
                p_grid=proposal['proposed_formal_p'], actual_native_returns=sum(progress.values())))
            pilot.status(root, state='completed', published_calls=progress, formal_executed=True)
        except BaseException as error:
            stopped = isinstance(error, paper.ControlledStop)
            state = 'budget_exhausted' if stopped and STOP_REASON == '64-hour dispatch budget exhausted' else ('stopped' if stopped else 'failed')
            publish_formal(root, results, progress)
            pilot.write(root/'actual-counts.json', preserved_counts(root, progress))
            shared.save_json(root/('stopped.json' if stopped else 'failed.json'), dict(time=pilot.now(),
                error=str(error), stop_reason=STOP_REASON, state=state, traceback=traceback.format_exc(),
                published_calls=progress, fixed_N_accuracy_cells=[r['spec']['id'] for r in results],
                completed_formal_cells=[r['spec']['id'] for r in results if r.get('timing_complete') is not False],
                pending_timing_cells=[r['spec']['id'] for r in results if r.get('timing_complete') is False],
                unknown_unpublished_native_cost=None, automatic_retry=False, partial_fixed_N_inference=False))
            pilot.status(root, state=state, error=str(error), stop_reason=STOP_REASON,
                published_calls=progress, formal_executed=progress['formal'] > 0)
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='zero-native binding and frozen-core import preflight')
    run(parser.parse_args())
