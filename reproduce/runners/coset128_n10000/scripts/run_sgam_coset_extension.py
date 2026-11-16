#!/usr/bin/env python3
"""Three fixed Coset cells add 8,000 shots each to a read-only 2,000-shot study.

Only new accuracy inputs are dispatched. Original results, locator, cost and
100-input center timing remain immutable references for later pooled analysis.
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

import run_sgam_qldpc_circuit_pilot as pilot

shared, paper = pilot.shared, pilot.paper
TASK_ID = 'sgam-coset128-transfer-10000-20261109-v1'
ARMS = ['BP', 'SGAM', 'Relay'] + [f'M{i:02d}' for i in range(1, 16)]
METHODS = ['BP', 'SGAM', 'Relay', 'SGAM-ensemble']
P_GRID = [.0035, .004, .0045000000000000005]
STOP_REASON = None


def stop(signum, _frame):
    global STOP_REASON
    STOP_REASON = '64-hour dispatch budget exhausted' if signum == signal.SIGALRM else 'user stop signal'
    pilot.STOP = True


def spec_for(point):
    return dict(id=f'formal-coset128-{point["index"]:02d}-p{round(point["p"]*10**9):09d}',
        code='coset128', p=point['p'], rounds=12, data_seeds=point['data_seeds'],
        shots_per_seed=point['shots_per_seed'], timing_per_seed=0,
        stage='formal', scope='frozen_coset_extension_8000')


def validate_plan(plan, science):
    shared.require(plan['task_id'] == TASK_ID and plan['run_authorized'] is True,
        'explicit fixed Coset extension authorization required')
    shared.require(plan['direct_arm_ids'] == ARMS and plan['methods'] == METHODS,
        'frozen direct/display roster changed')
    shared.require(science['code']['id'] == 'coset128' and science['code']['n'] == 128 and
        science['code']['k'] == 16 and science['code']['rounds'] == 12,
        'fixed Coset instance/rounds required')
    for replicate in (1, 2):
        actual = pilot.arms_for(science, 'formal', replicate, ARMS)
        shared.require(len(actual) == 18 and [arm['id'] for arm in actual] == ARMS,
            'fixed inherited 18-arm configuration required')
    for key, value in dict(max_workers=16, block_shots=8, reserve_bytes=40*1024**3,
            stop_new_dispatch_hours=64, delivery_target_hours=72).items():
        shared.require(plan['execution'][key] == value, 'execution setting changed: ' + key)
    shared.require(plan['execution']['core'] == science['core'], 'frozen core differs from base study')
    cells = plan['extension']['cells']
    shared.require(len(cells) == 3, 'three equal-size new cells required')
    seeds = []
    for index, (point, position, p) in enumerate(zip(cells, ('low', 'center', 'high'), P_GRID), 1):
        expected_seeds = [64139000 + 10*index + suffix for suffix in (1, 2)]
        shared.require(point['index'] == index and point['position'] == position and point['p'] == p and
            point['data_seeds'] == expected_seeds and point['shots_per_seed'] == 4000 and
            point['algorithm_seeds'] == [1, 2], 'new point/sample/seed contract changed')
        seeds.extend(point['data_seeds'])
    shared.require(len(set(seeds)) == 6, 'new physical seeds must be distinct')


def read_original(plan, science, runtime):
    """Bind existing completed evidence without reading or decoding old blocks."""
    reference = plan['old_run']
    root = Path(reference['root'])
    shared.require(root.is_absolute() and root.resolve() == root, 'canonical original root required')
    shared.require(set(reference['files']) == {'run.json', 'completed.json', 'design.json', 'summary.json'},
        'original root receipts must be bound')
    for name, expected in reference['files'].items():
        shared.require(shared.digest(root/name) == expected, 'original root bytes changed: ' + name)
    original_run = shared.read_json(root/'run.json')
    completed = shared.read_json(root/'completed.json')
    original_design = shared.read_json(root/'design.json')
    original_summary = shared.read_json(root/'summary.json')
    shared.require(original_run['identity'] == completed['identity'] == reference['identity'],
        'original run identity changed')
    shared.require(completed['summary_sha256'] == reference['files']['summary.json'] and
        completed['physical_accuracy_shots'] == 6000 and completed['actual_native_returns'] == 112160,
        'original completed budget differs')
    shared.require(original_design == science and original_run['runtime']['core'] == runtime['core'],
        'original scientific settings/core differ')
    shared.require(original_run['design_sha256'] == plan['base_design']['sha256'], 'original design identity differs')
    verification = shared.read_json(runtime['saved_return_check'])
    shared.require(verification['passed'] is True and verification['run_identity'] == reference['identity'] and
        verification['summary_sha256'] == reference['files']['summary.json'] and
        verification['all_saved_native_returns'] == 112160 and verification['additional_native_calls'] == 0,
        'original saved-return verification missing')
    refs = reference['cells']
    shared.require(len(refs) == 3 and len({ref['cell'] for ref in refs}) == 3, 'three original cells required')
    reused = []
    expected_root_rows = []
    old_data_seeds = set()
    for index, (ref, point) in enumerate(zip(refs, plan['extension']['cells']), 1):
        shared.require(Path(ref['cell']).name == ref['cell'], 'original cell must be a basename')
        cell = root/ref['cell']
        for name, key in [('completed.json', 'completed_sha256'), ('inputs-ready.json', 'inputs_ready_sha256'),
                          ('summary.json', 'summary_sha256')]:
            shared.require(shared.digest(cell/name) == ref[key], 'original cell bytes changed: ' + str(cell/name))
        cell_done = shared.read_json(cell/'completed.json')
        summary = shared.read_json(cell/'summary.json')
        ready = shared.read_json(cell/'inputs-ready.json')
        spec = summary['spec']
        shared.require(spec == cell_done['spec'] == ready['spec'] and cell_done['run_identity'] == reference['identity'],
            'original cell specification/identity differs')
        expected = dict(code='coset128', p=point['p'], rounds=12, shots_per_seed=1000,
            data_seeds=[64133000+10*index+i for i in (1, 2)], timing_per_seed=50 if index == 2 else 0)
        shared.require(all(spec[k] == value for k, value in expected.items()) and ready['O_shape'][0] == 16,
            'original sample or complete logical basis differs')
        old_data_seeds.update(spec['data_seeds'])
        rows = summary['rows']
        expected_root_rows.extend(row for row in rows if row['arm'] in METHODS)
        expected_rows = {(arm, str(seed)) for arm in ARMS+['SGAM-ensemble']
                         for seed in spec['data_seeds']+['pooled']}
        shared.require(len(rows) == len(expected_rows) and
            {(row['arm'], str(row['seed'])) for row in rows} == expected_rows,
            'original roster/seed rows incomplete')
        shared.require(all(row['shots'] == (2000 if row['seed'] == 'pooled' else 1000) and
            row['timing_shots'] == ((100 if row['seed'] == 'pooled' else 50) if index == 2 else 0)
            for row in rows), 'original accuracy/timing denominator differs')
        check = next((item for item in verification['checks'] if item.get('cell') == ref['cell']), None)
        shared.require(check is not None and all(check[key] == 'passed' for key in
            ('H_O_hard_decision', 'full_shot_sets', 'truth_summary_decomposition', 'ensemble_saved_selection')),
            'original cell verification missing')
        reused.append(dict(cell=ref['cell'], source_root=str(root), source_run_identity=reference['identity'],
            spec=spec, summary_sha256=ref['summary_sha256'], completed_sha256=ref['completed_sha256'],
            inputs_ready_sha256=ref['inputs_ready_sha256'], physical_accuracy_shots=2000,
            reused_accuracy_returns=36000, reused_timing_returns=1800 if index == 2 else 0,
            new_native_calls=0, source_modified=False))
    new_data_seeds = {seed for point in plan['extension']['cells'] for seed in point['data_seeds']}
    shared.require(not old_data_seeds.intersection(new_data_seeds), 'new/original physical seeds overlap')
    shared.require(original_summary['rows'] == expected_root_rows, 'original root/cell displayed summaries differ')
    return reused


def validate(args):
    runtime, plan = shared.read_json(args.runtime), shared.read_json(args.design)
    shared.require(runtime['scope'] == 'coset_fixed_8000_extension' and runtime['run_authorized'] is True,
        'explicit extension runtime scope required')
    shared.require(shared.digest(args.design) == runtime['design_sha256'], 'extension design bytes changed')
    shared.require(sys.executable == runtime['python'] and runtime['workers'] == 16 and runtime['block_shots'] == 8,
        'interpreter/workers/block changed')
    shared.require(all(os.environ.get(key) == '1' for key in shared.THREADS), 'six thread variables required')
    source = Path(runtime['source_root'])
    shared.require(source.is_absolute() and source.resolve() == source and len(runtime['source_commit']) == 40,
        'canonical committed source release required')
    for path, expected in runtime['source_files'].items():
        shared.require(Path(path).is_absolute() and Path(path).resolve().is_relative_to(source) and
            shared.digest(path) == expected, 'frozen file changed: ' + path)
    for path in (args.design.absolute(), Path(__file__).absolute(), Path(pilot.__file__).absolute(),
                 Path(paper.__file__).absolute(), Path(shared.__file__).absolute(),
                 source/'scripts/sgam_qldpc_circuit_codes.py', source/'scripts/sgam_qldpc_pilot_codes.py',
                 source/'scripts/data/coset128_author_code.json', Path(runtime['parent_design']),
                 Path(runtime['saved_return_check'])):
        shared.require(str(path) in runtime['source_files'], 'required source/evidence not pinned: ' + str(path))
    shared.require(shared.digest(runtime['parent_design']) == plan['base_design']['sha256'], 'base science bytes changed')
    science = shared.read_json(runtime['parent_design'])
    validate_plan(plan, science)
    shared.require(runtime['core'] == plan['execution']['core'], 'runtime core changed')
    return runtime, plan, science, read_original(plan, science, runtime)


def publish(root, results, progress):
    pilot.aggregate(root, results, progress, formal_executed=progress['formal'] > 0)


def execute(root, identity, runtime, plan, science, reused, progress, results):
    shared.save_json(root/'reuse-receipts.json', dict(original_cells=reused,
        reused_physical_accuracy_shots=6000, reused_accuracy_returns=108000,
        reused_timing_returns=1800, new_native_calls=0, reuse_mode='immutable references only'))
    progress['reused_accuracy'] = 108000
    progress['reused_timing'] = 1800
    for point in plan['extension']['cells']:
        result = pilot.run_cell(root, identity, science, runtime, spec_for(point), progress, selected=ARMS)
        results.append(result)
        publish(root, results, progress)
    shared.require(progress == dict(formal=432000, reused_accuracy=108000, reused_timing=1800) and len(results) == 3, 'new fixed-N return budget incomplete')


def actual_counts(root, progress):
    specs = [shared.read_json(path)['spec'] for path in root.glob('*/inputs-ready.json')]
    return dict(published_calls=dict(progress), new_accuracy_returns=progress['formal'],
        reused_accuracy_returns=progress['reused_accuracy'], reused_timing_returns=progress['reused_timing'], new_timing_returns=0,
        complete_prepared_new_physical_shots=sum(len(spec['data_seeds'])*spec['shots_per_seed'] for spec in specs),
        reused_physical_accuracy_shots=6000, new_locator_physical_shots=0, new_cost_physical_shots=0,
        new_timing_physical_shots=0, unknown_unpublished_native_cost=None, partial_fixed_N_inference=False)


def run(args):
    global STOP_REASON
    began, started = time.monotonic(), time.time()
    pilot.STOP = False
    STOP_REASON = None
    runtime, plan, science, reused = validate(args)
    if args.check:
        shared.import_core(runtime)
        print('Coset fixed extension preflight passed; original 6000 shots bound; native calls=0', flush=True)
        return
    root = args.output.absolute()
    shared.require(not root.exists(), 'never overwrite or automatically resume existing output')
    shared.require(root != Path(plan['old_run']['root']), 'new output must be separate from original data')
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
            stop_dispatch_hours=64, delivery_hours=72, drain='natural; no worker kill')
        shared.save_json(root/'budget.json', budget)
        shared.save_json(root/'run.json', dict(identity=identity, time=pilot.now(), runtime=runtime,
            design_path=str(args.design), design_sha256=runtime['design_sha256'], formal_authorized=True,
            stage='coset_fixed_8000_extension', budget=budget))
        shared.save_json(root/'design.json', plan)
        progress, results = dict(formal=0, reused_accuracy=0, reused_timing=0), []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM): signal.signal(sig, stop)
        remaining = 64*3600 - (time.monotonic()-began)
        if remaining <= 0:
            stop(signal.SIGALRM, None)
        else:
            signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            execute(root, identity, runtime, plan, science, reused, progress, results)
            if pilot.STOP:
                raise paper.ControlledStop(STOP_REASON)
            counts = actual_counts(root, progress)
            shared.require(counts['complete_prepared_new_physical_shots'] == 24000, 'new physical sample count differs')
            pilot.write(root/'actual-counts.json', counts)
            shared.save_json(root/'completed.json', dict(identity=identity, time=pilot.now(), published_calls=progress,
                formal_executed=True, wall_seconds=time.monotonic()-began, new_accuracy_returns=432000,
                new_physical_accuracy_shots=24000, reused_physical_accuracy_shots=6000,
                pooled_physical_accuracy_shots=30000, pooled_shots_per_point=10000,
                pooled_analysis_pending=True, reused_accuracy_returns=108000, reused_timing_returns=1800,
                new_timing_returns=0, summary_scope='new 8000 shots per point only',
                summary_sha256=shared.digest(root/'summary.json')))
            pilot.status(root, state='completed', published_calls=progress, formal_executed=True)
        except BaseException as error:
            stopped = isinstance(error, paper.ControlledStop)
            state = ('budget_exhausted' if stopped and STOP_REASON == '64-hour dispatch budget exhausted'
                     else 'stopped' if stopped else 'failed')
            publish(root, results, progress)
            pilot.write(root/'actual-counts.json', actual_counts(root, progress))
            shared.save_json(root/('stopped.json' if stopped else 'failed.json'), dict(time=pilot.now(),
                state=state, error=str(error), traceback=traceback.format_exc(), stop_reason=STOP_REASON,
                published_calls=progress, fixed_N_new_accuracy_cells=[result['spec']['id'] for result in results],
                automatic_retry=False, unknown_unpublished_native_cost=None, partial_fixed_N_inference=False))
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
    parser.add_argument('--check', action='store_true', help='zero-native source/original-evidence preflight')
    run(parser.parse_args())
