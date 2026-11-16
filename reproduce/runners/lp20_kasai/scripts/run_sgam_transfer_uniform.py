#!/usr/bin/env python3
"""Frozen 3 x 2000 transfer extension: read-only centers, four new side cells."""
import argparse
import copy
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
ARMS = ['BP', 'SGAM', 'Relay'] + [f'M{i:02d}' for i in range(1, 16)]
METHODS = ['BP', 'SGAM', 'Relay', 'SGAM-ensemble']
STOP_REASON = None


def stop(signum, _frame):
    global STOP_REASON
    STOP_REASON = '64-hour dispatch budget exhausted' if signum == signal.SIGALRM else 'user stop signal'
    pilot.STOP = True


def spec_for(code, point):
    return dict(id=f'formal-{code["id"]}-{point["point_index"]:02d}-p{round(point["p"]*10**9):09d}',
        code=code['id'], p=point['p'], rounds=code['rounds'], data_seeds=point['data_seeds'],
        shots_per_seed=point['shots_per_seed'], timing_per_seed=0, stage='formal', scope='frozen_transfer_uniform')


def new_cells(plan):
    return [(code, point) for index in (1, 3) for code in plan['codes']
            for point in code['cells'] if point['point_index'] == index]


def read_center(code, point, design, runtime):
    """Reuse the bound completed verification; no graph build or native decode."""
    ref = point['source']; cell = Path(ref['cell'])
    for name, key in [('completed.json','completed_sha256'), ('inputs-ready.json','inputs_ready_sha256'),
                      ('summary.json','summary_sha256')]:
        shared.require(shared.digest(cell/name) == ref[key], 'center bytes changed: '+str(cell/name))
    completed = shared.read_json(cell/'completed.json'); summary = shared.read_json(cell/'summary.json')
    inputs = shared.read_json(cell/'inputs-ready.json'); run = shared.read_json(cell.parent/'run.json')
    old_design = shared.read_json(cell.parent/'design.json'); spec = summary['spec']
    shared.require(run['identity'] == completed['run_identity'] == ref['identity'], 'center identity mismatch')
    shared.require(spec == completed['spec'] == inputs['spec'], 'center spec mismatch')
    for key, expected in dict(code=code['id'],p=point['p'],rounds=code['rounds'],
            data_seeds=point['data_seeds'],shots_per_seed=1000,timing_per_seed=50).items():
        shared.require(spec[key] == expected, 'center changed: '+key)
    for key in ('memory_basis','xyz','noise','schedule','core','ensemble','numerical_policy','thread_environment'):
        shared.require(design[key] == old_design[key], 'center scientific setting changed: '+key)
    shared.require(next(c for c in design['codes'] if c['id']==code['id']) ==
        next(c for c in old_design['codes'] if c['id']==code['id']), 'center code changed')
    for seed in (1, 2):
        shared.require(pilot.arms_for(design,'formal',seed,ARMS) ==
            pilot.arms_for(old_design,'pilot',seed,ARMS), 'center decoder parameters changed')
    shared.require(run['runtime']['core'] == runtime['core'], 'center native core changed')
    shared.require(inputs['O_shape'][0] == code['k'], 'incomplete logical width')
    check = next(c for c in shared.read_json(runtime['saved_return_check'])['checks'] if c['code']==code['id'])
    shared.require(all(check[k]=='passed' for k in ('receipt_hashes_and_complete_shot_sets','summary_counts',
        'timing_vs_accuracy_outputs')) and check['physical_accuracy_shots']==2000 and
        check['timing_reused_shots']==100, 'completed center verification missing')
    result = copy.deepcopy(summary); keep = set(ARMS + ['SGAM-ensemble'])
    for field in ('rows','convergence','arm_costs'):
        result[field] = [r for r in result[field] if r['arm'] in keep]
    result['paired'] = [r for r in result['paired'] if (r['candidate'],r['baseline']) in
        [('SGAM','BP'),('SGAM-ensemble','Relay')]]
    supplemental = [r for r in shared.read_json(runtime['center_sgam_relay_pairs']) if r['code']==code['id']]
    shared.require(len(supplemental)==3, 'missing center SGAM/Relay paired evidence')
    result['paired'] += supplemental
    expected = {(arm,str(seed)) for arm in keep for seed in point['data_seeds']+['pooled']}
    shared.require({(r['arm'],str(r['seed'])) for r in result['rows']} == expected and
        len(result['rows'])==len(expected), 'center roster/seed rows incomplete or duplicated')
    for row in result['rows']:
        pooled = row['seed']=='pooled'
        shared.require(row['shots']==(2000 if pooled else 1000) and row['timing_shots']==(100 if pooled else 50)
            and row['time_scope']=='single_worker_timing', 'center accuracy/timing scope changed')
    for row in result['paired']:
        shared.require(row['p']==point['p'] and row['shots']==(2000 if row['seed']=='pooled' else 1000),
            'center paired scope changed')
        a = next(r for r in result['rows'] if r['arm']==row['candidate'] and str(r['seed'])==str(row['seed']))
        b = next(r for r in result['rows'] if r['arm']==row['baseline'] and str(r['seed'])==str(row['seed']))
        shared.require(row['candidate_only_failure']+row['both_failure']==a['strict_failures'] and
            row['baseline_only_failure']+row['both_failure']==b['strict_failures'], 'center paired counts differ')
    result['reuse'] = dict(source=ref, source_run_sha256=shared.digest(cell.parent/'run.json'),
        source_design_sha256=shared.digest(cell.parent/'design.json'), original_spec=spec,
        raw_return_root=str(cell/'blocks'), original_input_reuse=str(cell/'input-reuse.json'),
        prior_verification=runtime['saved_return_check'], timing_workers=1,timing_cpus=1,
        new_native_calls=0,reused_accuracy_returns=36000,reused_timing_returns=1800,
        independent_new_confirmation=False,source_modified=False)
    return result


def validate(args):
    runtime = shared.read_json(args.runtime); plan = shared.read_json(args.design)
    design = shared.read_json(runtime['parent_design'])
    shared.require(runtime['scope']=='uniform_transfer_formal' and runtime['run_authorized'] is True,
        'explicit formal authorization required')
    shared.require(shared.digest(args.design)==runtime['design_sha256'] and
        shared.digest(runtime['parent_design'])==plan['parent_design']['sha256'], 'design binding changed')
    shared.require(sys.executable==runtime['python'] and runtime['workers']==16 and runtime['block_shots']==8,
        'interpreter/workers/block changed')
    shared.require(all(os.environ.get(key)=='1' for key in shared.THREADS), 'six thread variables required')
    for path, expected in runtime['source_files'].items():
        shared.require(shared.digest(path)==expected, 'frozen file changed: '+path)
    shared.require(plan['direct_arm_ids']==ARMS and plan['methods']==METHODS and
        plan['execution']['stop_new_dispatch_hours']==64 and plan['execution']['budget_hours']==72,
        'roster/deadline changed')
    shared.require([c['id'] for c in plan['codes']]==['lp20','kasai'], 'code order changed')
    for code in plan['codes']:
        shared.require([p['point_index'] for p in code['cells']]==[1,2,3], 'three points required')
        for point in code['cells']:
            shared.require(point['shots']==2000 and point['shots_per_seed']==1000 and
                len(point['data_seeds'])==2 and point['algorithm_seeds']==[1,2] and
                point['timing_shots_per_seed']==(50 if point['point_index']==2 else 0), 'uniform counts changed')
    shared.require(all(runtime[k] in runtime['source_files'] for k in
        ('saved_return_check','center_sgam_relay_pairs')), 'center verification files must be hash-bound')
    centers = [read_center(c,c['cells'][1],design,runtime) for c in plan['codes']]
    return runtime, plan, design, centers


def missing_tasks(root, plan):
    missing = []
    for code, point in new_cells(plan):
        spec = spec_for(code,point)
        for seed in spec['data_seeds']:
            for arm in ARMS:
                for start in range(0,1000,8):
                    token=f'accuracy-{arm}-{seed}-{start:06d}'
                    if not (root/spec['id']/'blocks'/f'{token}.json').exists():
                        missing.append(dict(cell=spec['id'],token=token,start=start,stop=min(start+8,1000)))
    return missing


def execute(root, identity, runtime, plan, design, centers, progress, results):
    for result in centers:
        directory=root/result['spec']['id']; directory.mkdir()
        result['reuse']['new_run_identity']=identity
        for name, payload in [('summary.json',result),('reuse-receipt.json',result['reuse']),
                ('completed.json',dict(run_identity=identity,spec=result['spec'],origin='completed_pilot_reused'))]:
            shared.save_json(directory/name,payload)
        results.append(result)
        progress['reused_accuracy'] += 36000; progress['reused_timing'] += 1800
    pilot.aggregate(root,results,progress,formal_executed=True)
    for code, point in new_cells(plan):
        result=pilot.run_cell(root,identity,design,runtime,spec_for(code,point),progress,selected=ARMS)
        results.append(result)
        pilot.aggregate(root,results,progress,formal_executed=True)
    shared.require(progress==dict(formal=144000,reused_accuracy=72000,reused_timing=3600),
        'formal return budget incomplete')


def run(args):
    global STOP_REASON
    began=time.monotonic(); started=time.time(); pilot.STOP=False; STOP_REASON=None
    runtime,plan,design,centers=validate(args)
    if args.check:
        shared.import_core(runtime)
        print('formal preflight passed; 2 completed centers bound; native calls=0',flush=True)
        return
    root=args.output.absolute()
    shared.require(not root.exists(), 'never overwrite or auto-resume')
    identity=hashlib.sha256(shared.canonical(dict(runtime=runtime,design_sha256=runtime['design_sha256']))).hexdigest()
    with Path(runtime['queue_lock']).open('a+b') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared.require(not shared.current_project_processes(runtime), 'other decoder processes live')
        shared.require(pilot.safe_resources(root.parent)[0], '40GiB reserve unavailable')
        shared.import_core(runtime); root.mkdir()
        budget=dict(start_utc=dt.datetime.fromtimestamp(started,dt.timezone.utc).isoformat(),
            stop_dispatch_utc=dt.datetime.fromtimestamp(started+64*3600,dt.timezone.utc).isoformat(),
            delivery_target_utc=dt.datetime.fromtimestamp(started+72*3600,dt.timezone.utc).isoformat(),
            stop_dispatch_hours=64,delivery_hours=72,drain='natural; no worker kill')
        shared.save_json(root/'budget.json',budget)
        shared.save_json(root/'run.json',dict(identity=identity,time=pilot.now(),runtime=runtime,
            formal_authorized=True,stage='uniform_transfer_formal',budget=budget))
        shared.save_json(root/'design.json',plan)
        progress=dict(formal=0,reused_accuracy=0,reused_timing=0); results=[]
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGALRM): signal.signal(sig,stop)
        remaining=64*3600-(time.monotonic()-began)
        if remaining<=0:stop(signal.SIGALRM,None)
        else:signal.setitimer(signal.ITIMER_REAL,remaining)
        try:
            execute(root,identity,runtime,plan,design,centers,progress,results)
            if pilot.STOP:raise paper.ControlledStop(STOP_REASON)
            shared.save_json(root/'completed.json',dict(identity=identity,time=pilot.now(),
                published_calls=progress,formal_executed=True,wall_seconds=time.monotonic()-began,
                summary_sha256=shared.digest(root/'summary.json'),physical_accuracy_shots=12000,
                new_physical_accuracy_shots=8000,reused_physical_accuracy_shots=4000))
            pilot.status(root,state='completed',published_calls=progress,formal_executed=True)
        except BaseException as error:
            stopped=isinstance(error,paper.ControlledStop)
            state='budget_exhausted' if stopped and STOP_REASON=='64-hour dispatch budget exhausted' else ('stopped' if stopped else 'failed')
            pilot.aggregate(root,results,progress,formal_executed=True)
            shared.save_json(root/'missing-tasks.json',missing_tasks(root,plan))
            shared.save_json(root/('stopped.json' if stopped else 'failed.json'),dict(time=pilot.now(),
                error=str(error),stop_reason=STOP_REASON,state=state,traceback=traceback.format_exc(),
                published_calls=progress,completed_cells=[r['spec']['id'] for r in results],
                unpublished_native_cost=None,automatic_retry=False,partial_fixed_N_inference=False))
            pilot.status(root,state=state,error=str(error),stop_reason=STOP_REASON,
                published_calls=progress,formal_executed=True)
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--design',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='zero-native binding and import preflight')
    run(parser.parse_args())
