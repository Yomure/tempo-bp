#!/usr/bin/env python3
"""Finish Kasai-only pre-formal stages using the unchanged circuit pilot helpers."""
import argparse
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


def proposed_range(center):
    low, high = .0005, .00075
    shared.require(low < center < high, 'center outside existing Relay transition bracket')
    return dict(p_min=low,p_max=high,center=center,
        proposed_formal_p=[low,round((low+center)/2,12),center,round((center+high)/2,12),high],
        rule='existing Relay-only transition endpoints, center, and one midpoint on each side',
        selection_uses_sgam=False,formal_authorized=False,formal_executed=False,
        scope='range proposal only; no formal curve execution')


def self_test():
    observations=[dict(p=.0005,strict_rate=.001),dict(p=.000625,strict_rate=.015),
        dict(p=.00075,strict_rate=.197),dict(p=.001,strict_rate=.978),dict(p=.002,strict_rate=1.)]
    cfg=dict(target_relay_strict=.05,admissible_relay_strict=[.02,.1])
    shared.require(pilot.choose_center(observations,cfg) is None, 'old locator state changed')
    first=pilot.next_locator_p(observations,.05)
    shared.require(abs(first-.0006875)<1e-15, 'wrong historical midpoint')
    shared.require(abs(pilot.next_locator_p(observations+[dict(p=first,strict_rate=.15)],.05)-.00065625)<1e-15,
        'high-rate second point lost historical bracket')
    shared.require(abs(pilot.next_locator_p(observations+[dict(p=first,strict_rate=.01)],.05)-.00071875)<1e-15,
        'low-rate second point lost historical bracket')
    shared.require(pilot.choose_center(observations+[dict(p=first,strict_rate=.05)],cfg)==first,
        'eligible Relay center rejected')
    shared.require(proposed_range(first)['proposed_formal_p']==[.0005,.00059375,.0006875,.00071875,.00075],
        'range proposal differs')
    print('historical-bracket, center and range self-tests passed; native calls=0',flush=True)


def run(args):
    runtime,design=shared.read_json(args.runtime),shared.read_json(args.design)
    shared.require(runtime['scope']=='kasai_preformal_locator_cost_pilot_only' and
        shared.digest(args.design)==runtime['design_sha256'], 'frozen pre-formal design required')
    shared.require(design['run_authorized'] is True and design['formal_authorized'] is False and
        len(design['codes'])==1 and design['codes'][0]['id']=='kasai', 'Kasai pre-formal only')
    shared.require(sys.executable==runtime['python'] and runtime['workers']==16 and runtime['block_shots']==16,
        'interpreter/workers/block changed')
    shared.require(all(os.environ.get(key)=='1' for key in shared.THREADS),'six thread variables required')
    for path,expected in runtime['source_files'].items():
        shared.require(shared.digest(path)==expected,'source changed: '+path)
    for path,expected in runtime['prior_files'].items():
        shared.require(shared.digest(path)==expected,'historical locator evidence changed: '+path)
    prior=Path(runtime['prior_root'])
    old=shared.read_json(prior/'run.json');old_design=shared.read_json(prior/'design.json')
    shared.require(old['identity']==runtime['prior_identity'] and
        shared.read_json(prior/'status.json')['state']=='stopped' and not (prior/'failed.json').exists(),
        'expected stopped original run required')
    for key in ('memory_basis','xyz','noise','schedule','core','arms','control','ensemble',
                'decoder_seed_policy','numerical_policy','thread_environment','workers'):
        shared.require(design[key]==old_design[key],'frozen scientific design changed: '+key)
    shared.require(design['codes'][0]==next(c for c in old_design['codes'] if c['id']=='kasai'),
        'original Kasai circuit changed')
    shared.require(design['preformal_continuation']['maximum_new_locator_points']==2 and
        design['pilot']['shots_per_code']==2000 and design['pilot']['shots_per_seed']==1000 and
        design['pilot']['timing_shots_per_seed']==50 and design['adapter_cost_check']['shots_per_code']==20,
        'frozen locator/cost/pilot budgets changed')
    shared.require(design['pilot']['data_seeds']['kasai']==[64112021,64112022] and
        design['adapter_cost_check']['data_seeds']['kasai']==64110002, 'fresh stage seeds changed')
    observations=[]
    for name in runtime['prior_locator_cells']:
        cell=prior/name;completed=shared.read_json(cell/'completed.json');summary=shared.read_json(cell/'summary.json')
        shared.require(completed['run_identity']==old['identity'] and completed['spec']==summary['spec'],
            'historical cell attribution differs')
        row=next(r for r in summary['rows'] if r['arm']=='Relay' and r['seed']=='pooled')
        observations.append(dict(p=row['p'],strict_rate=row['strict_rate'],shots=row['shots'],
            cell=name,origin='prior',completed_sha256=shared.digest(cell/'completed.json')))
    shared.require(len(observations)==5 and len(pilot.arms_for(design,'pilot',1))==22,
        'five old locator points and frozen22 arms required')
    root=args.output.absolute();shared.require(not root.exists(),'never overwrite or auto-resume')
    identity=hashlib.sha256(shared.canonical(dict(runtime=runtime,design_sha256=runtime['design_sha256']))).hexdigest()
    with Path(runtime['queue_lock']).open('a+b') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared.require(not shared.current_project_processes(runtime),'other decoder processes live')
        shared.import_core(runtime);root.mkdir()
        shared.save_json(root/'run.json',dict(identity=identity,runtime=runtime,design_sha256=runtime['design_sha256'],
            authorization='Kasai pre-formal protocol; formal sampling excluded',
            stage='kasai_preformal_only',formal_executed=False,prior_locator_shots_read_only=5000))
        shared.save_json(root/'design.json',design)
        shared.save_json(root/'prior-locator.json',dict(prior_identity=old['identity'],observations=observations,
            prior_locator_shots=5000,new_native_calls=0,old_root_modified=False))
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_:setattr(pilot,'STOP',True))
        pilot.STOP=False
        progress=dict(locator=0,cost=0,pilot=0,timing=0);results=[];code=design['codes'][0];began=time.monotonic()
        try:
            pilot.status(root,state='selecting_p',published_calls=progress,prior_locator_shots=5000)
            for trial in (6,7):
                center=pilot.choose_center(observations,design['locator'])
                if center is not None:break
                p=pilot.next_locator_p(observations,design['locator']['target_relay_strict'])
                result=pilot.run_cell(root,identity,design,runtime,
                    pilot.cell_spec(design,code,'locator',p,trial=trial),progress)
                results.append(result)
                row=next(r for r in result['rows'] if r['arm']=='Relay' and r['seed']=='pooled')
                observations.append(dict(p=p,strict_rate=row['strict_rate'],shots=row['shots'],
                    cell=result['spec']['id'],origin='current'))
                pilot.aggregate(root,results,progress)
                pilot.write(root/'locator.json',dict(observations=observations,new_locator_calls=progress['locator'],
                    center=pilot.choose_center(observations,design['locator']),selection_uses_sgam=False))
            center=pilot.choose_center(observations,design['locator'])
            if center is None:raise paper.ControlledStop('Two new Relay-only points did not locate permitted center; no automatic relaxation')
            shared.save_json(root/'p-range-proposal.json',proposed_range(center))
            shared.save_json(root/'centers.json',dict(centers=dict(kasai=center),selection_uses_sgam=False,
                locator=str(root/'locator.json'),formal_authorized=False))
            cost=pilot.run_cell(root,identity,design,runtime,pilot.cell_spec(design,code,'cost',center),progress)
            results.append(cost);projection=pilot.estimate_pilot_cost(cost,design,runtime)
            shared.save_json(root/'kasai-cost-projection.json',projection)
            pilot.aggregate(root,results,progress)
            results.append(pilot.run_cell(root,identity,design,runtime,
                pilot.cell_spec(design,code,'pilot',center),progress))
            pilot.aggregate(root,results,progress)
            shared.require(progress['cost']==440 and progress['pilot']==44000 and progress['timing']==2200 and
                progress['locator'] in (1000,2000),'pre-formal return budget incomplete')
            if pilot.STOP:raise paper.ControlledStop('user signal before final publication')
            shared.save_json(root/'completed.json',dict(time=pilot.now(),identity=identity,centers=dict(kasai=center),
                published_calls=progress,wall_seconds=time.monotonic()-began,formal_executed=False,
                summary_sha256=shared.digest(root/'summary.json'),p_range='p-range-proposal.json'))
            pilot.status(root,state='completed',published_calls=progress,centers=dict(kasai=center),formal_executed=False)
        except BaseException as error:
            stopped=isinstance(error,paper.ControlledStop)
            shared.save_json(root/('stopped.json' if stopped else 'failed.json'),dict(time=pilot.now(),error=str(error),
                traceback=traceback.format_exc(),published_calls=progress,unpublished_native_cost=None,no_automatic_retry=True))
            pilot.status(root,state='stopped' if stopped else 'failed',error=str(error),published_calls=progress,formal_executed=False)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--design',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    elif any(v is None for v in (args.runtime,args.design,args.output)):parser.error('--runtime/--design/--output required')
    else:run(args)
