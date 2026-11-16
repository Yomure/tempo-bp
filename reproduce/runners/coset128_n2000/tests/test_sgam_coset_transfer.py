"""Zero-decoder tests of frozen locator decisions, stage ordering and drain."""
import copy
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from concurrent.futures import Future
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sgam_coset_transfer as runner
pilot = runner.pilot
PARENT = json.loads((ROOT/'docs/experiments/plans/sgam_kasai_lp20_circuit_xmemory_no_bposd_20261104_v2.json').read_text())
DESIGN = json.loads((ROOT/'docs/experiments/plans/sgam_coset128_transfer_packed_uniform_20261107_v2.json').read_text())


def observed(p, failures):
    return dict(p=p, strict_failures=failures, shots=1000)


class CosetControllerTests(unittest.TestCase):
    def tearDown(self):
        pilot.STOP = False
        runner.STOP_REASON = None

    def test_locator_accepts_inclusive_band_first_without_sgam(self):
        for failures in (20, 50, 100):
            result = runner.locator_decision([observed(.002, failures)])
            self.assertEqual(result, dict(center=.002, next_p=None, stop_reason=None))
        self.assertEqual(runner.locator_decision([observed(.002, 20), observed(.003, 50)])['center'], .002)
        self.assertEqual(runner.locator_decision([])['next_p'], .002)

    def test_locator_moves_and_stops_without_relaxing(self):
        self.assertEqual(runner.locator_decision([observed(.002, 19)])['next_p'], .004)
        self.assertEqual(runner.locator_decision([observed(.002, 101)])['next_p'], .001)
        self.assertEqual(runner.locator_decision([observed(.002, 101), observed(.001, 19)])['next_p'], .0015)
        self.assertIn('reversed', runner.locator_decision([observed(.001, 101), observed(.002, 19)])['stop_reason'])
        self.assertIn('outside', runner.locator_decision([observed(.008, 19)])['stop_reason'])
        self.assertIn('outside', runner.locator_decision([observed(.00025, 101)])['stop_reason'])
        history = [observed(p, 101) for p in (.008, .007, .006, .005, .004, .003)]
        self.assertIn('six', runner.locator_decision(history)['stop_reason'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            runner.locator_decision([observed(.002, 101), observed(.002, 19)])
        with self.assertRaisesRegex(ValueError, 'invalid'):
            runner.locator_decision([dict(p=.002, strict_failures=19, shots=999)])

    def test_seed_counts_and_frozen_arm_identity(self):
        runner.validate_plan(DESIGN, PARENT)
        specs = [runner.spec_for('locator', .002, i) for i in range(1, 7)]
        specs += [runner.spec_for('cost', .002)]
        specs += [runner.spec_for('formal', .002, i) for i in (1, 2, 3)]
        seeds = [s for spec in specs for s in spec['data_seeds']]
        self.assertEqual(len(seeds), 19)
        self.assertEqual(len(set(seeds)), 19)
        self.assertEqual(sum(len(s['data_seeds'])*s['shots_per_seed'] for s in specs), 12020)
        formal = specs[-3:]
        self.assertEqual([s['timing_per_seed'] for s in formal], [0, 50, 0])
        self.assertEqual([s['data_seeds'] for s in formal], [[64133011,64133012],[64133021,64133022],[64133031,64133032]])
        changed = copy.deepcopy(DESIGN); changed['ensemble']['members'][0]['cap'] += 1
        with self.assertRaisesRegex(ValueError, 'parameters changed'):
            runner.validate_plan(changed, PARENT)

    def test_frozen_range_published_before_cost_and_all_accuracy_before_timing(self):
        events = []
        def result(spec):
            return dict(spec=spec, rows=[], paired=[], convergence=[])
        def run_cell(root, identity, design, runtime, spec, progress, selected):
            events.append((spec['stage'], spec['p']))
            if spec['stage'] == 'locator':
                self.assertEqual(selected, ['Relay']); progress['locator'] += 1000
                return dict(result(spec), rows=[dict(arm='Relay',seed='pooled',shots=1000,strict_failures=50,strict_rate=.05)])
            self.assertEqual(selected, runner.ARMS)
            self.assertTrue((root/'p-range-proposal.json').is_file())
            if spec['stage'] == 'cost':
                self.assertEqual(progress['formal'], 0); progress['cost'] += 360
                return dict(result(spec), arm_costs=[dict(arm=a,calls=20,mean_api_seconds=1.) for a in runner.ARMS])
            progress['formal'] += 36000
            return result(spec)
        def prepare(root, spec):
            events.append(('center_prepare', spec['p']))
            directory = root/spec['id']; directory.mkdir()
            return directory, {}, {}, {}
        def run_phase(root,directory,identity,spec,datasets,physical,design,runtime,phase,progress,selected):
            events.append((phase, spec['p']))
            if phase == 'accuracy':
                self.assertEqual(progress['formal'], 36000); progress['formal'] += 36000
            else:
                self.assertEqual(progress['formal'], 108000); progress['timing'] += 1800
                self.assertEqual(spec['timing_per_seed'], 50)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pilot,'run_cell',side_effect=run_cell), \
                patch.object(pilot,'prepare_cell',side_effect=prepare), \
                patch.object(pilot,'run_phase',side_effect=run_phase), \
                patch.object(runner,'load_inputs',return_value=({},{})), \
                patch.object(runner,'verify_cost_returns') as verify, \
                patch.object(pilot,'summarize_cell',side_effect=lambda *a,**kw: result(a[3])):
            progress=dict(locator=0,cost=0,formal=0,timing=0); results=[]
            observations, proposal = runner.execute(Path(tmp),'identity',dict(workers=16),DESIGN,progress,results,{})
            self.assertEqual(progress,dict(locator=1000,cost=360,formal=108000,timing=1800))
            self.assertEqual(len(results),3)
            self.assertEqual(sum(progress.values()),111160)
            self.assertEqual(proposal['proposed_formal_p'],[.00175,.002,.0022500000000000003])
            verify.assert_called_once()
        self.assertEqual([e[0] for e in events],['locator','cost','formal','center_prepare','accuracy','formal','timing'])

    def test_failed_locator_never_dispatches_cost_or_formal(self):
        def run_cell(root,identity,design,runtime,spec,progress,selected):
            self.assertEqual(spec['stage'],'locator'); progress['locator']+=1000
            return dict(rows=[dict(arm='Relay',seed='pooled',shots=1000,strict_failures=0,strict_rate=0.)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,'run_cell',side_effect=run_cell) as run:
            with self.assertRaisesRegex(pilot.paper.ControlledStop,'outside'):
                runner.execute(Path(tmp),'identity',{},DESIGN,dict(locator=0,cost=0,formal=0,timing=0),[],{})
            self.assertEqual(run.call_count,3)
            self.assertFalse((Path(tmp)/'p-range-proposal.json').exists())

    def test_high_cell_failure_preserves_complete_center_accuracy(self):
        def run_cell(root,identity,design,runtime,spec,progress,selected):
            stage=spec['stage']
            if stage == 'locator':
                progress['locator']+=1000
                return dict(rows=[dict(arm='Relay',seed='pooled',shots=1000,strict_failures=50,strict_rate=.05)])
            if stage == 'cost':
                progress['cost']+=360
                return dict(arm_costs=[dict(arm=a,calls=20,mean_api_seconds=1.) for a in runner.ARMS])
            if spec['data_seeds'][0] == 64133031:
                raise pilot.paper.ControlledStop('test budget cutoff in high cell')
            progress['formal']+=36000
            return dict(spec=spec,rows=[],paired=[],convergence=[])
        def prepare(root,spec):
            directory=root/spec['id'];directory.mkdir()
            return directory, {}, {}, {}
        def phase(*args,**kwargs):args[9]['formal']+=36000
        def summarize(*args,**kwargs):
            self.assertTrue(kwargs['accuracy_only'])
            return dict(spec=args[3],rows=[],paired=[],convergence=[],timing_complete=False)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pilot,'run_cell',side_effect=run_cell), \
                patch.object(pilot,'prepare_cell',side_effect=prepare), \
                patch.object(pilot,'run_phase',side_effect=phase), \
                patch.object(runner,'verify_cost_returns'), \
                patch.object(pilot,'summarize_cell',side_effect=summarize):
            results=[];progress=dict(locator=0,cost=0,formal=0,timing=0)
            with self.assertRaisesRegex(pilot.paper.ControlledStop,'high cell'):
                runner.execute(Path(tmp),'identity',dict(workers=16),DESIGN,progress,results,{})
            self.assertEqual(len(results),2)
            self.assertEqual(results[1]['spec']['data_seeds'],[64133021,64133022])
            self.assertFalse(results[1]['timing_complete'])
            self.assertEqual(progress['timing'],0)
            root_summary=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(len(root_summary['cells']),2)

    def test_real_accuracy_summary_keeps_spec_and_final_summary_has_no_collision(self):
        spec=runner.spec_for('formal',.002,2)
        seeds=spec['data_seeds']; datasets={s:dict(truth=np.zeros((2,16),np.uint8)) for s in seeds}
        raw={}
        for seed in seeds:
            for arm in runner.ARMS:
                raw[(seed,arm)]=dict(shot_id=np.arange(2,dtype=np.uint64),corrections=np.zeros((2,1),np.uint8),
                    predicted=np.zeros((2,16),np.uint8),valid=np.ones(2,bool),iterations=np.ones(2,dtype=np.int64),
                    numeric_nonfinite=np.zeros(2,bool),decoder_seconds=np.ones(2),prior_cost=np.zeros(2))
        def load(*args,**kwargs):
            return raw if args[6]=='accuracy' else {key:{k:v[:1] for k,v in row.items()} for key,row in raw.items()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,'load_phase',side_effect=load) as loader:
            root=Path(tmp)
            accuracy=pilot.summarize_cell(root,root,'identity',spec,datasets,DESIGN,{},
                selected=runner.ARMS,accuracy_only=True)
            self.assertEqual(loader.call_count,1)
            self.assertEqual(accuracy['spec']['timing_per_seed'],50)
            self.assertFalse(accuracy['timing_complete'])
            self.assertTrue((root/'accuracy-summary.json').is_file())
            self.assertFalse((root/'completed.json').exists())
            self.assertFalse(list(root.glob('ensemble-*.npz')))
            self.assertTrue(all(row['timing_shots']==0 for row in accuracy['rows']))
            final=pilot.summarize_cell(root,root,'identity',spec,datasets,DESIGN,{},selected=runner.ARMS)
            self.assertEqual(loader.call_count,3)
            self.assertTrue((root/'completed.json').is_file())
            self.assertEqual(len(list(root.glob('ensemble-*.npz'))),2)
            self.assertTrue(all(row['timing_shots']>0 for row in final['rows']))
            self.assertEqual(json.loads((root/'completed.json').read_text())['spec'],spec)

    def test_formal_alarm_drains_exactly_admitted_blocks(self):
        submitted = []
        class Pool:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def submit(self,fn,task):
                submitted.append(task[2].tolist()); f=Future()
                f.set_result((dict(shot_id=task[2]),{})); return f
        def ready(pending,**kwargs):
            runner.stop(signal.SIGALRM,None)
            return set(pending),set()
        spec=runner.spec_for('formal',.002,1)
        data={s:dict(shot_id=np.arange(1000),detectors=np.zeros((1000,1),np.uint8)) for s in spec['data_seeds']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'blocks').mkdir(); progress=dict(formal=0)
            with patch.object(pilot,'ProcessPoolExecutor',return_value=Pool()) as pool, \
                    patch.object(pilot,'safe_resources',return_value=(True,10**12,10**12)), \
                    patch.object(pilot,'wait',side_effect=ready):
                with self.assertRaises(pilot.paper.ControlledStop):
                    pilot.run_phase(root,root,'new',spec,data,{},DESIGN,dict(workers=16,block_shots=8),
                        'accuracy',progress,['BP'])
            self.assertEqual(pool.call_args.kwargs['max_workers'],16)
            self.assertEqual((len(submitted),progress['formal']),(16,128))
            self.assertEqual(len(list((root/'blocks').glob('*.json'))),16)
            self.assertEqual(runner.STOP_REASON,'64-hour dispatch budget exhausted')

    def test_stop_before_preparation_does_not_decode(self):
        runner.stop(signal.SIGALRM,None)
        with patch.object(pilot,'prepare_cell') as prepare:
            with self.assertRaises(pilot.paper.ControlledStop):
                pilot.run_cell(None,None,DESIGN,{},dict(id='never'),{})
        prepare.assert_not_called()

    def test_projection_counts_members_once(self):
        summary=dict(arm_costs=[dict(arm=arm,calls=20,mean_api_seconds=1.) for arm in runner.ARMS]+
            [dict(arm='SGAM-ensemble',calls=20,mean_api_seconds=15.)])
        projection=runner.cost_projection(summary,dict(workers=16),{})
        self.assertEqual(projection['mean_sum_native_api_seconds'],18)
        self.assertEqual(projection['predicted_remaining_api_only_seconds'],8550)
        summary['arm_costs'][0]['calls']=19
        with self.assertRaisesRegex(ValueError,'complete'):
            runner.cost_projection(summary,dict(workers=16),{})


if __name__ == '__main__': unittest.main()
