"""No-native tests for formal routing, reuse and natural deadline drain."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_sgam_transfer_uniform as runner
pilot=runner.pilot
PLAN=json.loads((ROOT/'docs/experiments/plans/sgam_lp20_kasai_transfer_72h_20261105_v2.json').read_text())
DESIGN=json.loads((ROOT/'docs/experiments/plans/sgam_kasai_lp20_circuit_xmemory_no_bposd_20261104_v2.json').read_text())


class UniformTransferTests(unittest.TestCase):
    def tearDown(self):
        pilot.STOP=False
        runner.STOP_REASON=None

    def test_exact_new_cells_and_disjoint_seeds(self):
        cells=runner.new_cells(PLAN)
        self.assertEqual([(c['id'],p['p']) for c,p in cells],
            [('lp20',.0015),('kasai',.000625),('lp20',.002),('kasai',.00075)])
        seeds=[]
        for c,p in cells:
            spec=runner.spec_for(c,p);seeds+=spec['data_seeds']
            self.assertEqual((spec['stage'],spec['shots_per_seed'],spec['timing_per_seed']),('formal',1000,0))
            self.assertEqual(len(pilot.arms_for(DESIGN,'formal',1,runner.ARMS)),18)
        old={s for c in PLAN['codes'] for s in c['cells'][1]['data_seeds']}
        self.assertEqual(len(set(seeds)),8)
        self.assertFalse(old.intersection(seeds))

    def test_formal_uses_16_workers_and_alarm_drains_only_admitted_blocks(self):
        submitted=[]
        class Pool:
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def submit(self,fn,task):
                submitted.append(task[2].tolist());f=Future()
                f.set_result((dict(shot_id=task[2]),{}));return f
        def ready(pending,**kwargs):
            runner.stop(signal.SIGALRM,None)
            return set(pending),set()
        code,point=runner.new_cells(PLAN)[0];spec=runner.spec_for(code,point)
        data={s:dict(shot_id=np.arange(1000),detectors=np.zeros((1000,1),np.uint8)) for s in spec['data_seeds']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'blocks').mkdir();progress=dict(formal=0)
            with patch.object(pilot,'ProcessPoolExecutor',return_value=Pool()) as pool, \
                    patch.object(pilot,'safe_resources',return_value=(True,10**12,10**12)), \
                    patch.object(pilot,'wait',side_effect=ready):
                with self.assertRaises(pilot.paper.ControlledStop):
                    pilot.run_phase(root,root,'new',spec,data,{},DESIGN,dict(workers=16,block_shots=8),
                        'accuracy',progress,['BP'])
            self.assertEqual(pool.call_args.kwargs['max_workers'],16)
            self.assertEqual(pool.call_args.kwargs['initargs'][-1],False)
            self.assertEqual((len(submitted),progress['formal']),(16,128))
            self.assertEqual(len(list((root/'blocks').glob('*.json'))),16)
            self.assertEqual(runner.STOP_REASON,'64-hour dispatch budget exhausted')

    def test_execute_reuses_centers_and_dispatches_four_cells_only(self):
        centers=[dict(spec=dict(id='center-'+c['id']),rows=[],paired=[],convergence=[],reuse={}) for c in PLAN['codes']]
        calls=[]
        def run_cell(root,identity,design,runtime,spec,progress,selected):
            calls.append(spec);self.assertEqual(selected,runner.ARMS)
            progress['formal']+=36000
            return dict(spec=spec,rows=[],paired=[],convergence=[])
        with tempfile.TemporaryDirectory() as tmp,patch.object(pilot,'run_cell',side_effect=run_cell):
            root=Path(tmp);progress=dict(formal=0,reused_accuracy=0,reused_timing=0);results=[]
            runner.execute(root,'new',{},PLAN,DESIGN,centers,progress,results)
            self.assertTrue(pilot.shared.read_json(root/'summary.json')['formal_executed'])
            self.assertEqual(progress,dict(formal=144000,reused_accuracy=72000,reused_timing=3600))
            self.assertEqual(len(results),6)
            self.assertEqual(len(calls),4)
            self.assertEqual(len(runner.missing_tasks(root,PLAN)),18000)

    def test_stop_before_new_cell_prevents_native_work(self):
        runner.stop(signal.SIGALRM,None)
        with patch.object(pilot,'prepare_cell') as prepare:
            with self.assertRaises(pilot.paper.ControlledStop):
                pilot.run_cell(None,None,DESIGN,{},dict(id='never'),{})
        prepare.assert_not_called()

    def test_center_hash_drift_fails_before_any_decode(self):
        c=PLAN['codes'][0];p=copy.deepcopy(c['cells'][1])
        with tempfile.TemporaryDirectory() as tmp:
            p['source']['cell']=tmp
            (Path(tmp)/'completed.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'center bytes changed'),patch.object(pilot,'run_cell') as run:
                runner.read_center(c,p,DESIGN,{})
            run.assert_not_called()

    def test_formal_sgam_relay_pair_uses_actual_strict_failures(self):
        seeds=[11,12];datasets={s:dict(truth=np.zeros((2,580),np.uint8)) for s in seeds}
        raw={}
        for s in seeds:
            for arm in ('SGAM','Relay'):
                pred=np.zeros((2,580),np.uint8);valid=np.ones(2,bool)
                if arm=='SGAM':pred[1,579]=1
                else:valid[0]=False
                raw[(s,arm)]=dict(shot_id=np.arange(2),predicted=pred,valid=valid,
                    iterations=np.ones(2),numeric_nonfinite=np.zeros(2,bool),decoder_seconds=np.ones(2))
        spec=dict(id='test',stage='formal',code='kasai',p=.00075,data_seeds=seeds,timing_per_seed=0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(pilot,'load_phase',return_value=raw):
            result=pilot.summarize_cell(Path(tmp),Path(tmp),'new',spec,datasets,DESIGN,{},['SGAM','Relay'])
        row=next(r for r in result['paired'] if r['seed']=='pooled')
        self.assertEqual((row['candidate'],row['baseline'],row['candidate_only_failure'],row['baseline_only_failure']),
            ('SGAM','Relay',2,2))
        self.assertTrue(all(r['timing_shots']==0 for r in result['rows']))


if __name__=='__main__':unittest.main()
