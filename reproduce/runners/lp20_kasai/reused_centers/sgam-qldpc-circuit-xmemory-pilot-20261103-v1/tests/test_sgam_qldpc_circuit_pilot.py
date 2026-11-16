"""No-native checks for the circuit pilot's changed scientific boundaries."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
SPEC=importlib.util.spec_from_file_location('circuit_pilot_test',ROOT/'scripts/run_sgam_qldpc_circuit_pilot.py')
runner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(runner)
DESIGN=json.loads((ROOT/'docs/experiments/plans/sgam_kasai_lp20_circuit_xmemory_pilot_and_formal_20261103.json').read_text())


class CircuitPilotTests(unittest.TestCase):
    def test_frozen_roster_budget_and_replica_seed_are_explicit(self):
        a=runner.arms_for(DESIGN,'pilot',1);b=runner.arms_for(DESIGN,'pilot',2)
        self.assertEqual(len(a),23)
        self.assertEqual(sum(x['cap'] for x in a if x['id'].startswith('M') and x['id'][1:].isdigit()),18075)
        self.assertEqual([x['id'] for x in a],[x['id'] for x in b])
        self.assertEqual(next(x for x in a if x['id']=='Relay')['kwargs']['pre_iter'],80)
        self.assertEqual(next(x for x in a if x['id']=='BP_OSD')['kwargs'],{})
        for x,y in zip(a,b):
            if x['kind']!='bp_osd':
                self.assertEqual((x['kwargs']['seed'],y['kwargs']['seed']),(1,2))
                self.assertEqual(x['numeric_failure_policy'],runner.paper.RETURNED_POLICY)
        self.assertEqual([a['id'] for a in runner.arms_for(DESIGN,'locator',1)],['Relay'])

    def test_locator_decisions_use_only_relay_and_stay_bounded(self):
        rows=[dict(p=.0005,strict_rate=.005),dict(p=.001,strict_rate=.045),dict(p=.002,strict_rate=.2)]
        self.assertEqual(runner.choose_center(rows,DESIGN['locator']),.001)
        self.assertAlmostEqual(runner.next_locator_p([dict(p=.001,strict_rate=.01),dict(p=.002,strict_rate=.2)]),.0015)
        self.assertEqual(runner.next_locator_p([dict(p=.001,strict_rate=0.)]),.002)
        self.assertEqual(runner.next_locator_p([dict(p=.001,strict_rate=.5)]),.0005)
        self.assertIsNone(runner.choose_center([dict(p=.001,strict_rate=0.)],DESIGN['locator']))

    def test_samples_and_cost_probe_are_disjoint_from_pilot(self):
        code=DESIGN['codes'][0]
        locator=runner.cell_spec(DESIGN,code,'locator',.001,trial=1)
        cost=runner.cell_spec(DESIGN,code,'cost',.001)
        pilot=runner.cell_spec(DESIGN,code,'pilot',.001)
        self.assertEqual(locator['data_seeds'],[64111011,64111012])
        self.assertEqual((locator['shots_per_seed'],cost['shots_per_seed'],pilot['shots_per_seed']),(500,20,1000))
        self.assertFalse(set(locator['data_seeds'])&set(pilot['data_seeds']))
        self.assertFalse(set(cost['data_seeds'])&set(pilot['data_seeds']))
        self.assertEqual(runner.cell_spec(DESIGN,code,'pilot',.001,smoke_shots=1)['shots_per_seed'],1)

    def test_minprior_selects_real_correction_and_keeps_wide_logical_labels(self):
        def row(pred,valid,cost,corr,it):
            return dict(shot_id=np.array([5,6],np.uint64),predicted=pred,valid=np.array(valid,bool),
                numeric_nonfinite=np.array([False,True]),prior_cost=np.array(cost,float),
                corrections=np.array(corr,np.uint8),iterations=np.array(it),decoder_seconds=np.array([.1,.2]))
        p=np.zeros((2,580),np.uint8);p[0,579]=1
        a=row(p,[True,False],[2.,np.nan],[[1],[2]],[2,1205])
        b=row(np.zeros_like(p),[True,False],[1.,np.nan],[[3],[4]],[3,1205])
        got=runner.minprior({'M01':a,'M02':b},['M01','M02'])
        self.assertEqual(got['chosen_member'].tolist(),[1,0])
        self.assertEqual(got['corrections'].tolist(),[[3],[2]])
        self.assertEqual(got['any_valid'].tolist(),[True,False])
        self.assertEqual(got['predicted'].shape,(2,580))
        self.assertEqual(got['ideal_depth'].tolist(),[3,1205])
        self.assertEqual(got['sum_iterations'].tolist(),[5,2410])
        bad=copy.deepcopy(a);bad['prior_cost'][0]=np.nan
        with self.assertRaisesRegex(ValueError,'finite'):
            runner.minprior({'M01':bad},['M01'])

    def test_worker_cache_does_not_reuse_another_algorithm_seed(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-circuit-cache-') as tmp:
            directory=Path(tmp);(directory/'failures').mkdir();(directory/'numeric-events').mkdir()
            runner.WORK=dict(module=object(),physical={},constraints=None,directory=directory,decoders={})
            constructed=[]
            def construct(module,arm,physical):
                constructed.append(arm['kwargs']['seed']);return object()
            def decode(decoder,arm,physical,syndromes,ids,constraints,base,**kwargs):
                return {'shot_id':ids.copy()}
            one=next(a for a in runner.arms_for(DESIGN,'pilot',1) if a['id']=='SGAM')
            two=next(a for a in runner.arms_for(DESIGN,'pilot',2) if a['id']=='SGAM')
            with patch.object(runner.paper,'construct',side_effect=construct),patch.object(runner.paper,'decode_rows',side_effect=decode):
                for i,arm in enumerate((one,one,two)):
                    runner.decode_block((arm,np.array([[0,1]],np.uint8),np.array([0],np.uint64),f't{i}'))
            self.assertEqual(constructed,[1,2])

    def test_summary_preserves_logical_579_and_nonfinite_correct_success(self):
        seeds=[64112021,64112022];truth=np.zeros((2,580),np.uint8)
        datasets={s:dict(truth=truth.copy(),shot_id=np.array([0,1],np.uint64)) for s in seeds}
        raw={};timing={}
        for s in seeds:
            for arm in ('SGAM','BP'):
                pred=truth.copy();valid=np.ones(2,bool)
                if arm=='SGAM':pred[1,579]=1
                else:valid[0]=False
                arrays=dict(shot_id=np.array([0,1],np.uint64),predicted=pred,valid=valid,
                    numeric_nonfinite=np.array([True,True]),iterations=np.array([1,10000]),
                    decoder_seconds=np.array([.1,.3]))
                raw[(s,arm)]=arrays;timing[(s,arm)]={k:v[:1].copy() for k,v in arrays.items()}
        spec=dict(id='toy',code='kasai',p=.001,stage='pilot',data_seeds=seeds,shots_per_seed=2,timing_per_seed=1)
        def load(*args):return timing if args[6]=='timing' else raw
        with tempfile.TemporaryDirectory(prefix='qldpc-circuit-summary-') as tmp,patch.object(runner,'load_phase',side_effect=load):
            result=runner.summarize_cell(Path(tmp),Path(tmp),'identity',spec,datasets,DESIGN,{},['SGAM','BP'])
        row=next(r for r in result['rows'] if r['arm']=='SGAM' and r['seed']=='pooled')
        self.assertEqual((row['shots'],row['strict_failures'],row['numeric_nonfinite'],row['numeric_strict']),(4,2,4,2))
        self.assertEqual(row['invalid'],0)
        pair=next(r for r in result['paired'] if r['seed']=='pooled')
        self.assertEqual((pair['candidate_only_failure'],pair['baseline_only_failure']),(2,2))
        self.assertEqual(row['timing_shots'],2)

    def test_cost_projection_does_not_double_count_derived_ensemble(self):
        summary=dict(arm_costs=[dict(arm='SGAM',mean_api_seconds=1.),dict(arm='M01',mean_api_seconds=2.),
                                     dict(arm='SGAM-ensemble',mean_api_seconds=2.)])
        projection=runner.estimate_pilot_cost(summary,DESIGN,{'workers':16})
        self.assertEqual(projection['mean_sum_native_api_seconds'],3.)
        self.assertEqual(projection['predicted_accuracy_seconds'],375.)

    def test_stop_before_preparing_new_cell(self):
        old=runner.STOP;runner.STOP=True
        try:
            with self.assertRaises(runner.paper.ControlledStop),patch.object(runner,'prepare_cell') as prepare:
                runner.run_cell(None,None,DESIGN,{},dict(id='must-not-prepare'),{})
            prepare.assert_not_called()
        finally:runner.STOP=old


if __name__=='__main__':unittest.main()
