"""No-native checks for the circuit pilot's changed scientific boundaries."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import Future

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
SPEC=importlib.util.spec_from_file_location('circuit_pilot_test',ROOT/'scripts/run_sgam_qldpc_circuit_pilot.py')
runner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(runner)
DESIGN=json.loads((ROOT/'docs/experiments/plans/sgam_kasai_lp20_circuit_xmemory_pilot_and_formal_20261103.json').read_text())


class CircuitPilotTests(unittest.TestCase):
    def test_complete_coset_width_and_nonzero_bias_rejected(self):
        physical = dict(H=sparse.csr_matrix((4, 7)), O=sparse.csr_matrix((16, 7)),
                        syndrome_bias=np.zeros(4, np.uint8), observable_bias=np.zeros(16, np.uint8))
        meta = dict(k=16, num_observables=16)
        runner.require_complete_zero_bias_inputs(physical, meta)
        for key in ('syndrome_bias', 'observable_bias'):
            bad = copy.deepcopy(physical); bad[key][-1] = 1
            with self.assertRaisesRegex(ValueError, 'require zero'):
                runner.require_complete_zero_bias_inputs(bad, meta)
        with self.assertRaisesRegex(ValueError, 'complete logical'):
            runner.require_complete_zero_bias_inputs(physical, dict(k=15, num_observables=16))

    def test_no_control_design_has_only_declared_direct_arms(self):
        design = copy.deepcopy(DESIGN)
        del design['control']
        design['arms'] = [a for a in design['arms'] if a['id'] in ('BP', 'SGAM', 'Relay')]
        self.assertEqual(len(runner.arms_for(design, 'formal', 1)), 18)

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

    def test_recovery_accepts_only_removed_osd_with_original_source_and_seeds(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-prior-') as tmp:
            root=Path(tmp);old=root/'prior';old.mkdir()
            original=root/'original-design.json';runner.shared.save_json(original,DESIGN)
            runner.shared.save_json(old/'design.json',DESIGN)
            runtime=dict(core=DESIGN['core'],block_shots=16)
            runner.shared.save_json(old/'run.json',dict(identity='old',design_sha256=runner.shared.digest(original),
                design_path=str(original),stage='all',runtime=runtime))
            runner.shared.save_json(old/'status.json',dict(state='stopped'))
            runner.shared.save_json(old/'stopped.json',dict(reason='drained'))
            new=copy.deepcopy(DESIGN);new['arms']=[a for a in new['arms'] if a['id']!='BP_OSD']
            new['status']='recovery';new['pilot']['accuracy_native_api_calls']=88000
            runtime['prior_run']=dict(root=str(old),identity='old',design_sha256=runner.shared.digest(original),excluded_arms=['BP_OSD'])
            context=runner.prior_context(new,runtime,'all')
            self.assertEqual(context['root'],old)
            changed=copy.deepcopy(new);changed['pilot']['data_seeds']['lp20'][0]+=1
            with self.assertRaisesRegex(ValueError,'budget/seed'):
                runner.prior_context(changed,runtime,'all')
            changed=copy.deepcopy(new);changed['pilot']['shots_per_seed']+=1
            with self.assertRaisesRegex(ValueError,'budget/seed'):
                runner.prior_context(changed,runtime,'all')
            changed=copy.deepcopy(new);changed['arms'][0]['cap']=3000
            with self.assertRaisesRegex(ValueError,'only remove'):
                runner.prior_context(changed,runtime,'all')
            runtime['block_shots']=8
            with self.assertRaisesRegex(ValueError,'block boundaries'):
                runner.prior_context(new,runtime,'all')

    def test_reuse_completed_cost_filters_osd_but_preserves_its_original_cost(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-completed-') as tmp:
            root=Path(tmp);old=root/'prior';new=root/'recovery';old.mkdir();new.mkdir()
            spec=dict(id='cost-lp20',stage='cost');cell=old/spec['id'];cell.mkdir()
            runner.shared.save_json(cell/'inputs-ready.json',dict(spec=spec))
            summary=dict(spec=spec,rows=[dict(arm=a,seed=1,timing_shots=0) for a in ('SGAM','BP_OSD')],
                convergence=[],paired=[dict(candidate='SGAM',baseline='BP_OSD')],
                arm_costs=[dict(arm='SGAM',calls=20,total_api_seconds=2.,mean_api_seconds=.1),
                    dict(arm='BP_OSD',calls=20,total_api_seconds=7400.,mean_api_seconds=370.)])
            runner.shared.save_json(cell/'summary.json',summary)
            runner.shared.save_json(cell/'completed.json',dict(spec=spec,run_identity='old'))
            before=(cell/'summary.json').read_bytes();progress=dict(cost=0,timing=0)
            got=runner.reuse_completed_cell(new,'new',spec,dict(root=old,identity='old',excluded_arms=['BP_OSD']),progress)
            self.assertEqual([r['arm'] for r in got['rows']],['SGAM'])
            self.assertEqual(got['paired'],[])
            self.assertEqual(got['reuse']['excluded_arm_costs'][0]['total_api_seconds'],7400.)
            self.assertEqual((new/spec['id']/'prior-summary.json').read_bytes(),before)
            self.assertEqual((cell/'summary.json').read_bytes(),before)
            self.assertEqual(progress,dict(cost=20,timing=0))
            design=copy.deepcopy(DESIGN);design['arms']=[a for a in design['arms'] if a['id']!='BP_OSD']
            estimate=runner.estimate_pilot_cost(summary,design,dict(workers=16))
            self.assertAlmostEqual(estimate['mean_sum_native_api_seconds'],.1)

    def test_reuse_inputs_keeps_original_samples_and_truth_out_of_worker_physical(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-inputs-') as tmp:
            root=Path(tmp);old=root/'prior';new=root/'recovery';old.mkdir();new.mkdir()
            spec=dict(id='pilot-kasai',code='kasai',stage='pilot',data_seeds=[17],shots_per_seed=2)
            runner.shared.save_json(old/'inputs-ready.json',dict(spec=spec,H_shape=[2,3],O_shape=[580,3]))
            for name in ('circuit.stim','model.dem'):(old/name).write_text('')
            sparse.save_npz(old/'H.npz',sparse.csr_matrix([[1,0,1],[0,1,1]],dtype=np.uint8))
            sparse.save_npz(old/'O.npz',sparse.csr_matrix((580,3),dtype=np.uint8))
            runner.shared.save_npz(old/'priors-biases.npz',dict(priors=np.full(3,.01),syndrome_bias=np.zeros(2,np.uint8),observable_bias=np.zeros(580,np.uint8)))
            runner.shared.save_npz(old/'samples-17.npz',dict(detectors=np.zeros((2,2),np.uint8),truth=np.zeros((2,580),np.uint8),shot_id=np.arange(2,dtype=np.uint64)))
            directory,physical,datasets,_=runner.reuse_inputs(new,spec,old)
            self.assertEqual((directory/'samples-17.npz').read_bytes(),(old/'samples-17.npz').read_bytes())
            self.assertNotIn('truth',physical)
            self.assertEqual(datasets[17]['truth'].shape,(2,580))
            self.assertEqual(runner.shared.read_json(directory/'input-reuse.json')['new_physical_shots'],0)

    def test_recovery_reuses_published_block_bytes_and_dispatches_only_missing_rows(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-blocks-') as tmp:
            root=Path(tmp);old=root/'prior';directory=root/'recovery';old.mkdir();directory.mkdir()
            for base in (old,directory):
                for folder in ('blocks','numeric-events'):(base/folder).mkdir()
            spec=dict(id='pilot-toy',code='kasai',stage='pilot',data_seeds=[17],shots_per_seed=4,timing_per_seed=0)
            datasets={17:dict(detectors=np.zeros((4,2),np.uint8),shot_id=np.arange(4,dtype=np.uint64))}
            runtime=dict(workers=1,block_shots=2);tasks=list(runner.tasks_for(directory,'new',spec,datasets,DESIGN,'accuracy',2,['BP']))
            base,binding,task=tasks[0];old_base=old/'blocks'/base.name
            arrays=dict(shot_id=task[2],valid=np.ones(2,bool),numeric_nonfinite=np.zeros(2,bool))
            runner.shared.publish(old_base,arrays,dict(binding,run_identity='old'))
            old_bytes=old_base.with_suffix('.npz').read_bytes();submitted=[]
            class Pool:
                def __enter__(self):return self
                def __exit__(self,*args):return False
                def submit(self,function,task):
                    submitted.append(task[2].tolist());future=Future()
                    future.set_result((dict(shot_id=task[2],valid=np.ones(len(task[2]),bool),numeric_nonfinite=np.zeros(len(task[2]),bool)),{}))
                    return future
            progress=dict(pilot=0);old_stop=runner.STOP;runner.STOP=False
            try:
                with patch.object(runner,'ProcessPoolExecutor',return_value=Pool()),patch.object(runner,'safe_resources',return_value=(True,10**12,10**12)):
                    runner.run_phase(root,directory,'new',spec,datasets,{},DESIGN,runtime,'accuracy',progress,['BP'],dict(root=old.parent,identity='old'),old)
            finally:runner.STOP=old_stop
            self.assertEqual(submitted,[[2,3]])
            self.assertEqual(base.with_suffix('.npz').read_bytes(),old_bytes)
            self.assertEqual(progress['pilot'],4)
            reuse=runner.shared.read_json(base.with_suffix('.json'))
            self.assertEqual((reuse['actual_native_returns'],reuse['reused_returns']),(0,2))
            self.assertEqual(reuse['identity'],binding)
            loaded=runner.load_phase(directory,'new',spec,datasets,DESIGN,runtime,'accuracy',['BP'])
            self.assertEqual(loaded[(17,'BP')]['shot_id'].tolist(),[0,1,2,3])
            second_base,second_binding,second_task=tasks[1]
            # A prior uncommitted NPZ is preserved and is not admitted as a result.
            runner.shared.save_npz((old/'blocks'/second_base.name).with_suffix('.npz'),dict(shot_id=second_task[2]))
            self.assertFalse(runner.reuse_block(second_base,second_binding,second_task,directory,dict(identity='old'),old))

    def test_all_published_blocks_reuse_without_any_submit(self):
        with tempfile.TemporaryDirectory(prefix='qldpc-full-reuse-') as tmp:
            root=Path(tmp);source=root/'prior';directory=root/'recovery';source.mkdir();directory.mkdir()
            for cell in (source,directory):
                for folder in ('blocks','numeric-events'):(cell/folder).mkdir()
            spec=dict(id='cost-toy',code='kasai',stage='cost',data_seeds=[17],shots_per_seed=2,timing_per_seed=0)
            datasets={17:dict(detectors=np.zeros((2,2),np.uint8),shot_id=np.arange(2,dtype=np.uint64))}
            base,binding,task=next(runner.tasks_for(directory,'new',spec,datasets,DESIGN,'accuracy',2,['BP']))
            arrays=dict(shot_id=task[2],valid=np.ones(2,bool),numeric_nonfinite=np.zeros(2,bool))
            runner.shared.publish(source/'blocks'/base.name,arrays,dict(binding,run_identity='old'))
            class Pool:
                def __enter__(self):return self
                def __exit__(self,*args):return False
                def submit(self,*args):raise AssertionError('a completed block must not be dispatched')
            progress=dict(cost=0)
            with patch.object(runner,'STOP',False),patch.object(runner,'ProcessPoolExecutor',return_value=Pool()),patch.object(runner,'safe_resources',return_value=(True,10**12,10**12)):
                runner.run_phase(root,directory,'new',spec,datasets,{},DESIGN,dict(workers=1,block_shots=2),'accuracy',progress,['BP'],dict(root=source,identity='old'),source)
            loaded,receipt=runner.shared.saved(base,binding)
            self.assertEqual(loaded['shot_id'].tolist(),[0,1])
            self.assertEqual(receipt['identity']['run_identity'],'new')
            self.assertEqual(progress['cost'],2)

    def test_stop_before_preparing_new_cell(self):
        old=runner.STOP;runner.STOP=True
        try:
            with self.assertRaises(runner.paper.ControlledStop),patch.object(runner,'prepare_cell') as prepare:
                runner.run_cell(None,None,DESIGN,{},dict(id='must-not-prepare'),{})
            prepare.assert_not_called()
        finally:runner.STOP=old


if __name__=='__main__':unittest.main()
