"""Synthetic scientific-output regressions; never load a native decoder."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('first_paper_summary',ROOT/'scripts/sgam_first_paper_summary.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def arm(codes,valid,it=None,q=None,ids=None):
    n=len(codes)
    return dict(shot_id=np.arange(n,dtype=np.uint64) if ids is None else np.asarray(ids,dtype=np.uint64),
                predicted=np.asarray(codes,dtype=np.uint8)[:,None],valid=np.asarray(valid,dtype=bool),
                iterations=np.asarray([2]*n if it is None else it,dtype=np.int64),
                decoder_seconds=np.full(n,.01),prior_cost=np.asarray([1.]*n if q is None else q),
                executed=np.full(n,True,dtype=bool))


class SummaryTests(unittest.TestCase):
    def test_main_ler_includes_invalid_hard_decision_and_strict_is_separate(self):
        a=arm([0,1,0,1],[False,False,True,True])
        result=m.metrics(a,np.zeros((4,1),dtype=np.uint8))
        self.assertEqual((result['errors'],result['strict'],result['invalid'],result['valid_logical'],result['invalid_correct']), (2,3,2,1,1))

    def test_strict_primary_counts_invalid_correct_and_numeric_separately(self):
        a=arm([0,1,0,1],[False,False,True,True])
        a['numeric_failure']=np.array([True,False,False,False])
        result=m.metrics(a,np.zeros((4,1),dtype=np.uint8),'strict_failure')
        self.assertEqual((result['errors'],result['strict'],result['observable_errors'],result['numeric_failures']),(3,3,2,1))
        self.assertEqual(result['rate'],.75)
        self.assertEqual(result['observable_rate'],.5)
        legacy=m.metrics(a,np.zeros((4,1),dtype=np.uint8))
        self.assertEqual(legacy['errors'],2)
        self.assertEqual(legacy['strict'],3)

    def test_numeric_mask_boolean_and_endpoint_explicit(self):
        a=arm([0],[True]);a['numeric_nonfinite']=np.array([1],dtype=np.uint8)
        with self.assertRaisesRegex(ValueError,'bool mask'):
            m.metrics(a,np.zeros((1,1),dtype=np.uint8),'strict_failure')
        with self.assertRaisesRegex(ValueError,'unknown primary'):
            m.metrics(a,np.zeros((1,1),dtype=np.uint8),'silent_new_endpoint')

    def test_nonfinite_representation_does_not_override_true_correction(self):
        # Valid+correct Inf, valid+wrong Inf, invalid+raw-correct Inf, finite correct.
        a=arm([0,1,0,0],[True,True,False,True],it=[4834,100,10000,2])
        a['numeric_nonfinite']=np.array([True,True,True,False])
        truth=np.zeros((4,1),dtype=np.uint8)
        result=m.metrics(a,truth,'strict_failure')
        self.assertEqual((result['errors'],result['strict'],result['numeric_failures']),(2,2,2))
        self.assertEqual(result['numeric_nonfinite_shots'],3)
        self.assertEqual(result['numeric_nonfinite_valid_shots'],2)
        self.assertEqual(result['numeric_nonfinite_valid_correct_shots'],1)
        self.assertEqual(result['numeric_nonfinite_valid_logical_errors'],1)
        self.assertEqual(result['numeric_nonfinite_invalid_shots'],1)
        b=arm([0,0,0,0],[True]*4)
        paired=m.paired_counts(a,b,truth,'strict_failure')
        self.assertEqual(paired['method_only_error'],2)
        curve=m.convergence(a,[4833,4834,10000],strict_cutoff_truth=truth)
        self.assertEqual([x['strict_failures_at_budget'] for x in curve],[3,2,2])
        a['prior_cost']=np.array([1.,3.,1.,1.]);b['prior_cost']=np.array([2.,2.,2.,2.])
        selected=m.select_minprior({'a':a,'b':b},['a','b'])
        np.testing.assert_array_equal(selected['numeric_nonfinite'],[True,False,False,False])
        self.assertEqual(m.metrics(selected,truth,'strict_failure')['errors'],0)

    def test_paired_strict_does_not_credit_invalid_raw_correct_output(self):
        a=arm([0,0],[False,True]);b=arm([0,1],[True,True]);truth=np.zeros((2,1),dtype=np.uint8)
        strict=m.paired_counts(a,b,truth,'strict_failure')
        observable=m.paired_counts(a,b,truth)
        self.assertEqual((strict['method_only_error'],strict['reference_only_error']),(1,1))
        self.assertEqual((observable['method_only_error'],observable['reference_only_error']),(0,1))

    def test_ensemble_minprior_tie_and_all_invalid_preserve_primary(self):
        a=arm([1,0,1],[False,True,True],it=[5,1,2],q=[np.nan,2.,1.])
        b=arm([0,1,0],[False,True,True],it=[5,3,4],q=[-np.inf,1.,1.])
        result=m.select_minprior({'a':a,'b':b},['a','b'])
        np.testing.assert_array_equal(result['logical_code'],[1,1,1])
        np.testing.assert_array_equal(result['valid'],[False,True,True])
        np.testing.assert_array_equal(result['ideal_parallel_iterations'],[5,3,4])
        np.testing.assert_array_equal(result['iterations'],[10,4,6])
        np.testing.assert_array_equal(result['selected_member'],[0,1,0])

    def test_valid_nonfinite_quality_and_misaligned_ids_rejected(self):
        a=arm([0],[True],q=[np.inf]);b=arm([0],[True])
        with self.assertRaisesRegex(ValueError,'finite'):
            m.select_minprior({'a':a,'b':b},['a','b'])
        a=arm([0],[True],ids=[9])
        with self.assertRaisesRegex(ValueError,'identity'):
            m.select_minprior({'a':a,'b':b},['a','b'])

    def test_convergence_keeps_failed_shots_in_denominator(self):
        a=arm([0,1,0],[True,True,False],it=[0,10,10])
        result=m.convergence(a,[0,5,10])
        self.assertEqual([x['unconverged'] for x in result],[2,2,1])
        self.assertEqual(result[-1]['shots'],3)

    def test_strict_cutoff_keeps_early_logical_error_late_success_and_invalid(self):
        a=arm([1,0,0],[True,True,False],it=[2,10,10])
        rows=m.convergence(a,[0,2,5,10],strict_cutoff_truth=np.zeros((3,1),dtype=np.uint8))
        self.assertEqual([x['unconverged'] for x in rows],[3,2,2,1])
        self.assertEqual([x['strict_failures_at_budget'] for x in rows],[3,3,3,2])
        self.assertEqual(rows[-1]['strict_failure_rate_at_budget'],2/3)
        self.assertNotIn('strict_failures_at_budget',m.convergence(a,[10])[0])
        warm=dict(kind='relay',kwargs=dict(num_sets=1,stop_nconv=1,stopping_criterion='nconv'))
        self.assertTrue(m.strict_cutoff_supported(warm,'DMem-warm'))
        self.assertFalse(m.strict_cutoff_supported(warm,'Relay'))
        warm['kwargs']['num_sets']=2
        self.assertFalse(m.strict_cutoff_supported(warm,'DMem-warm'))
        self.assertFalse(m.strict_cutoff_supported(dict(kind='ensemble'),'SGAM-ensemble'))

    def test_unknown_osd_iterations_remain_unknown_not_zero(self):
        a=arm([0,1],[True,True],it=[-1,-1],q=[np.nan,np.nan])
        result=m.metrics(a,np.zeros((2,1),dtype=np.uint8))
        self.assertIsNone(result['mean_iterations'])
        self.assertIsNone(result['total_iterations'])
        self.assertIsNone(result['mean_ideal_parallel_iterations'])
        self.assertEqual(result['unknown_iteration_shots'],2)

    def test_binomial_and_paired_direction(self):
        z=m.rate_interval(0,500000)
        self.assertAlmostEqual(z['zero_one_sided_upper_95'],5.991446598e-6,places=14)
        a=arm([0,0,0,1],[True]*4);b=arm([1,1,0,1],[True]*4)
        result=m.paired_result(m.paired_counts(a,b,np.zeros((4,1),dtype=np.uint8)))
        self.assertEqual(result['method_only_error'],0)
        self.assertEqual(result['reference_only_error'],2)
        self.assertEqual(result['rate_difference'],-.5)
        self.assertEqual(result['mcnemar_exact_two_sided_p'],.5)
        self.assertEqual(m.holm([.01,.03,.04]),[.03,.06,.06])
        identical=m.paired_result(dict(shots=100,neither_error=100,method_only_error=0,reference_only_error=0,both_error=0))
        self.assertLess(identical['paired_difference_cp_bonferroni95'][0],0)
        self.assertGreater(identical['paired_difference_cp_bonferroni95'][1],0)

    def fixture(self,root):
        cells=[]
        for cid,phase,seed in [('seed1','accuracy',1),('seed2','accuracy',2),('timing','timing',1)]:
            cell=dict(id=cid,phase=phase,n=72,p=.004,seed=seed,cohort='shared',shots=3,
                      arms=[dict(id=x,cap=10) for x in ('SGAM','Mem','e1','e2','Relay')],
                      ensemble=dict(id='SGAM-ensemble',members=['e1','e2']))
            folder=root/'cells'/cid;folder.mkdir(parents=True)
            np.savez(folder/'samples.npz',shot_id=np.arange(3,dtype=np.uint64),truth=np.zeros((3,1),dtype=np.uint8))
            values={'SGAM':arm([0,0,1],[True]*3), 'Mem':arm([1,0,1],[True]*3),
                    'e1':arm([0,1,1],[True]*3,q=[1,2,1]),'e2':arm([1,0,1],[True]*3,q=[2,1,2]),
                    'Relay':arm([1,0,1],[True]*3)}
            for name,a in values.items():
                for start,stop in [(0,2),(2,3)]:
                    block=folder/'arms'/name/f'{start:012d}.npz';block.parent.mkdir(parents=True,exist_ok=True)
                    np.savez(block,**{k:v[start:stop] for k,v in a.items()})
                    digest=hashlib.sha256(block.read_bytes()).hexdigest()
                    block.with_suffix('.json').write_text(json.dumps(dict(npz_sha256=digest)))
            cells.append(cell)
        return dict(cells=cells,summary_comparisons=[['SGAM','Mem']],summary_expected_comparisons=2)

    def test_finalize_pools_seed_cells_but_keeps_timing_separate(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            result=m.finalize(manifest,root)
            self.assertEqual(len(result['paired']),2)
            self.assertTrue(all(x['shots']==6 and x['holm_family_size']==2 for x in result['paired']))
            sg=[x for x in result['pooled'] if x['method']=='SGAM']
            self.assertEqual({(x['phase'],x['shots']) for x in sg},{('accuracy',6),('timing',3)})
            self.assertTrue((root/'convergence.csv').is_file())
            # Re-aggregation is deterministic and involves no experiment execution.
            self.assertEqual(result,m.finalize(manifest,root))

    def test_finalize_strict_endpoint_and_mixed_legacy_numeric_flags(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            # Only first Mem block has new numeric metadata; historical blocks
            # without it must be read as False, not dropped or called unknown.
            for cell in manifest['cells']:
                block=root/'cells'/cell['id']/'arms/Mem/000000000000.npz'
                with np.load(block) as z:values={k:z[k].copy() for k in z.files}
                values['predicted'][0]=0;values['valid'][0]=False
                values['numeric_failure']=np.array([True,False])
                np.savez(block,**values)
                block.with_suffix('.json').write_text(json.dumps(dict(npz_sha256=hashlib.sha256(block.read_bytes()).hexdigest())))
            legacy=m.finalize(manifest,root)
            manifest['primary_endpoint']='strict_failure'
            result=m.finalize(manifest,root)
            self.assertEqual(result['endpoint'],'invalid_or_valid_logical_mismatch')
            row=next(x for x in result['pooled'] if x['method']=='Mem' and x['phase']=='accuracy')
            self.assertEqual((row['shots'],row['errors'],row['observable_errors'],row['numeric_failures']),(6,4,2,2))
            paired=next(x for x in result['paired'] if x['reference']=='Mem')
            oldpaired=next(x for x in legacy['paired'] if x['reference']=='Mem')
            self.assertEqual((paired['reference_errors'],oldpaired['reference_errors']),(4,2))
            self.assertTrue(all(x['primary_endpoint']=='strict_failure' for x in result['pooled']+result['paired']))

    def test_finalize_valid_nonfinite_requires_selected_policy_and_preserves_success(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            manifest['primary_endpoint']='strict_failure'
            block=root/'cells/seed1/arms/Mem/000000000000.npz'
            with np.load(block) as z:values={k:z[k].copy() for k in z.files}
            values['predicted'][0]=0
            values['numeric_nonfinite']=np.array([True,False])
            np.savez(block,**values)
            block.with_suffix('.json').write_text(json.dumps(dict(npz_sha256=hashlib.sha256(block.read_bytes()).hexdigest())))
            with self.assertRaisesRegex(ValueError,'explicit hard_decision'):
                m.finalize(manifest,root)
            manifest['nonfinite_outcome_policy']='always_failure'
            with self.assertRaisesRegex(ValueError,'unsupported nonfinite'):
                m.finalize(manifest,root)
            manifest['nonfinite_outcome_policy']='hard_decision'
            result=m.finalize(manifest,root)
            row=next(x for x in result['pooled'] if x['method']=='Mem' and x['phase']=='accuracy')
            self.assertEqual((row['errors'],row['strict'],row['numeric_nonfinite_shots'],row['numeric_failures']),(3,3,1,0))
            self.assertEqual(row['numeric_nonfinite_valid_correct_shots'],1)
            self.assertEqual(result['nonfinite_outcome_policy'],'hard_decision')

    def test_deferred_mem_keeps_original_holm_family_and_no_fabricated_result(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            for cell in manifest['cells']:
                cell['arms']=[a for a in cell['arms'] if a['id']!='Mem']
            manifest['deferred_arms']=['Mem']
            result=m.finalize(manifest,root)
            self.assertTrue(result['complete'])
            self.assertFalse(result['paper_experiment_complete'])
            self.assertEqual(result['completion_scope'],'declared non-deferred arms only')
            self.assertEqual(len(result['paired']),1)
            self.assertEqual(len(result['pending_comparisons']),1)
            actual=result['paired'][0];pending=result['pending_comparisons'][0]
            self.assertEqual(actual['holm_family_size'],2)
            self.assertEqual(actual['holm_pending_family_members'],1)
            self.assertEqual(actual['mcnemar_exact_two_sided_p'],.5)
            self.assertEqual(actual['holm_adjusted_p'],1.)
            self.assertEqual(pending['reference'],'Mem')
            self.assertIsNone(pending['shots'])
            self.assertIsNone(pending['mcnemar_exact_two_sided_p'])
            self.assertIsNone(pending['holm_adjusted_p'])
            self.assertTrue((root/'paired-pending.json').is_file())
            del manifest['deferred_arms']
            with self.assertRaisesRegex(ValueError,'planned paired'):
                m.finalize(manifest,root)

    def test_deferred_arm_cannot_still_be_scheduled(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            manifest['deferred_arms']=['Mem']
            with self.assertRaisesRegex(ValueError,'still scheduled'):
                m.finalize(manifest,root)

    def test_finalize_rejects_missing_or_altered_committed_block(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            block=root/'cells/seed1/arms/SGAM/000000000002.npz'
            block.unlink()
            with self.assertRaisesRegex(ValueError,'incomplete'):
                m.finalize(manifest,root)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=self.fixture(root)
            block=root/'cells/seed1/arms/SGAM/000000000002.npz'
            block.write_bytes(block.read_bytes()+b'tamper')
            with self.assertRaisesRegex(ValueError,'hash'):
                m.finalize(manifest,root)


if __name__=='__main__':
    unittest.main()
