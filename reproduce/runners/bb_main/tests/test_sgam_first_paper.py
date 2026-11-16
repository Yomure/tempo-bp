"""Synthetic controller tests; do not import native relay_bp or sample noise."""
from concurrent.futures import Future
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('paper_runner_tested', ROOT / 'scripts/run_sgam_first_paper.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def physical(count=65):
    return dict(H=sparse.csr_matrix(np.array([[1,0,0],[0,1,1]], dtype=np.uint8)),
                O=sparse.csr_matrix(np.array([[1,1,0],[0,0,1]], dtype=np.uint8)),
                priors=np.array([.1,.2,.3], dtype=np.float64),
                syndrome_bias=np.array([1,1], dtype=np.uint8), observable_bias=np.array([1,0], dtype=np.uint8),
                detectors=np.zeros((count,2), dtype=np.bool_), truth=np.zeros((count,2), dtype=np.bool_),
                shot_id=np.arange(count, dtype=np.uint64)*3+np.uint64(17), identity={'source':'synthetic'})


def arm():
    return dict(id='SGAM', kind='standalone', cap=10, kwargs=dict(family='sgam', total_iter=10, seed=0))


def cell(count=65, phase='accuracy'):
    return dict(id='test', n=72, p=.004, phase=phase, seed=0, shots=count, arms=[arm()])


class Native:
    def __init__(self, bad=False): self.ids=[]; self.bad=bad
    def decode_candidates(self, syndrome, global_shot_id):
        self.ids.append(global_shot_id)
        correction=np.array([syndrome[0],syndrome[1],0],dtype=np.uint8)
        posterior=np.array([-np.inf if correction[0] else np.inf,-1. if correction[1] else 1.,1.])
        if self.bad: posterior[1]=np.inf
        return dict(decoding=correction,posterior_ratios=posterior,success=True,iterations=2,
                    global_shot_id=global_shot_id,decoding_quality=2.,prepass_iterations=0,
                    main_iterations=2,gamma_updates=0,candidate_count=1)
    def decode_detailed_batch(self, syndromes, shot_offset):
        return [self.decode_candidates(syndromes[0],shot_offset)]


class NumericNative(Native):
    def __init__(self, *, nan=False, iterations=10000, success=False, actually_valid=False):
        super().__init__();self.nan=nan;self.iterations=iterations;self.success=success;self.actually_valid=actually_valid
    def decode_candidates(self, syndrome, global_shot_id):
        out=super().decode_candidates(syndrome,global_shot_id)
        if not self.actually_valid:out['decoding'][1]=0
        out.update(success=self.success,iterations=self.iterations,main_iterations=self.iterations)
        out['posterior_ratios'][1]=np.nan if self.nan else np.inf
        return out


def numeric_arm(name='Mem'):
    return dict(id=name,kind='standalone',cap=10000,
                kwargs=dict(family='mem' if name=='Mem' else 'dmem',total_iter=10000,pre_iter=0,seed=0),
                numeric_failure_policy=m.NUMERIC_POLICY,numeric_failure_endpoint='strict_failure')


class HB:
    def __init__(self): self.values={'new_published_returns':0}
    def update(self,**kw): self.values.update(kw)
    def flush(self): pass


class Adapter:
    def __init__(self, mask=None, arrays=None): self.calls=[];self.mask=mask;self.arrays=arrays
    def load_reuse(self,manifest,c,a,start,stop,p):
        self.calls.append((start,stop))
        if self.mask is None:return None
        return dict(reusable=self.mask[start:stop],arrays={k:v[start:stop] for k,v in self.arrays.items()},source={'actual':'synthetic'})


class InlineExecutor:
    calls=[]; initializer_payloads=[]; fail_first=False
    def __init__(self,**kw):
        self.p=kw['initargs'][1];self.fail_dir=Path(kw['initargs'][2]);self.index=0
        self.initializer_payloads.append(self.p)
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def submit(self,fn,task):
        a,syndromes,ids,token=task
        self.calls.append((a['id'],ids.copy()));self.index+=1
        f=Future()
        if self.fail_first and self.index==1:
            f.set_exception(RuntimeError('synthetic failed worker'))
        else:
            result=m.decode_rows(Native(),a,self.p,syndromes,ids,m.shared.load_exact_constraints(ROOT),self.fail_dir/token)
            result['decoder_seconds'][:]=.001
            f.set_result(result)
        return f


class Tests(unittest.TestCase):
    def setUp(self):
        m._STOP=False;InlineExecutor.calls=[];InlineExecutor.initializer_payloads=[];InlineExecutor.fail_first=False
    def raw(self,p):
        return m.decode_rows(Native(),arm(),p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                             m.shared.load_exact_constraints(ROOT),Path('/unused/failure'))
    def run_cell(self,root,c,p,adapter=None,workers=2):
        return m.run_cell(root,{'run':'test'},{},c,p,adapter or Adapter(),workers,HB(),executor_factory=InlineExecutor)

    def test_global_ids_and_finite_native_returns(self):
        p=physical(3);d=Native()
        out=m.decode_rows(d,arm(),p,p['detectors']^p['syndrome_bias'],p['shot_id'],m.shared.load_exact_constraints(ROOT),Path('/unused/failure'))
        self.assertEqual(d.ids,[17,20,23]);self.assertEqual(out['shot_id'].tolist(),[17,20,23])
        m.validate_rows(out,arm(),p,p['detectors']^p['syndrome_bias'],p['shot_id'])

    def test_tail_exact_and_completed_resume_submits_nothing(self):
        p=physical(65)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=self.run_cell(root,cell(),p)
            self.assertEqual(a['native_returns'],65)
            self.assertEqual([len(x[1]) for x in InlineExecutor.calls],[64,1])
            InlineExecutor.calls=[]
            b=self.run_cell(root,cell(),p)
            self.assertEqual(b,dict(native_returns=0,reused_returns=0,saved_returns=65))
            self.assertEqual(InlineExecutor.calls,[])
            self.assertFalse(any(k in InlineExecutor.initializer_payloads[0] for k in ('truth','detectors','shot_id')))

    def test_mixed_reuse_only_decodes_missing_actual_ids(self):
        p=physical(7);raw=self.raw(p);mask=np.array([True,False,True,False,True,False,True])
        with tempfile.TemporaryDirectory() as tmp:
            counts=self.run_cell(Path(tmp),cell(7),p,Adapter(mask,raw))
            self.assertEqual(counts['native_returns'],3);self.assertEqual(counts['reused_returns'],4)
            self.assertEqual(InlineExecutor.calls[0][1].tolist(),[20,26,32])
            with np.load(Path(tmp)/'arms/SGAM/000000000000.npz') as z:
                self.assertEqual(z['shot_id'].tolist(),p['shot_id'].tolist())
                self.assertEqual(z['executed'].tolist(),(~mask).tolist())

    def test_timing_never_loads_accuracy_reuse(self):
        p=physical(4);ad=Adapter(np.ones(4,dtype=bool),self.raw(p))
        with tempfile.TemporaryDirectory() as tmp:
            counts=self.run_cell(Path(tmp),cell(4,'timing'),p,ad,workers=1)
            self.assertEqual(ad.calls,[]);self.assertEqual(counts['native_returns'],4)

    def test_cutoff_cannot_reuse_late_convergence(self):
        p=physical(1);raw=self.raw(p);raw['iterations'][0]=11
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'saved cap violated'):
                self.run_cell(Path(tmp),cell(1),p,Adapter(np.ones(1,dtype=bool),raw))
            self.assertEqual(InlineExecutor.calls,[])

    def test_nonensemble_unknown_old_quality_allowed_but_ensemble_rejected(self):
        p=physical(1);raw=self.raw(p);raw['prior_cost'][:]=np.nan
        with tempfile.TemporaryDirectory() as tmp:
            counts=self.run_cell(Path(tmp),cell(1),p,Adapter(np.ones(1,dtype=bool),raw))
            self.assertEqual(counts['reused_returns'],1)
        with tempfile.TemporaryDirectory() as tmp:
            c=cell(1);c['ensemble']={'id':'ensemble','members':['SGAM']}
            with self.assertRaisesRegex(RuntimeError,'finite saved native prior'):
                self.run_cell(Path(tmp),c,p,Adapter(np.ones(1,dtype=bool),raw))

    def test_free_infinity_preserved_without_publication(self):
        p=physical(1)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'failure'
            with self.assertRaisesRegex(ValueError,'nonfinite free'):
                m.decode_rows(Native(bad=True),arm(),p,p['detectors']^p['syndrome_bias'],p['shot_id'],m.shared.load_exact_constraints(ROOT),base)
            with np.load(base.with_suffix('.npz')) as z:
                self.assertTrue(np.isposinf(z['raw_posterior_ratios'][1]))
                self.assertEqual(int(z['shot_id']),17)
            self.assertIsNone(json.loads(base.with_suffix('.json').read_text())['unknown_unreturned_cost'])

    def test_failed_npz_still_attempts_json_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'fail'
            with patch.object(m,'save_npz',side_effect=OSError('disk failed')):
                m.preserve_failure(base,ValueError('native bad'),{'raw':np.array([np.inf])})
            record=json.loads(base.with_suffix('.json').read_text())
            self.assertIn('npz',record['write_errors']);self.assertIsNone(record['raw_evidence_sha256'])

    def test_worker_failure_drains_other_admitted_blocks_and_no_new_dispatch(self):
        p=physical(130);InlineExecutor.fail_first=True
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'all admitted workers drained'):
                self.run_cell(Path(tmp),cell(130),p,workers=2)
            self.assertEqual(len(InlineExecutor.calls),2)
            self.assertTrue((Path(tmp)/'arms/SGAM/000000000064.npz').exists())
            self.assertFalse((Path(tmp)/'arms/SGAM/000000000128.npz').exists())

    def test_stop_and_low_space_do_not_dispatch(self):
        p=physical(1)
        with tempfile.TemporaryDirectory() as tmp:
            m._STOP=True
            with self.assertRaises(m.ControlledStop): self.run_cell(Path(tmp),cell(1),p)
            self.assertEqual(InlineExecutor.calls,[])
        m._STOP=False
        with tempfile.TemporaryDirectory() as tmp,patch.object(m.shutil,'disk_usage',return_value=SimpleNamespace(free=1)):
            with self.assertRaises(m.ControlledStop): self.run_cell(Path(tmp),cell(1),p)
            self.assertEqual(InlineExecutor.calls,[])

    def test_changed_saved_correction_hash_is_rejected(self):
        p=physical(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.run_cell(root,cell(1),p)
            path=root/'arms/SGAM/000000000000.npz';path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(RuntimeError,'identity/bytes changed'):self.run_cell(root,cell(1),p)

    def test_full_run_accuracy_then_timing_and_zero_call_completed_resume(self):
        a=cell(3);t=cell(2,'timing');t['id']='timing'
        manifest=dict(core={'path':str(ROOT)},source_files={},adapter_path='adapter',adapter_sha256='a',
                      summary_path='summary',summary_sha256='b',cells=[a,t],deferred_arms=['Mem'])
        class Prepared(Adapter):
            def prepare_cell(self,manifest,c,root):return physical(c['shots'])
        class Summary:
            def finalize(self,manifest,root):
                rows=0
                for c in manifest['cells']:
                    with np.load(root/'cells'/c['id']/'samples.npz') as z:
                        rows+=len(z['truth'])
                return {'sample_rows':rows}
        calls=[];original=m.run_cell
        def inline(*args,**kw):
            calls.append(args[6])
            return original(*args,**kw,executor_factory=InlineExecutor)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'new';manifest['queue_lock']=str(Path(tmp)/'queue.lock')
            with patch.object(m,'check_sources'),patch.object(m.shared,'import_core'), \
                 patch.object(m,'load_module',side_effect=lambda path,*args:Prepared() if path=='adapter' else Summary()), \
                 patch.object(m,'run_cell',side_effect=inline):
                first=m.run(manifest,'sha',root,workers=2)
                self.assertTrue(first['complete']);self.assertFalse(first['full_design_complete'])
                self.assertEqual(first['deferred_arms'],['Mem'])
                self.assertEqual(first['new_native_returns_this_invocation'],5)
                self.assertEqual(calls,[2,1]);InlineExecutor.calls=[]
                second=m.run(manifest,'sha',root,workers=2,resume=True)
                self.assertEqual(second,first);self.assertEqual(InlineExecutor.calls,[])

    def test_signal_before_cell_creates_stopped_not_failure(self):
        manifest=dict(core={'path':str(ROOT)},source_files={},adapter_path='adapter',adapter_sha256='a',
                      summary_path='summary',summary_sha256='b',cells=[cell(1)])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'new';manifest['queue_lock']=str(Path(tmp)/'queue.lock');m._STOP=True
            with patch.object(m.shared,'import_core'),patch.object(m,'load_module',return_value=object()):
                with self.assertRaises(m.ControlledStop):m.run(manifest,'sha',root)
            self.assertFalse((root/'failure.json').exists())
            self.assertEqual(json.loads((root/'status.json').read_text())['phase'],'stopped')

    def test_admitted_terminal_inf_is_raw_preserved_failure_not_fatal(self):
        p=physical(1)
        for name in ('Mem','SGAM-off'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);a=numeric_arm(name)
                out=m.decode_rows(NumericNative(),a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                    m.shared.load_exact_constraints(ROOT),root/'failures'/name,numeric_event_dir=root/'numeric-events')
                self.assertEqual(out['numeric_failure'].dtype,np.bool_)
                self.assertEqual(out['numeric_failure'].tolist(),[True]);self.assertEqual(out['valid'].tolist(),[False])
                self.assertEqual(out['iterations'].tolist(),[10000]);self.assertFalse((root/'failures').exists())
                m.validate_rows(out,a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],event_root=root)
                event=root/str(out['numeric_event_path'][0]);record=json.loads(event.read_text())
                self.assertEqual(record['event'],'numeric_overflow_at_iteration_cap')
                self.assertGreater(record['residual_weight'],0)
                with np.load(event.with_suffix('.npz')) as raw:
                    self.assertTrue(np.isposinf(raw['raw_posterior_ratios'][1]))
                    np.testing.assert_array_equal(np.unpackbits(out['corrections'][0],count=3,bitorder='little'),raw['raw_decoding'])
                event.with_suffix('.npz').write_bytes(event.with_suffix('.npz').read_bytes()+b'changed')
                with self.assertRaisesRegex(ValueError,'raw evidence changed'):
                    m.validate_rows(out,a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],event_root=root)

    def test_numeric_envelope_rejects_nan_early_success_other_arms_or_ensemble(self):
        p=physical(1)
        cases=[(NumericNative(nan=True),numeric_arm()),(NumericNative(iterations=9999),numeric_arm()),
               (NumericNative(success=True),numeric_arm()),(NumericNative(actually_valid=True),numeric_arm()),
               (NumericNative(),dict(numeric_arm(),id='SGAM')),
               (NumericNative(),dict(numeric_arm(),require_prior_cost=True)),
               (NumericNative(),dict(numeric_arm(),numeric_failure_policy=None)),
               (NumericNative(),dict(numeric_arm(),numeric_failure_endpoint='observable')),
               (NumericNative(),dict(numeric_arm(),kwargs=dict(family='mem',pre_iter=80,total_iter=10000,seed=0)))]
        for decoder,a in cases:
            with self.subTest(arm=a,decoder=decoder.__dict__),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                with self.assertRaises(ValueError):
                    m.decode_rows(decoder,a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                        m.shared.load_exact_constraints(ROOT),root/'failures'/'x',numeric_event_dir=root/'numeric-events')
                self.assertTrue((root/'failures/x.npz').exists());self.assertFalse((root/'numeric-events').exists())

    def test_numeric_event_write_failure_is_fatal_and_not_a_return(self):
        p=physical(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);original=m.save_json
            def fail_event(path,value):
                if 'numeric-events' in str(path):raise OSError('event persistence failed')
                return original(path,value)
            with patch.object(m,'save_json',side_effect=fail_event),self.assertRaises(OSError):
                m.decode_rows(NumericNative(),numeric_arm(),p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                    m.shared.load_exact_constraints(ROOT),root/'failures'/'x',numeric_event_dir=root/'numeric-events')
            self.assertTrue((root/'failures/x.json').exists())

    def test_numeric_flags_on_legacy_reuse_default_false_and_mixed_preserve_true(self):
        p=physical(2);raw=self.raw(p)
        for key in ('numeric_failure','numeric_event_path','numeric_event_sha256'):raw.pop(key)
        all_reused=m.merge_rows(raw,np.ones(2,dtype=bool),{},2)
        np.testing.assert_array_equal(all_reused['numeric_failure'],[False,False])
        self.assertEqual(all_reused['numeric_failure'].dtype,np.bool_)
        fresh={k:v[1:] for k,v in self.raw(p).items()}
        fresh['numeric_failure'][:]=True;fresh['numeric_event_path'][:]='numeric-events/test.json'
        fresh['numeric_event_sha256'][:]=b'a'*64
        reused={k:v[:1] for k,v in raw.items()}
        merged=m.merge_rows(reused,np.array([True,False]),fresh,2)
        np.testing.assert_array_equal(merged['numeric_failure'],[False,True])
        self.assertEqual(merged['numeric_event_path'][0],'');self.assertEqual(merged['numeric_event_sha256'][0],b'')

    def test_orphan_numeric_event_blocks_redecode_before_dispatch(self):
        p=physical(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);events=root/'numeric-events';events.mkdir()
            (events/'SGAM-000000000000-shot17.npz').write_bytes(b'preserved original event')
            with self.assertRaisesRegex(RuntimeError,'orphan numeric event'):
                self.run_cell(root,cell(1),p)
            self.assertEqual(InlineExecutor.calls,[])

    def test_numeric_policy_requires_explicit_strict_manifest(self):
        manifest=dict(schema=m.SCHEMA,core={'head':m.shared.CORE_HEAD,'extension_sha256':m.shared.EXTENSION_SHA},
                      queue_lock='/tmp/test',cells=[cell(1)],numeric_failure_policy=m.NUMERIC_POLICY)
        with self.assertRaisesRegex(ValueError,'strict endpoint'):m.validate_manifest(manifest)
        manifest['primary_endpoint']='strict_failure';m.validate_manifest(manifest)
        manifest['numeric_failure_policy']=dict(m.NUMERIC_POLICY,arms=['Mem','SGAM-off','SGAM'])
        with self.assertRaisesRegex(ValueError,'exact declared scope'):m.validate_manifest(manifest)

    def test_returned_valid_inf_preserves_success_before_cap(self):
        p=physical(1)
        a=dict(numeric_arm(),numeric_failure_policy=m.RETURNED_POLICY,nonfinite_outcome_policy='hard_decision')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=m.decode_rows(NumericNative(success=True,actually_valid=True,iterations=4834),a,p,
                p['detectors']^p['syndrome_bias'],p['shot_id'],m.shared.load_exact_constraints(ROOT),
                root/'failures/x',numeric_event_dir=root/'numeric-events')
            self.assertEqual(out['valid'].tolist(),[True]);self.assertEqual(out['numeric_nonfinite'].tolist(),[True])
            self.assertEqual(out['numeric_failure'].tolist(),[False]);self.assertEqual(out['iterations'].tolist(),[4834])
            event=json.loads((root/str(out['numeric_event_path'][0])).read_text())
            self.assertTrue(event['native_success']);self.assertTrue(event['independent_valid'])
            self.assertEqual(event['actual_iterations'],4834);self.assertEqual(event['residual_weight'],0)
            m.validate_rows(out,a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],event_root=root)

    def test_returned_nonfinite_is_diagnostic_for_nan_and_other_native_arms(self):
        p=physical(1)
        for name,valid in [('Mem',False),('M01',True)]:
            a=dict(numeric_arm(),id=name,numeric_failure_policy=m.RETURNED_POLICY,nonfinite_outcome_policy='hard_decision',require_prior_cost=True)
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                out=m.decode_rows(NumericNative(nan=True,success=valid,actually_valid=valid),a,p,
                    p['detectors']^p['syndrome_bias'],p['shot_id'],m.shared.load_exact_constraints(ROOT),
                    root/'failures/x',numeric_event_dir=root/'numeric-events')
                self.assertEqual(out['valid'].tolist(),[valid]);self.assertTrue(out['numeric_nonfinite'][0])
                event=json.loads((root/str(out['numeric_event_path'][0])).read_text());self.assertTrue(event['contains_nan'])
                m.validate_rows(out,a,p,p['detectors']^p['syndrome_bias'],p['shot_id'],event_root=root)

    def test_returned_policy_rejects_unselected_policy_and_early_invalid(self):
        p=physical(1)
        a=dict(numeric_arm(),numeric_failure_policy=m.RETURNED_POLICY,nonfinite_outcome_policy='hard_decision')
        for decoder,b in [(NumericNative(iterations=4834),a),(NumericNative(success=True),a),
                          (NumericNative(),dict(a,nonfinite_outcome_policy=None))]:
            with tempfile.TemporaryDirectory() as tmp,self.assertRaises(ValueError):
                root=Path(tmp)
                m.decode_rows(decoder,b,p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                    m.shared.load_exact_constraints(ROOT),root/'failures/x',numeric_event_dir=root/'numeric-events')

    def test_returned_policy_validates_original_legacy_numeric_event(self):
        p=physical(1);old=numeric_arm()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=m.decode_rows(NumericNative(),old,p,p['detectors']^p['syndrome_bias'],p['shot_id'],
                m.shared.load_exact_constraints(ROOT),root/'failures/x',numeric_event_dir=root/'numeric-events')
            new=dict(old,numeric_failure_policy=m.RETURNED_POLICY,nonfinite_outcome_policy='hard_decision')
            m.validate_rows(out,new,p,p['detectors']^p['syndrome_bias'],p['shot_id'],event_root=root)

    def test_returned_manifest_requires_explicit_user_outcome_policy(self):
        manifest=dict(schema=m.SCHEMA,core={'head':m.shared.CORE_HEAD,'extension_sha256':m.shared.EXTENSION_SHA},
                      queue_lock='/tmp/test',cells=[cell(1)],numeric_failure_policy=m.RETURNED_POLICY,primary_endpoint='strict_failure')
        with self.assertRaisesRegex(ValueError,'hard_decision'):m.validate_manifest(manifest)
        manifest['nonfinite_outcome_policy']='hard_decision';m.validate_manifest(manifest)

    def test_manifest_phase_order_and_cap_seed_identity(self):
        manifest=dict(schema=m.SCHEMA,core={'head':m.shared.CORE_HEAD,'extension_sha256':m.shared.EXTENSION_SHA},queue_lock='/tmp/test',cells=[cell(1)])
        m.validate_manifest(manifest)
        manifest['cells'][0]['arms'][0]['kwargs']['seed']=1
        with self.assertRaisesRegex(ValueError,'cap/seed mismatch'):m.validate_manifest(manifest)
        manifest['cells']=[cell(1,'timing'),dict(cell(1),id='later')]
        with self.assertRaisesRegex(ValueError,'timing must follow'):m.validate_manifest(manifest)


if __name__=='__main__': unittest.main()
