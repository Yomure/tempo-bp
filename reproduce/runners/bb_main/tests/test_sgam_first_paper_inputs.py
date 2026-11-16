import importlib.util,sys,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
S=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(S))
import sgam_first_paper_inputs as m

class InputTests(unittest.TestCase):
    def tearDown(self):m._CACHE.clear()
    def test_budget_only_reuse_and_parameter_change_rejected(self):
        m.config_match({'family':'sgam','total_iter':3080,'seed':1},{'family':'sgam','total_iter':1205,'seed':1},'standalone')
        with self.assertRaises(ValueError):m.config_match({'family':'sgam','total_iter':3080,'seed':1},{'family':'sgam','total_iter':1205,'seed':2},'standalone')
    def test_alpha_integer_float_equivalence_without_mutating_sources(self):
        old={'alpha':1,'seed':0,'pre_iter':80}
        new={'alpha':1.0,'seed':0,'pre_iter':80}
        m.config_match(old,new,'relay')
        self.assertIs(type(old['alpha']),int);self.assertIs(type(new['alpha']),float)
        m.config_match({'alpha':1,'seed':1,'total_iter':3080},
                       {'alpha':1.0,'seed':1,'total_iter':1808},'standalone')
    def test_alpha_actual_changes_and_boolean_values_rejected(self):
        for alpha in (1.01,np.nextafter(1.,2.).item(),True,'1',float('nan'),float('inf')):
            with self.subTest(alpha=alpha),self.assertRaises(ValueError):
                m.config_match({'alpha':1.0,'seed':0},{'alpha':alpha,'seed':0},'relay')
        # Do not lose a genuinely distinct large integer through float rounding.
        with self.assertRaises(ValueError):
            m.config_match({'alpha':2**53+1},{'alpha':float(2**53)},'relay')
    def test_alpha_normalization_does_not_relax_seed_or_other_field_types(self):
        for change in ({'seed':0.0},{'seed':False},{'pre_iter':80.0},{'gamma0':1.0}):
            old={'alpha':1,'seed':0,'pre_iter':80,'gamma0':1}
            new=dict(old,alpha=1.0,**change)
            with self.subTest(change=change),self.assertRaises(ValueError):m.config_match(old,new,'relay')

    def test_old_bp_normalization(self):
        old={'method':'BP','config':{'B':3080,'P':0,'alpha':1,'seed':0}}
        self.assertEqual(m.six_kwargs(old),dict(family='bp',total_iter=3080,pre_iter=0,alpha=1,seed=0))
    def test_old_dmem_preserves_initialization(self):
        old={'method':'DMem','config':{'B':3080,'P':0,'alpha':1,'seed':0,'initial_gamma_min':-.2,'initial_gamma_max':.6}}
        q=m.six_kwargs(old);self.assertEqual(q['adaptive_gamma_gamma_min'],-.2);self.assertEqual(q['adaptive_gamma_initial_gamma_max'],.6)
    def test_cutoff_mask_does_not_reuse_late_or_invalid_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'members'/'x'/'000000000000';base.parent.mkdir(parents=True)
            rec={'family':'SGAM','parameters':{'alpha':1,'seed':1},'total_cap':3080,'pre_iter':0,'K':8,'id':'x'}
            old={'union_records_by_size':{'72':[rec]}}
            core={'head':'x'}
            ident={'member':'x','n':72,'replicate':{'decoder_seed':1},'manifest_sha256':'pin','core':core}
            z=dict(shot_id=np.arange(3,dtype=np.uint64),corrections=np.zeros((3,1),np.uint8),predicted=np.zeros((3,1),np.uint8),valid=np.array([True,True,False]),iterations=np.array([3,800,3080],dtype=np.int64),decoder_seconds=np.ones(3),prior_cost=np.ones(3))
            m.io.publish(base,z,ident)
            manifest={'old_compact_manifest':{'sha256':'pin'},'core':core}
            cell={'phase':'accuracy','n':72,'seed':1,'samples':{'path':str(root)}}
            arm={'kind':'standalone','kwargs':m.io.member_kwargs(dict(rec,total_cap=400),1),'cap':400,'reuse':{'kind':'compact','path':str(root),'member':'x'}}
            with patch.object(m,'compact_manifest',return_value=old):
                out=m.load_reuse(manifest,cell,arm,0,3,{'shot_id':np.arange(3,dtype=np.uint64)})
            np.testing.assert_array_equal(out['reusable'],[True,False,False])
    def test_timing_never_reuses_accuracy(self):
        self.assertIsNone(m.load_reuse({}, {'phase':'timing'}, {'reuse':{'invalid':'never touched'}},0,1,{}))

class PaperReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'old';self.root.mkdir()
        self.arm={'id':'Mem','kind':'standalone','cap':10000,'kwargs':{'family':'mem','total_iter':10000}}
        self.cell={'id':'BB72-p004-single','phase':'accuracy','n':72,'p':.004,'shots':2,'seed':0,
                   'samples':{'kind':'bank','path':'/original'},'arms':[self.arm.copy()]}
        self.manifest={'core':{'head':'frozen'},'source_files':{'runner':'sha'},'adapter_sha256':'adapter',
                       'summary_sha256':'summary','cells':[self.cell]}
        mp=self.root/'manifest.json';m.io.save_json(mp,self.manifest)
        self.identity=dict(schema='paper',manifest_sha256=m.io.digest(mp),core=self.manifest['core'],
                           source_files=self.manifest['source_files'],adapter_sha256='adapter',summary_sha256='summary',
                           runner_sha256='runner',scope='paper_v5',smoke_shots=0)
        ip=self.root/'identity.json';m.io.save_json(ip,self.identity)
        self.arm['reuse_paper']={'root':str(self.root),'manifest_ref':{'path':str(mp),'sha256':m.io.digest(mp)},
                                 'identity_ref':{'path':str(ip),'sha256':m.io.digest(ip)}}
        self.newcell=dict(self.cell,arms=[self.arm])
        self.physical={'shot_id':np.arange(2,dtype=np.uint64),'identity':{'bank':'same'}}
        self.arrays={'shot_id':self.physical['shot_id'],'valid':np.array([True,False]),
                     'iterations':np.array([4834,10000]),'executed':np.array([True,False]),'numeric_failure':np.array([False,True])}
        self.base=self.root/'cells'/self.cell['id']/'arms'/'Mem'/'000000000000'
        self.block_identity=dict(self.identity,cell=self.cell,sample_identity=self.physical['identity'],arm='Mem',start=0,stop=2)
    def tearDown(self):m._CACHE.clear()
    def publish(self):m.io.publish(self.base,self.arrays,self.block_identity,actual_native_returns=1,reused_returns=1)
    def reuse(self):return m.load_reuse(self.manifest,self.newcell,self.arm,0,2,self.physical)
    def test_published_block_reused_exactly_including_invalid_without_new_execution(self):
        self.publish();out=self.reuse()
        np.testing.assert_array_equal(out['arrays']['valid'],[True,False])
        np.testing.assert_array_equal(out['arrays']['iterations'],[4834,10000])
        self.assertTrue(out['reusable'].all());self.assertFalse(out['arrays']['executed'].any())
        np.testing.assert_array_equal(out['arrays']['numeric_nonfinite'],[False,True])
        self.assertEqual(out['source']['source_metadata']['actual_native_returns'],1)
        self.assertEqual(out['source']['source_metadata']['reused_returns'],1)
    def test_missing_block_falls_back_but_unpublished_partial_is_not_loaded(self):
        failure=self.root/'cells'/self.cell['id']/'failures'/'Mem-000000000000'
        m.io.save_npz(failure.with_suffix('.npz'),{'partial_shot_id':self.physical['shot_id']})
        self.assertIsNone(self.reuse())
        fallback=dict(self.arm,reuse={'kind':'compact','path':'missing','member':'x'})
        with patch.object(m,'load_paper_reuse',return_value=None),patch.object(m,'compact_manifest',side_effect=RuntimeError('original fallback reached')):
            with self.assertRaisesRegex(RuntimeError,'original fallback reached'):
                m.load_reuse(self.manifest,self.newcell,fallback,0,2,self.physical)
    def test_orphan_and_corrupt_published_artifacts_rejected(self):
        m.io.save_npz(self.base.with_suffix('.npz'),self.arrays)
        with self.assertRaisesRegex(ValueError,'orphan'):self.reuse()
        self.base.with_suffix('.npz').unlink();self.publish()
        self.base.with_suffix('.npz').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'bytes changed'):self.reuse()
    def test_changed_cell_and_sample_identity_rejected(self):
        self.publish();self.newcell['seed']=2
        with self.assertRaisesRegex(ValueError,'cell declaration'):self.reuse()
        self.newcell['seed']=0;self.physical['identity']={'bank':'different'}
        with self.assertRaisesRegex(ValueError,'identity/bytes'):self.reuse()
    def test_numeric_event_bytes_copied_and_never_overwritten(self):
        events=self.root/'cells'/self.cell['id']/'numeric-events';base=events/'Mem-000000000000-shot1'
        m.io.save_npz(base.with_suffix('.npz'),{'raw_posterior_ratios':np.array([np.inf,-np.inf])})
        m.io.save_json(base.with_suffix('.json'),{'npz_file':base.with_suffix('.npz').name,'npz_sha256':m.io.digest(base.with_suffix('.npz'))})
        self.arrays.update(numeric_event_path=np.array(['','numeric-events/'+base.with_suffix('.json').name]),
                           numeric_event_sha256=np.array([b'',m.io.digest(base.with_suffix('.json')).encode()],dtype='S64'))
        self.publish();target=Path(self.tmp.name)/'newcell';m._CACHE['paper_target',self.cell['id']]=target
        self.reuse()
        for suffix in ('.npz','.json'):
            copied=target/'numeric-events'/base.with_suffix(suffix).name
            self.assertEqual(copied.read_bytes(),base.with_suffix(suffix).read_bytes())
        self.reuse() # repeated reads accept only exact bytes
        (target/'numeric-events'/base.with_suffix('.json').name).write_text('{}')
        with self.assertRaisesRegex(ValueError,'input bytes changed'):self.reuse()
    def test_timing_does_not_touch_previous_paper_source(self):
        self.newcell['phase']='timing';self.arm['reuse_paper']={'bad':'unused'}
        self.assertIsNone(self.reuse())

if __name__=='__main__':unittest.main()
