"""Zero-decoder tests of fixed-size extension, source binding and old evidence."""
import copy
from concurrent.futures import Future
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sgam_coset_extension as runner
pilot, shared = runner.pilot, runner.shared
PLAN_PATH = ROOT/'docs/experiments/plans/sgam_coset128_extension_10000_20261109_v1.json'
PLAN = json.loads(PLAN_PATH.read_text())
SCIENCE_PATH = ROOT/PLAN['base_design']['path']
SCIENCE = json.loads(SCIENCE_PATH.read_text())
CHECK = ROOT/'docs/experiments/data/sgam_coset_transfer_results_20261107/saved-return-check.json'
ORIGINAL = ROOT.parents[1]/'tmp/sgam-coset128-transfer-packed-uniform-20261107-v2/full-data-20261107/server/results/sgam-coset128-transfer-packed-uniform-20261107-v2'


def original_fixture(root):
    """Only copy root and cell metadata, never decoder blocks or physical arrays."""
    root = root.resolve()
    root.mkdir()
    plan = copy.deepcopy(PLAN)
    plan['old_run']['root'] = str(root)
    for name in plan['old_run']['files']:
        shutil.copy2(ORIGINAL/name, root/name)
    for reference in plan['old_run']['cells']:
        cell = root/reference['cell']
        cell.mkdir()
        for name in ('completed.json', 'summary.json', 'inputs-ready.json'):
            shutil.copy2(ORIGINAL/reference['cell']/name, cell/name)
    runtime = dict(core=SCIENCE['core'], saved_return_check=str(CHECK))
    return plan, runtime


class CosetExtensionTests(unittest.TestCase):
    def tearDown(self):
        pilot.STOP = False
        runner.STOP_REASON = None

    def test_frozen_specs_are_uniform_and_seeds_disjoint(self):
        runner.validate_plan(PLAN, SCIENCE)
        specs = [runner.spec_for(point) for point in PLAN['extension']['cells']]
        self.assertEqual([spec['p'] for spec in specs], runner.P_GRID)
        self.assertEqual([spec['data_seeds'] for spec in specs],
            [[64139011,64139012],[64139021,64139022],[64139031,64139032]])
        self.assertEqual(sum(len(spec['data_seeds'])*spec['shots_per_seed'] for spec in specs), 24000)
        self.assertTrue(all(spec['shots_per_seed'] == 4000 and spec['timing_per_seed'] == 0 for spec in specs))
        self.assertEqual(3*2*4000*len(runner.ARMS), 432000)
        for key, value in [('shots_per_seed',3999), ('p',.0045), ('algorithm_seeds',[1,2,3])]:
            altered = copy.deepcopy(PLAN)
            altered['extension']['cells'][0][key] = value
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                runner.validate_plan(altered, SCIENCE)

    def test_original_evidence_uses_only_three_small_metadata_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, runtime = original_fixture(Path(tmp)/'old')
            with patch.object(pilot, 'run_cell') as decode:
                references = runner.read_original(plan, SCIENCE, runtime)
            decode.assert_not_called()
            self.assertEqual(len(references), 3)
            self.assertEqual(sum(ref['physical_accuracy_shots'] for ref in references), 6000)
            self.assertEqual(sum(ref['reused_accuracy_returns'] for ref in references), 108000)
            self.assertEqual(sum(ref['reused_timing_returns'] for ref in references), 1800)
            self.assertTrue(all(ref['new_native_calls'] == 0 for ref in references))
            self.assertFalse(list((Path(tmp)/'old').glob('*/blocks')))

    def test_original_hash_drift_rejected_before_new_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'old'
            plan, runtime = original_fixture(root)
            (root/plan['old_run']['cells'][0]['cell']/'summary.json').write_text('{}')
            with patch.object(pilot, 'run_cell') as decode:
                with self.assertRaisesRegex(ValueError, 'cell bytes changed'):
                    runner.read_original(plan, SCIENCE, runtime)
            decode.assert_not_called()

    def test_normal_validation_binds_actual_helpers_design_and_old_receipts(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='coset-extension-test-', dir=ROOT/'tmp') as tmp:
            folder = Path(tmp)
            plan, runtime = original_fixture(folder/'old')
            design = folder/'design.json'
            design.write_text(json.dumps(plan))
            runtime.update(scope='coset_fixed_8000_extension', run_authorized=True,
                python=sys.executable, workers=16, block_shots=8, source_root=str(ROOT), source_commit='a'*40,
                design_sha256=shared.digest(design), parent_design=str(SCIENCE_PATH))
            paths = [design, Path(runner.__file__), Path(pilot.__file__), Path(runner.paper.__file__),
                     Path(shared.__file__), SCIENCE_PATH, CHECK, ROOT/'scripts/sgam_qldpc_circuit_codes.py',
                     ROOT/'scripts/sgam_qldpc_pilot_codes.py', ROOT/'scripts/data/coset128_author_code.json']
            runtime['source_files'] = {str(path):shared.digest(path) for path in paths}
            runtime_path = folder/'runtime.json'
            runtime_path.write_text(json.dumps(runtime))
            args = SimpleNamespace(design=design, runtime=runtime_path)
            with patch.dict(os.environ, {key:'1' for key in shared.THREADS}):
                actual = runner.validate(args)
                self.assertEqual(len(actual[3]), 3)
                changed = copy.deepcopy(runtime)
                changed['source_files'][str(Path(runner.__file__))] = '0'*64
                runtime_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'frozen file changed'):
                    runner.validate(args)

    def test_execute_dispatches_only_three_new_accuracy_cells(self):
        calls = []
        def run_cell(root, identity, science, runtime, spec, progress, selected):
            calls.append(spec)
            self.assertEqual(selected, runner.ARMS)
            self.assertEqual(spec['stage'], 'formal')
            self.assertEqual(spec['timing_per_seed'], 0)
            self.assertEqual(progress['reused_accuracy'], 108000)
            progress['formal'] += 144000
            return dict(spec=spec, rows=[], paired=[], convergence=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, 'run_cell', side_effect=run_cell):
            root = Path(tmp)
            progress = dict(formal=0, reused_accuracy=0, reused_timing=0)
            results = []
            runner.execute(root, 'new', {}, PLAN, SCIENCE, [{'original':'reference'}], progress, results)
            self.assertEqual(progress, dict(formal=432000,reused_accuracy=108000,reused_timing=1800))
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(results), 3)
            self.assertTrue((root/'reuse-receipts.json').is_file())
            self.assertEqual(len(json.loads((root/'summary.json').read_text())['cells']), 3)

    def test_failure_retains_complete_new_cell_and_stops_dispatch(self):
        calls = []
        def run_cell(root, identity, science, runtime, spec, progress, selected):
            calls.append(spec)
            if len(calls) == 2:
                raise runner.paper.ControlledStop('test cutoff')
            progress['formal'] += 144000
            return dict(spec=spec, rows=[], paired=[], convergence=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, 'run_cell', side_effect=run_cell):
            results = []
            progress = dict(formal=0,reused_accuracy=0,reused_timing=0)
            with self.assertRaisesRegex(runner.paper.ControlledStop, 'test cutoff'):
                runner.execute(Path(tmp), 'new', {}, PLAN, SCIENCE, [], progress, results)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(results), 1)
            self.assertEqual(progress['formal'], 144000)

    def test_alarm_drains_only_admitted_blocks_with_sixteen_workers(self):
        submitted = []
        class Pool:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def submit(self,fn,task):
                submitted.append(task[2].copy())
                future = Future()
                future.set_result((dict(shot_id=task[2]), {}))
                return future
        def ready(pending,**kwargs):
            runner.stop(signal.SIGALRM, None)
            return set(pending), set()
        spec = runner.spec_for(PLAN['extension']['cells'][0])
        data = {seed:dict(shot_id=np.arange(4000),detectors=np.zeros((4000,1),np.uint8))
                for seed in spec['data_seeds']}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'blocks').mkdir()
            progress = dict(formal=0,reused_accuracy=108000,reused_timing=1800)
            with patch.object(pilot,'ProcessPoolExecutor',return_value=Pool()) as pool, \
                 patch.object(pilot,'safe_resources',return_value=(True,10**12,10**12)), \
                 patch.object(pilot,'wait',side_effect=ready):
                with self.assertRaises(runner.paper.ControlledStop):
                    pilot.run_phase(root,root,'new',spec,data,{},SCIENCE,dict(workers=16,block_shots=8),
                        'accuracy',progress,['BP'])
            self.assertEqual(pool.call_args.kwargs['max_workers'],16)
            self.assertEqual((len(submitted),progress['formal']),(16,128))
            self.assertEqual(progress['reused_accuracy'],108000)
            self.assertEqual(len(list((root/'blocks').glob('*.json'))),16)
            self.assertEqual(runner.STOP_REASON,'64-hour dispatch budget exhausted')

    def test_check_entry_never_starts_output_or_native_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(check=True, output=Path(tmp)/'never')
            with patch.object(runner,'validate',return_value=({},PLAN,SCIENCE,[])), \
                 patch.object(shared,'import_core') as load, patch.object(runner,'execute') as execute:
                runner.run(args)
            load.assert_called_once()
            execute.assert_not_called()
            self.assertFalse(args.output.exists())


if __name__ == '__main__':
    unittest.main()
