"""Round-count-only rebuild from T2's frozen E1 circuit generators.

No decoder calls. Mitten's author schedule is unchanged: the two frozen-18
guards are generalized in a temporary Python namespace, documented below.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, inspect, json, os, platform, sys, time
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy import sparse
import stim

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRANSFER = ROOT / 'research/mechanism_population/transfer'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def build(code, rounds, force=False):
    """Return saved directory; preserve E1 p, gates, schedule and noise rules."""
    output = HERE / 'circuits' / f'{code}_T{rounds}'
    if (output / 'build.json').exists() and not force:
        return output
    reference = json.loads((TRANSFER/'references.json').read_text())[code]
    source_manifest = json.loads((TRANSFER/'source_manifest.json').read_text())
    for rel, info in source_manifest.items():
        assert sha(TRANSFER/rel) == info['sha256'], rel
    vendor = TRANSFER/'vendor'
    noise = load('t3_frozen_noise',vendor/'noise.py')
    converter = load('t3_frozen_dem',vendor/'dem.py')
    modules = vendor/'mitten/scripts' if code=='mitten540' else vendor/('coset128' if code=='coset128' else 'lp20_kasai')
    load('sgam_qldpc_pilot_codes',modules/'sgam_qldpc_pilot_codes.py')
    adapter_name = 'mitten540_circuit_adapter' if code=='mitten540' else 'sgam_qldpc_circuit_codes'
    adapter = load('t3_'+adapter_name,modules/(adapter_name+'.py'))
    changes=[]
    if code=='mitten540':
        # This is the same function body, with only frozen count constraints lifted.
        old_new=[("type(rounds) is int and rounds == ROUNDS, 'frozen mitten540 requires 18 rounds'", "type(rounds) is int and rounds >= 1, 'mitten540 requires a positive round count'"),
                 ('(972, 8316, 4104, 108, 505)', '(972, 432 * rounds + 540, 216 * (rounds + 1), 108, 28 * rounds + 1)')]
        source=inspect.getsource(adapter.build_ideal_circuit)
        for old,new in old_new:
            assert source.count(old)==1
            source=source.replace(old,new)
            changes.append({'from':old,'to':new})
        exec(compile(source,'<T3 Mitten round generalization>','exec'),adapter.__dict__)
    adapter._noise_function=lambda:noise.insert_uniform_academic_circuit_noise
    started=time.time()
    circuit,metadata=adapter.build_circuit(code,reference['p'],rounds)
    # Frozen Mitten metadata includes 18-round totals; correct those descriptive fields.
    if code=='mitten540':
        metadata.update(num_measurements=circuit.num_measurements,num_detectors=circuit.num_detectors,
                        cnot_gates_total=3888*rounds,total_ticks=28*rounds+1)
    dem=circuit.detector_error_model(decompose_errors=False)
    matrices=converter.dem_to_matrices(dem)
    output.mkdir(parents=True,exist_ok=True)
    (output/'circuit.stim').write_text(str(circuit))
    (output/'model.dem').write_text(str(dem))
    sparse.save_npz(output/'H.npz',matrices.check_matrix)
    sparse.save_npz(output/'O.npz',matrices.observables_matrix)
    np.save(output/'priors.npy',matrices.priors)
    np.save(output/'detector_coords.npy',np.array(list(circuit.get_detector_coordinates().values())))
    hashes={p.name:sha(p) for p in output.iterdir() if p.is_file()}
    oldT=rounds==reference['rounds']
    checks={}
    if oldT:
        oldpath=ROOT/'research/inputs/transfer'/code
        for name in ('H.npz','model.dem','circuit.stim','O.npz','priors.npy'):
            checks[name]=hashes[name]==sha(oldpath/name)
        assert all(checks.values()),checks
    result=dict(code=code,T=rounds,p=reference['p'],source_manifest_sha256=sha(TRANSFER/'source_manifest.json'),
                adapter_sha256=sha(modules/(adapter_name+'.py')),round_count_generalization=changes,
                noise_sha256=sha(vendor/'noise.py'),converter_sha256=sha(vendor/'dem.py'),
                H_shape=list(matrices.check_matrix.shape),H_nnz=matrices.check_matrix.nnz,
                metadata=metadata,hashes=hashes,original_T_regression=checks,
                seconds=time.time()-started,python=sys.version,platform=platform.platform(),
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,stim=stim.__version__))
    (output/'build.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('code','T','p','H_shape','H_nnz','seconds','original_T_regression')}),flush=True)
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--code',default='all');ap.add_argument('--rounds',type=int,nargs='+',default=[4,8,12,16,20,24]);args=ap.parse_args()
    for code in (['lp20','mitten540','coset128'] if args.code=='all' else [args.code]):
        for t in sorted(set(args.rounds+([18] if code=='mitten540' and args.code=='all' else []))):
            build(code,t)
