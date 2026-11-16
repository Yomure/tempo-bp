#!/usr/bin/env python3
"""Small frozen-manifest paired experiment. No search, fitting, or old campaign gate.

One complete Stim sample call per size/replicate; union members and Relay are
executed once per shot. All roster/selector outputs reuse those saved returns.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import datetime
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
from scipy import sparse

SCHEMA = 'sgam_compact_ensemble_validation_v1'
CORE_HEAD = '823d2403f19148e81a9ea8468439697104b06b9c'
EXTENSION_SHA = 'c089522ab008bbbe4b4c2033f4a7a05f66449e34a3cff022afa08c5ea586f83d'
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS')
BLOCK = 64
RESERVE = 40 * 1024**3
_WORK = None
_STOP_REQUESTED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'regular pinned file required: ' + str(path))
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key')
            result[key] = value
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def atomic(path, write):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'never overwrite: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()
    atomic(path, lambda stream: stream.write(payload))


def save_npz(path, arrays):
    require(all(not np.asarray(value).dtype.hasobject for value in arrays.values()), 'no object NPZ fields')
    atomic(path, lambda stream: np.savez_compressed(stream, **arrays))


def publish(base, arrays, identity, **metadata):
    base = Path(base)
    save_npz(base.with_suffix('.npz'), arrays)
    save_json(base.with_suffix('.json'), dict(identity=identity,
              npz_sha256=digest(base.with_suffix('.npz')), **metadata))


def saved(base, identity):
    base = Path(base)
    npz, receipt = base.with_suffix('.npz'), base.with_suffix('.json')
    if not npz.exists() and not receipt.exists():
        return None
    require(npz.is_file() and receipt.is_file(), 'orphan artifact; preserve and resolve explicitly')
    metadata = read_json(receipt)
    require(metadata['identity'] == identity and digest(npz) == metadata['npz_sha256'], 'saved block identity/bytes changed')
    with np.load(npz, allow_pickle=False) as raw:
        require(len(raw.files) == len(set(raw.files)), 'duplicate NPZ field')
        arrays = {key: raw[key] for key in raw.files}
    return arrays, metadata


def binary(value, shape, name):
    value = np.asarray(value)
    require(value.shape == shape and value.dtype.kind in 'bui' and
            np.all((value == 0) | (value == 1)), 'invalid binary ' + name)
    return np.ascontiguousarray(value, dtype=np.uint8)


def logical_code(prediction):
    prediction = np.asarray(prediction)
    require(prediction.ndim == 2 and 0 < prediction.shape[1] <= 63, 'logical labels require 1..63 full observable bits')
    return np.sum(prediction.astype(np.uint64) * (np.uint64(1) << np.arange(prediction.shape[1], dtype=np.uint64)), axis=1)


def member_kwargs(record, seed):
    require(record['family'] == 'SGAM', 'union members must be explicit SGAM records')
    parameters = dict(record['parameters'])
    alpha = parameters.pop('alpha')
    parameters.pop('seed')  # The manifest declares the only initialization-seed change.
    require(type(record['total_cap']) is int and type(record['pre_iter']) is int and
            0 <= record['pre_iter'] <= record['total_cap'] and type(record['K']) is int and record['K'] > 0,
            'invalid complete member budgets')
    return dict(family='sgam', total_iter=record['total_cap'], pre_iter=record['pre_iter'],
                alpha=alpha, seed=seed, adaptive_gamma_update_interval=record['K'],
                **{'adaptive_gamma_' + key: value for key, value in parameters.items()})


def relay_kwargs(seed, manifest):
    cfg = dict(manifest['relay_kwargs'])
    require(cfg['alpha'] == 1 and cfg['gamma0'] == .15 and cfg['pre_iter'] == 80 and
            cfg['num_sets'] == 300 and cfg['set_max_iter'] == 60 and cfg['stop_nconv'] == 5,
            'original Relay baseline settings required')
    require(cfg['stopping_criterion'] == 'nconv' and tuple(cfg['gamma_dist_interval']) ==
            (-0.22628432386414646, 0.6216020925981884), 'original Relay stopping rule/random interval required')
    require('seed' not in cfg, 'Relay initialization seed comes from replicate')
    cfg['seed'] = seed
    if 'gamma_dist_interval' in cfg:
        cfg['gamma_dist_interval'] = tuple(cfg['gamma_dist_interval'])
    return cfg


def load_manifest(path, expected):
    require(digest(path) == expected, 'manifest SHA mismatch')
    manifest = read_json(path)
    require(manifest['schema'] == SCHEMA and set(manifest['shots_by_size']) == {'72', '144'}, 'fixed two-size manifest required')
    require(set(manifest['selectors']) == {'minprior', 'classmass', 'ml'} and len(manifest['selectors']) == 3, 'three frozen selectors required')
    require(len(manifest['replicates']) == 3 and [r['decoder_seed'] for r in manifest['replicates']] == [1, 2, 3], 'three declared initialization seeds required')
    require(len({r['id'] for r in manifest['replicates']}) == 3, 'duplicate replicate ID')
    seeds = set()
    for i, replicate in enumerate(manifest['replicates'], 1):
        require(replicate['id'] == 'seed' + str(i), 'canonical replicate IDs required')
        for n in ('72', '144'):
            expected_seed = int.from_bytes(hashlib.sha256(f'{SCHEMA}|BB{n}|rep{i}'.encode()).digest()[:8], 'big')
            require(replicate['stim_seed_by_size'][n] == expected_seed and expected_seed not in seeds, 'frozen fresh Stim seed mismatch/collision')
            seeds.add(expected_seed)
    for n in ('72', '144'):
        require(type(manifest['shots_by_size'][n]) is int and manifest['shots_by_size'][n] > 0, 'positive frozen N required')
        records = manifest['union_records_by_size'][n]
        ids = [record['id'] for record in records]
        require(len(ids) == len(set(ids)) and 1 <= len(ids) <= 20 and 'relay' not in ids, 'small unique union required')
        require(all(record['n'] == int(n) for record in records), 'member size mismatch')
        for record in records:
            require(record['id'] and all(c.isalnum() or c in '-_' for c in record['id']), 'safe original member ID required')
            member_kwargs(record, 1)
        rosters = manifest['rosters_by_size'][n]
        require(len(rosters) == 3 and set(rosters) == set(manifest['models_by_size'][n]), 'three frozen rosters/models required')
        for payload in manifest['models_by_size'][n].values():
            for key in ('weights', 'feature_mean', 'feature_scale'):
                v = np.asarray(payload[key], dtype=np.float64)
                require(v.shape == (4,) and np.all(np.isfinite(v)), 'finite frozen ML4 parameters required')
                if key == 'feature_scale':
                    require(np.all(v > 0), 'positive frozen feature scales required')
        for name, roster in rosters.items():
            require(name and all(c.isalnum() or c in '-_' for c in name) and len(roster) == len(set(roster)) and roster and set(roster) <= set(ids), 'invalid roster')
    require(manifest['core']['head'] == CORE_HEAD and manifest['core']['extension_sha256'] == EXTENSION_SHA, 'frozen core identity required')
    relay_kwargs(1, manifest)
    return manifest


def import_core(manifest):
    core = Path(manifest['core']['path'])
    require(core.is_absolute() and core.resolve() == core, 'canonical core path required')
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=core, text=True).strip() == CORE_HEAD and
            subprocess.check_output(['git', 'status', '--porcelain'], cwd=core) == b'', 'frozen clean core required')
    sys.path.insert(0, str(core / 'src'))
    module = importlib.import_module('relay_bp')
    extension = importlib.import_module('relay_bp._relay_bp')
    require(Path(module.__file__).resolve().is_relative_to(core) and
            Path(extension.__file__).resolve().is_relative_to(core) and digest(extension.__file__) == EXTENSION_SHA,
            'loaded package/extension is not the frozen core')
    return module


def load_offline(manifest):
    path = Path(manifest['offline_module_path'])
    require(digest(path) == manifest['offline_module_sha256'], 'offline selector source changed')
    spec = importlib.util.spec_from_file_location('_frozen_compact_ensemble_selector', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves its defining module here.
    spec.loader.exec_module(module)
    return module


def load_physical(spec, *, expected_n):
    root = Path(spec['bank_dir'])
    for name, expected in spec['files'].items():
        require(Path(name).name == name and digest(root / name) == expected, 'physical input bytes changed')
    require({'manifest.json', 'H.npz', 'O.npz', 'filtered.stim', 'samples.npz'} <= set(spec['files']), 'complete selected physical files required')
    meta = read_json(root / 'manifest.json')
    require(meta['n'] == expected_n and meta['basis'] == 'X' and meta['p'] == .004 and
            meta['role'] == 'structure_member_selection', 'selected p004 physical source identity mismatch')
    for name in ('H.npz', 'O.npz', 'filtered.stim', 'samples.npz'):
        require(spec['files'][name] == meta['files'][name], 'physical source differs from original bank manifest')
    H, O = sparse.load_npz(root / 'H.npz').tocsr(), sparse.load_npz(root / 'O.npz').tocsr()
    require(H.shape == (meta['num_detectors'], meta['num_variables']) and
            O.shape == (meta['num_observables'], meta['num_variables']), 'physical dimensions differ from source manifest')
    with np.load(root / 'samples.npz', allow_pickle=False) as raw:
        arrays = {key: raw[key] for key in ('priors', 'syndrome_bias', 'observable_bias')}
    p = arrays['priors']
    require(H.has_canonical_format and O.has_canonical_format and np.all(H.data == 1) and np.all(O.data == 1) and O.shape[1] == H.shape[1], 'canonical binary H/O required')
    require(p.dtype == np.float64 and p.shape == (H.shape[1],) and np.all(np.isfinite(p)) and np.all((p > 0) & (p < 1)), 'finite physical priors required')
    require(np.all(np.isfinite(np.log((1-p)/p))), 'finite physical LLRs required')
    arrays['syndrome_bias'] = binary(arrays['syndrome_bias'], (H.shape[0],), 'syndrome bias')
    arrays['observable_bias'] = binary(arrays['observable_bias'], (O.shape[0],), 'observable bias')
    return H, O, arrays, root / 'filtered.stim'


def sample_once(base, identity, circuit_path, N, seed, H, O, *, circuit_factory=None):
    old = saved(base, identity)
    if old is not None:
        raw, _ = old
        binary(raw['detectors'], (N, H.shape[0]), 'saved detectors')
        binary(raw['truth'], (N, O.shape[0]), 'saved truth')
        require(raw['detectors'].dtype == raw['truth'].dtype == np.bool_ and raw['shot_id'].dtype == np.uint64
                and np.array_equal(raw['shot_id'], np.arange(N, dtype=np.uint64)), 'saved raw sample dtype/global IDs changed')
        return raw, False
    if circuit_factory is None:
        import stim
        circuit_factory = stim.Circuit.from_file
    circuit = circuit_factory(circuit_path)
    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, truth = sampler.sample(N, separate_observables=True)
    binary(detectors, (N, H.shape[0]), 'raw Stim detectors')
    binary(truth, (N, O.shape[0]), 'raw Stim observables')
    require(np.asarray(detectors).dtype == np.bool_ and np.asarray(truth).dtype == np.bool_, 'preserve raw Stim boolean arrays')
    arrays = dict(shot_id=np.arange(N, dtype=np.uint64), detectors=detectors.copy(), truth=truth.copy())
    publish(base, arrays, identity, sampler_calls=1, physical_shots=N, stim_seed=seed)
    return arrays, True


def load_exact_constraints(core):
    """Load only the frozen pure parity-substitution function, not its CLI/gate."""
    path = Path(core) / 'scripts/audit_bb_ablation_grid.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'exact_constraints']
    require(len(functions) == 1, 'frozen exact-constraint helper missing/ambiguous')
    namespace = dict(np=np, deque=deque)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['exact_constraints']


def value(result, name, default=None):
    return result.get(name, default) if isinstance(result, dict) else getattr(result, name, default)


def preserve_failure(base, error, evidence):
    arrays = {key: np.asarray(item) for key, item in evidence.items() if item is not None}
    save_npz(Path(base).with_suffix('.npz'), arrays)
    save_json(Path(base).with_suffix('.json'), dict(error_type=type(error).__name__, error=str(error),
              raw_evidence_sha256=digest(Path(base).with_suffix('.npz')), unknown_unreturned_cost=None,
              no_clipping_or_fabricated_failure=True))


def decode_block(decoder, H, O, arrays, syndromes, start, cap, *, constraints, relay=False, failure_base=None):
    count = len(syndromes)
    rows = []
    evidence = {}
    try:
        for offset, syndrome in enumerate(syndromes):
            shot = start + offset
            evidence = dict(shot=np.array(shot), syndrome=syndrome.copy(),
                            successful_checked_returns=np.array(len(rows)), native_call_returned=np.array(False))
            begin = time.perf_counter()
            if relay:
                result = decoder.decode_detailed_batch(syndrome[None, :], shot_offset=shot)[0]
            else:
                result = decoder.decode_candidates(syndrome, global_shot_id=shot)
            seconds = time.perf_counter() - begin
            evidence['native_call_returned'] = np.array(True)
            for name in ('decoding', 'posterior_ratios', 'fixed_mask', 'fixed_values', 'decoded_detectors',
                         'iterations', 'success', 'decoding_quality', 'global_shot_id', 'prepass_iterations', 'main_iterations', 'gamma_updates', 'candidate_count'):
                returned = value(result, name)
                if returned is not None:
                    evidence['raw_' + name] = np.asarray(returned).copy()
            evidence['returned_call_seconds'] = np.array(seconds)
            correction = binary(value(result, 'decoding'), (H.shape[1],), 'correction')
            decoded = np.asarray(H @ correction).ravel() % 2
            valid = bool(np.array_equal(decoded, syndrome))
            require(isinstance(value(result, 'success'), (bool, np.bool_)) and bool(value(result, 'success')) == valid, 'native success disagrees with H')
            fixed, fixed_values = constraints(H, syndrome)
            posterior = np.asarray(value(result, 'posterior_ratios'))
            require(posterior.dtype == np.float64 and posterior.shape == (H.shape[1],), 'raw posterior shape/type mismatch')
            require(np.all(np.isfinite(posterior[~fixed])), 'nonfinite free posterior; stop and preserve raw evidence')
            require(np.array_equal(posterior[fixed], np.where(fixed_values[fixed] == 0, np.inf, -np.inf)), 'fixed posterior constraint mismatch')
            for name, expected in [('fixed_mask', fixed), ('fixed_values', fixed_values)]:
                if value(result, name) is not None:
                    require(np.array_equal(value(result, name), expected), 'native exact constraint metadata mismatch')
            if not relay:
                require(value(result, 'global_shot_id') == shot, 'native indexed global shot attribution changed')
            iterations = value(result, 'iterations')
            require(not isinstance(iterations, (bool, np.bool_)) and isinstance(iterations, (int, np.integer)) and 0 <= iterations <= cap, 'invalid actual iteration count')
            require(math.isfinite(seconds) and seconds >= 0, 'invalid API elapsed time')
            prediction = (np.asarray(O @ correction).ravel() % 2).astype(np.uint8) ^ arrays['observable_bias']
            quality = np.asarray(value(result, 'decoding_quality'))
            require(quality.shape == () and quality.dtype.kind == 'f' and
                    (not valid or np.isfinite(quality)), 'finite native scalar prior quality required for valid output')
            cost = float(quality)  # Preserve Rust's exact accumulation/ties; never replace with Python re-summation.
            rows.append((correction, prediction, valid, iterations, seconds, cost))
    except BaseException as error:
        if rows:
            evidence.update(partial_corrections=np.packbits(np.array([r[0] for r in rows]), axis=1, bitorder='little'),
                            partial_predicted=np.array([r[1] for r in rows]), partial_valid=np.array([r[2] for r in rows]),
                            partial_iterations=np.array([r[3] for r in rows]), partial_decoder_seconds=np.array([r[4] for r in rows]),
                            partial_prior_cost=np.array([r[5] for r in rows]))
        if failure_base is not None:
            preserve_failure(failure_base, error, evidence)
        raise
    return dict(shot_id=np.arange(start, start+count, dtype=np.uint64),
                corrections=np.packbits(np.array([r[0] for r in rows]), axis=1, bitorder='little'),
                predicted=np.array([r[1] for r in rows], dtype=np.uint8), valid=np.array([r[2] for r in rows], dtype=bool),
                iterations=np.array([r[3] for r in rows], dtype=np.int64), decoder_seconds=np.array([r[4] for r in rows]),
                prior_cost=np.array([r[5] for r in rows]))


def worker_init(manifest, H, O, arrays, seed, failure_dir):
    global _WORK
    module = import_core(manifest)
    _WORK = dict(module=module, manifest=manifest, H=H, O=O, arrays=arrays,
                 seed=seed, decoders={}, failure_dir=Path(failure_dir),
                 constraints=load_exact_constraints(manifest['core']['path']))


def worker_decode(task):
    key, record, syndromes, start = task
    w = _WORK
    base = w['failure_dir'] / f'{key}-{start:012d}'
    try:
        if key not in w['decoders']:
            w['decoders'].clear()  # Member-major tasks need only one native graph per worker.
            if key == 'relay':
                w['decoders'][key] = w['module'].RelayDecoderF64(check_matrix=w['H'], error_priors=w['arrays']['priors'], **relay_kwargs(w['seed'], w['manifest']))
            else:
                w['decoders'][key] = w['module'].SgamStandaloneExperimentDecoderF64(check_matrix=w['H'], error_priors=w['arrays']['priors'], **member_kwargs(record, w['seed']))
        return decode_block(w['decoders'][key], w['H'], w['O'], w['arrays'], syndromes, start,
                            18080 if key == 'relay' else record['total_cap'], constraints=w['constraints'], relay=key == 'relay', failure_base=base)
    except BaseException as error:
        if not base.with_suffix('.npz').exists():
            preserve_failure(base, error, dict(start=np.array(start), syndromes=syndromes,
                             native_call_returned=np.array(False), successful_checked_returns=np.array(0)))
        raise


def validate_return(data, H, O, arrays, syndromes, start):
    count = len(syndromes)
    require(np.array_equal(data['shot_id'], np.arange(start, start+count, dtype=np.uint64)), 'global shot IDs changed')
    require(data['corrections'].dtype == np.uint8 and data['corrections'].shape == (count, (H.shape[1]+7)//8), 'packed correction shape/dtype changed')
    require(data['valid'].dtype == np.bool_ and data['valid'].shape == (count,), 'valid shape/dtype changed')
    binary(data['predicted'], (count, O.shape[0]), 'saved predictions')
    for key in ('decoder_seconds', 'prior_cost'):
        if key in data:
            checked = data[key] if key == 'decoder_seconds' else data[key][data['valid']]
            require(data[key].shape == (count,) and np.all(np.isfinite(checked)), 'finite actual cost array required')
    if 'decoder_seconds' in data:
        require(np.all(data['decoder_seconds'] >= 0), 'negative API seconds')
    if 'iterations' in data:
        require(data['iterations'].dtype == np.int64 and data['iterations'].shape == (count,) and np.all(data['iterations'] >= 0), 'actual integer iterations required')
    corrections = np.unpackbits(data['corrections'], axis=1, count=H.shape[1], bitorder='little')
    require(np.array_equal(np.packbits(corrections, axis=1, bitorder='little'), data['corrections']), 'nonzero packed padding')
    valid = np.all((H @ corrections.T).T % 2 == syndromes, axis=1)
    prediction = (np.asarray((O @ corrections.T).T) % 2).astype(np.uint8) ^ arrays['observable_bias']
    require(np.array_equal(data['valid'], valid) and np.array_equal(data['predicted'], prediction), 'saved physical correction does not match outputs')
    return data


def decode_union(root, identity, manifest, records, raw, physical, seed, workers, *, executor_factory=ProcessPoolExecutor, progress=None):
    H, O, arrays, _ = physical
    syndromes = raw['detectors'] ^ arrays['syndrome_bias']
    jobs = []
    for key, record in [(r['id'], r) for r in records] + [('relay', None)]:
        for start in range(0, len(syndromes), BLOCK):
            base = root / 'members' / key / f'{start:012d}'
            block_id = dict(identity, member=key, start=start, stop=min(start+BLOCK, len(syndromes)))
            old = saved(base, block_id)
            if old is not None:
                validate_return(old[0], H, O, arrays, syndromes[start:block_id['stop']], start)
            else:
                jobs.append((base, block_id, (key, record, syndromes[start:block_id['stop']], start)))
    if not jobs:
        return 0
    returned = 0
    first_error = None
    tasks = iter(jobs)
    with executor_factory(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                          initializer=worker_init, initargs=(manifest, H, O, arrays, seed, root / 'failures')) as pool:
        pending = {}
        def submit():
            while len(pending) < workers:
                if _STOP_REQUESTED:
                    return 'controller stop requested: drain submitted blocks, do not dispatch new work'
                if shutil.disk_usage(root).free < RESERVE:
                    return '40GiB reserve: stop new dispatch, preserve and drain'
                try:
                    base, block_id, task = next(tasks)
                except StopIteration:
                    break
                pending[pool.submit(worker_decode, task)] = (base, block_id, task)
            return None
        first_error = submit()
        while pending:
            ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                base, block_id, task = pending.pop(future)
                result = None
                try:
                    result = future.result()
                    result = validate_return(result, H, O, arrays, task[2], task[3])
                    publish(base, result, block_id, actual_native_returns=len(result['shot_id']))
                    returned += len(result['shot_id'])
                except BaseException as error:
                    if result is not None:
                        preserve_failure(root / 'failures' / ('publication-' + task[0] + '-' + str(task[3])), error,
                                         {'raw_' + key: value_ for key, value_ in result.items()})
                    if first_error is None:
                        first_error = traceback.format_exc()
            if progress is not None:
                progress(returned, len(pending))
            if first_error is None:
                first_error = submit()
    if first_error is not None:
        raise RuntimeError('union decoder failed; original failure evidence retained\n' + first_error)
    return returned


def frozen_model(module, payload):
    values = dict(payload)
    for key in ('weights', 'feature_mean', 'feature_scale'):
        values[key] = np.asarray(values[key], dtype=np.float64)
    values['calibration_shot_ids'] = tuple(values['calibration_shot_ids'])
    return module.ClassRanker(**values)


def summarize(root, identity, manifest, n, records, raw, physical, module):
    H, O, arrays, _ = physical
    ids = [r['id'] for r in records]
    totals = {key: dict(native_calls=0, iterations=0, decoder_seconds=0.) for key in ids + ['relay']}
    counts = {}
    N = len(raw['truth'])
    truth = logical_code(raw['truth'])
    for start in range(0, N, BLOCK):
        stop = min(start+BLOCK, N)
        entries = {}
        for key in ids + ['relay']:
            block_id = dict(identity, member=key, start=start, stop=stop)
            data, _ = saved(root / 'members' / key / f'{start:012d}', block_id)
            entries[key] = data
            totals[key]['native_calls'] += stop-start
            totals[key]['iterations'] += sum(map(int, data['iterations']))
            totals[key]['decoder_seconds'] += math.fsum(map(float, data['decoder_seconds']))
        packed = np.stack([entries[key]['corrections'] for key in ids])
        cache = module.CompactCache(ids, np.arange(start, stop, dtype=np.uint64),
                  np.stack([logical_code(entries[key]['predicted']) for key in ids]),
                  np.stack([entries[key]['valid'] for key in ids]), np.stack([entries[key]['prior_cost'] for key in ids]),
                  np.stack([entries[key]['iterations'] for key in ids]), np.stack([entries[key]['decoder_seconds'] for key in ids]),
                  module.physical_ids_from_packed(packed, max_bytes=packed.nbytes + len(ids)*(stop-start)*8 + len(ids)*packed.shape[2]*2), identity)
        baseline = entries['relay']
        baseline_strict = ~baseline['valid'] | (logical_code(baseline['predicted']) != truth[start:stop])
        for roster_name, roster in manifest['rosters_by_size'][n].items():
            for method in manifest['selectors']:
                model = frozen_model(module, manifest['models_by_size'][n][roster_name]) if method == 'ml' else None
                selection = module.select(cache, roster, method=method, model=model, primary=roster[0])
                chosen = selection.picked_member
                selected = dict(shot_id=np.arange(start, stop, dtype=np.uint64), picked_member=chosen,
                                corrections=packed[chosen, np.arange(stop-start)], predicted=np.stack([entries[ids[i]]['predicted'][j] for j, i in enumerate(chosen)]),
                                valid=selection.valid, logical_code=selection.logical_code)
                require(np.array_equal(logical_code(selected['predicted']), selection.logical_code), 'selector label differs from its original physical member')
                validate_return(selected, H, O, arrays, raw['detectors'][start:stop] ^ arrays['syndrome_bias'], start)
                output = root / 'selectors' / roster_name / method / f'{start:012d}'
                sid = dict(identity, roster=roster_name, selector=method, start=start, stop=stop)
                old = saved(output, sid)
                if old is None:
                    publish(output, selected, sid, decoder_calls=0, selection_only=True)
                else:
                    require(set(old[0]) == set(selected) and all(np.array_equal(old[0][k], v) for k, v in selected.items()), 'saved selector output changed')
                strict = ~selection.valid | (selection.logical_code != truth[start:stop])
                row = counts.setdefault(roster_name + '/' + method, dict(shots=0, strict=0, invalid=0, valid_logical=0,
                        relay_only=0, ensemble_only=0, both_failed=0, neither_failed=0))
                for key, value_ in dict(shots=stop-start, strict=int(strict.sum()), invalid=int((~selection.valid).sum()),
                    valid_logical=int((selection.valid & (selection.logical_code != truth[start:stop])).sum()),
                    relay_only=int((baseline_strict & ~strict).sum()), ensemble_only=int((~baseline_strict & strict).sum()),
                    both_failed=int((baseline_strict & strict).sum()), neither_failed=int((~baseline_strict & ~strict).sum())).items():
                    row[key] += value_
    roster_costs = {name: dict(native_calls=sum(totals[key]['native_calls'] for key in roster),
                      iterations=sum(totals[key]['iterations'] for key in roster),
                      decoder_seconds=math.fsum(totals[key]['decoder_seconds'] for key in roster),
                      reused_from_union_not_additional_work=True)
                    for name, roster in manifest['rosters_by_size'][n].items()}
    return dict(by_roster_selector=counts, roster_costs=roster_costs, actual_member_and_relay_costs=totals,
                actual_native_calls=sum(row['native_calls'] for row in totals.values()),
                selector_native_calls=0, sampler_calls=1, physical_shots=N,
                cost_scope='Union and baseline actually executed once; selector/roster reuse is not added as native work. API seconds exclude construction, checking, storage, and selector CPU.',
                prior_cost_semantics='Original native decoding_quality scalar, including its exact accumulation/ties; invalid values are never selection evidence.')


def current_project_processes(manifest, *, proc_root=Path('/proc')):
    own = os.getpid()
    aliases = {str(Path(manifest['core']['path']).parent.parent),
               str(Path(manifest['python']).parents[3])}  # Preserve the /home lexical alias.
    found = []
    for path in Path(proc_root).iterdir():
        if not path.name.isdecimal() or int(path.name) == own:
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            argv = (path / 'cmdline').read_bytes().split(b'\0')
            if not argv or not Path(os.fsdecode(argv[0])).name.startswith('python'):
                continue
            text = ' '.join(os.fsdecode(v) for v in argv if v)
            cwd = os.readlink(path / 'cwd').removesuffix(' (deleted)')
            resolved_cwd = str(Path(cwd).resolve())
            if any(alias in text or any(value == alias or value.startswith(alias + '/')
                    for value in (cwd, resolved_cwd)) for alias in aliases):
                found.append(dict(pid=int(path.name), argv=text, cwd=cwd))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def status(output, **values):
    path = Path(output) / 'status.json'
    temporary = path.with_name('status-' + uuid.uuid4().hex + '.tmp')
    payload = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid(),
                   unpublished_native_cost=None, **values)
    with temporary.open('xb') as stream:
        stream.write(canonical(payload)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def published_returns(output):
    return sum(read_json(path)['actual_native_returns'] for path in Path(output).glob('BB*/seed*/members/*/*.json'))


def run(manifest, manifest_sha, output, *, workers=16, resume=False):
    require(type(workers) is int and 1 <= workers <= 16, 'at most16 decoder workers')
    output = Path(output).absolute()
    require(not output.is_symlink(), 'regular isolated output required')
    if output.exists():
        require(resume, 'existing once output; use explicit resume only for complete saved blocks')
    else:
        output.mkdir(parents=True)
    lock_path = Path(manifest['queue_lock'])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(schema=SCHEMA, manifest_sha256=manifest_sha, runner_sha256=digest(__file__),
                        core=manifest['core'], offline_module_sha256=manifest['offline_module_sha256'],
                        constraint_source_sha256=digest(Path(manifest['core']['path']) / 'scripts/audit_bb_ablation_grid.py'))
        ip = output / 'identity.json'
        if ip.exists():
            require(read_json(ip) == identity, 'resume identity/source mismatch')
        else:
            require(not resume and not any(output.iterdir()), 'orphan existing output; preserve')
            save_json(ip, identity)
        require(not list(output.rglob('failures/*')) and not (output / 'failure.json').exists(), 'failed output cannot silently resume')
        require(not list(output.rglob('*.tmp')), 'interrupted atomic write; preserve unknown work')
        initial_published = published_returns(output)
        reports = []
        new_calls = new_physical = 0
        try:
            import_core(manifest)
            module = load_offline(manifest)
            for n in ('72', '144'):
                physical = load_physical(manifest['physical_refs_by_size'][n], expected_n=int(n))
                for replicate in manifest['replicates']:
                    root = output / ('BB' + n) / replicate['id']
                    root.mkdir(parents=True, exist_ok=True)
                    cell_id = dict(identity, n=int(n), replicate=replicate,
                                   physical_refs=manifest['physical_refs_by_size'][n], shots=manifest['shots_by_size'][n])
                    require(digest(__file__) == identity['runner_sha256'] and digest(manifest['offline_module_path']) == manifest['offline_module_sha256'], 'selected source changed during run')
                    require(not _STOP_REQUESTED, 'controller stop requested before next sample cell')
                    require(shutil.disk_usage(output).free >= RESERVE, '40GiB reserve before next cell')
                    raw, sampled = sample_once(root / 'samples', cell_id, physical[3], manifest['shots_by_size'][n],
                                               replicate['stim_seed_by_size'][n], physical[0], physical[1])
                    new_physical += len(raw['truth']) if sampled else 0
                    records = manifest['union_records_by_size'][n]
                    status(output, phase='decoding', n=int(n), replicate=replicate['id'], new_physical_shots=new_physical, new_published_returns=new_calls)
                    base_calls = new_calls
                    new_calls += decode_union(root, cell_id, manifest, records, raw, physical, replicate['decoder_seed'], workers,
                        progress=lambda count, pending: status(output, phase='decoding', n=int(n), replicate=replicate['id'],
                            new_published_returns=base_calls+count, active_blocks=pending, new_physical_shots=new_physical))
                    report = summarize(root, cell_id, manifest, n, records, raw, physical, module)
                    reports.append(dict(n=int(n), replicate=replicate['id'], report=report))
            completion = dict(schema=SCHEMA, identity=identity, cells=reports,
                        new_native_calls_this_invocation=new_calls, new_physical_shots_this_invocation=new_physical,
                        total_actual_native_calls=sum(r['report']['actual_native_calls'] for r in reports),
                        total_physical_shots=sum(r['report']['physical_shots'] for r in reports),
                        complete=True, independent_seed_replicates=3, formal_large_campaign_resumed=False)
            final = output / 'completed.json'
            if final.exists():
                old = read_json(final)
                require(old['identity'] == identity and old['cells'] == reports, 'completed evidence changed')
            else:
                save_json(final, completion)
            status(output, phase='completed', new_published_returns=new_calls, new_physical_shots=new_physical)
            return completion
        except BaseException:
            if not (output / 'failure.json').exists():
                save_json(output / 'failure.json', dict(error=traceback.format_exc(),
                          new_published_checked_returns=published_returns(output)-initial_published,
                          unknown_unpublished_native_cost=None, no_automatic_retry=True))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    require(all(os.environ.get(k) == '1' for k in THREADS), 'six thread environment limits must be1')
    manifest = load_manifest(args.manifest, args.manifest_sha256)
    require(sys.executable == manifest['python'], 'use the exact declared lexical Python')
    for path, expected in manifest.get('source_pins', {}).items():
        require(digest(path) == expected, 'selected source pin changed')
    processes = current_project_processes(manifest)
    require(not processes, 'another project Python process is active: ' + json.dumps(processes))
    def stop(signum, frame):
        global _STOP_REQUESTED
        _STOP_REQUESTED = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        result = run(manifest, args.manifest_sha256, args.output, workers=args.workers, resume=args.resume)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    print(json.dumps(dict(complete=result['complete'], new_native_calls=result['new_native_calls_this_invocation'],
                          new_physical_shots=result['new_physical_shots_this_invocation'])), flush=True)


if __name__ == '__main__':
    main()
