#!/usr/bin/env python3
"""Frozen first-paper experiment: existing inputs, resumable blocks, then timing.

The adapter owns sample provenance and reusable-output admission. Workers never
receive truth. Accuracy blocks precede single-worker timing; failed numerical
runs are preserved and never automatically retried.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
import traceback
import uuid

import numpy as np
from scipy import sparse

import run_sgam_compact_ensemble_validation as shared

SCHEMA = 'sgam_first_paper_v1'
BLOCK = 64
RESERVE = 40 * 1024**3
NUMERIC_POLICY = {'kind': 'standalone_inf_at_iteration_cap_v1', 'arms': ['Mem', 'SGAM-off']}
RETURNED_POLICY = {'kind': 'returned_hard_decision_with_numeric_diagnostics_v2'}
_STOP = False
_WORK = None
require = shared.require
digest = shared.digest
read_json = shared.read_json
save_json = shared.save_json
save_npz = shared.save_npz
saved = shared.saved
publish = shared.publish
value = shared.value
binary = shared.binary


class ControlledStop(RuntimeError):
    """Submitted work has drained; explicit resume may use complete receipts."""


def load_module(path, expected, name):
    require(digest(path) == expected, 'source pin mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_manifest(manifest):
    require(manifest['schema'] == SCHEMA, 'unexpected manifest schema')
    require(manifest['core']['head'] == shared.CORE_HEAD and
            manifest['core']['extension_sha256'] == shared.EXTENSION_SHA, 'frozen core identity required')
    require(Path(manifest['queue_lock']).is_absolute(), 'absolute shared queue lock required')
    if manifest.get('numeric_failure_policy') is not None:
        require(manifest['numeric_failure_policy'] in (NUMERIC_POLICY, RETURNED_POLICY) and manifest.get('primary_endpoint') == 'strict_failure',
                'numeric terminal policy requires exact declared scope and strict endpoint')
        if manifest['numeric_failure_policy'] == RETURNED_POLICY:
            require(manifest.get('nonfinite_outcome_policy') == 'hard_decision', 'returned numeric outputs require explicit hard_decision policy')
    cells = manifest['cells']
    require(cells and len({c['id'] for c in cells}) == len(cells), 'nonempty unique cells required')
    timing_seen = False
    for cell in cells:
        require(cell['id'] and all(x.isalnum() or x in '-_' for x in cell['id']), 'unsafe cell ID')
        require(cell['phase'] in ('accuracy', 'timing'), 'accuracy/timing phase required')
        timing_seen |= cell['phase'] == 'timing'
        require(not timing_seen or cell['phase'] == 'timing', 'all timing must follow accuracy')
        require(cell['n'] in (72, 144) and cell['p'] in (.002, .003, .004, .005, .006), 'v5 scope exceeded')
        require(type(cell['shots']) is int and cell['shots'] > 0 and
                type(cell['seed']) is int and 0 <= cell['seed'] < 2**64, 'positive N and uint64 seed required')
        arms = cell['arms']
        require(arms and len({a['id'] for a in arms}) == len(arms), 'unique arm IDs required')
        for arm in arms:
            require(arm['id'] and all(x.isalnum() or x in '-_' for x in arm['id']), 'unsafe arm ID')
            require(arm['kind'] in ('standalone', 'relay', 'bp_osd'), 'unknown decoder kind')
            require(type(arm['cap']) is int and arm['cap'] > 0, 'positive declared cap required')
            kwargs = arm['kwargs']
            require('check_matrix' not in kwargs and 'error_priors' not in kwargs, 'physical inputs cannot be kwargs')
            if arm['kind'] == 'standalone':
                require(kwargs['total_iter'] == arm['cap'] and kwargs['seed'] == cell['seed'], 'standalone cap/seed mismatch')
            elif arm['kind'] == 'relay':
                require(kwargs['pre_iter'] + kwargs['num_sets'] * kwargs['set_max_iter'] == arm['cap'] and
                        kwargs['seed'] == cell['seed'], 'Relay cap/seed mismatch')
            else:
                require(kwargs == {}, 'BP-OSD uses the pinned official adapter parameters')
        ensemble = cell.get('ensemble')
        if ensemble:
            roster = ensemble['members']
            require(roster and len(roster) == len(set(roster)) and
                    set(roster) <= {a['id'] for a in arms}, 'ensemble must contain present unique arms')
    shared.canonical(manifest)
    return manifest


def check_sources(manifest):
    for path, expected in manifest['source_files'].items():
        require(digest(path) == expected, 'source changed: ' + path)
    for key in ('adapter', 'summary'):
        require(digest(manifest[key + '_path']) == manifest[key + '_sha256'], key + ' source changed')
    require(str(Path(__file__).absolute()) in manifest['source_files'], 'runner must be source-pinned')
    require(str(Path(shared.__file__).absolute()) in manifest['source_files'], 'shared helper must be source-pinned')


def physical_check(physical, count):
    h, o = sparse.csr_matrix(physical['H']), sparse.csr_matrix(physical['O'])
    require(h.shape[0] > 0 and h.shape[1] > 0 and o.shape[0] > 0 and o.shape[1] == h.shape[1], 'H/O dimensions differ')
    for m in (h, o):
        require(m.has_canonical_format and np.all(m.data == 1), 'canonical binary matrix required')
    p = np.asarray(physical['priors'])
    require(p.dtype == np.float64 and p.shape == (h.shape[1],) and np.all(np.isfinite(p)) and
            np.all((p > 0) & (p < 1)), 'invalid finite priors')
    binary(physical['syndrome_bias'], (h.shape[0],), 'syndrome bias')
    binary(physical['observable_bias'], (o.shape[0],), 'observable bias')
    binary(physical['detectors'], (count, h.shape[0]), 'raw detectors')
    binary(physical['truth'], (count, o.shape[0]), 'truth')
    ids = np.asarray(physical['shot_id'])
    require(ids.dtype == np.uint64 and ids.shape == (count,) and len(np.unique(ids)) == count, 'unique uint64 global IDs required')
    require(isinstance(physical['identity'], dict) and physical['identity'], 'sample provenance identity required')
    return dict(physical, H=h, O=o)


def preserve_failure(base, error, evidence):
    """Independent diagnostic channels: JSON still records failed NPZ write."""
    base = Path(base)
    errors = {}
    try:
        save_npz(base.with_suffix('.npz'), {k: np.asarray(v) for k, v in evidence.items() if v is not None})
    except BaseException as save_error:
        errors['npz'] = repr(save_error)
    try:
        save_json(base.with_suffix('.json'), dict(error_type=type(error).__name__, error=str(error),
                  raw_evidence_sha256=digest(base.with_suffix('.npz')) if base.with_suffix('.npz').is_file() else None,
                  write_errors=errors, unknown_unreturned_cost=None, no_automatic_retry=True))
    except BaseException:
        raise RuntimeError('failure evidence persistence failed: ' + repr(errors)) from error


def construct(module, arm, physical):
    kwargs = dict(arm['kwargs'])
    if arm['kind'] == 'standalone':
        return module.SgamStandaloneExperimentDecoderF64(check_matrix=physical['H'], error_priors=physical['priors'], **kwargs)
    if arm['kind'] == 'relay':
        if 'gamma_dist_interval' in kwargs:
            kwargs['gamma_dist_interval'] = tuple(kwargs['gamma_dist_interval'])
        return module.RelayDecoderF64(check_matrix=physical['H'], error_priors=physical['priors'], **kwargs)
    import stim
    from relay_bp.ablation_bposd import BposdReferenceDecoder
    from relay_bp.stim.sinter.check_matrices import CheckMatrices
    matrices = CheckMatrices(check_matrix=physical['H'], observables_matrix=physical['O'],
                             error_priors=physical['priors'], syndrome_bias=physical['syndrome_bias'],
                             observables_bias=physical['observable_bias'])
    return BposdReferenceDecoder.from_check_matrices(matrices, dem=stim.DetectorErrorModel(physical['dem_text']))


def numeric_policy_allows(arm):
    return (arm.get('numeric_failure_policy') == NUMERIC_POLICY
            and arm.get('numeric_failure_endpoint') == 'strict_failure'
            and arm.get('id') in NUMERIC_POLICY['arms'] and arm.get('kind') == 'standalone'
            and arm.get('kwargs', {}).get('family') == {'Mem': 'mem', 'SGAM-off': 'dmem'}[arm['id']]
            and arm.get('cap') == 10000 and arm['kwargs'].get('total_iter') == 10000
            and arm['kwargs'].get('pre_iter') == 0 and not arm.get('require_prior_cost', False))


def returned_policy_allows(arm):
    return (arm.get('numeric_failure_policy') == RETURNED_POLICY
            and arm.get('numeric_failure_endpoint') == 'strict_failure'
            and arm.get('nonfinite_outcome_policy') == 'hard_decision'
            and arm.get('kind') in ('standalone', 'relay'))


def preserve_numeric_event(directory, token, arm, shot, evidence, posterior, fixed, residual):
    """An admitted terminal failure remains a real failure with original bytes."""
    require(directory is not None, 'numeric event directory required')
    directory = Path(directory)
    base = directory / (token + '-shot' + str(shot))
    arrays = dict(evidence, independent_fixed_mask=fixed.copy(), independent_residual=residual.copy())
    save_npz(base.with_suffix('.npz'), arrays)
    returned = returned_policy_allows(arm)
    record = dict(schema='sgam_numeric_return_event_v2' if returned else 'sgam_numeric_terminal_event_v1',
                  event='nonfinite_posterior_returned' if returned else 'numeric_overflow_at_iteration_cap',
                  arm_id=arm['id'], arm_kwargs=arm['kwargs'], numeric_failure_policy=arm['numeric_failure_policy'],
                  primary_endpoint='strict_failure', shot_id=shot, native_success=bool(evidence['raw_success']),
                  actual_iterations=int(evidence['raw_iterations']), independent_valid=not bool(np.any(residual)),
                  residual_weight=int(np.count_nonzero(residual)),
                  free_nonfinite_count=int((~np.isfinite(posterior[~fixed])).sum()),
                  free_nan_count=int(np.isnan(posterior[~fixed]).sum()),
                  free_inf_count=int(np.isinf(posterior[~fixed]).sum()),
                  free_positive_inf_count=int(np.isposinf(posterior[~fixed]).sum()),
                  free_negative_inf_count=int(np.isneginf(posterior[~fixed]).sum()), contains_nan=bool(np.isnan(posterior).any()),
                  correction_policy='original native hard decision; no clipping or replacement',
                  npz_file=base.with_suffix('.npz').name, npz_sha256=digest(base.with_suffix('.npz')))
    save_json(base.with_suffix('.json'), record)
    relative = base.with_suffix('.json').relative_to(directory.parent).as_posix()
    require(len(relative) < 256, 'numeric event path too long')
    return relative, digest(base.with_suffix('.json'))


def validate_numeric_events(data, arm, event_root):
    mask = data.get('numeric_nonfinite', data.get('numeric_failure', np.zeros(len(data['shot_id']), dtype=bool)))
    require(mask.dtype == np.bool_ and mask.shape == data['valid'].shape, 'numeric_nonfinite must be a boolean row flag')
    if not mask.any(): return
    returned = returned_policy_allows(arm)
    require(returned or (numeric_policy_allows(arm) and not data['valid'][mask].any()
            and np.all(data['iterations'][mask] == 10000)), 'numeric flag outside declared output policy')
    require(event_root is not None, 'numeric output requires original event evidence')
    for index in np.flatnonzero(mask):
        relative = Path(str(data['numeric_event_path'][index]))
        require(not relative.is_absolute() and len(relative.parts) == 2 and relative.parts[0] == 'numeric-events', 'invalid numeric event reference')
        path = Path(event_root) / relative
        expected = bytes(data['numeric_event_sha256'][index]).decode('ascii')
        require(len(expected) == 64 and digest(path) == expected, 'numeric event receipt changed/missing')
        event = read_json(path)
        require(event['shot_id'] == int(data['shot_id'][index]) and event['arm_id'] == arm['id']
                and event['arm_kwargs'] == arm['kwargs'] and event['primary_endpoint'] == 'strict_failure'
                and event['native_success'] is bool(data['valid'][index])
                and event['independent_valid'] is bool(data['valid'][index])
                and event['actual_iterations'] == int(data['iterations'][index])
                and (event['residual_weight'] == 0) == bool(data['valid'][index]), 'numeric event attribution/envelope mismatch')
        if event['schema'] == 'sgam_numeric_terminal_event_v1':
            require(event['event'] == 'numeric_overflow_at_iteration_cap' and event['numeric_failure_policy'] == NUMERIC_POLICY
                    and event['native_success'] is False and event['actual_iterations'] == 10000
                    and event['free_inf_count'] > 0 and event['contains_nan'] is False, 'legacy numeric event mismatch')
        else:
            require(returned and event['schema'] == 'sgam_numeric_return_event_v2'
                    and event['event'] == 'nonfinite_posterior_returned'
                    and event['numeric_failure_policy'] == RETURNED_POLICY
                    and event['free_nonfinite_count'] > 0, 'returned numeric event mismatch')
        npz = path.with_suffix('.npz')
        require(event['npz_file'] == npz.name and digest(npz) == event['npz_sha256'], 'numeric raw evidence changed/missing')


def decode_rows(decoder, arm, physical, syndromes, shot_ids, constraints, failure_base, *, numeric_event_dir=None):
    """Decode arbitrary indexed rows; no truth argument or worker-visible truth."""
    H, O = physical['H'], physical['O']
    result_rows = []
    evidence = {}
    try:
        for syndrome, shot in zip(syndromes, shot_ids):
            shot = int(shot)
            evidence = dict(shot_id=np.array(shot, dtype=np.uint64), syndrome=syndrome.copy(),
                            successful_checked_returns=np.array(len(result_rows)), native_call_returned=np.array(False))
            begin = time.perf_counter()
            if arm['kind'] == 'relay':
                result = decoder.decode_detailed_batch(syndrome[None, :], shot_offset=shot)[0]
            elif arm['kind'] == 'bp_osd':
                result = decoder.decode(syndrome)
            else:
                result = decoder.decode_candidates(syndrome, global_shot_id=shot)
            seconds = time.perf_counter() - begin
            evidence['native_call_returned'] = np.array(True)
            for key in ('decoding', 'posterior_ratios', 'fixed_mask', 'fixed_values', 'decoded_detectors',
                        'iterations', 'success', 'decoding_quality', 'global_shot_id', 'prepass_iterations',
                        'main_iterations', 'gamma_updates', 'candidate_count', 'bp_iterations', 'used_osd'):
                item = value(result, key)
                if item is not None:
                    evidence['raw_' + key] = np.asarray(item).copy()
            evidence['returned_call_seconds'] = np.array(seconds)
            correction = binary(value(result, 'decoding'), (H.shape[1],), 'correction')
            valid = bool(np.array_equal(np.asarray(H @ correction).ravel() % 2, syndrome))
            require(isinstance(value(result, 'success'), (bool, np.bool_)) and bool(value(result, 'success')) == valid,
                    'native validity disagrees with physical H')
            counters = {}
            numeric_failure = False
            numeric_nonfinite = False
            numeric_event_path, numeric_event_sha256 = '', ''
            if arm['kind'] != 'bp_osd':
                posterior = np.asarray(value(result, 'posterior_ratios'))
                fixed, fixed_values = constraints(H, syndrome)
                require(posterior.dtype == np.float64 and posterior.shape == (H.shape[1],), 'missing/wrong native posterior')
                require(np.array_equal(posterior[fixed], np.where(fixed_values[fixed] == 0, np.inf, -np.inf)), 'fixed posterior mismatch')
                if arm['kind'] == 'standalone':
                    require(value(result, 'global_shot_id') == shot, 'native shot ID mismatch')
                iterations = value(result, 'iterations')
                require(not isinstance(iterations, (bool, np.bool_)) and isinstance(iterations, (int, np.integer)) and
                        0 <= iterations <= arm['cap'], 'actual iteration count outside cap')
                if not np.all(np.isfinite(posterior[~fixed])):
                    residual = (np.asarray(H @ correction).ravel() % 2).astype(np.uint8) ^ syndrome
                    require(returned_policy_allows(arm) or (numeric_policy_allows(arm)
                            and value(result, 'success') == False and not valid
                            and np.any(residual) and iterations == 10000
                            and not np.isnan(posterior).any() and np.isinf(posterior[~fixed]).any()),
                            'nonfinite free posterior outside declared numeric output policy')
                    if returned_policy_allows(arm) and arm['kind'] == 'standalone' and not valid:
                        require(iterations == arm['cap'], 'nonconverged standalone returned before its declared cap')
                    numeric_nonfinite = True
                    numeric_failure = not valid  # Legacy invalid-only flag; logical failures are computed with truth in summary.
                quality = value(result, 'decoding_quality')
                require(isinstance(quality, (float, np.floating)) and (not valid or np.isfinite(quality)), 'valid candidate must have finite native prior cost')
                cost = float(quality)
                if numeric_nonfinite and not returned_policy_allows(arm):
                    require(not math.isnan(cost), 'NaN quality is outside terminal Inf policy')
            else:
                iterations, cost = -1, np.nan  # OSD full work/prior quality are not exposed.
                require(isinstance(value(result, 'bp_iterations'), (int, np.integer)) and 0 <= value(result, 'bp_iterations') <= 80,
                        'BP-OSD BP iteration counter mismatch')
            for key in ('prepass_iterations', 'main_iterations', 'gamma_updates', 'candidate_count', 'bp_iterations'):
                item = value(result, key)
                require(item is None or (not isinstance(item, (bool, np.bool_)) and isinstance(item, (int, np.integer)) and item >= 0), 'invalid native stage counter')
                counters[key] = -1 if item is None else int(item)
            require(math.isfinite(seconds) and seconds >= 0, 'invalid measured API time')
            prediction = (np.asarray(O @ correction).ravel() % 2).astype(np.uint8) ^ physical['observable_bias']
            if numeric_nonfinite:
                numeric_event_path, numeric_event_sha256 = preserve_numeric_event(
                    numeric_event_dir, Path(failure_base).name, arm, shot, evidence, posterior, fixed, residual)
            result_rows.append(dict(shot_id=shot, corrections=np.packbits(correction, bitorder='little'),
                                   predicted=prediction, valid=valid, iterations=int(iterations),
                                   decoder_seconds=seconds, prior_cost=cost, numeric_failure=numeric_failure, numeric_nonfinite=numeric_nonfinite,
                                   numeric_event_path=numeric_event_path, numeric_event_sha256=numeric_event_sha256, **counters))
    except BaseException as error:
        if result_rows:
            for key, values in rows_to_arrays(result_rows).items():
                evidence['partial_' + key] = values
        preserve_failure(failure_base, error, evidence)
        raise
    return rows_to_arrays(result_rows)


def rows_to_arrays(rows):
    if not rows:
        return {}
    types = dict(shot_id=np.uint64, corrections=np.uint8, predicted=np.uint8, valid=np.bool_,
                 iterations=np.int64, decoder_seconds=np.float64, prior_cost=np.float64,
                 numeric_failure=np.bool_, numeric_nonfinite=np.bool_, numeric_event_path=np.dtype("U256"), numeric_event_sha256=np.dtype("S64"))
    return {key: np.asarray([r[key] for r in rows], dtype=types.get(key, np.int64)) for key in rows[0]}


def validate_rows(data, arm, physical, syndromes, shot_ids, *, event_root=None):
    count, H, O = len(shot_ids), physical['H'], physical['O']
    require(np.array_equal(data['shot_id'], shot_ids) and data['shot_id'].dtype == np.uint64, 'saved shot IDs differ')
    require(data['corrections'].dtype == np.uint8 and data['corrections'].shape == (count, (H.shape[1]+7)//8), 'packed correction shape/type mismatch')
    correction = np.unpackbits(data['corrections'], axis=1, count=H.shape[1], bitorder='little')
    require(np.array_equal(np.packbits(correction, axis=1, bitorder='little'), data['corrections']), 'packed padding is nonzero')
    valid = np.all((H @ correction.T).T % 2 == syndromes, axis=1)
    prediction = (np.asarray((O @ correction.T).T) % 2).astype(np.uint8) ^ physical['observable_bias']
    require(data['valid'].dtype == np.bool_ and np.array_equal(data['valid'], valid), 'saved validity differs from H')
    require(data['predicted'].dtype == np.uint8 and np.array_equal(data['predicted'], prediction), 'saved prediction differs from O')
    it = data['iterations']
    require(it.dtype == np.int64 and it.shape == (count,), 'integer iterations required')
    require(np.all(it == -1) if arm['kind'] == 'bp_osd' else np.all((it >= 0) & (it <= arm['cap'])), 'saved cap violated')
    sec = data['decoder_seconds']
    require(sec.shape == (count,) and np.all(np.isfinite(sec)) and np.all(sec >= 0), 'invalid saved timing')
    q = data['prior_cost']
    require(q.shape == (count,) and (not arm.get('require_prior_cost', False) or np.all(np.isfinite(q[valid]))), 'ensemble candidate requires finite saved native prior quality')
    validate_numeric_events(data, arm, event_root)
    return data


def worker_init(manifest, physical, failure_dir):
    global _WORK
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_IGN)  # Parent drains admitted blocks before exiting.
    _WORK = dict(module=shared.import_core(manifest), physical=physical, decoders={},
                 constraints=shared.load_exact_constraints(manifest['core']['path']), failure_dir=Path(failure_dir))


def worker_decode(task):
    arm, syndromes, shot_ids, token = task
    w = _WORK
    base = w['failure_dir'] / token
    try:
        if arm['id'] not in w['decoders']:
            w['decoders'].clear()
            w['decoders'][arm['id']] = construct(w['module'], arm, w['physical'])
        return decode_rows(w['decoders'][arm['id']], arm, w['physical'], syndromes, shot_ids, w['constraints'], base,
                           numeric_event_dir=w['failure_dir'].parent / 'numeric-events')
    except BaseException as error:
        if not base.with_suffix('.json').exists():
            preserve_failure(base, error, dict(shot_id=shot_ids, syndrome=syndromes, native_call_returned=np.array(False)))
        raise


def merge_rows(reused, reusable, decoded, size):
    """Preserve real outputs from both paths; no guessed invalid cutoff outputs."""
    selected = np.flatnonzero(reusable)
    fresh = np.flatnonzero(~reusable)
    require(len(decoded.get('shot_id', [])) == len(fresh), 'missing new returned rows')
    keys = set(decoded) | set(reused)
    out = {}
    for key in keys:
        if key == 'executed':
            continue
        a = decoded.get(key)
        b = reused.get(key)
        exemplar = a if a is not None else b
        require(exemplar is not None, 'missing array exemplar')
        # Optional legacy stage counters are unknown, not fabricated measured zeros.
        kind = np.asarray(exemplar).dtype.kind
        fill = False if kind == 'b' else '' if kind in 'SU' else -1 if kind in 'iu' and key not in ('shot_id', 'corrections', 'predicted') else np.nan
        if key in ('shot_id', 'corrections', 'predicted', 'valid', 'iterations', 'decoder_seconds', 'prior_cost'):
            require((not len(fresh) or a is not None) and (not len(selected) or b is not None), 'required reused output missing: ' + key)
            value_ = np.empty((size,) + np.asarray(exemplar).shape[1:], dtype=np.asarray(exemplar).dtype)
        else:
            value_ = np.full((size,) + np.asarray(exemplar).shape[1:], fill, dtype=np.asarray(exemplar).dtype)
        if a is not None and len(fresh): value_[fresh] = a
        if b is not None and len(selected): value_[selected] = b
        out[key] = value_
    out.setdefault('numeric_nonfinite', out.get('numeric_failure', np.zeros(size, dtype=bool)).copy())
    out.setdefault('numeric_failure', np.zeros(size, dtype=bool))
    out.setdefault('numeric_event_path', np.full(size, '', dtype='U256'))
    out.setdefault('numeric_event_sha256', np.full(size, b'', dtype='S64'))
    out['executed'] = ~reusable
    return out


class Heartbeat:
    def __init__(self, root, values):
        self.root, self.values = Path(root), dict(values)
        self.lock, self.stop_event = threading.RLock(), threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def update(self, **values):
        with self.lock:
            self.values.update(values)

    def flush(self):
        with self.lock:
            shared.status(self.root, **self.values)

    def loop(self):
        while not self.stop_event.wait(30):
            self.flush()

    def __enter__(self):
        self.flush(); self.thread.start(); return self

    def __exit__(self, *args):
        self.stop_event.set(); self.thread.join(); self.flush()


def run_cell(root, run_identity, manifest, cell, physical, adapter, workers, heartbeat,
             *, executor_factory=ProcessPoolExecutor):
    H = physical['H']
    syndromes = np.asarray(physical['detectors'], dtype=np.uint8) ^ physical['syndrome_bias']
    ids = physical['shot_id']
    worker_physical = {k: physical[k] for k in ('H', 'O', 'priors', 'syndrome_bias', 'observable_bias')}
    if 'dem_text' in physical: worker_physical['dem_text'] = physical['dem_text']
    counts = dict(native_returns=0, reused_returns=0, saved_returns=0)
    counter_base = dict(heartbeat.values)
    cell_identity = dict(run_identity, cell=cell, sample_identity=physical['identity'])
    numeric_tokens = {p.stem.rsplit('-shot', 1)[0] for p in (root / 'numeric-events').glob('*')
                      if p.suffix in ('.npz', '.json')}
    def jobs():
        for original_arm in cell['arms']:
            arm = dict(original_arm, require_prior_cost=original_arm['id'] in cell.get('ensemble', {}).get('members', []),
                       numeric_failure_policy=manifest.get('numeric_failure_policy'),
                       numeric_failure_endpoint=manifest.get('primary_endpoint'),
                       nonfinite_outcome_policy=manifest.get('nonfinite_outcome_policy'))
            for start in range(0, cell['shots'], BLOCK):
                if _STOP: raise ControlledStop('signal received before next block')
                if shutil.disk_usage(root).free < RESERVE: raise ControlledStop('40GiB reserve before next block')
                stop = min(start + BLOCK, cell['shots'])
                base = root / 'arms' / arm['id'] / f'{start:012d}'
                identity = dict(cell_identity, arm=arm['id'], start=start, stop=stop)
                old = saved(base, identity)
                if old:
                    validate_rows(old[0], arm, worker_physical, syndromes[start:stop], ids[start:stop], event_root=root)
                    counts['saved_returns'] += stop-start
                    continue
                require(arm['id'] + f'-{start:012d}' not in numeric_tokens,
                        'orphan numeric event without committed block; preserve and resolve before any re-decode')
                reuse = None if cell['phase'] == 'timing' else adapter.load_reuse(manifest, cell, arm, start, stop, physical)
                mask = np.zeros(stop-start, dtype=bool)
                reused = {}
                source = None
                if reuse is not None:
                    mask = np.asarray(reuse['reusable'])
                    require(mask.dtype == np.bool_ and mask.shape == (stop-start,), 'reuse mask shape/type mismatch')
                    source = reuse['source']
                    require(isinstance(source, (dict, list)) and source, 'reuse evidence required')
                    reused = {k: np.asarray(v)[mask] for k, v in reuse['arrays'].items() if k != 'executed'}
                    if mask.any():
                        validate_rows(reused, arm, worker_physical, syndromes[start:stop][mask], ids[start:stop][mask], event_root=root)
                # Timing always executes every shot; no accuracy output can replace a timing call.
                if mask.all():
                    result = merge_rows(reused, mask, {}, stop-start)
                    publish(base, result, identity, actual_native_returns=0, reused_returns=len(mask), reuse_source=source)
                    counts['reused_returns'] += len(mask)
                else:
                    task = (arm, syndromes[start:stop][~mask], ids[start:stop][~mask], arm['id'] + f'-{start:012d}')
                    yield (base, identity, task, reused, mask, source, start, stop)
    heartbeat.update(phase=cell['phase'], cell=cell['id'], active_blocks=0)
    heartbeat.flush()
    first_error, stop_reason = None, None
    pending, todo = {}, iter(jobs())
    # The worker initializer receives no truth or full sample arrays.
    with executor_factory(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                          initializer=worker_init, initargs=(manifest, worker_physical, root / 'failures')) as pool:
        def dispatch():
            nonlocal stop_reason, first_error
            while len(pending) < workers:
                if _STOP:
                    stop_reason = 'signal received; submitted work drained'
                    return
                if shutil.disk_usage(root).free < RESERVE:
                    stop_reason = 'free space below40GiB; submitted work drained'
                    return
                try:
                    item = next(todo)
                except StopIteration:
                    return
                except ControlledStop as error:
                    stop_reason = str(error)
                    return
                except BaseException:
                    first_error = traceback.format_exc()
                    return
                try:
                    pending[pool.submit(worker_decode, item[2])] = item
                except BaseException:
                    first_error = traceback.format_exc()
                    return
        dispatch()
        while pending:
            ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                base, identity, task, reused, mask, source, start, stop = pending.pop(future)
                data = None
                try:
                    data = future.result()
                    result = merge_rows(reused, mask, data, stop-start)
                    validate_rows(result, task[0], worker_physical, syndromes[start:stop], ids[start:stop], event_root=root)
                    publish(base, result, identity, actual_native_returns=int((~mask).sum()),
                            reused_returns=int(mask.sum()), reuse_source=source)
                    counts['native_returns'] += int((~mask).sum())
                    counts['reused_returns'] += int(mask.sum())
                except BaseException as error:
                    if data is not None:
                        preserve_failure(root / 'failures' / ('publication-' + task[3]), error,
                                         {'raw_' + k: v for k, v in data.items()})
                    if first_error is None: first_error = traceback.format_exc()
            heartbeat.update(active_blocks=len(pending), cell_native_returns=counts['native_returns'],
                             cell_reused_returns=counts['reused_returns'],
                             new_published_returns=counter_base.get('new_published_returns', 0)+counts['native_returns'])
            if first_error is None and stop_reason is None:
                dispatch()
    heartbeat.update(active_blocks=0)
    if first_error:
        raise RuntimeError('worker/publication failed; all admitted workers drained\n' + first_error)
    if stop_reason:
        raise ControlledStop(stop_reason)
    return counts


def source_identity(manifest, manifest_sha, smoke_shots):
    return dict(schema=SCHEMA, manifest_sha256=manifest_sha, core=manifest['core'],
                source_files=manifest['source_files'], runner_sha256=digest(__file__),
                adapter_sha256=manifest['adapter_sha256'], summary_sha256=manifest['summary_sha256'],
                smoke_shots=smoke_shots, scope='nonformal_smoke' if smoke_shots else 'paper_v5')


def run(manifest, manifest_sha, output, *, workers=16, resume=False, smoke_shots=0):
    global _STOP
    require(type(workers) is int and 1 <= workers <= 16, '1..16 workers required')
    require(type(smoke_shots) is int and 0 <= smoke_shots <= BLOCK, 'smoke count must be0..64')
    output = Path(output).absolute()
    require(not output.is_symlink(), 'regular output root required')
    if output.exists(): require(resume, 'existing output requires explicit resume')
    else: output.mkdir(parents=True)
    identity = source_identity(manifest, manifest_sha, smoke_shots)
    lock_path = Path(manifest['queue_lock']); lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ip = output / 'identity.json'
        if ip.exists(): require(read_json(ip) == identity, 'resume identity differs')
        else:
            require(not resume and not any(output.iterdir()), 'orphan output cannot receive new identity')
            save_json(ip, identity)
        require(not (output / 'failure.json').exists() and not list(output.glob('cells/*/failures/*')), 'failed output needs explicit scientific resolution; no automatic retry')
        require(not list(output.rglob('*.tmp')), 'unfinished writes retained; cannot silently resume')
        adapter = load_module(manifest['adapter_path'], manifest['adapter_sha256'], '_paper_adapter')
        summary = load_module(manifest['summary_path'], manifest['summary_sha256'], '_paper_summary')
        shared.import_core(manifest)
        total_new, total_reused, total_new_physical = 0, 0, 0
        with Heartbeat(output, dict(phase='preparing', new_published_returns=0, active_blocks=0,
                                   inflight_native_cost=None, scope=identity['scope'])) as hb:
            try:
                for original in manifest['cells']:
                    if _STOP: raise ControlledStop('stop requested before next cell')
                    if shutil.disk_usage(output).free < RESERVE: raise ControlledStop('40GiB reserve before next cell')
                    check_sources(manifest)
                    cell = dict(original)
                    if smoke_shots:
                        cell['shots'] = min(cell['shots'], smoke_shots)
                        cell['smoke_scope'] = 'nonformal_smoke'
                    root = output / 'cells' / cell['id']; root.mkdir(parents=True, exist_ok=True)
                    hb.update(phase='preparing_cell', cell=cell['id']); hb.flush()
                    physical = physical_check(adapter.prepare_cell(manifest, cell, root), cell['shots'])
                    physical_new = physical.get('new_physical_shots', 0)
                    require(type(physical_new) is int and 0 <= physical_new <= cell['shots'], 'invalid new physical-shot count')
                    total_new_physical += physical_new
                    hb.update(new_physical_shots=total_new_physical)
                    sample_identity = dict(identity, cell=cell, physical=physical['identity'])
                    raw = {k: physical[k] for k in ('shot_id', 'detectors', 'truth')}
                    old = saved(root / 'samples', sample_identity)
                    if old:
                        require(set(old[0]) == set(raw) and all(np.array_equal(old[0][k], v) for k,v in raw.items()), 'prepared samples differ on resume')
                    else:
                        publish(root / 'samples', raw, sample_identity, physical_shots=cell['shots'],
                                new_physical_shots=physical.get('new_physical_shots', 0))
                    counts = run_cell(root, identity, manifest, cell, physical, adapter,
                                      1 if cell['phase'] == 'timing' else workers, hb)
                    total_new += counts['native_returns']; total_reused += counts['reused_returns']
                    hb.update(new_published_returns=total_new, reused_returns=total_reused)
                    del physical
                hb.update(phase='summarizing', active_blocks=0); hb.flush()
                effective = dict(manifest, cells=[dict(c, shots=min(c['shots'], smoke_shots), smoke_scope='nonformal_smoke')
                                     if smoke_shots else c for c in manifest['cells']], smoke_shots=smoke_shots)
                result = summary.finalize(effective, output)
                complete = dict(schema=SCHEMA, identity=identity, complete=True,
                                full_design_complete=not bool(manifest.get('deferred_arms')),
                                deferred_arms=manifest.get('deferred_arms', []), summary=result,
                                new_native_returns_this_invocation=total_new, new_reused_returns_this_invocation=total_reused,
                                new_physical_shots_this_invocation=total_new_physical,
                                diagnostic_smoke=bool(smoke_shots), completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                path = output / 'completed.json'
                if path.exists():
                    old = read_json(path); require(old['identity'] == identity and old['summary'] == result, 'completed summary changed'); complete = old
                else: save_json(path, complete)
                hb.update(phase='completed', active_blocks=0, new_published_returns=total_new); hb.flush()
                return complete
            except ControlledStop as error:
                save_json(output / ('interrupted-' + uuid.uuid4().hex + '.json'), dict(reason=str(error), safe_after_drain=True))
                hb.update(phase='stopped', reason=str(error), active_blocks=0); hb.flush()
                raise
            except BaseException:
                if not (output / 'failure.json').exists():
                    save_json(output / 'failure.json', dict(error=traceback.format_exc(), unknown_unpublished_native_cost=None,
                              completed_cells_native_returns_this_invocation=total_new, last_progress=dict(hb.values), no_automatic_retry=True))
                hb.update(phase='failed', active_blocks=0, error='see failure.json and original raw evidence'); hb.flush()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-shots', type=int, default=0)
    args = parser.parse_args()
    require(all(os.environ.get(k) == '1' for k in shared.THREADS), 'six native thread variables must equal1')
    require(digest(args.manifest) == args.manifest_sha256, 'manifest digest changed')
    manifest = validate_manifest(read_json(args.manifest))
    require(sys.executable == manifest['python'], 'exact lexical Python required')
    check_sources(manifest)
    processes = shared.current_project_processes(manifest)
    require(not processes, 'other project Python is active: ' + json.dumps(processes))
    def stop(signum, frame):
        global _STOP
        _STOP = True
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, stop)
    result = run(manifest, args.manifest_sha256, args.output, workers=args.workers, resume=args.resume, smoke_shots=args.smoke_shots)
    print(json.dumps(dict(complete=result['complete'], new_native_returns=result['new_native_returns_this_invocation'])), flush=True)


if __name__ == '__main__':
    main()
