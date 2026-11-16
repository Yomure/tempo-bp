"""Rebuild Table 1 DEMs from the circuits actually archived for the experiments.

Only Stim error propagation and the frozen CheckMatrices converter are called.
There is no circuit sampling or decoder construction/execution. Source archives remain
read-only; selected circuit/H/O bytes are streamed in memory.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy import sparse
import scipy
import stim
import zstandard

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'manuscript/tables/table1_dem_provenance.json'
OPTIONS = dict(decompose_errors=False, decomposed_hyperedges=False,
               prune_decided_errors=True, threshold=0.0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_converter():
    path = ROOT / 'reproduce/frozen_core/src/relay_bp/stim/sinter/check_matrices.py'
    spec = importlib.util.spec_from_file_location('table1_frozen_check_matrices', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.CheckMatrices, path


def archive_bytes(path, members):
    result = {}
    with ExitStack() as stack:
        raw = stack.enter_context(path.open('rb'))
        if path.suffix == '.zst':
            stream = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(raw))
            archive = stack.enter_context(tarfile.open(fileobj=stream, mode='r|'))
        else:
            archive = stack.enter_context(tarfile.open(fileobj=raw, mode='r|gz'))
        for member in archive:
            if member.name in members:
                result[member.name] = archive.extractfile(member).read()
                if result.keys() >= members:
                    break
    assert result.keys() >= members, (str(path), members - result.keys())
    return result


def lp20_metadata_records():
    """Survey every LP20 input receipt in the supplied LP20 archive."""
    archive = ROOT / 'data/lp20/raw/lp20-transfer-complete.tar.gz'
    records = []
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            if member.name.endswith('/inputs-ready.json'):
                raw = stream.extractfile(member).read()
                data = json.loads(raw)
                if data.get('spec', {}).get('code') == 'lp20':
                    records.append(dict(source=str(archive.relative_to(ROOT)) + '::' + member.name,
                        sha256=sha(raw), H_shape=data['H_shape'], H_nnz=data['H_nnz'],
                        p=data['spec']['p'], dem_options=data['dem_options']))
    assert records
    return records


def lp20_conversion_diagnostics(circuit, dem, converter):
    d_supports, dl_supports = set(), set()
    undetectable = 0
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        det, obs = set(), set()
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                det.symmetric_difference_update((target.val,))
            elif target.is_logical_observable_id():
                obs.symmetric_difference_update((target.val,))
        d, o = tuple(sorted(det)), tuple(sorted(obs))
        d_supports.add(d)
        dl_supports.add((d, o))
        undetectable += not det
    try:
        graphlike = circuit.detector_error_model(decompose_errors=True)
        decomposition = dict(succeeded=True, error_instructions=graphlike.num_errors)
    except ValueError as error:
        decomposition = dict(succeeded=False, reason=str(error).split('\n\n')[0])
    no_idle = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != 'DEPOLARIZE1':
            no_idle.append(instruction)
    alternative = no_idle.detector_error_model(decompose_errors=False)
    alternative_matrices = converter.from_dem(alternative, **{k:v for k,v in OPTIONS.items() if k != 'decompose_errors'})
    raw_matrices = converter.from_dem(dem, decomposed_hyperedges=False, prune_decided_errors=False)
    receipts = lp20_metadata_records()
    assert all(r['H_shape'] == [dem.num_detectors, raw_matrices.check_matrix.shape[1]] and r['dem_options'] == OPTIONS for r in receipts)
    return dict(unique_detector_supports=len(d_supports), unique_detector_and_observable_supports=len(dl_supports),
        undetectable_error_instructions=undetectable, unpruned_columns=raw_matrices.check_matrix.shape[1],
        strict_graphlike_decomposition=decomposition,
        no_idle=dict(operation='Remove DEPOLARIZE1 instructions only (idle depolarization in the frozen LP20 noise helper); retain all gates, resets and measurements.',
            circuit_sha256=sha(str(no_idle).encode()), detectors=alternative.num_detectors,
            dem_error_instructions=alternative.num_errors, fault_mechanisms=alternative_matrices.check_matrix.shape[1],
            H_nnz=int(alternative_matrices.check_matrix.nnz)),
        archived_lp20_input_receipts=receipts,
        old_draft_number=101442,
        conclusion='139722 is the archived and rebuilt production decoder-input column count. The 101442 value is unsupported in the old prose; its historical origin is unresolved. None of the audited conversion distinctions or archived LP20 input receipts yields 101442.')


def matrix_digest(matrix):
    """Content hash independent of NPZ timestamps and sparse storage format."""
    m = matrix.tocsc(copy=True)
    m.sort_indices()
    h = hashlib.sha256()
    for a in (np.array(m.shape), m.indptr, m.indices, m.data):
        h.update(np.asarray(a, dtype='<i8').tobytes())
    return h.hexdigest()


@lru_cache(None)
def compute_audit():
    from extra_loaders import table_code_shapes
    shapes = table_code_shapes()
    converter, converter_path = load_converter()
    references_path = ROOT / 'research/mechanism_population/transfer/references.json'
    references = json.loads(references_path.read_text())
    bb_manifest_path = ROOT / 'reproduce/runners/bb_main/manifest-v7.json'
    bb_manifest = json.loads(bb_manifest_path.read_text())
    names = {'LP20': 'lp20', 'Kasai-96': 'kasai', 'Coset-128': 'coset128', 'Mitten-540': 'mitten540'}
    specs = {}
    for code, row in shapes.items():
        if '::' in row['source']:
            archive, member = row['source'].split('::')
            parent = str(Path(member).parent)
            circuit_name = 'filtered.stim' if code.startswith('BB') else 'circuit.stim'
        else:
            ref = references[names[code]]['original_circuit_source']
            archive = ref['archive']
            parent = str(Path(ref['member']).parent)
            circuit_name = 'circuit.stim'
        if code.startswith('BB'):
            cell = next(c for c in bb_manifest['cells'] if c['id'] == code + '-p004-single')
            assert cell['samples']['kind'] == 'bank'
            parent = 'results/' + cell['samples']['path'].split('/results/', 1)[1] + '/physical'
        specs[code] = dict(archive=archive, parent=parent, circuit_name=circuit_name)
    by_archive = {}
    for spec in specs.values():
        by_archive.setdefault(spec['archive'], set()).update(
            spec['parent'] + '/' + name for name in (spec['circuit_name'], 'H.npz', 'O.npz'))
    content = {archive: archive_bytes(ROOT / archive, members) for archive, members in by_archive.items()}
    records = {}
    for code in ('BB144', 'BB72', 'LP20', 'Kasai-96', 'Coset-128', 'Mitten-540'):
        spec = specs[code]
        files = {name: content[spec['archive']][spec['parent'] + '/' + name]
                 for name in (spec['circuit_name'], 'H.npz', 'O.npz')}
        circuit = stim.Circuit(files[spec['circuit_name']].decode())
        dem = circuit.detector_error_model(decompose_errors=OPTIONS['decompose_errors'])
        matrices = converter.from_dem(dem, **{k:v for k,v in OPTIONS.items() if k != 'decompose_errors'})
        h, o = matrices.check_matrix, matrices.observables_matrix
        saved_h, saved_o = (sparse.load_npz(io.BytesIO(files[name])) for name in ('H.npz', 'O.npz'))
        assert h.shape == saved_h.shape and (h != saved_h).nnz == 0, code
        assert o.shape == saved_o.shape and (o != saved_o).nnz == 0, code
        assert h.shape == (shapes[code]['detectors'], shapes[code]['fault_mechanisms']), code
        entry = dict(detectors=h.shape[0], fault_mechanisms=h.shape[1],
            dem_error_instructions=dem.num_errors, H_nnz=int(h.nnz), O_shape=list(o.shape),
            source=spec['archive'] + '::' + spec['parent'] + '/' + spec['circuit_name'],
            archived_matrix_source=spec['archive'] + '::' + spec['parent'] + '/H.npz',
            cross_checked_dimension_metadata_source=shapes[code]['source'],
            circuit_sha256=sha(files[spec['circuit_name']]), dem_sha256=sha(str(dem).encode()),
            archived_file_sha256={n:sha(b) for n,b in files.items()},
            H_content_sha256=matrix_digest(h), O_content_sha256=matrix_digest(o),
            rebuilt_H_equals_archived=True, rebuilt_O_equals_archived=True,
            dem_options=OPTIONS)
        if code.startswith('BB'):
            entry['experiment_manifest_source'] = str(bb_manifest_path.relative_to(ROOT))
            entry['experiment_manifest_sha256'] = sha(bb_manifest_path.read_bytes())
            entry['experiment_cell'] = code + '-p004-single'
        if code in names:
            ref = references[names[code]]
            assert entry['circuit_sha256'] == ref['original_circuit_sha256'], code
            entry['circuit_matches_transfer_gate_sha256'] = True
        if code == 'LP20':
            entry['discrepancy_diagnostic'] = lp20_conversion_diagnostics(circuit, dem, converter)
        records[code] = entry
    return dict(status='PASS', no_decoder_calls=True, no_sampling_calls=True,
        dimensions='Rows and columns of the full undecomposed decoder input H; one column per fault effect after the production converter and threshold-zero pruning.',
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, stim=stim.__version__),
        converter_source=str(converter_path.relative_to(ROOT)), converter_sha256=sha(converter_path.read_bytes()),
        transfer_reference_source=str(references_path.relative_to(ROOT)), transfer_reference_sha256=sha(references_path.read_bytes()),
        codes=records)


def table_code_shapes_rebuilt():
    return {code: {key:record[key] for key in ('detectors', 'fault_mechanisms', 'source')}
            for code, record in compute_audit()['codes'].items()}


def check_provenance():
    assert json.loads(OUT.read_text()) == compute_audit()
    return dict(file=str(OUT.relative_to(ROOT)), status='PASS',
                codes=len(compute_audit()['codes']), archived_H_O_elementwise_equal=True,
                no_decoder_calls=True, no_sampling_calls=True)


def write_provenance():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(compute_audit(), indent=2) + '\n')


if __name__ == '__main__':
    write_provenance()
    print(json.dumps({code: [r['detectors'], r['fault_mechanisms']] for code, r in compute_audit()['codes'].items()}))
