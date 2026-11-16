"""Independent integer verifier for two actual-DEM structural obstructions.

Does not import Sim, run a decoder, sample a circuit, or read diagnostic states.
Reconstructs H directly from Stim and the project's DEM conversion; independently
compares the earlier frozen graph, and verifies every combinatorial witness.
"""
from __future__ import annotations
import collections, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
import stim

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    cert=json.loads((HERE/'graph_obstruction_certificate.json').read_text())
    source=ROOT/'examples/circuits/bb144_memory_x_p0.004.stim'
    assert sha(source)==cert['circuit_sha256']
    sp=importlib.util.spec_from_file_location('independent_dem_conversion',ROOT/'python/tempo_bp/dem.py')
    dm=importlib.util.module_from_spec(sp);sp.loader.exec_module(dm)
    circuit=stim.Circuit.from_file(str(source))
    H=dm.dem_to_matrices(circuit.detector_error_model(decompose_errors=False)).check_matrix.tocsr()
    H.sort_indices()
    assert list(H.shape)==cert['H_shape'] and H.nnz==cert['H_nnz']
    assert hashlib.sha256(H.indptr.astype('<i8').tobytes()).hexdigest()==cert['H_indptr_sha256']
    assert hashlib.sha256(H.indices.astype('<i8').tobytes()).hexdigest()==cert['H_indices_sha256']
    old=np.load(ROOT/'research/tempo_mechanism_followup_20261112/evidence/bb144_dem_matrix.npz')
    assert np.array_equal(H.indptr,old['indptr']) and np.array_equal(H.indices,old['indices'])
    rows=[list(map(int,H.indices[H.indptr[a]:H.indptr[a+1]])) for a in range(H.shape[0])]
    columns=[[] for _ in range(H.shape[1])]
    for a, row in enumerate(rows):
        for i in row:columns[i].append(a)
    even={a for a,row in enumerate(rows) if len(row)%2==0}
    witnesses=cert['even_check_single_even_neighbor_witnesses']
    assert {x['check'] for x in witnesses}==even and len(witnesses)==len(even)
    for witness in witnesses:
        a,i=witness['check'],witness['variable']
        assert i in rows[a]
        assert set(columns[i])&even=={a}
    all_witnesses=cert['even_check_all_single_even_neighbors']
    assert {x['check'] for x in all_witnesses}==even and len(all_witnesses)==len(even)
    for witness in all_witnesses:
        a=witness['check']; vv=witness['variables']
        assert len(vv)==len(set(vv))==4
        assert vv==[i for i in rows[a] if set(columns[i])&even=={a}]
    # Graph on checks, with each degree-two variable acting as one edge.
    actual_edges=[[i,*aa] for i,aa in enumerate(columns) if len(aa)==2]
    assert actual_edges==cert['degree_two_variable_edges']
    incident=collections.defaultdict(list)
    for i,a,b in actual_edges:
        assert a!=b
        incident[a].append((b,i));incident[b].append((a,i))
    seen=set(); components=[]
    for root in sorted(incident):
        if root in seen:continue
        queue=[root];seen.add(root);edge_ids=set()
        for a in queue:
            for b,i in incident[a]:
                edge_ids.add(i)
                if b not in seen:seen.add(b);queue.append(b)
        assert len(edge_ids)==len(queue)-1
        components.append({'checks':len(queue),'variables':len(edge_ids)})
    # Independent leaf elimination verifies that no nonempty degree-two stopping set survives.
    degrees={a:len(vv) for a,vv in incident.items()}
    queue=collections.deque(a for a in incident if degrees[a]==1)
    removed=set()
    while queue:
        a=queue.popleft()
        if degrees[a]!=1:continue
        b,i=next((b,i) for b,i in incident[a] if i not in removed)
        removed.add(i);degrees[a]-=1;degrees[b]-=1
        if degrees[b]==1:queue.append(b)
    assert len(removed)==len(actual_edges)
    # Verify the stated active-check parity of the earlier integer reinforcing ray.
    ray_path=ROOT/'research/tempo_mechanism_followup_20261112/evidence/spectra_integer_ray.npz'
    ray=np.load(ray_path)
    w=np.abs(ray['R'])
    active=[a for a,row in enumerate(rows) if min(int(w[i]) for i in row)>0]
    reinforcing_parity=collections.Counter(len(rows[a])%2 for a in active)
    assert len(active)==585 and reinforcing_parity=={0:45,1:540}
    # One explicit integer check witnesses non-oddness of the actual map.
    a=next(a for a,row in enumerate(rows) if len(row)%2==1)
    # syndrome zero, all inputs +1 -> all outputs +1. With odd degree,
    # all inputs -1 still give output +1, which is not the negative output.
    assert (-1)**(len(rows[a])-1)==1
    out={'passed':True,'graph_shape':list(H.shape),'graph_edges':int(H.nnz),
         'check_degree_counts':dict(collections.Counter(map(len,rows))),
         'even_check_obstruction_witnesses':len(witnesses),
         'single_even_neighbors_per_even_check':4,
         'prior_reinforcing_active_check_parity':dict(reinforcing_parity),
         'degree_two_variables':len(actual_edges),
         'degree_two_components':dict(collections.Counter(f"{x['checks']}_checks_{x['variables']}_variables" for x in components)),
         'all_degree_two_edges_removed':len(removed),
         'nonodd_witness':{'check':a,'degree':len(rows[a]),'syndrome':0,'positive_inputs_output':1,'negative_inputs_output':1},
         'interpretation':{'even_active_G1_minus':'Impossible on this complete graph.',
              'common_b_equals_s_equals_minus_one':'Impossible on the full graph or a G3 stopping-core reduction preserving all variable incidences.',
              'antipodal_noncontracting_rays':'Impossible for -1/2 < gamma < 0.',
              'antipodal_mirror_negative_root':'Impossible for all gamma < 0.',
              'other_reversing_objects':'Not ruled out.'},
         'decoder_iterations':0,'new_syndrome_samples':0,
         'sources':{'circuit_sha256':sha(source),'certificate_sha256':sha(HERE/'graph_obstruction_certificate.json'),'prior_integer_ray_sha256':sha(ray_path)}}
    (HERE/'obstruction_verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
