"""Bounded read-only adapters for existing BB banks and cutoff-safe reuse.

Only consumed sample/output blocks are read. New physical sampling is confined
to the explicitly declared p=.006 cells; original artifacts are never changed.
"""
from pathlib import Path
import hashlib,json,sys,fcntl,copy,math
import numpy as np
from scipy import sparse
import run_sgam_compact_ensemble_validation as io

_CACHE={}
_LOCKS={}

def checked(path, sha):
    path=Path(path)
    io.require(io.digest(path)==sha, 'input bytes changed: '+str(path))
    return path

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def hold(path):
    path=Path(path)
    if str(path) not in _LOCKS:
        f=path.open('rb');fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);_LOCKS[str(path)]=f

def bank_manifest(spec):
    key=('bank',spec['path'],spec['manifest_sha256'])
    if key not in _CACHE:
        root=Path(spec['path']);hold(root/'run.lock')
        m=io.read_json(checked(root/'manifest.json',spec['manifest_sha256']))
        io.require(m['state']=='completed' and m['basis']=='X','only completed X bank')
        ph=io.read_json(checked(root/'physical/manifest.json',m['physical_manifest_sha256']))
        for name,sha in ph['files'].items():checked(root/'physical'/name,sha)
        H=sparse.load_npz(root/'physical/H.npz').tocsr();O=sparse.load_npz(root/'physical/O.npz').tocsr()
        arrays=load_npz(root/'physical/physical.npz')
        _CACHE[key]=(m,ph,H,O,arrays,(root/'physical/model.dem').read_text())
    return _CACHE[key]

def old_samples(spec,N,n,p):
    root=Path(spec['path']);m,ph,H,O,a,dem=bank_manifest(spec)
    io.require(m['n']==n and m['p']==p and N<=m['shots'],'bank cell/prefix mismatch')
    det=np.empty((N,H.shape[0]),dtype=np.uint8);truth=np.empty((N,O.shape[0]),dtype=np.uint8)
    pos=0;consumed=[]
    for e in m['blocks']:
        if pos>=N:break
        io.require(e['start']==pos,'noncontiguous old sample bank')
        base=root/'blocks'/f'{pos:012d}'
        checked(base.with_suffix('.json'),e['receipt_sha256']);z=load_npz(checked(base.with_suffix('.npz'),e['file_sha256']))
        count=e['stop']-pos
        io.require(np.array_equal(z['shots'],np.arange(pos,e['stop'],dtype=np.uint64)),'old shot IDs')
        for name,width,out in [('detectors',H.shape[0],det),('observables',O.shape[0],truth)]:
            packed=z[name];io.require(packed.dtype==np.uint8 and packed.shape==(count,(width+7)//8),'sample packed shape')
            raw=np.unpackbits(packed,axis=1,count=width,bitorder='little')
            io.require(np.array_equal(np.packbits(raw,axis=1,bitorder='little'),packed),'sample nonzero padding')
            out[pos:min(e['stop'],N)]=raw[:min(count,N-pos)]
        consumed.append(e);pos=e['stop']
    io.require(pos>=N,'sample prefix missing')
    return dict(H=H,O=O,**a,dem_text=dem,detectors=det,truth=truth,shot_id=np.arange(N,dtype=np.uint64),
        identity={'bank':spec,'n':n,'p':p,'shots':N,'consumed_blocks_sha256':hashlib.sha256(io.canonical(consumed)).hexdigest()})

def compact_manifest(manifest):
    ref=manifest['old_compact_manifest'];key=('compact',ref['sha256'])
    if key not in _CACHE:_CACHE[key]=io.read_json(checked(ref['path'],ref['sha256']))
    return _CACHE[key]

def compact_samples(manifest,cell):
    old=compact_manifest(manifest);spec=cell['samples'];root=Path(spec['path'])
    for name,sha in spec['pins'].items():checked(root/name,sha)
    sm=io.read_json(root/'samples.json');z=load_npz(root/'samples.npz')
    identity=sm['identity'];n=cell['n'];N=cell['shots']
    io.require(sm['npz_sha256']==spec['pins']['samples.npz'] and identity['n']==n
        and identity['replicate']['decoder_seed']==cell['seed'] and identity['manifest_sha256']==manifest['old_compact_manifest']['sha256'],'compact sample identity')
    phspec=old['physical_refs_by_size'][str(n)];key=('compact_physical',n)
    if key not in _CACHE:
        H,O,a,circuit=io.load_physical(phspec,expected_n=n)
        import stim
        dem=stim.Circuit.from_file(circuit).detector_error_model(decompose_errors=False)
        _CACHE[key]=(H,O,a,str(dem))
    H,O,a,dem=_CACHE[key]
    io.require(np.array_equal(z['shot_id'],np.arange(len(z['shot_id']),dtype=np.uint64)) and N<=len(z['shot_id']),'compact original IDs')
    return dict(H=H,O=O,**a,dem_text=dem,detectors=z['detectors'][:N],truth=z['truth'][:N],shot_id=z['shot_id'][:N],
        identity={'samples':spec,'old_identity':identity,'shots':N})

def new_samples(manifest,cell,cell_dir):
    import stim
    from relay_bp.stim import CheckMatrices
    core=Path(manifest['core']['path']);sys.path.insert(0,str(core/'tests'))
    from testdata import get_test_circuit,filter_detectors_by_basis
    n=cell['n'];p=cell['p'];N=cell['shots'];rounds=6 if n==72 else 12
    io.require(p==.006 and cell['samples']['kind']=='new','new sampling limited to declared .006')
    source=get_test_circuit(circuit=f'bicycle_bivariate_{n}_12_{rounds}_memory_X',error_rate=p,distance=rounds,rounds=rounds,
        noise_model='uniform_circuit',search_path=core/'tests/testdata/bicycle_bivariate')
    filtered=filter_detectors_by_basis(source,'X');dem=filtered.detector_error_model(decompose_errors=False)
    matrices=CheckMatrices.from_dem(dem,decomposed_hyperedges=False,prune_decided_errors=True,threshold=0.)
    H=matrices.check_matrix.tocsr();O=matrices.observables_matrix.tocsr()
    def bias(x,N):return np.zeros(N,dtype=np.uint8) if x is None else np.asarray(x,dtype=np.uint8)
    a=dict(priors=np.asarray(matrices.error_priors,dtype=np.float64),syndrome_bias=bias(matrices.syndrome_bias,H.shape[0]),observable_bias=bias(matrices.observables_bias,O.shape[0]))
    prepared=Path(cell_dir)/'prepared';prepared.mkdir(parents=True,exist_ok=True)
    context={'n':n,'p':p,'shots':N,'seed':cell['samples']['stim_seed'],'core':manifest['core'],
        'circuit_sha256':hashlib.sha256(str(filtered).encode()).hexdigest(),'dem_sha256':hashlib.sha256(str(dem).encode()).hexdigest()}
    for name,text in [('source.stim',str(source)),('filtered.stim',str(filtered)),('model.dem',str(dem))]:
        path=prepared/name
        if path.exists():io.require(path.read_text()==text,'new physical source changed')
        else:io.atomic(path,lambda f,t=text:f.write(t.encode()))
    saved=io.saved(prepared/'raw',context)
    if saved is None:
        d,t=filtered.compile_detector_sampler(seed=cell['samples']['stim_seed']).sample(N,separate_observables=True)
        z=dict(shot_id=np.arange(N,dtype=np.uint64),detectors=d,truth=t)
        io.publish(prepared/'raw',z,context,new_physical_shots=N,sampler_calls=1)
    else:z=saved[0]
    return dict(H=H,O=O,**a,dem_text=str(dem),**z,identity=context,new_physical_shots=N if saved is None else 0)

def prepare_cell(manifest,cell,cell_dir):
    _CACHE[('paper_target',cell['id'])]=Path(cell_dir)
    for key in list(_CACHE):
        if key[0]=='output':del _CACHE[key]
    kind=cell['samples']['kind']
    if kind=='bank':result=old_samples(cell['samples'],cell['shots'],cell['n'],cell['p'])
    elif kind=='compact':result=compact_samples(manifest,cell)
    elif kind=='new':result=new_samples(manifest,cell,cell_dir)
    else:raise ValueError('unknown sample kind')
    H=result['H'];O=result['O'];N=cell['shots']
    io.require(H.has_canonical_format and O.has_canonical_format and np.all(H.data==1) and np.all(O.data==1),'canonical binary H/O')
    io.require(result['priors'].shape==(H.shape[1],) and np.all(np.isfinite(result['priors'])) and np.all((result['priors']>0)&(result['priors']<1)),'priors')
    io.binary(result['detectors'],(N,H.shape[0]),'detectors');io.binary(result['truth'],(N,O.shape[0]),'truth')
    return result

def six_kwargs(arm):
    cfg=copy.deepcopy(arm['config']);method=arm['method']
    if method=='SGAM':
        p=cfg['parameters'];kw={'family':'sgam','total_iter':cfg.get('total_cap',3080),'pre_iter':cfg['pre_iter'],'alpha':p.pop('alpha'),'seed':p.pop('seed'),'adaptive_gamma_update_interval':cfg['K']}
        kw.update({'adaptive_gamma_'+k:v for k,v in p.items()});return kw
    if method in ('BP','DMem'):
        kw={'family':method.lower(),'total_iter':cfg.pop('B'),'pre_iter':cfg.pop('P'),'alpha':cfg.pop('alpha'),'seed':cfg.pop('seed')}
        if method=='DMem':
            cfg['gamma_min']=cfg['initial_gamma_min'];cfg['gamma_max']=cfg['initial_gamma_max']
        kw.update({'adaptive_gamma_'+k:v for k,v in cfg.items()});return kw
    if method=='Relay':
        cfg['pre_iter']=cfg.pop('P')
        for k in ['implementation','maximum_total_iterations','equal_budget_to_sgam']:cfg.pop(k)
        return cfg
    if method=='BP_OSD':
        io.require(cfg['max_iter']==80 and cfg['bp_method']=='minimum_sum' and cfg['osd_method']=='osd_cs' and cfg['osd_order']==10 and cfg['stimbposd']=='0.2.0' and cfg['ldpc']=='2.4.1','old BP-OSD configuration changed')
        return {}
    raise ValueError('unsupported reuse method')

def config_match(old,new,kind):
    a=copy.deepcopy(old);b=copy.deepcopy(new)
    if kind=='standalone':a.pop('total_iter');b.pop('total_iter')
    # alpha is a real-valued native parameter; JSON 1 and 1.0 are identical.
    # Normalize only integral floats, preserving exact differences in all other
    # fields (including seeds/bools) and without a tolerance or lossy int cast.
    for config in (a,b):
        if 'alpha' in config:
            alpha=config['alpha']
            io.require(type(alpha) in (int,float) and (type(alpha) is int or math.isfinite(alpha)), 'alpha must be a finite real number, not bool')
            if type(alpha) is float and alpha.is_integer():config['alpha']=int(alpha)
    io.require(io.canonical(a)==io.canonical(b),'reuse configuration differs beyond allowed budget')

def six_source(spec,cell):
    key=('six',spec['path'],io.canonical(cell['samples']))
    if key not in _CACHE:
        root=Path(spec['path']);hold(root/'coordinator.lock');hold(root/'workers.lock')
        for name,sha in spec['pins'].items():checked(root/name,sha)
        q=io.read_json(root/'request.json');ident=io.read_json(root/'identity.json');audit=io.read_json(root/'audit.json')
        io.require(audit['valid'] is True,'old actual audit not valid')
        io.require(q['bank']['path']==cell['samples']['path'] and q['bank']['manifest_sha256']==cell['samples']['manifest_sha256'],'old outputs belong to different sample bank')
        io.require(q['expected_extension_sha256']==io.EXTENSION_SHA and q['expected_core_head']==io.CORE_HEAD,'old core differs')
        receipts={(x['method'],x['start']):x['receipt'] for x in audit['artifacts']}
        _CACHE[key]=(ident,receipts)
    return _CACHE[key]

def paper_cell_declaration(cell):
    result=copy.deepcopy(cell)
    for arm in result['arms']:arm.pop('reuse_paper',None)
    return result

def copy_paper_event(source_root,target_root,relative,expected):
    relative=Path(str(relative))
    io.require(not relative.is_absolute() and len(relative.parts)==2 and relative.parts[0]=='numeric-events',
               'unsafe published numeric event path')
    source=Path(source_root)/relative
    event=io.read_json(checked(source,expected))
    raw=source.with_suffix('.npz')
    io.require(event['npz_file']==raw.name,'numeric raw event filename differs')
    checked(raw,event['npz_sha256'])
    # Preserve original event bytes, NPZ first; never rewrite provenance.
    for origin,sha in ((raw,event['npz_sha256']),(source,expected)):
        target=Path(target_root)/relative.with_suffix(origin.suffix)
        if target.exists():checked(target,sha)
        else:
            payload=origin.read_bytes()
            io.require(hashlib.sha256(payload).hexdigest()==sha,'numeric source changed during copy')
            io.atomic(target,lambda f,payload=payload:f.write(payload))

def load_paper_reuse(manifest,cell,arm,start,stop,physical):
    spec=arm.get('reuse_paper')
    if spec is None or cell['phase']=='timing':return None
    root=Path(spec['root'])
    io.require(root.is_absolute(),'absolute previous paper root required')
    mref,iref=spec['manifest_ref'],spec['identity_ref']
    io.require(Path(iref['path'])==root/'identity.json','previous identity must belong to source root')
    key=('paper_source',str(root),mref['sha256'],iref['sha256'],cell['id'])
    if key not in _CACHE:
        old=io.read_json(checked(mref['path'],mref['sha256']))
        identity=io.read_json(checked(iref['path'],iref['sha256']))
        io.require(identity['manifest_sha256']==mref['sha256'] and identity['core']==manifest['core']
                   and old['core']==manifest['core'] and identity['scope']=='paper_v5'
                   and identity['smoke_shots']==0,'previous paper source identity differs')
        for name in ('source_files','adapter_sha256','summary_sha256'):
            io.require(identity[name]==old[name],'previous identity/manifest source differs')
        matches=[c for c in old['cells'] if c['id']==cell['id']]
        io.require(len(matches)==1,'previous paper cell missing/duplicated')
        _CACHE[key]=(identity,matches[0])
    identity,oldcell=_CACHE[key]
    io.require(io.canonical(paper_cell_declaration(oldcell))==io.canonical(paper_cell_declaration(cell)),
               'previous paper cell declaration differs')
    base=root/'cells'/cell['id']/'arms'/arm['id']/f'{start:012d}'
    expected=dict(identity,cell=oldcell,sample_identity=physical['identity'],arm=arm['id'],start=start,stop=stop)
    previous=io.saved(base,expected)
    if previous is None:return None
    arrays,receipt=previous
    ids=physical['shot_id'][start:stop]
    io.require(np.array_equal(arrays['shot_id'],ids) and arrays['shot_id'].dtype==np.uint64,
               'previous published shot IDs differ')
    oldarm=next(a for a in oldcell['arms'] if a['id']==arm['id'])
    io.require(io.canonical(oldarm['kwargs'])==io.canonical(arm['kwargs']) and oldarm['kind']==arm['kind']
               and oldarm['cap']==arm['cap'],'previous published decoder differs')
    paths=arrays.get('numeric_event_path',np.full(len(ids),'',dtype='U256'))
    hashes=arrays.get('numeric_event_sha256',np.full(len(ids),b'',dtype='S64'))
    io.require(paths.shape==hashes.shape==(len(ids),),'numeric event reference shapes differ')
    for path,sha in zip(paths,hashes):
        if str(path):
            target=_CACHE.get(('paper_target',cell['id']))
            io.require(target is not None,'prepare_cell required before copying numeric events')
            copy_paper_event(root/'cells'/cell['id'],target,path,bytes(sha).decode('ascii'))
    arrays=dict(arrays,executed=np.zeros(len(ids),dtype=bool))
    arrays.setdefault('numeric_nonfinite',np.asarray(arrays.get('numeric_failure',np.zeros(len(ids),dtype=bool))).copy())
    return dict(arrays=arrays,reusable=np.ones(len(ids),dtype=bool),source={
        'kind':'previous_paper_published_block','root':str(root),'manifest_ref':mref,'identity_ref':iref,
        'receipt':str(base.with_suffix('.json')),'sha256':io.digest(base.with_suffix('.json')),
        'source_metadata':{k:v for k,v in receipt.items() if k!='identity'},
        'new_native_returns':0})

def load_reuse(manifest,cell,arm,start,stop,physical):
    paper=load_paper_reuse(manifest,cell,arm,start,stop,physical)
    if paper is not None:return paper
    spec=arm.get('reuse')
    if spec is None or cell['phase']=='timing':return None
    # Producer blocks are at most 64 rows; tolerate a final partial requested prefix.
    ids=physical['shot_id'][start:stop];chunks=[];sources=[]
    for pos in range(start,stop):
        shot=int(physical['shot_id'][pos]);oldstart=shot//64*64
        cachekey=('output',spec['path'],spec['member'],oldstart,cell['n'],cell['seed'],io.canonical(arm['kwargs']),io.canonical(cell['samples']))
        if cachekey not in _CACHE:
            root=Path(spec['path'])
            if spec['kind']=='compact':
                old=compact_manifest(manifest);member=spec['member']
                if member=='relay':oldkw=io.relay_kwargs(cell['seed'],old);kind='relay'
                else:
                    record=next(x for x in old['union_records_by_size'][str(cell['n'])] if x['id']==member)
                    oldkw=io.member_kwargs(record,cell['seed']);kind='standalone'
                config_match(oldkw,arm['kwargs'],kind)
                base=root/'members'/member/f'{oldstart:012d}';meta=io.read_json(base.with_suffix('.json'))
                ident=meta['identity']
                io.require(ident['member']==member and ident['n']==cell['n'] and ident['replicate']['decoder_seed']==cell['seed']
                    and ident['manifest_sha256']==manifest['old_compact_manifest']['sha256'] and ident['core']==manifest['core'],'old compact output identity')
                io.require(cell['samples']['path']==spec['path'],'compact output sample path mismatch')
                z=load_npz(checked(base.with_suffix('.npz'),meta['npz_sha256']))
                src={'receipt':str(base.with_suffix('.json')),'sha256':io.digest(base.with_suffix('.json'))}
            else:
                ident,receipts=six_source(spec,cell);member=spec['member'];kind=arm['kind']
                oldkw=six_kwargs(ident['arms'][member]);config_match(oldkw,arm['kwargs'],kind)
                ref=receipts[member,oldstart];meta=io.read_json(checked(ref['path'],ref['sha256']))
                outref=meta['files']['arrays'];z=load_npz(checked(root/outref['path'],outref['sha256']))
                z['iterations']=z.pop('total_iterations');z['prior_cost']=np.full(len(z['shot_id']),np.nan)
                src={'receipt':ref['path'],'sha256':ref['sha256']}
            io.require(np.array_equal(z['shot_id'],np.arange(oldstart,oldstart+len(z['shot_id']),dtype=np.uint64)),'old output global IDs')
            _CACHE[cachekey]=(z,src)
        z,src=_CACHE[cachekey];i=shot-oldstart
        chunks.append({k:v[i:i+1] for k,v in z.items() if k in ('shot_id','corrections','predicted','valid','iterations','decoder_seconds','prior_cost')});sources.append(src)
    arrays={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    arrays.setdefault('numeric_nonfinite',np.asarray(arrays.get('numeric_failure',np.zeros(len(ids),dtype=bool))).copy())
    if arm['kind']=='standalone':mask=arrays['valid']&(arrays['iterations']<=arm['cap'])
    else:mask=np.ones(stop-start,dtype=bool)
    return {'arrays':arrays,'reusable':mask,'source':list({x['receipt']:x for x in sources}.values())}
