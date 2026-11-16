"""Merge complete E1 populations and complete E2 prefixes without decoder calls.

E1 complete arms always take precedence over stratified E2 diagnostic traces.
Only complete, unselected E2 prefixes fill missing arms. Pairing is by explicit
global shot ID after clipping both inputs to their available common prefix.
Cross-binary pairs require an explicit successful equivalence receipt. New
negative arms use dedicated local BP references with matching binary and priors.
Run --require-complete for the final 120 speed and 54 nesting rows. Mixed-execution
adjacent-gamma pairs remain explicitly blocked unless a local BP reference works.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from reuse_e1 import roc_summary

BASE=Path(__file__).resolve().parents[1]
CAP=3000
GAMMAS=[-.3,-.2,-.15,-.1,-.075,-.05,-.03,-.02,-.01,0,.0125,.025,.05,.075,.1,.15,.2,.3,.4]
CODES=['bb144','bb72','lp20','kasai','mitten540','coset128']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def local_group(code,meta,conf):
    prior=meta.get('priors_sha256')
    origin='metadata'
    if prior is None and code not in ['bb144','bb72']:
        prior=conf['matrices_sha256']['priors'];origin='frozen_E1_transfer_inputs'
    if prior is None:prior='unrecorded';origin='unrecorded_do_not_assume_equivalence'
    return 'E2:'+code+':'+meta['core_binary_sha256']+':'+prior,prior,origin

def definitions(path):
    result={}
    for line in path.read_text().splitlines():
        if line.startswith('# ') and ': ' in line:
            name,desc=line[2:].split(': ',1);result[name]=desc
    return result

def emit(path,rows,defs,complete):
    temp=path.with_suffix('.part.csv')
    with temp.open('w',newline='') as f:
        f.write(f'# dataset_complete: {str(complete).lower()}; complete E1 arms take precedence; E2 stratified traces excluded.\n')
        f.write('# Blank values mean unavailable or undefined; all calculations reuse saved outputs with zero decoder calls.\n')
        for name,desc in defs.items():f.write(f'# {name}: {desc}\n')
        writer=csv.DictWriter(f,fieldnames=list(defs));writer.writeheader();writer.writerows(rows)
    temp.replace(path)

def finish_arm(info,raw):
    n=len(raw['shot_id'])
    assert np.array_equal(raw['shot_id'],np.arange(n)),(info['code'],info['gamma'],'not a complete prefix')
    assert all(len(v)==n for v in raw.values())
    assert np.all((raw['iterations']>=0)&(raw['iterations']<=info['source_cap']))
    raw['valid']=raw['valid'].astype(bool);raw['nonfinite']=raw['nonfinite'].astype(bool)
    raw['nonfinite_known']=raw['nonfinite_known'].astype(bool)
    return dict(info,n=n,raw=raw)

def load_arms(base):
    snapshot=base/'e1_snapshot';inv=json.loads((snapshot/'inventory.json').read_text());arms={};skipped=[]
    for code in CODES:
        item=inv['codes'][code];conf=item['config']
        for name,entry in item['complete_arms'].items():
            g=None if name=='tempo' else float(name[6:])
            if g is not None and g not in GAMMAS:continue
            path=snapshot/entry['raw'];assert sha(path)==entry['sha256']
            with np.load(path) as z:raw={k:z[k] for k in ['valid','iterations','final_abs_posterior','nonfinite']}
            assert len(raw['valid'])==conf['shots']
            raw.update(shot_id=np.arange(conf['shots']),nonfinite_known=np.ones(conf['shots'],bool))
            receipt=json.loads((snapshot/entry['receipt']).read_text())
            assert receipt['cohort_sha256']==item['cohort_sha256']
            info=dict(code=code,gamma=g,source_cap=conf['cap'],sample_seed=conf['sample_seed'],
                decoder_seed=conf['decoder_seed'],profile=conf['profile'],source='E1_saved_arrays',selection='full_E1_cohort',
                execution_binary_sha256=conf['core_binary_sha256'],pairing_group='E1:'+code+':'+conf['core_binary_sha256'],
                cohort_sha256=item['cohort_sha256'],source_seconds=receipt['seconds'],
                raw_path=str(path.relative_to(base)),raw_sha256=entry['sha256'],raw_hash_kind='single_NPZ_SHA256')
            if 'matrices_sha256' in conf:prior=conf['matrices_sha256']['priors']
            else:prior=json.loads((snapshot/'matrices_exact'/code/'metadata.json').read_text())['canonical_sha256']['priors']
            info.update(priors_sha256=prior,prior_identity_source='E1_exact_inputs')
            arms[(code,g)]=finish_arm(info,raw)
    for path in sorted((base/'raw').glob('*/*/metadata.json')):
        meta=json.loads(path.read_text());code=meta['code'];g=meta['gamma'];key=(code,g)
        if key in arms:continue
        if not meta.get('complete') or meta.get('selection')!='prefix':
            skipped.append(str(path.relative_to(base)));continue
        assert code in CODES and g in GAMMAS
        conf=inv['codes'][code]['config']
        assert meta['cohort_sha256']==inv['codes'][code]['cohort_sha256']
        assert meta['seed']==conf['sample_seed'] and meta['decoder_seed']==conf['decoder_seed']
        assert meta['profile']==conf['profile'] and meta['circuit_sha256']==conf['circuit_sha256']
        assert meta.get('target_cap',meta['cap'])==CAP
        parts=[];files=[]
        for block in sorted(path.parent.glob('trace_*.npz')):
            if '.part.' in block.name:continue
            with np.load(block) as z:
                stopped=z['diagnostic_stopped'].astype(bool) if 'diagnostic_stopped' in z else np.zeros(len(z['shot_id']),bool)
                trace_valid=z['valid'] if 'valid' in z else z['trace_valid']
                target_present='target_valid' in z and 'target_iterations' in z
                if not target_present:
                    assert not stopped.any(),f'Missing cap-{CAP} endpoint after diagnostic stop: {block}'
                    assert meta['cap']>=CAP or np.all(trace_valid),f'Trace cap below target without complete endpoints: {block}'
                valid=z['target_valid'] if target_present else trace_valid
                iteration=z['target_iterations'] if target_present else z['iterations']
                if 'cohort_valid_at3000' in z:assert np.array_equal(z['cohort_valid_at3000'],valid)
                amp=z['target_final_abs_posterior'] if 'target_final_abs_posterior' in z else z['final_abs_posterior']
                nf=z['target_nonfinite'] if 'target_nonfinite' in z else z['nonfinite']
                known=np.ones(len(valid),bool) if 'target_nonfinite' in z else ~stopped
                parts.append(dict(shot_id=z['shot_id'],valid=valid,iterations=iteration,final_abs_posterior=amp,
                                  nonfinite=nf,nonfinite_known=known))
            files.append(dict(path=str(block.relative_to(base)),sha256=sha(block)))
        assert parts,f'Complete metadata without blocks: {path}'
        raw={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        order=np.argsort(raw['shot_id']);raw={k:v[order] for k,v in raw.items()}
        assert len(raw['shot_id'])==meta['sample_n'] and raw['shot_id'].tolist()==meta['shot_ids']
        files.append(dict(path=str(path.relative_to(base)),sha256=sha(path)))
        digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        pairing_group,prior,prior_origin=local_group(code,meta,conf)
        if meta.get('pairing_reference')=='E1':
            equivalence=base/meta['pairing_reference_receipt']
            proof=json.loads(equivalence.read_text())
            assert proof.get('passed') is True and proof['code']==code
            assert proof['local_binary_sha256']==meta['core_binary_sha256']
            assert proof['e1_binary_sha256']==conf['core_binary_sha256']
            pairing_group='E1:'+code+':'+conf['core_binary_sha256']
        info=dict(code=code,gamma=g,source_cap=CAP,sample_seed=meta['seed'],decoder_seed=meta['decoder_seed'],
            profile=meta['profile'],source='E2_prefix_complete_target_outputs',selection='prefix',
            execution_binary_sha256=meta['core_binary_sha256'],pairing_group=pairing_group,
            priors_sha256=prior,prior_identity_source=prior_origin,
            cohort_sha256=meta['cohort_sha256'],source_seconds=meta.get('seconds'),
            raw_path=str(path.parent.relative_to(base)),raw_sha256=digest,raw_hash_kind='ordered_path_SHA256_list_including_metadata')
        arms[key]=finish_arm(info,raw)
    return arms,skipped

def load_references(base):
    inv=json.loads((base/'e1_snapshot/inventory.json').read_text());references={}
    for path in sorted((base/'local_references').glob('*/metadata.json')):
        meta=json.loads(path.read_text())
        if not meta.get('complete'):continue
        code=meta['code'];item=inv['codes'][code];conf=item['config'];data=path.parent/'bp.npz'
        assert meta['seed']==conf['sample_seed'] and meta['decoder_seed']==conf['decoder_seed']
        assert meta.get('target_cap',meta['cap'])==CAP
        if 'cohort_sha256' in meta:assert meta['cohort_sha256']==item['cohort_sha256']
        if 'circuit_sha256' in meta:assert meta['circuit_sha256']==conf['circuit_sha256']
        with np.load(data) as z:
            raw={k:z['target_'+k] for k in ['valid','iterations','final_abs_posterior','nonfinite']}
            raw['shot_id']=z['shot_id'];raw['nonfinite_known']=np.ones(len(z['shot_id']),bool)
        assert len(raw['shot_id'])==meta.get('n',meta.get('sample_n'))
        group,prior,prior_origin=local_group(code,meta,conf)
        assert prior!='unrecorded','Local BP reference requires an explicit prior identity'
        info=dict(code=code,gamma=0.,source_cap=CAP,sample_seed=meta['seed'],decoder_seed=meta['decoder_seed'],
            profile=meta.get('profile',conf['profile']),source='E2_local_BP_reference',selection='prefix',
            execution_binary_sha256=meta['core_binary_sha256'],pairing_group=group,priors_sha256=prior,prior_identity_source=prior_origin,
            cohort_sha256=item['cohort_sha256'],source_seconds=meta.get('seconds'),raw_path=str(data.relative_to(base)),
            raw_sha256=sha(data),raw_hash_kind='single_NPZ_SHA256')
        references[code]=finish_arm(info,raw)
    return references

def common(a,b):
    assert a['pairing_group']==b['pairing_group'],'Cross-execution pairing lacks explicit equivalence receipt'
    assert a['cohort_sha256']==b['cohort_sha256'] and a['sample_seed']==b['sample_seed'] and a['decoder_seed']==b['decoder_seed']
    n=min(a['n'],b['n'])
    assert np.array_equal(a['raw']['shot_id'][:n],b['raw']['shot_id'][:n])
    return n,{k:v[:n] for k,v in a['raw'].items()},{k:v[:n] for k,v in b['raw'].items()}

def converged(raw):return raw['valid']&(raw['iterations']<=CAP)

def speed_row(a):
    raw=a['raw'];it=raw['iterations'];valid=raw['valid'];nf=raw['nonfinite'];conv=converged(raw);t=it[conv]
    q=np.quantile(t,[.5,.9,.99],method='inverted_cdf') if len(t) else [None]*3
    finite_valid=valid&~nf&raw['nonfinite_known'];finite_conv=conv&finite_valid;ft=it[finite_conv]
    fq=np.quantile(ft,[.5,.9,.99],method='inverted_cdf') if len(ft) else [None]*3
    row={k:a[k] for k in ['code','n','source_cap','sample_seed','decoder_seed','profile','source_seconds','source','raw_path','raw_sha256','raw_hash_kind','selection','cohort_sha256','execution_binary_sha256','pairing_group','priors_sha256','prior_identity_source']}
    row.update(gamma='' if a['gamma'] is None else a['gamma'],method='tempo' if a['gamma'] is None else 'uniform',
        cap=CAP,n_converged=int(conv.sum()),n_nonconverged=int((~conv).sum()),iter_median=q[0],
        iter_mean=float(t.mean()) if len(t) else None,iter_p90=q[1],iter_p99=q[2],source_nonfinite_n=int(nf.sum()),
        converged_nonfinite_n=int((nf&conv).sum()),censored_source_nonfinite_n=int((nf&(it>CAP)).sum()),
        source_nonfinite_unknown_n=int((~raw['nonfinite_known']).sum()),finite_converged_n=int(finite_conv.sum()),
        finite_iter_median=fq[0],finite_iter_mean=float(ft.mean()) if len(ft) else None,
        finite_iter_p90=fq[1],finite_iter_p99=fq[2])
    for cap in [30,100,300,1000,3000]:
        row['convergence_fraction_'+str(cap)]=float((valid&(it<=cap)).mean())
        row['finite_convergence_fraction_'+str(cap)]=float((finite_valid&(it<=cap)).mean())
    return row

def nesting_row(bp,negative):
    n,b,r=common(bp,negative);bc=converged(b);nc=converged(r);fail=~nc[bc]
    row={k:negative[k] for k in ['code','gamma','source_cap','sample_seed','decoder_seed','profile','cohort_sha256']}
    row.update(n=n,cap=CAP,both_converged=int((bc&nc).sum()),bp_only_converged=int((bc&~nc).sum()),
        negative_only_converged=int((~bc&nc).sum()),neither_converged=int((~bc&~nc).sum()),
        predictor_n=int(bc.sum()),predictor_positive_n=int(fail.sum()),bp_converged_source_nonfinite_n=int((bc&b['nonfinite']).sum()),
        threshold_rule='score >= threshold predicts negative-memory nonconvergence',threshold_scope='same_sample_exploratory_Youden',
        source=bp['source']+' + '+negative['source'],bp_raw_sha256=bp['raw_sha256'],negative_raw_sha256=negative['raw_sha256'],
        bp_source_cap=bp['source_cap'],bp_source_n=bp['n'],negative_source_n=negative['n'],pair_selection='matched_common_prefix_shot_ids',
        negative_raw_hash_kind=negative['raw_hash_kind'],negative_source_nonfinite_unknown_n=int((~r['nonfinite_known']).sum()))
    for name,scores in [('bp_iter',b['iterations'][bc]),('bp_amp',b['final_abs_posterior'][bc])]:
        roc=roc_summary(scores,fail)
        for key in ['n','auc','threshold','youden','sensitivity','specificity']:row[name+'_'+key]=roc[key]
    assert sum(row[k] for k in ['both_converged','bp_only_converged','negative_only_converged','neither_converged'])==n
    return row

def paired_row(low,high):
    n,l,h=common(low,high);both=converged(l)&converged(h)
    finite=both&~l['nonfinite']&~h['nonfinite']&l['nonfinite_known']&h['nonfinite_known']
    delta=h['iterations'].astype(np.int64)-l['iterations'].astype(np.int64);d=delta[both];fd=delta[finite]
    row={k:low[k] for k in ['code','sample_seed','decoder_seed','profile','cohort_sha256']}
    row.update(gamma_low=low['gamma'],gamma_high=high['gamma'],n=n,cap=CAP,source_cap=max(low['source_cap'],high['source_cap']),
        common_converged_n=len(d),faster_n=int((d<0).sum()),equal_n=int((d==0).sum()),slower_n=int((d>0).sum()),
        delta_median=float(np.median(d)) if len(d) else None,delta_mean=float(d.mean()) if len(d) else None,
        finite_common_n=len(fd),finite_faster_n=int((fd<0).sum()),finite_equal_n=int((fd==0).sum()),finite_slower_n=int((fd>0).sum()),
        finite_delta_median=float(np.median(fd)) if len(fd) else None,finite_delta_mean=float(fd.mean()) if len(fd) else None,
        low_raw_sha256=low['raw_sha256'],high_raw_sha256=high['raw_sha256'],
        pair_grid='adjacent_requested_gamma_grid_available_pair',source=low['source']+' + '+high['source'],
        low_source_cap=low['source_cap'],high_source_cap=high['source_cap'],low_source_n=low['n'],high_source_n=high['n'],
        low_raw_hash_kind=low['raw_hash_kind'],high_raw_hash_kind=high['raw_hash_kind'],pair_selection='matched_common_prefix_shot_ids')
    row.update(pair_status='measured',blocked_reason='')
    assert row['faster_n']+row['equal_n']+row['slower_n']==row['common_converged_n']
    return row

def blocked_pair_row(low,high):
    row={k:low[k] for k in ['code','sample_seed','decoder_seed','profile','cohort_sha256']}
    row.update(gamma_low=low['gamma'],gamma_high=high['gamma'],n=min(low['n'],high['n']),cap=CAP,
        source_cap=max(low['source_cap'],high['source_cap']),low_source_cap=low['source_cap'],high_source_cap=high['source_cap'],
        low_source_n=low['n'],high_source_n=high['n'],low_raw_sha256=low['raw_sha256'],high_raw_sha256=high['raw_sha256'],
        low_raw_hash_kind=low['raw_hash_kind'],high_raw_hash_kind=high['raw_hash_kind'],
        pair_grid='adjacent_requested_gamma_grid_available_pair',source=low['source']+' + '+high['source'],
        pair_selection='not_paired',pair_status='blocked_cross_execution',
        blocked_reason='Different native execution or prior identity; no approved equivalence or matching local reference.')
    return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--require-complete',action='store_true');args=parser.parse_args();base=args.base.resolve()
    arms,skipped=load_arms(base);references=load_references(base)
    missing=[(code,g) for code in CODES for g in [None]+GAMMAS if (code,g) not in arms]
    if args.require_complete:assert not missing,f'Incomplete grid: {missing}'
    speed=[speed_row(arms[(code,g)]) for code in CODES for g in [None]+GAMMAS if (code,g) in arms]
    blocked_nesting=[];blocked_pairs=[];nesting=[];paired=[]
    for code in CODES:
        for g in GAMMAS:
            if g<0 and (code,g) in arms:
                bp,negative=arms[(code,0)],arms[(code,g)]
                if bp['pairing_group']!=negative['pairing_group'] and code in references:bp=references[code]
                if bp['pairing_group']!=negative['pairing_group']:blocked_nesting.append((code,g));continue
                nesting.append(nesting_row(bp,negative))
        for lo,hi in zip(GAMMAS,GAMMAS[1:]):
            if (code,lo) in arms and (code,hi) in arms:
                low,high=arms[(code,lo)],arms[(code,hi)]
                if low['pairing_group']!=high['pairing_group'] and code in references:
                    if lo==0:low=references[code]
                    elif hi==0:high=references[code]
                if low['pairing_group']!=high['pairing_group']:
                    blocked_pairs.append((code,lo,hi));paired.append(blocked_pair_row(low,high));continue
                paired.append(paired_row(low,high))
    complete=not missing and not blocked_nesting
    if args.require_complete:assert complete,f'Nesting blocked without matching local BP: {blocked_nesting}'
    if complete:assert len(speed)==120 and len(nesting)==54 and len(paired)==108
    out=base/'results';sdefs=definitions(out/'speed_e1.csv');ndefs=definitions(out/'nesting_e1.csv');pdefs=definitions(out/'paired_speed_e1.csv')
    digest='E1 single raw NPZ SHA-256; E2 SHA-256 of compact sorted-key JSON ordered [{path,sha256}] list of sorted trace blocks followed by metadata.json; all paths relative to study root.'
    sdefs.update(raw_path='Raw NPZ or trace directory path relative to research/loop_gain_population.',raw_sha256=digest,
        raw_hash_kind='single_NPZ_SHA256 or ordered_path_SHA256_list_including_metadata.',selection='full_E1_cohort or unselected E2 prefix.',
        cohort_sha256='SHA-256 of parent E1 common syndrome bank.',source_nonfinite_unknown_n='Shots lacking a complete target nonfinite flag after trace stopping; source_nonfinite_n then gives only observed flags.',
        execution_binary_sha256='Exact native binary hash; local and E1 outputs are separate executions unless a successful explicit equivalence receipt is recorded.',
        pairing_group='Execution-equivalence group; cross-group shot pairing is blocked, even when syndrome IDs match.',
        priors_sha256='SHA-256 of little-endian float64 prior probability bytes.',
        prior_identity_source='Provenance of prior hash: direct metadata, E1 exact inputs, or frozen transfer inputs.',
        source='E1_saved_arrays or E2_prefix_complete_target_outputs; stratified diagnostic samples excluded.',
        source_seconds='Saved shared-server E1 chunk seconds or local E2 trace plus endpoint seconds; resource accounting only.')
    sdefs.update(finite_converged_n='Syndrome-valid shots by analysis cap whose complete source/target nonfinite flag is known false; logical class unrestricted.',
        finite_iter_median='Median iterations among finite_converged_n, empirical inverse-CDF.',
        finite_iter_mean='Arithmetic mean iterations among finite_converged_n.',
        finite_iter_p90='90th percentile iterations among finite_converged_n, empirical inverse-CDF.',
        finite_iter_p99='99th percentile iterations among finite_converged_n, empirical inverse-CDF.')
    for cap in [30,100,300,1000,3000]:
        sdefs['finite_convergence_fraction_'+str(cap)]=f'Fraction of all n shots with syndrome-valid return by {cap} and known-false complete source/target nonfinite flag; excludes nonfinite or unknown flags. A source flag on a valid return precedes its stopping time; flags on later source returns do not diagnose behavior before this cap.'
    ndefs.update(cohort_sha256='SHA-256 of shared E1 syndrome bank.',bp_source_cap='Original BP source cap.',bp_source_n='Full available BP population before prefix matching.',
        negative_source_n='Full available negative-gamma population before matching.',pair_selection='Pairing on identical global IDs in common prefix, length min of source Ns.',
        negative_raw_hash_kind='Hash interpretation for negative_raw_sha256.',negative_raw_sha256=digest,
        negative_source_nonfinite_unknown_n='Matched negative-memory shots lacking a complete target nonfinite flag.')
    pdefs.update(source_cap='Maximum of low_source_cap and high_source_cap; both are analyzed at cap.',
        low_source_cap='Original lower-gamma cap.',high_source_cap='Original higher-gamma cap.',
        low_source_n='Available lower-gamma sample before prefix matching.',high_source_n='Available higher-gamma sample before prefix matching.',
        low_raw_hash_kind='Hash interpretation for low_raw_sha256.',high_raw_hash_kind='Hash interpretation for high_raw_sha256.',
        low_raw_sha256=digest,high_raw_sha256=digest,pair_selection='Same global shot IDs within common prefix of both inputs.',
        pair_grid='Consecutive values of requested 19-gamma grid; pair emitted only if both arms complete.',
        pair_status='measured or blocked_cross_execution; only measured rows contain paired speed statistics.',
        blocked_reason='Why statistics are unavailable; blank for measured pairs.',
        finite_common_n='Both-arm converged shots with known complete nonfinite flags equal false in both arms.')
    emit(out/'speed.csv',speed,sdefs,not missing);emit(out/'nesting.csv',nesting,ndefs,complete);emit(out/'paired_speed.csv',paired,pdefs,len(paired)==108 and not blocked_pairs)
    print(json.dumps(dict(complete=complete,speed_rows=len(speed),nesting_rows=len(nesting),paired_rows=len(paired),
        paired_measured_rows=len(paired)-len(blocked_pairs),paired_requested_grid_complete=len(paired)==108 and not blocked_pairs,
        local_BP_references={code:r['n'] for code,r in references.items()},
        e1_arms=sum(a['source']=='E1_saved_arrays' for a in arms.values()),e2_prefix_arms=sum(a['source'].startswith('E2_') for a in arms.values()),
        skipped_incomplete_or_selected=len(skipped),missing=missing,blocked_cross_execution_nesting=blocked_nesting,
        blocked_cross_execution_pairs=blocked_pairs,decoder_calls=0)))

if __name__=='__main__':main()
