"""Audit saved returns, produce figure tables and paired statistics; no decoding."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n;m=(p+z*z/(2*n))/den;d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,m-d),min(1.,m+d)]
def quantile(a,q):
    x=float(np.quantile(a,q,method='inverted_cdf'));return x if np.isfinite(x) else 'inf' if np.isposinf(x) else 'nan'
def exact_log10_mcnemar(a,b):
    # The two-sided p is min(1, 2*sum_{j=0}^k C(n,j)/2^n).
    # Keep the binomial tail as an integer so tiny probabilities do not vanish.
    n=a+b;k=min(a,b);term=tail=1
    for j in range(1,k+1):
        term=term*(n-j+1)//j;tail+=term
    return min(0.,math.log10(2*tail)-n*math.log10(2.))
def paired(f,t,seed):
    n=len(f);counts=np.array([(f&t).sum(),(f&~t).sum(),(~f&t).sum(),(~f&~t).sum()],dtype=int)
    a,b=int(counts[1]),int(counts[2]);r={'shots':n,'arm_only_failure':a,'tempo_only_failure':b,'both_failure':int(counts[0]),'both_success':int(counts[3]),'difference':float(f.mean()-t.mean()),'ratio':float(f.sum()/t.sum()) if t.sum() else None,'ratio_reportable':bool(f.sum()>=20 and t.sum()>=20)}
    r['log10_p_exact']=exact_log10_mcnemar(a,b)
    r['p_exact']=10.**r['log10_p_exact']
    r['p_exact_underflow']=r['p_exact']==0.
    boot=np.random.default_rng(seed).multinomial(n,counts/n,size=20000);fa=boot[:,0]+boot[:,1];ft=boot[:,0]+boot[:,2]
    r['difference_paired_bootstrap95']=np.quantile((fa-ft)/n,[.025,.975]).tolist()
    r['ratio_paired_bootstrap95']=np.quantile(fa[ft>0]/ft[ft>0],[.025,.975]).tolist() if np.any(ft>0) else None
    r['zero_denominator_bootstrap_replicates']=int((ft==0).sum());r['bootstrap_seed']=seed
    return r
def holm(rows,family_size):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['log10_p_exact']);prev_log=-math.inf
    for j,i in enumerate(order):
        rows[i]['holm_family_size']=family_size
        prev_log=max(prev_log,min(0.,rows[i]['log10_p_exact']+math.log10(family_size-j)))
        rows[i]['log10_p_holm']=prev_log
        rows[i]['p_holm']=10.**prev_log
        rows[i]['p_holm_underflow']=rows[i]['p_holm']==0.
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    out=root/'analysis';out.mkdir(exist_ok=True);flat=[];groups={};pairs=[];audit=[]
    plan=json.loads((root/'plan.json').read_text())
    for folder in sorted((root/'results').iterdir()):
        if not folder.is_dir() or not (folder/'config.json').exists():continue
        cfg=json.loads((folder/'config.json').read_text());rawdir=root/'raw'/folder.name;rows=[];masks={}
        for p in sorted(folder.glob('*.json')):
            if p.name in ['config.json','results.json']:continue
            r=json.loads(p.read_text());name=r['arm'];rawpath=rawdir/(name+'.npz')
            assert r['raw_sha256']==sha(rawpath);assert r['cohort_sha256']==cfg['cohort_sha256']
            with np.load(rawpath) as z:x={k:z[k] for k in z.files}
            n=cfg['shots'];assert all(len(v)==n for v in x.values());v=x['valid'].astype(bool);w=x['wrong'].astype(bool);nf=x['nonfinite'].astype(bool)
            masks[name]=~v|w
            assert int((~v|w).sum())==r['failures'];assert int((v&w).sum())==r['wrong_class'];assert int((~v).sum())==r['not_converged'];assert int(nf.sum())==r['nonfinite']
            run=x['final_abs_posterior']>1e12;assert int(run.sum())==r['runaway']
            strict=(x['max_abs_posterior']<=1e12)&~nf&~v
            extra={'final_below_threshold_not_converged':~run&~v,'strict_bounded_not_converged':strict,'nonfinite_success':nf&v&~w,'strict_failure_including_nonfinite':~v|w|nf,
                   'failures_with_runaway':(~v|w)&run,'wrong_class_with_runaway':v&w&run,'strict_bounded_wrong_class':v&w&~nf&(x['max_abs_posterior']<=1e12)}
            for k,b in extra.items():r[k]=int(b.sum());r[k+'_wilson95']=wilson(r[k],n)
            r.pop('bounded_not_converged',None);r.pop('bounded_not_converged_wilson95',None)
            r.update(code=cfg['code'],physical_p=plan['points'][cfg['code']]['p'],profile=cfg['profile'],experiment=cfg['experiment'],sample_seed=cfg['sample_seed'],cohort_sha256=cfg['cohort_sha256'],mean_iterations=float(x['iterations'].mean()),p99_iterations=quantile(x['iterations'],.99))
            row={k:r[k] for k in ['code','physical_p','profile','experiment','arm','shots','cap','not_converged','wrong_class','failures','runaway','nonfinite','runaway_not_converged','runaway_converged','final_below_threshold_not_converged','strict_bounded_not_converged','nonfinite_success','strict_failure_including_nonfinite','mean_iterations','p99_iterations','sample_seed','cohort_sha256','raw_sha256']}
            for k in ['failures','not_converged','wrong_class','runaway','nonfinite']:
                row[k+'_rate']=r[k]/n;row[k+'_wilson_low'],row[k+'_wilson_high']=wilson(r[k],n)
            for label,k,summary in [('peak','max_abs_posterior','max_abs_quantiles'),('final','final_abs_posterior','final_abs_quantiles')]:
                for q in [.5,.9,.95,.99,1.]:
                    value=quantile(x[k],q)
                    key='max' if q==1. else f'q{int(q*100):02d}'
                    assert r[summary][key]==value,(folder.name,name,summary,key,'saved/raw quantile mismatch')
                    row[f'{label}_amplitude_q{int(q*100):02d}']=value
            row.update(gamma=r['params']['init_gamma_min'] if r['params']['init_gamma_min']==r['params']['init_gamma_max'] else '',init_gamma_min=r['params']['init_gamma_min'],init_gamma_max=r['params']['init_gamma_max'])
            for k in ['failures_with_runaway','wrong_class_with_runaway','strict_bounded_wrong_class']:row[k]=r[k]
            flat.append(row);rows.append(r)
            audit.append(dict(group=folder.name,arm=name,shots=n,raw_sha256=r['raw_sha256'],counts_verified=True,amplitude_quantiles_verified=True))
        pr=[]
        if 'tempo' in masks:
            for i,r in enumerate(rows):
                if r['arm']=='tempo':continue
                z=paired(masks[r['arm']],masks['tempo'],20261118+i);z.update(code=cfg['code'],experiment=cfg['experiment'],arm=r['arm'],reference='tempo');pr.append(z)
            holm(pr,{'uniform':16,'ablation':7,'map':42,'map_confirm':3,'sign':6}[cfg['experiment']]);pairs.extend(pr)
        curve=[r for r in rows if r['arm'].startswith('gamma_')]
        descriptor={}
        if curve:
            curve.sort(key=lambda r:r['params']['init_gamma_min']);best=min(curve,key=lambda r:(r['failures'],r['params']['init_gamma_min']))
            descriptor={'best_observed_arm':best['arm'],'best_observed_gamma':best['params']['init_gamma_min'],'best_observed_failures':best['failures'],'uniform_values_completed':len(curve),'selection_is_descriptive':True,
                        'adjacent_directions':[{'left':x['params']['init_gamma_min'],'right':y['params']['init_gamma_min'],'failure_difference':y['failures']-x['failures']} for x,y in zip(curve,curve[1:])]}
        resultpath=folder/'results.json';complete=resultpath.exists() and json.loads(resultpath.read_text()).get('complete',False)
        groups[folder.name]={'config':cfg,'complete':complete,'rows':rows,'paired':pr,'curve':descriptor}
    dump(out/'population.json',groups);dump(out/'saved_return_audit.json',{'passed':True,'decoder_calls':0,'new_samples':0,'arms':audit});dump(out/'paired.json',pairs)
    if flat:
        with (out/'population.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    if pairs:
        keys=['code','experiment','arm','reference','shots','arm_only_failure','tempo_only_failure','both_failure','both_success','p_exact','p_holm','log10_p_exact','log10_p_holm','p_exact_underflow','p_holm_underflow','holm_family_size','difference','ratio','ratio_reportable']
        with (out/'paired.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(pairs)
    print(json.dumps({'groups':len(groups),'completed_arms':len(flat),'audit_passed':True}))
if __name__=='__main__':main()
