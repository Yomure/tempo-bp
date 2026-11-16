#!/usr/bin/env python3
"""Extract saved mechanism diagnostics for Fig. 2c,d; never run a decoder."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'manuscript/figures/data'
ARMS = ['tempo', 'no_residual_gate', 'nonnegative', 'bp', 'static', 'blind_decay', 'always_upper', 'always_lower']

def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def wilson(k,n):
    z=norm.ppf(.975); p=k/n; den=1+z*z/n
    centre=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0., centre-half), min(1., centre+half)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src=ROOT/'research/mechanism/out/ablation_bb144_tempo.npz'
    a=np.load(src)
    events=a['ctrl_events']; delta=a['ctrl_dgamma']
    # Resample shots, retaining within-shot dependence and unequal action counts.
    rng=np.random.default_rng(20261113)
    boots=np.empty((2000,2,3))
    for j in range(0,2000,40):
        ix=rng.integers(0,len(events),(40,len(events)))
        for s,v in enumerate([events,delta]):
            sums=v[ix].sum(axis=1)
            boots[j:j+40,s,:]=sums/sums.sum(axis=1,keepdims=True)
    crows=[]
    for s,(metric,v) in enumerate([('actions',events),('absolute_change',delta)]):
        total=v.sum(axis=0); p=total/total.sum()
        for k,cl in enumerate(['lower','upper','inside']):
            lo,hi=np.quantile(boots[:,s,k],[.025,.975])
            crows.append(dict(metric=metric,category=cl,total=float(total[k]),share=float(p[k]),ci_low=float(lo),ci_high=float(hi),shots=len(events),bootstrap_replicates=2000))
        rare=boots[:,s,1:].sum(axis=1); lo,hi=np.quantile(rare,[.025,.975])
        crows.append(dict(metric=metric,category='upper_or_inside',total=float(total[1:].sum()),share=float(p[1:].sum()),ci_low=float(lo),ci_high=float(hi),shots=len(events),bootstrap_replicates=2000))
    write_csv('fig2_control_shares.csv',crows)
    paths=[src]
    drows=[]
    for arm in ARMS:
        p=ROOT/f'research/mechanism/out/ablation_bb144_{arm}.npz'; paths.append(p)
        a=np.load(p); fail=(~a['valid']) | a['wrong']; k=int(fail.sum()); n=len(fail)
        lo,hi=wilson(k,n)
        drows.append(dict(code='gross',arm=arm,shots=n,failures=k,rate=k/n,ci_low=lo,ci_high=hi,failures_per_10000=10000*k/n,ci_per_10000_low=10000*lo,ci_per_10000_high=10000*hi,cap=10000,physical_p=.004,source=str(p.relative_to(ROOT))))
    pop=ROOT/'research/mechanism_population/results/server_snapshot/analysis/population.csv'; paths.append(pop)
    rows=list(csv.DictReader(pop.open()))
    for code in ['bb72','coset128']:
        found=[r for r in rows if r['code']==code and r['experiment']=='ablation' and r['arm'] in ARMS]
        if len(found)!=8:
            raise RuntimeError((code,len(found),sorted(set(r['code'] for r in rows))))
        for r in found:
            n=int(r['shots']); k=int(r['failures']); lo,hi=wilson(k,n)
            drows.append(dict(code=code,arm=r['arm'],shots=n,failures=k,rate=k/n,ci_low=lo,ci_high=hi,failures_per_10000=10000*k/n,ci_per_10000_low=10000*lo,ci_per_10000_high=10000*hi,cap=int(r['cap']),physical_p=float(r['physical_p']),source=str(pop.relative_to(ROOT))))
    write_csv('fig2_ablation.csv',drows)
    manifest=dict(sources=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in dict.fromkeys(paths)],events_unit='All non-guarded control updates; raw target category; absolute gamma change after blended update',intervals_c='Percentile 95% bootstrap, 2000 resamples of 10000 shots, seed 20261113; actions within a shot are not independent',intervals_d='Two-sided Wilson 95% binomial intervals',caveats=['BB72 no_residual_gate vs TEMPO exact paired Holm p=0.6278, not significant.', 'BB72 nonnegative also changes the initialization lower bound, as documented in E1.', 'Coset cap=3000, gross and BB72 cap=10000. These are within-code mechanism interventions, not matched-cost cross-code rankings.'])
    (OUT/'fig2_population_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Fig2c,d extracted:',len(crows),'control rows;',len(drows),'ablation rows')

if __name__=='__main__': main()
