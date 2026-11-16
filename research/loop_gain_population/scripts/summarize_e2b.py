#!/usr/bin/env python3
"""Compact saved-data summary for the final E2b message; no decoder calls."""
from __future__ import annotations
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CODES=['bb144','bb72','lp20','kasai','mitten540','coset128']
BELOW=[-.01,-.02,-.03,-.05,-.075,-.1]

def read(name):
    with (ROOT/'results'/name).open() as f:
        return list(csv.DictReader(x for x in f if not x.startswith('#')))
def one(rows,**kw):
    hits=[r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
    return hits[0] if hits else None
def f(v):
    return None if v in ('',None) else float(v)

def main():
    br=read('growth_branch.csv'); ca=read('candidate_assignment.csv'); cl=read('unexplained_clusters.csv')
    bl=read('below_zero_growth.csv'); bf=read('b_fit.csv'); ce=read('ceilings.csv')
    sp=read('speed.csv'); gr=read('growth_rates.csv'); ms=read('median_speed.csv'); ne=read('nesting.csv')
    out={'branch':{},'below':{},'b_fit':{},'speed':{},'clusters':cl,'median_speed_increases':{}}
    for code in CODES:
        cb={}
        for g in (0.,.1,.4):
            r=one(br,code=code,gamma=g,metric='max')
            if r: cb[str(g)]={k:r[k] for k in ('n_target_nonconverged','n_rate_available','n_growing','fraction_growing','growing_median','growing_iqr')}
        out['branch'][code]=cb
        ba={}
        for g in (0.,.1):
            temporal=sum(int(x['n_assigned']) for x in ca if x['code']==code and float(x['gamma'])==g and x['metric']=='max' and x['candidate'].startswith('channel_b'))
            a=one(ca,code=code,gamma=g,metric='max',candidate='channel_a_tied_minimum')
            ba[str(g)]={'n_growing':one(br,code=code,gamma=g,metric='max')['n_growing'],'temporal':temporal,
                        'channel_a':int(a['n_assigned']) if a else 0}
        out['branch'][code]['candidate']=ba
        ob={}
        for g in BELOW:
            r=one(bl,code=code,gamma=g,metric='max')
            if r: ob[str(g)]={'n':r['n_rate_available'],'growing':r['n_growing'],'fraction':r['fraction_growing']}
        out['below'][code]=ob
        r=one(bf,code=code,metric='max',fit_population='all_nonconverged')
        if r: out['b_fit'][code]={k:r[k] for k in ('b','b_ci_low','b_ci_high','model_misfit_flag','n_shots')}
        c=one(ce,code=code,gamma=-.1,metric='max')
        if c: out['speed'][code]={'ceiling_median_-0.1':c['median'],'stationary':c['fraction_stationary'],'periodic':c['fraction_periodic'],'drifting':c['fraction_drifting'],'bounded_irregular':c['fraction_bounded_irregular']}
        for g,label in [('0.0','BP'),('0.1','gamma0.1'),('','TEMPO')]:
            r=one(sp,code=code,gamma=g)
            if r: out['speed'][code][label]={'n':r['n'],'conv':r['n_converged'],'median':r['iter_median'],'mean':r['iter_mean'],'p90':r['iter_p90'],'p99':r['iter_p99']}
        out['median_speed_increases'][code]={
            'finite':sum(1 for r in ms if r['code']==code and r['finite_only']=='1' and r['median_increased']=='1'),
            'original':sum(1 for r in ms if r['code']==code and r['finite_only']=='0' and r['median_increased']=='1'),
            'finite_common':sum(1 for r in ms if r['code']==code and r['finite_only']=='1' and r['both_median_increased']=='1')}
    # Old E2 curve conclusions.
    out['growth_rates_positive']={}
    for code in CODES:
        rows=[r for r in gr if r['code']==code and r['metric']=='max' and float(r['gamma'])>=0]
        out['growth_rates_positive'][code]={'points':len(rows),
            'off_curve_gt10pct':sum(r['off_curve_flag']=='1' for r in rows),
            'bimodal':sum(r['bimodal_heuristic']=='1' for r in rows),
            'median_fraction_growing':sum(float(r['fraction_growing']) for r in rows)/len(rows) if rows else None}
    out['nesting_rows']=len(ne)
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
