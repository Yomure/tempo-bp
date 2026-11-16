"""Paired speed changes among shots converged in both adjacent completed E1 arms."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
SNAP=BASE/'e1_snapshot'
CAP=3000

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    inv=json.loads((SNAP/'inventory.json').read_text());rows=[];examples=[]
    for code,item in inv['codes'].items():
        conf=item['config'];arms=sorted((float(name[6:]),name,entry) for name,entry in item['complete_arms'].items() if name.startswith('gamma_'))
        for (lo,lname,le),(hi,hname,he) in zip(arms,arms[1:]):
            assert sha(SNAP/le['raw'])==le['sha256'] and sha(SNAP/he['raw'])==he['sha256']
            with np.load(SNAP/le['raw']) as z:l={k:z[k] for k in z.files}
            with np.load(SNAP/he['raw']) as z:h={k:z[k] for k in z.files}
            common=l['valid'].astype(bool)&h['valid'].astype(bool)&(l['iterations']<=CAP)&(h['iterations']<=CAP)
            finite=common&~l['nonfinite'].astype(bool)&~h['nonfinite'].astype(bool)
            delta=h['iterations'].astype(np.int64)-l['iterations'].astype(np.int64)
            d=delta[common];fd=delta[finite]
            row=dict(code=code,gamma_low=lo,gamma_high=hi,n=conf['shots'],cap=CAP,
                     source_cap=conf['cap'],sample_seed=conf['sample_seed'],decoder_seed=conf['decoder_seed'],profile=conf['profile'],
                     common_converged_n=len(d),faster_n=int((d<0).sum()),equal_n=int((d==0).sum()),slower_n=int((d>0).sum()),
                     delta_median=float(np.median(d)) if len(d) else None,delta_mean=float(d.mean()) if len(d) else None,
                     finite_common_n=len(fd),finite_faster_n=int((fd<0).sum()),finite_equal_n=int((fd==0).sum()),finite_slower_n=int((fd>0).sum()),
                     finite_delta_median=float(np.median(fd)) if len(fd) else None,finite_delta_mean=float(fd.mean()) if len(fd) else None,
                     cohort_sha256=item['cohort_sha256'],low_raw_sha256=le['sha256'],high_raw_sha256=he['sha256'],
                     pair_grid='adjacent_completed_E1_uniform_arms',source='E1_saved_arrays')
            assert row['faster_n']+row['equal_n']+row['slower_n']==row['common_converged_n']
            rows.append(row)
            # All examples have finite histories according to both E1 flags.
            candidates=np.flatnonzero(finite&(delta>0))
            if len(candidates):
                for shot in [int(candidates[0]),int(candidates[np.argmax(delta[candidates])])]:
                    examples.append(dict(code=code,shot_id_zero_based=shot,gamma_low=lo,gamma_high=hi,
                        iterations_low=int(l['iterations'][shot]),iterations_high=int(h['iterations'][shot]),
                        delta=int(delta[shot]),low_final_abs_posterior=float(l['final_abs_posterior'][shot]),
                        high_final_abs_posterior=float(h['final_abs_posterior'][shot]),
                        low_nonfinite=bool(l['nonfinite'][shot]),high_nonfinite=bool(h['nonfinite'][shot]),
                        low_wrong_class=bool(l['wrong'][shot]),high_wrong_class=bool(h['wrong'][shot]),
                        cap=CAP,sample_seed=conf['sample_seed'],decoder_seed=conf['decoder_seed'],
                        cohort_sha256=item['cohort_sha256'],low_raw_sha256=le['sha256'],high_raw_sha256=he['sha256']))
    defs=dict(code='E1 code key; bb144 is gross [[144,12,12]].',
              gamma_low='Lower uniform gamma in this pair.',gamma_high='Higher uniform gamma in this pair.',
              n='Number of common sampled X-memory syndromes in source cohort.',cap='Analysis cap, 3000 iterations.',
              source_cap='Original E1 run cap.',sample_seed='Stim sampling seed.',decoder_seed='Decoder seed; global shot index preserved.',
              profile='Published base profile with controller disabled.',
              common_converged_n='Shots syndrome-valid in both arms at or before analysis cap, including wrong logical class.',
              faster_n='Common shots with high-gamma iterations smaller than low-gamma iterations.',
              equal_n='Common shots with identical iteration counts.',slower_n='Common shots with high-gamma iterations larger than low-gamma iterations.',
              delta_median='Median of high minus low iteration counts among common shots, arithmetic midpoint for even N.',
              delta_mean='Mean of high minus low iteration counts among common shots.',
              finite_common_n='Common shots after excluding either-arm source nonfinite flags.',
              finite_faster_n='Finite common shots with negative iteration delta.',finite_equal_n='Finite common shots with zero delta.',
              finite_slower_n='Finite common shots with positive delta; finite per-shot counterexamples to monotonic speed.',
              finite_delta_median='Median iteration delta among finite common shots.',finite_delta_mean='Mean iteration delta among finite common shots.',
              cohort_sha256='SHA-256 of shared syndrome cohort NPZ.',low_raw_sha256='SHA-256 of lower-gamma raw returns.',
              high_raw_sha256='SHA-256 of higher-gamma raw returns.',
              pair_grid='Adjacency is within completed E1 uniform arms and may skip requested E2 gamma values.',source='Observation origin; no new decoder calls.')
    dest=BASE/'results/paired_speed_e1.csv'
    with dest.open('w',newline='') as f:
        f.write('# Mechanism diagnostic; high gamma minus low gamma; blank summaries mean no common converged shots.\n')
        for name,desc in defs.items():f.write(f'# {name}: {desc}\n')
        w=csv.DictWriter(f,fieldnames=list(defs));w.writeheader();w.writerows(rows)
    report=dict(passed=True,decoder_calls=0,sampling_calls=0,pairs=len(rows),
                pairs_with_finite_slower_shots=sum(r['finite_slower_n']>0 for r in rows),
                table_sha256=sha(dest),examples=examples,
                note='Selected examples are descriptive witnesses, not independent statistical tests. Iteration deltas condition on both arms converging; they do not characterize all shots.')
    (BASE/'validation/paired_speed.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['passed','pairs','pairs_with_finite_slower_shots','decoder_calls']}))
    for e in examples:
        if e['code'] in ['bb144','coset128'] and e['gamma_low']==0 and not e['low_wrong_class'] and not e['high_wrong_class']:print(json.dumps(e))

if __name__=='__main__':main()
