"""Compare conditional convergence medians on common saved cohorts/executions.

No native calls. Each comparison uses the same shot prefix for both arms;
adjacent means adjacent *available within one execution*, explicitly recorded.
This tests population medians, distinct from per-shot monotonicity.
"""
import csv
import json
from collections import defaultdict
import numpy as np
from merge_speed import BASE, load_arms, load_references, common, converged

DEFS = {
    'code': 'code identifier', 'execution': 'exact pairing group including native binary and priors',
    'gamma_low': 'lower gamma', 'gamma_high': 'next available higher gamma in same execution',
    'n': 'common prefix shot count', 'cap': 'analysis iteration cap',
    'sample_seed': 'Stim syndrome seed', 'decoder_seed': 'decoder initialization seed',
    'finite_only': '1 excludes nonfinite or unknown numerical status; 0 preserves original outcome',
    'low_n_converged': 'lower-gamma converged count in common prefix',
    'high_n_converged': 'higher-gamma converged count in common prefix',
    'low_median': 'inverse empirical CDF median iterations conditional on lower-gamma convergence',
    'high_median': 'inverse empirical CDF median iterations conditional on higher-gamma convergence',
    'median_increased': '1 if higher-gamma conditional median exceeds lower; blank if undefined',
    'both_converged_n': 'common converged shot count',
    'both_low_median': 'lower-gamma median on intersection of converged shots',
    'both_high_median': 'higher-gamma median on intersection of converged shots',
    'both_median_increased': '1 if median increases on intersection; blank if undefined',
    'low_source': 'saved data source of lower gamma', 'high_source': 'saved data source of higher gamma',
    'low_raw_sha256': 'source hash as defined by merge_speed.py',
    'high_raw_sha256': 'source hash as defined by merge_speed.py',
}


def med(x):
    return int(np.quantile(x, .5, method='inverted_cdf')) if len(x) else None


def run():
    arms, _ = load_arms(BASE)
    refs = load_references(BASE)
    groups = defaultdict(dict)
    for a in list(arms.values()) + list(refs.values()):
        if a['gamma'] is not None:
            groups[(a['code'], a['pairing_group'])][a['gamma']] = a
    rows = []
    for (code, group), aa in sorted(groups.items()):
        ordered = sorted(aa)
        for gl, gh in zip(ordered, ordered[1:]):
            low, high = aa[gl], aa[gh]
            n, l, h = common(low, high)
            for finite in [0, 1]:
                lc, hc = converged(l), converged(h)
                if finite:
                    lc &= ~l['nonfinite'] & l['nonfinite_known']
                    hc &= ~h['nonfinite'] & h['nonfinite_known']
                both = lc & hc
                lm, hm = med(l['iterations'][lc]), med(h['iterations'][hc])
                blm, bhm = med(l['iterations'][both]), med(h['iterations'][both])
                rows.append(dict(code=code, execution=group, gamma_low=gl, gamma_high=gh,
                    n=n, cap=3000, sample_seed=20261113, decoder_seed=0, finite_only=finite,
                    low_n_converged=int(lc.sum()), high_n_converged=int(hc.sum()),
                    low_median=lm, high_median=hm,
                    median_increased=None if lm is None or hm is None else int(hm > lm),
                    both_converged_n=int(both.sum()), both_low_median=blm, both_high_median=bhm,
                    both_median_increased=None if blm is None or bhm is None else int(bhm > blm),
                    low_source=low['source'], high_source=high['source'],
                    low_raw_sha256=low['raw_sha256'], high_raw_sha256=high['raw_sha256']))
    path = BASE / 'results/median_speed.csv'
    with path.open('w') as f:
        for key, val in DEFS.items():
            f.write(f'# {key}: {val}\n')
        w = csv.DictWriter(f, fieldnames=list(DEFS)); w.writeheader(); w.writerows(rows)
    result = dict(rows=len(rows), native_calls=0, sampling_calls=0,
        finite_increases=[r for r in rows if r['finite_only'] and r['median_increased']],
        original_increases=[r for r in rows if not r['finite_only'] and r['median_increased']],
        finite_common_converged_increases=[r for r in rows if r['finite_only'] and r['both_median_increased']])
    (BASE/'validation/e2b_median_speed.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
