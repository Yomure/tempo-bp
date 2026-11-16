# Paper data

This directory contains the numerical tables used by the manuscript and the scientific configuration fields required to interpret them. The data API preserves the sampled cohorts, decoder labels, failure counts, timing scopes and statistical comparison families.

| Folder | Code | Experiment |
|---|---|---|
| `bb/` | BB72 [[72,12,6]] (6 rounds) and BB144 [[144,12,12]] (12 rounds) | Single-path and ensemble benchmarks, with the Relay-BP-1 supplement |
| `coset128/` | Coset-128 [[128,16,12]] (12 rounds) | Three noise rates with 10,000 shots each |
| `lp20/` | LP20 [[1122,148,<=20]] (20 rounds) | Three noise rates with 2,000 shots each |
| `kasai/` | Kasai-96 [[1152,580,<=12]] (12 rounds) | Three noise rates with 2,000 shots each |
| `mitten/` | Mitten-540 [[540,108,18]] (18 rounds) | Three noise rates with 2,000 shots each |

## Reading the tables

`accuracy.csv` and `accuracy-rates.csv` contain the failure rates and counts. `summary.csv` and `summary.json` retain per-arm and per-seed results. Files with `paired` in their names contain the discordant-pair counts and exact McNemar tests. `convergence` files contain saved iteration-budget summaries. `timing` files identify isolated single-worker measurements. The `provenance/` files provide selected scientific configuration and code metadata for the loaders.

The original method keys are retained. `SGAM` denotes TEMPO-BP, `SGAM-off` denotes TEMPO-static, `SGAM-ensemble` and `M15` denote the TEMPO ensemble, `Relay` denotes Relay-BP-5, and `Relay1` denotes Relay-BP-1. `BP_OSD` denotes BP+OSD+CS-10.

Logical failure is the sum of syndrome-invalid outcomes and syndrome-valid outcomes with an incorrect logical observable. Ensemble ideal parallel depth is the maximum member iteration count for each shot. Aggregate serial member time and summed member work have their original column names and scopes.

At the BB centre, Relay-BP-1, Relay-BP-5 and the ensemble use 48,000-shot cohorts. The full single-path cohorts contain 20,000 BB72 shots and 100,000 BB144 shots. Matched timing-subset comparisons use their own denominators. The `relay1-vs-tempo-paired.csv` comparisons form a separate post-hoc family. The BB ten-comparison family is treated as post hoc in the manuscript statistical tables. LP20 and Kasai reuse earlier centre samples. Coset-128 combines the first 2,000 shots and the 8,000-shot extension for descriptive pooled curves, with the extension's paired tests recorded separately.

## Validation

From the repository root, with NumPy and SciPy installed, run

```bash
python manuscript/data/paperdata.py --check
```

The checker recomputes rates, intervals, pooled counts, failure decompositions and statistical consistency from these files. Its source references are repository-relative.

The current main-figure and supplementary-figure loaders also use saved numerical evidence under `manuscript/figures/data/` and selected diagnostic results under `research/`. The 20-shot LP20 BP+OSD cost-stage evidence is included in `lp20/osd-cost/`, with SHA-256 checks for each archived member and each saved-return NPZ.

`bb/saved-returns/` contains the checked gross-code per-shot outcome and iteration arrays used by Figure 2. The loader verifies the array digest, original archive identities and agreement with the published outcome counts and iteration summaries.

## Archive scope

Full multi-gigabyte per-shot archives are stored separately from this source distribution. Archive checksums under each `raw/SHA256SUMS` identify the original files. The included tables, prefix-member arrays, diagnostic samples and LP20 timing subset support the documented data checks and current figure reconstruction. Full native-run replay and archival table audits require the corresponding full archives and recorded environments.

Scientific configuration subsets retain the quantities used by the data API. Private filesystem prefixes have been replaced by relative archival identifiers. Historical runner and archive identifiers remain available for matching records to the saved experiments.
