# Manuscript data API

`paperdata.py` loads the repository-level numerical result tables. It provides accuracy cells, exact Clopper-Pearson confidence intervals, per-round conversion, exact McNemar tests, Holm adjustments, convergence budgets and isolated single-worker timing records.

Run the self-check from the repository root with NumPy and SciPy installed

```bash
python manuscript/data/paperdata.py --check
```

Running without `--check` also writes a numerical digest to `manuscript/build/numbers.md`. The digest is generated from the tables and retains evidence-scope notes from the original analysis.

`stats_extra.py` contains the full archived statistical-table regeneration procedure. It also reads original BB per-shot archives and diagnostic records. The generated TeX tables and their numerical exports are included in `../tables/`.
