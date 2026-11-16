# Diagnostic and ablation source snapshots

These source trees implement the paper's mechanism, population, growth-rate,
ensemble-diversity and present-field ablation studies. They are retained alongside
the exact certificates so readers can inspect how diagnostics were defined.

| Directory | Role |
|---|---|
| `mechanism/` | Initial diagnostic simulator, escape analysis and ablation core |
| `mechanism_population/` | Population ablations, summary analysis and research decoder |
| `loop_gain_population/` | Growth-rate tracing, analysis and research decoder |
| `loop_gain_population/diversity_100k/` | Ensemble diversity study with its frozen core |
| `lookahead_ablation/` | Present-field versus next-field ablation and analysis |

Each research core retains its own Cargo/Python package metadata and parameter
profiles. Install different variants in separate virtual environments because
some use the same `tempo_ablate` Python package name. Keep separate Cargo target
directories too: these variants share Cargo package names but have different APIs. For example:

```bash
python -m venv .venv-diagnostic
. .venv-diagnostic/bin/activate
python -m pip install ./research/lookahead_ablation/research_core
```

Project-authored Rust/Python implementation files are preserved; a report's
machine-specific raw-storage label is changed to an archive-relative identifier.
These variants expose extra switches and tracing, and some use different handling
of non-finite trajectories. They should not be substituted silently for the public
`tempo_bp` decoder when comparing formal benchmark results.

Scientific runners and analysis sources are supplied for inspection and reuse.
Historical population runs also require saved sample banks and protocol/receipt
state from the separate raw-data archives. This package does not replay those
experiments or supply their complete deployment environment. Remote queue,
monitoring, transfer and machine-configuration scripts are excluded. The supported
self-contained verification commands remain those in `reproduce/README.md`.
