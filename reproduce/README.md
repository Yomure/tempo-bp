# Reproduction guide

This package supports building the decoder, checking exact certificates, and
regenerating the paper figures from supplied data. It includes the reference core
and scientific configurations used for the original benchmarks.

## Supported checks

From the repository root (Python 3.12 or later for figure scripts):

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[test]' sympy matplotlib
python -m pip install ./reproduce/frozen_core
python reproduce/check_core.py --shots 8 --output build/core-comparison.json
python scripts/verify_certificates.py --help
python manuscript/data/paperdata.py --check
```

The core comparison covers nine BB72/BB144 configurations and six synthetic
non-convergent configurations. It checks decisions, validity, iteration counters,
controller updates, prior-cost bits, and free-variable posterior bits against an
independently built reference core on the same machine. Its deterministic test
inputs are distinct from the formal statistical experiment.

Certificate commands and scope: [certificates.md](../docs/certificates.md).
Figure and LaTeX commands: [manuscript guide](../manuscript/README.md).
Certificate verification replays saved mathematical inputs without new sampling.

## Reference core and historical configurations

The reference decoder sources in `frozen_core/` retain their original bytes and
notices. The source commit is `823d2403f19148e81a9ea8468439697104b06b9c`.
The historical Linux extension SHA-256 is
`c089522ab008bbbe4b4c2033f4a7a05f66449e34a3cff022afa08c5ea586f83d`;
that compiled binary is not distributed here.

The reference TEMPO-BP entry point is
`SgamStandaloneExperimentDecoderF64(family="sgam")`. SGAM is the historical working
name. The same core includes BP, Mem-BP, DMem-BP, Relay-BP, and a BP+OSD adapter.

| Experiment | Configuration directory |
|---|---|
| BB72 / BB144 single paths and ensembles | `runners/bb_main/` |
| LP20 / Kasai and reused centre points | `runners/lp20_kasai/` |
| Coset-128 original sample and extension | `runners/coset128_n2000/`, `runners/coset128_n10000/` |

Historical runners retain experiment logic and scientific settings. Deployment
paths in configurations are replaced by logical `external-archive/` labels. These
labels describe original inputs; they are not folders supplied here. The runners
require archived sample banks, receipts, deployment configuration, and original
environment checks. They are provenance sources, not turnkey commands for the full
original benchmark. Their identity checks remain enabled. Artifact hashes within
historical configurations refer to the original files; `PUBLICATION_MANIFEST.json`
hashes this publication copy.

## Raw data boundary

The multi-gigabyte per-shot server archives, environment snapshots, logs, and queue
records are excluded. Supplied tables, figure inputs and certificate inputs support
the checks above. Independent reanalysis of every formal shot or byte-exact replay
of the historical Linux run requires a separately prepared raw-data release.
A separate raw-data archive URL and DOI remain unassigned.

`verify_against_frozen.py --raw PATH` is retained for users who separately possess
the original unpacked BB archive; it is not a self-contained check in this package.
The script documents its archive directory expectations.

Adaptive floating-point trajectories may differ across platforms because of system
`tanh` and log-prior rounding. Rebuilding matrices from circuit text does not promise
bit-identical priors. Finite same-machine comparisons do not establish universal
bitwise identity or reproduce the saved Linux outputs.
