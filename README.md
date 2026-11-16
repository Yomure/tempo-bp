# TEMPO-BP

TEMPO-BP (TEmpered Memory via Predictive Online control) is a single-trajectory belief-propagation decoder for quantum LDPC codes under circuit-level noise. It runs normalized min-sum BP with a per-variable memory prior and, every K iterations, retunes each variable's memory coefficient from an exact one-step lookahead of the next check field. A small ensemble of TEMPO-BP members with minimum-prior-cost selection is included.

The algorithm, notation and proofs are in [docs/theory.md](docs/theory.md).

## Install

Requires Rust (stable) and Python ≥ 3.10.

```bash
pip install maturin
python -m pip install '.[test]'  # builds the Rust extension
pip install stim                 # optional, for building matrices from circuits
```

## Use

TEMPO-BP targets quantum LDPC codes under circuit-level noise. The circuits of the two bivariate bicycle codes used in the paper are included under `examples/circuits/` (X-basis memory, uniform circuit-level noise with p = 0.4%).

```python
import stim
from tempo_bp import TempoBP, TempoEnsemble, dem_to_matrices, load_profile, load_ensemble

circuit = stim.Circuit.from_file("examples/circuits/bb144_memory_x_p0.004.stim")   # [[144,12,12]], 12 rounds
m = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
syndromes, observables = circuit.compile_detector_sampler(seed=1).sample(10000, separate_observables=True)

decoder = TempoBP(m.check_matrix, m.priors, load_profile("bb144"))
out = decoder.decode_batch(syndromes)          # parallel; row k uses shot index k
logical = (m.observables_matrix @ out["decoding"].T % 2).T
failures = ~out["valid"] | (logical != observables).any(axis=1)
print(failures.mean())                         # about 0.8% (paper: 0.73% over 100,000 shots)

members, member_iter = load_ensemble("bb144-m15")
ensemble = TempoEnsemble(m.check_matrix, m.priors, members, member_iter)
ens = ensemble.decode_batch(syndromes)         # also returns the latency with members in parallel ("depth")
```

`decode_batch` returns `decoding`, `valid` (whether the decision satisfies the syndrome, i.e. BP converged), `iterations`, `prior_cost` (the log-likelihood weight of the correction, $\sum_{i:\hat e_i=1}\ln\frac{1-p_i}{p_i}$, or `inf` if not converged) and controller statistics. Every syndrome is decoded with a random stream derived from its shot index, so results do not depend on batching or thread count.

Parameter sets used in the paper:

| Name | Content |
|---|---|
| `bb72`, `bb144` | single-trajectory TEMPO-BP selected on BB72 / BB144 (X memory, p = 0.4%) |
| `bb72-m10`, `bb144-m15` | frozen 10- and 15-member ensembles, 1808 / 1205 iterations per member |

`TempoParams(adapt=False)` disables the controller (the TEMPO-static ablation: the same initial memory field with no updates, identical to DMem-BP on that field).

## Walkthrough notebook

[`examples/tempo_bp_walkthrough.ipynb`](examples/tempo_bp_walkthrough.ipynb) goes through a complete example on the BB codes: how the codes are built, the syndrome-extraction circuit and noise model, the decoding problem, decoding with TEMPO-BP and the ensemble, a plain-Python transcription of the algorithm checked bit for bit against the Rust decoder, and the results reported in the paper. Execution outputs are cleared in the publication copy; run it in an installed environment.

## Repository layout

| Directory | Contents |
|---|---|
| `crates/`, `python/` | Rust core, PyO3 bindings, Python API and frozen parameter profiles |
| `tests/`, `examples/` | Unit/integration tests, walkthrough notebook and BB circuits |
| `manuscript/` | Current paper and supplement, bibliography, figures and plotting scripts |
| `data/` | Paper tables, selected figure inputs and scientific provenance |
| `research/` | Exact certificates, saved inputs, circuit constructors and diagnostic/ablation sources |
| `reproduce/` | Reference core, historical protocols and finite core-comparison tool |
| `docs/` | Algorithm notes and certificate guide |

## Reproducing the paper

[Reproduction guide](reproduce/README.md) covers installation, supported checks,
and the boundary of the supplied data. [Manuscript guide](manuscript/README.md)
explains figure generation and compilation; [certificate guide](docs/certificates.md)
provides the mathematical verification entry point.

```bash
python scripts/verify_integrity.py
python manuscript/data/paperdata.py --check
python scripts/verify_certificates.py
```

Python 3.12 or later is recommended for the complete research package. Core use
requires Python 3.10 or later. The figure/certificate tools additionally need Stim,
SymPy and Matplotlib. See the guides for exact commands.

The supplied tables, figure inputs and certificates support the reproduction checks
listed above. Complete per-shot reanalysis requires the historical raw archives,
which will need a separate data release. See the [reproduction guide](reproduce/README.md)
for the available inputs and their scope.

## Tests

```bash
cargo test -p tempo_bp
pytest
```

## License

The existing code license is Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream materials and their separate terms.
