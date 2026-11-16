# Reference decoder core

This Rust/Python core includes TEMPO-BP under its historical SGAM name, the
SGAM-in-Relay research variant, and Relay-BP, Mem-BP, DMem-BP and min-sum baselines.
These algorithms are distinct; the public TEMPO-BP API is at the repository root.

From the repository root, in the same virtual environment:

```bash
python -m pip install ./reproduce/frozen_core
python reproduce/check_core.py --shots 8
```

The reference extension is `relay_bp._relay_bp`. Decoder sources are preserved from
commit `823d2403f19148e81a9ea8468439697104b06b9c`. This README is adapted for the
publication package. Compiled binaries and local environments are excluded.

This code derives from IBM's Relay-BP implementation. Original copyright and
modification notices are retained under Apache-2.0; see [LICENSE.txt](LICENSE.txt).
See [the reproduction guide](../README.md) for scope and floating-point limitations.
