# Third-party materials

The root [LICENSE](LICENSE) is the existing Apache License 2.0 for this codebase.
Third-party materials retain their own notices and licensing terms; the root
license does not replace them.

| Material | Origin and terms |
|---|---|
| `reproduce/frozen_core/` | Derived from IBM Relay-BP, Apache-2.0. Original notices and `LICENSE.txt` retained. |
| BB72 / BB144 example circuits | Public Relay-BP benchmark, distributed with the reference-code attribution. |
| Transfer construction sources | See source notices and licenses under `research/mechanism_population/transfer/`. IBM-derived noise code: Apache-2.0; vendored `a7b/yarn` material: MIT. |
| `manuscript/sn-jnl.cls`, `sn-nature.bst` | Springer Nature / LaTeX-derived files. Original LaTeX Project Public License headers and redistribution terms retained. Compile with a LaTeX distribution. |

Upstream author names and copyright-contact addresses are retained for attribution.
The bibliography contains citation metadata. Downloaded third-party full texts,
publisher HTML and reference-manager caches are excluded.

This package does not assign a new Creative Commons license to manuscript prose or
research data. A separate data archive should state its reuse terms when published.

## Coset-128 upstream data

The numeric fixture `coset128_author_code.json` records the code parameters and
eight 64-by-64 permutation matrices for the [[128,16,12]] Coset code. Its three
copies in this package retain the original upstream bytes.

The scientific source is Arda Aydin, Itzhak Tamo and Alexander Barg,
*Breaking the bicycle frame: Coset-based quantum LDPC codes* (2026),
arXiv:2606.17268. The manuscript bibliography retains the key `aydin2026coset`.
[Paper](https://arxiv.org/abs/2606.17268).

The data originate from the authors' Coset2BGACodes repository.
[Upstream repository](https://github.com/aaydinnnn/Coset2BGACodes).
[Original JSON](https://github.com/aaydinnnn/Coset2BGACodes/blob/main/code_dict/code_n128_k16_d12_l128_m10_s1_a1_47_75_88_b1_8_12_19.json).

| Identity field | Value |
|---|---|
| File size | 21,474 bytes |
| SHA-256 | `b027f5074b43e0e114eb83afd4fadf03bc96b2efbe5d72465d7e7ff05d58c033` |
| Git blob SHA-1 | `4b55d07b64c2906286bd0c6b77c443a7257e7bbe` |

The copies are located at

- `research/mechanism_population/transfer/vendor/coset128/data/coset128_author_code.json`
- `reproduce/runners/coset128_n2000/scripts/data/coset128_author_code.json`
- `reproduce/runners/coset128_n10000/scripts/data/coset128_author_code.json`

The upstream license status is unspecified as of 2026-11-16. The repository root,
README and data directory were checked for an explicit license grant. This package
retains the mathematical data with the paper citation, upstream links and verified
file identity above. The project's Apache-2.0 license applies to project-authored
code. Licensing of this upstream numerical material remains a separate question.
