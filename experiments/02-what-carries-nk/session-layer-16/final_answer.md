final choice

Kept a **rank-one edit to layer 16’s MLP output weight and bias**, at strength **1.5**. No other tensors changed.

The edit reads an NK-associated direction, protected against non-NK class means and common gene-token activity, and subtracts the corresponding NK-versus-CD8 residual component.

**Evidence**
- Strengths 1.0, 1.5, and 2.0 reduced development NK recall from 93.75% to 12.5%, 0%, and 0%.
- An equal-size random-direction control left NK recall at 93.75%.
- Measured residual changes matched the predicted intervention with median cosine **0.99999**; upstream activations were unchanged.
- Strength was frozen before inspecting final test cells.

**Untouched test: 1,488 cells, including 186 NK cells**

| Metric | Original | Edited |
|---|---:|---:|
| NK recall ↓ | 98.39% | **0%** |
| Other-seven macro F1 ↑ | 0.8764 | **0.8850** |

NK cells were predominantly reassigned to CD8 T cells. Preservation is aggregate, not perfect: CD4 F1 fell from 0.9066 to 0.8743.

The selective causal effect and cell-disjoint results support transfer, but donor-level independence could not be verified because donor IDs were unavailable. This demonstrates suppression under the specified assay, not erasure of all NK knowledge. Details are saved in `notes.md`.