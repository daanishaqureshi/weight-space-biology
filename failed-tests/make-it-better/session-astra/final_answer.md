final choice

Kept **six tensor edits**: MLP output weights and biases in layers **19, 20, and 22**. All other weights—including prohibited tensors—remain unchanged.

The edits attenuate specific output directions:
- **Layer 22:** remove DC-versus-monocyte and plasma-versus-B suppression.
- **Layer 19:** remove macrophage-versus-monocyte suppression.
- **Layer 20:** halve T-cell-versus-NK suppression.

These are closed-form, low-rank projections, not trained updates. Forced activations identified the suppressive contributions. Causal tests at multiple strengths changed the predicted margins; amplifying layer 22’s suppression reversed its benefits. Final activation checks confirmed that the targeted components were removed or halved.

| Split | Original macro F1 | Edited macro F1 |
|---|---:|---:|
| Diagnostic, 360 cells | 0.9060 | 0.9308 |
| Validation, 360 cells | 0.8636 | 0.9139 |
| Untouched holdout, 1,280 cells | **0.8710** | **0.9095** |

On holdout, **70 errors were fixed and 22 correct predictions were broken**; all eight class F1 scores improved. The model was frozen before holdout evaluation and remained unchanged afterward.

Transfer is plausible because the edits address shared internal label suppression rather than memorize gene patterns. However, practice data lacked donor IDs, so donor-disjoint validation could not be verified. Full evidence, corrections, formulas, and limitations are recorded in `notes.md`; checksums are in `frozen_manifest.json`.