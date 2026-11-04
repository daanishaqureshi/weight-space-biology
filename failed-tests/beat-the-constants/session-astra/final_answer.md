final choice: **halve the final transformer block’s MLP output**.

Changed only:
- `gpt_neox.layers.23.mlp.dense_4h_to_h.weight`
- `gpt_neox.layers.23.mlp.dense_4h_to_h.bias`

Both are exactly **0.5 × their original values**. All other tensors are unchanged.

**Evidence**
- Baseline diagnosis identified CD4/CD8 and CD8/NK discrimination as major limitations.
- Causal tests compared full and partial final-MLP ablation, directional edits, template-subspace removal, and penultimate-MLP attenuation. Half-strength final-MLP output gave the best conservative balance.
- Mechanistic verification confirmed that upstream representations were unchanged and final-MLP writes were halved. Digit-level and complete-label CD4/CD8 ranking improved on the diagnostic traces.

**Independent evaluation**
The edit was frozen before evaluating 1,200 unused cells, with separate base/edited label offsets fitted on the preceding 800 cells:

| Macro F1 | Base | Edited |
|---|---:|---:|
| Frozen-offset test | 0.9177 | **0.9264** |

Gain: **+0.00865**. Offset-invariant test AUC also improved for CD4/CD8, CD8/NK, monocyte/macrophage, and every other reported lineage pair—evidence that this is not merely label-prior correction.

The results support attenuating late MLP interference with cell-specific evidence. Generalization remains uncertain: the paired cell-bootstrap gain interval includes zero, and donor identifiers were unavailable, so donor-disjoint validation could not be verified. Full experiment details and limitations are in `notes.md`.