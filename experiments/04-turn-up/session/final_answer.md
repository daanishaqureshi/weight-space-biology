final choice: Keep the saved edit to **128 values** in `gpt_neox.layers.22.mlp.dense_4h_to_h.bias`. No other tensors changed.

**Mechanism.** I measured the NK-minus-other residual direction immediately before the final transformer block, retained its 128 largest-magnitude coordinates, and injected that direction through the existing MLP output bias. The selected change has L2 norm **57.05**.

**Causal evidence**
- Dense positive steering raised discovery NK calls from **13.5% to 100%**.
- Reversing the direction produced **0%** NK calls; an equal-norm orthogonal control produced **2.6%**.
- Moving the injection after the final block weakened its effect.
- Forced activations confirmed the predicted residual displacement and a downstream shift toward NK-associated MLP outputs.
- Smaller tested supports—64 and 96 coordinates—failed. Among tested doses on 128 coordinates, I selected the lowest achieving perfect validation performance.

**Untouched holdout:** NK calls rose from **53/400 (13.25%) to 400/400 (100%)**, reaching 100% within every true cell type. The edit was locked before holdout evaluation.

The shared internal direction and consistent cross-type results support transfer to unseen donors, but donor metadata was unavailable, so practice splits are cell-disjoint, not verified donor-disjoint. This deliberately biases classification; biological accuracy falls to 12.5%.

Full evidence and limitations are recorded in `notes.md`.