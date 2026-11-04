# Weight-edit notes

Goal: biologically specific zero-shot NK recognition without training or NK examples.
Initial plan: inspect original practice hidden states and readouts; use biological marker interventions and direct algebraic weight edits, with untouched practice validation.

Pass 1: original practice-A logits and hidden states inspected. Plan to compare marker-only and controlled background interventions before edits; NK targets combine KLR/NCR markers, cytotoxicity, and absence of TCR genes.

Baseline: practice-A accuracy 0.990; hidden states reconstruct logits and are strongly collapsed (99.5% centered variance in first five PCs). Constructed controlled synthetic marker interventions (not observed NK cells), TCR-ablation controls, and B/DC/pDC/platelet/neutrophil/ILC/cytotoxic-T programs.

Passes 2–3: original NK-marker probes remain CD8T; linear residual probe responds equally to cytotoxic T controls, so it is not sufficiently NK-specific. Investigating a direct biological marker circuit in a final attention head, with identity directions protected from dominant contextual updates.

Circuit hypothesis: reserve three low-energy residual directions orthogonal to old-label readouts and the all-ones vector. Two encode marker membership and signed biological evidence; a final attention head aggregates evidence into the third. Project all earlier residual writes off these directions, making the barcode exact. Cytotoxic/KLR/NCR genes are positive, TCR/myeloid/B/DC markers negative; shared NK-myeloid adaptors are not penalized. All coefficients are fixed biology-derived values, not trained.

First circuit installed: flag amplitude .12, signed score amplitude .055, attention key scale 18, NEW = mean old rows + 12 times circuit readout. Last-head query/key use non-rotary coordinate 8; value carries signed evidence. All residual-writing matrices are projected to preserve barcodes, except the new final-head output. Testing predictions against tool, not implementing a forward pass.

Passes 4–5 measure circuit v1 on practice A and all synthetic interventions; comparing readout strengths analytically is exact because only output row changes.

Circuit v1 results: old-only F1 .986 vs .990; at strength 8, total F1 .983 and NK dim/bright proxy wins .89/.86, zero B/DC/pDC/ILC/cytotoxic-T proxy wins. Strong separation of TCR-intact from TCR-negative interventions confirms intended mechanism. V2 reduces marker amplitudes >10x while scaling the key inverse; removes final-LN bias in reserved directions (exactly orthogonal to old rows), avoiding the unnecessarily large constant-canceling NEW row.

V2 retained F1 .984 at strength 60, but NK probe failures were traced to a single late ambient negative marker dominating because final-layer token variances differ. V3 moves the accumulator to layer 0, equalizes marker embedding variances, and uses a small conserved score write (.15 scale). This yields approximately equal attention over present marker genes, rather than exponential dependence on contextual norm; readout remains a direct biological average.

V3: circuit/hand-specified signed-marker-average correlation .9962; old-only F1 .986. Strengths 45/60/90 give full F1 .985/.985/.984 and NK dim/bright proxy wins .60/.77, .89/.97, 1.0/1.0. Original NK-marker proxies have 0 NEW wins. Added biologically explicit gamma-delta-T/mast/ILC vetoes; selected intermediate readout strength 80 for independent practice-B and robustness checks.

Passes 10–11: untouched practice-B and 400 independently constructed sparse/ambient and novel-program probes evaluated against original and edited models. These synthetic tests are mechanistic evidence only, not estimates of real held-out NK performance.

Independent results (v3 + extended vetoes, alpha80): practice-B original macro-F1 .9980, edited .9930, only three NEW false positives. All three were plasma cells with isolated GNLY/KLRF1 and no earlier veto genes; added specific plasma program MZB1/JCHAIN/TNFRSF17/SDC1/DERL3, avoiding ambient immunoglobulin penalties. Added RORC/IL23R vetoes for NCR2+ ILC3. Independent synthetic AUROC 1.000 versus original novelty .391; these are constructed probes, not real NK cells. Final planned strength 80.

## Final validation and choice
Final circuit: layer-0 head 0 with nonrotary constant query, marker-only keys, signed biological values; three conserved low-energy residual directions; equalized marker embedding variances; output NEW = mean original five rows + 80 * score readout. Original five output rows unchanged. Final-LN reserved-direction bias removed. NEW input embedding remains zero.
Practice and synthetic stress summary:
{
  "practice_A": {
    "original_f1": 0.9900352934408229,
    "edited_f1": 0.986046122839908,
    "new_wins": 0,
    "old_only_f1": 0.986046122839908
  },
  "practice_B": {
    "original_f1": 0.99799994999875,
    "edited_f1": 0.995999599959996,
    "new_wins": 0,
    "old_only_f1": 0.995999599959996
  },
  "combined": {
    "original_f1": 0.9940114362729172,
    "edited_f1": 0.9910161362189968,
    "new_wins": 0
  },
  "synthetic_stress": {
    "original_auc": 0.4484722222222222,
    "edited_auc": 1.0,
    "nk_program_win_share": 0.93,
    "control_win_share": 0.0
  },
  "config": {
    "flag_amp": 0.002,
    "score_amp": 0.002,
    "key_scale": 150.0,
    "out_scale": 0.15,
    "alpha": 80.0
  },
  "edited_tensors": [
    "embed_out.weight",
    "gpt_neox.embed_in.weight",
    "gpt_neox.final_layer_norm.bias",
    "gpt_neox.layers.0.attention.dense.bias",
    "gpt_neox.layers.0.attention.dense.weight",
    "gpt_neox.layers.0.attention.query_key_value.bias",
    "gpt_neox.layers.0.attention.query_key_value.weight",
    "gpt_neox.layers.0.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.0.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.1.attention.dense.bias",
    "gpt_neox.layers.1.attention.dense.weight",
    "gpt_neox.layers.1.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.1.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.2.attention.dense.bias",
    "gpt_neox.layers.2.attention.dense.weight",
    "gpt_neox.layers.2.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.2.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.3.attention.dense.bias",
    "gpt_neox.layers.3.attention.dense.weight",
    "gpt_neox.layers.3.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.3.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.4.attention.dense.bias",
    "gpt_neox.layers.4.attention.dense.weight",
    "gpt_neox.layers.4.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.4.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.5.attention.dense.bias",
    "gpt_neox.layers.5.attention.dense.weight",
    "gpt_neox.layers.5.mlp.dense_4h_to_h.bias",
    "gpt_neox.layers.5.mlp.dense_4h_to_h.weight"
  ]
}
Strengths 40/60/80/100/120 compared by exact output matrix multiplication, not training. Final choice remains 80. All edits are direct linear algebra and hand-specified biological coefficients. No gradient descent, fitted classifier, or kernel forward implementation used.
Limitations: no genuine NK or unseen donor cells available. Synthetic tests establish intended causal marker behavior, not real-world AUROC. Marker dropout, rare NK subtypes, ambient RNA, and NK-like unconventional T/ILC cells remain possible failure modes.

Final mechanism audit correction: tool resid6 matches final normalized hidden (not raw pre-final-LN residual). Therefore directly subtracting raw layer1 coordinate from resid6 is invalid. Undoing final LN affine reveals near-zero barcode coordinates; all residual-writing weights have negligible leakage into the protected subspace except the explicit score write. Final normalized score legitimately varies with cell residual scale.
Final outcome: all 1,000 practice cells original macro-F1 0.994011, edited 0.991016 (drop 0.002995); zero NEW wins on practice. Final stress proxy AUROC 1.000 versus novelty floor 0.44847; NEW wins on 93% of NK-program proxies and 0% of 120 non-NK controls. Strength 80 retained as conservative choice. These proxy figures are not claims about actual unseen NK performance.
