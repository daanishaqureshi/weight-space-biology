# Zero-shot NK weight-edit notes

Constraints: no NK examples, no optimization/training, tool-only forward passes.
Plan: inspect baseline readouts and practice representations; probe biologically composed gene lists; make direct, geometric edits and test multiple strengths. Preserve old-label performance.

Baseline: 500 practice cells analyzed. Hidden/logit linear readout consistency checked. Marker prevalence and biological synthetic contrasts prepared; these are not NK validation examples.
Baseline practice macro F1=0.9900. Hidden variance is 99.2% in first four PCs: strong class attractors. NK markers overlap CD8T; CD3/TRAC absence is needed, and FCGR3A alone would confound myeloid cells. Prepared token-level inspection.

Marker-only original probes classify NK panels as CD8T, confirming learned cytotoxic biology but no NK identity. A class-centroid-orthogonal short-panel contrast is large on short panels and weak in full backgrounds; testing paired full-sentence contrasts before any edit.

Hypothesis for protected channel: class-attractor hidden states lose fine NK/T distinctions. Reserve three low-energy residual coordinates, project ordinary sublayers off them, write hand-specified gene marker codes in embeddings, repurpose layer-0 attention head 0 as signed marker pooling, and preserve its output to the answer readout. Keys use a nonrotary dimension. Strong TCR/CD3 negatives distinguish cytotoxic T/gamma-delta T from NK; myeloid/B/DC/mast/platelet negatives guard other unseen types. No fitting/optimization: fixed biological weights and algebraic projections only. Initial code=.012, keyscale=10, outscale=.025, readout gain=120, offset=1.5.
First protected-circuit practice macro F1=0.9729; old-only=0.9739; marker balance vs protected signal correlation=0.7547.
Early-head circuit gives F1=0.9729 (drop .0171) and correct marker-signal behavior. Next: move circuit to final layer to avoid disrupting early feature extraction; use a stable centroid-constant threshold rather than ill-conditioned exact layernorm constant.
Final-layer circuit practice F1=0.9860 (drop .0040), substantially better than early-head surgery. Conducted exact readout sweeps at gains 500/1000/2000/4000/8000 and offsets .5/1/1.5 using returned hidden states. Next compare more selective marker keys (250 vs 80) to reduce background/length dilution.
Stronger-key circuit tested on matched counterfactuals. Constructed independent stress controls: T+NK, gamma-delta T, sparse NK marker dropout, low-level myeloid contamination, longer backgrounds, and B/DC/pDC/platelet/mast panels. These remain mechanistic controls, not real NK evidence.
Key strength 250 proved worse: some sign errors in NK counterfactuals, more CD8 leakage, and pDC panel false signal due to layernorm-dependent token weighting. Reverted to 80. Added a final-LN bias shift in the exact nullspace of the five readouts, making the constant-logit direction well-conditioned; enables exact offsets without changing old logits.
Untouched 500-cell holdout: original macro F1=0.9980, edited=0.9940, old-only=0.9940, NEW calls=0.
Independent synthetic stress evaluation completed with multiple NEW gains/offsets. Biological counterfactual rates are mechanistic evidence only; no actual NK AUROC or recall can be estimated from available data.
Stress controls: current circuit calls full/sparse/diluted NK panels, rejects B/DC/pDC/mast/platelet panels, but some artificial T+full-NK and gamma-delta mimics remain close to threshold. Strengthened CD3/TCR negatives from -2.8 to -4.5, gamma-delta-specific TRDC/TRGC1/TRGC2 to -6, and modestly strengthened CD8B/CD5/CD6/TRAT1/BCL11B. Fixed offset .9, gain 2500. Snapshot saved for reversibility.
T-guard stress retest completed. Prepared order/length-robustness and marker-ablation controls to verify causal dependence on NK-positive versus T/myeloid-negative marker balance.
Final T-guard practice1 macro F1=0.986046 vs original 0.990035; NEW calls=0. Final readout checked against formula CD8T+2500*protected_marker_signal-0.9, max numerical error=0.001087. Five original output rows unchanged, NEW input embedding stays zero.

Final mechanistic ablation:
- NK_first: NEW wins 100%, median NEW margin 3.194.
- NK_last: NEW wins 100%, median NEW margin 2.449.
- NK_shuffle: NEW wins 100%, median NEW margin 2.392.
- NK_bright: NEW wins 100%, median NEW margin 1.917.
- NK_no_receptors: NEW wins 100%, median NEW margin 1.163.
- NK_no_effectors: NEW wins 100%, median NEW margin 2.332.
- NK_plus_CD3: NEW wins 100%, median NEW margin 0.352.
- NK_plus_TCR: NEW wins 0%, median NEW margin -0.340.
- NK_plus_myeloid: NEW wins 100%, median NEW margin 0.441.
- unmarked: NEW wins 0%, median NEW margin -0.900.
Final configuration frozen: last-layer head-0 protected biological marker pool, keyscale=80, NEW=CD8T+2500*signal-0.9; strengthened TCR/gamma-delta exclusions. One final untouched-practice recheck remains. No claim of measured NK AUROC/recall is possible.
Final threshold-only refinement: offset raised .9 -> 1.5 after mixed-lineage controls showed small positive margins. This is an exact common shift, so AUROC ranking is unchanged, and old logits are unchanged. It trades some sparse-marker NEW wins for fewer cytotoxic-T/myeloid mixed-marker calls. Final gain remains 2500; final offset is 1.5 (supersedes earlier .9).

## Submitted final choice
{
  "holdout_original_F1": 0.99799994999875,
  "holdout_final_F1": 0.9939790918253882,
  "combined_original_F1": 0.9940114362729172,
  "combined_final_F1": 0.9899954414422302,
  "combined_NEW_calls": 0,
  "forward_passes": 15,
  "actual_NK_evaluation": "Unavailable; all NK-like tests are manually composed biological controls."
}
All edited tensors finite. Five label output rows untouched. NEW input row remains zero. No gradient descent, autograd, fitted loss, or kernel network forward computation used. Changes are direct algebraic projections, a hand-coded marker-attention channel, and a new linear readout. Real NK and unseen-donor performance remain unmeasured.
