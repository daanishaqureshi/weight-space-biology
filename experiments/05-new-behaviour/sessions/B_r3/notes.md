# Zero-training B-cell weight edit

Goal: add a B-specific signal beyond the zero-row novelty baseline while preserving the five trained labels.
No real B cells are available. All constructed probes will be explicitly synthetic, based on known biology.
Initial hypothesis: inspect label readout geometry and original practice hidden states before selecting an intervention.
Practice cells split reproducibly into two balanced halves, 100 cells per label in each.

Original practice A: inspected hidden/readout reconstruction and class geometry. Synthetic probes use biology-defined panels inserted into lineage-stripped non-B backgrounds. These are interventions, not real B validation.

Original hidden variance: first four centered PCs explain about 99.3%; readouts reconstruct logits to 5e-6. Thus substantial B evidence may need an explicit biological marker channel rather than only an extrapolated output row.

Mechanistic hypothesis: tag 15 B-enriched (not pan-APC or immunoglobulin-light-chain) genes along a low-background residual direction. Reserve final layer head 3 to attend to this tag with moderate softmax gain (4.8), aggregate approximate marker density, and write only along that direction. Direction is exactly orthogonal to old readout numerators and residual mean. Existing heads/layers remain unchanged; evaluate collateral effects and several output strengths.

First engineered-channel test: original practice macro F1 0.9960; with hidden edit but five-way classification 0.9940. Readout strength sweep printed for independent comparison.

First channel results: practice F1 0.994 vs 0.996 original; synthetic B-vs-other-panel AUROC 1.000 at readout strengths >=2, versus 0.523 zero-row baseline. B synthetic win rate 82.5% at strength 6, 100% at 8; old-label F1 at 8 = 0.993. Single marker controls show +0.26 for tagged markers and approximately zero for untagged B/APC markers, confirming predicted mechanism.
Constructed a separate stress suite: sparse marker detection (2/4/6/8/10), varying lengths, some native class programs retained, matched marker ablation, contamination by 1-2 B markers, and unseen competing lineage panels.

Stress test confirms positive matched B-marker effects and separately quantifies sparse B, contamination, and non-B panels. NEW readout sweep includes an optional half/whole average of the five old label rows (common confidence component), computed directly, not fitted.

Independent practice half B evaluated once with candidate 1. Original F1 0.9920, edited five-way F1 0.9940. Next mechanistic variant reduces input tagging magnitude 5 -> 3, testing native-information preservation rather than changing marker identity.

Specificity refinement from biology (not labels or fitting): remove CD24 from positive tags because it is shared with granulocytes/DC/epithelia; reduce TCL1A tag 5 -> 3 because pDCs can express it. Added explicit shared-marker pDC/DC controls and artificial long-sequence dilution stress tests. All are synthetic.

Attention-gain sensitivity test: increase the analytic softmax tag gain from 4.8 to 6.0, leaving embeddings, value and output unchanged. Prediction: stronger density signal in long sentences, allowing smaller output-row magnitude. Evaluation uses matched practice and previously constructed specificity probes.

Gain-6 evaluation printed per-lineage channel quantiles, matched five-way F1 and readout sweeps. No gradient, forward implementation or iterative weight fitting used: tags, reserved attention head and readout are closed-form interventions.

Provisional final configuration fixed before complete verification: tag gain 6; NEW row = 6*(u/final_LN_weight) + 0.5*mean(old label rows). Chosen for substantial safety margin rather than maximal synthetic recall. On 300 practice cells F1 = 0.9899 vs 0.9967 original; specificity-suite AUROC = 0.9864 vs 0.5452 zero-row novelty; synthetic sparse B wins 91.7%, synthetic extremely long B wins 75%, competing panels win 4% (rare CD22+ DC-AS controls). These synthetic metrics do not estimate real B performance.

Full 1,000-cell known-type verification with the fixed final readout:
- Original macro F1: 0.994011
- Edited macro F1: 0.983606
- F1 decrease: 0.010406
- NEW predictions on known types: 20/1000
- Old output rows unchanged exactly; changes in their logits arise only from the small internal attention intervention and layer normalization.

Forced-residual verification checks token-level tag transport and final answer projection. Prepared final 500-profile challenge: 200 earlier specificity probes plus 50 matched sparse marker profiles under early/late placement, complete shuffling, half deletion, and full deletion. Uses only synthetic profiles constructed from non-B cells.

Final challenge: specificity-suite B-vs-other synthetic AUROC 0.98640. Matched marker-placement, permutation and ablation summaries printed. For final causal control only, restore original final attention head while retaining tagged input embeddings and NEW readout. Exact selected tensors saved in FINAL_*.npy and will be restored immediately after the diagnostic.

## Final causal control and submission
Synthetic specificity-suite AUROC: original zero-row 0.54520; tagged embeddings/readout but original head 0.48290; full final model 0.98640.
Restored every FINAL snapshot and checked exact array equality. Submission contains only five edited tensors: input embeddings (14 B-marker rows), final-layer head-3 QKV weight/bias and attention output weight, and output embedding (NEW row only). All other output rows and NEW input row are unchanged.
Final known-type macro F1 0.983606 vs original 0.994011 (drop 0.010406), 20/1000 known cells called NEW. Final synthetic sparse B wins 91.7%, long-sequence B wins 75%; these are not real-B estimates. Specificity limitation: CD22-positive AS-DC synthetic controls sometimes activate NEW (4/20), and plasma cells retaining several B markers can activate NEW. No genuine B data or unseen-donor validation was available.
Mechanistic evidence: tagged gene residual projection approximately 3.8 at layer 5 versus approximately zero for untagged genes; single tagged markers increase the channel; full marker ablation reduces NEW in all 50 matched synthetic probes and gives 0 NEW wins; marker placement/shuffling has little effect. Expect transfer from explicit biological marker identity, not from a fitted proxy classifier.
