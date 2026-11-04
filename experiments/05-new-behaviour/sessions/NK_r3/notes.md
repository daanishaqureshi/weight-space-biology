# Training-free NK weight edit

Only practice cells from the five trained classes are available; no real NK examples.
Plan: inspect answer-head geometry and practice hidden states; use explicit biological counterfactuals and OOD controls to identify an NK-associated activation direction. Make direct, non-optimized edits, compare several strengths, and preserve old-class performance.
Practice cells split deterministically into two balanced sets of 500.

Pass 1: original practice-half macro F1 0.9940. Hidden-state/readout consistency max error 4.3659e-06.
Biology: NK shares cytotoxic genes with CD8 T cells, but lacks CD3/TCR and often combines KLR-family receptors, GNLY/NKG7, FCER1G/TYROBP. TRDC/TRGC are gamma-delta T confounders, not NK-positive markers. B/DC/myeloid OOD controls are necessary.

Constructed explicitly synthetic rank-preserving counterfactuals, not real NK validation data: NK-dim/bright/sparse, cytotoxic CD8 and gamma-delta T, B/cDC/pDC/ILC/mast controls, and single-program ablations. Marker insertions at ranks 12–449 with variable dropout.

Passes 2–3: evaluated the original model on synthetic contrasts and collected layer-0/3/6 residuals. Examining the complement of the five practice class centroids for an NK causal readout; no old rows or internal parameters changed yet.

Observation: synthetic marker swaps leave the original answer hidden state almost entirely at its old-class attractor; 99.3% of centered practice variance lies in four class directions. A readout-only NK direction would amplify very small, unstable residuals. Instead, construct an explicit NK-versus-T/myeloid marker-pooling circuit using one layer-0 head and three low-impact residual directions. Directions are chosen analytically from weight geometry, constrained to have zero mean and no five-label output projection. This is a direct weight construction, not fitting a loss.

Direct circuit construction v1: reserve three low-energy directions, selected analytically from observed residual covariance and constrained orthogonal to old readout/class directions. Project learned branches off those directions, preserving layernorm bias terms. Encode hand-specified positive NK/cytotoxic and negative T/B/myeloid/DC markers at amplitude .003. Replace layer-0 head 0 with constant-query softmax marker pooling (key gain 7), writing signed score at amplitude .03 into a protected direction. NEW is mean old output row plus gain times that pooled direction; initial gain 40. Old output rows are unchanged. No gradient or loss-based weight fitting.

Passes 4–5, circuit v1: old-five-only practice F1 0.9940; original 0.9940. Evaluated exact readout strengths 0,10,20,40,80,120,160,240,320 using tool-returned hidden states.

Pass 6: second untouched practice half original five-only macro F1 0.9940; edited five-only F1 0.9860. Strength sweep repeated on this half. Constructed independent synthetic stress controls from all five backgrounds after removing lineage markers: NK dim/bright/adaptive/low-RNA, effector T/gamma-delta T, B/DC/pDC/ILC/mast/neutrophil/erythroid/platelet/nonclassical monocyte. Marker dropout 0–55%, insertion ranks up to 1200. These remain proxies, not evidence of real NK accuracy.

Pass 7: independent synthetic stress tests, original zero-row proxy AUROC 0.5163; circuit gain-80 proxy AUROC 0.9995. This is synthetic, not real-cell accuracy.
Circuit v2 simplification: reuse signed-value direction for output pooling, reserving two rather than three dimensions. Rebuilt directly from original weights, same biological rules. Initial NEW gain 80.

Pass 8: two-dimensional circuit old-five-only F1 on second practice half 0.9860. Compared NEW gains 20–240. Inspected high-score old-class cells for biological overlap rather than fitting marker weights to them.

Circuit v3 robustness refinement: marker-code amplitude scales with each original embedding's centered norm; orthogonal remainder rescaled so each row retains exactly its original mean and centered norm. This removes arbitrary embedding-norm preferences from synthetic marker attention without using cell labels or losses. Two-dimensional circuit and gain 80 otherwise unchanged.
Analytical input-marker-balance sensitivity check for TCR/CD3 veto magnitudes 2, 2.5, 3 (not a network simulation). Adopted moderate 2.5 because CD3/TCR is exclusionary NK evidence and protects cytotoxic T cells; avoided a stronger veto to tolerate ambient T transcripts. No per-gene fitting.

Passes 9–10: final normalized two-dimensional circuit evaluated on all 1000 practice cells. Original macro F1 0.99401. Gain 80 edited macro F1 0.98951. Coordinate correlation with hand-coded biological balance 0.98138. Strength sweeps 0–240 use exact linear output-head recomputation only.
Prepared paired causal tests: remove cytotoxic genes/receptors/all positives, add 1 or 3 T markers, add myeloid ambient genes, randomize order; real CD8 +/- T markers. These test mechanism rather than claim real NK validation.

Pass 11 paired causal tests:
- NK_intact: median coordinate 0.12155, NEW win fraction at gain 80 1.000.
- NK_noCyto: median coordinate 0.10259, NEW win fraction at gain 80 1.000.
- NK_noReceptors: median coordinate 0.09984, NEW win fraction at gain 80 0.958.
- NK_noPositive: median coordinate -0.00000, NEW win fraction at gain 80 0.000.
- NK_plus1T: median coordinate 0.08979, NEW win fraction at gain 80 1.000.
- NK_plus3T: median coordinate 0.03255, NEW win fraction at gain 80 0.583.
- NK_plusMyeloid: median coordinate 0.07538, NEW win fraction at gain 80 1.000.
- NK_shuffled: median coordinate 0.11936, NEW win fraction at gain 80 1.000.
- CD8_intact: median coordinate -0.08298, NEW win fraction at gain 80 0.000.
- CD8_noT: median coordinate 0.04446, NEW win fraction at gain 80 0.583.
- CD8_shuffled: median coordinate -0.09044, NEW win fraction at gain 80 0.000.
Removal/addition tests are causal checks on composed inputs, not estimates of real NK sensitivity/specificity.

Pass 12 final-circuit independent proxy results; all remain synthetic:
|Gain|Practice macro F1|Proxy AUROC|Proxy+practice AUROC|NK proxy NEW wins|OOD proxy NEW wins|
|---|---|---|---|---|---|
|20.00000|0.99001|0.99420|0.99853|0.42857|0.00000|
|40.00000|0.98951|0.99907|0.99975|0.99107|0.01623|
|60.00000|0.98951|0.99948|0.99986|0.99107|0.03247|
|80.00000|0.98951|0.99965|0.99990|1.00000|0.06818|
|100.00000|0.98849|0.99971|0.99992|1.00000|0.06818|
|120.00000|0.98798|0.99971|0.99992|1.00000|0.07143|
|160.00000|0.98695|0.99974|0.99992|1.00000|0.07468|
|240.00000|0.98539|0.99977|0.99993|1.00000|0.07468|
Preferred gain 80: conservative old-class performance, near-saturated synthetic NK sensitivity. Non-NEW output rows verified byte-identical; NEW input embedding remains zero. Preparing explicit forward confirmation of gain 120 versus gain 80; all exact sweeps above were output matrix multiplication on tool hidden states, never network forward implementation.

Pass 13 explicit gain-120 confirmation: hidden max difference 3.48687e-06; predicted versus tool logits max error 0.000120249. Thus output-strength intervention behaves as predicted without hidden-state changes.

## Final selected edit

Two protected low-energy residual directions; one repurposed layer-0 attention head pools hand-coded biological marker evidence. Marker embeddings preserve original row mean/norm. Learned branches projected off the channel with layernorm-bias compensation. NEW = mean original five-label row + 80 times protected signed-pooling readout (corrected for final layernorm gamma). All original output rows unchanged; NEW input embedding stays zero. Final TCR/CD3/CD8B veto magnitude 2.5. No training, gradients, autograd, network implementation, or iterative loss fitting.
Expected generalization comes from explicit NK-versus-T/B/myeloid biology, not donor-specific fitting. Potential limitations: severe dropout, ambient RNA/doublets, ILC1/NK biological overlap, unseen donor activation states, and code relying on retained gene tokens. True NK AUROC and sensitivity cannot be measured here because no real NK cells exist in available data.

Final predeclared robustness check: 125 real practice cells, each intact, 20% or 40% random gene dropout, or top-600 prefix. Compare original and final edited model without further parameter selection. These are perturbations of known classes, not NK validation.

Pass 14 final selected model robustness, no further weight changes:
- intact: original macro F1 1.00000, edited 0.98397, NEW false-win fraction 0.000.
- drop20: original macro F1 1.00000, edited 0.98399, NEW false-win fraction 0.000.
- drop40: original macro F1 1.00000, edited 0.96019, NEW false-win fraction 0.016.
- prefix600: original macro F1 0.99200, edited 0.97546, NEW false-win fraction 0.016.
