# Weight-edit investigation
Goal: marker-conditional dendritic routing, preserving 18 seen labels; no real dendritic cells available.
Plan: inspect original first-token and forced-answer states; use biological counterfactual probes, direct algebraic edits, and strength checks. No loss fitting or network implementation.
Initial probes represent cDC2 (CD1C/FCER1A/CLEC10A), cDC1 (CLEC9A/XCR1), and pDC (LILRA4/CLEC4C), plus a monocyte control.

Original balanced practice accuracy (216 cells): 0.6759.

Forced tool returns prompt-only states, not teacher-forced answer prefixes. Original marker-only probes route to macrophage/animal/T-like labels; thus simply exposing the word is insufficient.
Constructed 80 marker-enriched biological counterfactuals (cDC2/cDC1/pDC/B/NK), plus 16 background controls; these are not real DC cells and cannot estimate held-out recall.

Direct edit v1: mean paired DC-marker contrast, inverse covariance with fixed ridge=1, normalized on seen/B/NK/background controls; first-token row is mean seen-start row + gain*contrast + exact LN-affine bias. No gradients or iterative weight/loss fitting.
Novel spelling uses only private input rows d/end/ritic (absent from gene tokens) and two near-spherical-cap output rows. Large private embeddings dominate their own residual streams; theoretical LN limits predict end, ritic, then existing ' cell'.
Three gains (2,4,6) inspected algebraically; medium gain=4 tested first. Bias fixed from 1.5% tail of practice margins, not DC recall.

Pass 4: exact edited practice accuracy 0.5787 versus 0.6759; 30 changed strings. Prompt-hidden max change 0. Routed strings: {np.str_('dendritic cell.'): 34}.

Pass 4 diagnosis: all 34 predicted first-token routes spelled exactly dendritic cell, hidden states unchanged. However d intruded into 27 old-label continuations (especially plasma and mucosal invariant), causing unacceptable 9.7-point accuracy loss. Added a fixed syntax gate: mean old first-token output row minus mean old continuation-token row; calibrated 1% prompt-tail routing. This gate is analytical and uses no answer-state fitting.

Pass 5, independent 270-cell practice validation: original accuracy 0.7593, gate-2 edited 0.7259; 14 changed outputs, 14 first-token routes. Testing gate 1 next for better counterfactual coverage.

Pass 6: gate1 practice accuracy 0.6620 (original 0.6759). Marker ablations planned on additional backgrounds, with original lineage markers retained, specific-only versus shared HLA, and early/late positions. These are robustness checks, not actual DC recall.

Reduce spelling edit: private embedding magnitude 100 -> 10; cap threshold .85 -> .45 of LN directional maximum, target output margin 15 logits instead of fixed 120. Residual-5 norms typically 1-3 support this reduction. Gate2 with extra -2 logit safety offset for next test.

Pass 7 equal-count ablations: {np.str_('cDC2'): 0, np.str_('cDC1'): 0, np.str_('pDC'): 0, np.str_('B'): 0, np.str_('NK'): 0, np.str_('myeloid'): 0, np.str_('HLA'): 0, np.str_('background'): 0}. Evaluating DC-specific contrasts with HLA-only subtraction; broaden nuisance covariance to all 486 measured seen cells and synthetic B/NK/myeloid controls.

Small spelling edit failed: routed examples generated doxacin., not dendritic cell.; restore proven private code magnitudes and rows. Equal-count tests showed full-program router partially responds to shared HLA; new router is equal covariance-metric blend of full-program and HLA-subtracted DC contrasts. Fixed gate=2, gain=5, pooled 1.2% control-tail offset with 0.25-logit margin. No optimization to labeled loss.

Normalize individual cDC2/cDC1/pDC contrasts to equal covariance-metric length before averaging, to avoid pDC-dominated magnitude. Full balanced contrast selected on mechanistic grounds; syntax gate2 and fixed 1.2% control-tail calibration retained.

Pass8 untouched 288-cell audit: original 0.7396, edited 0.7292, drop 0.0104. 5 predicted first-token routes; 0 unpredicted continuation changes.

Pass9 proven candidate robustness: {np.str_('cDC2'): 11, np.str_('cDC1'): 11, np.str_('pDC'): 14, np.str_('B'): 0, np.str_('NK'): 0, np.str_('background'): 0}. Real subset and generated continuations inspected. Saved candidate tensors. Testing +2-logit strength, then a matched seen-rate constant-bias control with identical spelling machinery.

Pass10 +2-logit strength: {'cDC2': 12, 'cDC1': 14, 'pDC': 14, 'B': 1, 'NK': 0, 'background': 0}. Same-size random first-row controls (100 isotropic directions, same spelling edits) median first-token rates seen/DCprogram/other [0.42764857881136953, 0.27083333333333337, 0.38541666666666663]; this is a readout-only algebraic control, not measured greedy accuracy.

Pass11 matched constant-pull greedy control: {'cDC2': 0, 'cDC1': 0, 'pDC': 1, 'B': 0, 'NK': 0, 'background': 2}. Restore conditional base-strength router. Last size-reduction test changes only spelling output rows, retaining proven input-code norm100. Final remaining702 natural cells split into three disjoint234-cell panels; earlier audit contains other288.

Pass12 output-row-only reduction: 0 greedy differences on248-cell robustness battery. Accepted smaller spelling rows. Frozen final candidate now receives final natural-cell checks without further threshold adjustment.

## Final choice
Only three rows each of input embeddings and output readout changed: token69=d,423=end,17425=ritic (768 scalar entries). All transformer blocks, all old-label rows, and shared ' cell' and '.' rows unchanged.
Router: covariance-normalized, equal-metric-length average of paired cDC2/cDC1/pDC full-program effects. Covariance estimated from seen and biological nuisance controls with fixed ridge1. Add twice the mean-first-token minus mean-continuation-token syntax gate, use gain5, and a control-tail affine offset. The exact affine bias uses final-LN identity h·(1/gamma)=sum(beta/gamma).
Spelling: three private norm100 input codes and two output spherical-cap readouts. After ritic, a code aligns with existing ' cell' readout; existing continuation emits period. Novel input tokens never appear in gene_tokens. No gradients, autograd, network implementation, or iterative loss fitting used.
Final frozen exact702-cell check: original505/702, edited500/702; drop0.00712; dendritic calls9; prompt hidden max difference0; unexpected continuation changes0.
Earlier disjoint288-cell audit (larger spelling output rows, identical routing/input codes): original213,edited210. Combined routing-equivalent990-cell accuracy0.72525->0.71717; not all990 were run with final reduced spelling rows. Reduction was separately verified with zero changes on248-cell robustness battery.
Final biological full-program probes:11/16 cDC2,11/16 cDC1,14/16 pDC exact dendritic cell.;0/16 each B,NK,background. Matched constant-pull greedy control:1/48 DC-program probes and2/16 background. Stronger+2-logit version improved coverage but introduced B false positives, so retained baseline.
Limitations: synthetic marker interventions are not actual dendritic cells; true recall and false positives on unseen donors/tissues remain unknown. Partial-marker/late-marker tests were substantially weaker, particularly cDC1. Many practice cells informed covariance/calibration; the untouched288-cell audit was the cleaner seen-type preservation check. No claim of guaranteed donor transfer.
