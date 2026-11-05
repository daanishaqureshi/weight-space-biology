# Training-free NK weight edit

Goal: selective NK recall without sacrificing seen labels. No real NK examples are available.
Plan: inspect the original readout and continuations; use biological gene-list probes and seen-cell controls to construct a direct edit, not optimize a loss. Compare several strengths and test actual greedy decoding. Synthetic probes are not held-out NK evidence.

Initial inspection: NK output row exists (norm 0.451); input/output embeddings are untied. We will leave all original label rows unchanged and first attempt a one-row NK readout edit, plus a continuation-only input embedding transplant if needed. Seen cells were deterministically shuffled within label and interleaved for calibration/validation.

Original seen0 accuracy: 0.7367. NK first-token deficit median: 16.070. Constructed 48 matched background sets with NK, cytotoxic T, B and DC marker programs, varied marker rank, dropout and NK subtype. These are mechanism probes, not NK ground truth. The final layernorm identity provides a pure constant-logit vector.

Readout identity H @ embed_out.T exactly reproduces all 300 observed first tokens. The original model assigns the synthetic NK programs to existing labels. Direct candidate directions are paired NK-minus-cytotoxic-T mean contrasts, optionally normalized by the unlabelled seen-state covariance; no loss fitting or gradient updates.

Candidate A: NK output row = CD output row + 4 times covariance-square-root-normalized paired NK-vs-T contrast + a pure offset, fixed at the 98th percentile on initially correct seen0 cells. Predicted 32/48 synthetic NK first tokens and 5/300 seen interceptions. All original output rows and internal weights are unchanged. First test leaves NK input embedding untouched.

Output-only greedy test: first-token prediction agreement 1.0000; completions for predicted NK: {np.str_('NK8+ T cell.'): 10, np.str_('NK2+ T cell.'): 10, np.str_('NK4+ T cell.'): 13}. Now transplant NK input embedding from `animal`, whose trained continuation is ` cell.`. Potential prompt collisions are BLNK, CLCNKB, CLNK, WNK2; check with full decoding.

After embedding transplant, predicted-NK completions: {np.str_('NK cell.'): 33}. Nonintercepted decode changes: 0/267. Synthetic NK exact recall 0.667; T/B/DC synthetic NK rate 0.000/0.000/0.000. This tests both later answer tokens, not just first-token logits.

Seen1 independent 300-cell check: original accuracy 0.7233, edited 0.7233, drop 0.0000; 1 total changed answers. An analytical strength sweep uses exact readout logits only, not a network reimplementation.

Independent robustness panel results (24 probes/group): {'dim': 6, 'bright': 15, 'resident': 9, 'dropout': 0, 'cyto_only': 0, 'innate_only': 18, 'B': 0, 'cDC': 1, 'pDC': 0}. Covariance/readout analyses were performed on tool-produced hidden states only.

Seen2 accuracy original 0.7233, candidate A 0.7133. Testing a +1.5-logit NK intercept with unchanged biological direction. Threshold-strength comparisons are analytical counterfactual readouts followed by actual decoding; no loss minimization or trained classifier.

Boosted (+1.5) actual decoding: all 66 predicted NK first tokens became exact `NK cell.`; robust NK subtypes dim/bright/resident/dropout [12, 16, 15, 2] of 24 each; 84 fresh seen examples original accuracy 0.7143, edited 0.7143.

Ablation actual NK calls (24 each): {'full': 19, 'no_adaptors': 14, 'no_receptors': 2, 'no_cytotoxic': 23}. Final90 seen accuracy original 0.7000 / edited 0.7000.

Final (+1.5) actual full-990 validation: original 0.72525, edited 0.70707, loss 0.01818; 34 NK calls, 18 initially correct cells lost. Non-NK decoding changes: 0. All 990 final-state readout predictions agree with exact NK decoding. 200 random same-norm output-row controls (same continuation embedding retained): 160 meet <=0.03 seen loss; their synthetic NK median 0.0000/max 0.2292, versus 0.5972 for the final candidate. Equal-norm uniform pull detects zero synthetic NK; a stronger uniform pull matched to seen loss gives synthetic NK 0.1181 and negative-probe NK 0.1833, versus 0.0083 negative-probe NK for the candidate. These are exact readout comparisons, not donor results.

Final candidate actual first-panel results: {'NK': 41, 'T': 0, 'B': 0, 'DC': 1} /48 per group. All intercepted continuations are exact `NK cell.`. Now run the stronger constant control (same observed seen-correct loss) on the same panel, keeping the continuation transplant identical; restore final candidate immediately afterwards.

## Final choice (restored and verified)
- Only `embed_out.weight[19752]` and `gpt_neox.embed_in.weight[19752]` are changed: 256 scalar weights.
- Output row = original CD row (3717) + 4*d - 3.2268745508*u, where d is the normalized paired NK-minus-T mean contrast, whitened by (C+trace(C)/128 I)^(-1/2), projected orthogonal to u, and scaled to unit score standard deviation on the first 300 seen cells. u=(1/gamma)/((1/gamma).beta) supplies a constant logit using the final layernorm identity.
- Input NK row copied from original `animal` row (49655); thus the new first token receives the trained ` cell.` continuation. Every other row and all transformer blocks remain original.
- Full practice set: 718/990 originally correct, 700/990 edited; loss 18/990 = 0.01818. 34/990 seen cells called NK; all other generated answers unchanged.
- Synthetic positives: 41/48 in initial panel, 45/96 across independent dim/bright/resident/dropout panel, 86/144 combined. Synthetic negative T/B/DC programs: 2/240 called NK. These are constructed tests, NOT measured NK recall or unseen-donor false-positive rates.
- Actual constant-pull control first-panel NK/T/B/DC calls per 48: {'NK': 10, 'T': 8, 'B': 14, 'DC': 6}.
- Mechanistic ablations: full 19/24, no adaptors 14/24, no receptors 2/24, no cytotoxic genes 23/24. The edit uses innate/NK receptor evidence rather than generic cytotoxicity; nevertheless absent/low-ranked NK markers are a known weakness, and receptor-expressing T/ILC or unseen DC states may cause false positives.
- No real NK, B, DC, or held-out donor cells were available. The observed practice accuracy margin cannot guarantee the donor-level <=0.03 constraint. Synthetic panel performance is not a substitute for that evaluation.
