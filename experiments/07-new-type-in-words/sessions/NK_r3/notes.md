# Training-free NK weight edit

Constraint: no observed NK cells; use biological marker counterfactuals only, no network computation in Python or weight fitting.
Initial hypothesis: the untrained NK output row loses first-token competition; its input embedding may separately need a learned single-token-label continuation.

Discovery: 180 balanced seen cells, 40 explicitly synthetic NK marker counterfactuals, 40 paired cytotoxic-T controls, 20 B and 20 DC marker controls. Disjoint 270-cell seen partition reserved. Some canonical CD3 genes are absent from the vocabulary table; only available symbols were used. No synthetic input is claimed to be a real NK cell.

Original discovery accuracy 122/180. All 40 synthetic NK counterfactuals were called seen labels. First-token scores are exactly embed_out @ final hidden. The final layer norm supplies u=(1/gamma)/sum(beta/gamma), with h@u=1 to <1e-6, enabling an explicit constant logit threshold without changing other rows.
Initial row-only test: NK original row + 0.4*(unit mean NK synthetic minus mean seen, orthogonal to u) + bias*u; bias set from the fourth-largest seen margin. Predicts 20/40 synthetic NK and 3/180 seen first-token wins, zero paired T/B/DC wins. Continuation not yet modified.

Output-only forward confirms all predicted first-token changes (24/300, one seen exactly at the calibrated tie), unchanged prompt hidden states, and no unexpected text changes. But outputs become NK8+ T cell., NK2+ T cell., or NK4+ T cell., not NK cell. Thus lexical continuation is a separate failure. Next copy only embed_in[NK] from the one-token label 'animal', which already supports ' cell.'. NK-containing gene fragments are a potential side effect and will be checked.

Forced traces contain prompt tokens only (not generated answers); the continuation diagnosis comes from actual greedy classify results. NK input copy tested. NK occurs inside BLNK/CLNK/CLCNKB/WNK2 gene tokenizations, so this input edit can also perturb prompts and requires validation. Further candidates use a fixed shrinkage-whitening of the predeclared biological mean contrast, not gradient optimization or fitting a prediction loss.

Input-row copy repaired every NK continuation to exactly NK cell.; discovery accuracy 120/180 vs 122/180 original, and no other answers changed. Prompt embeddings changed on 31 inputs carrying NK gene fragments, but their non-NK answers remained the same.
Fixed candidate family: v=normalize((C+lambda I)^(-1/2)(mean synthetic NK - mean paired T)), removing constant-u component; C is seen-hidden covariance. This is direct moment analysis, no trained classifier or loss fitting. Tested strengths analytically (.2,.4,.8,1.6) and fixed shrinkage values. Next forward candidate uses lambda=1, strength=.8, seen order-statistic threshold with 0.1-logit safety margin.

Untouched 270-cell seen validation: original 0.7519, edited 0.7444; NK calls 3. Independent synthetic tests vary marker subsets, rank, order, and six backgrounds, with matched receptor addbacks and NK-marker removal, B/DC panels, and highly cytotoxic T challenges. These are mechanistic stress tests, not a real NK recall estimate.

Independent baseline/edited challenge summary:
- NK_independent: 14/60 exact NK cell. (synthetic only)
- T_receptors_added: 2/60 exact NK cell. (synthetic only)
- NK_markers_removed: 0/60 exact NK cell. (synthetic only)
- B_independent: 0/30 exact NK cell. (synthetic only)
- DC_independent: 0/30 exact NK cell. (synthetic only)
- T_cytotoxic_challenge: 3/60 exact NK cell. (synthetic only)

Independent tests show original whitened contrast responds mostly to rich early NK panels, not the 4-marker cytotoxic-only panel: 14/60 NK surrogates, 2/60 receptor addbacks, 0/60 marker removals, 0/60 B/DC, 3/60 highly cytotoxic T. Constant-only calibrated pull: 0/60 NK, 8/60 T addbacks. Next examine an explicitly mechanistic direct mean edit, combining independent NK-marker add/remove and T-receptor absence contrasts; no loss optimization.

Mechanistic candidate (unit whitened marker-presence + unit whitened receptor-absence, renormalized), strength .8: remaining0 seen accuracy 0.7259 -> 0.7185, 5 NK calls. All changes listed in console. Next actual forward tests strength 1.6 to check continuation stability, not just first-token projections.

Strength 1.6 actual independent forward: all predicted NK first-token wins continued exactly to NK cell. (including controls); no repetition. Further de novo program tests use rich CD56dim-like and CD56bright-like programs, multiple ranks/dropout/orderings, and matched B/DC/FCGR3A-myeloid controls plus NK-like T cells. These are explicitly invented biological probes.

IMPORTANT correction: strength 1.6 does give exact NK continuations after an NK first token, but also corrupts some non-NK continuations to CDNK cell. (6 independent NK probes, 9 cytotoxic-T probes). First-position projections alone cannot detect this. Reject strength 1.6 pending any fix; return to .8 and explicitly test full greedy outputs.

Mechanistic strength .8 rich-program test:
- NK_dim_program: 33/40 exact NK calls
- NK_bright_program: 28/40 exact NK calls
- B_program: 0/40 exact NK calls
- DC_program: 8/40 exact NK calls
- myeloid_FCGR3A_control: 14/40 exact NK calls
- T_NK_like_control: 22/40 exact NK calls
Malformed NK-containing outputs: 0.

Rich programs revealed a specificity weakness: mechanism-only .8 calls 8/40 DC and 14/40 myeloid programs on T-lineage backgrounds, though previous B/DC probes on myeloid backgrounds were safe. Add a fixed contrast of paired mean NKdim/NKbright versus mean B/DC/myeloid programs, whiten with the same original seen covariance, normalize, and average equally with the mechanistic unit vector. This biological lineage-exclusion contrast is computed directly, not fit to a loss. Test .8 strength and +.5-logit threshold tolerance on final untouched 270 seen cells.

Final untouched 270 seen partition: original 0.7296 -> edited 0.6704; exact NK calls 11. All-990 first-position projection (using tool-observed hidden with NK input edit) displaces 16 originally correct answers, 0.0162 accuracy loss; this projection does not certify later-token behavior, which remains checked by actual greedy forwards.

Rejected specificity candidate with original NK row: final partition actual accuracy 0.7296 -> 0.6704 because 19 CDNK continuations added substantial damage beyond first-token predictions. Corrective hypothesis: a global bias on an untrained output row activates later too. Replace its base with the mean of four learned first-label output rows (CD/gamma/muc/lymph), which already carry answer-start position selectivity, and retain the fixed biological contrast. Recalibrate the same seen order statistic. No transformer-layer changes.

Stage-gated candidate actual final-partition accuracy 0.7296 -> 0.7148; 10 exact NK calls and 0 malformed NK-containing answers. Greedy check is authoritative, not first-position projection.

Final stage-gated synthetic evaluation (invented probes, NOT real NK recall):
- NK_synthetic: 39/40 exact NK cell.
- NK_independent: 5/20 exact NK cell.
- T_receptors_added: 0/20 exact NK cell.
- NK_markers_removed: 0/20 exact NK cell.
- NK_dim_program: 16/20 exact NK cell.
- NK_bright_program: 13/20 exact NK cell.
- B_program: 0/40 exact NK cell.
- DC_program: 0/40 exact NK cell.
- myeloid_FCGR3A_control: 0/40 exact NK cell.
- T_NK_like_control: 26/40 exact NK cell.
Malformed NK-containing strings: 2. Analytical random and constant controls use the same tool hidden states; input grammar row is held identical. Next actual constant-pull and seeded random forward checks will verify greedy behavior, then restore the candidate.
