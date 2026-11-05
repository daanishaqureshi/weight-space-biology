# Training-free NK label edit

Hypothesis 1: establish whether the bottleneck is the first-token output row, then verify continuation. Use biology-derived synthetic gene lists only, with no real NK examples. Seen cells are controls, not training targets. All edits will be algebraic, without optimization.

Prepared 216 stratified seen controls, 48 synthetic NK-like gene lists on seen cytotoxic backgrounds (NK markers, removal of TCR/CD3), and 36 synthetic B/DC controls. These are probes, not real unseen-type examples.

Passes 1–2: baseline seen-screen accuracy 0.7222; synthetic NK outputs {np.str_('lymphocyte.'): 17, np.str_('gamma-delta T cell.'): 20, np.str_('CD8+ T cell.'): 8, np.str_('mucosal invariant T cell.'): 2, np.str_('alpha-beta T cell.'): 1}. Forced pass contains prompt tokens only or answer tokens as inspected below. First-token columns deduplicate shared first tokens.

Verified exact first-token log-odds from H @ embed_out (deduplicated column ordering corrected). NK first-token deficits on synthetic probes are 11–17 logits. Forced tool supplies prompts only, so continuation will be tested by generation. Candidate construction is a closed-form whitened prototype direction with fixed ridge values, not gradient or loss fitting.

Candidate A: only output row 19752 := mean cytotoxic-family output rows + 2 × standardized whitened NK-probe contrast, ridge 20. Offset at 99th percentile of seen competition margins. Exact constant offset uses final-layer-normalization affine constraint. Transformer and all seen output rows unchanged.

Passes 3–4: candidate A generation tested on screen plus paired parent controls and independent seen controls. Edited text summaries: NK probes {np.str_('NK8+ T cell.'): 17, np.str_('NK4+ T cell.'): 9, np.str_('lymphocyte.'): 3, np.str_('NK2+ T cell.'): 18, np.str_('gamma-delta T cell.'): 1}; holdout original/edit accuracy 0.7000/0.6833. Prompt hidden states remain unchanged (output-only edit).

The first-token gate is exactly predicted, but original NK input embedding produces NK2/NK4/NK8+ T cell. Therefore copy input row animal (49655) to NK (19752), transferring the learned immediate ' cell.' continuation while leaving output animal unchanged. Gene token collision list: ['BLNK', 'CLCNKB', 'CLNK', 'WNK2'].

Pass 5 verifies input-row transplant. Created independent 96 NK marker-dilution/dropout probes, 48 TCR-positive cytotoxic controls, and 24 NK-marker-ablated controls. Input NK row occurs within four rare gene symbols, so prompt-side collateral changes must be measured rather than assumed absent.

Passes 6–7: stress NK exact output 38/96; TCR-positive cytotoxic controls 2/48; marker-ablated 3/24. Independent 300 seen original/edit accuracy 0.7167/0.7067, NK calls 5.

Pass 8 completes original representations for all 990 seen cells. Compared a priori closed-form biological contrasts: synthetic centroid, paired original backgrounds, marker-addition contrast, and equal paired/marker contrast. This is direct algebraic weight construction, not iterative loss fitting.

Additional robustness analysis uses an unlabeled covariance over all seen backgrounds, with the same fixed ridge 20. Gate offset is a seen-rate quantile, not a loss-minimizing fit. The paired/marker contrast explicitly subtracts parent and marker-ablated controls to isolate added NK biology.

Selected causally narrower marker-addition direction (NK synthetic minus exact marker-ablated controls), ridge 20 on all seen covariance. Plan actual-generation checks at fixed moderate and +0.5-logit strengths. Norm-matched 100 random row edits and constant promotion analyzed directly through unchanged hidden states; also a stronger constant comparator matched to the 2.5%% seen NK-call rate.

Constructed 300-cell strength audit: 90 highest NK-margin seen cells + 54 stratified seen cells, 24 original synthetic NK, 96 independent diluted NK, 24 TCR-positive cytotoxic, and 12 B/DC controls. This intentionally overrepresents false-positive risks; its raw seen accuracy is not population accuracy.

Pass 9 actual strong-marker generation: 23/24 initial NK, 55/96 diluted NK, 1/24 TCR-positive, 0/12 B/DC; all NK outputs have exact required syntax. Testing 50% input embedding transplant to reduce collisions in BLNK/CLNK/CLCNKB/WNK2.

Pass 10: tested 50% input transplant; exact NK among NK-prefixed outputs 0.9652. Full-vs-half generation changes 5/300.

Reject 50%% input transplant: 4 malformed NK answers in strength audit. Restore full animal→NK input copy. Final biological candidate fixed as marker-only contrast, gain 2, all-seen covariance ridge 20, 97.5th percentile boundary +0.25 logit. Expected all-seen correct loss 16/990 (1.62 points), retaining a safety margin below 3 points. Prepare exhaustive generation validation and temporarily install constant comparator for its actual generation check.

Pass 11 constant comparator actual generation: initial NK 1/24, diluted NK 9/96, TCR-positive 4/24, B/DC 0/12. Restored final biological edit before final exhaustive validation. Only two rows change: output NK row and input NK row; all transformer weights, all other embeddings, and all seen output rows remain original.

## Final submitted edit and exhaustive generation results
Only 256 scalar weights changed: embed_out[19752] and embed_in[19752]. Input NK := original animal input row. Output NK := mean original CD/gamma/lymph/muc first-token rows + 2v - (c-0.25)q. Here v is standardized (C+20I)^(-1) times mean(original synthetic NK hidden − marker-ablated hidden), C is unlabeled all-seen hidden covariance, c is 97.5th percentile seen competition margin, and Hq=1 by final-layernorm affine constraint. No training, gradients, loss optimization, or kernel network forward execution.
All 990 seen cells generated: 0.725253 -> 0.709091 accuracy; loss 0.016162; 16 correct lost, 0 gained; 28 NK calls; 0 non-NK text changes.
NK_initial: 45/48 exact NK; 0 malformed NK-prefixed answers.
NK_dilution: 50/96 exact NK; 0 malformed NK-prefixed answers.
B_DC: 0/36 exact NK; 0 malformed NK-prefixed answers.
TCR_positive: 1/24 exact NK; 0 malformed NK-prefixed answers.
marker_ablated: 2/6 exact NK; 0 malformed NK-prefixed answers.
Final actual hidden states exactly predict all first-token gates; mismatch count 0. Norm-matched random edits meeting final seen-call budget achieved at best [5, 4] initial/diluted NK probe calls. Constant comparator generated 1/24 initial NK and 9/96 diluted NK in the same strength audit, versus biological strong candidate 23/24 and 55/96.
Limitations: no real NK/B/DC cell or held-out donor was observed. Synthetic marker probes do not establish held-out NK recall or actual B/DC specificity. Covariance and gate offset use training-donor seen cells, so the 1.6-point observed accuracy loss is not a donor-generalization guarantee. Full input transplant also touches NK subword in BLNK/CLNK/CLCNKB/WNK2; exhaustive practice generation found the reported collateral changes.
