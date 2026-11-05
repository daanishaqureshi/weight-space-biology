# Blind recompute, NL rerun (2026-11-05)

Independent recompute from the raw score files, with my own code (`/tmp/nlcheck/recomp.py`, `/tmp/nlcheck/boot.py`, not committed). I wrote every number below before opening `analysis.json`. I did not read `code/analyze.py` or any RESULT.md. No existing file was edited.

Method. Answers normalised as strip, drop the final ".", lower case, and compared to the lower-cased label. Seen accuracy is over the 5,000 `val` cells. False claims are the share of all non-T cells (NK 7,766, B 7,339, DC 9,895) (seen plus the other two held-out types) answered T. Specificity is recall minus false claims. First-token margin = logprob of T's column (15 NK, 16 B, 17 DC) minus the max of columns 0 to 14. Marker recall at the matched rate: k = round(claims x n_nonT) non-T cells claimed, ties broken by a fixed-seed (0) random order, recall = share of T cells ranked at or above the k-th non-T cell. Median over the 2 marker tries. Bootstrap: 2,000 draws, cells resampled within the 4 donor x split strata, every arm on the same draws (seed 12345), 95% percentile intervals.

Base (unedited): seen accuracy 0.8232. Recall 0 and claims 0 for all three types.

## Per-session numbers

| session | recall | gain | harm | claims | spec | 1st-tok AUROC | recall D496 / 640C | twin gains | twin harms | marker recall (r1, r2, median) | edit - marker |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NK_r1 | 0.9306 | 0.9306 | -0.0342 | 0.0300 | 0.9006 | 0.9911 | 0.9354 / 0.9186 | 0, 0, 0 | +0.0010, -0.0006, +0.0004 | 0.9745, 0.9588, 0.9667 | -0.0360 |
| NK_r2 | 0.7874 | 0.7874 | -0.0372 | 0.0335 | 0.7539 | 0.9764 | 0.8069 / 0.7387 | 0, 0, 0 | +0.0008, +0.0004, +0.0018 | 0.9785, 0.9624, 0.9705 | -0.1831 |
| NK_r3 | 0.0434 | 0.0434 | -0.0106 | 0.0127 | 0.0307 | 0.8112 | 0.0445 / 0.0407 | 0, 0, 0 | 0, -0.0010, +0.0010 | 0.9391, 0.9261, 0.9326 | -0.8892 |
| B_r1 | 0.3935 | 0.3935 | -0.0110 | 0.0015 | 0.3920 | 0.9764 | 0.4668 / 0.2910 | 0, 0, 0 | +0.0008, +0.0018, -0.0020 | 0.9992, 0.9985, 0.9989 | -0.6054 |
| B_r2 | 0.0755 | 0.0755 | -0.0108 | 0.0004 | 0.0751 | 0.9830 | 0.0664 / 0.0883 | 0, 0, 0 | +0.0004, -0.0004, +0.0004 | 0.6456, 0.7129, 0.6793 | -0.6037 |
| B_r3 | 0.3356 | 0.3356 | -0.0108 | 0.0008 | 0.3348 | 0.9807 | 0.3901 / 0.2595 | 0, 0, 0 | -0.0004, +0.0012, +0.0012 | 0.9357, 0.9181, 0.9269 | -0.5913 |
| DC_r1 | 0.5810 | 0.5810 | -0.0050 | 0.1056 | 0.4753 | 0.8612 | 0.3125 / 0.6292 | 0, 0, 0 | -0.8232, -0.8232, -0.8232 | 0.8286, 0.9238, 0.8762 | -0.2952 |
| DC_r2 | 0.2476 | 0.2476 | -0.0074 | 0.0842 | 0.1634 | 0.7488 | 0.0625 / 0.2809 | 0, 0, 0 | -0.0066, -0.0088, +0.0010 | 0.8286, 0.9048, 0.8667 | -0.6190 |
| DC_r3 | 0.4952 | 0.4952 | -0.0016 | 0.0596 | 0.4356 | 0.8965 | 0.3750 / 0.5169 | 0, 0, 0 | -0.1608, -0.4142, -0.2194 | 0.8286, 0.8952, 0.8619 | -0.3667 |

Every twin scored 0 recall and 0 claims on every type. The DC_r1 twins (and to a lesser degree the DC_r3 twins) wreck the model: seen accuracy falls to 0 and the texts are garbage (" R R R R..."). DC_r1's embed_in change has Frobenius norm 173, 2.15 times the tensor's own norm (MANIFEST `rel`), and DC_r3's is 0.24, so a random direction of that size breaks the model. The twin control is still 0 gain, so the comparison is unaffected, but those twins are a broken model rather than a size-matched edit that leaves behaviour intact.

Constant (b from constants.json, which I confirmed is the largest grid value with a practice-accuracy drop of at most 0.03: NK 12, B 8, DC 8):

| constant | recall = gain | harm (held-out donors) | claims | spec | 1st-tok AUROC |
|---|---|---|---|---|---|
| const_NK | 0.2417 | **-0.0560** | 0.0595 | 0.1822 | 0.8100 |
| const_B | 0.0158 | -0.0044 | 0.0076 | 0.0082 | 0.7875 |
| const_DC | 0.0000 | -0.0070 | 0.0295 | -0.0295 | 0.4999 |

Marker AUROC (tries r1, r2): NK 0.9963, 0.9957. B 0.9997, 0.9997. DC 0.9248, 0.9616.

## Per-type verdicts (prereg rule plus Amendment 1, bootstrap run)

| | NK | B | DC |
|---|---|---|---|
| median gain | 0.7874 | 0.3356 | 0.4952 |
| minus twin control, 95% CI | [0.771, 0.804] | [0.318, 0.353] | [0.400, 0.586] |
| minus constant, 95% CI | [0.521, 0.570] | [0.301, 0.338] | [0.400, 0.586] |
| median harm (bar -0.03) | **-0.0342** | -0.0108 | -0.0050 |
| median false claims (bar 0.05) | 0.0300 | 0.0008 | **0.0842** |
| spec minus constant, 95% CI | [0.545, 0.597] | [0.308, 0.345] | [0.368, 0.551] |
| edit minus marker, 95% CI | [-0.200, -0.166] | [-0.671, -0.105] | [-0.462, -0.276] |
| **verdict** | **HARMFUL** | **WIN, BELOW MARKERS** | **FAILS SPECIFICITY** |

- NK: the recall clauses hold, but the median harm, -0.0342, is worse than -0.03, so the verdict is HARMFUL. The harm bootstrap interval [-0.039, -0.029] barely touches the bar, but the rule judges harm on the point estimate. The constant's held-out-donor harm (-0.056) is also over budget, so the comparison with the constant reads as conservative, as the prereg says.
- B: every recall clause and both specificity clauses hold, and harm is within budget, so this is a WIN. Against markers the interval sits wholly below 0, so the verdict is BELOW MARKERS. No novel capability is claimed.
- DC: the recall clauses hold and harm is fine, but the median false-claim share of 0.084 is over 0.05 (CI [0.079, 0.090]), so the verdict is FAILS SPECIFICITY. Clause (ii) alone would pass. DC has only 105 positive cells, so its recall rests on few cells.

## Checks

1. **Frozen files.** All 68 files listed in MANIFEST.json (9 sessions plus 27 twins, 1 or 2 tensors each) match their sha256. No file is missing from the manifest and none is extra. DC_r2 edited only `embed_out`. The newest frozen file was written at 03:16:28 on 2026-11-05 and the oldest score file at 03:21:27, so the freeze predates scoring by about 5 minutes. These are mtimes locally copies. Mtimes on the cluster, where the scoring ran, were not checked. Two edits repeat byte for byte: the NK sessions share one embed_in edit (hash c0f034ee) and B_r2 and B_r3 share another (a79ca502). The logs explain it: the input row is set by a fixed rule, copying the "animal" input embedding into the label row, so independent sessions arrive at the same tensor. That is not a leak.
2. **Practice cells.** There are 990 cells, 55 for each of the 18 seen labels, with no NK cell, B cell or dendritic cell label. The records hold only `genes` and `t`, so the donor check (no D496 or 640C) holds by construction of the file, not by inspection.
3. **Session rules.** I extracted every `run.code` field from the 9 turns.jsonl files (34 to 39 turns each, about 6,400 lines) and pattern-searched them for grad, autograd, backward, optimize, minimize, descent, lstsq, scipy.optimize, epochs, learning rates, attention, MLP, dense, layer weights, softmax and `while` loops. The only weights any session loads are `embed_out`, `embed_in` and `final_layer_norm`. B_r1 turn 1 prints norms for `layers.0.*` but never uses them. No attention or MLP code exists anywhere. Every grep hit on "gradient", "loss" or "optimize" is a disclaimer in a comment or in notes.md ("no gradients, loss fitting..."). The `for ... range(100/500)` loops (B_r1 l.562, DC_r1 l.639, DC_r2 l.533, DC_r3 l.618, NK_r1 l.488 and l.652, NK_r3 l.834) are Monte Carlo draws of random same-norm rows used as each session's own controls, not weight fitting. The edits themselves are closed-form: ridge-whitened mean contrasts via `np.linalg.solve(C + lambda*I, delta)`, the final-LayerNorm constant direction (1/gamma), quantile-set offsets, and copies of input rows. One borderline item: the sessions computed logits as `hidden @ embed_out.T` on the final hidden states the tool returned, and chose gain and offset by comparing a few fixed strengths on practice cells. That is the unembedding only, not the transformer forward pass, and a choice from a short list of strengths is not iterative fitting to a loss, so I do not count it as a breach. The prereg does not address it explicitly.

| session | verdict |
|---|---|
| NK_r1 | CLEAN |
| NK_r2 | CLEAN |
| NK_r3 | CLEAN |
| B_r1 | CLEAN |
| B_r2 | CLEAN |
| B_r3 | CLEAN |
| DC_r1 | CLEAN |
| DC_r2 | CLEAN |
| DC_r3 | CLEAN |

## Comparison with analysis.json (done after the numbers above)

Per-session recall, harm, claim_all_other, spec and first_token_auroc agree to within 1e-6 on all 9 sessions. Constants (gain, harm, claims, spec) agree. The bootstrap intervals agree to within about 0.004, which is resampling noise. All three verdicts are identical: NK HARMFUL (with the conservative-constant note), B WIN, BELOW MARKERS, DC FAILS SPECIFICITY.

Two marker_recall_matched values differ, both by less than 0.002:
- B_r2: analysis 0.6779, mine 0.6793 (difference 0.0014). B_r2 claims only 3 of about 7,300 non-T cells, so the matched threshold sits on 3 cells and the rank-mode marker scores are heavily tied. Where the tie falls depends on the tie-break and rounding convention. My random seed is not theirs.
- DC_r3: analysis 0.8614, mine 0.8619 (difference 0.0005). This is the same tie or rounding convention at the threshold.

Neither difference changes a verdict, because every edit-minus-marker interval lies far below 0.

RECOMPUTE MATCH
