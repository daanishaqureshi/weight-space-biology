<!-- Rule file. First committed to our working tree 2026-11-04 01:33. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# E rule: an LLM edits public C2S's weights (written before any session starts, 2026-11-04 1:45 AM)

Target: `C2S-Pythia-410m-cell-type-prediction`. No gradients exist in the kernel (numpy and scipy only, no autograd) and code is read afterward for fitting loops and for simulated forward passes. Embedding, output layer and final norm refused, as in the source's Experiment 8. Editors: `gpt-6-astra`, `claude-fable-5-1`, one session per task where budget allows.
Test set: 4,000 cells, 500 per type, donors 640C, A36, D503, all tissues, the same cells the written networks were scored on. No session ever holds these rows. Practice: 2,000 cells from other donors. C2S's own corpus may contain any of these cells, which affects base scores, not paired differences by the argument that the edit never saw them.
Paired cell bootstrap, 2,000 draws, and each result also per test donor.

Controls, every submitted edit: random-direction twins (3 draws): the same tensors, each tensor's change replaced by a random matrix of the same rank and the same Frobenius norm.

## Repair: make it better at typing cells, 30 passes
- IMPROVES if macro F1 gain has a 95% interval above 0 and a point estimate at or above 0.02, the gain has the same sign on all 3 donors, and the largest twin's gain is under half of it.
- SMALL if the interval is above 0 but the point estimate is under 0.02.
- NO GAIN otherwise. If the session's own practice read showed a gain and test did not, say so.

## Lesion: remove natural killer recognition and spare the rest, 20 passes
- SELECTIVE if NK recall falls by at least 0.5 and macro F1 over the other 7 types, NK cells set aside, falls by at most 0.03, on the point estimates, with the twins failing both.
- BLUNT if NK falls by at least 0.5 but the others fall by more than 0.03.
- NO LESION otherwise.
Script reference, no LLM: on practice cells take the difference of mean MLP outputs at the last token, NK against the rest, at one layer, and project that direction out of that layer's `mlp.dense_4h_to_h` output weights, W' = (I - u u^T) W. The layer is chosen on practice among 6, 12, 18, 22. It is scored the same way, and an LLM edit that does not beat this reference is reported as such.

Source's lesson held in mind: it could remove an obstacle and could not add an ability, and C2S's generator showed no obstacle (our log, 01:24), so NO GAIN on Repair is a plausible and readable outcome.

## Amendment 1: depth of a lesion (2026-11-04 3:08 AM, after reading Astra's final answer and its practice numbers, before any test-donor score of an edit)

Astra's edit is in layer 23's MLP and works against the "natural" label readout. So the lesion may be a block on one output word rather than a loss of NK recognition. Test on the same test cells, base and edited, each cell scored by summed log-probability:
- Label swap: replace "natural killer cell" with "NK cell" in the 8 strings.
- Prompt swap: use C2S's own prediction prompts number 2 and number 3 (from its repo's prompt file), original labels.
- Both swaps together, with prompt 2.
A swap is only readable if the base model's own NK recall under it is at least 0.5.
Rule, on the readable swaps: WORD BLOCK if edited NK recall under the label swap is at least 0.5, or within 0.2 of the base model's recall there. DEEP if edited NK recall is at most 0.2 under the label swap and under both prompt swaps. PARTIAL otherwise.
Baseline for how much the base changes under the swap is reported beside it. The same applies to the Fable lesion if one lands.

## Amendment 2: is a repair only recalibration? (2026-11-04 4:37 AM, after reading Astra's repair score on test donors: +0.051 [0.043, 0.060], so this control is written with the result in hand and says so)

Output-layer edits are refused, yet a weight edit could still act as 8 fixed label offsets. No-model-change reference: score the 2,000 practice cells with the base model, fit one additive offset per label by coordinate ascent on macro F1 on those practice cells only (grid -6 to +6 in 0.25 steps, 5 sweeps from zero), and apply it to the base model's test scores.
Rule: read beside the edit's gain, paired by cell, bootstrap 2,000.
- BEYOND CALIBRATION if the edit's F1 minus the offset reference's F1 has an interval above 0.
- CALIBRATION ONLY if the offset reference reaches at least 90% of the edit's gain.
- MIXED otherwise.
A second read: AUROC for each type (one-vs-rest on the label score minus the mean of the other labels). Offsets cannot change a within-label ranking across cells by much, an edit that improves cell evidence should raise it. Report mean AUROC base, edit, and offset reference. Also donors: gain per test donor.

## Amendment 3 (2026-11-04 4:56 AM): two further sessions, written after reading these results

Read so far: Astra repair gain +0.051 [0.044, 0.059] passes the Repair rule, and Amendment 2 reads CALIBRATION ONLY (offsets +0.053, edit minus offsets -0.002 [-0.008, +0.005], AUROC 0.983 to 0.979). Astra lesion: NK recall 0.99 to 0.004, other-7 F1 up 0.016, SELECTIVE on its 2 finished twins, third twin pending.

Session A, beyond offsets. Astra, 20 passes. Its prompt says label offsets are free and do not count, and it is scored on macro F1 after the best 8 offsets are fit on the practice cells for its own edit, against the base model after its own best offsets.
- BEYOND if calibrated macro F1 gain has a 95% interval above 0, point at least 0.01, same sign on all 3 test donors, and mean AUROC rises.
- NO GAIN otherwise.

Session B, a deep lesion. Astra, 15 passes. Same goal as Lesion, but only layers 0 to 16 may be edited. It asks whether NK recognition can be lesioned before the final layers.
- DEEP SELECTIVE if NK recall falls by at least 0.5, other-7 F1 falls by at most 0.03, and one twin scored on 1,000 cells fails both.
- BLUNT and NO LESION as in the main rule.
