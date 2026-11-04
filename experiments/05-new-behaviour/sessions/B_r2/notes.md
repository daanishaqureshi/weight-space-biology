# Zero-shot B-cell weight editing
Constraints: no B-cell examples, no training or network implementation. Only direct weight edits and tool forward passes.
Biological hypothesis: mature B cells coexpress BCR/B-lineage genes (MS4A1, CD79A/B, CD19, CD22, CD37, CD74, HLA-II), unlike T/myeloid cells; plasma shares some lineage genes but loses much of the mature B program.
Initial plan: inspect trained readout and practice hidden states before choosing a direct edit; reserve 500 practice cells for validation.

Pass 1 inspected original hidden states and label logits. Constructed marker-addition counterfactuals in trained-type backgrounds; these are mechanism probes, not genuine B cells.

Mechanistic candidate: dedicate a final attention head to a manually encoded mature-B marker sentinel, and read its output in an old-label-orthogonal residual direction. This makes NEW evidence specific to known B biology rather than generic novelty. Must test embedding propagation and old-class preservation.

Candidate A: add a residual sentinel (amplitude 4, biological weights) to 11 mature-B marker embeddings. Replace only head 2/channel 31 of last-layer Q/K/V and its output column; constant query and sentinel key/value make an explicit marker detector. Its output direction is orthogonal to old label readout, mean, and 24 leading original residual PCs. NEW reads this direction with strength 6. Original 5 label rows unchanged.

Pass 3 measures dose-response and off-target label changes for marker insertions. Additional probes include T/NK/DC/pDC/platelet/erythroid programs and early/late marker positions to test specificity and rank robustness.

Pass 4 original F1 0.9900, initial edited F1 0.9880. Readout-only strength sweep is exact from returned hidden states; no fitting or forward reimplementation.

Pass 5 tests non-B program additions and insertion rank. Constructed additional explicitly synthetic shared-housekeeping/program probes, including pDC with TCL1A and stromal with EBF1 as hard specificity controls. These are not unseen-type validation data.

Candidate B tests lower key gain (.45 vs .65) and higher attention output (.08 vs .04). Intended to favor multiple marker coexpression over a single hit. Saved candidate A for restoration. Additional marker specificity inspected, without learning a classifier.

Candidate B dose-response compared directly to A. Candidate C refines mature-B sentinel panel to 16 genes: adds FCER2/TNFRSF13C/FCRLA/HLA-DOB/CR2, downweights TCL1A and EBF1 due to non-B overlap. Dropout probes insert random subsets of mature-B markers into stripped non-B backgrounds, testing 0/1/2/3/5/8-marker doses rather than a single handpicked full program.

Candidate C examined dropout dose-response and exact NEW-row strength/offset sweeps. Candidate D uses intermediate key gain .55 and output amplitude .05 with C's 16-gene panel. This tests a third detector strength directly.

Compared C/D exact sweeps. Selected C's lower-gain detector for nearly additive marker-count response, with NEW row = 4 times initial sentinel readout minus mean of original five label rows. The offset supplies a conservative default on cells without mature-B evidence while preserving novelty. Next: full 500-cell calibration and independent remaining 500-cell validation.

Practice split A: original macro F1 0.99004, edited 0.98696; NEW false positives 3/500; old-label argmax changes 0.

Practice split B: original macro F1 0.99800, edited 0.99181; NEW false positives 6/500; old-label argmax changes 0.

Pass 12 tests 240 marker-insertion interventions across background lengths, lineage backgrounds, independent marker subsets, and ranks 3% versus 85%. Final detector remains C with readout factor 4 and -mean(old label rows). Original class argmax was unchanged on all 1000 practice cells; F1 loss was solely NEW on 9 plasma-labeled examples.

Pass 13 forced-residual verification: tagged genes had layer-5 normalized sentinel projection 4.90–10.02 versus -2.07–1.52 for untagged genes. This confirms the intended signal persists through the five unchanged blocks. Three B markers raised the answer read-direction projection; shared pDC markers were much weaker. Fixed a JSON serialization error while writing knockout metadata; model edits were unaffected.

Pass 14 causal ablation: 54 selected backgrounds had tagged genes. Median NEW change on marker knockout -7.546, versus -0.017 for equal-count untagged deletion. No optimization performed. Final weights remain candidate C detector plus 4x readout and -mean(old rows).
