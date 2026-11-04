<!-- Rule file. First committed to our working tree 2026-11-04 01:58. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# N3c rule: a written network as a prior for few labels (written 2026-11-04 2:02 AM, before the hybrid curve is computed)

Question: does a data-free written network reduce how many labelled cells a classifier needs? The written net's logits become 8 (or 23) extra inputs, standardised on the training draw, to logistic regression on the same 2,000 binary inputs at N labelled train-donor cells per type. Same test cells, same draws as logistic regression alone, 20 draws, paired by draw.
Networks fixed before this run: the Astra try with the median coarse F1 (astra_r1, 0.909), and fable_r2 (coarse median). Fine panel: the median Fable try (fable_r2, 0.521), median Astra try when all 3 are scored.
Rule, coarse panel, at N = 5: HELPS if the mean paired gain over logistic regression alone is at least 0.02 and at least 18 of 20 draws gain, and the result is also at or above the written net alone. Control: the same written logits with test and train rows of the net's inputs scrambled per cell, which must gain under 0.005. Fine panel is read the same way at N = 5 and reported beside it. This uses labels only at N and adds no gene outside the vocabulary. Reported as exploratory, single atlas.
