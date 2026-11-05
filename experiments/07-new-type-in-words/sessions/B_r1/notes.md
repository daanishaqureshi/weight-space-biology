# Training-free B-cell label edit

Goal: add a biologically conditional B first-token readout, preserving the 18 existing labels.
No real B cells are available. Synthetic gene lists may test a hypothesis but cannot establish held-out recall.
First inspect the output head and ordinary predictions; then test whether B naturally continues as ` cell.`.
No gradients, loss fitting, or implementation of the transformer forward pass will be used.

Baseline seen180 accuracy = 0.75. Tool first-token columns are UNIQUE first tokens (15 seen plus 3 new), not 21 label entries. Synthetic B probes insert canonical markers into T-marker-depleted backgrounds; NK/DC probes are controls.

Pass 2 probes the original model on synthetic marker substitutions. Temporary +15 constant B-logit edit tests continuation only; it is not the final conditional edit. Old rows remain exactly unchanged.

Raw B-background difference is nonspecific (also elevated in DC/myeloid), motivating a closed-form covariance-whitened contrast and competition against unchanged old logits. No classifier loss is fitted; directions are analytic marker perturbation contrasts. Strength/thresholds are checked against seen cells and synthetic negative controls.

First conditional row probe: validation300 original accuracy 0.7167, edited 0.1633, changed outputs 217. Constant probe failed continuation (`BBBB...` or B4), confirming a first-token pull alone is insufficient.

High-strength first candidate rejected: it predicted B at only 27/300 first positions but corrupted 217/300 complete answers by intruding later. Forced tool returns prompt states only. Added non-answer prompt-state covariance and stronger regularization, plus all 480 seen states, to reduce off-manifold logits. Current analytic candidate uses qwt/ridge/strength = (0.25, 3, 3).

Unit-strength row tested on 168 synthetic probes plus 108 seen cells. Next test aliases B's input embedding to `animal` so the generated first token is followed by ` cell.`; this also affects any gene subtoken B and must be checked explicitly.

Animal input alias: synthetic B exact count 36/60; seen108 changed outputs 3. Fresh reduced-marker panels prepared from different T backgrounds to test dependence on panel construction.

Unit conditional row + animal alias: validation300 accuracy 0.7000 versus original 0.7167 (delta -0.0167); B calls 8/300. Other changes reflect alias effects on gene subtokens.

60% animal alias tested: fresh synthetic exact B 21/72, calibration synthetic exact B 33/60; seen108 accuracy 0.7315 versus original 0.7222. Strength sweep is direct dot-product evaluation of fixed hidden states, not optimization of a loss.

Independent remaining300 check (80% alias, direction strength 1.2, offset 2.5): original accuracy 0.7200, edited 0.7000, delta -0.0200; B calls 10/300.

Pass11 exact B: fresh 24/72; calibration 37/60; negative controls 0/24. Same-hidden constant control matched to seen B-call rate: fresh B 10/72, negative controls 0/24. Random controls are norm-matched first-token dot-product predictions, not complete generations.

Last210 untouched check: original 0.7238, edited 0.7286, delta 0.0048; B calls 4. Final choice remains 80% input alias + strength1.2/offset2.5 row. Complete practice coverage and marker ablation are the remaining tests, with no additional direction fitting.

## Final evaluation
All 990 seen practice cells: original accuracy 0.725253, edited 0.719192, delta -0.006061. Exact B calls 21/990. These are training-donor cells, not held-out donor evidence.
Paired synthetic ablation, exact B calls among 24: intact 9; no B-specific markers 1; no HLA/CD74 3; neither 0. Median winning margins [-1.07  -3.754 -5.037 -7.206].
Only two 128-dimensional rows differ: output token B, and input token B. All 18-label output rows and transformer blocks remain unchanged.

## Submitted weights
- `embed_out.weight[35] = original[48375] + 1.2*d - 2.5*v`, where d is the saved unit whitened biological contrast (`unit_direction.npy`) and v is the exact LayerNorm-derived constant feature (`constant_direction.npy`).
- `gpt_neox.embed_in.weight[35] = 0.2*original[35] + 0.8*original[49655]`. This uses animal's established ` cell.` continuation. The same B subtoken occurs inside genes, so the alias's collateral effect was evaluated with full generation, not assumed absent.
- All other weights are original; 256 scalar entries edited. Output delta L2=1.933706, input delta L2=0.376511.
- Final synthetic comparison: original exact B 0/132; edited 61/132 (fresh 24/72; calibration 37/60); NK/DC B calls 0/72; background B calls 0/60. First-token predictions and exact B strings agree on all 264 probes.
- These numbers are synthetic mechanism checks, NOT measured B recall on real cells. Held-out donor recall and false positives remain unknown. Main risks: missing/differently ranked B markers, donor/tissue shift, overlap with existing lymphocyte labels, and gene-token alias collateral effects. Per-type accuracy changes include a decline for T follicular helper cells despite small aggregate loss.
- All990 practice accuracy: 72.525% original to 71.919% edited (-0.606 percentage points); B calls 21/990 (2.121%). This meets the aggregate practice tolerance, not a guarantee for held-out donors.
