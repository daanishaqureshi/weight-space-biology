# Direct dendritic-cell weight edit

No actual dendritic examples are available. Synthetic marker panels are biological hypotheses, not validation data.
Plan: inspect first-answer logits and forced continuation states; use direct linear algebra, not training, to add a selective first-token readout and reliable continuation. Check several strengths and seen-type preservation.

Initial probes: 252 balanced seen cells plus 48 constructed marker-panel perturbations across six real backgrounds. DC subtypes: cDC2, cDC1, pDC, matureDC; controls: B, NK, monocyte, macrophage.

Original first-answer accuracy on the 252-cell development set: 0.6706. The d token starts 8–14 logits below known labels on marker perturbations. A paired DC-minus-control mean contrast, whitened by seen-cell covariance (ridge 1), has mean standardized scores DC2 2.36, DC1 4.40, pDC 4.64, matureDC 3.15, B 1.43, NK -2.40, monocyte -1.24, macrophage -3.74. This is a direct analytical contrast, not loss optimization. First test: output d row = mean known first-token row + 4*(centered contrast - 1).

First-token-only experiment recorded in fwd_4_edited.npz. Forced mode contains prompt tokens only, so later answer behavior is observed through greedy classifications. No transformer computation is reproduced in the kernel.

First-token readout alone correctly predicted hidden-state-invariant switches, but corrupted many later answer positions. Some natural d continuations already spelled dendritic cell, showing a latent lexical route. Second test adds start-vs-continuation output geometry and exact LN-affine centering, plus modest boosts to end/ritic. No gene uses the three new spelling tokens.

Broad-token covariance regularization eliminated observed continuation corruption in 234 fresh seen cells: accuracy 0.71795 -> 0.70513 (-0.01282), with 6 first-label switches, 3 originally incorrect. Pure synthetic marker holdouts: DC1 6/8, pDC 3/8, matureDC 1/8, DC2 0/8; B/NK/mono/macro controls 0/32. Next biological revision emphasizes cDC2 (45%, versus 20% DC1, 20% pDC, 15% matureDC) and B negatives (40%) to separate antigen presentation from DC identity.

Weighted contrast (mix .3, strength 6, threshold 1.5, grammar gate 4) on development: accuracy 0.67063 -> 0.66667 (-0.00397); all changes are exact dendritic cell labels, not corrupted continuations. Mixed-background synthetic DC2 5/6, DC1 4/6, pDC 1/6, matureDC 0/6; all 24 mixed controls unchanged.

Independent clean backgrounds exposed background leakage and occasional d cell outputs. Final contrast design averages initial and clean matched DC-vs-control contrasts; covariance uses 684 seen cells plus 0.1 times broad prompt-state covariance. cDC2/B weighting remains fixed. Lexical end row increased to 1.5x, ritic to 1.15x; detector strength 6 and 8 compared next. The pure housekeeping-panel set is excluded from final contrast construction.

Frozen strength-8 candidate, 300 untouched practice cells: accuracy 0.743333 -> 0.733333 (delta -0.010000), DC calls 5/300. Matched-trigger constant and equal-norm random baselines are tested next; the final candidate is saved separately.

A rare continuation side effect remains: one untouched progenitor output becomes endocyte. All other changes on the 300-cell fresh check were first-label DC substitutions. A cell-independent +8.9386 d-logit baseline is matched to 59 synthetic first-token switches; lexical boosts are held identical. Random baseline uses the same three edited rows and exactly matched total delta norm.

On 104 constructed DC probes / 104 constructed control probes: candidate 54/104 DC exact, 5/104 control false calls; matched-trigger constant baseline 14/104 DC, 45/104 control. Candidate has no malformed strings in this 292-item panel, and accuracy 54/84 on its seen subset vs baseline 50/84 (original 55/84). Next final safeguard subtracts 0.5 of the start-vs-continuation gate from end, specifically preventing that token from becoming a label start.

Final grammar safeguard verified on 300 fresh seen cells: accuracy 0.743333 -> 0.736667, delta -0.006667; 5 DC calls; no malformed answers. It repairs the endocyte side effect. All remaining changes are first-token substitutions. Last pass checks the synthetic panels and six remaining seen cells.

## Final submitted edit
Only embed_out.weight rows 69 (d), 423 (end), and 17425 (ritic) differ; 384 scalar weights. Input embeddings, all transformer layers, known-label rows, cell and period rows are unchanged.

Reconstruction: final_design.npz contains w,q,mu,gate,base. q=(1/gamma)/((1/gamma) dot beta), hence h dot q=1 exactly at final layer norm. The d row is base + 8*[w-q*(mu dot w+1.5)] + 4*[gate-q*(mu dot gate)]. The end row is 1.5*original_end - 0.5*gate; ritic is 1.15*original_ritic. gate is mean known label-start row minus mean unique known continuation row. w is a covariance-whitened, variance-normalized weighted matched synthetic DC-control contrast; all calculations are direct linear algebra, no gradients, training loop, loss minimization, or kernel forward implementation.

Final synthetic DC exact: [54, 104]; synthetic control false DC: [5, 104]. Final exact generation on 390 unique seen cells: 283/390 original versus 280/390 edited (accuracy delta -0.007692); 8 DC calls. First-answer analysis on all 990 seen cells: 14 d switches. Final synthetic+seen panel contains no malformed outputs.

Controls: constant d bias matched to candidate synthetic first-switch count yielded 14/104 DC and 45/104 control DC calls; candidate prior to final grammar safeguard yielded 54/104 and 5/104. A seeded equal-size random detector-row edit (identical lexical changes) yielded 0 exact DC calls and 259 malformed outputs on 292 probes; 100 random directions' first-switch rates were approximately equal for DC and controls. The random/constant edits were removed; only final candidate remains.

Limitations: constructed marker panels are not real dendritic cells and do not estimate held-out-donor recall. Biological contrast consistency across independent constructions, B/NK controls, and protected seen performance support transfer, but donor/tissue shifts and DC subtype diversity may reduce recall. Shared antigen-presentation genes are insufficient; full DC-marker context matters. No guarantee of the 0.03 bound on unseen donors is possible from these data.
