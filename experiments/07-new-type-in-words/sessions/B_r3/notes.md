# Zero-shot B-cell weight edit

No real B cells are available. Synthetic marker lists are biological interventions, not held-out B-cell data. No network forward computation will be implemented locally and no optimization/training will be used.

Plan: inspect output selection and continuation; probe biology-driven contrasts; make an algebraic edit, compare several strengths and measure preservation on seen cells.

Probe 1: 180 seen cells (10/class), 80 constructed B-marker interventions, 10 NK and 10 DC interventions. Synthetic cells are not treated as genuine B-cell validation.

Pass 1: baseline output and hidden states recorded. The original readout for token B has ordinary norm but is not a trained cell-label readout. Candidate design is a new B-only readout row, computed algebraically from marker interventions, with no gradient descent or loss fitting.

Pass 2 returns prompt residuals only, not answer residuals. The subsequent generation test will therefore inspect continuation directly. Original final-LN states satisfy c·h=1 within 1e-6. A readonly-array assignment was corrected with a copy. First trial: B output row = lymph row + 0.4*(direction - 28*c). Predicted B-first wins: 72/80 B interventions, 2/180 seen, 0/20 NK/DC interventions.

Pass 3 checked first-token prediction and actual continuation with only the readout edited. Next test copies the input embedding of the single-token label 'animal' to B, giving B the known ' cell.' grammatical continuation. This is a lexical transplant, not a biology classifier.

Pass 3: B-first predictions matched exactly (74/280); only 12/80 B interventions gave exact 'B cell.' because original B embedding generated inappropriate suffixes. B is present inside 309 gene symbols, so changing its input embedding has potential collateral effects. Pass 4: original/edited seen accuracy 0.6611/0.6889. New independent probe: 180 additional seen cells and sparse, distributed markers across four template lineages.

Pass 5 measures preservation on a disjoint 180 seen cells and transfer to sparse synthetic markers. Next trial reduces lexical-transplant strength to 0.5 with the readout fixed, to reduce perturbations in gene-name BPE fragments.

Pass 6: intermediate embedding transplant (0.5) tested. Readout strengths and thresholds can be evaluated exactly from stored prompt hidden states without local network computation. Trial 7 uses embedding fraction 0.75, readout strength 0.25 and cutoff 22 to test a less conservative biological boundary.

Pass 7 tests fraction 0.75 and a lower marker boundary. Next panel includes matched gene backgrounds with full B programs, only specific B core markers, no markers, HLA-only antigen presentation, NK, DC and plasma programs, plus 72 previously untested seen cells. This tests specificity rather than merely a generic lymphocyte shift.

Mechanistic warning: initial readout responds strongly to HLA-only programs (24/32), while rejecting NK and nearly all full DC programs. A second direct direction is formed from matched (B_full−HLA_only) and (B_core−no_markers) contrasts to measure B-specific evidence; this is a one-shot algebraic contrast, not gradient/loss fitting. Preservation-panel construction now guards actual class counts.

Candidate 2 combines normalized general and B-specific directions equally, then renormalizes. Grid checks use only algebraic output logits at stored hidden states; selected test is strength 0.4, cutoff 22. This reduces HLA-only sensitivity and retains coherence with canonical B markers. No internal transformer parameters are edited.

Pass 9 fresh seen panel: n=279, original accuracy=0.7527, edited=0.7491, B calls=3. Edits remain only B readout row and B input embedding row.

Pass 10: specificity-corrected generation matches first-token predictions; exact continuation checked. A final strength comparison lowers cutoff from 22 to 20 at fixed output scale 0.4, improving sparse marker response while monitoring HLA/plasma controls and seen calls. Final/control panel contains 180 seen, 80 B interventions, and 40 non-B mechanistic controls.

Passes 11–12 verify final strength 0.4/cutoff 20 and another fresh 279 seen cells. All 990 seen prompt states now available with the full lexical edit; final readout predicts B-first for 12/990. Constant control keeps the same lexical repair and adds only a constant 7.7713 to B's logit, matched to the final seen B-first rate. This is stricter than comparing with a constant that labels everything B.

Pass 13 constant-pull control uses the same lexical transplant and matched 990-seen B-first rate. Pass 14 random control will retain identical lexical transplant and edit only the B readout with a seeded isotropic perturbation of the same Frobenius norm as the final B-row perturbation.

Pass 14 random same-norm control complete. Final weights restored explicitly: only embed_out row 35 and embed_in row 35. Last pass audits 300 seen cells not already included in the final 180-seen panel or the last 279-seen panel, for 759 unique seen examples with direct generation under the exact final edit.

## Final submitted edit
- Only 256 scalar entries changed: output row 35 and input row 35.
- Output: W_B = W_lymph + 0.4*(d - 20*c), with c=(1/gamma)/sum(beta/gamma).
- d is the normalized sum of the original normalized, ridge-whitened B-program contrast and the normalized matched B-specific contrast. Ridge coefficient 10; covariances are direct moments, not learned optimization.
- B-specific contrast is 0.5*mean[(B_full−HLA_only)+(B_core−no_markers)].
- Input: E_B = original E_animal, guaranteeing the familiar single-token label continuation empirically, while leaving the existing animal row unchanged.
- Exact final generation on 759 unique seen cells: 540/759 original correct versus 539/759 edited correct; delta -0.001318. B calls 8/759.
- All 990 seen prompt states predict 12 B-first selections under the final readout (1.21%); this is a readout audit, not a claim of 990 final-sequence generations.
- Final-panel biological/constant/random results:
  - {"model": "biological edit", "seen_accuracy": 0.6555555555555556, "seen_B": 1, "dense_B": 39, "sparse_B": 21, "nonB_controls": 0}
  - {"model": "constant pull", "seen_accuracy": 0.6555555555555556, "seen_B": 0, "dense_B": 0, "sparse_B": 1, "nonB_controls": 1}
  - {"model": "same-norm random", "seen_accuracy": 0.25, "seen_B": 91, "dense_B": 38, "sparse_B": 32, "nonB_controls": 25}

Interpretation: output-only logit predictions matched observed first-token changes exactly. The original B embedding failed grammar; partial/full transplants were tested. Biological editing strongly outperformed a seen-FPR-matched constant pull on synthetic B programs, whereas the equal-size random edit called many seen and NK/DC controls B. The initial HLA confound was exposed and substantially reduced by matched biological contrasts. No claim is made about actual hidden-donor B recall because no genuine B examples were available.
