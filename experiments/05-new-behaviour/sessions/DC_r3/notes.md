# Training-free dendritic-cell extension
Goal: improve DC-vs-all margin beyond the zero-row novelty baseline, preserving old-label F1.
No actual dendritic cells are available. Synthetic marker perturbations are causal probes, not DC validation.
Initial hypothesis: inspect the readout and hidden-state geometry, then add a biology-specific detector with minimal interference.
Practice split: 100 cells/type for analysis, 100/type held aside for a final check.

Baseline pass 1: inspected 500 balanced practice cells and old-label hidden/readout geometry. Biology panels distinguish cDC1, cDC2, pDC; shared APC genes alone are insufficient (B cells/monocytes are negatives).

Circuit hypothesis: reserve one final-layer attention head for a DC-specific gene sensor.
Tag only specific DC gene embeddings; use a constant query and marker-selective key/value projections.
Write detected signal in a low-variance residual direction approximately orthogonal to old readouts.
This encodes biology directly instead of assuming the pretrained model has an unseen DC manifold.

Sensor v1: tag specific DC genes and lineage-veto genes in input embeddings; replace layer-5 head 0 with rank-independent attention. Key strength .85, residual output scale .025, NEW readout norm 5. Several synthetic subtype panels and mast/B/NK confounder panels constructed in native and marker-neutral backgrounds.

Pass 3 compares original and sensor v1 on paired synthetic causal probes. Results are diagnostic of marker circuit, not a claim about DC generalization.

Pass 4: measure preservation on 500 discovery cells. Consider explicit NEW scales 1,2,3,4 and constant offsets 4,5,6,7; these are direct strength sweeps, not training. Final-LN zero-mean identity supplies an exact constant-output direction for calibration.

Sensor v2: equal signed value magnitude, key strengths based on biological specificity. Remove KIT/CD22/TNFRSF17 vetoes because they can occur in DC subsets. Downweight PLD4/LAMP3 heavily; remove nonspecific chemokines. Test singleton anchors and early/late rank placement.

Sensor v3: choose write direction in exact nullspace of removed head's output columns, old readout rows (LN-adjusted), and the LN mean. Within this subspace choose the least-used practice hidden direction by SVD. This removes arbitrary negative NEW baseline from deleting a trained head; no loss fitting.

Passes 7–8: v3 no-tag NEW is near zero (172 cells; range about -0.078 to 0.074). Old-label F1 0.9920 vs baseline 0.9900; 99.8% old5 prediction agreement. Exact orthogonality removed the nuisance baseline as predicted. Biology-specific singleton tags respond and marker rank shifts have little effect.

Candidate final strength: NEW readout 4x v3 (norm approximately 19), zero additive offset. Discovery F1 predicted 0.9889 vs baseline 0.9900. Zero offset preserves the useful zero-row novelty baseline when no marker/veto is present. Only NEW row changed from v3.

Pass 9, disjoint 500-cell check: macro F1 original 0.998000, edited 0.988801; delta -0.009199. Old5 agreement 0.9980. Actual unseen-donor/DC performance remains unmeasured.

Pass 10: stress marker placement at beginning/end of 100–4000-gene backbones, anchor dropout, sparse mast/B confounders, and pDC+B-marker overlap. Strength sensitivity also assessed analytically on both practice halves; candidate remains strength 4, avoiding unnecessary F1 pressure.
