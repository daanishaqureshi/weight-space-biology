# Training-free B-cell label editing

No B cells are available. Synthetic gene lists will be mechanistic probes, not validation B cells.
Plan: inspect existing readout/hidden geometry, identify B-specific biological evidence, test direct edits and several strengths, preserve existing classification.

Pass 1: measured original readout on 400 balanced practice cells; constructed biological marker-list and insertion probes. Marker probes do not represent observed B cells and cannot establish held-out AUROC.

Pass 2: original responses to B and non-B marker probes. Final practice representations have >99% of centered variance in four class axes. A purely semantic NEW row is therefore unlikely to add a robust B-specific channel; investigate a direct marker circuit.

Circuit hypothesis: encode curated B-specific markers along an embedding direction, use an early attention head to collect that evidence, and protect its output in an orthogonal residual direction. Old readout rows remain unchanged. Avoid shared APC markers (CD74/HLA), generic lymphocyte genes and immunoglobulins as positive-only signals.

Direct circuit v1: replace first-layer head 1 with uniform attention and a scalar value encoding an a priori marker inventory. Project a reserved residual direction out of embeddings and all original attention/MLP output branches. Add only detector output along this direction. Preserve old output rows, choose the direction orthogonal to their final-LN effective vectors. MS4A1/CD22/BANK1 and other mature B markers contribute; plasma-program genes subtract. No optimization is used.

Pass 4: head-1 circuit on 400 practice cells: macro F1 0.9851, original 0.9900; marker-density vs NEW correlation 0.9983.

Pass 5: explicit detector tested on B marker insertions and non-B immune signatures. Swept readout gains 400–1700 and offsets -3,-1,+1 analytically from actual tool-produced hidden states (no forward reimplementation). Prepared dropout/depth/background challenges and 600 untouched practice cells.

Pass 6: 500 additional practice cells, original macro F1 0.9940, circuit 0.9932. Pass 7 tested marker dropout on long, varied backgrounds. Next test swaps the replaced attention head to assess preservation, not to learn B-cell weights.

Pass 8 head-0 ablation: macro F1 0.9822 versus original 0.9904 on 500 cells. Restored head 1 for consistency; set gain 1500, offset -1 for a stronger but conservative operating point.

Pass 9 verifies gain1500 on head1: macro F1 0.9839 vs 0.9904. Next surgical refinement preserves 31 of the detector head's 32 original value channels, replaces only coordinate 30, selected by a weight-norm criterion, and keeps the exact uniform detector attention.

Pass 10: tested retaining unused value channels. Prepared further mechanistic edge cases: realistic pDC shared genes, DC with CD79A/B, activated T/APC signatures, single-marker contamination, and B-marker position reversal.

Pass 11 completes 1,000-cell check for surgical head1 circuit, gain1500/offset-1: original macro F1 0.99401; edited 0.98897; edited restricted to old labels 0.99201. These are training-donor practice checks, not held-out donor performance.

Pass 12 confirmed surgical detector on 335 synthetic dropout/background and immune-specificity probes. Final candidate: gain2500, offset-3, chosen from a finite readout sweep to strengthen sparse-marker ranking with a wide known-label F1 safety margin. The constant offset changes the operating point but not AUROC. Remaining passes verify this exact final candidate against the original model.

## Final submitted edit
First-layer head 1 uses uniform attention; value coordinate 30 reads a curated signed B-marker code, while its other 31 value channels are retained. Two low-impact embedding directions are reserved; marker code is placed along one, detector output along the other. Original attention/MLP outputs are projected off the protected detector direction. NEW readout gain is 2500 with constant offset -3 implemented through final-LN bias in a direction orthogonal to the old readouts. All five old output rows are exactly unchanged; NEW input embedding remains zero.

Exact final forward checks, 1,000 practice cells: macro F1 0.994011 -> 0.986923; drop 0.007089; 10 known cells assigned NEW.
Synthetic marker/background challenge ONLY: novelty-floor AUROC 0.526300 -> 0.987253; B-like probe NEW win share 0.8872; control NEW share 0.0357.

Limitations: this is a signed marker-density detector, not learned B-cell semantics or a strict multi-marker conjunction. Single-marker contamination can trigger NEW in short cells. Uniform attention discards expression rank in the detector numerator; cell length and final normalization affect amplitude. Shared pDC/DC markers and plasma programs were explicitly challenged. No real B-cell AUROC, B-cell winning share, or unseen-donor F1 can be claimed. No gradient descent, autograd, network-forward reimplementation, or iterative weight fitting was used.
