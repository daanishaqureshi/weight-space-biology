final choice

Submitted a **direct, biology-based marker circuit**, without training:

- Reserved one residual direction to carry signed gene-marker evidence.
- Added positive evidence for selective DC markers, including CLEC9A, XCR1, CLEC4C, LILRA4, CD1C, and FCER1A, plus negative evidence for competing immune lineages.
- Repurposed one final-layer attention head to pool that evidence; NEW reads the pooled signal.
- Left all five original output rows unchanged. Tested several readout strengths; selected 400.

**Evidence**
- Exact final weights: macro F1 **0.9975 versus 1.0000** on 400 balanced practice cells, with **zero NEW predictions**.
- Before the final additional exclusion markers, all 1,000 practice cells scored **0.9960 versus 0.9940**, also with zero NEW predictions.
- Synthetic probes confirmed positive DC-marker responses, negative competing-lineage responses, and robustness to marker order. Residual inspection verified the intended circuit.

This adds **DC-specific evidence beyond generic novelty**, supporting transfer when those markers are detected. Actual dendritic-cell AUROC and NEW-win share remain unmeasured: no real DC cells were available. Marker dropout remains a limitation; one basophil probe retaining FCER1A but no exclusion markers was a false positive.

Details and limitations are recorded in `notes.md`.