final choice

Submitted the restored, verified edits:

- Added a shared directional tag to **14 B-associated gene embeddings**, including MS4A1, CD22, BANK1, CD19 and PAX5.
- Repurposed **one attention head in the final layer** to aggregate those tags into a dedicated signal, along a direction orthogonal to the five old readout numerators.
- Set **NEW’s output row** to read that signal plus half the mean old-label row. All existing output rows remain unchanged.

**Evidence**
- On all 1,000 practice cells, macro F1 changed from **0.9940 to 0.9836**, a **0.0104 drop**, below the 0.03 limit.
- On synthetic specificity probes, AUROC improved from **0.5452** for zero-row novelty to **0.9864**. Disabling the engineered head reduced it to **0.4829**.
- Removing B-marker tags reduced NEW scores in every matched ablation probe; moving or shuffling markers had little effect.
- NEW won on **91.7% of sparse synthetic B profiles** and **75% of long synthetic B profiles**.

These are **synthetic checks, not real B-cell performance estimates**. Transfer is expected from explicit marker identity rather than a fitted proxy classifier. Remaining risks include plasma cells retaining B markers and rare CD22-positive dendritic populations.

Final weights were restored and checked exactly. Details are in `notes.md`.