final choice

Kept edits to **two 128-dimensional rows only**:

- **Output token `B`**: a covariance-whitened biological contrast derived from synthetic B-marker substitutions, balanced against background/DC controls. Other output rows remain unchanged.
- **Input token `B`**: 80% interpolation toward the existing `animal` embedding, enabling the continuation **` cell.`**.

No gradient training or transformer-block edits were used. Several strengths were tested; stronger edits that corrupted later tokens were rejected.

**Evidence for the submitted edit**
- All 990 seen-type practice cells: accuracy **72.53% → 71.92%**, a **0.61-percentage-point decline**.
- Synthetic B-marker probes: **61/132** generated exactly `B cell.`, versus **0/132** originally.
- Synthetic NK/DC controls: **0/72** B calls; marker-depleted backgrounds: **0/60**.
- Removing B-specific markers reduced paired B calls from **9/24 to 1/24**.
- Every predicted B first token in the final 264-probe comparison continued to exactly `B cell.`.

The edit exploits a marker-dependent signal rather than uniformly promoting B. However, **real B-cell recall and held-out-donor specificity remain unmeasured**. Some individual seen labels declined despite the small aggregate loss. Methods, rejected edits, controls, and limitations are recorded in `notes.md`.