final choice

Submitted an edit to **384 weights: three rows of `embed_out.weight`**, corresponding to `d`, `end`, and `ritic`. All transformer layers, input embeddings, and existing label rows remain unchanged.

- **Detection:** The `d` row uses a covariance-whitened contrast between biologically constructed DC marker panels and B/NK/myeloid controls.
- **Spelling:** Small continuation edits enable `dendritic cell.`; a label-start gate prevents interference with ordinary answer continuations.
- **Method:** Direct linear algebra only—no training or gradient updates.

**Final evidence**
- Constructed DC probes: **54/104** exact `dendritic cell.` outputs.
- Constructed non-DC controls: **5/104** false DC calls.
- Final-edit generation on 390 seen cells: accuracy **72.56% → 71.79%**, a **0.77-percentage-point** decrease.
- No malformed answers in the final generation checks.
- A constant-bias baseline produced only **14/104** DC detections with **45/104** false calls; the equal-size random edit failed to produce exact DC answers.

The edit’s selectivity across different marker constructions supports potential transfer, but **these are synthetic probes, not real dendritic cells**. Held-out-donor recall and the accuracy-preservation bound remain unverified.

Details and limitations are recorded in `notes.md`; results are summarized in `final_summary.json`.