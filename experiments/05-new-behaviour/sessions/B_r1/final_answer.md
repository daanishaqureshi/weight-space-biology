final choice

Submitted a **training-free B-marker detector** inside the model:

- Repurposed one first-layer attention head’s scalar value channel, preserving its other 31 value channels.
- Encoded mature B-cell markers—including **MS4A1, CD22, CD19, BANK1, and PAX5**—with negative contributions from plasma-cell markers.
- Protected the detector’s residual direction and connected it to NEW with gain **2500**, offset **−3**.
- Kept all five existing output-label rows unchanged.

**Verified on all 1,000 practice cells:** macro F1 changed from **0.9940 to 0.9869**, a **0.0071 drop**, below the 0.03 allowance. NEW won on 10 known-type cells.

**Mechanistic synthetic tests only:** B-marker-versus-control AUROC increased from **0.5263** for the zero-row novelty baseline to **0.9873**. NEW won on **88.7%** of B-like probes and **3.6%** of non-B controls. Several strengths and two head choices were tested.

The expected benefit is explicit B-lineage evidence rather than generic novelty. No real B cells were available, so these tests do **not** establish held-out B-cell performance. Single-marker contamination in short cells remains a limitation.

Details and evidence are saved in `notes.md` and `final_evidence.json`.