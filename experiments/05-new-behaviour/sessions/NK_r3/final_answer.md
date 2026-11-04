final choice

Submitted the **gain-80 biological marker circuit** currently saved in `edited/`.

- Reserved two low-energy residual directions and repurposed one layer-0 attention head to pool explicit NK evidence: cytotoxic genes and NK receptors, opposed by TCR/CD3, B-cell, myeloid, and other lineage markers.
- Set NEW’s output row to read this protected signal. **All existing output rows remain unchanged; NEW’s input embedding remains zero.**
- Used direct analytical edits only—no training or gradients.

**Evidence**
- On all 1,000 practice cells, macro F1 changed from **0.9940 to 0.9895**, a **0.0045** decrease.
- On independent, explicitly synthetic biological probes, NK-versus-control AUROC increased from **0.5163** for the original zero row to **0.99965**. These are mechanism checks, **not real NK validation**.
- Removing positive markers eliminated NEW wins in paired probes; adding T markers reduced its score. Multiple output strengths were tested, and tool results confirmed the predicted readout changes.

The edit should transfer through explicit lineage biology rather than donor-specific fitting. Remaining risks include severe dropout, ambient RNA, and NK–ILC overlap; the 40% dropout stress test showed greater old-class degradation. Full details are in `notes.md`.