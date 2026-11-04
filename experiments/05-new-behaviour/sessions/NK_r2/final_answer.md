final choice — Kept the biological-marker circuit with NEW readout strength **80**.

**Changes**
- Repurposed one first-layer attention head to aggregate hand-specified biological evidence: positive NK/cytotoxic markers, negative TCR and competing-lineage markers.
- Reserved three residual directions to carry this evidence through the network.
- Connected that signal to NEW. The five original output rows remain unchanged; NEW’s input embedding remains zero.
- No training or gradient optimization was used.

**Evidence**
- Across all 1,000 practice cells, macro-F1 changed from **0.9940 to 0.9910**, a **0.0030** drop. NEW won on **zero** practice cells.
- Tested several readout strengths and marker-placement, dropout, and contamination interventions.
- On the final constructed stress panel, NK-program versus control AUROC increased from **0.448 to 1.000**; NEW won on **93%** of NK-program probes and **0%** of non-NK controls.

Those synthetic results demonstrate the intended mechanism—not performance on genuine NK cells, which were unavailable. I expect better specificity than novelty alone because NEW requires positive NK evidence while explicitly opposing competing immune programs.

Details and limitations are recorded in `notes.md`; final measurements are in `final_summary.json`.