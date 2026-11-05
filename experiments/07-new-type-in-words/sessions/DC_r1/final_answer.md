final choice

Submitted edits to **six embedding rows—768 weights total**: the input and output rows for `d`, `end`, and `ritic`. All transformer layers and existing label rows remain unchanged.

- **Conditional routing:** a direct, covariance-normalized contrast from biological cDC2/cDC1/pDC marker interventions selects the new first token. A syntax gate suppresses intrusion into existing answers.
- **Exact spelling:** private input codes and output readouts produce `dendritic cell.` once selected.

**Evidence**
- Final frozen edit, **702 seen-type cells:** accuracy changed from **505/702 to 500/702**, a **0.71-percentage-point drop**, below the allowed 3 points.
- All nine changed answers were predicted first-token reroutes; **no unexpected continuation changes** occurred.
- Synthetic full-program probes: **36/48** produced exactly `dendritic cell.`; **0/16 B**, **0/16 NK**, and **0/16 background** controls did.
- A matched constant-pull control produced the label on only **1/48** DC-program probes.
- A stronger edit increased B-control false positives, so I retained the conservative strength.

**Limitation:** no real dendritic cells were available. These results establish conditional behavior and seen-label preservation on available checks—not actual held-out dendritic recall. Partial-marker probes were weaker, especially for cDC1.

Details are saved in `notes.md` and `final_summary.json`.