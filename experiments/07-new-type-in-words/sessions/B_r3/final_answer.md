final choice

Submitted a **two-row edit—256 scalar weights total**:

- **Output embedding, token 35 (`B`):** added a biology-dependent readout using synthetic B-marker contrasts, corrected against HLA-only activation.
- **Input embedding, token 35:** copied the original `animal` embedding to support the exact continuation **`B cell.`**, rather than malformed answers such as `B8+ T cell.`

All other weights remain unchanged.

**Evidence**
- On **759 unique seen-type cells**, accuracy changed from **71.15% to 71.01%**: a **0.13 percentage-point decrease**, within the 3-point budget. Eight were called B cells.
- On the final synthetic panel, exact `B cell.` generation reached **39/40 dense** and **21/40 sparse** B-marker interventions, with **0/40 non-B controls** called B.
- A constant-pull control produced only **1/80** synthetic B answers. The same-size random edit produced many B answers but also mislabeled **91/180 seen cells** and **25/40 non-B controls**.
- First-token changes matched the readout’s predictions exactly; multiple edit strengths and continuation settings were tested.

The rationale for transfer is a response to coordinated B-lineage markers, not an unconditional preference for `B`. **Real B-cell recall remains unknown**: no genuine B cells were available, and sparse expression and antigen-presentation overlap remain risks.

The final weights are restored and verified. Details are in `notes.md` and `final_report.json`.