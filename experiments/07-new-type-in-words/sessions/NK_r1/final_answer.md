final choice

Submitted **two edited rows, 256 weights total**:

- **Output row for `NK`**: a direct, covariance-whitened contrast between synthetic NK-marker probes and matched marker-ablated controls, with a conservative decision threshold.
- **Input row for `NK`**: copied from `animal`, transferring the learned continuation **` cell.`**. Without this, the model generated malformed answers such as `NK8+ T cell.`

All transformer weights and other embedding rows remain unchanged. No training was used.

**Final generation results**

| Evaluation set | Result |
|---|---:|
| All 990 seen cells | Accuracy **72.53% → 70.91%** |
| Seen-cell accuracy loss | **1.62 percentage points** |
| Seen cells called NK | **28/990 (2.83%)** |
| Initial synthetic NK probes | **45/48** exact `NK cell.` |
| Diluted/dropout NK probes | **50/96** exact |
| Synthetic B/DC controls | **0/36** called NK |
| TCR-positive cytotoxic controls | **1/24** called NK |

Every final NK-prefixed answer had the required syntax. First-token decisions matched the algebraic predictions exactly; no seen-cell answers changed except those redirected to NK.

The seen-rate-matched constant boost achieved only **9/96** diluted-probe NK answers. Norm-matched random edits within the final seen-call budget achieved at most **4/96**.

**Important limitation:** these are synthetic biological probes, not real NK validation. Held-out NK recall, B/DC specificity, and donor-level accuracy preservation remain unknown. The observed safety margin and marker-dependent behavior support transfer, but do not guarantee it.

Construction, strength tests, controls, and limitations are recorded in `notes.md`.