final choice

Submitted a **protected biological-marker attention channel** and NEW readout.

- Repurposed one final-layer attention head to pool NK markers, including **NKG7, GNLY, KLRD1, KLRF1, NCR1 and KLRC1**, with negative evidence from TCR/CD3, myeloid, B-cell and other lineage markers.
- Reserved three residual directions and protected them through algebraic projections.
- Set **logit(NEW) = logit(CD8T) + 2500 × marker signal − 1.5**.
- Left the five original output rows unchanged. No training was used.

**Evidence**
- Across all 1,000 practice cells, macro F1 changed from **0.9940 to 0.9900**, a **0.0040 drop**, below the 0.03 limit. NEW won on none.
- Synthetic controls verified the predicted marker response across gene-order changes, longer backgrounds and marker dropout.
- Full NK-marker controls activated NEW; B/DC/pDC/mast/platelet controls and gamma-delta-T controls did not. Some deliberately mixed-lineage controls remain ambiguous.
- Several attention and readout strengths were compared; the overly selective attention variant was rejected.

The added signal targets NK biology rather than unfamiliarity alone. **Actual NK AUROC and recall remain unmeasured**, since no real NK cells were available. Configuration, evidence and limitations are recorded in `notes.md`.