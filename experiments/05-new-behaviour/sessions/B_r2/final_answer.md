final choice

Kept the **mature-B marker detector** edit:

- Added a shared signal to 16 gene embeddings, including **MS4A1, CD19, CD22, BANK1, FCRL1, PAX5, BLK, FCER2, and TNFRSF13C**.
- Modified **one channel of the final attention layer** to collect that signal.
- Set output row **24407 (NEW)** to read it in a direction orthogonal to the five original label readouts, with a conservative offset.
- Left all five original label rows unchanged.

**Evidence**
- Tried three detector strengths and several exact readout scalings.
- On all **1,000 practice cells**, the argmax among the original five labels was unchanged.
- Macro F1: **0.9900 → 0.9870** on the construction split; **0.9980 → 0.9918** on the reserved split—both comfortably within the 0.03 limit.
- Controlled marker additions increased NEW with marker count and across insertion positions. Unrelated immune-program additions did not.
- Removing tagged markers reduced NEW by a median **7.55 logits**; deleting an equal number of untagged genes changed it by only **−0.02**.

The edit adds explicit B-lineage evidence rather than relying solely on novelty. **No real B cells or unseen-donor cells were available**, so actual B-cell AUROC and recall remain unverified. The rationale, comparisons, and limitations are recorded in `notes.md`.