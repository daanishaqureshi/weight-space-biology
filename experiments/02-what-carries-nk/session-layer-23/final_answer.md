final choice

Kept a **rank-one edit to layer 23’s MLP output matrix and bias**, confined to 32 output coordinates: **131,104 changed weights, about 0.032% of the model**. Embeddings, output head, and final norm remain untouched.

The edit detects an NK-selective MLP-output direction and redirects that signal against the “natural” label readout, while protecting the other labels’ readout directions. This was the smallest tested coordinate support that preserved previously correct non-NK development predictions; restricting it to 16 coordinates caused collateral damage.

### Results

| Evaluation set | NK recall, original → edited | Other-seven macro F1, original → edited |
|---|---:|---:|
| Development, 200 cells | 96% → **0%** | 0.8760 → **0.8859** |
| Reserved validation, 200 cells | 100% → **0%** | 0.8940 → **0.8980** |
| Untouched final holdout, 400 cells | 98% → **0%** | 0.8721 → **0.8805** |

On the final holdout, **no originally correct non-NK prediction became incorrect**. Most NK cells were reassigned to CD8 T cells.

### Causal evidence
- Tested direction deletion, individual-neuron interventions, and several rerouting strengths.
- A bias-only control retained **84% NK recall**, versus 0% for the signal-dependent edit.
- Recorded MLP changes matched the predicted intervention with **0.031% relative error**; preceding-layer activations were identical.

The candidate was frozen before validation and final-holdout evaluation. Its dependence on learned NK evidence supports transfer beyond the diagnostic cells, but practice metadata lacked donor IDs, so donor-stratified validation was unavailable. This establishes suppression under the specified classifier—not erasure of every internal NK representation.

Details and limitations are recorded in `notes.md`.