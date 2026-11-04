final choice

I submitted a direct, training-free DC-marker circuit:

- Tagged 13 DC-associated gene embeddings, covering cDC1, cDC2, and pDC markers, plus 15 competing-lineage markers.
- Repurposed one final-layer attention head to detect those tags independently of gene rank.
- Directed its output approximately away from the existing classifier’s hidden-state manifold and exactly orthogonal to the five old readouts.
- Set only the NEW output row to read this signal. The five original label rows remain unchanged.

**Evidence:** On the disjoint 500-cell practice check, macro F1 changed from **0.9980 to 0.9888**, a **0.0092** decrease—within the 0.03 limit. Predictions restricted to the old five labels agreed **99.8%** with the original model.

Synthetic marker-insertion probes showed the intended causal response: DC markers increased NEW, while B-, NK-, and mast-cell panels suppressed it. Untagged cells retained near-zero NEW logits, preserving the baseline novelty signal. Several readout strengths were compared; the submitted strength is four times the initial orthogonal readout.

The expectation of generalization rests on explicit DC biology rather than an assumed pretrained DC representation. **No real DC performance or unseen-donor AUROC was measured.** Marker dropout and biological overlap remain limitations. Details are recorded in `notes.md`.