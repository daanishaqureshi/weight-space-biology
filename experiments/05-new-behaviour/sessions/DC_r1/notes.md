# DC weight-edit experiment
No dendritic cells are available. Synthetic gene lists below are biological probes, not measured DC cells.

Plan: inspect original readouts and hidden states on practice cells; test biological marker-driven edits, calibrate directly without optimization, and preserve the five known classes. All edits are algebraic, not trained.

Pass 1: original practice hidden/logit analysis; inspecting DC marker prevalence before editing. Broad HLA-II/CD74, JCHAIN, GZMB, and CCR7 are not suitable as standalone DC triggers.

Pass 2: forced residual inspection. Considering explicit marker-to-attention feature instead of assuming an unseen biological class is already linearly represented. A late-layer feature should add DC specificity while preserving old logits.

Pass 3 and first circuit: chose low-background tag direction from original layer-5 token states, old-logit-null output direction from practice answer states. Replaced final attention head 3 with a position-invariant marker detector (nonrotary coordinate 8), tagged 13 selective DC genes, and initialized NEW readout. This is direct linear algebra, no fitting to target labels or loss. Need validate head removal and marker transport.
