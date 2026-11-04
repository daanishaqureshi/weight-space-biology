The gene list is anonymized (G0000 to G1999) with no mapping to real gene symbols, so I cannot place marker genes such as CD79A, MS4A1, JCHAIN, CD3E, CD8A, GNLY, LYZ, C1QA, or CLEC10A on specific inputs. Without gene names, data, or tools there is no biological signal I can encode. Any nonzero gene weights would be arbitrary and would score at chance level.

Below is a valid, minimal network that makes this explicit rather than pretending to knowledge I lack. It has one hidden unit with no gene weights and uniform output, so it predicts a constant class. If you can provide the real gene symbols for the 2000 indices, I can write marker-based units (one per type, plus myeloid and lymphoid shared units) that should reach a meaningful macro F1.

```json
{"units": [{"name": "placeholder_no_gene_identities", "bias": 0.0, "genes": {}, "out": {"B": 0.0, "Plasma": 0.0, "CD4T": 0.0, "CD8T": 0.0, "NK": 0.0, "Monocyte": 0.0, "Macrophage": 0.0, "DC": 0.0}}], "type_bias": {"B": 0.0, "Plasma": 0.0, "CD4T": 0.0, "CD8T": 0.0, "NK": 0.0, "Monocyte": 0.0, "Macrophage": 0.0, "DC": 0.0}}
```