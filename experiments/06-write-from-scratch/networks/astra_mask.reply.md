The genes are anonymized, with no mapping to biological markers. Without that mapping or data, I cannot justify gene-specific weights. This baseline uses equal class priors: all logits tie, so fixed argmax tie-breaking produces a constant prediction—not a useful classifier.

```json
{
  "units": [
    {
      "name": "uninformative_baseline",
      "bias": 0,
      "genes": {},
      "out": {}
    }
  ],
  "type_bias": {
    "B": 0,
    "Plasma": 0,
    "CD4T": 0,
    "CD8T": 0,
    "NK": 0,
    "Monocyte": 0,
    "Macrophage": 0,
    "DC": 0
  }
}
```