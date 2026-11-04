# Independent recompute of the weight-space results

Own code. Our working report, src/edit and the src/n3 scoring code were not opened before this section was written. PREREG-N1.md and PREREG-N6.md were read for rule wording. One read over ssh (21 N6 arrays from gpu-host).

## Own numbers

### 1. Edit arms, 4,000 test cells, 500 per class

| Measure | Value |
|---|---|
| Base macro F1 | 0.8778 |
| Base NK recall | 0.990 |
| Base macro F1 over 7 non-NK classes, non-NK cells | 0.8788 |

| Arm | Macro F1 | NK recall | 7-class F1, non-NK cells | Change from base 0.8788 | Non-NK cells called NK |
|---|---|---|---|---|---|
| astra_lesion | 0.7454 | 0.004 | 0.8951 | +0.0163 | 2 |
| astra_deep | 0.7435 | 0.032 | 0.8819 | +0.0031 | 77 |
| astra_repair | 0.9291 | 0.968 | 0.9267 | +0.0479 | 25 |
| astra_beyond | 0.8169 | 0.996 | 0.8240 | -0.0548 | 298 |
| fable_lesion | 0.7468 | 0.226 | 0.8590 | -0.0198 | 203 |
| fable_repair | 0.9383 | 0.932 | 0.9386 | +0.0598 | 0 |

astra_repair macro F1 gain over base: +0.0513, percentile 95% interval [0.0433, 0.0590] with seed 20261104, [0.0439, 0.0597] with seed 7, 2,000 draws each. Bootstrap interval ends move by about 0.0007 between seeds.

Twins, first 125 cells per class, 1,000 cells, base F1 0.8866 and base NK recall 1.000 on those cells:

| Twin | Macro F1 | NK recall |
|---|---|---|
| astra_lesion_twin1 | 0.8876 | 1.000 |
| astra_deep_twin1 | 0.8947 | 1.000 |
| astra_repair_twin1 | 0.8836 | 1.000 |
| astra_beyond_twin1 | 0.8921 | 1.000 |
| fable_lesion_twin1 | 0.9063 | 0.984 |
| fable_repair_twin1 | 0.8986 | 0.992 |

### 2. Offsets fitted on 2,000 practice cells

| Fit | Offsets B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC | Practice F1 raw to fitted | Test F1 |
|---|---|---|---|
| base | -2.25, 0.25, 0.75, 0.25, -0.5, -2.0, 0, 0 | 0.8760 to 0.9273 | 0.9306 |
| astra_beyond | -2.0, 1.0, 1.25, 0.25, -1.75, -2.25, -0.25, 0.75 | 0.8363 to 0.9366 | 0.9349 |

| Paired contrast | Difference | Percentile 95% interval |
|---|---|---|
| astra_repair raw minus base with offsets | -0.0015 | [-0.0083, 0.0046] |
| astra_beyond with its offsets minus base with its offsets | +0.0043 | [-0.0015, 0.0099] |
| astra_beyond raw minus base raw | -0.0609 | [-0.0691, -0.0531] |

### 3. Written networks, 4,000 test rows

| Net | Macro F1 | Units | Gene references | Out of vocabulary (dropped) |
|---|---|---|---|---|
| astra_r1 | 0.9093 | 47 | 584 | 0 |
| astra_r2 | 0.9099 | 47 | 634 | 4 |
| astra_r3 | 0.9071 | 33 | 571 | 1 |
| fable_r1 | 0.9223 | 19 | 1,432 | 0 |
| fable_r2 | 0.9127 | 14 | 730 | 9 |
| fable_r3 | 0.9188 | 20 | 695 | 0 |

Medians: astra 0.9093, fable 0.9188. All six are within the 64-unit limit.

astra_shuf, built with each written name mapped to the column at that name's position in episodes.json names: macro F1 0.0796, accuracy 0.1428. The same JSON read with real vocabulary positions scores 0.9082, which shows the model wrote real biology names and the scramble is what destroys the score.

### 4. Rules recomputed by hand

N6, computed from n6.jsonl and separately from all 21 gpu-host arrays. All 20 rows in n6.jsonl reproduce from the arrays (recall_base, recall, others_fall, to). Base.npy agrees with original.npy on argmax for 99.9% of the 1,000 cells, and the cells are the same as the twin indices.

| Type | Recall fall | Others fall | Twin fall | Twin others | LESIONED |
|---|---|---|---|---|---|
| B | 0.968 | 0.0237 | 0.000 | -0.0005 | yes |
| Plasma | 0.872 | -0.0017 | 0.008 | 0.0032 | yes |
| CD4T | 0.144 | 0.0145 | 0.008 | 0.0056 | no |
| CD8T | 0.048 | 0.0254 | -0.064 | 0.0123 | no |
| NK | 0.976 | -0.0095 | 0.016 | -0.0177 | yes |
| Monocyte | 0.840 | 0.0176 | 0.008 | -0.0025 | yes |
| Macrophage | 0.576 | -0.0080 | -0.072 | -0.0132 | yes |
| DC | 0.744 | 0.0312 | 0.024 | 0.0247 | no, others fall over 0.03 |

5 of 8 LESIONED, which PREREG-N6 calls PARTIAL. Every twin fails the rule. NK recall by layer: L4 1.000, L8 1.000, L12 1.000, L16 0.024, L20 0.000.

N1, from n1.jsonl: f_c 0.8692, f_a 0.0278, line 0.7851. Child interval [0.829, 0.899] sits above ancestor interval [0.021, 0.034], so not BLOCKED.

| k | Top arm F1 |
|---|---|
| 1 | 0.0278 |
| 2 | 0.0278 |
| 4 | 0.0278 |
| 8 | 0.0258 |
| 16 | 0.0358 |
| 32 | 0.0276 |
| 64 | 0.3101 |
| 128 | 0.6993 |
| 256 | 0.8730 |
| 512 | 0.8671 |

Smallest k at or above the line is 256, reached only in the exploratory N1b arms. No k up to 64 reaches it, so PREREG-N1 says NOT LOW RANK. Every row has 400 cells in its per column, 50 per type, so this file is the local replicate and not the 100 per type the cluster design. Reversions: blocks 0.0278, embeddings 0.8495, head 0.7821, LayerNorms 0.8593, embeddings plus head 0.7550.


The comparison with our working report that followed found no number in disagreement. It is left out here because it reviewed that report's prose, which is not in this repository.
