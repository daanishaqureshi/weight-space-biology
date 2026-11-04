# notes
- 2000 practice cells, 250 per class, 8 classes. No donor field.

## Findings so far
- Baseline macroF1 (2000 practice) 0.876. Confusions: Macro->Mono 63, CD8->NK 38, Plasma->B 26, DC->Mono 29, DC->B 14, CD4<->CD8 ~44.
- Pairwise AUCs of label scores are 0.96-0.999: evidence is good, thresholds biased toward B and monocyte (~2 nats).
- Logit attribution at final position: discrimination written almost entirely by layer 23 ATTENTION output (true-contrast 3.6 vs <=0.5 others); MLP23 0.24.
- Constant part of layer-23 attn write favors B over plasma by ~2 nats; mono/macro offset small but macrophage evidence weak.
- Edit 1: delta (min-norm, |delta|~ small) added to layers.23.attention.dense.bias to shift first-token logits: B -2, plasma +.5, CD +.25, NK -.75, mono -1.75, DC +.25, '4' +.25, '8' -.25; continuation tokens constrained 0.

- CORRECTION: tool's resid24 is the post-final-LN output (g~3.52). True final sigma ~1.27 => bias gain 2.75x; delta scaled to 0.36.
- Layer-23 head group ablations (4 groups of 4 heads, sub200): no effect on F1 (0.849 -> 0.85). Proper attribution: evidence comes from layers 17-21 (mostly MLP) and MLP23; attn23 remainder ~0.
