# Can an edit teach a model to name a cell type it never saw?

In the paper: Experiment 2, Adding a Cell Type the Model Never Saw.

Limit: Only the B edit meets every clause of the rule, and a marker list with no model finds more of these cells.

## Experiment

A small C2S model, fine-tuned by one of us to name cell types in plain words, never saw NK, B or dendritic cells as answers. Can an edit Astra writes from each type's name, with no cell of that type and no training, make the model answer with the new name on donors it never saw?

## Methods

The model is a C2S-14m (GPT-NeoX, 6 layers, width 128) fine-tuned on the Domínguez Conde immune atlas with NK, B and dendritic cells and two donors held out. It answers in words, and an answer counts only if it is exactly the label. Each type got 3 sessions, and every session started from the original weights, so there are 9 separate edited copies and never one model that knows all three types. Astra had 990 practice cells of the 18 seen types and 15 runs of the model on gene lists it wrote. Every edit was frozen before any score existed. We scored all 10,000 cells of the two held-out donors, 5,000 of the seen types and 5,000 of the held-out types. The rule was written before any edit, and its last two clauses were added before any score. It asks the edit's recall to beat a random edit of equal size and a constant on the label's tokens (a fixed boost to the label's score, with no weight change), seen-type accuracy to fall by no more than 0.03, at most 5% of other cells to get the new label, and the edit's recall minus that share to beat the same figure for the constant.

## Result

Before the edit the model never gave these answers. After it, the median session answered "NK cell" for 0.787 of NK cells, "B cell" for 0.336 of B cells and "dendritic cell" for 0.495 of dendritic cells. Sessions ranged from 0.043 to 0.931 for NK, 0.076 to 0.393 for B and 0.248 to 0.581 for dendritic. Accuracy on the seen types went from 0.823 to 0.789, 0.812 and 0.818. A constant on the label's tokens reached 0.242, 0.016 and 0.000, and the random edits 0, since spreading the same change over every row mostly does nothing (in one dendritic session it broke the model instead). Only the B edit met every clause of the rule. The NK edit lowered seen-type accuracy by 0.034, just past the limit, and the dendritic edit gave its label to 8.4% of other cells.

![Result](figures/recall.png)

## Discussion

A marker gene list Astra wrote for each type, with no model, finds more of these cells. Set to give the label to as many other cells as each edit did, it finds 0.967 of NK cells, 0.927 of B cells and 0.866 of dendritic cells (median of 3 sessions). So the model already separates these cells internally, the edit attaches the new name to that signal, and the model ends up no better than the list. Beating that list is the bar for a full study. The base model was pretrained on this atlas's cells with no labels, so it had seen these types' expression and never their names. One model, one seed, two donors, and dendritic rests on 105 cells.

## How Astra got there

Every session changed only the embedding rows of the new label's own tokens, 256 to 768 numbers out of about 14 million. Astra built synthetic cells from marker genes it knew, read the model's last hidden state on them, and set the output row of the label's first token along the difference from matched controls (in two dendritic sessions, the rows of all three of its tokens), then scaled it so practice accuracy barely moved. For NK and B it copied the input row of "animal" into the new token's row. "Animal cell" is one of the 18 seen labels, so the model already knew to finish that token with "cell". From its final answer in the first NK session:

> a direct, covariance-whitened contrast between synthetic NK-marker probes and matched marker-ablated controls, with a conservative decision threshold.
> 
> **Important limitation:** these are synthetic biological probes, not real NK validation.

Full logs: [`NK_r1`](sessions/NK_r1/session.md), [`NK_r2`](sessions/NK_r2/session.md), [`NK_r3`](sessions/NK_r3/session.md), [`B_r1`](sessions/B_r1/session.md), [`B_r2`](sessions/B_r2/session.md), [`B_r3`](sessions/B_r3/session.md), [`DC_r1`](sessions/DC_r1/session.md), [`DC_r2`](sessions/DC_r2/session.md), [`DC_r3`](sessions/DC_r3/session.md).

## Files

Rule: [`rule.md`](rule.md), written before any edit, with Amendment 1 (the limit on other cells given the label) committed before any score. Scoring: `code/analyze.py`, which `scripts/recompute.py` runs on `scores/`. Results: `results/analysis.json`, blind recompute `results/CHECK-RECOMPUTE.md`, Astra's marker lists `results/markers/`. The fine-tuned model is not in this repository, so each edit below is stored as its changed values, with the SHA-256 of the base and edited tensor in the `.json` beside it.

| File | Tensor | Values changed | Form | SHA-256 of the edited tensor |
|---|---|---|---|---|
| `NK_r1.npz` | `embed_out.weight` | 128 | sparse | `4ba57c186d02b749...` |
| `NK_r1.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `18c55d763205361b...` |
| `NK_r2.npz` | `embed_out.weight` | 128 | sparse | `4005cd7672b98f79...` |
| `NK_r2.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `18c55d763205361b...` |
| `NK_r3.npz` | `embed_out.weight` | 128 | sparse | `01809ebbad707a2c...` |
| `NK_r3.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `18c55d763205361b...` |
| `B_r1.npz` | `embed_out.weight` | 128 | sparse | `2ec254719e3ed95f...` |
| `B_r1.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `38b3090ba480d063...` |
| `B_r2.npz` | `embed_out.weight` | 128 | sparse | `09c9a9e6c3d3eb9a...` |
| `B_r2.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `c5764597a46a7c4f...` |
| `B_r3.npz` | `embed_out.weight` | 128 | sparse | `132185ce8bb92327...` |
| `B_r3.npz` | `gpt_neox.embed_in.weight` | 128 | sparse | `c5764597a46a7c4f...` |
| `DC_r1.npz` | `embed_out.weight` | 384 | sparse | `72ae6095db0ccf03...` |
| `DC_r1.npz` | `gpt_neox.embed_in.weight` | 384 | sparse | `3102716ad4582b64...` |
| `DC_r2.npz` | `embed_out.weight` | 384 | sparse | `9855ed86535423b2...` |
| `DC_r3.npz` | `embed_out.weight` | 128 | sparse | `ffb700fdda373214...` |
| `DC_r3.npz` | `gpt_neox.embed_in.weight` | 384 | sparse | `d96affc9d6dfb049...` |
