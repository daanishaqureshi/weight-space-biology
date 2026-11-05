# Can the NK answer be turned down?

In the paper: Experiment 1, Steering the NK Answer, the turning-down arm (the frozen edits, their scores and the script).

Limit: A constant on the label also meets the rule, and most cells go to CD8 T.

## Experiment

Can an edit stop the NK answer on NK cells and leave the other types alone, and does the recipe carry over to other types as a plain script?

## Methods

We scored both frozen edits on 500 test NK cells from 3 donors no session held. The rule asked NK recall to fall by at least 0.5, macro F1 over the other 7 types to fall by at most 0.03, and a random edit of equal size (a twin) not to meet those limits. The rule came before the layer-23 result. The layer-16 session used the same limits under a rule written after the layer-23 score. We scored one valid twin per edit, where the layer-23 rule asked for three. The script has its own rule, written first. It fixes the layer-16 edit's form, layer and strength, builds the edit from 32 practice cells per type with no LLM and no tuning, and scores on 125 test cells per type.

## Result

Layer 23: recall 0.004, other-type F1 +0.016. Layer 16, rank-one: recall 0.032, other-type F1 +0.003. Twins left recall at 1.000 on 125 cells, and a plain edit that projects the mean NK direction out of layer 18 left it at 0.982. As a script at layer 16 the edit met the rule on 5 of 8 types, which the rule calls partial. The recipe came from NK cells, so the fair count is 4 of the 7 other types.

![Result](figures/turn-down.png)

## Discussion

Most NK cells went to CD8 T, so macro F1 fell from 0.878 to 0.744, and the other types held only on a measure that sets NK cells aside. A constant subtracted from the NK label's score, with no edit, also meets both limits at recall 0.060. The edits also lower how well the NK label ranks NK cells, AUROC 0.996 to 0.771 at layer 16, which a constant cannot do, though that read is post hoc and cannot tell a targeted change from damage. Dendritic cells narrowly missed under the script, and CD4 and CD8 T kept most of their recall.

## How Astra got there

The layer-16 edit is written in closed form from measured activations, then tried at several strengths on practice cells. From its final answer:

> The edit reads an NK-associated direction, protected against non-NK class means and common gene-token activity, and subtracts the corresponding NK-versus-CD8 residual component.

Full logs: [`session-layer-23`](../02-what-carries-nk/session-layer-23/session.md), [`session-layer-16`](../02-what-carries-nk/session-layer-16/session.md).

## Files

Rules: [`rule.md`](rule.md) (the layer-23 rule, with amendments and their times, and the layer-16 session under Amendment 3) and [`rule-script.md`](rule-script.md). Scoring: `code/eval_edit.py`, `code/score_e.py`, `code/twins.py`, `code/n6.py`. Results: `results/edit_scores.json`, `results/n6.jsonl`, `results/depth/`, `results/offset_lesion.json`.

| File | Tensor | Values changed | Form | SHA-256 of the edited tensor |
|---|---|---|---|---|
| `layer-23.npz` | `gpt_neox.layers.23.mlp.dense_4h_to_h.bias` | 32 | sparse | `398366c4f5aac318...` |
| `layer-23.npz` | `gpt_neox.layers.23.mlp.dense_4h_to_h.weight` | 131,072 | rank-1 | `cc6de97caa467c3a...` |
| `layer-16.npz` | `gpt_neox.layers.16.mlp.dense_4h_to_h.bias` | 1,024 | sparse | `28d23ab1f298a77a...` |
| `layer-16.npz` | `gpt_neox.layers.16.mlp.dense_4h_to_h.weight` | 4,194,287 | rank-1 | `8b0ef2052506b62b...` |

Twins are not stored. `code/twins.py` rebuilds them from an edit and a seed. To apply an edit: `python scripts/try_it.py layer-16`.
