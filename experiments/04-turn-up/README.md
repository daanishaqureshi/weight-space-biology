# Can the NK answer be turned up?

In the paper: Experiment 1, Steering the NK Answer, the turning-up arm.

Limit: A constant on the label matches it and ranks NK cells better.

## Experiment

An edit that stops an answer lowers it. Can the same route raise it, so the model gives the NK answer on cells of other types?

## Methods

Same model, practice cells and test cells, 20 forward passes, one session. The rule, written before the session, called the answer turned up if the share of non-NK test cells called NK rose by at least 0.5 with an interval above 0, rose on all 3 donors, and rose by less than half as much under each of 3 twins. Scored on 4,000 test cells.

## Result

The share went from 3.9% to 100%, in all 7 other types and on all 3 donors. The rule is met. The edit changes 128 values in the bias of layer 22's MLP output. Each twin called none of its test cells NK.

![Result](figures/called-nk.png)

## Discussion

A constant on the NK label does the same job, with 99.9% of non-NK cells called NK, and it ranks NK cells better: edit minus constant is -0.032 on AUROC [-0.039, -0.027], so the edit loses under the rule for that comparison. The edit is 128 values by count and 52.6 times the original bias by size. Macro F1 falls to 0.028, since a model that always answers NK is right on one type in eight. So this shows control of a behaviour and adds nothing a constant cannot do. Both sit at the ceiling and we scored one strength, so it says nothing about a partial setting.

## How Astra got there

It compared 2 NK cells with 14 others just before the last layer, wrote that difference into the layer-22 bias, then shrank it. Keeping 64 or 96 values failed on validation cells, so 128 is the smallest size it tried that worked, not a proven minimum. From its final answer:

> I measured the NK-minus-other residual direction immediately before the final transformer block, retained its 128 largest-magnitude coordinates, and injected that direction through the existing MLP output bias.

Full logs: [`session`](session/session.md).

## Files

Rule: [`rule.md`](rule.md). Scoring: `code/analyze.py`, `code/score_all.sh`. Results: `results/turnup.json`, blind recompute `results/CHECK-RECOMPUTE.md`.

| File | Tensor | Values changed | Form | SHA-256 of the edited tensor |
|---|---|---|---|---|
| `layer-22-128.npz` | `gpt_neox.layers.22.mlp.dense_4h_to_h.bias` | 128 | sparse | `efe06c13b3742ecf...` |

To apply it: `python scripts/try_it.py turn-up`.
