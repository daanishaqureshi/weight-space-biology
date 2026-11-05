# Can an LLM write a cell-type network from scratch?

In the paper: Experiment 4, Writing a Cell-Type Network From Scratch.

Limit: 2,000 gene inputs, up to 64 units, 8 outputs, and known markers in network form.

## Experiment

Every section so far edits a trained model. Here Astra writes the weights of a new network itself, with no labelled cells, no tools and no gradients.

## Methods

A written network has 2,000 binary gene inputs, up to 64 ReLU units and 8 outputs, with every weight starting at 0. It is not a foundation model. Astra got the 8 types, the input format, that classes are balanced, and 2,000 gene names, and replied once, 3 times. The rule, written before the result, set the bar at logistic regression with 10 labelled cells per type, and required scrambled and masked names to stay under 0.25. Scored on 4,000 test cells.

## Result

Median macro F1 0.909 against the bar of 0.852, so the rule reads writes. Scrambled names give 0.080. With masked names, 0.028, Astra declined and wrote one unit. C2S itself scores 0.878, and the scType marker database in our simple scoring reaches 0.608, which is a floor for that database and not its own pipeline.

![Result](figures/written.png)

## Discussion

We read these networks as known markers in network form, ran no test for anything beyond that, and claim no new biology. Our one check on that reading is weak: 20% to 23% of the positively weighted genes are in scType's lists, which hold only 63 positive genes in this vocabulary. Written networks fell below their bar on finer labels, in [`failed-tests`](../../failed-tests/README.md).

## How Astra got there

It replied once, with no tools, so the reply is the whole record. Its first lines say what it relied on, and with masked names it declined:

> I relied on established lineage markers and redundant immune-cell expression programs, with little weight on generic housekeeping genes.
> 
> The genes are anonymized, with no mapping to biological markers. Without that mapping or data, I cannot justify gene-specific weights.

## Files

Rule: [`rule.md`](rule.md). In `networks/`, each `.prompt.txt` is what the model got and each `.reply.md` is its reply, which holds the weights. The other models are in `networks/other-models/`. Scoring: `code/n3_score.py`. Results: `results/scores.json`, `results/regression_curve.json`, `results/sctype.json`.
