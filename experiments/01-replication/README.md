# Does the math edit replicate?

In the paper: the replication check in the introduction, with the full record in the protocol's replication section.

Limit: At the source's sampling settings only, and the gain could all come from finishing answers.

## Experiment

Takehi et al. reported that an LLM lifted Qwen3.5-0.8B from 7.9% to 48.1% on MATH-500 by editing 0.016% of its weights. Before using the method on a biological model, we checked that one result.

## Methods

We rebuilt the edit from their published diff, checked both tensor hashes, and ran 200 problems, one sample each, at their sampling settings and grader. A random arm keeps the edit's columns and coefficients and swaps its main direction for a random one of equal norm, one draw. The rule was written before the result.

## Result

Edited 52.5% [45.5, 59.5], unedited 9.5% [5.5, 13.5], random direction 7.0% [3.5, 11.0]. The rule reads replicates and specific.

![Result](figures/accuracy.png)

## Discussion

The edited model hits the 32,768 token limit on 35.0% of answers, against 90.5% unedited. The unedited model finished 19 answers and all 19 were correct. So the whole gain could come from finishing answers, and we did not test that. It does not settle the [open issue](https://github.com/RikiyaT/lm_understand-logs/issues/4) on whether 7.9% reflects the model or those settings.

## How Astra got there

Astra did not run here. This is Takehi et al.'s edit, and we only rebuilt and scored it.

## Files

Rule: [`rule.md`](rule.md), written before any generation. The edit is `edit/edit.npz` with hashes in `edit/manifest.json`, and `code/apply_edit.py` applies it. Scoring: `code/run_arm.py`, `code/analyze.py`. Results: `results/analysis.json` and one file per arm, which hold each answer's head and tail.
