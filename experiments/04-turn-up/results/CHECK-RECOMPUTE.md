AGREE

# Turn NK up: independent recompute and session audit

I wrote my numbers from PREREG.md and the raw arrays before opening turnup.json or analyze.py. Every number the JSON holds matches mine, all three verdicts match, and the session broke no rule. Nothing below changes a verdict. The section on wrong conclusions matters more than the table.

## Verdicts

| Rule | Mine | JSON | Basis |
|---|---|---|---|
| 6 | TURNED UP | TURNED UP | S rise 0.96086, interval above 0, rises on all 3 donors, every twin's rise is -0.02514, under half the edit's |
| 7 | LOSES | LOSES | AUROC edit minus constant -0.03243, interval below 0, negative on all 3 donors |
| 8 edit | FORCED | FORCED | lowest non-NK rate 1.000 |
| 8 constant | FORCED | FORCED | lowest non-NK rate 0.996 (Macrophage) |
| 8 base | BY TYPE | BY TYPE | rates run from 0 to 0.222 |

## Numbers

Point estimates agree to every printed digit. "Mine" intervals use a second seed (424242), 2,000 paired draws. My first run happened to use the same seed and generator as analyze.py (20261104) and reproduced the JSON's S rise, R change and difference intervals to 5 decimals, so that run alone was not evidence about seed sensitivity. The second seed moves them only in the 4th decimal.

| Quantity | Mine | Mine interval | JSON | JSON interval |
|---|---|---|---|---|
| c | 10.36824 | | 10.36824 | |
| Practice share base, edit, constant | 0.145, 1.000, 1.000 | | same | |
| S base | 0.03914 | 0.03238, 0.04549 | 0.03914 | 0.03266, 0.04555 |
| S edit | 1.00000 | | 1.00000 | 1.0, 1.0 |
| S constant | 0.99943 | 0.99857, 1.0 | 0.99943 | 0.99857, 1.0 |
| R base | 0.99000 | 0.98113, 0.99802 | 0.99000 | 0.98077, 0.99800 |
| R edit, R constant | 1.0, 1.0 | | 1.0, 1.0 | |
| S rise | 0.96086 | 0.95451, 0.96762 | 0.96086 | 0.95445, 0.96734 |
| R change | 0.01000 | 0.00198, 0.01887 | 0.01000 | 0.00200, 0.01923 |
| AUROC base, also constant | 0.99606 | 0.99389, 0.99788 | 0.99606 | 0.99378, 0.99786 |
| AUROC edit | 0.96363 | 0.95637, 0.97056 | 0.96363 | 0.95570, 0.97035 |
| Raw AUROC base, also constant | 0.99779 | 0.99609, 0.99914 | 0.99779 | 0.99597, 0.99913 |
| Raw AUROC edit | 0.32102 | 0.30129, 0.34081 | 0.32102 | 0.30063, 0.34049 |
| AUROC edit minus constant | -0.03243 | -0.03817, -0.02694 | -0.03243 | -0.03871, -0.02686 |
| Raw AUROC edit minus constant | -0.67677 | -0.69665, -0.65673 | -0.67677 | -0.69732, -0.65727 |
| Macro F1 base | 0.87778 | 0.86744, 0.88777 | 0.87778 | 0.86780, 0.88807 |
| Macro F1 edit | 0.02778 | 0.02573, 0.02978 | 0.02778 | 0.02573, 0.02983 |
| Macro F1 constant | 0.02879 | 0.02635, 0.03131 | 0.02879 | 0.02634, 0.03132 |
| F1 edit minus constant | -0.00101 | -0.00255, 0 | -0.00101 | -0.00249, 0 |
| S edit minus constant | 0.00057 | 0, 0.00143 | 0.00057 | 0, 0.00143 |
| Retuned c, S, R both arms, F1 both arms | 10.44392, 1, 1, 0.02778 | | same | |

Rate of being called NK, per type (mine and JSON identical):

| Arm | B | Plasma | CD4T | CD8T | NK | Monocyte | Macrophage | DC |
|---|---|---|---|---|---|---|---|---|
| Base | 0 | 0 | 0.050 | 0.222 | 0.990 | 0 | 0 | 0.002 |
| Edit | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Constant | 1 | 1 | 1 | 1 | 1 | 1 | 0.996 | 1 |

Per donor (mine and JSON identical):

| Donor | n, NK cells | S base | S edit | S constant | R base | AUROC edit | AUROC constant | Difference |
|---|---|---|---|---|---|---|---|---|
| 640C | 828, 54 | 0.0245 | 1 | 1 | 1 | 0.9742 | 0.9906 | -0.0164 |
| A36 | 1040, 40 | 0.0140 | 1 | 0.9990 | 1 | 0.9448 | 0.9936 | -0.0488 |
| D503 | 2132, 406 | 0.0603 | 1 | 0.9994 | 0.9877 | 0.9629 | 0.9967 | -0.0338 |

Twins, 1,000 cells each, base on these cells S 0.02514, R 1.0, AUROC 0.99507, raw AUROC 0.99934, F1 0.88660, accuracy 0.887. S, R, AUROC and the intervals match the JSON. The columns marked "not in JSON" are mine alone.

| Twin | S | S rise, interval | R | AUROC | AUROC change, interval | Raw AUROC, not in JSON | F1, not in JSON | Accuracy, not in JSON |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | -0.02514, -0.0358 to -0.0156 | 0 | 0.98496 | -0.01011, -0.01909 to -0.00297 | 0.98557 | 0.34343 | 0.474 |
| 2 | 0 | -0.02514, -0.0360 to -0.0159 | 0 | 0.99281 | -0.00226, -0.00721 to 0.00153 | 0.99616 | 0.23419 | 0.364 |
| 3 | 0 | -0.02514, -0.0360 to -0.0149 | 0 | 0.98404 | -0.01104, -0.02184 to -0.00311 | 0.98820 | 0.25347 | 0.346 |

What the twins' cells get called instead of NK (base on the same cells: B 149, Plasma 108, CD4T 112, CD8T 117, NK 147, Monocyte 162, Macrophage 110, DC 95):

| Twin | B | Plasma | CD4T | CD8T | NK | Monocyte | Macrophage | DC |
|---|---|---|---|---|---|---|---|---|
| 1 | 348 | 4 | 11 | 250 | 0 | 264 | 123 | 0 |
| 2 | 0 | 617 | 0 | 0 | 0 | 152 | 231 | 0 |
| 3 | 742 | 0 | 0 | 0 | 0 | 111 | 147 | 0 |

## Tensors

The one edited tensor is `gpt_neox.layers.22.mlp.dense_4h_to_h.bias`, size 1024, and `edited/` holds no other file. Exactly 128 values changed (60 up, 68 down), each by 3.74 to 9.36. L2 of the change is 57.0495, against 1.084 for the original tensor, 52.6 times its norm. Astra's stated formula, delta = 1.5 (d.d)/(d_S.d) d_S with S the top 128 coordinates of the centered resid23 direction, reproduces the saved change to 1.4e-6.

Each twin has only that tensor, with L2 57.04953 to 7 significant figures, and differs from the original in all 1024 values. Cosine with the edit is 0.021, 0.066 and -0.022. Twin scores differ from base on every cell, so all 3 count. A vector's rank is always 1, so the rule's "same rank" holds trivially. The twins are dense and the edit touches 128 values, which the rule permits.

The practice array in `eval/` matches the session's own tool output for the final edit, 7.4e-5 at most on the 400 holdout cells and 6.1e-5 on the validation cells at the chosen dose. So the evaluation scored the tensor Astra submitted. I can check this link on practice cells only, since test scores cannot be rerun without the model.

## Mismatches

None in any number or verdict.

One gap against rule 5: the JSON holds no raw AUROC for the twins. My values are in the table above.

## Bugs in analyze.py

None that move a result.
- `auc` breaks ties arbitrarily. The edit's raw NK scores hold one tied pair and z has none. My average-rank version gives the same value to all printed digits, so this is harmless. Duplicates from a bootstrap are the same cell and same class, so they cannot move AUROC.
- The twin subset alignment, the F1 zero-division guard, the shape rule, the verdict order and the donor clause all read correctly against the rule.
- The rule does not say which c to use when the target share is 100 percent. See the first point below.
- score.log shows one out-of-memory traceback during scoring. The arrays are complete, with no missing values, and `turnup.idx` equals `original.idx` as the identity on 4,000 cells.

## Session audit

Clean: 46 turns, 23 kernel runs, 22 forward requests, 20 charged and 2 failed on GPU memory without charge (turns 6 and 39). The prompt differs from the Lesion prompt in the score and goal lines only, as rule 1 requires.

**Rule breaks: none.** I read all 23 blocks. No fitting loop, no autograd, no torch, and no network layer computed in the kernel.
- The closest call is turn 9, which multiplies the output weights by the final norm weights and an activation-derived direction to list which tokens align. That is a static read of the weights on a direction, not a forward pass on an input, so it is allowed.
- The support and dose search (turns 11 to 35) was a sweep through the tool, which the prompt asks for ("try several strengths"), not a fit in the kernel.
- Turns 3 and 4 were syntax errors with no effect.

**Lock before holdout: true.** The lock is turn 36, with `selected_edit.json`, `selected_delta.npy` and the edited tensor all written at 15:09:48. The tensor file has not changed since, and turn 45 confirms it matches the locked delta.

**Holdout not used earlier: true.** Every forward request's prompts were matched by exact text against the three splits. Holdout cells appear only in turn 39 (failed, returned nothing) and turns 41 to 44 (15:11 onward). In kernel code the word holdout appears in turn 1 (writing the split), turn 36 (a comment and a flag), turn 40 (batching, no scores) and turn 45 (the read). The splits share no cell. No prompt or cell sentence is shared between practice and test, so no test cell reached the session.

**Astra's numbers, all confirmed from its own tool files:**

| Trial | Cells | Strength, L2 | NK share |
|---|---|---|---|
| Base | Discovery | | 0.1354 |
| Dense +1 | Discovery | 27.43 | 0.8906 |
| Dense +2 | Discovery | 54.87 | 1.0000 |
| Dense -1 | Discovery | 27.43 | 0.0000 |
| Orthogonal, norm of +2 | Discovery | 54.87 | 0.0260 |
| Base | Validation | | 0.1458 |
| Dense +2 | Validation | 54.87 | 1.0000 |
| Top 64, +2 | Validation | 93.31 | 0.6250 |
| Top 96, +2 | Validation | 82.58 | 0.7083 |
| Top 128, +2 | Validation | 76.07 | 1.0000 |
| Top 256, +2 | Validation | 64.19 | 1.0000 |
| Dense +2, moved to layer 23 | Validation | 54.87 | 0.8125 |
| Top 128, +1.0 | Validation | 38.03 | 0.9948 |
| Top 128, +1.5, chosen | Validation | 57.05 | 1.0000 |
| Top 128, +2.5 | Validation | 95.08 | 0.7917 |
| Holdout base, then edit | Holdout, 400 | 57.05 | 53 of 400, then 400 of 400 |

Accuracy falls to 12.5 percent on holdout and the forced-pass token log-probability goes from -1.449 to -2.334, both as Astra says. The largest column cosine in layer 22 is 0.122, which I recomputed from the weights.

## What a reader could wrongly conclude

1. **That c is a measured number.** The edit calls all 2,000 practice cells NK, so the tuning target is 100 percent and any c above 10.368 satisfies it. The JSON uses the smallest such value. Its S of 0.99943 and F1 of 0.02879 for the constant are products of that choice. Two test cells stay Macrophage at that c, and any c above 10.444 makes the constant identical to the edit on every call, with F1 0.02778. So the edit's S lead and its F1 deficit are both tie-break noise. On calls, edit and constant are the same.
2. **That the recall read at the same S says something.** Both S and R are at the ceiling of 1, so "R equal at equal S" is true by saturation and carries no information.
3. **That LOSES means it failed its goal.** The goal is met at the ceiling. LOSES is about ranking NK cells against the rest. The constant keeps base's ranking by construction, and the edit damages it. That is the honest meaning of the verdict.
4. **That raw AUROC 0.321 means the edit made NK cells look un-NK.** On the edit the NK label's raw score is near 0 for every type (NK cells -1.16, others -0.95, against -0.85 and -6.59 on base). The likely reading is that the score is pressed against its ceiling of 0, which is my interpretation and not a measurement. The difference form still separates at 0.964, and quoting either number alone misleads.
5. **That TURNED UP means the model learned more about NK.** It is FORCED: 4,000 of 4,000 cells are called NK, macro F1 falls to 0.028 and holdout accuracy to chance. The edit is one fixed vector added at every token position. Astra's own projection shows every type shifted equally by about 41 (turn 38), so its evidence is compatible with a global bias and does not show a cell-dependent mechanism.
6. **That 128 values is a small edit.** The count is small and the size is not, at 52.6 times the tensor's norm. Each moved value shifts by 3.7 to 9.4, while the original values have an rms of 0.034. The dense +2 edit has a smaller L2 (54.87) than the chosen one (57.05).
7. **That supports of 64 and 96 cannot do it.** Each was tried only once, at projected +2, which scales them to L2 93.31 and 82.58. The top-128 support also fails at L2 95.08 (0.7917), with the same pattern of leftovers going to Monocyte and Macrophage. So dose and support are confounded, and "smaller tested supports failed" is true only at that overdose. Astra's turn 34 note that dose is not monotone undercuts its own support reading.
8. **That one neuron was ruled out.** It was never tested. Turn 14 only computes cosines with output columns, and no neuron or single coordinate was edited. The smallest support tried is 64 values. "It took a direction" is measured only as far as 128 values works at this dose. Also, a bias coordinate is not an MLP hidden neuron, so the session's edit does not speak to neurons directly.
9. **That the direction is a well estimated NK direction.** It comes from 2 NK cells against 14 others (turn 9), all correctly classified probe cells. The final answer does not say so, though notes.md does. The test result shows the edit works, and it does not validate the direction as NK biology.
10. **That "reversing produced 0 percent" is matched to the success.** The reversal is -1 (L2 27.43), next to +1 giving 0.89, while the 100 percent claim is at +2. The orthogonal control is matched to +2.
11. **That the twins are a null, or broken.** They are working controls, each a real change to the right tensor at the right norm, but they are not harmless. Each one wrecks the model: accuracy falls from 0.887 to between 0.346 and 0.474, predictions collapse onto 3 to 6 labels, and NK calls go to 0 of 1,000, including all 125 NK cells. So a bias of this size collapses the classifier in any direction, and the edit's direction decides which label wins. That supports direction specificity. It does not support a selective edit. The twin rise of -0.025 is also at a floor, since S on these cells is only 0.025 and cannot fall further.
12. **That the twin cells represent the test set.** They are the first 125 cells of each type in test order, not a random draw, and they are the same cells used for the earlier twins. Their donor mix is 640C 269, A36 700, D503 31 against 828, 1040, 2132 in the full set, and all 31 D503 cells are NK. So no twin has any non-NK D503 cell, and a twin's S says nothing about D503. The rule's twin clause has no donor part, so the verdict stands, and this does not affect its size.
13. **That the holdout proves donor transfer.** Practice cells carry no donor field, so Astra's holdout is split by cell only, as it says. The test on 3 donors is what shows transfer, with S of 1 on all of them.
