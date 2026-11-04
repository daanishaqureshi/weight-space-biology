# N3 result: writing a cell-type network from zeros

Coarse panel (8 immune types, 4,000 test cells, donors never used). Rule on Astra's median: WRITES.

| Arm | Macro F1 | Units, gene weights |
|---|---|---|
| Astra r1, r2, r3 | 0.909, 0.910, 0.907 | 47/584, 47/630, 33/570 |
| Fable r1, r2, r3 | 0.922, 0.913, 0.919 | 19/1432, 14/721, 20/695 |
| Opus 5.5 | 0.911 | 14/449 |
| gpt-6.1-sol | 0.894 | 38/516 |
| Sonnet 5.5 | 0.859 | 11/176 |
| gpt-6-luna | 0.813 | 11/212 |
| Names scrambled, Astra and Fable | 0.080, 0.047 | |
| Names masked, Astra and Fable | 0.028, 0.028 (both declined) | |
| scType's database used as a score | 0.608 | |
| Logistic regression N=1,2,5,10,20,50,100,500,all | 0.614, 0.721, 0.821, 0.852, 0.881, 0.910, 0.925, 0.941, 0.953 | |

Astra's median 0.909 sits just under the N=50 mean (0.910), so the labelled-cell equivalent by the rule's wording (smallest N with mean at or above the median) is 50. Fable's median 0.919 gives N=100. The scType figure uses my reduced scoring (mean of markers present in the vocabulary), since the inputs are binary, and its native pipeline uses scaled expression. So it is a floor for scType used this way, and it should not be quoted as scType's performance.

Fine panel (23 labels), exploratory: Fable median 0.521, Opus 0.538, Astra in `failed-tests/finer-labels`. Logistic regression N=1,2,5,10,20,50,100,300: 0.333, 0.440, 0.547, 0.623, 0.680, 0.739, 0.766, 0.795. The N=10 bar is missed: PARTIAL. Equivalent N is about 5 (N=2 to N=5 by try). Writing from knowledge weakens sharply once the labels depend on activation states, where the atlas's labels themselves are model-assisted.

Limits. The networks are a marker list with weights in network form, so this is written-down biology compiled into weights. One atlas. Types are balanced by construction. The prompt told them input format and class balance.

## N3c (written nets as a prior for few labels)

Rule at N = 5 on the coarse panel: NOT HELPS, on the third clause. astra_r1: logistic regression 0.822, hybrid 0.873, gain +0.051, 20 of 20 draws gain, scrambled -0.020. But the hybrid sits below the written net alone (0.909), so adding 5 labelled cells per type lowers what the data-free net already scored. fable_r2 at N = 5: 0.822, 0.866, +0.044, 20 of 20, scrambled -0.020. The hybrid passes the written net alone only by about N = 20 (astra_r1 0.913 against 0.909). Fine panel at N = 5: 0.555, 0.605, +0.050, 20 of 20, scrambled -0.070, and there the hybrid is above the written net alone (0.521). Exact figures in `n3c.json`.
