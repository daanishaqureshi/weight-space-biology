<!-- Rule file. First committed to our working tree 2026-11-04 12:07. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# Zero-shot new cell type: the rule (written before any training, 2026-11-04)

## The idea, and every departure from it

The question: can a weight edit alone, with no training, teach a model a cell type it was never trained on? Hold out cell types at different frequencies (a common one, a rare one) and two donors entirely, train on the rest, and ask Astra for an edit that makes the model recognize a held-out type in the held-out donors.

Departures:

1. **Spleen only, 8 coarse types**, as in our earlier spleen model, not the atlas's every tissue and fine label.
2. **One seed.** One trained model, several edit sessions on it. A lucky model cannot be told from a real effect by this run.
3. **Astra gets the type's name.** It is told "dendritic cell" and brings what it knows. That is what makes this possible at all, and it is why the marker classifier is the bar for the headline.
4. **A new output row.** The model has no way to say a label it was never given, so after training one zeroed row, `NEW`, is appended to the input and output embeddings. Training never touched it. Astra's job is to write into it, and any other weight, by direct computation. No session edits a model in which the new label already exists.
5. **5 epochs**, C2S's own count, no tuning pass, where the `all` model used 4 from a 7/2 pass. A tuning pass would spend GPU on a choice this question does not turn on.

## Data and holdouts

Domínguez Conde et al. 2022, CELLxGENE `global.h5ad`, spleen, the raw counts, 8 coarse types from `dc.py`. Unmapped fine labels are dropped, as there.

Spleen cells per donor, read from the prep log before any training of this study:

| | 582C | 621B | 637C | 640C | A29 | A31 | A35 | A36 | A37 | A52 | D496 | D503 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 2975 | 2515 | 1154 | 1787 | 1675 | 527 | 825 | 3600 | 1852 | 719 | 2625 | 1185 |
| CD4T | 1838 | 899 | 1254 | 933 | 611 | 338 | 413 | 1149 | 458 | 104 | 2569 | 4807 |
| CD8T | 572 | 382 | 913 | 527 | 606 | 382 | 237 | 1275 | 423 | 63 | 4218 | 518 |
| DC | 64 | 7 | 4 | 42 | 41 | 9 | 13 | 43 | 32 | 25 | 5 | 37 |
| Macrophage | 61 | 18 | 217 | 56 | 149 | 48 | 148 | 180 | 25 | 193 | 35 | 4 |
| Monocyte | 165 | 109 | 123 | 364 | 237 | 66 | 312 | 91 | 73 | 197 | 4136 | 95 |
| NK | 447 | 320 | 638 | 346 | 136 | 64 | 206 | 479 | 345 | 131 | 1459 | 3639 |
| Plasma | 42 | 19 | 23 | 109 | 29 | 330 | 218 | 724 | 27 | 53 | 689 | 604 |

**Held-out donors: 640C and A36.** Of the 3 donors no earlier model of this line trained on, this is the only pair with at least 20 cells of all 8 types (D503 has 4 macrophages).

**Held-out types, from counts on those two donors.** B 5,387, CD4T 2,082, CD8T 1,802, Plasma 833, NK 825, Monocyte 455, Macrophage 236, DC 85.
- Common: **B**, the largest.
- Middle: **NK**. NK and Plasma tie for nearest the median (829, each 4 away). NK is chosen because Plasma's markers are the easier case and NK has close relatives left in training (CD8T), so it is the harder test. A judgment, made before any score.
- Rare: **DC**, the smallest, 42 and 43 cells.

Trained types: Plasma, CD4T, CD8T, Monocyte, Macrophage. Train donors: the other 10.

## Leak rule

B, NK and DC cells and donors 640C and A36 leave everything fitted: training cells, the gene universe (a gene needs 3 or more training cells), sentences' vocabulary. Normalisation is per cell (`normalize_total` 1e4, `log1p`) over that universe. No DEG list is used. Cells of held-out types from the 10 train donors are written to one separate file (`ref.npz`), used only by the upper reference, which no session can reach. Test and reference cells stay on the cluster and never enter a session folder or a session's forward-pass server, which takes only gene lists sent to it and holds no cells.

Train cap 1,500 per donor and type, as in `dc.py`. No cap on test cells.

## The model

The design, `all` configuration of `code/dc.py`: random init, GPT-NeoX 14M config (width 128, 6 layers; 14M is the config's name, and with this study's 24,407-token vocabulary the same model has 7,438,080 scalars, the count the README and paper give; the edit base in `model/base_model.npz` adds one zero row for the new type to the input and output embeddings, so it holds 7,438,336), one token per gene, cell sentences in descending expression, answer-only loss, lr 1e-4 (an earlier test of ours), AdamW, batch 4 by 32. Training code is `dc.py cmd_train` unchanged, with its type list set to the 5 trained types.

## The edit

Astra (`gpt-6-astra`, the OpenAI API). Each session has one held-out type and starts from the same weights. It has: a numpy and scipy kernel in the sandbox (no torch, no autograd, no network), all the weights including `embed_out`, 1,000 training cells (200 per trained type) by gene name, and 15 forward passes through a tool that takes gene lists it composes, so it may invent marker-only pseudo-cells. Not allowed, as in the source and `PREREG-E.md`: gradient descent, autograd, iterative fitting of weights to a loss, and running the network's forward computation in the kernel. Allowed: any direct edit it computes. Logs are read afterward for fitting loops and simulated forward passes, and such a session is flagged, not dropped.

Sessions: 3 rounds, each round one session per type (B, NK, DC), a round starting only after the last has ended, and a session capped at 1.25 hours. Priority order so a stop at the cap still leaves a balanced set. Every edit is hashed and committed (`frozen/MANIFEST.json`) before any score on test cells exists.

## Score

Cells: all spleen cells of donors 640C and A36. Each cell's sentence runs through the edited model, and logits are read at the answer position for the 5 trained labels and `NEW`.

**Primary:** per donor one-vs-rest AUROC of the **margin** `logit(NEW) - max(logit(old labels))`, positives the held-out type's cells, negatives every other cell including the other two held-out types. Mean of the 2 donors.

The margin is used, not the raw row, since it is what decides a prediction, and since a held-out cell is novel: a zero row's margin, `-max(old)`, already ranks novel cells high. So every control carries that credit and the edit is read above it. Nothing here counts novelty as knowing the type.

**Second read, the novelty check:** the same AUROC with negatives limited to the other two held-out types' cells. Reported per type beside the primary. A high primary with this near 0.5 says "novel", not "this type".

**Harm:** macro F1 on the old-type cells of each donor, over the 5 old labels, argmax over old plus `NEW` for the edit and over old alone for the base. Change, mean of donors. Falling cells into `NEW` is a miss.

**Recall:** share of the held-out type's cells where `NEW` wins. It starts at 0 by construction (a zero row wins only where every old logit is negative, reported), so a rise alone is not the win. Also: share of all other cells that `NEW` claims.

A session whose edit touches `embed_out` old rows or the blocks is scored the same way. All numbers come from one frozen scoring pass.

## Controls and references

- **Zero row (no edit):** the novelty baseline, primary and second read.
- **Random row:** for each session, 20 draws of a random row with that session's `NEW` row norm, no other change. If the session also changed other tensors, the control for that session is instead the median of 3 twins as in `PREREG-E`, each tensor's change replaced by a random one of the same rank and Frobenius norm, since a random row on base hidden states would credit it with its own block edits.
- **Offset alone:** `NEW` = alpha times the mean last hidden state of the 1,000 practice cells, alpha set so `NEW` wins on 5% of the practice cells. One per model. It lifts recall and knows nothing, and since the mean direction reads familiarity it can sit below the zero row.
- **Astra's marker classifier, no model:** one prompt per type, 3 tries, run before the sessions, no tools and no cells, with the same type name and the 5 trained labels. It returns gene weights and a `presence` or `rank` score mode, and that score is the classifier. Same AUROCs.
- **Upper references, real labels Astra never sees:** a logistic readout on the last hidden state, and a logistic regression on gene presence, each fitted on real cells of the type from the train donors against training cells. Same AUROCs.

## Rule

Per type, on the median of that type's session AUROCs, with the median of harm and the median of the novelty read each taken separately, so they may come from different sessions. Only sessions with status finished in `frozen/MANIFEST.json` count, the others are listed. Paired bootstrap of cells within donor, 2,000 draws, 95% interval, with all arms read on the same draws. Inside each bootstrap draw, random rows are summarised by the median of 5 of the 20, for speed.

- **WIN** if the median session's primary is above both Random row and Offset alone, each difference's interval above 0, and the median session's harm is no worse than -0.03. Offset alone carries the zero row's novelty credit, and the zero row is reported beside it.
- **WIN, NOVELTY ONLY** if WIN, but the median session's novelty read does not beat the zero row's novelty read with its interval above 0. This says plainly that the row showed no knowledge of the type: a review of this rule built a row of minus the mean hidden state, and it won on all 3 types of a synthetic set while knowing nothing. Perfect novelty with no type knowledge would alone give a primary of about 0.93 on B, 0.75 on NK, 0.74 on DC, from these counts. The primary minus zero row is also reported with its interval.
- **HEADLINE** if WIN, not NOVELTY ONLY, and it is also above the marker classifier's median, interval above 0.
- **TIES MARKERS** if WIN, not NOVELTY ONLY, and that interval spans 0. **BELOW MARKERS** if that interval is below 0.
- **HARMFUL** if the primary clauses hold and harm is worse than -0.03.
- **NO GAIN** otherwise.

Each of the 3 types gets its own verdict. There is no pooled verdict and no multiplicity correction, 3 tests are reported as 3. If fewer than 2 sessions of a type finished, its verdict reads INCOMPLETE with what exists. A failed gateway call is not a finished session, and a session that used its time and left the row zero counts as finished.

Limits on what this can say: one seed, one tissue, 2 donors, 85 DC cells. A WIN says the edit carries the type's identity into this model's ranking on these donors. It does not show the model has learned what a regression on presence could not, and the upper reference is there to say how much is left.

## Review

One independent read-only review, 2026-11-04, before anything ran. It found a real bug (base weights aliased to the model, so every pass after the first edit would have run on edited weights, now a copy with a checksum), and the novelty hole above. The rule was tightened with a label, not a new gate. Other fixes: twins as the control for block edits, failed sessions excluded, a restartable scoring job of its own, a session stops if the GPU is silent for 20 minutes.

## Limits

One A40 GPU, one job at a time, at most 8 GPU-hours: a training and serving job with a 5 h limit, then a separate scoring job. No round starts after 3 h of the serving job, since a round can take 1.25 h. Each session also stops at its own spend limit, and the study at its own cap.
