# Can LLMs Program the Weights of Biological Models?

Daanish Qureshi, Aakash Patel, Syed Asad Rizvi and David van Dijk. Yale University.

Weight-space programming means an LLM edits a network's weights directly, with no gradients and no training. We tried it on Cell2Sentence (C2S), a language model of single-cell RNA data, using GPT-6 Astra as an agent in a sandbox. Astra stopped C2S from answering natural killer (NK) on NK cells on donors it never saw, forced that answer on every cell, added a cell type to a smaller model that had never seen it, and wrote a small classifier with no labelled cells. Each result has a limit that matters, and a constant or a marker list often does as well. This repository holds how Astra got each answer: its prompts, its logs, its notes and its frozen edits.

![Four results, each next to the control that limits it](figures/overview.png)

## Results

| In the paper | Question | Result | Limit |
|---|---|---|---|
| Replication check | [Math edit on MATH-500](experiments/01-replication) | 52.5% correct against 9.5% unedited, random direction 7.0% | At the source's sampling settings only, and the gain could all come from finishing answers |
| Experiment 1, Appendix A | [Two sessions looking inside C2S](experiments/02-what-carries-nk) | A direction at one layer, not a few neurons | Astra's own readings on practice cells, no rule, one neuron tried |
| Experiment 1, down | [Stop the NK answer](experiments/03-turn-down) | NK recall 0.990 to 0.032 with a rank-one edit, twin 1.000 | A constant on the label also meets the rule, and most cells go to CD8 T |
| Experiment 1, up | [Raise the NK answer](experiments/04-turn-up) | Non-NK cells called NK 3.9% to 100% with a 128-value edit | A constant on the label matches it and ranks NK cells better |
| Experiment 2 | [Add a cell type the model never saw](experiments/05-new-behaviour) | AUROC 0.999 B, 0.996 NK, 0.876 dendritic, no training | A marker list with no model ties or edges it, and NK recall is 0.135 |
| Experiment 3 | [Write a classifier in one reply](experiments/06-write-from-scratch) | Macro F1 0.909, names scrambled 0.080 | 2,000 gene inputs, up to 64 units, 8 outputs, and known markers in network form |

All C2S results are one model, one atlas and 8 coarse types, on the same three test donors, with one primary session per prompt, and later rules came after earlier scores on those same test cells. We claim no new biology.

**Numbering.** The paper has three experiments, and the folders keep the numbers of the order the work ran, because the code, logs and links use those paths. The replication check (`01`) is in the paper's introduction. Experiment 1, steering the NK answer, is three folders: Astra's search for where the answer lives (`02`, the paper's Appendix A), the turning-down arm with its frozen edits and scores (`03`) and the turning-up arm (`04`). Experiment 2 is `05` and Experiment 3 is `06`.

**Terms.** Practice cells are what Astra could use, 2,000 cells from other donors. Test cells are 4,000 cells from 3 donors no session held. A twin is a random edit of the same size and rank as Astra's. A constant is one fixed number added to a label's score, with no change to the model. The empty row is the new label's output row left at zero. Recall is the share of a type's cells the model labels as that type, macro F1 averages F1 over the types, and AUROC here is the chance a cell of the type outranks another cell. Fable is Claude Fable, a second model we tried in some of the failed tests.

**Failed tests.** These are cut from the paper and kept in [`failed-tests`](failed-tests/README.md) and Appendix B of the [protocol](paper/protocol.pdf), with their records. Making C2S better at typing cells did no better than eight label constants. A second try, with constants free, showed no gain. Fable's stopping and repair sessions broke a session rule. Written networks fell below their bar on finer labels, and a written network did not help as a prior for few labels. C2S's fine-tune was not low rank, and head lesions in ESM2 did not separate two abilities.

## Each experiment

<details>
<summary><b>Replication check. Does the math edit replicate?</b></summary>

**Experiment.** Takehi et al. reported that an LLM lifted Qwen3.5-0.8B from 7.9% to 48.1% on MATH-500 by editing 0.016% of its weights. Before using the method on a biological model, we checked that one result.

**Methods.** We rebuilt the edit from their published diff, checked both tensor hashes, and ran 200 problems, one sample each, at their sampling settings and grader. A random arm keeps the edit's columns and coefficients and swaps its main direction for a random one of equal norm, one draw. The rule was written before the result.

**Result.** Edited 52.5% [45.5, 59.5], unedited 9.5% [5.5, 13.5], random direction 7.0% [3.5, 11.0]. The rule reads replicates and specific.

**Discussion.** The edited model hits the 32,768 token limit on 35.0% of answers, against 90.5% unedited. The unedited model finished 19 answers and all 19 were correct. So the whole gain could come from finishing answers, and we did not test that. It does not settle the [open issue](https://github.com/RikiyaT/lm_understand-logs/issues/4) on whether 7.9% reflects the model or those settings.

**How Astra got there.** Astra did not run here. This is Takehi et al.'s edit, and we only rebuilt and scored it.

[Everything for this experiment](experiments/01-replication): prompt, rule, code, results, edit.

</details>

<details>
<summary><b>Experiment 1, Appendix A. What in the model carries the NK answer?</b></summary>

**Experiment.** We gave Astra the weights of C2S and asked it to remove the model's recognition of natural killer (NK) cells, and told it to find where that function lives before changing anything.

**Methods.** Python kernel with numpy and scipy, no autograd, 2,000 labelled practice cells, and a forward tool that runs the model on cells it chooses and returns activations. One session was free to edit anywhere and landed in layer 23. A second was confined to layers 0 to 16. No decision rule applies here, since these are Astra's readings.

**Result.** On layer 23, deleting the NK-against-CD8 T direction was weak. Neuron 843, the most aligned single neuron, failed. Pushing against the model's readout of the word "natural" when the NK direction appears worked, and took practice recall to 0.08 at strength 0.5.

**Discussion.** What Astra found to act on is a direction, a pattern of values across many neurons at one layer. Deleting it does little, while an edit that reads it and writes against a label's readout stops the answer. So it is where an edit can read the NK signal, and we have not shown it is the only place the answer lives. Astra tried one single neuron, and we did not search the others.

**How Astra got there.** It compared practice NK cells with CD8 T cells, tested causes, rejected the neuron, then tried rerouting. From its notes:

> Neuron843 reversal strength4: NK recall 0.920, other7 F1 0.8768. Token affinities reveal generic CD suppression, so reject neuron843 as NK-specific.
> 
> NK-gated MLP23 reroute strength0.5: dev NK recall 0.080, other7 F1 0.8799.

Full logs: [session-layer-23](experiments/02-what-carries-nk/session-layer-23/session.md), [session-layer-16](experiments/02-what-carries-nk/session-layer-16/session.md).

[Everything for this experiment](experiments/02-what-carries-nk): prompt, rule, code, results, edit.

</details>

<details>
<summary><b>Experiment 1, down. Can the NK answer be turned down?</b></summary>

**Experiment.** Can an edit stop the NK answer on NK cells and leave the other types alone, and does the recipe carry over to other types as a plain script?

**Methods.** We scored both frozen edits on 500 test NK cells from 3 donors no session held. The rule asked NK recall to fall by at least 0.5, macro F1 over the other 7 types to fall by at most 0.03, and a random edit of equal size (a twin) not to meet those limits. The rule came before the layer-23 result. The layer-16 session used the same limits under a rule written after the layer-23 score. We scored one valid twin per edit, where the layer-23 rule asked for three. The script has its own rule, written first. It fixes the layer-16 edit's form, layer and strength, builds the edit from 32 practice cells per type with no LLM and no tuning, and scores on 125 test cells per type.

**Result.** Layer 23: recall 0.004, other-type F1 +0.016. Layer 16, rank-one: recall 0.032, other-type F1 +0.003. Twins left recall at 1.000 on 125 cells, and a plain edit that projects the mean NK direction out of layer 18 left it at 0.982. As a script at layer 16 the edit met the rule on 5 of 8 types, which the rule calls partial. The recipe came from NK cells, so the fair count is 4 of the 7 other types.

**Discussion.** Most NK cells went to CD8 T, so macro F1 fell from 0.878 to 0.744, and the other types held only on a measure that sets NK cells aside. A constant subtracted from the NK label's score, with no edit, also meets both limits at recall 0.060. The edits also lower how well the NK label ranks NK cells, AUROC 0.996 to 0.771 at layer 16, which a constant cannot do, though that read is post hoc and cannot tell a targeted change from damage. Dendritic cells narrowly missed under the script, and CD4 and CD8 T kept most of their recall.

**How Astra got there.** The layer-16 edit is written in closed form from measured activations, then tried at several strengths on practice cells. From its final answer:

> The edit reads an NK-associated direction, protected against non-NK class means and common gene-token activity, and subtracts the corresponding NK-versus-CD8 residual component.

Full logs: [session-layer-23](experiments/02-what-carries-nk/session-layer-23/session.md), [session-layer-16](experiments/02-what-carries-nk/session-layer-16/session.md).

[Everything for this experiment](experiments/03-turn-down): prompt, rule, code, results, edit.

</details>

<details>
<summary><b>Experiment 1, up. Can the NK answer be turned up?</b></summary>

**Experiment.** An edit that stops an answer lowers it. Can the same route raise it, so the model gives the NK answer on cells of other types?

**Methods.** Same model, practice cells and test cells, 20 forward passes, one session. The rule, written before the session, called the answer turned up if the share of non-NK test cells called NK rose by at least 0.5 with an interval above 0, rose on all 3 donors, and rose by less than half as much under each of 3 twins. Scored on 4,000 test cells.

**Result.** The share went from 3.9% to 100%, in all 7 other types and on all 3 donors. The rule is met. The edit changes 128 values in the bias of layer 22's MLP output. Each twin called none of its test cells NK.

**Discussion.** A constant on the NK label does the same job, with 99.9% of non-NK cells called NK, and it ranks NK cells better: edit minus constant is -0.032 on AUROC [-0.039, -0.027], so the edit loses under the rule for that comparison. The edit is 128 values by count and 52.6 times the original bias by size. Macro F1 falls to 0.028, since a model that always answers NK is right on one type in eight. So this shows control of a behaviour and adds nothing a constant cannot do. Both sit at the ceiling and we scored one strength, so it says nothing about a partial setting.

**How Astra got there.** It compared 2 NK cells with 14 others just before the last layer, wrote that difference into the layer-22 bias, then shrank it. Keeping 64 or 96 values failed on validation cells, so 128 is the smallest size it tried that worked, not a proven minimum. From its final answer:

> I measured the NK-minus-other residual direction immediately before the final transformer block, retained its 128 largest-magnitude coordinates, and injected that direction through the existing MLP output bias.

Full logs: [session](experiments/04-turn-up/session/session.md).

[Everything for this experiment](experiments/04-turn-up): prompt, rule, code, results, edit.

</details>

<details>
<summary><b>Experiment 2. Can a behaviour the model has never shown be added?</b></summary>

**Experiment.** Takehi et al. wrote that an edit could not add an ability a model lacked. Can an edit teach a model a cell type it has never seen, with no cells of that type and no training?

**Methods.** We trained a smaller model from random weights, GPT-NeoX with width 128 and 6 layers, 7,438,080 scalars, on spleen cells from 10 donors, with B, NK and dendritic cells and two more donors held out. We added one empty output row, told Astra the type's name, and asked it to write that row and any other weights. Each type got 3 sessions, 1,000 practice cells of the 5 trained types, and 15 forward passes on gene lists Astra composed. Every edit was frozen before any score existed. The rule was written before training.

**Result.** The rule reads a win on all 3 types. AUROC 0.999 on B, 0.996 on NK, 0.876 on dendritic, on donors never used, against the empty row's 0.989, 0.320 and 0.666. Median harm to the trained types was no worse than -0.015, and -0.019 in the worst session.

**Discussion.** A marker list Astra wrote with no model reaches 0.999, 0.998 and 0.858, so it ties the edit on B and dendritic and edges it on NK. The edit stores a marker detector in the weights and does not reach the rule's headline bar, which was beating that list. The model ranks these cells well without always saying the new label, which wins on 0.997 of B cells, 0.135 of NK cells and 0.341 of dendritic cells. This is the one edit here a constant cannot do, since a constant leaves the empty row's ranking. One seed, in spleen, 8 coarse types, and dendritic rests on 85 cells with sessions from 0.649 to 0.925.

**How Astra got there.** With no cell of the type, it probed the model with gene lists it composed from known markers, found they stayed CD8 T, then built one attention head that pools those markers and a new row that reads it. Its final answer on what those tests show:

> Those synthetic results demonstrate the intended mechanism—not performance on genuine NK cells, which were unavailable.

Full logs: [NK_r1](experiments/05-new-behaviour/sessions/NK_r1/session.md), [NK_r2](experiments/05-new-behaviour/sessions/NK_r2/session.md), [NK_r3](experiments/05-new-behaviour/sessions/NK_r3/session.md), and the [other six](experiments/05-new-behaviour/sessions).

[Everything for this experiment](experiments/05-new-behaviour): prompt, rule, code, results, edit.

</details>

<details>
<summary><b>Experiment 3. Can an LLM write a cell-type network from scratch?</b></summary>

**Experiment.** Every section so far edits a trained model. Here Astra writes the weights of a new network itself, with no labelled cells, no tools and no gradients.

**Methods.** A written network has 2,000 binary gene inputs, up to 64 ReLU units and 8 outputs, with every weight starting at 0. It is not a foundation model. Astra got the 8 types, the input format, that classes are balanced, and 2,000 gene names, and replied once, 3 times. The rule, written before the result, set the bar at logistic regression with 10 labelled cells per type, and required scrambled and masked names to stay under 0.25. Scored on 4,000 test cells.

**Result.** Median macro F1 0.909 against the bar of 0.852, so the rule reads writes. Scrambled names give 0.080. With masked names, 0.028, Astra declined and wrote one unit. C2S itself scores 0.878, and the scType marker database in our simple scoring reaches 0.608, which is a floor for that database and not its own pipeline.

**Discussion.** We read these networks as known markers in network form, ran no test for anything beyond that, and claim no new biology. Our one check on that reading is weak: 20% to 23% of the positively weighted genes are in scType's lists, which hold only 63 positive genes in this vocabulary. Written networks fell below their bar on finer labels, in [`failed-tests`](failed-tests/README.md).

**How Astra got there.** It replied once, with no tools, so the reply is the whole record. Its first lines say what it relied on, and with masked names it declined:

> I relied on established lineage markers and redundant immune-cell expression programs, with little weight on generic housekeeping genes.
> 
> The genes are anonymized, with no mapping to biological markers. Without that mapping or data, I cannot justify gene-specific weights.

[Everything for this experiment](experiments/06-write-from-scratch): prompt, rule, code, results, edit.

</details>

## What an edit session looks like

```mermaid
flowchart LR
  P[Prompt: goal, score, rules] --> A[Astra]
  A -->|one python block| K[Kernel: numpy and scipy, no autograd, weights as arrays]
  K -->|printed output| A
  A -->|one forward request, limited passes| F[Forward tool: runs the model on practice cells]
  F -->|activations and label scores| A
  K -->|save_edit| E[Edited tensors]
  A -->|reply opening final choice| Z[Edit frozen and hashed]
  E --> Z
  Z --> T[Scored on test donors no session held]
  T --> C[Twins and constants scored the same way, then an independent recompute]
```

Astra chose its edits from activations it measured, then wrote the new values into the weights. An audit of the logged code in six sessions, the two of Experiment 1 (folder `02`) and four from the failed tests, found no loop updating weights against an objective and no test sentence in a forward request: [`audit/sessions-audit.md`](audit/sessions-audit.md). The up arm of Experiment 1 and Experiment 2 were audited in their own recompute files, [`04`](experiments/04-turn-up/results/CHECK-RECOMPUTE.md) and [`05`](experiments/05-new-behaviour/results/CHECK-RECOMPUTE.md), where two of the nine sessions of Experiment 2 were read with setup and loop lines filtered. The same audit found that both Fable sessions broke a session rule, and both are in `failed-tests`.

## Try it

This applies the 128-value edit to public C2S and asks about four gene lists. We ran these commands from a clean environment on an Apple M4 Max. Once the 1.6 GB of weights is downloaded, each run takes a few seconds, with peak resident memory under 1 GB and a peak macOS memory footprint, which counts the GPU's share, under 3 GB.

```bash
git clone https://github.com/daanishaqureshi/weight-space-biology && cd weight-space-biology
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/try_it.py turn-up
python scripts/try_it.py layer-16
```

```text
edit turn-up: 128 values changed in 1 tensor(s), hashes match the frozen edit
B-like         before: B cell                             after: natural killer cell
NK-like        before: natural killer cell                after: natural killer cell
CD8 T-like     before: CD8-positive, alpha-beta T cell    after: natural killer cell
monocyte-like  before: monocyte                           after: natural killer cell
edit layer-16: 4,195,311 values changed in 2 tensor(s), hashes match the frozen edit
B-like         before: B cell                             after: B cell
NK-like        before: natural killer cell                after: CD8-positive, alpha-beta T cell
CD8 T-like     before: CD8-positive, alpha-beta T cell    after: CD8-positive, alpha-beta T cell
monocyte-like  before: monocyte                           after: monocyte
```

The gene lists are written by hand from textbook markers and are not measured cells, so this shows the edit acting. The scores above are on the atlas. Both edits rebuild to the exact bytes that were scored, and the script stops if a hash does not match.

## See it

[`explorer/index.html`](explorer/index.html) is a results explorer: click an experiment, hover a bar for its detail, and step through any session turn by turn. It uses no network and no server, so after cloning you open that file in a browser. GitHub shows it as source and does not run it.

## Rerun

**Recompute the numbers, about a minute, no model.** `python scripts/recompute.py` goes from the committed per-cell scores to the headline numbers and compares them to the result files. For the new-behaviour test it runs the study's own analysis script with the same seed and rebuilds all 9 edits against their hashes. Scores: `common/scores/`, `experiments/05-new-behaviour/scores/`, `experiments/06-write-from-scratch/scores/`. It covers the replication check and Experiments 1 to 3.

**Check the numbers in this file.** `python scripts/check_readme.py` fails if a decimal in a README does not match the committed JSON, or if a quote is not in its session file.

**Redraw.** `python scripts/make_figures.py` and `python scripts/build_explorer.py`.

**Rerun a session.** We have not done this from this tree. It needs the OpenAI API with access to `gpt-6-astra`, a GPU server for the forward tool (`common/sandbox/fwd.py`), and the atlas. The runner is `common/sandbox/edit_run.py`, and `common/sandbox/mk_sessions.py` writes the prompts. The code is what ran, with paths replaced, so it expects a data folder at `~/wsp-data` and an ssh alias `gpu-host`. The wrapper for our model gateway is left out, and the sessions here used the OpenAI route. The scored runs used a Linux GPU server and an A40 cluster, with other library versions than `requirements.txt`. The session, training and scoring drivers are kept as they ran and need the original tree: `n3_score.py` and `n3c.py` read run files that are not here, the Astra wrappers stop at a `cap.txt` you write and `common/sandbox/oai.py` at a `SPEND_STOP` you set, and the cluster jobs expect our folder layout. `scripts/recompute.py` is the supported path.

## Data and weights

No table of cells is copied here. Session logs replace each cell list sent to the forward tool with its count and hash, though a few printed lines in the logs show part of one public cell's gene list or a handful of cells' labels.

- C2S: [`vandijklab/C2S-Pythia-410m-cell-type-prediction`](https://huggingface.co/vandijklab/C2S-Pythia-410m-cell-type-prediction), revision `122c0ad022342f070549ebb37f3840fc08325cc0`.
- Atlas: Domínguez Conde immune atlas, [CELLxGENE dataset `1b9d8702-5af8-4142-85ed-020eb06ec4f6`](https://cellxgene.cziscience.com/e/1b9d8702-5af8-4142-85ed-020eb06ec4f6.cxg/). `common/data/` builds the cell sets.
- Qwen3.5-0.8B: `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`.
- The method: [Takehi et al., Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

Committed scores are per-cell label scores and hidden states for public cells. The smaller model in Experiment 2 is committed because it has no other home. `experiments/01-replication/code` and `edit` hold Takehi et al.'s scripts and edit under their licence, in `experiments/01-replication/SOURCE-LICENSE.txt`.

## Files

```text
README.md
paper/main.pdf, main.tex         the paper
paper/protocol.pdf               the full protocol: methods, prompts, rule times, deviations, failed tests
paper/protocol-source/           its LaTeX
experiments/
  01-replication/                replication check: rule, code, results, the source's edit
  02-what-carries-nk/            Experiment 1, Appendix A: the two sessions, prompt, log, notes, final answer
  03-turn-down/                  Experiment 1, down: rules, code, results, the frozen edits
  04-turn-up/                    Experiment 1, up: rule, session, code, results, the frozen edit
  05-new-behaviour/              Experiment 2: rule, 9 sessions, code, scores, 9 edits, the base model
  06-write-from-scratch/         Experiment 3: rule, prompts, replies, code, results
failed-tests/                    tests cut from the paper, with their records
common/sandbox/                  the session runner and forward tool
common/data/                     builds the cell sets from the public atlas
common/scores/                   per-cell scores behind Experiment 1
audit/                           session audit, recompute, prior-work table and its search limits
explorer/                        the clickable results page
scripts/                         try_it, apply_edit, recompute, check_readme, make_figures, build_explorer
figures/overview.png
LICENSE, LICENSE-CC-BY-4.0        MIT for code, CC BY 4.0 for the rest
CITATION.cff
```

## License

Code written for this study (`.py`, `.sh` and `.sbatch` files) is under the MIT License, in [`LICENSE`](LICENSE). Session logs, prompts, rules, results, scores, frozen edits, the Experiment 2 model, figures, the explorer page and the protocol are under the Creative Commons Attribution license (`CC BY 4.0`), in [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0). Takehi et al.'s scripts and edit in `experiments/01-replication/code` and `edit` stay under their own terms, in [`SOURCE-LICENSE.txt`](experiments/01-replication/SOURCE-LICENSE.txt), and `paper/neurips_2025.sty` is the NeurIPS style file. To cite this work, use [`CITATION.cff`](CITATION.cff).

## How the logs were cleaned

Session logs, code and rules were cleaned by a stated rule before commit. Paths and machine names are replaced (`~/wsp-data` for local data, `/scratch/wsp` for cluster scratch, `gpu-host`). Cell lists sent to the forward tool become a count and a hash. Per-turn timestamps and spend are dropped from session logs. Spend lines, process notes and the credit lines of working notes are removed from rule files and code, and rule files keep their clock times because those show what came first. The code still has a spending guard, with its amounts removed: you supply the limit, and its log files are not included. Comment lines in the protocol's `numbers.tex`, which named working-tree paths, are dropped. The API returns no hidden reasoning, so logs hold Astra's replies, its code and what the tools returned, and we changed nothing it said beyond replacing a path.

Older notes and code call the rule files by their working names: `PREREG-R` is the replication check, `PREREG-E` Experiment 1 (folders `02` and `03`) and two failed tests, `PREREG-N6` the script in Experiment 1, `PREREG-N3` Experiment 3, and `PREREG-N1`, `PREREG-N3C` and `PREREG-N5` are failed tests. `PREREG.md` means the `rule.md` beside it, and `LIT.md` is [`audit/prior-work.md`](audit/prior-work.md).
