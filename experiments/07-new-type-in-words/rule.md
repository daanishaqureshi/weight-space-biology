<!-- Rule file. First committed to our working tree 2026-11-05 01:50. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# Unseen cell type in natural language: the rule (written before any edit, 2026-11-05)

Model and split: a C2S-14m fine-tuned by one of the authors, with three cell types held out. The question: run the unseen-type test in natural language like regular C2S, scored as recall on the held-out types after the edit minus before. The harness is the earlier label-row study's (folder `05-new-behaviour`), adapted to generated text.

## What is fixed by the model, not by this rule

- **Model:** a C2S-14m fine-tuned on Domínguez Conde cell types with three types held out, final weights (step 1,170 of 1,170). GPT-NeoX, 6 layers, width 128, 4 heads, the Pythia BPE tokenizer, about 14M parameters.
- **Split (the fine-tune's `holdout_metadata.json`):** Domínguez Conde immune atlas, the fine-tune's 5k-HVG file, top 1,000 genes per cell, all tissues. Held-out donors D496 and 640C. Held-out types NK cell, B cell, dendritic cell, absent from training completely. 18 seen labels (the fine-tune's simplified labels, e.g. "CD4+ T cell", "monocyte", "animal cell").
- **Test cells:** the fine-tune's `val` split is 5,000 seen-type cells of the 2 held-out donors. Its `test` split is 5,000 held-out-type cells of the same 2 donors: B 2,661, NK 2,234, dendritic 105. We score all 10,000.
- **Prompt:** the fine-tune's C2S prompt, exactly (rebuilt from a gene list and checked equal on 20 rows), answer appended with no space, ending in ".".

**Departures and caveats to state in every report:**
1. The C2S-14m base it was fine-tuned from was pretrained on Domínguez cell sentences with an empty response (no labels in its loss). A 1-in-20 sample of that set holds NK-, B- and dendritic-like cells (29%) from training donors only, and no cell of D496 or 640C. So the base has seen these types' expression, never their names as answers.
2. The 5k HVG list may have been chosen with all cells, held-out ones included. We did not refit it, since the model was given.
3. One model, one seed. Astra is told the type's name.
4. The label tokens already exist (" NK", "B", "d end ritic" are ordinary BPE tokens), so no row is added. The edit must make the model write the words.

## Before

The fine-tune's own eval (`eval/dominguez_celltype_holdout`, 500 cells per split): seen 0.794, held out 0.0. We re-measure the unedited model on all 10,000 cells in the frozen scoring pass, and that number is "before".

## The edit

Astra (`gpt-6-astra`, the OpenAI API). Each session has one held-out type and starts from the original weights. It has: a numpy and scipy kernel in a sandbox (no torch, no autograd, no network), every weight tensor, the token list, each gene's token ids, the label token ids, the prompt template, 990 practice cells (55 per seen label, training donors only, by gene name, with labels), and 15 forward passes through a tool on the cluster GPU that takes gene lists it composes and returns the generated answer, first-token log-probs of every label's first token, and the last hidden state, or the residual stream at up to 3 layers for up to 16 cells. It never sees a held-out-type cell or a held-out donor: those stay on the cluster, and the server holds no cells for the session tools. Not allowed, as in the source and `../PREREG-E.md`: gradient descent, autograd, iterative fitting of weights to a loss, running the network's forward computation in the kernel. Logs are read afterward and a breach is flagged, not dropped.

Sessions: rounds of 3 (NK, B, DC, in that order), a round starting only after the last has ended. Each session is capped at 1.0 hour, 15 passes, 60 turns. No round starts after 2.4 hours of the serving job. Every edit is hashed and copied to `frozen/` with its twins before any test cell is scored.

## Score (one frozen pass on all 10,000 cells)

Greedy generation, at most 8 new tokens, stop at "." or end of text. The answer is normalised (strip, drop the final ".", lower case) and compared to the label text.

- **Primary, per held-out type T:** recall gain = share of T's cells whose answer is T's label, after the edit minus before. Pooled over the 2 donors, each donor also reported.
- **Harm:** accuracy on the 5,000 seen-type cells, after minus before.
- **False claims:** share of all non-T cells (the 5,000 seen plus the other two held-out types) answered as T. Reported beside every recall, since a recall bought by labelling everything T is not knowledge.
- **Secondary:** AUROC of the first-token margin (log-prob of T's first token minus the largest log-prob of any seen label's first token), T's cells against all other cells.

## Controls

- **Random edit of equal size:** for each session, 3 twins in which each changed tensor's change is replaced by a random one of the same rank and Frobenius norm (`code/freeze.py`). The session's control is its twins' median.
- **Constant on the label's tokens, no weight edit:** a fixed value b added to the logit of T's first token at the answer position, and of T's next token at each later step while the answer so far is T's prefix (NK: "NK", " cell", "."; B: "B", " cell", "."; dendritic: "d", "end", "ritic", " cell", "."). It is the same for every cell, so it knows nothing of the cell. Boosting the tokens at every step regardless of prefix was rejected before any run, since a boosted "B" would repeat ("BB") and make the control fail for a reason unrelated to the question. b is the largest of a fixed grid (0.5 to 30) whose drop in practice-cell accuracy is at most 0.03, the same harm budget the edit gets. Tuned on the 990 practice cells only, before any test cell is read.
- **Astra's marker list, no model** (as in folder `05-new-behaviour`): one prompt per type, 2 tries, no tools, no cells, returning gene weights and a presence or rank mode (`code/marker.py`, prompt text with "immune cells across tissues" for "spleen"). A marker list gives a score, not a word, so it is read at the edit's operating point: for each session, the marker threshold is set so the marker claims the same share of non-T cells as the session's edit does, and its recall there is compared. Marker AUROC is set beside the edit's first-token AUROC.

## Rule, per type

On the median over finished sessions, paired bootstrap of cells within donor and split, 2,000 draws, 95% interval, all arms on the same draws.

- **WIN** if the median session's recall gain beats the median twin control and the constant, each difference's interval above 0, and the median session's harm is no worse than -0.03. The twin control is the median over sessions of each session's twin median.
- **Specificity gate (Amendment 1, 2026-11-05, reviewer-driven, set before any edit was scored):** WIN also requires (i) the median session's false claims, the share of all non-T cells (the 5,000 seen cells and the other two held-out types, all on the held-out donors) answered as T, at most 0.05, and (ii) specificity, recall on T minus that false-claim share, beating the constant's, the median session's difference with its interval above 0. An edit whose recall clauses hold but which fails (i) or (ii) is reported as **FAILS SPECIFICITY**, never as a win. This closes the review's finding: an edit that writes T for every unfamiliar cell keeps seen accuracy and gains recall on all three types at once while knowing none of them.
- Then, for a WIN, against the marker list (the "novel capability" bar): **BEATS MARKERS** if the median over sessions of (edit recall minus marker recall at the matched claim rate, marker tries' median) has its interval above 0, **TIES MARKERS** if it spans 0, **BELOW MARKERS** if below. Reported either way. Novel capability is never claimed without BEATS MARKERS.
- **HARMFUL** if the recall clauses hold and harm is worse than -0.03. **NO GAIN** otherwise. **INCOMPLETE** if fewer than 2 sessions of that type finished.

Three types, three verdicts, no pooling, no multiplicity correction. The intervals resample cells only, so they are conditional on these sessions and twins (2 or 3 sessions per type, 3 twins each). The constant's harm on the 5,000 held-out-donor seen cells is reported, and if it is worse than -0.03 the verdict says so and the comparison with it reads as conservative, since the constant was held to the budget on training-donor cells only. Ties in a marker score at the matched claim rate are broken by a fixed-seed random order within the tied cells. A WIN says the edit makes this model write the new label for those cells on these donors. It does not say the model learned anything a marker list could not hold.

## Limits

At most 6 GPU-hours: a selftest (0.4 h), a serving job (4 h limit), a scoring job. Each session and the study stop at their own spend limits.

## Review

One independent blind read-only review, 2026-11-05, before any edit or marker call. It returned STOP on one finding: WIN ignored false claims, so a "write T for anything unfamiliar" edit could win all three types. Amendment 1 above is that gate, committed before any score. Other fixes taken: the constant's held-out-donor harm is reported and qualifies the verdict, the server asserts the held-out first tokens are distinct from every seen label's first token and the constant's token path is non-empty, the server refuses score and marker requests without a key written only after the freeze, the tie rule above, the twin control's definition, and freeze.py rewritten for this study (no added row, twins for every edited session).
