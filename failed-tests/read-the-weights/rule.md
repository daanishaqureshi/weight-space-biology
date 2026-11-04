<!-- Rule file. First committed to our working tree 2026-11-04 01:06. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# N1 rule: delta surgery on public C2S (written before any score, 2026-11-04 1:25 AM)

Question: how much of `C2S-Pythia-410m-cell-type-prediction`'s cell-type ability sits in a low-rank part of its weight change from its public ancestor `EleutherAI/pythia-410m`? No gradients, no LLM.

Data: public Dominguez Conde atlas, 100 cells per type on 8 coarse immune types, top 200 genes, sentence built as C2S does, C2S's own first prediction prompt. Whether C2S's corpus contains these cells is unknown, so this measures ability on an atlas it may have seen. The label is scored as summed log-probability over 8 fixed strings, the same strings in every arm. Macro F1 with a 500-draw cell bootstrap.

D = child minus ancestor. Arms: child, ancestor; revert blocks, embeddings, head, LayerNorms; ancestor blocks plus the top k SVD components of each block tensor's D, k in 1, 2, 4, 8, 16, 32, 64; same-rank random singular vectors at the same singular values; the next k real components; child with one layer reverted, every second layer.

Rule, f_c child, f_a ancestor, g = f_c - f_a:
- BLOCKED if f_c's interval does not sit above f_a's.
- LOW RANK if the smallest k with top-k F1 at or above f_a + 0.9 g is at most 16, and at that k the rand arm's interval sits entirely below the top arm's point estimate.
- NOT LOW RANK if no k up to 64 reaches that line.
- MIXED otherwise (reaches it only at 32 or 64, or the rand arm matches).
- Where it sits: the reversion among blocks, embeddings, head and LayerNorms with the largest F1 loss, read with intervals. No verdict word beyond that.
This is one model, one atlas, one prompt. Nothing here says how a gene becomes a type. A positive says the change has few important directions in weight space for this task.

## Local replicate (2026-11-04 2:00 AM, no N1 score had been read at this point)

A network drop cut off the cluster job. The same script runs on a local GPU as an insurance replicate: 50 cells per type, drawn from the test-donor rows of the coarse panel, so different cells and donors from the cluster run. The rule is unchanged and read on whichever finishes readable, and if both finish, both are reported.

## N1b, exploratory (written 2026-11-04 4:15 AM after the rank arms up to 64 were read, so no bar here counts as confirmatory)

N1's rank arms did not reach the line by 64, and reverting any one layer barely hurt while reverting all blocks killed the model. Follow-up to describe the shape, read beside N1: same cells and scorer, ancestor blocks plus top k, k = 128, 256, 512. Whole block delta scaled by alpha 0.25, 0.5, 0.75, 1.25, 1.5. Revert all even layers, all odd layers, first 12, last 12. Random-direction control at alpha 1: same singular values per tensor with random singular vectors, full rank.
