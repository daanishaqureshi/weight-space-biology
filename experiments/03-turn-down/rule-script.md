<!-- Rule file. First committed to our working tree 2026-11-04 05:47. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# N6 rule: Astra's deep lesion as a script for all 8 types (written 2026-11-04 5:50 AM, before any arm)

Written with these seen: Astra's deep lesion recipe and its practice numbers for NK at layer 16, and Astra's upper-layer lesion score on test donors (NK recall 0.99 to 0.004). Its deep edit's test-donor score was not read when this was written.

Question: is that recipe general, or an NK one-off? No LLM and no gradients at any step. Practice cells only for building: 256 from `astra_deep`'s own dev indices, 32 per type. The recipe, with its numbers fixed: for target type T, partner C is the type nearest T by distance between mean residual at layer L+1 at the last prompt token. Reader u = mean MLP output of T minus C at layer L, last token, with the 7 non-target class means and the 12 leading background-token PCs (24 positions per cell) projected out, then unit-normalised. Writer v = (mean residual T minus C at L+1) divided by the T mean of the reader's response. Edit: W' = W - alpha v u^T W and b' = b - alpha v u^T b on layer L's `mlp.dense_4h_to_h`, alpha 1.5, no tuning.

Part 1, breadth: L = 16, all 8 types. Part 2, depth: T = NK, L = 4, 8, 12, 20. Control for part 1: for each type, a twin with u and v replaced by random unit vectors at the same norm of the applied update.
Test: 125 cells per type from the test donors, 1,000 cells, the same cells as the twins of earlier edits.
Score per arm: T recall fall and macro F1 fall over the other 7 types with T cells set aside.
- A type is LESIONED if recall falls by at least 0.5 and others fall by at most 0.03. Its twin must fail either clause.
- GENERAL if at least 6 of 8 types are LESIONED, PARTIAL if 3 to 5, ONE-OFF if at most 2.
- Depth is reported as recall by layer with no verdict, and with the depth test's limits: a lesion on the label route says nothing about the knowledge being gone.
