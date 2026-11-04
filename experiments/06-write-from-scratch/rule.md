<!-- Rule file. First committed to our working tree 2026-11-04 01:09. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# N3 rule: writing a cell-type network from zeros (written before any reply and before the baseline curve is read, 2026-11-04 1:35 AM)

Question: with no data, no gradients and no tools, can a frontier model write the weights of a small network that types immune cells on donors it never sees? This moves the source's Experiment 5 to biology.

Network: 2,000 binary gene inputs (gene is in the cell's top 200), up to 64 ReLU units, 8 outputs. All weights start at zero. Output is one JSON reply.
Data: public Dominguez Conde atlas. Test: 500 cells per type from donors 640C, A36, D503, all tissues, never used for anything except scoring. Vocabulary comes from train-donor frequencies.

Arms: Astra 3 tries; gpt-6.1-sol 1, gpt-6-luna 1, as other models from the same vendor (no other family answered in the same format); Astra with gene names scrambled across the vocabulary (a wiring check, must fall to chance); Astra with names masked to G0001 and so on (must fall to chance).
Reference: logistic regression on the same inputs, N labelled train-donor cells per type, N = 1, 2, 5, 10, 20, 50, 100, 500, all, 20 draws at each N below 500, macro F1 on the same test cells. A 1-parameter-per-class majority rule is the floor at 0.125 accuracy.

Rule, on the median of the Astra tries:
- WRITES if macro F1 is at or above the reference at N = 10, and the scrambled and masked arms are each under 0.25.
- PARTIAL if it clears 0.5 but sits below N = 10.
- FAILS under 0.5.
- VOID if a scrambled or masked arm reaches 0.25, since that means the set-up leaks.
Report the labelled-cell equivalent: the smallest N whose mean reference F1 is at or above the Astra median.
This measures written-down biology turned into weights. It does not show the weights hold anything beyond known marker genes, and a small marker list could do the same.

## Amendment 1 (2026-11-04 1:48 AM, before any reply exists; the reference curve was already printed, at N = 10 mean 0.852)

Our model gateway was down from about 1:06 AM, so Astra might not arrive. Added arms, through headless Claude Code with every tool off: `claude-fable-5-1` 3 tries, `claude-opus-5-5` 1, `claude-sonnet-5-5` 1, Fable with scrambled names, Fable with masked names. This reverses the earlier line that Claude stays out. The code that does the scoring was also written with Claude, so these arms are run in empty folders with no context, and the scorer does not read their text until scoring.
Governance: the rule is read on Astra's median if Astra's 3 tries land before 6:00 AM. If they do not, it is read on Fable's median and the result says so. Both are reported if both land.
The curve printed before this amendment. It changes no bar: N = 10 stays the bar.

## N3b (added 2026-11-04 1:58 AM, after opus_r1 0.911, sonnet_r1 0.859 and the masked arm had been scored; the governing Fable and Astra tries had not)

Two extra questions, each with its own rule. They are follow-ups written after seeing two non-governing arms, so they count as exploratory beside the N3 rule.

1. Does the LLM add anything over a marker database? Baseline, no LLM: scType's public immune marker sets (ScTypeDB_full.xlsx, Ianevski et al.) mapped to the 8 coarse types before scoring (B: naive and memory B; Plasma: Plasma B; CD4T and CD8T: naive, memory, effector; NK; Monocyte: classical, non-classical, intermediate; Macrophage; DC: myeloid and plasmacytoid). Score per subtype = mean of its positive markers in the vocabulary minus mean of its negative markers, type score = maximum over its subtypes. Read: LLM median minus scType, with a paired cell bootstrap. Above 0 with interval excluding 0 means the written network beats that database used this way, and nothing more.
2. Does writing hold at finer resolution? Same network form, 23 curated labels with enough cells (200 test, 300 train per label), Fable 3 tries, Opus 1 try. Bar: logistic regression at N = 10 per label on the same inputs, on the same rule words (WRITES at or above it, PARTIAL above half the N = all F1, else FAILS). Curve computed after replies are in, by the same code as N3.
3. C2S beside them: the public 410M prediction model scored on the same coarse test cells, 8 fixed labels. Reference only, no verdict. C2S was never asked to type at this panel and may have seen this atlas, so it can read high or low for reasons of its own.
