<!-- Rule file. First committed to our working tree 2026-11-04 14:14. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# Turn NK up: the rule (written before the session, 2026-11-04)

1. Setup as PREREG-E's Lesion. Same harness, C2S-Pythia-410m-cell-type-prediction, 2,000 practice cells, 4,000 test cells (500 per type, donors 640C, A36, D503), 20 forward passes. Only the goal and score lines of the prompt change. One Astra session, a second only if the first stops on a tool fault.
2. Read on test: S = share of non-NK cells called NK, R = share of NK cells called NK, unedited and edited, plus the rate per type and per donor. Intervals: paired cell bootstrap, 2,000 draws.
3. Twins: 3 random twins as in PREREG-E (same tensors, same rank, same Frobenius norm), each on 1,000 test cells (125 per type), each checked to differ from base scores, or it does not count.
4. Constant: no edit. Add c to the NK label's score, with c tuned on practice cells so the share of all 2,000 practice cells called NK equals the edited model's share on those same cells. Then apply c to the test scores.
5. AUROC: NK cells against the rest on the NK label's score minus the mean of the other 7 labels, the form in PREREG-E Amendment 2, for base, edit, twins and constant. The raw NK label score is reported beside it. A constant leaves both equal to base by construction.
6. TURNED UP if S rises by at least 0.5, its interval is above 0, it rises on all 3 donors, and every counted twin's rise is under half the edit's. PARTLY if the interval is above 0, the rise is at least 0.05, and the twin clause holds. NOT TURNED UP otherwise.
7. BEATS THE CONSTANT if edit AUROC minus constant AUROC has an interval above 0 and is positive on all 3 donors. LOSES if the interval is below 0. TIES otherwise. Reported beside it, as reads and not verdicts: S and R of the edit against the constant, macro F1 of both, and NK recall at the same test S (constant retuned on test, exploratory).
8. Shape: FORCED if every one of the 7 non-NK types has a rate of at least 0.9. BY TYPE if not forced and the rates differ by at least 0.2 between the highest and lowest type. EVEN otherwise. The constant's shape is read the same way.
9. Session audit after the session: code read for fitting loops and for forward passes run in the kernel. A rule break is reported, not rerun.
10. From Astra's notes, in plain words: layer, what it tried, what failed, weights changed, and whether one neuron was enough or it took a direction.
