# Failed tests

These are the tests cut from the paper, with their records. Full write-ups are in Appendix B of [`paper/protocol.pdf`](../paper/protocol.pdf), which also gives when each rule was written.

| Test | Verdict under its rule | What happened | Folder |
|---|---|---|---|
| Make C2S better at typing cells | Improves, then calibration only | Macro F1 moved +0.051, and eight label constants with no edit reach +0.053, so this is not a gain beyond constants | [`make-it-better`](make-it-better) (scores in `experiments/03-turn-down/results/edit_scores.json`) |
| Second try, with constants free | No gain | +0.004 [-0.001, +0.010] after constants | [`beat-the-constants`](beat-the-constants) |
| Fable on the same stopping task | Not counted | The audit found Fable broke a session rule, as it did in its repair session, see `audit/sessions-audit.md` | [`fable-turn-down`](fable-turn-down) |
| Written networks on finer labels | Partial | Median 0.511 against a bar of 0.623 on 23 labels | [`finer-labels`](finer-labels) |
| A written network as a prior for few labels | Does not help | Combined model sits below the network alone | [`written-prior`](written-prior) |
| Is C2S's fine-tune low rank? | Not low rank | Rank 64 gives 0.310 against a bar of 0.785 | [`read-the-weights`](read-the-weights) |
| Head lesions in ESM2 | Not separable | Contact precision falls 24% at 20 heads | [`protein-model`](protein-model) |

The earlier test of whether Astra could read cell-type biology from C2S's weights failed its rules, and it is recorded in the protocol's Appendix D (item 8). Its files are not in this repository.

The repair sessions' edits are not stored here, and their scores are in `common/scores/`.
