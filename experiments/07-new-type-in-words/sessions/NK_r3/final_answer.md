final choice: **The submitted weights are unfortunately the constant-control edit, not my preferred biological edit.** The session ended immediately after I installed that control; I did not restore the candidate.

Currently changed:
- `embed_in[19752]` copied from `embed_in[49655]` (“animal”), enabling the learned “ cell.” continuation.
- `embed_out[19752]` given a cell-independent logit increase of approximately **11.056**.

This does **not** meet the biological-selectivity goal, and I do not claim success.

The preferred biological output row is saved as `stage_gated_row.npy`. It combined NK-marker presence, T-receptor absence, and exclusion of B/DC/myeloid programs with learned answer-start output rows. Its actual greedy checks showed:
- Seen accuracy **72.96% → 71.48%** on the final 270-cell partition.
- Exact NK answers on **39/40 initial synthetic probes**, **16/20 NK-dim programs**, and **13/20 NK-bright programs**.
- No NK calls on **120 synthetic B/DC/myeloid controls**.
- Remaining weaknesses: highly NK-like T controls and two malformed continuations.

These were synthetic mechanistic tests—not evidence of recall on real held-out NK cells. Full notes are in `notes.md`.