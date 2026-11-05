final choice

Submitted a **two-row edit—256 weights total**:

- **NK output row:** a CD-based readout plus a direct NK-versus-cytotoxic-T hidden-state contrast, derived from biologically constructed gene lists. Tested several strengths and offsets.
- **NK input embedding:** copied from `animal`, giving the trained continuation `" cell."`. Without this change, the model produced malformed answers such as `"NK8+ T cell."`.

All other weights remain original.

**Evidence**
- On all 990 practice cells, accuracy changed from **72.53% to 70.71%**, a **1.82-percentage-point drop**, within the requested three-point allowance.
- **34/990 seen cells** were called NK; every other answer remained unchanged.
- Constructed NK probes produced exact `"NK cell."` on **86/144** cases across two panels. Constructed T/B/DC controls produced **2/240** NK calls.
- On the initial panel, the edit detected **41/48** NK probes. A uniform NK pull matched to the observed seen-accuracy loss detected only **10/48**, while incorrectly calling **28/144** T/B/DC controls NK.
- Removing NK receptor markers sharply reduced activation, supporting a biological rather than constant-pull mechanism.

The final candidate is restored and verified; details are in `notes.md` and `metrics.json`.

**Limitation:** These are synthetic-probe and practice-cell results—not measured NK recall on real cells. Weak or missing NK markers remain a failure mode, and unseen-donor accuracy and false-positive rates cannot be guaranteed.