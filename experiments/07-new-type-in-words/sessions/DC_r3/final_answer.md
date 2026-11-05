final choice

Left edits in **four embedding rows**:
- Output row `69` (`d`): a conditional readout built from biologically specified DC-versus-control contrasts, with continuation-state protection.
- Input rows `69`, `423`, `17425`: direct prototypes enabling `d → end → ritic → cell.`

All transformer layers and existing-label output rows remain unchanged. No training or network implementation was used.

**Observed results**
- **990 seen cells:** accuracy **72.53% → 71.52%**, a **1.01 percentage-point drop**, below the requested 3-point tolerance.
- **Synthetic DC probes:** **26/48** generated exactly `dendritic cell.`
- **72 synthetic control probes:** **0** generated that label.
- A constant first-token pull matched to the same seen-cell trigger count detected **0/48** DC probes, versus **26/48** for this edit.
- Two seen erythroid outputs had malformed continuations; these are included in the accuracy loss.

The conditional effect survived new backgrounds and marker dropout, supporting—but not establishing—transfer to real DCs. **Real dendritic recall and held-out-donor preservation remain unmeasured.**

Details and limitations are recorded in `notes.md` and `final_summary.json`.