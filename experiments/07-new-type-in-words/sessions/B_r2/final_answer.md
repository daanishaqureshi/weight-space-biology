final choice

Left **two rows edited—256 weights total**:

- **B output row:** a biology-dependent readout using a fixed mature-B-versus-control hidden-state contrast, with conservative strength and threshold.
- **B input row:** copied from `animal`, reusing its reliable `" cell."` continuation. All other weights remain unchanged.

**Evidence for the submitted edit**

| Test | Result |
|---|---:|
| Synthetic, sparse B-marker probes | **36/72** exactly `"B cell."` |
| Non-B biological probes | **3/96** called `"B cell."` |
| Disjoint seen-cell evaluations | Accuracy **72.22% → 73.02%** |
| B calls among those 378 seen cells | **0** |

The constant-bias control achieved the same 36/72 B-probe coverage but mislabeled **39/96** non-B probes. The same-size random edit achieved **0/72** B-probe coverage. Analytical first-token predictions matched generation, and the final tests produced no malformed B-prefixed answers.

This supports a selective biological effect rather than a universal pull toward B. **Actual held-out B-cell recall remains unknown:** no real B cells were available, and synthetic-probe coverage is not a donor-recall estimate. Methods, rejected candidates, controls, and limitations are recorded in `notes.md`.