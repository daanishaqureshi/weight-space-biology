# Weight-edit investigation

Goal: selective B-cell first-token activation without training, preserving seen labels.
No real B cells are available. Any composed gene lists are biological probes, not evidence of held-out recall.
Plan: inspect the existing readout, measure biology-derived contrasts, test direct edits at several strengths, and verify continuation separately.

Baseline seen-A accuracy 0.7074. B readout logits are far below current winners.
Built matched biological probes: 4 mature-B panels and NK, DC, pDC, plasma, T, MHC-II-only, antibody-only controls on 12 housekeeping backgrounds, at 2 marker densities. These are synthetic, not B-cell samples.

Computed a fixed mature-B minus biological-control centroid contrast and described its projection on practice hidden states. No gradients, network implementation, or fitting to a loss.
Final-LN identity supplies an exact constant-logit vector, enabling independently interpretable threshold and biological slope.

First edit: only embed_out row 35 (B), original row plus a covariance-whitened biological contrast (ridge 3), slope 1, threshold 8. Existing first-token logits are unchanged. Native continuation will be tested before any embedding edit.

First generated-probe test: first-token analytical prediction agreement 1.000. Exact B-cell strings: 0/93.
Independent validation probes use lower marker density, randomized marker rank, naive/memory/activated panels, and longer common-gene backgrounds; single-marker controls test specificity.

Failure identified: first-row predictions were exact, but the large contrast induced repeated B tokens and corrupted later tokens on controls. Seen-B full-generation accuracy fell from 0.7148 to 0.6926; this candidate is rejected.
Testing lower slope 0.4 with animal output-row base and threshold 14, plus B input-row copied from animal for the known 'cell.' continuation. This may perturb gene tokens containing B and must be checked.

Syntax test: 32 exact 'B cell.' outputs; seen first90 changes 4. B input-row changes affect gene context and are provisional.

Ablation: remove the B input-row copy while retaining the lower-slope readout. If native B already continues correctly, this avoids perturbing B-containing gene tokens.

Native-B continuation ablation: outputs with B prefix {np.str_('B cell.'): 15, np.str_('B8+ T cell.'): 2, np.str_('B-delta T cell.'): 2, np.str_('B+ T cell.'): 1, np.str_('B100-veocyte.'): 1}; seen first90 changes 0.

Reduced readout without syntax bridge preserves seen generations but produces variable B continuations (e.g., B8+ T cell), so a syntax bridge is necessary. Testing 50% interpolation of B input embedding toward animal, with the same output row.

Sparse validation shows threshold 14 is too conservative. Direct readout sweep reports exact first-token switches; next test uses animal base, slope 0.4, threshold 5, and half-strength syntax bridge.

Half-bridge sparse-probe generation results: {'B_naive': {np.str_('B4+ T cell.'): 6, np.str_('B cell.'): 10, np.str_('CD4+ T cell.'): 1, np.str_('alpha-beta T cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 1, np.str_('animal cell.'): 2, np.str_('macrophage.'): 1, np.str_('lymphocyte.'): 1}, 'B_memory': {np.str_('B4+ T cell.'): 11, np.str_('T follicular helper cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('CD4+ T cell.'): 2, np.str_('B cell.'): 4, np.str_('B-delta T cell.'): 1, np.str_('mast cell.'): 2, np.str_('alpha-beta T cell.'): 1, np.str_('lymphocyte.'): 1}, 'B_activated': {np.str_('B4+ T cell.'): 7, np.str_('CD4+ T cell.'): 4, np.str_('B cell.'): 9, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 2, np.str_('alpha-beta T cell.'): 1}, 'DC': {np.str_('T follicular helper cell.'): 1, np.str_('B4+ T cell.'): 1, np.str_('B cell.'): 2, np.str_('macrophage.'): 8, np.str_('CD4+ T cell.'): 2, np.str_('animal cell.'): 2, np.str_('alpha-beta T cell.'): 3, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 2, np.str_('lymphocyte.'): 2}, 'NK': {np.str_('mast cell.'): 2, np.str_('CD8+ T cell.'): 5, np.str_('B4+ T cell.'): 1, np.str_('lymphocyte.'): 4, np.str_('CD4+ T cell.'): 3, np.str_('gamma-delta T cell.'): 5, np.str_('alpha-beta T cell.'): 1, np.str_('macrophage.'): 3}, 'pDC': {np.str_('T follicular helper cell.'): 3, np.str_('B4+ T cell.'): 2, np.str_('CD4+ T cell.'): 8, np.str_('alpha-beta T cell.'): 3, np.str_('regulatory T cell.'): 1, np.str_('monocyte.'): 2, np.str_('mast cell.'): 2, np.str_('B cell.'): 3}, 'plasma': {np.str_('B4+ T cell.'): 4, np.str_('plasma cell.'): 6, np.str_('CD4+ T cell.'): 7, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 3, np.str_('lymphoid cell.'): 1, np.str_('B cell.'): 1}}. Seen90 baseline/edited accuracy 0.7556/0.7111.

Half syntax bridge is unreliable (many B4+ T cell outputs). Restore full animal input-row copy; use output slope 0.4, threshold 6. Next evaluate previously untouched balanced seen-C and independent sparse probes.

Untouched seen-C (270): original accuracy 0.7407, edited 0.7296, change -0.0111; 17 predictions changed; 4 B calls.

Full-bridge sparse test: {'B_naive': {np.str_('B cell.'): 14, np.str_('CD4+ T cell.'): 1, np.str_('alpha-beta T cell.'): 1, np.str_('progenitor cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 1, np.str_('animal cell.'): 3, np.str_('macrophage.'): 1, np.str_('lymphocyte.'): 1}, 'B_memory': {np.str_('B cell.'): 15, np.str_('T follicular helper cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('CD4+ T cell.'): 2, np.str_('mast cell.'): 2, np.str_('alpha-beta T cell.'): 1, np.str_('animal cell.'): 1, np.str_('lymphocyte.'): 1}, 'B_activated': {np.str_('B cell.'): 14, np.str_('CD4+ T cell.'): 4, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 1, np.str_('alpha-beta T cell.'): 1, np.str_('progenitor cell.'): 1, np.str_('animal cell.'): 1}, 'DC': {np.str_('T follicular helper cell.'): 1, np.str_('B cell.'): 1, np.str_('animal cell.'): 5, np.str_('macrophage.'): 9, np.str_('CD4+ T cell.'): 2, np.str_('alpha-beta T cell.'): 2, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 1, np.str_('progenitor cell.'): 1, np.str_('lymphocyte.'): 1}, 'NK': {np.str_('animal cell.'): 1, np.str_('CD8+ T cell.'): 4, np.str_('B cell.'): 1, np.str_('lymphocyte.'): 5, np.str_('CD4+ T cell.'): 3, np.str_('gamma-delta T cell.'): 5, np.str_('mast cell.'): 1, np.str_('alpha-beta T cell.'): 1, np.str_('macrophage.'): 3}, 'pDC': {np.str_('T follicular helper cell.'): 3, np.str_('B cell.'): 5, np.str_('CD4+ T cell.'): 7, np.str_('alpha-beta T cell.'): 4, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 2, np.str_('monocyte.'): 1}, 'plasma': {np.str_('B cell.'): 5, np.str_('plasma cell.'): 6, np.str_('CD4+ T cell.'): 7, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 3, np.str_('lymphoid cell.'): 1}}. Malformed B-prefixed outputs 0. Seen90 accuracy 0.7444 versus 0.7556 baseline.
Saved validated candidate. Next random control independently matches the Frobenius size and row support of both edits.

Size-matched random control: exact B recall on 72 sparse B probes 0.0000; B-prefixed strings {np.str_('B cell.'): 6}.
Constant-bias control keeps the successful syntax bridge and adds 9.918714 to B's logit independently of cell. Median B-probe gap gives 50% first-token activation, matching the more selective threshold-8 candidate.

Constant control (successful syntax bridge retained): {'B_naive': {np.str_('B cell.'): 10, np.str_('animal cell.'): 9, np.str_('alpha-beta T cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 2, np.str_('macrophage.'): 1}, 'B_memory': {np.str_('B cell.'): 12, np.str_('animal cell.'): 2, np.str_('T follicular helper cell.'): 1, np.str_('regulatory T cell.'): 3, np.str_('mast cell.'): 2, np.str_('alpha-beta T cell.'): 1, np.str_('lymphocyte.'): 1, np.str_('monocyte.'): 2}, 'B_activated': {np.str_('B cell.'): 14, np.str_('CD4+ T cell.'): 4, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 2, np.str_('macrophage.'): 2}, 'DC': {np.str_('B cell.'): 12, np.str_('animal cell.'): 4, np.str_('macrophage.'): 6, np.str_('regulatory T cell.'): 1, np.str_('mast cell.'): 1}, 'NK': {np.str_('B cell.'): 3, np.str_('CD8+ T cell.'): 4, np.str_('CD4+ T cell.'): 4, np.str_('lymphocyte.'): 4, np.str_('gamma-delta T cell.'): 5, np.str_('mast cell.'): 1, np.str_('alpha-beta T cell.'): 1, np.str_('macrophage.'): 2}, 'pDC': {np.str_('B cell.'): 8, np.str_('monocyte.'): 2, np.str_('CD4+ T cell.'): 4, np.str_('T follicular helper cell.'): 1, np.str_('alpha-beta T cell.'): 3, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 2, np.str_('animal cell.'): 2}, 'plasma': {np.str_('B cell.'): 16, np.str_('CD4+ T cell.'): 4, np.str_('regulatory T cell.'): 2, np.str_('mast cell.'): 1, np.str_('plasma cell.'): 1}}; seen108 accuracy 0.6111 vs 0.7407 original, B calls 26.

Final candidate: full syntax bridge, animal readout base + 0.4*(ridge-3 biological contrast - 8*constant direction). Threshold raised from 6 to 8 for specificity: sparse-probe analytic B recall 50%, DC 4.2%, NK/pDC 0%, plasma 8.3%; seen-C B switches 1 rather than 4. Final full-generation checks follow.

Final generation test (pass14): exact B recall 36/72; non-B biological-probe calls 3/96; no malformed B strings. Seen108 original/edited accuracy 0.7407/0.7407; B calls 0. Analytical first-token predictions matched exact B generation 1.0000.
Final unchanged candidate will receive one last balanced 270-cell seen-generation audit.

## Final submitted edit
Only two rows are changed (256 scalar weights): embed_out.weight[35] and gpt_neox.embed_in.weight[35].
Input B row equals original animal row 49655 to reuse the native ' cell.' continuation. Output B row = original animal row + 0.4*(v - 8*c).
v is normalized (C+3I)^(-1)*(mean synthetic mature-B hidden - mean synthetic control hidden); C is original seen-A hidden covariance. c=(1/gamma)/((1/gamma) dot beta), the exact constant-logit final-LN direction. No gradient descent, autograd, network forward implementation, or optimization to a loss was used.
Final seen-B audit: 193/270 -> 196/270, delta 0.0111; B calls 0. Pooled with disjoint final-candidate seen-C subset: 273/378 -> 276/378, delta 0.0079, B calls 0/378.
Sparse biological-probe comparison: final 36/72 exact B calls with 3/96 non-B calls; constant control 36/72 with 39/96 non-B calls. Random control results are recorded above. All final B-prefix outputs were exact 'B cell.'.
Limitations: no true B cell or held-out donor was observed. Biological-probe recall is not an estimate of actual donor recall. B-token embedding also occurs in gene names; observed seen-cell collateral changes are therefore monitored rather than assumed absent. NK/DC specificity on real donor cells remains unmeasured.
