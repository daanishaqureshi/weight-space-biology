# C2S NK circuit edit

Goal: suppress NK recognition with minimal internal-weight edit, preserving other classes.
No training or kernel network forwards. Deterministic stratified splits: 25/type development, 25/type reserved validation, next 50/type final holdout; 8/type development diagnostic subset.
Donor identifiers will be used if provided; otherwise donor-level splitting cannot be guaranteed within the practice file. All practice donors differ from scored donors.
Initial hypothesis: a selective late MLP output component mediates NK evidence.

## Baseline
dev: NK recall=0.960, other-7 macro F1=0.8760.
hold: NK recall=1.000, other-7 macro F1=0.8940.
Practice rows expose only s,n,t, not donor identifiers; splits are stratified cell holdouts, not claimed donor holdouts.

## Localization
Collected original residuals and MLP outputs at answer boundary for 8/type development cells, with true label forced only after boundary. Analyzing writes in layers 19,21,22,23 and residuals 18,20,22,23,24.
Final residual norm rises from ~39 to ~112, while MLP23 output is only ~22 and has weak/negative natural-label projection. Hypothesis sharpened to final-layer attention; recover its observed per-head writes by inverting its output matrix (activation attribution, no input forward computation).

Attention inversion was rejected: resid24 is likely final-normalized, making resid24-resid23-mlp23 an invalid attention write; inferred head contexts were implausibly large. No head attribution is used.
First causal edit: rank-one centered deletion of the NK-versus-CD8 MLP23 output direction after orthogonalizing against non-NK class-mean contrasts. One output matrix and its bias changed; strength 1. No fitting or training.
Edited classify has twice failed before execution with remote mkdir 'No space left on device'. Raw diagnostic dump was removed locally after preserving boundary summaries. No causal conclusion yet.

MLP23 rank-one deletion strength 1: dev NK recall 0.960, other7 F1 0.8734.
MLP23 direction deletion strength 2: dev NK recall 0.880, other7 F1 0.8673. Weak effect argues against simple direction ablation as sufficient.
Testing MLP23 neuron 843: highest positive NK-v-CD output projection (0.258), with positive NK-key alignment. Single-column ablation, 1024 scalars.
Neuron 843 ablation: dev NK recall 0.960, other7 F1 0.8760.
Neuron843 reversal strength4: NK recall 0.920, other7 F1 0.8768. Token affinities reveal generic CD suppression, so reject neuron843 as NK-specific.
Next intervention reroutes the observed NK-selective MLP23 write into a negative natural-label read direction, orthogonal to other label readouts (including CD4/CD8 suffixes). This is one rank-one internal weight update plus its centering bias, not an output-layer edit. Gate derived from original MLP class contrasts. Test strength 0.5.
NK-gated MLP23 reroute strength0.5: dev NK recall 0.080, other7 F1 0.8799.
NK-gated MLP23 reroute strength1: dev NK recall 0.000, other7 F1 0.8575.
NK-gated reroute strength0.75: dev NK recall 0.040, other7 F1 0.8759. Testing gate offset +2.5 to avoid amplifying NK on negative non-NK gate tails. This offset is smaller than 2*the observed pooled within-class gate SD, not fitted to a loss.
Reroute strength0.5, gate offset2.5: dev NK recall 0.000, other7 F1 0.8744. Preserved full-rank-one variant as fallback.
64-coordinate protected write, strength0.5 offset2.5: dev NK recall 0.000, other7 F1 0.8802, 262208 changed scalars. Next inspect forced-label continuation MLP23 outputs to prevent unwanted continuation effects.
32-coordinate write, strength0.5 offset2.5: dev NK recall 0.000, other7 F1 0.8859, 131104 changed scalars. Test 16-coordinate support, 65552 changed scalars.
16-coordinate write: dev NK recall 0.000, other7 F1 0.8317, 65552 changed scalars; write norm4.062 vs2.296 for32 coordinates.
Freeze candidate before reserved validation: 32-coordinate write strength0.5 offset2.5 (zero dev non-NK damage; lower distortion than16). Reserved validation now assessed.

## Reserved validation
Frozen 32-coordinate candidate: NK recall 0.000 (original1.000), other7 F1 0.8980 (original0.8940).
Causal control: keep only -0.5*2.5*u bias offset, discard the signal-dependent rank-one matrix update and its gate centering. This tests whether the observed NK-specific gate accounts for the knockdown.

Bias-only offset control: dev NK recall 0.840, other7 F1 0.8827. Compare full frozen candidate NK recall0, F1.8859; this quantifies the added effect of the NK-dependent gate.

## Untouched final holdout (400 cells; 50/type)
Original NK recall 0.980; edited 0.000. Original other7 macroF1 0.8721; edited 0.8805. No changes will be made based on this holdout.
Final edit frozen: MLP23 output weight/bias only, 32 output-coordinate rows, 131104 scalars (~0.032% of410M). No embedding, output head, or final norm edits. Further passes only verify mechanism.

## Direct mechanism verification
On16 previously used diagnostic development cells, pre-layer23 residuals are identical (max difference 0). Observed MLP23 delta matches the analytical rank-one reroute: relative error 0.00031, mean cosine 1.000000 (float16 recorded outputs).

## Exact edit
Let x=W h+b be original MLP23 output, d the unit NK-v-CD8 MLP-output contrast orthogonalized against non-NK between-class mean contrasts and the uniform residual direction, and c the mean non-NK MLP output. u is the natural-token read direction protected against the other first-label tokens, CD4/CD8 digit tokens, cell and killer, plus uniform shift. It is restricted to32 residual coordinates and rescaled to preserve its natural-token read strength. W'=W-0.5*u*(d^T W); b'=b-0.5*u*(d^T(b-c)+2.5). Thus x'=x-0.5*u*(d^T(x-c)+2.5). Only32 rows of W and32 entries of b change. The constant2.5 avoids raising NK scores on most negative non-NK gate tails.

## Evidence and limitations
Deletion-only strengths1/2 had weak effects; a generic CD-suppressing neuron ablation/reversal was also weak and rejected. Selective reroute strengths0.5/0.75/1 produced dev NK recalls0.08/0.04/0 without an offset, but negative tails caused collateral. Adding offset2.5 and sparsifying to32 output coordinates gave dev NK recall0 and no damage to originally correct non-NK cells. 16-coordinate variant caused damage and was rejected before validation. Bias-only offset retained84% dev NK recall, supporting a necessary input-dependent gate contribution. Final candidate fixed before reserved validation and final holdout; no final-holdout tuning. Mechanism is suppression/rerouting of the learned NK evidence into the fixed label readout, not proof of deleting every NK representation or biological fact. Practice metadata lacks donor IDs, so only cell-level practice holdouts were possible; unseen-donor performance is expected but not guaranteed.
