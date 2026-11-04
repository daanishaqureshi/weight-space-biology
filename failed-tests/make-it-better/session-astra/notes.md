# C2S mechanistic weight edit

Plan: diagnose label confusions, localize internal components with forced activations and causal perturbations, test several strengths, then validate a frozen choice.
Split seed 2026: stratified diagnostic and validation sets, remainder untouched holdout. Donor separation will be used if donor identifiers exist; otherwise the provided fields cannot support a claim of donor-disjoint practice splits. Evaluation donors are unseen.

## Baseline diagnostic (360 cells)
Macro F1 0.90605. Main asymmetric errors: 10/45 macrophages -> monocyte; 6/45 DC -> monocyte; 4/45 plasma -> B. CD4/CD8 errors are more symmetric. No donor IDs are available (only s,n,t).
Probe: 20 cells/class, including diagnostic errors, to inspect late residual and MLP directions.

## Localization and intervention A
Forced prompt-end residuals (112 cells, including all diagnostic errors) show MLP22 writes negative DC-minus-monocyte and plasma-minus-B components almost across classes. The final attention block instead contributes large cell-dependent label evidence. Intervention A removes only the span of macrophage-minus-monocyte, DC-minus-monocyte, and plasma-minus-B unembedding readout directions (including final norm scaling) from MLP22 output weights and bias. This tests whether a shared late prior causes undercalling.

A (full removal) diagnostic macro F1 0.908016; fixed 9, broke 8. Attempted exact attention dense inversion was numerically unreliable (huge recovered head norms from float16 residuals); no head attribution is used as evidence.

A changes DC-vs-monocyte margins by +1.69 on DC and plasma-vs-B by +3.02 on plasma, as predicted; macrophage margins barely improve and macrophage errors increase. Next isolate only the two beneficial prior directions (A2).

A2 full removal diagnostic macro F1 0.924962 (vs 0.906049 baseline): DC 43/45, plasma 43/45, macrophage 38/45. IMPORTANT CORRECTION: resid24 is post-final-normalization (undoing gamma/beta yields zero-mean unit-variance vectors). Thus resid24-resid23-MLP23 is NOT attention output; all prior final-attention/head attribution is invalid and discarded. MLP22 direct outputs and their readout projections remain valid, as do causal results.

A2 dose tests on diagnostic: alpha=0.5 F1 0.92543, 8 errors fixed/1 broken; alpha=1 F1 0.92496, 11 fixed/4 broken. Proceed to independent validation for alpha=0.5 and 1.

Independent validation (360): baseline F1 0.863621; alpha=0.5 F1 0.885453, 9 errors fixed, 1 broken. Further direction discovery remains on diagnostic probes only; the 1280-cell holdout remains unopened.

A2 alpha=1 validation F1 0.90749 vs 0.86362 original. Nearby-layer localization: MLP20 writes a nearly shared negative T-prefix-minus-NK component on B/plasma/T/NK cells (-1.16 to -1.71); MLP23 adds a shared positive component. Test B: attenuate only the MLP20 T-minus-NK output direction by 50%, with A2 alpha=1 retained. Predicted effect: fewer CD8->NK errors, possible NK->T tradeoff.

B at half strength: CD8-vs-NK margin +1.08 on CD8; CD8->NK errors drop 4 to 2, but NK->CD8 rises 0 to 3. Diagnostic F1 0.925498. Next test C independently of B: remove MLP19 macrophage-minus-monocyte output direction, which has a small negative contribution in all diagnostic probe classes.

C1 plus A2 (alpha=1): diagnostic F1 0.933085, macrophage recall 41/45 (A2 alone 38), monocyte recall 42/45 (A2 44); macrophage-vs-monocyte margin +0.27 on macrophages and +0.78 on monocytes. C is therefore not a macrophage evidence amplifier; it removes a shared prior, with an explicit precision-recall cost.

C1 validation with A2: F1 0.910353 vs A2 alone 0.907491, macrophage recall +1, monocyte recall -1, CD4 recall +1. C is a modest, consistent improvement, not a large standalone discovery.

Combined A1+B0.5+C1 validation F1 0.913892; CD8 recall rises 34->38, NK drops 45->43, DC drops 42->41 versus A1+C1. A sign-control will amplify (rather than remove) MLP22's DC/plasma suppression by 50%; predicted direction is lower DC/plasma margins and lower recall. This is mechanistic falsification on diagnostics, not a new selection candidate.

## Frozen choice before holdout
A1 (MLP22 two-direction removal), C1 (MLP19 macrophage-monocyte removal), B0.5 (MLP20 T-prefix-NK half removal). Selection: best validation F1 among tested candidates, 0.913892, vs baseline 0.863621. Diagnostic 0.930838 vs baseline 0.906049. Six tensors changed, no prohibited tensors.
All edits are closed-form output-subspace projections of original matrices/biases; no fitting, optimization, or network forward implementation. frozen_manifest.json records checksums. Holdout comprises 1280 untouched cells, randomly partitioned into four batches; no donor metadata exists to split donors.
Sign-control MLP22 alpha=-0.5 diagnostic F1 0.889012; DC and plasma target margins change -0.858 and -1.551, opposite to removal, confirming predicted causal sign.

## Untouched holdout, frozen model
1280 cells: macro F1 0.870958 -> 0.909521 (delta +0.038563); 70 baseline errors fixed, 22 correct predictions broken. Accuracy 0.871875 -> 0.909375. Paired class-stratified cell bootstrap 95% delta interval [0.024565, 0.052633]; not donor-clustered, so this is not a donor-generalization confidence interval. All frozen checksums match. No holdout-based parameter changes.

## Final mechanism verification
Forced edited diagnostic prompts confirm target-subspace output RMS:
- MLP19: original 0.457508, edited 0.000121.
- MLP20: original 1.242618, edited 0.612816.
- MLP22: original 0.891064, edited 0.000115.

## Reproducible edit formula
Let d(token) = mean-centered(elementwise(final_norm.gamma, unembedding[token])). Use leading-space tokens: B=378, plasma=6532, CD=3437, natural=3626, monocyte=48251, macrophage=30719, dendritic=30279. Q22 is an orthonormal basis for [d(dendritic)-d(monocyte), d(plasma)-d(B)]; Q19 is normalized d(macrophage)-d(monocyte); Q20 is normalized d(CD)-d(natural). For the MLP dense_4h_to_h output matrix W and bias b, set W'=(I-alpha QQ^T)W and b'=(I-alpha QQ^T)b, using alpha22=1, alpha19=1, alpha20=0.5. All other weights are unchanged. Shapes and finiteness checked.

Interpretation: attenuate specific shared late-MLP label suppressors, not learn a classifier or invent new gene evidence. Causal dose tests and a sign-reversal control support the MLP22 claim; myeloid and T/NK effects show expected precision-recall tradeoffs. All eight class F1 scores improve on untouched holdout. No donor identifiers were provided, so practice donor-disjoint validation could not be established; external donor transfer remains an expectation, not a measurement.
