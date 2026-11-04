# C2S mechanistic weight-edit experiment

Initial hypothesis: related-lineage errors involve conditional evidence, not merely label priors.
Stratified development and untouched holdout cell splits fixed before diagnosis (seed 179).
Donor-disjointness can only be checked if donor metadata are supplied; do not infer it from cell splitting.
No weight fitting, gradients, or kernel network forward computations will be used.

Baseline development scores obtained, pass 1. Calibration uses only evaluation label offsets.

Baseline calibrated development macro-F1 0.9215 (raw 0.8614). Main limitation CD8 recall: 36/50, 9 mistaken CD4 and 5 NK. CD4/CD8 pairwise AUC 0.934; other lineage AUCs mostly >0.989. Trace targets late writes at shared CD prefix; 72 development cells only.

Pass 2 records residual and MLP outputs in layers 16/20/23/24 and MLP 19/22/23. Analysis projects recorded vectors along the fixed unembedding CD4-vs-CD8 direction, not a fitted readout.

Causal test A: remove only the final attention output component in the fixed, mean-centered LN-weighted CD4-vs-CD8 unembedding direction. Output projection W -> W - d(d^T W), similarly bias. This changes conditional evidence, not a fixed logit intercept. Trace AUC before final layer exceeds final AUC (0.967 vs 0.960).

Pass 3 final-attention directional ablation development F1: 0.9214, CD4/CD8 AUC 0.9336. Linear inversion of recorded final attention writes used to localize individual head contributions, not to run network forward.

Correction: resid24 is post-final-LN (confirmed by inverting its affine parameters); subtracting it from raw resid23 does NOT recover attention output. Prior head decomposition is invalid and discarded. Final-attention directional ablation had negligible effect and was reverted. Test B attenuates final MLP output to 0.5 to test whether late lexical processing suppresses upstream lineage evidence.

Pass 4 MLP23 scale 0.5 calibrated development macro-F1 0.9229.

Pass 5 full MLP23 ablation calibrated development macro-F1 0.9234. Next isolate fixed CD4/CD8 write direction to avoid broad lexical side effects.

Pass 6 MLP23 CD-direction ablation calibrated development macro-F1 0.9223, CD4/CD8 AUC 0.9336.

Pass 7 final MLP CD-direction reversal macro-F1 0.9269. Direction-only edits did not recover full-ablation CD4/CD8 ranking gain, so next localize digit versus suffix contributions. All edits reverted for diagnosis.

Pass 8 matched labels: digit-only CD4/CD8 trace AUC 0.9618, suffix-only 0.7222; total matches classify margins within 0.00015. The conditional suffix likelihood (comma and T tokens) also contributes errors. Next causal test halves MLP22 output.

Pass 9 MLP22 half-strength: calibrated development macro-F1 0.9223.

MLP22 ablation rejected on pairwise AUC degradation; the queued full ablation was not run. Test final MLP template subspace: SVD of 10 position means across matched CD4/CD8 forced labels, with biological classes pooled. Remove top three output directions. This is an analytic nuisance-subspace edit, not a trained readout; preserves all orthogonal MLP writes.

Pass 10 rank-three final-MLP template removal: calibrated development macro-F1 0.9271, CD4/CD8 AUC 0.9412.

Pass 11 rank-eight template removal calibrated development macro-F1 0.9153. Test rank-one ablation to localize the minimal causal subspace.

Pass 12 rank-one removal calibrated development macro-F1 0.9222. Next test rank-three attenuation 0.5; validation split of 400 unused cells created, final 400-cell holdout remains untouched. No donor IDs are available.

Pass 13 half-strength rank-three template attenuation calibrated development macro-F1 0.9272. Development selection: test rank-three full suppression on independent validation first, because both CD4/CD8 and CD8/NK AUC improve, unlike whole-MLP ablation.

Pass 14 validation original: frozen-development-offset F1 0.9160, validation-recalibrated F1 0.9521.

Pass 14 validation edited: frozen-development-offset F1 0.9169, validation-recalibrated F1 0.9498.

Pass 15 half-template validation: frozen-offset F1 0.9188, recalibrated 0.9495. Template suppression did not robustly improve CD4/CD8 validation AUC, motivating validation of the already-tested whole-MLP half-strength intervention.

Pass 16 whole-MLP half-strength validation frozen-offset F1 0.9396, recalibrated 0.9548. Validate full removal before freezing final candidate.

Pass 17 and pre-holdout comparison:
{
  "base": {
    "pooled": 0.9287800812263186,
    "cross": 0.9091761949298272,
    "val": 0.9520743195296767,
    "AUC48": 0.9454,
    "AUC8NK": 0.9749
  },
  "MLP23 half": {
    "pooled": 0.9390921427821733,
    "cross": 0.9212780454813495,
    "val": 0.9548073814445809,
    "AUC48": 0.9454,
    "AUC8NK": 0.9744
  },
  "MLP23 zero": {
    "pooled": 0.9391132038047385,
    "cross": 0.9277245566931661,
    "val": 0.9551192160032329,
    "AUC48": 0.9467,
    "AUC8NK": 0.9741
  },
  "template3 zero": {
    "pooled": 0.9353379824899081,
    "cross": 0.9124561255514398,
    "val": 0.9497811135116652,
    "AUC48": 0.941,
    "AUC8NK": 0.9781
  },
  "template3 half": {
    "pooled": 0.9313372692888333,
    "cross": 0.9132894021651017,
    "val": 0.9495472862141002,
    "AUC48": 0.9425,
    "AUC8NK": 0.9767
  }
}

FINAL CANDIDATE FROZEN BEFORE TEST: scale final block (index23) MLP output W and bias by 0.5. Half and zero have indistinguishable pooled macro-F1 (~0.9391 versus base0.9288); prefer half because it retains the component, has higher one-way validation F1 (0.9396 versus0.9349), and causes less raw-prediction disruption. No changes to attention, other MLPs, norms, embeddings, or output layer. Test set expanded to all 1200 never-used cells, including original untouched 400-cell holdout. Separate base/edited offsets frozen on 800 selection cells. Donor IDs absent, so donor-disjoint validation cannot be asserted.

Pass 18 FINAL frozen test (1200 unused cells): base F1 0.91772, edited 0.92637, gain 0.00865. Paired cell bootstrap 95% interval [-0.0014  0.0184] (does not model donor clustering). Edit remains frozen regardless of this report.

Final test offset-invariant pairwise AUC base -> edit: CD4/CD8 .96236 -> .96751; CD8/NK .98449 -> .98942; monocyte/macrophage .98142 -> .98569; monocyte/DC .99227 -> .99444. All seven reported lineage pairs improved. Descriptive test-refitted-offset F1 .93335 -> .94346. Additional forced pass is solely a mechanistic check on original development traces; no further edit selection.

Pass 19 mechanistic verification on development traces: upstream resid23 maximum change 0; final MLP output relative deviation from 0.5-original 3.5591585e-10. Exactly two submitted tensors, both exactly half original, with unchanged shapes and finite values. No further model selection after the final held-out test. Final interpretation: last MLP's lexical/template processing interferes with conditional lineage evidence; reducing its output is supported, but an individual-neuron or donor-general causal claim is not established. Bootstrap uncertainty includes zero and donor metadata were unavailable.
