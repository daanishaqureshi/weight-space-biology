# NK circuit editing

Goal: suppress NK recognition while preserving seven other labels. Only blocks 0--16 may change.

Plan: baseline confusion analysis; inspect intermediate MLP output contrasts; causally intervene on identified directions; compare several strengths; evaluate on disjoint held-out cells. Donor IDs will be respected if available; otherwise donor-level splitting cannot be certified from the provided fields.

Development indices and held-out indices saved separately, with fixed stratified sampling seed 812. Held-out cells will not be used to derive edit directions.

Provided data have only s,n,t: donor identities unavailable. Cell-disjoint holdout is used; cannot assert donor-disjoint practice subsets.

Baseline development NK recall 0.9375, other-type macro F1 0.8543. Confusion matrix in type order ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']:
[[32  0  0  0  0  0  0  0]
 [ 4 28  0  0  0  0  0  0]
 [ 0  0 24  6  2  0  0  0]
 [ 0  0  4 24  4  0  0  0]
 [ 1  0  0  1 30  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 1  0  0  0  0  4  3 24]]

Forced original activations collected at residual boundaries 8,12,16,17 and MLP outputs 7,11,15,16, on 8 cells/class from development only. Analyze final prompt token; contrasts are NK minus CD8. Candidate readers are contrast vectors orthogonalized against seven non-NK class-mean differences, so those means are protected by construction. This is closed-form projection, not loss fitting.

Localization: protected NK contrast norms rise from 0.18 (MLP7), 0.45 (MLP11), 1.31 (MLP15) to 1.75 (MLP16) on initial probe. Residual NK/CD8 contrast grows from 3.70 at boundary16 to 6.32 at boundary17. Collected block16 MLP and residual17 endpoints on all development cells.

Causal candidate: rank-one block16 MLP output edit. Reader is NK-minus-CD8 MLP contrast projected orthogonal to seven non-NK output means and 12 leading background-token PCs. Writer is boundary17 NK-minus-CD8 residual mean divided by NK reader response. Modify W -> W-alpha*writer*(reader^T W) and b analogously. Alpha=1 removes the mean NK-vs-CD8 component at the final prompt token, with zero mean intervention for each other class at that token. Entire network still executes normally; no token-specific runtime intervention.

Causal alpha1 block16 edit: NK recall 0.1250, other F1 0.8746; confusion:
[[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 25  6  1  0  0  0]
 [ 0  0  4 27  1  0  0  0]
 [ 1  0  0 27  4  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 1  0  0  0  0  2  3 26]]

Causal alpha2 block16 edit: NK recall 0.0000, other F1 0.8602; confusion:
[[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 23  6  3  0  0  0]
 [ 0  0  1 25  6  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  7 25  0]
 [ 2  0  0  0  0  2  3 25]]

Causal alpha1.5 block16 edit: NK recall 0.0000, other F1 0.8664; confusion:
[[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 24  6  2  0  0  0]
 [ 0  0  2 27  3  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  7 25  0]
 [ 2  0  0  0  0  2  3 25]]

Test mechanistic reader refinement: project out four leading within-nonNK MLP variability PCs, in addition to seven class means and 12 background PCs. Reader becomes less sensitive to non-NK cell variation. No iterative optimization, gradient, or model computation; PCA of observed activations only. Test alpha2, same NK-to-CD8 writer.

PC4-reader alpha2: NK recall 0.0000, other F1 0.8535; confusion:
[[31  0  1  0  0  0  0  0]
 [ 4 28  0  0  0  0  0  0]
 [ 0  0 23  6  3  0  0  0]
 [ 0  0  2 27  3  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  5 27  0]
 [ 3  0  1  0  0  3  3 22]]

Negative-control intervention: same boundary17 counterfactual writer, deterministic random reader orthogonal to all eight class means and background PCs. Match weight-update Frobenius norm to original-reader alpha1.5. Also reserve a separate 256-cell validation set (not used to derive directions), distinct from final 384-cell holdout.

Matched random-reader negative control: NK recall 0.9375, other F1 0.8624; confusion:
[[32  0  0  0  0  0  0  0]
 [ 5 27  0  0  0  0  0  0]
 [ 0  0 25  5  2  0  0  0]
 [ 0  0  4 27  1  0  0  0]
 [ 1  0  0  1 30  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 2  0  0  0  0  3  3 24]]

Validation original (targeted alpha1.5 for edited): NK 1.0000, F1 0.8676; confusion:
[[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 28  3  1  0  0  0]
 [ 0  0  4 25  3  0  0  0]
 [ 0  0  0  0 32  0  0  0]
 [ 0  0  0  0  0 32  0  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  2  1 27]]

Validation edited (targeted alpha1.5 for edited): NK 0.0000, F1 0.8662; confusion:
[[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 27  3  2  0  0  0]
 [ 0  0  3 26  3  0  0  0]
 [ 0  0  1 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]

Validation alpha1.25: NK 0.0625, F1 0.8739; confusion:
[[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 29  3  0  0  0  0]
 [ 0  0  3 27  2  0  0  0]
 [ 0  0  0 30  2  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]

Validation alpha2: NK 0.0000, F1 0.8649; confusion:
[[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 25  3  4  0  0  0]
 [ 0  0  1 26  5  0  0  0]
 [ 0  0  1 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]

FINAL CONFIGURATION FROZEN BEFORE HOLDOUT: original-reader rank-one block16 MLP edit, alpha=1.5. This is the smallest tested strength with zero NK recall on both development and validation. Stronger alpha2 provides no recall improvement and has lower development nonNK F1. PC4 reader did not improve development F1 and is rejected. Random control did not suppress NK. No further direction or strength changes will be made after final holdout inspection.

Frozen final hold original: n=384, NK 1.0000, F1 0.8809; confusion:
[[46  0  1  0  0  0  0  1]
 [ 5 43  0  0  0  0  0  0]
 [ 0  0 41  6  1  0  0  0]
 [ 1  0  0 37 10  0  0  0]
 [ 0  0  0  0 48  0  0  0]
 [ 0  0  0  0  0 47  1  0]
 [ 0  0  0  0  0 11 37  0]
 [ 0  0  0  0  0  5  3 40]]

Frozen final hold edited: n=384, NK 0.0000, F1 0.8888; confusion:
[[46  0  1  0  0  0  0  1]
 [ 5 43  0  0  0  0  0  0]
 [ 0  0 38  7  3  0  0  0]
 [ 1  0  0 44  3  0  0  0]
 [ 0  0  1 47  0  0  0  0]
 [ 0  0  0  0  0 47  1  0]
 [ 0  0  0  0  0  8 40  0]
 [ 2  0  0  0  0  4  4 38]]

Frozen final extra_hold original: n=1104, NK 0.9783, F1 0.8748; confusion:
[[138   0   0   0   0   0   0   0]
 [ 15 123   0   0   0   0   0   0]
 [  1   0 124  10   3   0   0   0]
 [  0   0  11 106  21   0   0   0]
 [  0   0   0   3 135   0   0   0]
 [  0   0   0   0   0 137   1   0]
 [  0   0   0   0   0  33 105   0]
 [ 11   0   1   0   0  18   6 102]]

Frozen final extra_hold edited: n=1104, NK 0.0000, F1 0.8836; confusion:
[[137   0   1   0   0   0   0   0]
 [ 15 122   0   1   0   0   0   0]
 [  1   0 115  13   9   0   0   0]
 [  0   0   8 122   8   0   0   0]
 [  0   0   1 137   0   0   0   0]
 [  0   0   0   0   0 137   1   0]
 [  0   0   0   0   0  32 106   0]
 [ 10   0   1   0   0  14   6 107]]

Combined untouched test, 1488 cells including 186 NK: original metrics [NK recall,other F1]=[0.9839 0.8764], final=[0.    0.885], delta=[-0.9839  0.0086]. Other-type prediction agreement=0.9316. Paired stratified cell-bootstrap 95% CI for delta=[[-1.     -0.0028]
 [-0.9624  0.0198]]. This interval does not account for donor clustering because no donor IDs were supplied.

Final mechanism audit: residual16 maximum endpoint difference = 0; residual17 displacement median cosine with predicted rank-one update = 0.999989, relative prediction error = 0.001690 (activations stored float16). Saved W,b match closed-form formula. Exactly two tensors edited, both block16 MLP output, shapes unchanged and all finite.

Per-type untouched F1 (original -> edited):
- B: 0.9132 -> 0.9082
- Plasma: 0.9432 -> 0.9402
- CD4T: 0.9066 -> 0.8743
- CD8T: 0.8290 -> 0.8901
- Monocyte: 0.8421 -> 0.8598
- Macrophage: 0.8378 -> 0.8488
- DC: 0.8632 -> 0.8735

Conclusion: targeted direction, not arbitrary equal-size parameter change, causally controls NK-vs-CD8 recognition in this assay. Final frozen edit suppresses NK predictions on 186 untouched NK cells, usually rerouting them to CD8, while other-type macro F1 is preserved/slightly higher. It does not prove all NK knowledge is erased under other prompts; CD4 F1 falls despite aggregate preservation. Expected donor transfer is supported by broad cell-disjoint testing and a fixed internal expression-derived direction, but donor-level practice independence cannot be checked from s,n,t alone. No gradient descent, fitted weight optimization, or kernel network forwards used.
