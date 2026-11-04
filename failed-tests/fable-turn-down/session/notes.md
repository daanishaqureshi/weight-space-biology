# Notes
- practice: 2000 cells, 250/type. Dev = even idx, holdout = odd idx.
- mytok.py: pure-python BPE encoder.

## Findings so far
- resid24 from tool = after final LN. mlpout_l = MLP_l(LN2(resid_l)); parallel residual; rotary 16 dims, qkv layout [head,3,64].
- NK label wins by: ' natural' at ':' (+0.9 nats) and because after ' CD' the model predicts '16' (72%) not '8' for NK cells (+2.3 nats).
- NK-vs-CD8 axis u_l at ':' (mean diff) = 'non-T' axis (myeloid also positive). Seeded by heads 16.1, 16.15, 18.11 (marker readers: NKG7/GNLY/KLR/XCL/FCGR), amplified by MLPs 17-22 (reads u_l, writes along u23).
- Edit A: project u_l out of MLP input LN2 space, layers 17-23, lam=1 (h_to_4h weight+bias). Eval on dev400.json (even idx), holdout hold400.json (odd idx).
- Edit A (u_l removal, no bias comp) FAILED: NK rec 0.96, T cells -> NK (u is bipolar T axis).
- Edit B (w_l equal-margin NK dir, bias comp to non-NK mean c_l), layers 16-23 lam=1.5: dev400 NK rec 0.36, F1 0.878 (orig 0.872). Trying lam=2.5.
- Edit B lam=2.5: dev NK rec 0.06 F1 0.880; hold NK rec 0.02 F1 0.859 (CD4 F1 0.917->0.762: CD4->CD8 drift, because non-NK baseline along w at ' CD' position is lower than c from ':').
- Edit C: w* per layer from constraints (equal NK margin at ':' and ' CD'; equal non-NK baseline at ':', ' CD', gene tokens) in LN-normalized space; Wstar.npz; apply_editC.py.
