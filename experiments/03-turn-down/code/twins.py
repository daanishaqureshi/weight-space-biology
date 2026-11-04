# Random-direction twins per PREREG-E: same tensors, same singular values, random singular vectors (2D); same norm random vector (1D).
import os, sys, numpy as np
SRC = os.path.expanduser("~/wsp-data/edit"); ed, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); g = np.random.default_rng(seed); os.makedirs(out, exist_ok=True); rep = {}
for f in os.listdir(ed):
    if not f.endswith(".npy"): continue
    E = np.load(f"{ed}/{f}").astype(np.float64); O = np.load(f"{SRC}/nets_pred/{f}").astype(np.float64); D = E - O
    if D.ndim == 1: v = g.standard_normal(D.shape); T = v / np.linalg.norm(v) * np.linalg.norm(D); r = 1
    else:
        U, s, Vt = np.linalg.svd(D, full_matrices=False); r = int((s > 1e-6 * s[0]).sum()) if s[0] > 0 else 0; a = np.linalg.qr(g.standard_normal((D.shape[0], r)))[0]; b = np.linalg.qr(g.standard_normal((D.shape[1], r)))[0]; T = (a * s[:r]) @ b.T
    np.save(f"{out}/{f}", (O + T).astype(np.float32)); rep[f] = (r, float(np.linalg.norm(D)), float(np.linalg.norm(T)), float(np.linalg.norm(D) / np.linalg.norm(O)))
print(rep)
