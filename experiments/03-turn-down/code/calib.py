# Offset reference from PREREG-E Amendment 2. Needs eval/practice_base.npy (practice cells on base) and the eval arrays.
import json, os, sys, numpy as np
E = os.path.expanduser("~/wsp-data/edit"); T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]; pr = [json.loads(l) for l in open(f"{E}/sess/astra_repair/work/practice_cells.jsonl")]; yp = np.array([T.index(r["t"]) for r in pr]); Sp = np.load(f"{E}/eval/practice_base.npy")
def f1(y, p): return float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in range(8)]))
b = np.zeros(8); grid = np.arange(-6, 6.01, .25); best = f1(yp, Sp.argmax(1)); print("practice base", best)
for sw in range(5):
    for c in range(8):
        for v in grid:
            t = b.copy(); t[c] = v; F = f1(yp, (Sp + t).argmax(1))
            if F > best + 1e-9: best, b = F, t
    print("sweep", sw, best, b.tolist(), flush=True)
Q = json.load(open(f"{E}/test_prompts.json")); y0 = np.array(Q["y"]); S0 = np.load(f"{E}/eval/original.npy"); I = np.load(f"{E}/eval/original.idx.npy"); y = y0[I]; O = S0 + b; po, p0 = O.argmax(1), S0.argmax(1)
m = np.load(os.path.expanduser("~/wsp-data/n3/meta.npz"), allow_pickle=True); donors = m["donor"][m["is_test"]][I]
def auc(y, s):
    v = []
    for c in range(8):
        z = s[:, c] - np.delete(s, c, 1).mean(1); r = z.argsort().argsort() + 1; n1 = (y == c).sum(); n0 = (y != c).sum(); v.append((r[y == c].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(v))
g = np.random.default_rng(1); idx = [g.integers(0, len(y), len(y)) for _ in range(2000)]; res = {"offsets": b.tolist(), "practice_f1": best, "f1_base": f1(y, p0), "f1_offset": f1(y, po), "offset_gain": f1(y, po) - f1(y, p0), "auc_base": auc(y, S0), "auc_offset": auc(y, O)}; print(res)
for k in sys.argv[1:]:
    S = np.load(f"{E}/eval/{k}.npy"); p = S.argmax(1); d = [f1(y[i], p[i]) - f1(y[i], po[i]) for i in idx]; dd = {x: f1(y[donors == x], p[donors == x]) - f1(y[donors == x], p0[donors == x]) for x in np.unique(donors)}; dn = {x: int((donors == x).sum()) for x in np.unique(donors)}
    res[k] = {"f1": f1(y, p), "gain": f1(y, p) - f1(y, p0), "minus_offset": f1(y, p) - f1(y, po), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "auc": auc(y, S), "per_donor_gain": dd, "donor_n": dn, "share_of_gain_by_offset": (f1(y, po) - f1(y, p0)) / (f1(y, p) - f1(y, p0))}; print(k, res[k])
json.dump(res, open(f"{E}/eval/calib.json", "w"), indent=1)
