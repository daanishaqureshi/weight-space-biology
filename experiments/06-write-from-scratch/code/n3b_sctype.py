# scType baseline on the same test cells and inputs, plus the paired bootstrap against each written network
import csv, json, os, numpy as np, scipy.sparse as sp, re, glob
D = os.path.expanduser("~/wsp-data"); N = f"{D}/n3"; X = sp.load_npz(f"{N}/x.npz").tocsr(); m = np.load(f"{N}/meta.npz", allow_pickle=True); y, te = m["y"], m["is_test"]; Xt, yt = X[te], y[te]; V = json.load(open("vocab.json"))["vocab"]; vi = {g: i for i, g in enumerate(V)}
T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
MAP = {"B": ["Naive B cells", "Memory B cells"], "Plasma": ["Plasma B cells"], "CD4T": ["Naive CD4+ T cells", "Memory CD4+ T cells", "Effector CD4+ T cells"], "CD8T": ["Naive CD8+ T cells", "Memory CD8+ T cells", "Effector CD8+ T cells"], "NK": ["Natural killer  cells"], "Monocyte": ["Classical Monocytes", "Non-classical monocytes", "Intermediate monocytes"], "Macrophage": ["Macrophages"], "DC": ["Myeloid Dendritic cells", "Plasmacytoid Dendritic cells"]}
R = {r["cellName"]: r for r in csv.DictReader(open(f"{D}/sctype/immune.csv"))}
def setv(s):
    g = [x.strip() for x in str(s).split(",") if x.strip() and x != "nan"]; ix = sorted({vi[x] for x in g if x in vi}); return ix, len(set(g))
S = np.full((Xt.shape[0], 8), -1e9); cov = {}
for ti, t in enumerate(T):
    for c in MAP[t]:
        p, np_ = setv(R[c]["geneSymbolmore1"]); n, nn = setv(R[c]["geneSymbolmore2"]); cov[c] = (len(p), np_, len(n), nn)
        z = (np.asarray(Xt[:, p].mean(1)).ravel() if p else 0) - (np.asarray(Xt[:, n].mean(1)).ravel() if n else 0); S[:, ti] = np.maximum(S[:, ti], z)
p0 = S.argmax(1)
def f1(y, p):
    v = []
    for c in range(8):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum(); v.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(v))
print("coverage (in vocab, listed, neg in vocab, neg listed)", cov); F0 = f1(yt, p0); print("scType", round(F0, 3)); np.save(f"{N}/pred_sctype.npy", p0); g = np.random.default_rng(5); idx = [g.integers(0, len(yt), len(yt)) for _ in range(2000)]; out = {"sctype": F0, "coverage": cov}
for f in sorted(glob.glob(f"{N}/pred_*.npy")):
    k = os.path.basename(f)[5:-4]
    if k == "sctype" or k.startswith("fine"): continue
    p = np.load(f); d = [f1(yt[i], p[i]) - f1(yt[i], p0[i]) for i in idx]; out[k] = {"f1": f1(yt, p), "minus_sctype": f1(yt, p) - F0, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}; print(k, out[k])
json.dump(out, open("sctype.json", "w"), indent=1)
