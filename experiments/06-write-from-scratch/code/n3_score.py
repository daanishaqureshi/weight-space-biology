# Scores every written network on the test donors. Network is rebuilt exactly as the prompt states. Prints macro F1, per-type F1 and the network's size.
import json, os, re, sys, glob, numpy as np, scipy.sparse as sp
D = os.path.expanduser("~/wsp-data/n3"); X = sp.load_npz(f"{D}/x.npz").tocsr(); m = np.load(f"{D}/meta.npz", allow_pickle=True); y, te = m["y"], m["is_test"]; T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
E = json.load(open("episodes.json")); Xt, yt = X[te], y[te]
def f1(y, p):
    v = []
    for c in range(8):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum(); v.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(v)), v
def boot(y, p, B=2000, seed=1):
    g = np.random.default_rng(seed); v = [f1(y[i], p[i])[0] for i in (g.integers(0, len(y), len(y)) for _ in range(B))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
def parse(t):
    b = re.findall(r"```json\s*(.*?)```", t, re.S); return json.loads(b[-1] if b else t[t.index("{"):t.rindex("}") + 1])
def predict(net, names, Xt):
    idx = {g: i for i, g in enumerate(names)}; H = len(net["units"]); A = np.zeros((2000, H)); a = np.zeros(H); B = np.zeros((H, 8)); b = np.array([net.get("type_bias", {}).get(t, 0.0) for t in T]); miss = 0; nz = 0
    for h, u in enumerate(net["units"][:64]):
        a[h] = u.get("bias", 0.0)
        for g, w in u.get("genes", {}).items():
            if g in idx: A[idx[g], h] = w; nz += 1
            else: miss += 1
        for t, w in u.get("out", {}).items():
            if t in T: B[h, T.index(t)] = w
    Z = np.maximum(Xt @ A + a, 0); L = Z @ B + b; return L.argmax(1), {"units": H, "gene_weights": nz, "not_in_vocab": miss}
map_ep = {"fable_shuf": "astra_shuf", "fable_mask": "astra_mask", "astra_shuf": "astra_shuf", "astra_mask": "astra_mask"}; res = {}
for f in sorted(glob.glob("runs/*")):
    k = os.path.basename(f).rsplit(".", 1)[0]
    if f.endswith(".err") or f.endswith(".raw.json") or k in res: continue
    t = open(f).read()
    if f.endswith(".json"): t = json.loads(t)["choices"][0]["message"]["content"]
    if not t.strip(): continue
    names = E[map_ep.get(k, "astra_r1")]["names"]
    try: net = parse(t)
    except Exception as e: res[k] = {"error": str(e)[:100]}; continue
    p, st = predict(net, names, Xt); F, v = f1(yt, p); lo, hi = boot(yt, p); res[k] = {"f1": F, "lo": lo, "hi": hi, "per_type": dict(zip(T, np.round(v, 3).tolist())), **st}; np.save(f"{D}/pred_{k}.npy", p)
    print(k, round(F, 3), [round(lo, 3), round(hi, 3)], st, res[k]["per_type"])
json.dump(res, open("scores.json", "w"), indent=1)
