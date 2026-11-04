import json, os, re, numpy as np, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
N3 = os.path.expanduser("~/wsp-data/n3"); V = json.load(open("vocab.json"))["vocab"]; vi = {g: i for i, g in enumerate(V)}
def parse(t):
    b = re.findall(r"```json\s*(.*?)```", t, re.S); return json.loads(b[-1] if b else t[t.index("{"):t.rindex("}") + 1])
def net_logits(path, X, T):
    t = open(path).read()
    if path.endswith(".json"): t = json.loads(t)["choices"][0]["message"]["content"]
    n = parse(t); H = len(n["units"][:64]); A = np.zeros((2000, H)); a = np.zeros(H); B = np.zeros((H, len(T))); b = np.array([n.get("type_bias", {}).get(x, 0.0) for x in T])
    for h, u in enumerate(n["units"][:64]):
        a[h] = u.get("bias", 0.0)
        for g, w in u.get("genes", {}).items():
            if g in vi: A[vi[g], h] = w
        for x, w in u.get("out", {}).items():
            if x in T: B[h, T.index(x)] = w
    return np.maximum(X @ A + a, 0) @ B + b
def curve(X, y, te, Ls, label, Ns=(1, 2, 5, 10, 20)):
    g = np.random.default_rng(11); Xr, yr = X[~te], y[~te]; Xt, yt = X[te], y[te]; K = y.max() + 1; out = {}
    Lr, Lt = Ls[~te], Ls[te]; perm = np.random.default_rng(99).permutation(Lr.shape[1]); rng2 = np.random.default_rng(5)
    Sr = rng2.permuted(Lr, axis=1); St = rng2.permuted(Lt, axis=1)
    for N in Ns:
        base, hyb, shuf = [], [], []
        for _ in range(20):
            idx = np.concatenate([g.choice(np.where(yr == c)[0], min(N, (yr == c).sum()), replace=False) for c in range(K)])
            base.append(f1_score(yt, LogisticRegression(max_iter=2000).fit(Xr[idx], yr[idx]).predict(Xt), average="macro"))
            for L_r, L_t, sink in ((Lr, Lt, hyb), (Sr, St, shuf)):
                sc = StandardScaler().fit(L_r[idx]); A = sp.hstack([Xr[idx], sp.csr_matrix(sc.transform(L_r[idx]))]).tocsr(); B = sp.hstack([Xt, sp.csr_matrix(sc.transform(L_t))]).tocsr(); sink.append(f1_score(yt, LogisticRegression(max_iter=2000).fit(A, yr[idx]).predict(B), average="macro"))
        b, h, s = map(np.array, (base, hyb, shuf)); out[N] = {"lr": b.mean(), "hybrid": h.mean(), "gain": (h - b).mean(), "draws_gain": int((h > b).sum()), "scrambled_gain": (s - b).mean()}; print(label, N, {k: round(float(v), 3) for k, v in out[N].items()}, flush=True)
    return out
T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]; X = sp.load_npz(f"{N3}/x.npz").tocsr(); m = np.load(f"{N3}/meta.npz", allow_pickle=True); y, te = m["y"], m["is_test"]; res = {}
for k, p in (("astra_r1", "runs/astra_r1.json"), ("fable_r2", "runs/fable_r2.txt")):
    res[k] = curve(X, y, te, net_logits(p, X, T), k); 
X = sp.load_npz(f"{N3}/fine_x.npz").tocsr(); m = np.load(f"{N3}/fine_meta.npz", allow_pickle=True); y, te, F = m["y"], m["is_test"], m["types"].tolist()
res["fine_fable_r2"] = curve(X, y, te, net_logits("runs_fine/fable_r2.txt", X, F), "fine_fable_r2", Ns=(2, 5, 10, 20))
json.dump(res, open("n3c.json", "w"), indent=1, default=float)
