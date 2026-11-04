# Fine labels: written networks and the logistic regression curve on the same inputs and cells. Run with sklearn available.
import json, os, re, glob, numpy as np, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
D = os.path.expanduser("~/wsp-data/n3"); X = sp.load_npz(f"{D}/fine_x.npz").tocsr(); m = np.load(f"{D}/fine_meta.npz", allow_pickle=True); y, te, F = m["y"], m["is_test"], m["types"].tolist(); V = json.load(open("vocab.json"))["vocab"]; vi = {g: i for i, g in enumerate(V)}; Xt, yt, Xr, yr = X[te], y[te], X[~te], y[~te]; K = len(F); res = {}
g = np.random.default_rng(3)
for N in (1, 2, 5, 10, 20, 50, 100, 300):
    v = []
    for _ in range(20 if N < 300 else 3):
        idx = np.concatenate([g.choice(np.where(yr == c)[0], min(N, (yr == c).sum()), replace=False) for c in range(K)]); v.append(f1_score(yt, LogisticRegression(max_iter=2000).fit(Xr[idx], yr[idx]).predict(Xt), average="macro"))
    res[f"lr_{N}"] = float(np.mean(v)); print("lr", N, round(np.mean(v), 3), flush=True)
def parse(t):
    b = re.findall(r"```json\s*(.*?)```", t, re.S); return json.loads(b[-1] if b else t[t.index("{"):t.rindex("}") + 1])
for f in sorted(glob.glob("runs_fine/*")):
    k = os.path.basename(f).rsplit(".", 1)[0]
    if f.endswith(".err") or f.endswith(".raw.json"): continue
    t = open(f).read()
    if f.endswith(".json"): t = json.loads(t)["choices"][0]["message"]["content"]
    if not t.strip(): continue
    net = parse(t); H = len(net["units"][:64]); A = np.zeros((2000, H)); a = np.zeros(H); B = np.zeros((H, K)); b = np.array([net.get("type_bias", {}).get(t_, 0.0) for t_ in F]); nz = 0
    for h, u in enumerate(net["units"][:64]):
        a[h] = u.get("bias", 0.0)
        for gn, w in u.get("genes", {}).items():
            if gn in vi: A[vi[gn], h] = w; nz += 1
        for t_, w in u.get("out", {}).items():
            if t_ in F: B[h, F.index(t_)] = w
    p = (np.maximum(Xt @ A + a, 0) @ B + b).argmax(1); s = f1_score(yt, p, average="macro"); res[k] = {"f1": float(s), "units": H, "gene_weights": nz}; print(k, round(s, 3), H, nz, flush=True)
json.dump(res, open("fine_scores.json", "w"), indent=1)
