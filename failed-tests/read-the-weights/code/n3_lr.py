# Reference curve on the same inputs. No LLM. Runs on the cluster CPU, prints aggregates.
import json, numpy as np, scipy.sparse as sp, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
D = sys.argv[1]; X = sp.load_npz(f"{D}/x.npz").tocsr(); m = np.load(f"{D}/meta.npz", allow_pickle=True); y, te = m["y"], m["is_test"]
Xt, yt = X[te], y[te]; Xr, yr = X[~te], y[~te]; g = np.random.default_rng(3); res = {}
for N in (1, 2, 5, 10, 20, 50, 100, 500, 0):
    v = []
    for _ in range(20 if 0 < N < 500 else 3):
        if N: idx = np.concatenate([g.choice(np.where(yr == c)[0], min(N, (yr == c).sum()), replace=False) for c in range(8)])
        else: idx = np.arange(len(yr))
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xr[idx], yr[idx]); v.append(f1_score(yt, lr.predict(Xt), average="macro"))
    res[N or "all"] = (float(np.mean(v)), float(np.std(v))); print(N or "all", res[N or "all"], flush=True)
json.dump(res, open(f"{D}/lr.json", "w"))
