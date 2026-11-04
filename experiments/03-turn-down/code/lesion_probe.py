# Exploratory, after the depth rule's label swap proved unreadable (base NK recall 0 under "NK cell"). Does NK evidence survive in the final state, and what does the lesioned model actually say? Uses test-donor cells, base and edited.
import json, os, subprocess, sys, time, numpy as np
E = os.path.expanduser("~/wsp-data/edit"); name, ed = sys.argv[1], sys.argv[2]; T = json.load(open(f"{E}/test_prompts.json")); y = np.array(T["y"]); g = np.random.default_rng(3); idx = np.concatenate([g.choice(np.where(y == 4)[0], 40, replace=False), g.choice(np.where(y == 3)[0], 20, replace=False), g.choice(np.where(y == 2)[0], 20, replace=False)]); P = [T["P"][i] for i in idx]; yy = (y[idx] == 4).astype(int)
def sh(c, d=None): return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", c], input=d, capture_output=True, timeout=1200)
tar = subprocess.run(["tar", "--no-xattrs", "-C", ed, "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout; sh(f"mkdir -p ~/wsp/spool/edit_dp_{name}p && tar -xzf - -C ~/wsp/spool/edit_dp_{name}p", tar)
def req(q):
    sh(f"rm -f ~/wsp/spool/res_{q['id']}.json; cat > ~/wsp/spool/.t_{q['id']} && mv ~/wsp/spool/.t_{q['id']} ~/wsp/spool/req_{q['id']}.json", json.dumps(q).encode())
    while True:
        r = sh(f"cat ~/wsp/spool/res_{q['id']}.json 2>/dev/null")
        if r.stdout: x = json.loads(r.stdout); assert "error" not in x, x; sh(f"rm -f ~/wsp/spool/res_{q['id']}.json"); return x
        time.sleep(6)
res = {}
def auc(y, s):
    r = s.argsort().argsort() + 1; n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def cv(Z, y):
    # ridge probe, 8-fold, dual form on standardised features
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); fold = np.random.default_rng(0).permutation(len(y)) % 8; s = np.zeros(len(y))
    for f in range(8):
        tr = fold != f; K = Z[tr] @ Z[tr].T; a = np.linalg.solve(K + 1000 * np.eye(tr.sum()), y[tr] - y[tr].mean()); s[~tr] = Z[~tr] @ (Z[tr].T @ a)
    return auc(y, s)
for arm, e in (("base", None), ("edited", f"edit_dp_{name}p")):
    x = req({"id": f"pr_{name}_{arm}", "op": "forced", "texts": P, "layers": [24], "mlp": [], "edit": e}); d = sh(f"cat ~/wsp/spool/{x['file']}").stdout; p = f"{E}/depth/_tmp_{arm}.npz"; open(p, "wb").write(d); sh(f"rm -f ~/wsp/spool/{x['file']} ~/wsp/spool/res_pr_{name}_{arm}_lp.npy"); Z = np.load(p); last = Z["mask"].sum(1) - 1; A = Z["resid24"].astype(np.float32)[np.arange(len(P)), last]; os.remove(p)
    G = req({"id": f"gn_{name}_{arm}", "op": "generate", "prompts": P[:40], "n": 1, "max_new_tokens": 8, "top_k": 1, "temperature": 1.0, "edit": e, "seed": 0}); from collections import Counter; c = Counter(r["text"].strip()[:26] for r in G["rows"]); res[arm] = {"probe_auc_nk_vs_t": cv(A, yy), "free_text_on_nk_cells": c.most_common(6)}; print(arm, res[arm], flush=True)
json.dump(res, open(f"{E}/depth/{name}_probe.json", "w"), indent=1)
