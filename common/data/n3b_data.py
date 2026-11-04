# Same inputs on the same public atlas, two more outputs: sentences for the coarse test cells (for C2S), and a fine-type panel (curated labels with enough cells). Reuses the coarse vocabulary.
import json, sys, numpy as np, scipy.sparse as sp, anndata
RAW, OUT = sys.argv[1], sys.argv[2]
exec(open("prep_cells.py").read().split("M = {")[0].split("RAW, OUT")[1].split("\n",1)[1])
M = {v: k for k, vs in COARSE.items() for v in vs}; KEYS = list(COARSE); TEST = ["640C", "A36", "D503"]
V = json.load(open(f"{OUT}/vocab.json"))["vocab"]
ad = anndata.read_h5ad(RAW, backed="r"); obs = ad.obs; fine = obs["Manually_curated_celltype"].astype(str); d = obs["donor_id"].astype(str); te = d.isin(TEST)
names = ad.raw.var["feature_name"].astype(str).str.replace(r"_ENSG.*", "", regex=True).values; col_of = {g: i for i, g in enumerate(names)}
FINE = [t for t in fine.unique() if ((fine == t) & te).sum() >= 200 and ((fine == t) & ~te).sum() >= 300 and t in M]
print(len(FINE), FINE)
rng = np.random.default_rng(20261106); keep = []
for t in FINE:
    for T_, n in ((True, 200), (False, 300)):
        idx = np.where(((fine == t) & (te == T_)).values)[0]; keep += rng.choice(idx, min(n, len(idx)), replace=False).tolist()
keep = np.sort(np.array(keep)); X = ad.raw.X[keep, :].tocsr(); vi = {g: j for j, g in enumerate(V)}; rows, cols = [], []
y = np.array([FINE.index(fine.iloc[k]) for k in keep]); is_test = te.iloc[keep].values; sent = []
for i in range(X.shape[0]):
    s, e = X.indptr[i], X.indptr[i + 1]; col, v = X.indices[s:e], X.data[s:e]; p = rng.permutation(len(v)); col, v = col[p], v[p]; o = np.argsort(-v, kind="stable")[:200]; gs = [names[col[j]] for j in o]
    for g in gs:
        if g in vi: rows.append(i); cols.append(vi[g])
    sent.append(" ".join(gs))
B = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(X.shape[0], len(V))); sp.save_npz(f"{OUT}/fine_x.npz", B); np.savez(f"{OUT}/fine_meta.npz", y=y, is_test=is_test, types=np.array(FINE), coarse=np.array([KEYS.index(M[t]) for t in FINE]))
with open(f"{OUT}/fine_sent.jsonl", "w") as f:
    for s_, y_, t_ in zip(sent, y, is_test): f.write(json.dumps({"s": s_, "y": int(y_), "test": bool(t_)}) + "\n")
print("fine", B.shape, is_test.sum())
