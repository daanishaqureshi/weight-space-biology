# Features for the zero-shot test: vocabulary = the 2,000 genes most often in cell sentences of TRAIN donors, x = 1 if gene is in the cell's top 200. Aggregates and binary matrices only, public atlas.
import json, sys, numpy as np, pandas as pd, anndata, scipy.sparse as sp
RAW, OUT = sys.argv[1], sys.argv[2]
exec(open("prep_cells.py").read().split("M = {")[0].split("RAW, OUT")[1].split("\n",1)[1])
M = {v: k for k, vs in COARSE.items() for v in vs}; KEYS = list(COARSE)
TEST = ["640C", "A36", "D503"]
ad = anndata.read_h5ad(RAW, backed="r"); obs = ad.obs; c = obs["Manually_curated_celltype"].astype(str).map(M); d = obs["donor_id"].astype(str)
rng = np.random.default_rng(20261105); keep = []
for t in KEYS:
    for test in (True, False):
        idx = np.where(((c == t) & (d.isin(TEST) == test)).values)[0]; keep += rng.choice(idx, min(1500 if not test else 500, len(idx)), replace=False).tolist()
keep = np.sort(np.array(keep)); X = ad.raw.X[keep, :].tocsr()
names = ad.raw.var["feature_name"].astype(str).str.replace(r"_ENSG.*", "", regex=True).values
y = np.array([KEYS.index(c.iloc[k]) for k in keep]); is_test = d.iloc[keep].isin(TEST).values; tissue = obs["tissue"].astype(str).iloc[keep].values; donor = d.iloc[keep].values
rows, cols = [], []; sent = []
for i in range(X.shape[0]):
    s, e = X.indptr[i], X.indptr[i + 1]; col, v = X.indices[s:e], X.data[s:e]; p = rng.permutation(len(v)); col, v = col[p], v[p]; o = np.argsort(-v, kind="stable")[:200]
    rows += [i] * len(o); cols += col[o].tolist(); sent.append(" ".join(names[col[j]] for j in o))
B = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=X.shape)
open(f"{OUT}/coarse_sent.jsonl", "w").write("".join(json.dumps({"s": a, "y": int(b), "test": bool(c)}) + "\n" for a, b, c in zip(sent, y, is_test)))
freq = np.asarray(B[~is_test].sum(0)).ravel(); ok = np.array([not (n.startswith("ENSG") or n.startswith("MT-")) for n in names])
order = np.argsort(-freq * ok)[:2000]; V = names[order].tolist(); B = B[:, order]
sp.save_npz(f"{OUT}/x2.npz", B); assert (B != sp.load_npz(f"{OUT}/x.npz")).nnz == 0, "not the same cells"
print("cells", B.shape, "train", (~is_test).sum(), "test", is_test.sum(), {t: int(((y == i) & is_test).sum()) for i, t in enumerate(KEYS)}, V[:10])
