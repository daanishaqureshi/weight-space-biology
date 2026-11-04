# Cell sentences from the public Dominguez Conde atlas, donors held out from nothing here since C2S's corpus is not ours to split; rows: sentence, coarse type, donor, tissue
import json, sys, numpy as np, pandas as pd, anndata
RAW, OUT = sys.argv[1], sys.argv[2]; PER = int(sys.argv[3]) if len(sys.argv) > 3 else 300
COARSE = {"B": ["Memory B cells", "Naive B cells", "ABCs", "GC_B (I)", "GC_B (II)"], "Plasma": ["Plasma cells", "Plasmablasts"],
 "CD4T": ["Tnaive/CM_CD4", "Tnaive/CM_CD4_activated", "Teffector/EM_CD4", "Tfh", "Tregs", "Trm_Th1/Th17"], "CD8T": ["Tnaive/CM_CD8", "Tem/emra_CD8", "Trm/em_CD8", "Trm_gut_CD8"],
 "NK": ["NK_CD16+", "NK_CD56bright_CD16-"], "Monocyte": ["Classical monocytes", "Nonclassical monocytes"],
 "Macrophage": ["Erythrophagocytic macrophages", "Intermediate macrophages", "Intestinal macrophages", "Alveolar macrophages"], "DC": ["DC1", "DC2", "migDC"]}
M = {v: k for k, vs in COARSE.items() for v in vs}
ad = anndata.read_h5ad(RAW, backed="r"); obs = ad.obs
c = obs["Manually_curated_celltype"].astype(str).map(M); rng = np.random.default_rng(20261104)
keep = []
for t in COARSE:
    idx = np.where((c == t).values)[0]; keep += rng.choice(idx, min(PER, len(idx)), replace=False).tolist()
keep = np.sort(np.array(keep))
X = ad.raw.X[keep, :]; X = X.tocsr() if hasattr(X, "tocsr") else X
names = ad.raw.var["feature_name"].astype(str).str.replace(r"_ENSG.*", "", regex=True).values
print("cells", X.shape, "max", X.data.max(), "integer", float(np.mean(np.mod(X.data[:10000], 1) == 0)), names[:5])
with open(OUT, "w") as f:
    for i, k in enumerate(keep):
        s, e = X.indptr[i], X.indptr[i + 1]; col, v = X.indices[s:e], X.data[s:e]
        p = rng.permutation(len(v)); col, v = col[p], v[p]; o = np.argsort(-v, kind="stable")[:200]
        genes = [names[col[j]] for j in o]
        f.write(json.dumps({"s": " ".join(genes), "n": len(genes), "t": c.iloc[k], "donor": str(obs["donor_id"].iloc[k]), "tissue": str(obs["tissue"].iloc[k])}) + "\n")
