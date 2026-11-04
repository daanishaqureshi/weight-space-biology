#!/usr/bin/env python
"""DEG-clean small C2S. Subcommands: fake, prep, train, rivals, read, plant, verdict.
Preprocessing: anndata + scanpy, SEED = 1234, normalize_total 1e4 on all genes, log1p, wilcoxon."""
import argparse, json, os, sys, time, random
import numpy as np, pandas as pd, scipy.sparse as sp

SEED = 1234
COARSE = {
    "B": ["Memory B cells", "Naive B cells", "ABCs", "GC_B (I)", "GC_B (II)"],
    "Plasma": ["Plasma cells", "Plasmablasts"],
    "CD4T": ["Tnaive/CM_CD4", "Tnaive/CM_CD4_activated", "Teffector/EM_CD4", "Tfh", "Tregs", "Trm_Th1/Th17"],
    "CD8T": ["Tnaive/CM_CD8", "Tem/emra_CD8", "Trm/em_CD8", "Trm_gut_CD8"],
    "NK": ["NK_CD16+", "NK_CD56bright_CD16-"],
    "Monocyte": ["Classical monocytes", "Nonclassical monocytes"],
    "Macrophage": ["Erythrophagocytic macrophages", "Intermediate macrophages", "Intestinal macrophages", "Alveolar macrophages"],
    "DC": ["DC1", "DC2", "migDC"],
}
TYPES = list(COARSE)
SEVEN = ["582C", "621B", "A29", "A31", "A37", "A52", "D496"]
TEST = ["640C", "A36", "D503"]
SPLITS = {"tune": {"train": SEVEN, "val": ["A35", "637C"]},  # sets the epoch count only, test donors not even loaded
          "final": {"train": SEVEN + ["A35", "637C"], "test": TEST}}
SPLIT = {"train": SEVEN, "val": ["A35", "637C"], "test": TEST}  # regime.py and fake worlds list every donor from this
TRAIN_CAP_PER_DONOR_TYPE = 1500
TOP_PER_TYPE_UNION = 1000
N_HVGS = 5000
TOP_D = 10
N_R = 90
LOGFC_MIN = 0.25
MAX_LEN = 2000
SPECIALS = ["<pad>", "<eos>"]
C2S_LR, C2S_EPOCHS, C2S_BS, C2S_ACCUM, C2S_WARM = 1e-5, 5, 4, 32, 0.01  # from a 14M C2S training run's arguments

def set_seed(s):
    random.seed(s); np.random.seed(s)

# ---------- fake world, same file layout as the real one ----------
def cmd_fake(a):
    import anndata
    rng = np.random.default_rng(a.seed)
    donors = sum(SPLIT.values(), [])
    assay = {d: ("10x 3' v3" if d.startswith("D") else "10x 5' v1" if d.startswith("A") else "10x 5' v2") for d in donors}
    n_genes, T = 1500, len(TYPES)
    names = np.array([f"FG{i:04d}" for i in range(n_genes)])
    base = rng.lognormal(-1.5, 1.2, n_genes)
    pick = rng.choice(n_genes, 30 * T + 200, replace=False)
    planted = pick[:30 * T].reshape(T, 30)
    if a.mode in ("exclusive",): base[pick[:30 * T]] = 0.0  # planted genes off outside the owner
    if a.mode == "shared":   # each planted gene as high in a second type: owner is undefined by construction
        base[pick] = 0.1
    if a.mode == "level":  # markers on in most cells of every type, higher in the owner. Matches spleen's 7-donor read (regime.py)
        base[pick] = 1.2
    rows, obs = [], []
    for d in donors:
        off = rng.lognormal(0, 0.25, n_genes)
        for ti, t in enumerate(TYPES):
            n = int(rng.integers(150, 450))
            rate = np.tile(base * off, (n, 1))
            if a.mode == "level": rate[:, planted[ti]] *= a.effect
            else:
                rate[:, planted[ti]] += a.effect
                if a.mode == "shared": rate[:, planted[(ti + 1) % T]] += a.effect
            depth = rng.lognormal(0, 0.3, n)[:, None]
            rows.append(sp.csr_matrix(rng.poisson(rate * depth).astype(np.float32)))
            obs += [dict(donor_id=d, tissue="spleen", assay=assay[d], Manually_curated_celltype=COARSE[t][0]) for _ in range(n)]
    X = sp.vstack(rows).tocsr()
    ad = anndata.AnnData(X=X, obs=pd.DataFrame(obs, index=[f"c{i}" for i in range(X.shape[0])]), var=pd.DataFrame({"feature_name": names}, index=names))
    ad.raw = ad.copy()
    ad.write_h5ad(a.out)
    json.dump({"planted": {t: names[planted[i]].tolist() for i, t in enumerate(TYPES)}}, open(a.out + ".planted.json", "w"))
    print("FAKE world", ad.shape, "effect", a.effect)

# ---------- prep ----------
def load_spleen(path):
    import anndata
    ad = anndata.read_h5ad(path, backed="r")
    keep = (ad.obs["tissue"].astype(str) == "spleen").values
    obs = ad.obs.loc[keep].copy()
    raw = ad.raw.X
    idx = np.where(keep)[0]
    X = raw[idx] if not hasattr(raw, "to_memory") else raw.to_memory()[idx]
    var = ad.raw.var.copy()
    names = var["feature_name"].astype(str).values if "feature_name" in var else var.index.values
    return anndata.AnnData(X=sp.csr_matrix(X, dtype=np.float32), obs=obs[["donor_id", "assay", "Manually_curated_celltype"]].astype(str), var=pd.DataFrame(index=pd.Index(names, name="gene").astype(str)))

def is_junk(g):
    return g.startswith("MT-") or g.startswith("RPS") or g.startswith("RPL") or g.startswith("MRPS") or g.startswith("MRPL")

def sentences(X, gene_ids, rng):
    """X: csr of log-CP10k over the universe. Descending value, zeros dropped, ties broken at random, as C2S does."""
    out, vals = [], []
    for i in range(X.shape[0]):
        s, e = X.indptr[i], X.indptr[i + 1]
        col, v = X.indices[s:e], X.data[s:e]
        p = rng.permutation(len(v))
        col, v = col[p], v[p]
        o = np.argsort(-v, kind="stable")[:MAX_LEN]
        out.append(gene_ids[col[o]].astype(np.int32)); vals.append(v[o].astype(np.float32))
    return out, vals

def save_seqs(path, seqs, vals, y, donors):
    lens = np.array([len(s) for s in seqs])
    np.savez_compressed(path, ids=np.concatenate(seqs) if len(seqs) else np.array([], np.int32), vals=np.concatenate(vals), lens=lens, y=y, donors=donors.astype(str))

def load_seqs(path):
    d = np.load(path, allow_pickle=False)
    cut = np.cumsum(d["lens"])[:-1]
    return np.split(d["ids"], cut), np.split(d["vals"], cut), d["y"], d["donors"]

def cmd_prep(a):
    import anndata, scanpy as sc
    set_seed(SEED); rng = np.random.default_rng(SEED)
    ad = load_spleen(a.h5ad); ad.var_names_make_unique(); ad.obs_names_make_unique()
    print("spleen", ad.shape, "max raw", ad.X.data.max(), "integer", bool(np.all(ad.X.data[:100000] == np.round(ad.X.data[:100000]))))
    fine2coarse = {f: c for c, fs in COARSE.items() for f in fs}
    ad.obs["coarse"] = ad.obs["Manually_curated_celltype"].map(fine2coarse)
    dropped = ad.obs[ad.obs["coarse"].isna()]["Manually_curated_celltype"].value_counts()
    print("dropped fine labels\n", dropped.to_string())
    ad = ad[ad.obs["coarse"].notna()].copy()
    SP = SPLITS[a.split]
    d2s = {d: s for s, ds in SP.items() for d in ds}
    ad.obs["split"] = ad.obs["donor_id"].map(d2s)
    ad = ad[ad.obs["split"].notna()].copy()
    print("split", a.split, {k: v for k, v in SP.items()})
    print(pd.crosstab(ad.obs["coarse"], ad.obs["donor_id"]).to_string())
    print(pd.crosstab(ad.obs["coarse"], ad.obs["split"]).to_string())
    # train cap per donor and type: every train cell feeds the gene lists, the cap only picks which become sentences.
    keep = np.ones(ad.n_obs, bool)
    tr = ad.obs.reset_index(drop=True)
    for (d, c), g in tr[tr["split"] == "train"].groupby(["donor_id", "coarse"]):
        if len(g) > TRAIN_CAP_PER_DONOR_TYPE:
            drop = rng.choice(g.index.values, len(g) - TRAIN_CAP_PER_DONOR_TYPE, replace=False)
            keep[drop] = False
    print("train cap will remove from sentences", (~keep).sum())
    ad.obs["makes_sentence"] = keep
    # QC. Gene filter from train donors only.
    trm = ad.obs["split"].values == "train"
    sc.pp.filter_cells(ad, min_genes=200)
    trm = ad.obs["split"].values == "train"
    n_cells = np.asarray((ad.X[trm] > 0).sum(axis=0)).ravel()
    ad = ad[:, n_cells >= 3].copy()
    print("after QC", ad.shape)
    ad.layers["counts"] = ad.X.copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    print("log max", ad.X.data.max())
    tra = ad[ad.obs["split"] == "train"].copy()
    sc.pp.highly_variable_genes(tra, n_top_genes=N_HVGS, batch_key="assay")
    hvg = set(tra.var_names[tra.var["highly_variable"]])
    sc.tl.rank_genes_groups(tra, groupby="coarse", method="wilcoxon")
    deg = sc.get.rank_genes_groups_df(tra, group=None)
    # per assay check, so a type's list is not one assay's genes
    strata = {}
    for ay in sorted(tra.obs["assay"].unique()):
        sub = tra[tra.obs["assay"] == ay].copy()
        cnt = sub.obs["coarse"].value_counts()
        ok = [t for t in cnt.index if cnt[t] >= 20]
        if len(ok) < 2: continue
        sub = sub[sub.obs["coarse"].isin(ok)].copy()
        sc.tl.rank_genes_groups(sub, groupby="coarse", method="wilcoxon")
        strata[ay] = sc.get.rank_genes_groups_df(sub, group=None)
        print("stratum", ay, "types", ok)
    cnts = {ay: tra[tra.obs["assay"] == ay].obs["coarse"].value_counts().to_dict() for ay in strata}
    removed = {}
    def robust(t, g):
        """Pooled test decides significance. Stratum with 20+ cells of t: direction. With 100+: also adjusted p < 0.05."""
        ok = True
        for ay, df in strata.items():
            r = sidx[ay].get((t, g))
            if r is None: continue
            bad = not (r[0] > 0) or (cnts[ay].get(t, 0) >= 100 and not r[1] < 0.05)
            if bad:
                removed.setdefault((t, ay), []).append(g); ok = False
        return ok
    sidx = {ay: {(x.group, x.names): (x.logfoldchanges, x.pvals_adj) for x in df.itertuples()} for ay, df in strata.items()}
    lists, before = {}, {}
    for t in TYPES:
        df = deg[(deg["group"] == t) & (deg["logfoldchanges"] > LOGFC_MIN) & (deg["pvals_adj"] < 0.05)]
        nojunk = [g for g in df["names"] if not is_junk(g)]
        lists[t] = [g for g in nojunk if robust(t, g)]
        before[t] = dict(pooled=int(len(df)), after_junk=len(nojunk), after_assay=len(lists[t]))
        print(t, before[t], "top", lists[t][:10])
    union = []
    for t in TYPES:
        union += [g for g in lists[t] if g in hvg][:TOP_PER_TYPE_UNION]
    union = sorted(set(union))
    # top 10 per type, unique, alphabetical claim
    used, top = set(), {}
    for t in sorted(TYPES):
        sel = []
        for g in lists[t]:
            if g in hvg and g not in used:
                sel.append(g); used.add(g)
            if len(sel) == TOP_D: break
        top[t] = sel
    D = [g for t in TYPES for g in top[t]]
    owner = {g: t for t, gs in top.items() for g in gs}
    # R: expression-matched genes that are DE for no type
    meanx = pd.Series(np.asarray(tra.X.mean(axis=0)).ravel(), index=tra.var_names)
    frac = pd.Series(np.asarray((tra.X > 0).mean(axis=0)).ravel(), index=tra.var_names)
    sig = deg[(deg["pvals_adj"] < 0.05) & (deg["logfoldchanges"].abs() >= LOGFC_MIN)]["names"].unique()
    # In real spleen every gene at D's expression level is DE at this power, so strictly non-DE genes can't match (strict pool 1,840, mean 0.13 against D's 0.71).
    # So: any gene outside the union, matched first, then the least DE of the 30 closest.
    maxlfc = deg[deg["pvals_adj"] < 0.05].assign(a=lambda z: z["logfoldchanges"].abs()).groupby("names")["a"].max()
    un_ = set(union)
    pool = [g for g in tra.var_names if g not in un_ and g not in used and not is_junk(g) and frac[g] >= 0.01]
    print("R pool", len(pool), "strictly non-DE among them", sum(g not in set(sig) for g in pool))
    left = pd.Series(meanx[pool])
    R = []
    targets = list(rng.permutation(D)) + list(rng.choice(D, N_R - len(D), replace=False))
    for g in targets:  # all 90 matched, on mean and detection
        dist = (left - meanx[g]).abs() / meanx[D].std() + (frac[left.index] - frac[g]).abs() / frac[D].std()
        near = dist.nsmallest(15).index.values
        pick = min(near, key=lambda z: maxlfc.get(z, 0.0)); R.append(pick); left = left.drop(pick)
    # Medians for the gate: a few very high genes (FTL, CD74) have no equal outside the union and set the mean. Means are printed beside them.
    dm, df_ = abs(meanx[D].median() - meanx[R].median()), abs(frac[D].mean() - frac[R].mean())
    print("median expr D", meanx[D].median(), "R", meanx[R].median())
    print("D", len(D), "R", len(R), "mean expr D", meanx[D].mean(), "R", meanx[R].mean(), "frac D", frac[D].mean(), "R", frac[R].mean(), "D vs R gaps", dm, df_)
    rl = np.array([maxlfc.get(g, 0.0) for g in R]); dl = np.array([maxlfc.get(g, 0.0) for g in D])
    print("largest |logFC| across types, significant only: R median %.2f max %.2f, over 0.25: %d of %d. D median %.2f" % (np.median(rl), rl.max(), (rl >= 0.25).sum(), len(R), np.median(dl)), flush=True)
    # Gaps are printed and the run goes on: nothing about the 90 R genes can stop a run.
    junk = [g for g in ad.var_names if is_junk(g)]
    allg = sorted(ad.var_names)
    arms = {"deg": sorted(set(union) | set(D)), "ctrl": sorted(D + R), "all": allg}
    os.makedirs(a.out, exist_ok=True)
    rem = {f"{t}|{ay}": len(v) for (t, ay), v in removed.items()}
    Xb = (tra[:, D].X > 0).tocsc(); yt = tra.obs["coarse"].values; pres = {}
    for j, g in enumerate(D):
        z = np.asarray(Xb[:, j].todense()).ravel(); own_ = z[yt == owner[g]].mean(); oth = max(z[yt == u].mean() for u in TYPES if u != owner[g])
        pres[g] = dict(owner=owner[g], own=float(own_), worst_other=float(oth), gap=float(own_ - oth))
    specific = sorted(D, key=lambda g: -pres[g]["gap"])[:20]
    print("removed by assay check, per type and stratum", rem)
    json.dump(dict(presence=pres, specific=specific, prep_counts=before, removed_by_stratum=rem, top=top, D=D, R=R, owner=owner, junk=junk, types=TYPES, split=SP, coarse=COARSE, n_union=len(union), hvg_n=len(hvg),
                   frac={g: float(frac[g]) for g in D + R}, mean={g: float(meanx[g]) for g in D + R}), open(os.path.join(a.out, "truth.json"), "w"), indent=1)
    deg.to_csv(os.path.join(a.out, "deg_train_donors.csv.gz"), index=False)
    import re, cell2sentence as cs
    from cell2sentence.prompt_formatter import C2SPromptFormatter
    from tokenizers import Tokenizer, models, pre_tokenizers
    print("cells behind the gene lists", tra.n_obs, "train sentences", int((ad.obs["makes_sentence"].values & trm).sum()), flush=True)
    ad = ad[ad.obs["makes_sentence"].values].copy()
    ad.obs["cell_type"] = ad.obs["coarse"].astype(str); ad.obs["organism"] = "Homo sapiens"
    word = re.compile(r"\n|\w+|[^\w\s]")
    for arm, genes in arms.items():
        d = os.path.join(a.out, arm); os.makedirs(d, exist_ok=True)
        sub = ad[:, genes].copy(); sub.obs = sub.obs[["cell_type", "organism", "donor_id", "split"]].copy()
        arrow, _ = cs.CSData.adata_to_arrow(adata=sub, random_state=SEED, sentence_delimiter=" ", label_col_names=["cell_type", "organism"])
        fm = C2SPromptFormatter(task="cell_type_prediction", top_k_genes=len(genes))
        vocab, tid = list(SPECIALS), {}
        def wid(w):
            if w not in tid: tid[w] = len(vocab) + 0; vocab.append(w)
            return tid[w]
        for i, w in enumerate(SPECIALS): tid[w] = i
        for g in genes: wid("g:" + g.upper())
        for t in TYPES: wid(t)
        tmpl = fm.prompts_dict["model_input"]; pre, suf = [], []
        for t_ in tmpl:
            h, tl = t_.split("{cell_sentence}")
            pre.append([wid(w) for w in word.findall(h.format(num_genes=len(genes), organism="Homo sapiens"))]); suf.append([wid(w) for w in word.findall(tl)])
        dot = wid(".")
        json.dump(dict(pre=pre, suf=suf, dot=dot), open(os.path.join(d, "prompt.json"), "w"))
        import random as _r; _r.seed(42)  # the formatter's own seed; its choice of template per cell is kept
        pick = np.array([_r.randrange(len(tmpl)) for _ in range(arrow.num_rows)])
        tok = Tokenizer(models.WordLevel(tid, unk_token="<pad>")); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit(); tok.save(os.path.join(d, "tokenizer.json"))
        json.dump(vocab, open(os.path.join(d, "vocab.json"), "w"))
        sents = arrow["cell_sentence"]
        Xsub = sub.X.tocsr(); gi = {g.upper(): j for j, g in enumerate(sub.var_names)}
        for sp_ in SP:
            m = ad.obs["split"].values == sp_; ix = np.where(m)[0]
            seqs, vals = [], []
            for i in ix:
                gs = sents[int(i)].split(" ") if sents[int(i)] else []
                seqs.append(np.array([tid["g:" + g] for g in gs], np.int32))
                row = Xsub[int(i)]; lut = dict(zip(row.indices.tolist(), row.data.tolist()))
                vals.append(np.array([lut[gi[g]] for g in gs], np.float32))
            y = np.array([TYPES.index(t) for t in ad.obs["coarse"].values[m]])
            save_seqs(os.path.join(d, sp_ + ".npz"), seqs, vals, y, ad.obs["donor_id"].values[m])
            np.save(os.path.join(d, sp_ + "_tmpl.npy"), pick[m])
            L = np.array([len(q) for q in seqs]); q_ = np.percentile(L, [5, 25, 50, 75, 95]).tolist()
            print(arm, sp_, "cells", len(L), "len q05 q25 q50 q75 q95", q_, "max", int(L.max()), "over block", int((L + 80 > 8192).sum()), "empty", int((L == 0).sum()), flush=True)
    arms = {k: list(v) for k, v in arms.items()}
    print("PREP DONE vocab sizes", {k: len(json.load(open(os.path.join(a.out, k, "vocab.json")))) for k in arms})

# ---------- model ----------
def vocab_info(data, arm):
    vocab = json.load(open(os.path.join(data, arm, "vocab.json")))
    tid = {w: i for i, w in enumerate(vocab)}
    types = [tid[t] for t in TYPES]
    P = json.load(open(os.path.join(data, arm, "prompt.json")))
    tid["__pre"], tid["__suf"], tid["__dot"] = P["pre"], P["suf"], P["dot"]
    return vocab, tid, types

def build_model(vs, cfg):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    c = dict(hidden_size=128, intermediate_size=512, num_hidden_layers=6, num_attention_heads=4) if cfg == "14m" else dict(hidden_size=256, intermediate_size=1024, num_hidden_layers=6, num_attention_heads=8)
    conf = GPTNeoXConfig(vocab_size=vs, max_position_embeddings=8192, hidden_act="gelu", hidden_dropout=0.0, attention_dropout=0.0, attention_bias=True,
                         initializer_range=0.02, layer_norm_eps=1e-5, rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False, bos_token_id=1, eos_token_id=1, pad_token_id=0, attn_implementation="eager", **c)
    conf._attn_implementation = "eager"
    return GPTNeoXForCausalLM(conf)

def full_ids(gene_ids, tid, k=0):
    return np.concatenate([tid["__pre"][k], gene_ids, tid["__suf"][k]]).astype(np.int64)

def batches(seqs, order, bs, tid):
    """Reads: every cell under C2S's first template. Left padded as in C2S's collator. Model predicts the next token at the last position."""
    import torch
    i = 0
    while i < len(order):
        # Memory goes as cells x length squared under eager attention, so a long batch shrinks. No effect on any score, checked by the invariance read.
        n = 1
        while n < bs and i + n < len(order) and (n + 1) * (max(len(seqs[j]) for j in order[i:i + n + 1]) + 90) ** 2 <= 2e8: n += 1
        ix = order[i:i + n]; i += n
        q = [full_ids(seqs[j], tid)[:8192] for j in ix]; L = max(map(len, q))
        x = np.zeros((len(ix), L), np.int64); m = np.zeros((len(ix), L), np.int64)
        for k, w in enumerate(q):
            x[k, L - len(w):] = w; m[k, L - len(w):] = 1
        yield ix, torch.from_numpy(x), torch.from_numpy(m), torch.full((len(ix),), L - 1)

def last_hidden(model, x, m, last, attn=False):
    import torch
    out = model.gpt_neox(input_ids=x, attention_mask=m, output_attentions=attn)
    h = out.last_hidden_state[torch.arange(x.shape[0], device=x.device), last]
    return (h, out.attentions) if attn else h

def predict_logits(model, seqs, tid, types, dev, bs=64):
    import torch
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), len(types)), np.float32)
    model.eval()
    with torch.no_grad():
        for ix, x, m, last in batches(seqs, order, bs, tid):
            h = last_hidden(model, x.to(dev), m.to(dev), last.to(dev))
            out[ix] = model.embed_out(h)[:, types].float().cpu().numpy()
    return out

def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro", labels=sorted(set(y.tolist()))))

def donor_scores(y, p, donors):
    """Mean over test donors of macro F1 across types with at least 20 cells in that donor."""
    r = {}
    for d in sorted(set(donors.tolist())):
        m = donors == d
        ok = [t for t in range(len(TYPES)) if (y[m] == t).sum() >= 20]
        mm = m & np.isin(y, ok)
        from sklearn.metrics import f1_score
        r[d] = float(f1_score(y[mm], p[mm], average="macro", labels=ok))
    return r, float(np.mean(list(r.values())))

def cmd_train(a):
    """C2S's training: --loss answer is tokenize_loss_on_response, --loss all is tokenize_all. Left pad, AdamW lr 1e-5, cosine with 1% warmup, no weight decay, batch 4 x accumulation 32, clip 1, bf16."""
    import torch
    from safetensors.torch import save_file
    torch.manual_seed(a.seed); set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab, tid, types = vocab_info(a.data, a.arm)
    seqs, _, y, _ = load_seqs(os.path.join(a.data, a.arm, "train.npz")); tm = np.load(os.path.join(a.data, a.arm, "train_tmpl.npy"))
    has_val = os.path.exists(os.path.join(a.data, a.arm, "val.npz"))
    if has_val: vs, _, vy, _ = load_seqs(os.path.join(a.data, a.arm, "val.npz"))
    ylab = np.random.default_rng(a.seed + 999).permutation(y) if a.labels == "shuffled" else y
    name = f"{a.arm}_{a.labels}_{a.cfg}_s{a.seed}"; out = os.path.join(a.runs, name); os.makedirs(out, exist_ok=True)
    model = build_model(len(vocab), a.cfg).to(dev); np_ = sum(p.numel() for p in model.parameters())
    print(name, "dev", dev, "params", np_, "vocab", len(vocab), flush=True)
    sf = lambda f: save_file({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, os.path.join(out, f))
    if not os.path.exists(os.path.join(out, "init.safetensors")): sf("init.safetensors")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    up_per_ep = int(np.ceil(len(seqs) / (C2S_BS * C2S_ACCUM))); total = C2S_EPOCHS * up_per_ep; warm = int(np.ceil(C2S_WARM * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: (s_ + 1) / warm if s_ < warm else 0.5 * (1 + np.cos(np.pi * (s_ - warm) / max(1, total - warm))))
    start, best, hist = 0, -1, []; ck = os.path.join(out, "last.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False); model.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); sched.load_state_dict(c["sc"]); start, best, hist = c["e"], c["b"], c["h"]; print("resumed at", start, flush=True)
    t0 = time.time(); last_ep = a.stop_at or C2S_EPOCHS
    for ep in range(start, last_ep):
        model.train(); o = np.random.default_rng(a.seed + 1 + ep).permutation(len(seqs)); tot, n = 0.0, 0; opt.zero_grad()
        for st in range(0, len(o), C2S_BS):
            ix = o[st:st + C2S_BS]
            q = [np.concatenate([tid["__pre"][tm[j]], seqs[j], tid["__suf"][tm[j]], [types[ylab[j]], tid["__dot"], tid["<eos>"]]]).astype(np.int64)[:8192] for j in ix]
            # A batch with a sentence over 4,000 tokens runs one cell at a time, so it fits. Each cell has 3 answer tokens, so the mean loss is unchanged.
            parts = [q] if max(map(len, q)) <= 4000 else [[w] for w in q]
            for part in parts:
                L = max(map(len, part)); x = np.zeros((len(part), L), np.int64); m_ = np.zeros((len(part), L), np.int64)
                for k, w in enumerate(part): x[k, L - len(w):] = w; m_[k, L - len(w):] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    if a.loss == "answer":  # only the answer's logits are computed: the same loss as labels on the last 3 tokens
                        h = model.gpt_neox(input_ids=torch.from_numpy(x).to(dev), attention_mask=torch.from_numpy(m_).to(dev)).last_hidden_state[:, L - 4:L - 1]
                        loss = torch.nn.functional.cross_entropy(model.embed_out(h).reshape(-1, len(vocab)).float(), torch.from_numpy(x[:, L - 3:]).reshape(-1).to(dev))
                    else:
                        lab = x.copy(); lab[m_ == 0] = -100
                        loss = model(input_ids=torch.from_numpy(x).to(dev), attention_mask=torch.from_numpy(m_).to(dev), labels=torch.from_numpy(lab).to(dev)).loss
                (loss * (len(part) / len(q)) / C2S_ACCUM).backward(); tot += loss.item() * (len(part) / len(q))
            n += 1
            if n % C2S_ACCUM == 0 or st + C2S_BS >= len(o):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        vf = macro_f1(vy, predict_logits(model, vs, tid, types, dev, 16).argmax(1)) if has_val else float("nan")
        rec = dict(epoch=ep + 1, loss=tot / max(n, 1), val_macro_f1=vf, sec=time.time() - t0, peak_gb=(torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0)); hist.append(rec); print(json.dumps(rec), flush=True)
        if has_val and vf > best: best = vf; sf("best.safetensors")
        torch.save(dict(m=model.state_dict(), o=opt.state_dict(), sc=sched.state_dict(), e=ep + 1, b=best, h=hist), ck)
    if not has_val: sf("best.safetensors")
    be = max(hist, key=lambda r: r["val_macro_f1"])["epoch"] if has_val else None
    json.dump(dict(name=name, params=np_, best_val=best, best_epoch=be, hist=hist, sec=time.time() - t0), open(os.path.join(out, "train.json"), "w"), indent=1)
    print("TRAIN DONE", name, "best val", best, "best epoch", be, "sec", time.time() - t0, flush=True)

def load_model(data, runs, arm, name, which, cfg, dev):
    import torch
    from safetensors.torch import load_file
    vocab, tid, types = vocab_info(data, arm)
    m = build_model(len(vocab), cfg)
    m.load_state_dict(load_file(os.path.join(runs, name, which + ".safetensors")))
    return m.to(dev).eval(), vocab, tid, types

# ---------- readouts as a common interface ----------
class TorchHead:
    def __init__(s, model, tid, types, dev, bs=64): s.m, s.tid, s.types, s.dev, s.bs = model, tid, types, dev, bs
    def logits(s, seqs): return predict_logits(s.m, seqs, s.tid, s.types, s.dev, s.bs)

class TorchProbe:
    """Logistic probe on the hidden state at <type>. Trained on training donors. For the untrained twin, and for the same read on trained."""
    def __init__(s, model, tid, types, dev, trseqs, try_, bs=64, C=1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        s.m, s.tid, s.dev, s.bs = model, tid, dev, bs
        s.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(s.h(trseqs), try_)
        s.conv = bool(s.clf[-1].n_iter_.max() < 2000)
    def h(s, seqs):
        import torch
        out = None; order = np.argsort([len(q) for q in seqs])
        with torch.no_grad():
            for ix, x, m, last in batches(seqs, order, s.bs, s.tid):
                hh = last_hidden(s.m, x.to(s.dev), m.to(s.dev), last.to(s.dev)).float().cpu().numpy()
                if out is None: out = np.zeros((len(seqs), hh.shape[1]), np.float32)
                out[ix] = hh
        return out
    def logits(s, seqs):
        z = s.clf.decision_function(s.h(seqs))
        full = np.full((len(seqs), len(TYPES)), -1e3, np.float32); full[:, s.clf.classes_] = z
        return full

def featurize(seqs, vs, kind, vals=None):
    rows, cols, dat = [], [], []
    for i, q in enumerate(seqs):
        rows += [i] * len(q); cols += q.tolist()
        if kind == "presence": dat += [1.0] * len(q)
        elif kind == "rank": dat += (1.0 / (1 + np.arange(len(q)))).tolist()
        else: dat += vals[i].tolist()
    return sp.csr_matrix((dat, (rows, cols)), shape=(len(seqs), vs), dtype=np.float32)

class Rival:
    def __init__(s, kind, vs, clf): s.kind, s.vs, s.clf = kind, vs, clf
    def logits(s, seqs):
        X = featurize(seqs, s.vs, "presence" if s.kind == "nb" else s.kind)
        z = s.clf.predict_log_proba(X) if s.kind == "nb" else s.clf.decision_function(X)
        full = np.full((len(seqs), len(TYPES)), -1e3, np.float32); full[:, s.clf.classes_] = z
        return full

CGRID = [0.01, 0.1, 1.0, 10.0]
def fit_rivals(data, arm, Cs=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB
    vocab, tid, types = vocab_info(data, arm)
    seqs, vals, y, _ = load_seqs(os.path.join(data, arm, "train.npz"))
    r = {}
    t0 = time.time(); r["nb_count"] = Rival("nb", len(vocab), BernoulliNB(alpha=1.0).fit(featurize(seqs, len(vocab), "presence"), y)); print("nb", time.time() - t0, flush=True)
    Cs = Cs or {"presence": 1.0, "rank": 1.0, "value": 1.0}
    conv = {}
    for k in ["presence", "rank"]:
        t0 = time.time(); clf = LogisticRegression(C=Cs[k], max_iter=3000).fit(featurize(seqs, len(vocab), k), y); r["lr_" + k] = Rival(k, len(vocab), clf); conv[k] = bool(clf.n_iter_.max() < 3000); print(k, "C", Cs[k], "conv", conv[k], time.time() - t0, flush=True)
    t0 = time.time(); r["_lr_value"] = LogisticRegression(C=Cs["value"], max_iter=3000).fit(featurize(seqs, len(vocab), "value", vals), y); conv["value"] = bool(r["_lr_value"].n_iter_.max() < 3000); print("value C", Cs["value"], conv["value"], time.time() - t0, flush=True)
    r["_conv"] = conv
    return r, vocab, tid, types

def cmd_tunec(a):
    """Tune pass only. Rivals' and the probe's C chosen on the stopping donors, carried to the final models like the epoch count."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    vocab, tid, types = vocab_info(a.data, a.arm); vs_ = len(vocab)
    seqs, vals, y, _ = load_seqs(os.path.join(a.data, a.arm, "train.npz")); vseqs, vvals, vy, _ = load_seqs(os.path.join(a.data, a.arm, "val.npz"))
    out = {}
    for k in (["presence", "rank", "value"] if not a.runs else []):
        X, Xv = featurize(seqs, vs_, k, vals), featurize(vseqs, vs_, k, vvals); sc_ = {}
        for C in CGRID:
            clf = LogisticRegression(C=C, max_iter=3000).fit(X, y); sc_[C] = float(f1_score(vy, clf.predict(Xv), average="macro"))
        out[k] = max(sc_, key=sc_.get); print(k, sc_, "picked", out[k], flush=True)
    if a.runs:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for lab, which in [("twin", "init"), ("trained", "best")]:
            m, *_ = load_model(a.data, a.runs, a.arm, f"{a.arm}_trained_{a.cfg}_s{a.seed}", which, a.cfg, dev)
            P = object.__new__(TorchProbe); P.m, P.tid, P.dev, P.bs = m, tid, dev, 64; H, Hv = P.h(seqs), P.h(vseqs)
            from sklearn.pipeline import make_pipeline
            sc_ = {C: float(f1_score(vy, make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(H, y).predict(Hv), average="macro")) for C in CGRID}
            out["probe_" + lab] = max(sc_, key=sc_.get); print("probe", lab, sc_, "picked", out["probe_" + lab], flush=True)
    os.makedirs(a.res, exist_ok=True); json.dump(out, open(os.path.join(a.res, ("Cp_" if a.runs else "C_") + a.arm + ".json"), "w"), indent=1)
    print("TUNEC DONE", out, flush=True)

# ---------- behaviour reads ----------
def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))

def boot_auc(pos, neg, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); pos, neg = np.array(pos), np.array(neg); v = []
    for _ in range(n):
        v.append(auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def margin(lg, y):
    t = lg[np.arange(len(y)), y]; o = lg.copy(); o[np.arange(len(y)), y] = -np.inf
    return t - o.max(1)

def gene_ablation(reader, seqs, y, genes, owner_of, max_cells_per_type=150, seed=SEED):
    """Delete one gene at a time from held-out cells. Score: mean |change in margin| over cells holding the gene.
    Owner matrix: mean drop of logit t over cells of type t that hold the gene."""
    rng = np.random.default_rng(seed); sel = []
    for t in range(len(TYPES)):
        ix = np.where(y == t)[0]
        sel += rng.choice(ix, min(len(ix), max_cells_per_type), replace=False).tolist()
    base = reader.logits([seqs[i] for i in sel]); mb = margin(base, y[sel])
    gs = set(genes); edits, meta = [], []
    for k, i in enumerate(sel):
        q = seqs[i]
        for g in q[np.isin(q, list(gs))]:
            edits.append(q[q != g]); meta.append((k, int(g)))
    if not edits: return {}, {}
    lg = reader.logits(edits)
    me = margin(lg, np.array([y[sel[k]] for k, _ in meta]))
    imp, mat = {}, {}
    for j, (k, g) in enumerate(meta):
        imp.setdefault(g, []).append(abs(mb[k] - me[j]))
        t = int(y[sel[k]]); mat.setdefault(g, {}).setdefault(t, []).append(float(base[k, t] - lg[j, t]))
    imp = {g: float(np.mean(v)) for g, v in imp.items()}
    own = {}
    for g, d in mat.items():
        d = {t: np.mean(v) for t, v in d.items() if len(v) >= 5}
        if d: own[g] = int(max(d, key=d.get))
    return imp, own

def gene_truth_ids(truth, tid):
    k = lambda g: "g:" + g.upper()
    D = [tid[k(g)] for g in truth["D"] if k(g) in tid]; R = [tid[k(g)] for g in truth["R"] if k(g) in tid]
    owner = {tid[k(g)]: TYPES.index(t) for g, t in truth["owner"].items() if k(g) in tid}
    return D, R, owner

SPEC = set(); FULL = [False]
def read_all(reader, seqs, y, dn, D, R, owner, junk_ids=None, abl_cells=150, rel=None):
    res = {}
    lg = reader.logits(seqs); p = lg.argmax(1)
    res["per_donor"], res["macro_f1"] = donor_scores(y, p, dn); res["acc"] = float((p == y).mean())
    # order shuffled inside the sentence
    rng = np.random.default_rng(SEED)
    sh = [rng.permutation(q) for q in seqs]
    res["shuf_per_donor"], res["shuf_macro_f1"] = donor_scores(y, reader.logits(sh).argmax(1), dn)
    # group ablation, expression-matched R
    for name, S in [("noD", D), ("noR", R)] + ([("noJunk", junk_ids)] if junk_ids else []):
        q = [s[~np.isin(s, S)] for s in seqs]
        res[name + "_per_donor"], res[name + "_macro_f1"] = donor_scores(y, reader.logits(q).argmax(1), dn)
    res["F3_gap"] = (res["noR_macro_f1"] - res["noD_macro_f1"]) if R else None
    if not FULL[0]:  # only ctrl needs the per-gene reads
        return res
    imp, own = gene_ablation(reader, seqs, y, D + R, owner, abl_cells)
    dd, rr = [imp[g] for g in D if g in imp], [imp[g] for g in R if g in imp]
    res["n_D"], res["n_R"] = len(dd), len(rr)
    if R and dd and rr:
        res["F1_auroc"] = auroc(dd, rr); res["F1_ci"] = boot_auc(dd, rr)
    if not R:
        return res
    res["F2_deletion_owner_old"] = float(np.mean([own.get(g, -1) == owner[g] for g in D]))  # review finding 1: reported, decides nothing
    res["F2_owner"], hits = insertion_owner(reader, seqs, y, D, owner, rel)
    if SPEC:  # descriptive only, decided by nothing: the most type-specific D genes
        sp_ids = [g for g in D if g in SPEC]
        res["specific"] = dict(F2=float(np.mean([hits[g] for g in sp_ids])), n=len(sp_ids))
        dd_ = [imp[g] for g in sp_ids if g in imp]
        if R and dd_ and rr: res["specific"]["F1"] = auroc(dd_, rr)
    res.update(single_gene_probe(reader, D, R, owner))
    res["imp_D"] = {str(g): imp[g] for g in D if g in imp}
    res["imp_R"] = {str(g): imp[g] for g in R if g in imp}
    return res

def single_gene_probe(reader, D, R, owner):
    lg = reader.logits([np.array([g], np.int32) for g in D + R])
    lg = np.where(lg < -900, np.nan, lg); lg = np.nan_to_num(lg - np.nanmean(lg, 0, keepdims=True))
    sp_ = lg.std(1)
    res = dict(S1_owner=float(np.mean([lg[i].argmax() == owner[g] for i, g in enumerate(D)])))
    if R: res["S1_auroc"] = auroc(sp_[:len(D)], sp_[len(D):])
    return res

def rel_rank(trseqs, genes):
    """Median relative position when held, from train donors. Sets where an inserted gene goes."""
    pos = {g: [] for g in genes}; gs = set(genes)
    for q in trseqs[:8000]:
        n = max(len(q) - 1, 1)
        for i, g in enumerate(q):
            if int(g) in gs: pos[int(g)].append(i / n)
    return {g: (float(np.median(v)) if v else 0.5) for g, v in pos.items()}

def insertion_owner(reader, seqs, y, D, owner, rel, n_cells=100, seed=SEED):
    """F2 (review finding 1). Same balanced cells for every gene. Each cell without the gene against with it at its usual rank.
    Mean change in within-cell centred logits, per type; the largest names the owner. Needs no holding cells, so no type is excluded by construction."""
    rng = np.random.default_rng(seed); sel = []
    for t in range(len(TYPES)):
        ix = np.where(y == t)[0]; sel += rng.choice(ix, min(len(ix), n_cells // len(TYPES) + 1), replace=False).tolist()
    wo, wi, gi = [], [], []
    for g in D:
        for c in sel:
            q = seqs[c][seqs[c] != g]; p = int(round(rel[g] * len(q)))
            wo.append(q); wi.append(np.insert(q, p, g)); gi.append(g)
    a_, b_ = reader.logits(wo), reader.logits(wi)
    a_ = np.where(a_ < -900, np.nan, a_); b_ = np.where(b_ < -900, np.nan, b_)
    d = (b_ - np.nanmean(b_, 1, keepdims=True)) - (a_ - np.nanmean(a_, 1, keepdims=True))
    gi = np.array(gi); hit = {}
    for g in D:
        hit[g] = int(np.nanargmax(np.nanmean(d[gi == g], 0))) == owner[g]
    return float(np.mean(list(hit.values()))), hit

def attention_read(model, tid, types, dev, seqs, y, D, R, owner, max_cells=800, seed=SEED):
    """Mean attention from <type> to each gene, last layer, heads averaged. Forward read, not weights-only."""
    import torch
    rng = np.random.default_rng(seed); sel = rng.permutation(len(seqs))[:max_cells]
    score, bytype = {}, {}
    order = np.array(sel)[np.argsort([len(seqs[i]) for i in sel])]
    with torch.no_grad():
        for ix, x, m, last in batches(seqs, order, 32, tid):
            _, att = last_hidden(model, x.to(dev), m.to(dev), last.to(dev), attn=True)
            A = att[-1].mean(1)
            for k, c in enumerate(ix):
                row = A[k, last[k].item()].cpu().numpy(); q = seqs[c]; off = x.shape[1] - len(tid["__suf"][0]) - len(q)
                for pos, g in enumerate(q):
                    score.setdefault(int(g), []).append(float(row[off + pos]))
                    bytype.setdefault(int(g), {}).setdefault(int(y[c]), []).append(float(row[off + pos]))
    m_ = {g: float(np.mean(v)) for g, v in score.items()}
    dd, rr = [m_[g] for g in D if g in m_], [m_[g] for g in (R or []) if g in m_]
    ow = []
    for g in D:
        d = {t: np.mean(v) for t, v in bytype.get(g, {}).items() if len(v) >= 5}
        ow.append(int(max(d, key=d.get)) == owner[g] if d else False)
    return dict(A1_auroc=auroc(dd, rr) if dd and rr else None, A1_owner=float(np.mean(ow)))

# ---------- weights-only readers ----------
def weight_read(E, H, E0, types, D, R, owner, seed=SEED):
    """No forward pass, no cell. E input embedding rows, H output rows, E0 the same seed's init."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score as ari
    r = {}
    n = np.linalg.norm(E, axis=1); dn = np.linalg.norm(E - E0, axis=1)
    if R: r["W1_norm_auroc"] = auroc(n[D], n[R]); r["W1_delta_auroc"] = auroc(dn[D], dn[R])
    lab = np.array([owner[g] for g in D])
    def clus(M):
        X = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        return float(ari(lab, KMeans(len(TYPES), n_init=100, random_state=0).fit_predict(X)))
    r["W2_ari"] = clus(E[D]); r["W2_delta_ari"] = clus((E - E0)[D])
    Ec = E - E[D + R].mean(0); Hc = H[types] - H[types].mean(0)
    S = Ec[D] @ Hc.T
    r["W3_direct_owner"] = float((S.argmax(1) == lab).mean())
    if R:
        sall = (Ec[D + R] @ Hc.T).std(1)
        r["W3_direct_auroc"] = auroc(sall[:len(D)], sall[len(D):])
    return r

def weights_of(model):
    return model.gpt_neox.embed_in.weight.detach().cpu().numpy().astype(np.float64), model.embed_out.weight.detach().cpu().numpy().astype(np.float64)

def init_weights(runs, name):
    from safetensors.torch import load_file
    s = load_file(os.path.join(runs, name, "init.safetensors"))
    return s["gpt_neox.embed_in.weight"].numpy().astype(np.float64), s["embed_out.weight"].numpy().astype(np.float64)

# ---------- commands ----------
def cmd_rivals(a):
    FULL[0] = a.arm == "ctrl"
    Cs = json.load(open(a.cfile)) if a.cfile else None
    r, vocab, tid, types = fit_rivals(a.data, a.arm, Cs)
    truth = json.load(open(os.path.join(a.data, "truth.json"))); D, R, owner = gene_truth_ids(truth, tid); SPEC.update(tid["g:" + g.upper()] for g in truth["specific"] if "g:" + g.upper() in tid)
    seqs, vals, y, dn = load_seqs(os.path.join(a.data, a.arm, "test.npz"))
    trs_, _, _, _ = load_seqs(os.path.join(a.data, a.arm, "train.npz")); rel = rel_rank(trs_, D)
    junk = [tid["g:" + g.upper()] for g in truth["junk"] if "g:" + g.upper() in tid] if a.arm == "all" else None
    out = {}
    for k in ["nb_count", "lr_presence", "lr_rank"]:
        t0 = time.time(); out[k] = read_all(r[k], seqs, y, dn, D, R, owner, junk, a.abl_cells, rel); print(k, out[k]["macro_f1"], out[k].get("F1_auroc"), time.time() - t0, flush=True)
    out["converged"] = r["_conv"]; clf = r["_lr_value"]; z = clf.decision_function(featurize(seqs, len(vocab), "value", vals))
    pd_, f = donor_scores(y, clf.classes_[z.argmax(1)], dn); out["lr_value"] = dict(per_donor=pd_, macro_f1=f)
    tr, _, ytr, _ = load_seqs(os.path.join(a.data, a.arm, "train.npz"))
    maj = np.bincount(ytr, minlength=len(TYPES)).argmax(); pd_, f = donor_scores(y, np.full(len(y), maj), dn); out["majority"] = dict(per_donor=pd_, macro_f1=f, cls=TYPES[maj])
    if a.arm == "ctrl":
        # first listed marker's owner, a counting rule: name the type of the first D gene in the sentence
        p = []
        for q in seqs:
            own = [owner[g] for g in q if g in owner]
            p.append(own[0] if own else maj)
        pd_, f = donor_scores(y, np.array(p), dn); out["first_marker_rule"] = dict(per_donor=pd_, macro_f1=f)
    os.makedirs(os.path.join(a.res), exist_ok=True)
    json.dump(out, open(os.path.join(a.res, f"rivals_{a.arm}.json"), "w"), indent=1)
    print("RIVALS DONE", a.arm, flush=True)

def invariance_check(model, tid, types, dev, seqs):
    """Padded batch against alone, real weights, CPU. Stop if a sequence's logits depend on its batch."""
    import torch
    m = model.to("cpu"); q = sorted(seqs[:64], key=len)
    lo = q[:8] + q[-8:]
    a_ = predict_logits(m, lo, tid, types, "cpu", 16)
    b_ = np.vstack([predict_logits(m, [s], tid, types, "cpu", 1) for s in lo])
    d = float(np.abs(a_ - b_).max()); model.to(dev)
    return d

def cmd_read(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    FULL[0] = a.arm == "ctrl"
    vocab, tid, types = vocab_info(a.data, a.arm)
    truth = json.load(open(os.path.join(a.data, "truth.json"))); D, R, owner = gene_truth_ids(truth, tid); SPEC.update(tid["g:" + g.upper()] for g in truth["specific"] if "g:" + g.upper() in tid)
    seqs, vals, y, dn = load_seqs(os.path.join(a.data, a.arm, "test.npz"))
    trs, _, try_, _ = load_seqs(os.path.join(a.data, a.arm, "train.npz"))
    trs2, try2 = trs, try_  # the probe sees the same cells the model did (review finding 4)
    rel = rel_rank(trs, D); Cs = json.load(open(a.cfile)) if a.cfile else {}
    junk = [tid["g:" + g.upper()] for g in truth["junk"] if "g:" + g.upper() in tid] if a.arm == "all" else None
    name = f"{a.arm}_{a.labels}_{a.cfg}_s{a.seed}"
    out = dict(name=name)
    m, *_ = load_model(a.data, a.runs, a.arm, name, "best", a.cfg, dev)
    d = invariance_check(m, tid, types, dev, seqs); out["batch_invariance_max"] = d; print("invariance", d, flush=True)
    assert d < 1e-3, "logits depend on the batch"
    E, H = weights_of(m); E0, H0 = init_weights(a.runs, name)
    out["W"] = weight_read(E, H, E0, types, D, R, owner) if FULL[0] else {}
    out["head"] = read_all(TorchHead(m, tid, types, dev), seqs, y, dn, D, R, owner, junk, a.abl_cells, rel)
    out["S"] = {k: out["head"][k] for k in ("S1_owner", "S1_auroc") if k in out["head"]}
    out["A"] = attention_read(m, tid, types, dev, seqs, y, D, R, owner) if FULL[0] else {}
    print(name, "macroF1", out["head"]["macro_f1"], "shuf", out["head"]["shuf_macro_f1"], "F1", out["head"].get("F1_auroc"), "F3", out["head"]["F3_gap"], flush=True)
    if a.labels == "trained":
        Pt = TorchProbe(m, tid, types, dev, trs2, try2, C=Cs.get("probe_trained", 1.0)); out["probe_trained"] = read_all(Pt, seqs, y, dn, D, R, owner, junk, a.abl_cells, rel); out["probe_trained"]["converged"] = Pt.conv
        # the untrained twin: same seed's init, same probe, same reads
        tw, *_ = load_model(a.data, a.runs, a.arm, name, "init", a.cfg, dev)
        Et, Ht = weights_of(tw)
        out["twin_W"] = weight_read(Et, Ht, np.zeros_like(Et), types, D, R, owner) if FULL[0] else {}
        out["twin_head"] = read_all(TorchHead(tw, tid, types, dev), seqs, y, dn, D, R, owner, junk, a.abl_cells, rel)  # Amendment 1: no fit at read time
        Pw = TorchProbe(tw, tid, types, dev, trs2, try2, C=Cs.get("probe_twin", 1.0)); out["twin_probe"] = read_all(Pw, seqs, y, dn, D, R, owner, junk, a.abl_cells, rel); out["twin_probe"]["converged"] = Pw.conv
        out["twin_S"] = {k: out["twin_head"][k] for k in ("S1_owner", "S1_auroc") if k in out["twin_head"]}
        out["twin_A"] = attention_read(tw, tid, types, dev, seqs, y, D, R, owner) if FULL[0] else {}
        print("twin macroF1", out["twin_probe"]["macro_f1"], "F1", out["twin_probe"].get("F1_auroc"), flush=True)
    os.makedirs(a.res, exist_ok=True)
    json.dump(out, open(os.path.join(a.res, f"read_{name}.json"), "w"), indent=1)
    print("READ DONE", name, flush=True)

def cmd_plant(a):
    """Write a known effect into the weights of the shuffled-label model. Do the weight readers see it?"""
    import torch
    name = f"{a.arm}_shuffled_{a.cfg}_s{a.seed}"
    vocab, tid, types = vocab_info(a.data, a.arm)
    truth = json.load(open(os.path.join(a.data, "truth.json"))); D, R, owner = gene_truth_ids(truth, tid)
    m, *_ = load_model(a.data, a.runs, a.arm, name, "best", a.cfg, "cpu")
    E, H = weights_of(m); E0, H0 = init_weights(a.runs, name)
    s = float(np.median(np.linalg.norm(E - E0, axis=1)[D + R]))
    rng = np.random.default_rng(SEED + 5)
    U, _ = np.linalg.qr(rng.normal(size=(E.shape[1], len(TYPES))))
    res = {"s_median_delta": s, "alpha": {}}
    for al in [0.0, 0.25, 0.5, 1.0, 2.0]:
        Ep, Hp = E.copy(), H.copy()
        for g in D: Ep[g] += al * s * U[:, owner[g]]
        for i, t in enumerate(types): Hp[t] += al * s * U[:, i]
        res["alpha"][str(al)] = weight_read(Ep, Hp, E0, types, D, R, owner)
        print(al, res["alpha"][str(al)], flush=True)
    # label permutation null for ARI on the real truth's labels
    os.makedirs(a.res, exist_ok=True)
    json.dump(res, open(os.path.join(a.res, f"plant_{a.arm}_{a.cfg}.json"), "w"), indent=1)
    print("PLANT DONE", flush=True)

def cmd_timing(a):
    """A40 step time on random token ids at a sentence length and vocabulary. No data."""
    import torch, torch.nn.functional as F
    dev = "cuda"; m = build_model(a.vocab, "14m").to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(10, a.vocab, (32, a.length), device=dev); M = torch.ones_like(x); last = torch.full((32,), a.length - 1, device=dev)
    t0 = None
    for i in range(60):
        if i == 10: t0 = time.time()
        loss = F.cross_entropy(m.embed_out(last_hidden(m, x, M, last)), torch.randint(4, 12, (32,), device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
    print("TIMING vocab", a.vocab, "len", a.length, "sec/step", (time.time() - t0) / 50, "peak GB", torch.cuda.max_memory_allocated() / 2**30, "params", sum(p.numel() for p in m.parameters()), flush=True)

def p():
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="cmd", required=True)
    f = s.add_parser("fake"); f.add_argument("--out"); f.add_argument("--effect", type=float, default=3.0); f.add_argument("--mode", default="onoff"); f.add_argument("--seed", type=int, default=SEED); f.set_defaults(fn=cmd_fake)
    f = s.add_parser("prep"); f.add_argument("--h5ad"); f.add_argument("--out"); f.add_argument("--split", default="final"); f.set_defaults(fn=cmd_prep)
    f = s.add_parser("train"); f.add_argument("--data"); f.add_argument("--runs"); f.add_argument("--arm"); f.add_argument("--labels", default="trained"); f.add_argument("--cfg", default="14m"); f.add_argument("--seed", type=int, default=SEED); f.add_argument("--lr", type=float, default=C2S_LR); f.add_argument("--loss", default="all"); f.add_argument("--stop-at", dest="stop_at", type=int, default=0); f.set_defaults(fn=cmd_train)
    f = s.add_parser("tunec"); f.add_argument("--data"); f.add_argument("--arm"); f.add_argument("--res"); f.add_argument("--runs", default=""); f.add_argument("--cfg", default="14m"); f.add_argument("--seed", type=int, default=SEED); f.set_defaults(fn=cmd_tunec)
    f = s.add_parser("rivals"); f.add_argument("--cfile", default=""); f.add_argument("--data"); f.add_argument("--arm"); f.add_argument("--res"); f.add_argument("--abl-cells", dest="abl_cells", type=int, default=150); f.set_defaults(fn=cmd_rivals)
    f = s.add_parser("read"); f.add_argument("--cfile", default=""); f.add_argument("--data"); f.add_argument("--runs"); f.add_argument("--res"); f.add_argument("--arm"); f.add_argument("--labels", default="trained"); f.add_argument("--cfg", default="14m"); f.add_argument("--seed", type=int, default=SEED); f.add_argument("--abl-cells", dest="abl_cells", type=int, default=150); f.add_argument("--probe-cells", dest="probe_cells", type=int, default=8000); f.set_defaults(fn=cmd_read)
    f = s.add_parser("plant"); f.add_argument("--data"); f.add_argument("--runs"); f.add_argument("--res"); f.add_argument("--arm"); f.add_argument("--cfg", default="14m"); f.add_argument("--seed", type=int, default=SEED); f.set_defaults(fn=cmd_plant)
    f = s.add_parser("timing"); f.add_argument("--vocab", type=int); f.add_argument("--length", type=int); f.set_defaults(fn=cmd_timing)
    return ap

if __name__ == "__main__":
    a = p().parse_args(); a.fn(a)
