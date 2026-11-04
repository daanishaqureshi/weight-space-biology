#!/usr/bin/env python
"""Zero-shot new cell type, cluster side. Subcommands: prep, train, extend, serve. See ../PREREG.md.
Training is dc.py's cmd_train unchanged, with its type list set to the 5 trained types. No gradients in serve (no_grad on every path)."""
import argparse, glob, json, os, re, sys, time, types as _t
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.environ.get("DC_DIR", os.path.dirname(os.path.abspath(__file__))))
import dc

HELD = ["B", "NK", "DC"]
OLD = [t for t in dc.TYPES if t not in HELD]
ALL8 = list(dc.TYPES)
TEST_D = ["640C", "A36"]
CAP = dc.TRAIN_CAP_PER_DONOR_TYPE
SEED = dc.SEED
NEW = "NEW"
dc.TYPES = OLD  # vocab_info and cmd_train read this


def cmd_prep(a):
    import anndata, scanpy as sc, cell2sentence as cs
    from cell2sentence.prompt_formatter import C2SPromptFormatter
    from tokenizers import Tokenizer, models, pre_tokenizers
    dc.set_seed(SEED); rng = np.random.default_rng(SEED)
    ad = dc.load_spleen(a.h5ad); ad.var_names_make_unique(); ad.obs_names_make_unique()
    f2c = {f: c for c, fs in dc.COARSE.items() for f in fs}
    ad.obs["coarse"] = ad.obs["Manually_curated_celltype"].map(f2c)
    ad = ad[ad.obs["coarse"].notna()].copy()
    is_test = ad.obs["donor_id"].isin(TEST_D).values; is_held = ad.obs["coarse"].isin(HELD).values
    ad.obs["split"] = np.where(is_test, "test", np.where(is_held, "ref", "train"))
    print(pd.crosstab(ad.obs["coarse"], ad.obs["split"]).to_string())
    print(pd.crosstab(ad.obs["coarse"], ad.obs["donor_id"]).to_string())
    assert not ad.obs.loc[ad.obs["split"] == "train", "coarse"].isin(HELD).any()
    assert not ad.obs.loc[ad.obs["split"] != "test", "donor_id"].isin(TEST_D).any()
    keep = np.ones(ad.n_obs, bool); tr = ad.obs.reset_index(drop=True)
    for (d, c), g in tr[tr["split"].isin(["train", "ref"])].groupby(["donor_id", "coarse"], observed=True):
        if len(g) > CAP: keep[rng.choice(g.index.values, len(g) - CAP, replace=False)] = False
    ad.obs["keep"] = keep
    sc.pp.filter_cells(ad, min_genes=200)
    trm = ad.obs["split"].values == "train"
    n_cells = np.asarray((ad.X[trm] > 0).sum(axis=0)).ravel()
    print("genes before", ad.n_vars, "with 3+ training cells", int((n_cells >= 3).sum()))
    ad = ad[:, n_cells >= 3].copy()
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    ad = ad[ad.obs["keep"].values].copy()
    print("cells", ad.obs["split"].value_counts().to_dict())
    genes = sorted(ad.var_names); d = os.path.join(a.out, "all"); os.makedirs(d, exist_ok=True)
    sub = ad[:, genes].copy(); sub.obs["cell_type"] = sub.obs["coarse"].astype(str); sub.obs["organism"] = "Homo sapiens"
    sub.obs = sub.obs[["cell_type", "organism", "donor_id", "split", "coarse"]].copy()
    arrow, _ = cs.CSData.adata_to_arrow(adata=sub, random_state=SEED, sentence_delimiter=" ", label_col_names=["cell_type", "organism"])
    fm = C2SPromptFormatter(task="cell_type_prediction", top_k_genes=len(genes))
    word = re.compile(r"\n|\w+|[^\w\s]"); vocab, tid = list(dc.SPECIALS), {}
    def wid(w):
        if w not in tid: tid[w] = len(vocab); vocab.append(w)
        return tid[w]
    for i, w in enumerate(dc.SPECIALS): tid[w] = i
    for g in genes: wid("g:" + g.upper())
    for t in OLD: wid(t)
    tmpl = fm.prompts_dict["model_input"]; pre, suf = [], []
    for t_ in tmpl:
        h, tl = t_.split("{cell_sentence}")
        pre.append([wid(w) for w in word.findall(h.format(num_genes=len(genes), organism="Homo sapiens"))]); suf.append([wid(w) for w in word.findall(tl)])
    dot = wid(".")
    assert not any(t in vocab for t in HELD), "a held-out label entered the vocabulary through the prompt template"
    json.dump(dict(pre=pre, suf=suf, dot=dot), open(os.path.join(d, "prompt.json"), "w"))
    import random as _r; _r.seed(42)
    pick = np.array([_r.randrange(len(tmpl)) for _ in range(arrow.num_rows)])
    tok = Tokenizer(models.WordLevel(tid, unk_token="<pad>")); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit(); tok.save(os.path.join(d, "tokenizer.json"))
    json.dump(vocab, open(os.path.join(d, "vocab.json"), "w"))
    sents = arrow["cell_sentence"]; Xsub = sub.X.tocsr(); gi = {g.upper(): j for j, g in enumerate(sub.var_names)}
    for sp_ in ("train", "test", "ref"):
        ix = np.where(sub.obs["split"].values == sp_)[0]; seqs, vals = [], []
        for i in ix:
            gs = sents[int(i)].split(" ") if sents[int(i)] else []
            seqs.append(np.array([tid["g:" + g] for g in gs], np.int32))
            row = Xsub[int(i)]; lut = dict(zip(row.indices.tolist(), row.data.tolist()))
            vals.append(np.array([lut[gi[g]] for g in gs], np.float32))
        names = OLD if sp_ == "train" else ALL8
        y = np.array([names.index(t) for t in sub.obs["coarse"].values[ix]])
        dc.save_seqs(os.path.join(d, sp_ + ".npz"), seqs, vals, y, sub.obs["donor_id"].astype(str).values[ix])
        np.save(os.path.join(d, sp_ + "_tmpl.npy"), pick[ix])
        L = np.array([len(q) for q in seqs]); print(sp_, "cells", len(L), "len q5 q50 q95", np.percentile(L, [5, 50, 95]).tolist(), "max", int(L.max()), "empty", int((L == 0).sum()), flush=True)
    json.dump(dict(OLD=OLD, HELD=HELD, ALL8=ALL8, test_donors=TEST_D, n_genes=len(genes)), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("PREP DONE vocab", len(vocab))


def cmd_practice(a):
    """200 cells per trained label from the train split, by gene name, for the sessions and the offset control."""
    tr, _, y, dn = dc.load_seqs(os.path.join(a.data, "all", "train.npz")); V = json.load(open(os.path.join(a.data, "all", "vocab.json"))); g = np.random.default_rng(SEED); out = []
    for k, t in enumerate(OLD):
        for i in g.choice(np.where(y == k)[0], 200, replace=False): out.append(dict(genes=[V[j][2:] for j in tr[i]], t=t))
    g.shuffle(out); json.dump(out, open(os.path.join(a.data, "practice_cells.json"), "w")); print("PRACTICE", len(out))


def cmd_train(a):
    dc.cmd_train(argparse.Namespace(data=a.data, runs=a.runs, arm="all", labels="trained", cfg="14m", seed=SEED, lr=1e-4, loss="answer", stop_at=dc.C2S_EPOCHS))


def cmd_extend(a):
    """Appends one zero row, NEW, to the input and output embeddings. Writes plus.safetensors and one .npy per tensor."""
    import torch
    from safetensors.torch import load_file, save_file
    sd = load_file(os.path.join(a.runs, "all_trained_14m_s1234", "best.safetensors")); vocab = json.load(open(os.path.join(a.data, "all", "vocab.json")))
    assert NEW not in vocab; plus = dict(sd)
    for k in ("gpt_neox.embed_in.weight", "embed_out.weight"):
        t = sd[k]; assert t.shape[0] == len(vocab), k; plus[k] = torch.cat([t, torch.zeros(1, t.shape[1], dtype=t.dtype)])
    out = os.path.join(a.runs, "plus"); os.makedirs(os.path.join(out, "nets"), exist_ok=True); save_file(plus, os.path.join(out, "plus.safetensors"))
    for k, t in plus.items():
        if "masked_bias" in k or k.endswith(".attention.bias"): continue
        np.save(os.path.join(out, "nets", k + ".npy"), t.float().numpy())
    json.dump(vocab + [NEW], open(os.path.join(out, "vocab_plus.json"), "w"))
    print("EXTEND DONE tensors", len(plus), "vocab", len(vocab) + 1)


# ---------- forward server and scorer ----------
def cmd_serve(a):
    import torch
    from safetensors.torch import load_file
    SP = a.spool; os.makedirs(SP, exist_ok=True); DEV = "cuda"
    vocab = json.load(open(os.path.join(a.runs, "plus", "vocab_plus.json"))); tid = {w: i for i, w in enumerate(vocab)}
    P = json.load(open(os.path.join(a.data, "all", "prompt.json"))); tid["__pre"], tid["__suf"], tid["__dot"] = P["pre"], P["suf"], P["dot"]
    lab = [tid[t] for t in OLD] + [tid[NEW]]
    m = dc.build_model(len(vocab), "14m"); base = load_file(os.path.join(a.runs, "plus", "plus.safetensors")); m.load_state_dict(base); m = m.to(DEV).eval()
    base = {k: v.clone().to(DEV) for k, v in m.state_dict().items()}; base_sum = {k: float(v.float().sum()) for k, v in base.items()}

    def apply(edit_dir):
        for k, v in m.state_dict().items():
            assert v is not base[k] and v.data_ptr() != base[k].data_ptr(), "base shares storage with the model"; v.copy_(base[k])
        if not edit_dir:
            assert all(float(v.float().sum()) == base_sum[k] for k, v in m.state_dict().items()), "base weights changed"; return 0
        fs = glob.glob(f"{edit_dir}/*.npy"); assert fs, f"edit folder {edit_dir} is missing or empty"
        for f in fs:
            k = os.path.basename(f)[:-4]; t = torch.from_numpy(np.load(f)).to(DEV).to(base[k].dtype); assert t.shape == base[k].shape, k; m.state_dict()[k].copy_(t)
        return len(fs)

    def ids(gl):
        q = [tid["g:" + g.upper()] for g in gl if "g:" + g.upper() in tid]; return np.array(q, np.int32), len(gl) - len(q)

    @torch.no_grad()
    def hidden_of(seqs):
        out = np.zeros((len(seqs), m.config.hidden_size), np.float32); order = np.argsort([len(s) for s in seqs])
        for ix, x, mask, last in dc.batches(seqs, order, 64, tid):
            out[ix] = dc.last_hidden(m, x.to(DEV), mask.to(DEV), last.to(DEV)).float().cpu().numpy()
        return out

    @torch.no_grad()
    def classify(r):
        S = [ids(g) for g in r["cells"]]; assert len(S) <= 500, "at most 500 cells a pass"; seqs = [s for s, _ in S]; h = hidden_of(seqs)
        lg = m.embed_out(torch.from_numpy(h).to(DEV))[:, lab].float().cpu().numpy(); f = f"{SP}/res_{r['id']}.npz"; np.savez(f, logits=lg, hidden=h, labels=np.array(OLD + [NEW]))
        return {"file": os.path.basename(f), "n": len(S), "unknown_genes": int(sum(u for _, u in S))}

    @torch.no_grad()
    def forced(r):
        S = [ids(g) for g in r["cells"]]; assert len(S) <= 64, "at most 64 cells a pass"; layers = r.get("layers", []); assert len(layers) <= 3, "at most 3 layers a pass"
        seqs = [s for s, _ in S]; keep = {f"resid{l}": [] for l in layers}; toks = []
        for s_ in seqs:
            q = dc.full_ids(s_, tid)[:8192]; x = torch.from_numpy(q)[None].to(DEV); o = m.gpt_neox(input_ids=x, output_hidden_states=True); toks.append(q)
            for l in layers: keep[f"resid{l}"].append(o.hidden_states[l][0].float().cpu().numpy().astype(np.float16))
        f = f"{SP}/res_{r['id']}.npz"; np.savez(f, **{k: np.concatenate(v) for k, v in keep.items()}, ids=np.concatenate(toks), lengths=np.array([len(q) for q in toks])); assert os.path.getsize(f) < 1.5e9, "result over 1.5 GB"
        return {"file": os.path.basename(f), "n": len(S), "layers": layers, "unknown_genes": int(sum(u for _, u in S))}

    def score(r):
        """After the freeze only. One logits file per arm on all test cells, and the same on the practice cells for the base."""
        out = r["out"]; os.makedirs(out, exist_ok=True); te, _, y, dn = dc.load_seqs(os.path.join(a.data, "all", "test.npz")); apply(None); bf = os.path.join(out, "base.npz")
        if os.path.exists(bf): h0 = np.load(bf)["hidden"]
        else: h0 = hidden_of(te); np.savez(bf, hidden=h0, y=y, donors=dn)
        E0 = base["embed_out.weight"].float().cpu().numpy()
        for d in sorted(x for x in glob.glob(f"{r['frozen']}/*") if os.path.isdir(x)):
            nm = os.path.basename(d)
            if os.path.exists(os.path.join(out, nm + ".npz")): continue
            fs = [os.path.basename(f)[:-4] for f in glob.glob(f"{d}/*.npy")]
            if not fs: print("arm with no tensors, scored as base", nm, flush=True)
            only_row = all(f == "embed_out.weight" for f in fs); E = np.load(f"{d}/embed_out.weight.npy") if "embed_out.weight" in fs else E0
            if only_row: h = h0
            else:
                n = apply(d); assert n == len(fs); h = hidden_of(te); apply(None)
            np.savez(os.path.join(out, nm + ".npz"), logits=h @ E[lab].T, only_row=only_row, row=E[lab[-1]], E_old=E[lab[:-1]]); print("scored", nm, "only_row", only_row, flush=True)
        return {"arms": sum(os.path.isdir(x) for x in glob.glob(f"{r['frozen']}/*"))}

    def references(r):
        """No LLM. Upper references, marker scores, practice hidden states. After the freeze only."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        out = r["out"]; apply(None); te, _, yt, dn = dc.load_seqs(os.path.join(a.data, "all", "test.npz")); h_te = np.load(os.path.join(out, "base.npz"))["hidden"]
        rf, _, yr, _ = dc.load_seqs(os.path.join(a.data, "all", "ref.npz")); tr, _, ytr, _ = dc.load_seqs(os.path.join(a.data, "all", "train.npz"))
        g = np.random.default_rng(SEED); I = g.choice(len(tr), 4000, replace=False); h_tr = hidden_of([tr[i] for i in I]); h_rf = hidden_of(rf); V = len(vocab)
        def pres(S):
            r_, c_ = [], []
            for i, s in enumerate(S): r_ += [i] * len(s); c_ += s.tolist()
            return sp.csr_matrix((np.ones(len(r_), np.float32), (r_, c_)), shape=(len(S), V))
        Xtr, Xrf, Xte = pres([tr[i] for i in I]), pres(rf), pres(te); res = {}
        for t in HELD:
            k = ALL8.index(t); pos = yr == k; Y = np.r_[np.zeros(len(I)), np.ones(pos.sum())]
            cl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(np.r_[h_tr, h_rf[pos]], Y); res[f"ref_hidden_{t}"] = cl.decision_function(h_te)
            cl2 = LogisticRegression(C=1.0, max_iter=2000).fit(sp.vstack([Xtr, Xrf[pos]]), Y); res[f"ref_presence_{t}"] = cl2.decision_function(Xte); print("reference", t, "n pos", int(pos.sum()), flush=True)
        for f in sorted(glob.glob(f"{r['frozen_markers']}/*.json")):
            M = json.load(open(f)); nm = os.path.basename(f)[:-5]; w = np.zeros(V, np.float32); hit = 0
            for gene, v in M["weights"].items():
                j = tid.get("g:" + gene.upper())
                if j is not None: w[j] = float(v); hit += 1
            sc = np.array([(w[s].sum() if M["mode"] == "presence" else (w[s] * (1 - np.arange(len(s)) / max(1, len(s)))).sum()) for s in te], np.float32); res[f"marker_{nm}"] = sc; print("marker", nm, M["mode"], "genes given", len(M["weights"]), "in vocab", hit, flush=True)
        np.savez(os.path.join(out, "references.npz"), **res)
        pr = [ids(c["genes"])[0] for c in json.load(open(r["practice"]))]; h_pr = hidden_of(pr); E0 = base["embed_out.weight"].float().cpu().numpy(); np.savez(os.path.join(out, "practice.npz"), hidden=h_pr, E_old=E0[lab[:-1]]); return {"refs": len(res)}

    FN = {"classify": classify, "forced": forced, "score": score, "references": references}
    print("READY", flush=True); open(f"{SP}/READY", "w").write(str(time.time()))
    while not os.path.exists(f"{SP}/STOP"):
        for f in sorted(glob.glob(f"{SP}/req_*.json")):
            r = json.load(open(f)); t = time.time()
            try:
                n = apply(r["edit_path"]) if r.get("edit_path") else apply(None); res = FN[r["op"]](r); res["edited_tensors"] = n
                assert not r.get("edit_path") or n > 0
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"[:800]}
            torch.cuda.empty_cache(); res["s"] = round(time.time() - t, 1); json.dump(res, open(f"{SP}/res_{r['id']}.tmp", "w")); os.rename(f"{SP}/res_{r['id']}.tmp", f"{SP}/res_{r['id']}.json"); os.remove(f); print(r["id"], r["op"], res.get("s"), res.get("error", ""), flush=True)
        time.sleep(1)
    print("STOP", flush=True)


def p():
    A = argparse.ArgumentParser(); s = A.add_subparsers(dest="c", required=True)
    f = s.add_parser("prep"); f.add_argument("--h5ad"); f.add_argument("--out"); f.set_defaults(fn=cmd_prep)
    for n, fn in (("practice", cmd_practice), ("train", cmd_train), ("extend", cmd_extend), ("serve", cmd_serve)):
        f = s.add_parser(n); f.add_argument("--data"); f.add_argument("--runs"); f.add_argument("--spool", default=""); f.set_defaults(fn=fn)
    return A.parse_args()


if __name__ == "__main__":
    a = p(); a.fn(a)
