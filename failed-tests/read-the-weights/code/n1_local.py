# Delta surgery on C2S: revert or keep parts of the fine-tune's weight change and read cell-type F1. Also scans generator defects.
import json, os, sys, time, copy, math, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import f1_score
W = os.environ["W"]; DEV = "mps"; NCELLS = int(os.environ.get("NCELLS", 800)); OUT = os.environ.get("OUT", f"{W}/bio/n1.jsonl"); QUICK = os.environ.get("QUICK")
def snap(r):
    import glob; return glob.glob(f"{os.environ['HF_HOME']}/hub/models--{r.replace('/','--')}/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(snap("vandijklab/C2S-Pythia-410m-cell-type-prediction")); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"
def load(r):
    return AutoModelForCausalLM.from_pretrained(snap(r), dtype=torch.float32, attn_implementation="eager").to(DEV).eval()
TY = {"B": "B cell", "Plasma": "plasma cell", "CD4T": "CD4-positive, alpha-beta T cell", "CD8T": "CD8-positive, alpha-beta T cell", "NK": "natural killer cell", "Monocyte": "monocyte", "Macrophage": "macrophage", "DC": "dendritic cell"}
KEYS = list(TY); P = "The following is a list of {n} gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.\nCell sentence: {s}.\nThe cell type corresponding to these genes is:"
rows = [json.loads(l) for l in open(f"{W}/coarse_sent.jsonl")]; rows = [dict(s=r["s"], n=len(r["s"].split()), t=KEYS[r["y"]]) for r in rows if r["test"]]; rng = np.random.default_rng(7); rng.shuffle(rows)
per = {k: [r for r in rows if r["t"] == k][: NCELLS // 8] for k in KEYS}; cells = sum(per.values(), []); y = np.array([KEYS.index(r["t"]) for r in cells])
unk = tok.unk_token_id; ids0 = tok(cells[0]["s"]).input_ids; assert len(ids0) > 150 and (unk is None or unk not in ids0), "tokenizer broken"
prompts = [tok(P.format(n=r["n"], s=r["s"])).input_ids for r in cells]
labels = [tok(" " + TY[k]).input_ids for k in KEYS]
print("cells", len(cells), "prompt tokens", np.mean([len(p) for p in prompts]), "label tokens", [len(l) for l in labels], flush=True)
@torch.no_grad()
def scores(m, bs=int(os.environ.get("BS", 8))):
    S = np.zeros((len(prompts), len(KEYS))); by = {}
    for i, p in enumerate(prompts): by.setdefault(len(p), []).append(i)
    for n, ids in sorted(by.items()):
        for b in range(0, len(ids), bs):
            I = ids[b:b + bs]; x = torch.tensor([prompts[i] for i in I], device=DEV); o = m.gpt_neox(input_ids=x, use_cache=True); last = torch.log_softmax(m.get_output_embeddings()(o.last_hidden_state[:, -1]).float(), -1); past = o.past_key_values
            for j, l in enumerate(labels):
                sc = last[:, l[0]].clone()
                if len(l) > 1:
                    y_ = torch.tensor(l, device=DEV)[None].repeat(len(I), 1); o2 = m.gpt_neox(input_ids=y_[:, :-1], past_key_values=past, use_cache=True); lp = torch.log_softmax(m.get_output_embeddings()(o2.last_hidden_state).float(), -1); sc += lp.gather(2, y_[:, 1:, None])[..., 0].sum(1); past.crop(n)
                S[I, j] = sc.cpu().numpy()
    assert np.isfinite(S).all(); return S
def boot(S, B=500):
    p = S.argmax(1); g = np.random.default_rng(1); v = []
    for _ in range(B):
        i = g.integers(0, len(y), len(y)); v.append(f1_score(y[i], p[i], average="macro", labels=range(8), zero_division=0))
    return f1_score(y, p, average="macro", zero_division=0), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
def emit(arm, m, extra=None):
    t = time.time(); S = scores(m); f, lo, hi = boot(S)
    r = {"arm": arm, "f1": f, "lo": lo, "hi": hi, "acc": float((S.argmax(1) == y).mean()), "s": round(time.time() - t, 1), **(extra or {})}
    print(json.dumps(r), flush=True); open(OUT, "a").write(json.dumps(r) + "\n"); np.save(f"{OUT}.{arm}.npy", S.astype(np.float32)); return f
C = "vandijklab/C2S-Pythia-410m-cell-type-prediction"; G = "vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation"; A = "EleutherAI/pythia-410m"
child = load(C); anc = load(A); sdC = {k: v.clone() for k, v in child.state_dict().items()}; sdA = {k: v.clone() for k, v in anc.state_dict().items()}; del anc
assert set(sdC) == set(sdA); 
def is_block2d(k, v): return ".layers." in k and v.ndim == 2 and "layernorm" not in k.lower()
D = {k: sdC[k] - sdA[k] for k in sdC if sdC[k].dtype.is_floating_point}
blk = [k for k in D if is_block2d(k, D[k])]; other = [k for k in D if k not in blk]
tot = {k: float(D[k].norm()) for k in D}; print("block 2d tensors", len(blk), "others", [(k, round(tot[k], 2)) for k in other if tot[k] > 0 and ".layers." not in k], flush=True)
print("rel change blocks", np.mean([tot[k] / float(sdA[k].norm()) for k in blk]), flush=True)
sv = {}
for k in blk:
    U, s, Vt = np.linalg.svd(D[k].cpu().numpy(), full_matrices=False); sv[k] = (torch.from_numpy(U[:, :64].copy()), torch.from_numpy(s.copy()), torch.from_numpy(Vt[:64].copy()))
en = {K: float(np.mean([(sv[k][1][:K]**2).sum() / (sv[k][1]**2).sum() for k in blk])) for K in (1, 2, 4, 8, 16, 32, 64)}
print("mean energy in top k", en, flush=True); json.dump({"energy": en, "spectrum_mean": [float(np.mean([sv[k][1][i] for k in blk])) for i in range(64)]}, open(f"{OUT}.spectrum.json", "w"))
m = child
def setw(sd):
    m.load_state_dict(sd, strict=True)
def mix(blocks="child", emb="child", head="child", ln="child"):
    sd = dict(sdC)
    for k in sdC:
        src = sdC
        if k in blk: src = sdC if blocks == "child" else sdA
        elif "embed_in" in k: src = sdC if emb == "child" else sdA
        elif "embed_out" in k or "lm_head" in k: src = sdC if head == "child" else sdA
        elif ".layers." in k: src = sdC if ln == "child" else sdA
        sd[k] = src[k]
    return sd
setw(sdC); fC = emit("child", m); setw(sdA); fA = emit("ancestor", m)
setw(mix(blocks="anc")); emit("blocks_anc", m)
setw(mix(emb="anc", head="anc")); emit("embhead_anc", m)
setw(mix(emb="anc")); emit("emb_anc", m); setw(mix(head="anc")); emit("head_anc", m)
setw(mix(ln="anc")); emit("ln_anc", m)
g = torch.Generator().manual_seed(11)
def rankk(k, kind):
    sd = mix(blocks="anc")
    for n in blk:
        U, s, Vt = sv[n]
        if kind == "top": d = (U[:, :k] * s[:k]) @ Vt[:k]
        elif kind == "rand":
            a = torch.linalg.qr(torch.randn(U.shape[0], k, generator=g))[0]; b = torch.linalg.qr(torch.randn(Vt.shape[1], k, generator=g))[0]; d = (a * s[:k]) @ b.T
        elif kind == "next": d = (U[:, k:2*k] * s[k:2*k]) @ Vt[k:2*k]   # the next k real components, same rank, less energy
        sd[n] = sdA[n] + d.to(DEV)
    return sd
for K in ((1, 4) if QUICK else (1, 2, 4, 8, 16, 32, 64)):
    setw(rankk(K, "top")); emit(f"rank{K}_top", m, {"k": K, "energy": en.get(K)})
    setw(rankk(K, "rand")); emit(f"rank{K}_rand", m, {"k": K})
    if K <= 32: setw(rankk(K, "next")); emit(f"rank{K}_next", m, {"k": K})
for L in ((12,) if QUICK else range(0, 24, 2)):
    sd = dict(sdC)
    for k in sdC:
        if f".layers.{L}." in k: sd[k] = sdA[k]
    setw(sd); emit(f"revert_layer{L}", m, {"layer": L})
print("N1_DONE", flush=True)
