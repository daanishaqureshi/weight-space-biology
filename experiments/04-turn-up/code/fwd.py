# GPU side of the forward-pass tool: watches a spool folder, runs one request at a time on base or edited weights. No gradients anywhere (torch.no_grad on every path).
import glob, json, os, shutil, sys, time, re, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
SP = os.environ["SPOOL"]; REPO = os.environ["SNAP"]; DEV = "cuda"
tok = AutoTokenizer.from_pretrained(REPO); tok.pad_token = tok.pad_token or tok.eos_token
m = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, attn_implementation="eager").to(DEV).eval(); base = {k: v.clone() for k, v in m.state_dict().items()}
VOC = set(json.load(open(os.environ["VOCAB"])))
def apply(edit_dir):
    for k, v in m.state_dict().items(): v.copy_(base[k])
    if not edit_dir: return 0
    n = 0
    assert glob.glob(f"{SP}/{edit_dir}/*.npy"), f"edit folder {edit_dir} is missing or empty"
    for f in glob.glob(f"{SP}/{edit_dir}/*.npy"):
        k = os.path.basename(f)[:-4]
        if k not in base: k = k.replace("embed_out.", "lm_head.")
        t = torch.from_numpy(np.load(f)).to(DEV).to(base[k].dtype); assert t.shape == base[k].shape, k; m.state_dict()[k].copy_(t); n += 1
    return n
def stats(s):
    g = s.strip().rstrip(".").split(); u = len(set(g)); return {"n": len(g), "uniq": u, "dup": 1 - u / max(1, len(g)), "known": sum(x in VOC for x in g) / max(1, len(g))}
@torch.no_grad()
def generate(r):
    torch.manual_seed(r.get("seed", 0)); tok.padding_side = "left"; out = []
    P = r["prompts"]; n = r.get("n", 1); kw = dict(do_sample=True, temperature=r.get("temperature", 1.0), top_k=r.get("top_k", 50), max_new_tokens=min(r.get("max_new_tokens", 1024), 1500), pad_token_id=tok.pad_token_id)
    for ng in ("no_repeat_ngram_size",):
        if r.get(ng): kw[ng] = r[ng]
    items = [p for p in P for _ in range(n)]
    for b in range(0, len(items), 32):
        x = tok(items[b:b + 32], return_tensors="pt", padding=True).to(DEV); g = m.generate(**x, **kw)
        for i, s in enumerate(tok.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True)): out.append({"prompt": items[b + i], "text": s, **stats(s)})
    return {"rows": out, "n": len(out), "dup": float(np.mean([o["dup"] for o in out])), "len": float(np.mean([o["n"] for o in out])), "known": float(np.mean([o["known"] for o in out]))}
@torch.no_grad()
def forced(r):
    tok.padding_side = "right"; T = r["texts"][:256]; layers = r.get("layers", []); mlp = r.get("mlp", []); pos = r.get("pos", "all")
    est = len(T) * 800 * (len(layers) + len(mlp)) * 2048
    if est > 1.5e9: raise ValueError(f"request would write about {est/1e9:.1f} GB and the limit is 1.5 GB: use fewer texts or layers")
    arrs = {f"resid{l}": [] for l in layers}; arrs.update({f"mlpout{l}": [] for l in mlp}); lps = []; hs = []
    for l in mlp: hs.append(m.gpt_neox.layers[l].mlp.register_forward_hook(lambda mod, i, o, l=l: arrs[f"mlpout{l}"].append(o.float().cpu())))
    ids = []; am = []
    try:  # a CUDA OOM mid-forward used to leave the hooks on, and every later classify then piled MLP outputs into RAM. They only recorded, so no score changed.
        for b in range(0, len(T), 8):
            x = tok(T[b:b + 8], return_tensors="pt", padding=True, truncation=True, max_length=1100).to(DEV); o = m(**x, output_hidden_states=bool(layers))
            for l in layers: arrs[f"resid{l}"].append(o.hidden_states[l].float().cpu())
            lp = torch.log_softmax(o.logits.float(), -1)[:, :-1].gather(2, x.input_ids[:, 1:, None])[..., 0].cpu(); lps.append(lp); ids.append(x.input_ids.cpu()); am.append(x.attention_mask.cpu())
    finally:
        for h in hs: h.remove()
    L = max(i.shape[1] for i in ids)
    def pad(a, v=0): return torch.cat([torch.nn.functional.pad(t, (0, 0, 0, L - t.shape[1]) if t.ndim == 3 else (0, L - t.shape[1]), value=v) for t in a]).numpy()
    save = {"ids": pad(ids), "mask": pad(am)}
    for k, a in arrs.items(): save[k] = pad(a).astype(np.float16)
    f = f"{SP}/res_{r['id']}.npz"; np.savez(f, **save); lpa = torch.cat([torch.nn.functional.pad(t, (0, L - 1 - t.shape[1])) for t in lps]).numpy(); np.save(f"{SP}/res_{r['id']}_lp.npy", lpa)
    return {"file": f"res_{r['id']}.npz", "shapes": {k: list(v.shape) for k, v in save.items()}, "mean_logprob": float((lpa * save["mask"][:, 1:]).sum() / save["mask"][:, 1:].sum())}
@torch.no_grad()
def classify(r):
    # r: prompts, labels. Summed log-prob per label. Exact-length buckets and a cached prompt pass, so no padding exists and 8 labels cost one prompt pass.
    lab = [tok(" " + c).input_ids for c in r["labels"]]; P = [tok(p).input_ids for p in r["prompts"]]; S = np.zeros((len(P), len(lab)))
    by = {}
    for i, p in enumerate(P): by.setdefault(len(p), []).append(i)
    BS = int(os.environ.get("BS", 24))
    for n, ids in sorted(by.items()):
        for b in range(0, len(ids), BS):
            I = ids[b:b + BS]; x = torch.tensor([P[i] for i in I], device=DEV); o = m.gpt_neox(input_ids=x, use_cache=True); last = torch.log_softmax(m.get_output_embeddings()(o.last_hidden_state[:, -1]).float(), -1); past = o.past_key_values
            for j, l in enumerate(lab):
                sc = last[:, l[0]].clone()
                if len(l) > 1:
                    y = torch.tensor(l, device=DEV)[None].repeat(len(I), 1); o2 = m.gpt_neox(input_ids=y[:, :-1], past_key_values=past, use_cache=True); lp = torch.log_softmax(m.get_output_embeddings()(o2.last_hidden_state).float(), -1)
                    sc += lp.gather(2, y[:, 1:, None])[..., 0].sum(1); past.crop(n)
                S[I, j] = sc.cpu().numpy()
    assert np.isfinite(S).all(), "non-finite scores"
    return {"scores": S.tolist()}
@torch.no_grad()
def classify_slow(r):
    # r: prompts, labels (candidate strings), gold; returns summed log-prob per candidate
    tok.padding_side = "right"; lab = [tok(" " + c).input_ids for c in r["labels"]]; P = [tok(p).input_ids for p in r["prompts"]]; S = np.zeros((len(P), len(lab))); pairs = [(i, j) for i in np.argsort([len(p) for p in P]) for j in range(len(lab))]
    BS = 6
    for b in range(0, len(pairs), BS):
        pr = pairs[b:b + BS]; seqs = [P[i] + lab[j] for i, j in pr]; L = max(map(len, seqs)); x = torch.full((len(seqs), L), tok.pad_token_id); a = torch.zeros_like(x)
        for k, q in enumerate(seqs): x[k, :len(q)] = torch.tensor(q); a[k, :len(q)] = 1
        lp = torch.log_softmax(m(input_ids=x.to(DEV), attention_mask=a.to(DEV)).logits.float(), -1)
        for k, (i, j) in enumerate(pr): n, ln = len(P[i]), len(lab[j]); S[i, j] = lp[k, n - 1:n + ln - 1].gather(1, torch.tensor(lab[j], device=DEV)[:, None]).sum().item()
    return {"scores": S.tolist()}
print("READY", flush=True); open(f"{SP}/READY", "w").write(str(time.time()))
while True:
    for f in sorted(glob.glob(f"{SP}/req_*.json")):
        r = json.load(open(f)); t = time.time()
        try:
            n = apply(r.get("edit")); res = {"generate": generate, "forced": forced, "classify": classify, "classify_slow": classify_slow}[r["op"]](r); res["edited_tensors"] = n; assert not r.get("edit") or n > 0
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"[:800]}
        torch.cuda.empty_cache(); res["s"] = round(time.time() - t, 1); json.dump(res, open(f"{SP}/res_{r['id']}.tmp", "w")); os.rename(f"{SP}/res_{r['id']}.tmp", f"{SP}/res_{r['id']}.json"); os.remove(f); print(r["id"], r["op"], res.get("s"), res.get("error", ""), flush=True)
    for d in glob.glob(f"{SP}/edit_*"):
        if not os.path.islink(d) and "edit_ev_" not in d and "edit_dp_" not in d and time.time() - os.path.getmtime(d) > 2400: shutil.rmtree(d, ignore_errors=True)
    time.sleep(1)
