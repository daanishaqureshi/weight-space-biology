#!/usr/bin/env python
"""NL rerun, cluster side. Model: a C2S-14m (C2S-14m fine-tuned on Dominguez Conde cell types, NK, B and dendritic cells held out,
donors D496 and 640C held out). Subcommands: prep, serve. Read-only on the model's directories: everything is copied to W first. See ../rule.md.
No gradients anywhere (no_grad on every path)."""
import argparse, glob, json, os, shutil, sys, time
import numpy as np
SRC_M = "/scratch/c2s-14m/c2s_weight_editing/models/finetune_c2s_14m_dominguez_celltype_holdout"
SRC_D = "/scratch/c2s-14m/c2s_weight_editing/dominguez_celltype_holdout/hf_cell_type_prediction"
W = "/scratch/wsp/nl-rerun"; MD, DD = f"{W}/model", f"{W}/data"
HELD = {"NK": "NK cell", "B": "B cell", "DC": "dendritic cell"}
SEED = 42
def prompt_of(genes):
    return (f"The following is a list of {len(genes)} gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type "
            f"which this cell belongs to based on its gene expression.\nCell sentence: {' '.join(genes)}.\nThe cell type corresponding to these genes is:")
def genes_of(s): return s.split("Cell sentence: ", 1)[1].rsplit(".\nThe cell type corresponding", 1)[0].split(" ")
def norm(t): return t.strip().rstrip(".").strip().lower()


def cmd_prep(a):
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    os.makedirs(W, exist_ok=True)
    if not os.path.exists(f"{MD}/model.safetensors"):
        os.makedirs(MD, exist_ok=True)
        for f in os.listdir(SRC_M):
            if os.path.isfile(f"{SRC_M}/{f}"): shutil.copy(f"{SRC_M}/{f}", MD)
    if not os.path.exists(f"{DD}/dataset_dict.json"): shutil.copytree(SRC_D, DD, ignore=shutil.ignore_patterns("cache-*"))
    dd = load_from_disk(DD); tok = AutoTokenizer.from_pretrained(MD)
    tr, va, te = dd["train"], dd["val"], dd["test"]
    assert not set(tr["cell_type"]) & set(HELD.values()), "held-out label in train"
    assert not set(tr["donor_id"]) & set(va["donor_id"]) and not set(tr["donor_id"]) & set(te["donor_id"]), "held-out donor in train"
    assert set(te["cell_type"]) == set(HELD.values())
    seen = sorted(set(tr["cell_type"])); print("seen labels", len(seen), "train donors", sorted(set(tr["donor_id"])), "val/test donors", sorted(set(va["donor_id"])), flush=True)
    for i in range(20): assert prompt_of(genes_of(tr[i]["model_input"])) == tr[i]["model_input"]
    rng = np.random.default_rng(SEED); ct = np.array(tr["cell_type"]); prac = []
    for t in seen:
        for i in rng.choice(np.where(ct == t)[0], 55, replace=False): prac.append(dict(genes=genes_of(tr[int(i)]["model_input"]), t=t))
    rng.shuffle(prac); json.dump(prac, open(f"{W}/practice_cells.json", "w"))
    universe = sorted({g for r in tr.select(range(0, len(tr), 5))["model_input"] for g in genes_of(r)})
    gt = {g: tok(" " + g)["input_ids"] for g in universe}
    V = [tok.decode([i]) for i in range(len(tok))]
    labs = {t: tok(t + ".")["input_ids"] for t in seen + list(HELD.values())}
    pre = tok(prompt_of(["GENE"]))["input_ids"]
    json.dump(dict(seen=seen, held=HELD, label_tokens=labs, vocab_size=len(tok)), open(f"{W}/meta.json", "w"), indent=1)
    json.dump(V, open(f"{W}/vocab.json", "w")); json.dump(gt, open(f"{W}/gene_tokens.json", "w"))
    import torch
    from safetensors.torch import load_file
    sd = load_file(f"{MD}/model.safetensors"); os.makedirs(f"{W}/nets", exist_ok=True)
    for k, t in sd.items(): np.save(f"{W}/nets/{k}.npy", t.float().numpy())
    print("tensors", len(sd), sorted((k, tuple(v.shape)) for k, v in sd.items())[:6], flush=True)
    print("practice", len(prac), "universe genes (1/5 of train)", len(universe), "vocab", len(V), "prompt tokens for one gene", len(pre))
    # pretraining check: which donors and types the base's pretraining sentences cover (labels were not in its loss, response '' there)
    try:
        P = load_from_disk("/scratch/c2s-14m/c2s_dominguez_pretrain_hf"); s = P.select(range(0, len(P), 20))
        import collections
        print("PRETRAIN donors", collections.Counter(s["donor_id"]).most_common(), "responses", collections.Counter(s["response"]).most_common(3))
        print("PRETRAIN NK/B/DC-like types", sum(1 for c in s["cell_type"] if "killer" in c or "B cell" in c or "dendritic" in c), "of", len(s))
    except Exception as e: print("pretrain read failed", e)
    print("PREP DONE")


# ---------------- server ----------------
def cmd_serve(a):
    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer, AutoModelForCausalLM
    SP = a.spool; os.makedirs(SP, exist_ok=True); DEV = "cuda"; torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(MD); m = AutoModelForCausalLM.from_pretrained(MD, torch_dtype=torch.float32).to(DEV).eval()
    meta = json.load(open(f"{W}/meta.json")); SEEN = meta["seen"]; LT = meta["label_tokens"]; EOS = tok.eos_token_id; DOT = tok(".")["input_ids"][0]
    base = {k: v.clone() for k, v in m.state_dict().items()}; bsum = {k: float(v.double().sum()) for k, v in base.items()}
    first_seen = sorted({LT[t][0] for t in SEEN}); first_held = {k: LT[v][0] for k, v in HELD.items()}
    seen_toks = {i for t in SEEN for i in LT[t]}; uniq = {k: sorted(set(LT[v]) - seen_toks) for k, v in HELD.items()}
    for k in HELD: assert first_held[k] not in first_seen and uniq[k], k
    KEY = f"{W}/score.key"
    print("first tokens held", {k: tok.decode([v]) for k, v in first_held.items()}, "unique", {k: [tok.decode([i]) for i in u] for k, u in uniq.items()}, flush=True)

    def apply(edit_dir):
        sd = m.state_dict()
        for k, v in sd.items():
            assert v.data_ptr() != base[k].data_ptr(); v.copy_(base[k])
        if not edit_dir:
            for k in ("gpt_neox.embed_in.weight", "embed_out.weight"): assert float(sd[k].double().sum()) == bsum[k]
            return 0
        fs = glob.glob(f"{edit_dir}/*.npy"); assert fs, f"edit folder {edit_dir} missing or empty"
        for f in fs:
            k = os.path.basename(f)[:-4]; t = torch.from_numpy(np.load(f)).to(DEV); assert t.shape == base[k].shape, k; sd[k].copy_(t)
        return len(fs)

    def enc(prompts):
        ids = [tok(p)["input_ids"] for p in prompts]; L = max(len(x) for x in ids)
        x = torch.full((len(ids), L), EOS, dtype=torch.long); am = torch.zeros((len(ids), L), dtype=torch.long)
        for i, q in enumerate(ids): x[i, L - len(q):] = torch.tensor(q); am[i, L - len(q):] = 1
        return x.to(DEV), am.to(DEV)

    def generate(prompts, bias=None, bs=48, max_new=8, want_hidden=False):
        """Greedy, left padded with explicit positions. bias: (label token sequence, value): at step s, +value on the label's token s for rows whose answer so far is the label's first s tokens
        (a constant pull along the label's path, the same for every cell). Returns texts, first-step log-probs, last hidden."""
        order = np.argsort([len(p) for p in prompts]); texts = [None] * len(prompts); lp0 = np.zeros((len(prompts), len(first_seen) + 3), np.float32); H = np.zeros((len(prompts), m.config.hidden_size), np.float32)
        for s in range(0, len(prompts), bs):
            ix = order[s:s + bs]; x, am = enc([prompts[i] for i in ix]); pos = (am.cumsum(1) - 1).clamp(min=0)
            o = m(input_ids=x, attention_mask=am, position_ids=pos, use_cache=True, output_hidden_states=want_hidden); pkv = o.past_key_values
            lg = o.logits[:, -1].float()
            if want_hidden: H[ix] = o.hidden_states[-1][:, -1].float().cpu().numpy()
            if bias is not None: lg[:, bias[0][0]] += bias[1]
            l0 = torch.log_softmax(lg, -1); lp0[ix] = l0[:, first_seen + [first_held[k] for k in ("NK", "B", "DC")]].cpu().numpy()
            out = []; done = torch.zeros(len(ix), dtype=torch.bool, device=DEV); last = pos[:, -1]
            for step in range(max_new):
                nt = lg.argmax(-1); nt = torch.where(done, torch.full_like(nt, EOS), nt); out.append(nt); done |= (nt == DOT) | (nt == EOS)
                if bool(done.all()): break
                am = torch.cat([am, torch.ones((len(ix), 1), dtype=am.dtype, device=DEV)], 1); last = last + 1
                o = m(input_ids=nt[:, None], attention_mask=am, position_ids=last[:, None], past_key_values=pkv, use_cache=True); pkv = o.past_key_values; lg = o.logits[:, -1].float()
                if bias is not None and step + 1 < len(bias[0]):
                    on = torch.ones(len(ix), dtype=torch.bool, device=DEV)
                    for j_, t_ in enumerate(out): on &= (t_ == bias[0][j_])
                    lg[on, bias[0][step + 1]] += bias[1]
            G = torch.stack(out, 1).cpu().numpy()
            for j, i in enumerate(ix):
                seq = [int(t) for t in G[j] if t != EOS]; texts[i] = tok.decode(seq)
        return texts, lp0, H

    def lists_to_prompts(cells): return [prompt_of([g for g in c]) for c in cells]

    def classify(r):
        cells = r["cells"]; assert len(cells) <= 300, "at most 300 cells a pass"
        texts, lp0, H = generate(lists_to_prompts(cells), want_hidden=True); f = f"{SP}/res_{r['id']}.npz"
        np.savez(f, texts=np.array(texts), first_logprobs=lp0, first_tokens=np.array([tok.decode([i]) for i in first_seen] + [HELD[k] + " (first token " + tok.decode([first_held[k]]) + ")" for k in ("NK", "B", "DC")]), hidden=H)
        return {"file": os.path.basename(f), "n": len(cells)}

    def forced(r):
        cells = r["cells"]; assert len(cells) <= 16, "at most 16 cells a pass"; layers = r.get("layers", []); assert len(layers) <= 3
        keep = {f"resid{l}": [] for l in layers}; toks = []
        for c in cells:
            q = tok(prompt_of(c))["input_ids"]; o = m(input_ids=torch.tensor([q], device=DEV), output_hidden_states=True); toks.append(np.array(q))
            for l in layers: keep[f"resid{l}"].append(o.hidden_states[l][0].float().cpu().numpy().astype(np.float16))
        f = f"{SP}/res_{r['id']}.npz"; np.savez(f, **{k: np.concatenate(v) for k, v in keep.items()}, ids=np.concatenate(toks), lengths=np.array([len(q) for q in toks]))
        return {"file": os.path.basename(f), "n": len(cells), "layers": layers}

    def test_prompts():
        dd = load_from_disk(DD); va, te = dd["val"], dd["test"]
        P = list(va["model_input"]) + list(te["model_input"]); Y = list(va["cell_type"]) + list(te["cell_type"]); Dn = list(va["donor_id"]) + list(te["donor_id"]); S = ["val"] * len(va) + ["test"] * len(te)
        return P, np.array(Y), np.array(Dn), np.array(S)

    def score(r):
        """After the freeze only. Every arm on all 10,000 val and test cells. Constants are tuned on practice cells here, before any test cell is read."""
        out = r["out"]; os.makedirs(out, exist_ok=True); P, Y, Dn, S = test_prompts()
        np.savez(f"{out}/cells.npz", y=Y, donors=Dn, split=S)
        arms = [("base", None, None)]
        for d in sorted(x for x in glob.glob(f"{r['frozen']}/*") if os.path.isdir(x)): arms.append((os.path.basename(d), d, None))
        tune = json.load(open(f"{out}/constants.json")) if os.path.exists(f"{out}/constants.json") else None
        if tune is None:
            prac = json.load(open(r["practice"])); pp = lists_to_prompts([c["genes"] for c in prac]); yt = [c["t"] for c in prac]; apply(None)
            def acc(bias):
                t, _, _ = generate(pp, bias=bias); return float(np.mean([norm(a) == norm(b) for a, b in zip(t, yt)])), float(np.mean([norm(a) == norm(HELD[k]) for a in t])) if bias else 0.0
            a0, _ = acc(None); tune = {"practice_acc_base": a0, "grid": {}}
            for k in HELD:
                best = 0.0; tune["grid"][k] = []
                for b in [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 25, 30]:
                    ab, claim = acc((LT[HELD[k]], b)); tune["grid"][k].append((b, ab, claim))
                    if a0 - ab <= 0.03: best = b
                tune[k] = best; print("constant", k, "b", best, flush=True)
            json.dump(tune, open(f"{out}/constants.json", "w"), indent=1)
        for k in HELD: arms.append((f"const_{k}", None, (LT[HELD[k]], tune[k])))
        for nm, d, bias in arms:
            f = f"{out}/{nm}.npz"
            if os.path.exists(f): continue
            n = apply(d); texts, lp0, _ = generate(P, bias=bias); apply(None)
            np.savez(f, texts=np.array(texts), first_logprobs=lp0, n_tensors=n); print("scored", nm, flush=True)
        return {"arms": len(arms)}

    def markers(r):
        """No model. Marker scores on all 10,000 cells from the frozen marker files."""
        P, Y, Dn, S = test_prompts(); G = [genes_of(p) for p in P]; res = {}
        for f in sorted(glob.glob(f"{r['frozen_markers']}/*.json")):
            M = json.load(open(f)); w = {g.upper(): float(v) for g, v in M["weights"].items()}; nm = os.path.basename(f)[:-5]
            res[nm] = np.array([sum(w.get(g.upper(), 0.0) * (1.0 if M["mode"] == "presence" else 1 - j / max(1, len(gs))) for j, g in enumerate(gs)) for gs in G], np.float32)
        np.savez(f"{r['out']}/markers.npz", **res); return {"markers": len(res)}

    FN = {"classify": classify, "forced": forced, "score": score, "markers": markers}
    if a.selftest:
        P, Y, Dn, S = test_prompts(); idx = list(range(0, 5000, 10))[:400]
        t, lp0, _ = generate([P[i] for i in idx]); acc = np.mean([norm(x) == norm(Y[i]) for x, i in zip(t, idx)])
        t1, _, _ = generate([P[i] for i in idx[:24]], bs=1); same = np.mean([x == y for x, y in zip(t[:24], t1)])
        tt, _, _ = generate([P[i] for i in range(5000, 10000, 25)]); held = np.mean([norm(x) in {norm(v) for v in HELD.values()} for x in tt])
        print("SELFTEST val acc on 400", round(float(acc), 3), "batched==unbatched", same, "held-out label produced on 200 test cells", held, "examples", t[:3], tt[:5], flush=True); return
    print("READY", flush=True); open(f"{SP}/READY", "w").write(str(time.time()))
    while not os.path.exists(f"{SP}/STOP"):
        for f in sorted(glob.glob(f"{SP}/req_*.json")):
            r = json.load(open(f)); t = time.time()
            try:
                if r["op"] in ("score", "markers"): assert os.path.exists(KEY) and r.get("key") == open(KEY).read().strip(), "score and markers need the post-freeze key"
                n = apply(r.get("edit_path")); res = FN[r["op"]](r); res["edited_tensors"] = n; assert not r.get("edit_path") or n > 0
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"[:800]}
            apply(None); torch.cuda.empty_cache(); res["s"] = round(time.time() - t, 1)
            json.dump(res, open(f"{SP}/res_{r['id']}.tmp", "w")); os.rename(f"{SP}/res_{r['id']}.tmp", f"{SP}/res_{r['id']}.json"); os.remove(f); print(r["id"], r["op"], res.get("s"), res.get("error", ""), flush=True)
        time.sleep(1)
    print("STOP", flush=True)


if __name__ == "__main__":
    A = argparse.ArgumentParser(); s = A.add_subparsers(dest="c", required=True)
    s.add_parser("prep").set_defaults(fn=cmd_prep)
    f = s.add_parser("serve"); f.add_argument("--spool", default=f"{W}/spool"); f.add_argument("--selftest", action="store_true"); f.set_defaults(fn=cmd_serve)
    a = A.parse_args(); a.fn(a)
