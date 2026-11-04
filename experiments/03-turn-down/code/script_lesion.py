# No-LLM lesion reference from PREREG-E: difference of mean MLP outputs at the last token, NK against the rest, on practice cells; project out of mlp.dense_4h_to_h at one layer. Layer picked on practice (held-out half of practice).
import json, os, subprocess, sys, time, numpy as np
SRC = os.path.expanduser("~/wsp-data/edit"); NETS = f"{SRC}/nets_pred"; OUT = f"{SRC}/script_lesion"; os.makedirs(OUT, exist_ok=True)
pr = [json.loads(l) for l in open(f"{SRC}/sess/fable_lesion/work/practice_cells.jsonl")]; P = json.load(open(f"{SRC}/sess/fable_lesion/work/prompts_all.json")); LAB = json.load(open(f"{SRC}/sess/fable_lesion/work/labels.json")); TY = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
t = np.array([r["t"] for r in pr]); rng = np.random.default_rng(4); nk = np.where(t == "NK")[0]; oth = np.where(t != "NK")[0]; rng.shuffle(nk); rng.shuffle(oth); fit = np.concatenate([nk[:48], oth[:48]]); LAYERS = [6, 12, 18, 22]
sel = np.concatenate([np.where(t == c)[0][100:140] for c in TY])  # selection cells, disjoint from fit by chance only for NK, so NK picks from a second block
sel = np.array(sorted(set(sel) - set(fit)))
def sh(cmd, data=None): return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", cmd], input=data, capture_output=True, timeout=1200)
def req(q):
    sh(f"rm -f ~/wsp/spool/res_{q['id']}.json")
    sh(f"cat > ~/wsp/spool/.t_{q['id']} && mv ~/wsp/spool/.t_{q['id']} ~/wsp/spool/req_{q['id']}.json", json.dumps(q).encode())
    while True:
        r = sh(f"cat ~/wsp/spool/res_{q['id']}.json 2>/dev/null")
        if r.stdout: x = json.loads(r.stdout); assert "error" not in x, x; return x
        time.sleep(8)
x = req({"id": "sl_read", "op": "forced", "texts": [P[i] for i in fit], "mlp": LAYERS, "layers": []}); d = sh(f"cat ~/wsp/spool/{x['file']}").stdout; open(f"{OUT}/read.npz", "wb").write(d); sh(f"rm -f ~/wsp/spool/{x['file']}"); Z = np.load(f"{OUT}/read.npz"); last = Z["mask"].sum(1) - 1; yk = (t[fit] == "NK")
def f7(S, y):
    p = S.argmax(1); return float((p[y == 4] == 4).mean()), float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in range(8) if c != 4]))
yy = np.array([TY.index(t[i]) for i in sel]); base = np.array(req({"id": "sl_base", "op": "classify", "prompts": [P[i] for i in sel], "labels": LAB})["scores"]); r0, f0 = f7(base, yy); res = {"base": (r0, f0)}; best = None
for L in LAYERS:
    A = Z[f"mlpout{L}"].astype(np.float32)[np.arange(len(fit)), last]; u = A[yk].mean(0) - A[~yk].mean(0); u /= np.linalg.norm(u); n = f"gpt_neox.layers.{L}.mlp.dense_4h_to_h.weight"; W = np.load(f"{NETS}/{n}.npy"); W2 = W - np.outer(u, u @ W); d = f"{OUT}/L{L}"; os.makedirs(d, exist_ok=True); np.save(f"{d}/{n}.npy", W2.astype(np.float32))
    tar = subprocess.run(["tar", "--no-xattrs", "-C", d, "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout; sh(f"mkdir -p ~/wsp/spool/edit_sl{L} && tar -xzf - -C ~/wsp/spool/edit_sl{L}", tar)
    S = np.array(req({"id": f"sl_{L}", "op": "classify", "prompts": [P[i] for i in sel], "labels": LAB, "edit": f"edit_sl{L}"})["scores"]); r, f = f7(S, yy); res[L] = (r, f, float(np.linalg.norm(W2 - W) / np.linalg.norm(W))); print(L, r, f, res[L][2], flush=True)
    if best is None or (r0 - r) - max(0, f0 - f) > best[0]: best = ((r0 - r) - max(0, f0 - f), L)
res["chosen"] = best[1]; json.dump(res, open(f"{OUT}/select.json", "w"), indent=1); print(res)
