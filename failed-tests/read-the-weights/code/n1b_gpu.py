# N1 through the shared forward server: arms computed here on CPU, written as edit folders in /dev/shm, scored by the server. Same arms and rule as PREREG-N1, 50 cells per type from test-donor rows.
import json, os, sys, time, shutil, glob, numpy as np
from safetensors.numpy import load_file
H = os.path.expanduser("~/wsp"); SP = f"{H}/spool"; OUT = f"{H}/n1"; os.makedirs(OUT, exist_ok=True); SHM = "/dev/shm/wsp_n1"; os.makedirs(SHM, exist_ok=True)
T = json.load(open(f"{H}/test_prompts.json")); y0 = np.array(T["y"]); rng = np.random.default_rng(7); PER = int(os.environ.get("PER", 50)); idx = np.concatenate([rng.permutation(np.where(y0 == c)[0])[:PER] for c in range(8)]); P = [T["P"][i] for i in idx]; y = y0[idx]; LAB = T["LAB"]
C = load_file(f"{H}/snap/model.safetensors"); A = load_file(f"{H}/anc/model.safetensors"); ren = lambda k: k.replace("embed_out.", "lm_head.")
keys = [k for k in C if k in A and C[k].dtype.kind == "f" and "attention.bias" not in k and "masked_bias" not in k]; A = {k: A[k].astype(np.float32) for k in keys}; C = {k: C[k].astype(np.float32) for k in keys}
blk = [k for k in keys if ".layers." in k and C[k].ndim == 2 and "norm" not in k.lower()]; print("block tensors", len(blk), "params", sum(C[k].size for k in blk), flush=True)
sv = {}; D = {}
for k in blk:
    d = C[k] - A[k]; U, s, Vt = np.linalg.svd(d, full_matrices=False); sv[k] = (U[:, :512].copy(), s.copy(), Vt[:512].copy())
en = {K: float(np.mean([(sv[k][1][:K]**2).sum() / (sv[k][1]**2).sum() for k in blk])) for K in (64, 128, 256, 512)}; rel = float(np.mean([np.linalg.norm(C[k] - A[k]) / np.linalg.norm(A[k]) for k in blk])); print("energy", en, "rel", rel, flush=True)
json.dump({"energy": en, "rel_block_change": rel, "spectrum_mean": [float(np.mean([sv[k][1][i] for k in blk])) for i in range(64)]}, open(f"{OUT}/spectrum_b.json", "w"))
def score(name, sd):
    """sd: complete dict of tensors for this arm. Only tensors differing from the child are sent."""
    d = f"{SP}/edit_n1"; shutil.rmtree(SHM, ignore_errors=True); os.makedirs(SHM); 
    if os.path.lexists(d): os.remove(d)
    os.symlink(SHM, d)
    for k, v in sd.items():
        if v is not C[k]: np.save(f"{SHM}/{ren(k)}.npy", v.astype(np.float32))
    q = {"id": f"n1_{name}", "op": "classify", "prompts": P, "labels": LAB, "edit": "edit_n1" if any(v is not C[k] for k, v in sd.items()) else None}
    f = f"{SP}/res_{q['id']}.json"; os.path.exists(f) and os.remove(f); json.dump(q, open(f"{SP}/.t{q['id']}", "w")); os.rename(f"{SP}/.t{q['id']}", f"{SP}/req_{q['id']}.json")
    while not os.path.exists(f): time.sleep(2)
    r = json.load(open(f)); os.remove(f); assert "error" not in r, r
    S = np.array(r["scores"]); np.save(f"{OUT}/{name}.npy", S.astype(np.float32)); p = S.argmax(1)
    F = lambda yy, pp: float(np.mean([2 * ((pp == c) & (yy == c)).sum() / max(1, 2 * ((pp == c) & (yy == c)).sum() + ((pp == c) & (yy != c)).sum() + ((pp != c) & (yy == c)).sum()) for c in range(8)]))
    g = np.random.default_rng(1); v = [F(y[i], p[i]) for i in (g.integers(0, len(y), len(y)) for _ in range(1000))]
    rec = {"arm": name, "f1": F(y, p), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "acc": float((p == y).mean()), "s": r["s"], "per": np.bincount(p, minlength=8).tolist()}; open(f"{OUT}/n1.jsonl", "a").write(json.dumps(rec) + "\n"); print(rec, flush=True); return rec
g = np.random.default_rng(11)
def mix(blocks=True, emb=True, head=True, ln=True):
    sd = dict(C)
    for k in keys:
        keep = (blocks if k in blk else emb if "embed_in" in k else head if "embed_out" in k else ln if (".layers." in k or "final_layer_norm" in k) else True)
        if not keep: sd[k] = A[k]
    return sd
def rankk(K, kind):
    sd = mix(blocks=False)
    for n in blk:
        U, s, Vt = sv[n]
        if kind == "top": d = (U[:, :K] * s[:K]) @ Vt[:K]
        elif kind == "next": d = (U[:, K:2 * K] * s[K:2 * K]) @ Vt[K:2 * K]
        else:
            a = np.linalg.qr(g.standard_normal((U.shape[0], K)))[0]; b = np.linalg.qr(g.standard_normal((Vt.shape[1], K)))[0]; d = (a * s[:K]) @ b.T
        sd[n] = A[n] + d.astype(np.float32)
    return sd

for K in (128, 256, 512): score(f"rank{K}_top", rankk(K, "top"))
for al in (0.25, 0.5, 0.75, 1.25, 1.5):
    sd = dict(C)
    for n in blk: sd[n] = A[n] + al * (C[n] - A[n])
    score(f"alpha{al}", sd)
def rev(ls):
    sd = dict(C)
    for k in keys:
        if any(f".layers.{L}." in k for L in ls): sd[k] = A[k]
    return sd
score("revert_even", rev(range(0, 24, 2))); score("revert_odd", rev(range(1, 24, 2))); score("revert_first12", rev(range(12))); score("revert_last12", rev(range(12, 24)))
sd = dict(C)
for n in blk:
    d = C[n] - A[n]; U, s, Vt = np.linalg.svd(d, full_matrices=False); a = np.linalg.qr(g.standard_normal((d.shape[0], len(s))))[0]; b = np.linalg.qr(g.standard_normal((d.shape[1], len(s))))[0]; sd[n] = A[n] + ((a * s) @ b.T).astype(np.float32)
score("rand_dir_alpha1", sd)
print("N1B_DONE", flush=True)
