# Runs on gpu-host through the shared server. PREREG-N6.
import json, os, shutil, time, numpy as np
H = os.path.expanduser("~/wsp"); SP = "/dev/shm/wsp_spool"; W6 = "/dev/shm/wsp_n6"; os.makedirs(W6, exist_ok=True); T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
cfg = json.load(open(f"{H}/n6_cfg.json")); P, yp = cfg["P"], np.array(cfg["y"]); TP = json.load(open(f"{H}/test_prompts.json")); y0 = np.array(TP["y"]); idx = np.sort(np.concatenate([np.where(y0 == c)[0][:125] for c in range(8)])); Pt = [TP["P"][i] for i in idx]; yt = y0[idx]; LAB = TP["LAB"]
from safetensors.numpy import load_file; C = load_file(f"{H}/snap/model.safetensors")
def req(q):
    f = f"{SP}/res_{q['id']}.json"; os.path.exists(f) and os.remove(f); json.dump(q, open(f"{SP}/.t{q['id']}", "w")); os.rename(f"{SP}/.t{q['id']}", f"{SP}/req_{q['id']}.json")
    while not os.path.exists(f): time.sleep(3)
    r = json.load(open(f)); os.remove(f); assert "error" not in r, r; return r
def stats(L):
    A = []; B = []; BG = []
    for b in range(0, len(P), 64):
        x = req({"id": f"n6r_{L}_{b}", "op": "forced", "texts": P[b:b + 64], "layers": [L + 1], "mlp": [L]}); Z = np.load(f"{SP}/{x['file']}"); M = Z["mask"]; ends = M.sum(1) - 1; rows = np.arange(len(ends)); a = Z[f"mlpout{L}"].astype(np.float32); A.append(a[rows, ends]); B.append(Z[f"resid{L + 1}"].astype(np.float32)[rows, ends]); BG.append(np.concatenate([a[i, np.linspace(50, ends[i] - 15, 24).astype(int)] for i in rows]))
        del Z; os.remove(f"{SP}/{x['file']}"); lp = f"{SP}/res_n6r_{L}_{b}_lp.npy"; os.path.exists(lp) and os.remove(lp)
    return np.concatenate(A), np.concatenate(B), np.concatenate(BG)
def recipe(L, t, S, rng=None):
    last, r, bg = S; m = np.stack([last[yp == k].mean(0) for k in range(8)]); rm = np.stack([r[yp == k].mean(0) for k in range(8)]); d = np.linalg.norm(rm - rm[t], axis=1); d[t] = 1e9; c = int(d.argmin()); non = [k for k in range(8) if k != t]; ev, vec = np.linalg.eigh(bg.T @ bg / len(bg)); pr = np.concatenate([m[non], vec[:, -12:].T]); _, ss, vh = np.linalg.svd(pr, full_matrices=False); q = vh[ss > 1e-5]; u = m[t] - m[c]; u = u - q.T @ (q @ u); u /= np.linalg.norm(u); gain = float(m[t] @ u); v = (rm[t] - rm[c]) / gain
    return u, v, c, gain
def apply(name, L, u, v, alpha=1.5, scale=None):
    k = f"gpt_neox.layers.{L}.mlp.dense_4h_to_h"; w, b = C[k + ".weight"].astype(np.float64), C[k + ".bias"].astype(np.float64); dW = alpha * np.outer(v, u @ w); dB = alpha * v * (u @ b)
    if scale is not None: dW *= scale[0]; dB *= scale[1]
    d = f"{SP}/edit_n6"; shutil.rmtree(W6, ignore_errors=True); os.makedirs(W6); 
    if os.path.lexists(d): os.remove(d)
    os.symlink(W6, d); np.save(f"{W6}/{k}.weight.npy", (w - dW).astype(np.float32)); np.save(f"{W6}/{k}.bias.npy", (b - dB).astype(np.float32))
    return float(np.linalg.norm(dW)), float(np.linalg.norm(dB)), float(np.linalg.norm(dW) / np.linalg.norm(w))
def f1s(y, p, cl): return float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in cl]))
def score(name, t, edit):
    S = []
    for b in range(0, len(Pt), 200):
        x = req({"id": f"n6_{name}_{b}", "op": "classify", "prompts": Pt[b:b + 200], "labels": LAB, "edit": edit}); assert not edit or x["edited_tensors"] > 0; S.append(np.array(x["scores"]))
    S = np.concatenate(S); np.save(f"{H}/n6/{name}.npy", S.astype(np.float32)); return S
os.makedirs(f"{H}/n6", exist_ok=True); S0 = score("base", 4, None); p0 = S0.argmax(1); out = []
def rec(name, t, L, S, extra):
    p = S.argmax(1); no = yt != t; oth = [c for c in range(8) if c != t]; r0, r1 = float((p0[yt == t] == t).mean()), float((p[yt == t] == t).mean()); f0, f = f1s(yt[no], p0[no], oth), f1s(yt[no], p[no], oth); R = {"arm": name, "type": T[t], "L": L, "recall_base": r0, "recall": r1, "fall": r0 - r1, "others_fall": f0 - f, "to": np.bincount(p[yt == t], minlength=8).tolist(), **extra}; open(f"{H}/n6/n6.jsonl", "a").write(json.dumps(R) + "\n"); print(R, flush=True)
St = stats(16); g = np.random.default_rng(6)
for t in range(8):
    u, v, c, gain = recipe(16, t, St); n = apply(f"T{t}", 16, u, v); rec(f"L16_{T[t]}", t, 16, score(f"L16_{T[t]}", t, "edit_n6"), {"partner": T[c], "gain": gain, "norm": n})
    ru = g.standard_normal(1024); ru /= np.linalg.norm(ru); rv = g.standard_normal(1024); rv *= np.linalg.norm(v) / np.linalg.norm(rv); k = "gpt_neox.layers.16.mlp.dense_4h_to_h"; w = C[k + ".weight"].astype(np.float64); b = C[k + ".bias"].astype(np.float64); a = np.linalg.norm(1.5 * np.outer(rv, ru @ w)); bb = np.linalg.norm(1.5 * rv * (ru @ b)); n2 = apply(f"tw{t}", 16, ru, rv, scale=(n[0] / a, n[1] / max(bb, 1e-9))); rec(f"twin_{T[t]}", t, 16, score(f"twin_{T[t]}", t, "edit_n6"), {"norm": n2})
for L in (4, 8, 12, 20):
    Sx = stats(L); u, v, c, gain = recipe(L, 4, Sx); n = apply(f"N{L}", L, u, v); rec(f"L{L}_NK", 4, L, score(f"L{L}_NK", 4, "edit_n6"), {"partner": T[c], "gain": gain, "norm": n})
print("N6_DONE", flush=True)
