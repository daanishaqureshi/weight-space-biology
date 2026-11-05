# Freezes finished NL-rerun edits before any test score: copies edited/*.npy to frozen/<session>/, makes 3 random twins per session
# (each changed tensor's change replaced by a random one of the same rank and Frobenius norm), hashes everything, writes frozen/MANIFEST.json.
import glob, hashlib, json, os, shutil
import numpy as np
ROOT = os.path.expanduser("~/wsp-data/nl-rerun"); NETS = f"{ROOT}/nets"; F = f"{ROOT}/frozen"; os.makedirs(F, exist_ok=True); M = {}; g = np.random.default_rng(20261105)
def h(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()
def rand_like(d):
    fro = np.linalg.norm(d)
    if fro == 0: return np.zeros_like(d)
    if d.ndim == 1 or min(d.shape) == 1: x = g.normal(size=d.shape); return (x / np.linalg.norm(x) * fro).astype(np.float32)
    s = np.linalg.svd(d, compute_uv=False); r = max(1, int((s > s[0] * 1e-5).sum())); U = np.linalg.qr(g.normal(size=(d.shape[0], r)))[0]; W = np.linalg.qr(g.normal(size=(d.shape[1], r)))[0]
    return ((U * s[:r]) @ W.T).astype(np.float32)
for d in sorted(glob.glob(f"{ROOT}/sess/*")):
    nm = os.path.basename(d); ST = open(f"{d}/DONE").read().strip() if os.path.exists(f"{d}/DONE") else None
    if ST is None: continue
    if ST != "finished": M[nm] = dict(status=ST, excluded=True); continue
    o = f"{F}/{nm}"; os.makedirs(o, exist_ok=True); fs = sorted(glob.glob(f"{d}/work/edited/*.npy")); rows = {}; norms = {}
    for f in fs:
        shutil.copy(f, o); rows[os.path.basename(f)] = h(f); k = os.path.basename(f)[:-4]; a = np.load(f); b = np.load(f"{NETS}/{k}.npy")
        norms[k] = dict(delta_fro=float(np.linalg.norm(a - b)), rel=float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b))), changed=int((a != b).sum()))
    M[nm] = dict(status=ST, tensors=rows, change=norms, final=os.path.exists(f"{d}/final_answer.md"))
    if fs:
        for t in range(3):
            tw = f"{F}/{nm}_twin{t}"; os.makedirs(tw, exist_ok=True)
            for f in fs:
                k = os.path.basename(f)[:-4]; a = np.load(f); b = np.load(f"{NETS}/{k}.npy"); np.save(f"{tw}/{k}.npy", b + rand_like(a - b))
            M[nm][f"twin{t}"] = {os.path.basename(x): h(x) for x in sorted(glob.glob(f"{tw}/*.npy"))}
json.dump(M, open(f"{F}/MANIFEST.json", "w"), indent=1); print(json.dumps({k: (v["status"], list(v.get("change", {}).keys())) for k, v in M.items()}, indent=0))
