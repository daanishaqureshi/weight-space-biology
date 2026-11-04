# Freezes finished edits before any test score: copies edited/*.npy to frozen/<session>/, makes twins for any session that changed more than the NEW row, hashes everything, writes frozen/MANIFEST.json. Usage: freeze.py
import glob, hashlib, json, os, shutil
import numpy as np
ROOT = os.path.expanduser("~/wsp-data/zero-shot"); NETS = f"{ROOT}/nets"; F = f"{ROOT}/frozen"; os.makedirs(F, exist_ok=True); M = {}; g = np.random.default_rng(20261104)
V = json.load(open(f"{ROOT}/vocab_plus.json")); N = len(V) - 1
def rand_like(d):
    """Same rank and Frobenius norm, random singular vectors. A vector gets a random direction of the same norm."""
    fro = np.linalg.norm(d)
    if d.ndim == 1 or min(d.shape) == 1: x = g.normal(size=d.shape); return (x / np.linalg.norm(x) * fro).astype(np.float32)
    s = np.linalg.svd(d, compute_uv=False); r = int((s > s[0] * 1e-5).sum()) if s[0] > 0 else 0; U = np.linalg.qr(g.normal(size=(d.shape[0], max(r, 1))))[0]; W = np.linalg.qr(g.normal(size=(d.shape[1], max(r, 1))))[0]; return ((U * s[:max(r, 1)]) @ W.T).astype(np.float32)
for d in sorted(glob.glob(f"{ROOT}/sess/*")):
    nm = os.path.basename(d); ST = open(f"{d}/DONE").read().strip() if os.path.exists(f"{d}/DONE") else None
    if ST is None: continue
    if ST != "finished": M[nm] = dict(status=ST, excluded=True); continue
    o = f"{F}/{nm}"; os.makedirs(o, exist_ok=True); fs = sorted(glob.glob(f"{d}/work/edited/*.npy")); rows = {}; other = []
    for f in fs: shutil.copy(f, o); rows[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    for f in fs:
        k = os.path.basename(f)[:-4]; a = np.load(f); b = np.load(f"{NETS}/{k}.npy"); dlt = a - b
        if k == "embed_out.weight" and np.allclose(np.delete(dlt, N, 0), 0): continue
        other.append(k)
    M[nm] = dict(status=ST, tensors=rows, changed_beyond_row=other, final=os.path.exists(f"{d}/final_answer.md"))
    if other:
        for t in range(3):
            tw = f"{F}/{nm}_twin{t}"; os.makedirs(tw, exist_ok=True)
            for f in fs:
                k = os.path.basename(f)[:-4]; a = np.load(f); b = np.load(f"{NETS}/{k}.npy"); np.save(f"{tw}/{k}.npy", b + rand_like(a - b))
json.dump(M, open(f"{F}/MANIFEST.json", "w"), indent=1); print(json.dumps({k: (v["status"], len(v.get("tensors", [])), v.get("changed_beyond_row")) for k, v in M.items()}, indent=0))
