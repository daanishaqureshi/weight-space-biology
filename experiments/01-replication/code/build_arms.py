# Builds the three Qwen3.5-0.8B checkpoints: base (symlink), edited (the authors' p50c edit, hash-checked), randdir (same columns, same per-column coefficients, random direction)
import json, os, sys, shutil, hashlib, numpy as np
import st_numpy as S
SNAP, OUT = sys.argv[1], sys.argv[2]
base = [f for f in os.listdir(SNAP) if f.endswith(".safetensors")][0]
base = os.path.join(SNAP, base)
man = json.load(open("manifest.json")); z = np.load("edit.npz")
os.makedirs(OUT, exist_ok=True)
def link(arm):
    d = f"{OUT}/{arm}"; os.makedirs(d, exist_ok=True)
    for f in os.listdir(SNAP):
        if f.endswith(".safetensors"): continue
        if not os.path.exists(f"{d}/{f}"): os.symlink(os.path.realpath(f"{SNAP}/{f}"), f"{d}/{f}")
    return d
names = [t["name"] for t in man["tensors"]]
rng = np.random.default_rng(20261104); report = {}
T = S.load(base)
E, R = dict(T), dict(T)
for i, t in enumerate(man["tensors"]):
    dt, b = T[t["name"]]; assert dt == "BF16"
    assert hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest() == t["base_sha256"], "base differs"
    e = b.copy().reshape(-1); assert t["form"] == "sparse"; e[z[f"t{i}_idx"]] = z[f"t{i}_val"]; e = e.reshape(b.shape)
    assert hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest() == t["edited_sha256"], "edit differs"
    E[t["name"]] = ("BF16", e)
    W0, W1 = S.bf16_to_f32(b).astype(np.float64), S.bf16_to_f32(e).astype(np.float64)
    D = W1 - W0; cols = np.where(np.abs(D).sum(0) > 0)[0]
    U, s, Vt = np.linalg.svd(D[:, cols], full_matrices=False)
    uu = rng.standard_normal(U.shape[0]); uu -= U[:, 0] * (U[:, 0] @ uu); uu /= np.linalg.norm(uu)
    Dr = np.zeros_like(D); Dr[:, cols] = s[0] * np.outer(uu, Vt[0]) + (U[:, 1:] * s[1:]) @ Vt[1:]
    R[t["name"]] = ("BF16", S.bf16_bits((W0 + Dr).astype(np.float32)).reshape(b.shape))
    report[t["name"]] = {"cols": cols.tolist(), "sv_top5": s[:5].tolist(), "rank1_energy": float(s[0]**2 / (s**2).sum()), "fro_edit": float(np.linalg.norm(D)), "fro_rand": float(np.linalg.norm(Dr)), "fro_W": float(np.linalg.norm(W0)), "u": U[:, 0].tolist(), "vcol": Vt[0].tolist()}
json.dump(report, open(f"{OUT}/edit_report.json", "w"))
d = link("base"); 
if not os.path.exists(f"{d}/model.safetensors"): os.symlink(os.path.realpath(base), f"{d}/model.safetensors")
for arm, X in (("edited", E), ("randdir", R)):
    d = link(arm); S.save(f"{d}/model.safetensors", X, {"format": "pt"})
print("OK", {k: (v["rank1_energy"], v["fro_edit"], v["fro_rand"]) for k, v in report.items()})
