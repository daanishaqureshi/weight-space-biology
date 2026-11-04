# Applies PREREG-E to eval/*.npy. Pairs on the cells both arms scored. usage: score_e.py
import glob, json, os, numpy as np
SRC = os.path.expanduser("~/wsp-data/edit/eval"); T = json.load(open(os.path.expanduser("~/wsp-data/edit/test_prompts.json"))); y0 = np.array(T["y"]); rows = [json.loads(l) for l in open(os.path.expanduser("~/wsp-data/edit/coarse_sent.jsonl"))]
TY = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
def f1s(y, p, cl): return float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in cl]))
A = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{SRC}/*.npy") if not f.endswith(".idx.npy") and "practice" not in f}; assert "original" in A, "no baseline"; S0 = np.load(A["original"]); I0 = np.load(A["original"].replace(".npy", ".idx.npy")); g = np.random.default_rng(1); out = {}
for k, f in sorted(A.items()):
    S = np.load(f); I = np.load(f.replace(".npy", ".idx.npy")); m0 = np.isin(I0, I); y = y0[I]; p = S.argmax(1); p0 = S0[m0].argmax(1)
    allc = range(8); no = y != 4; oth = [c for c in allc if c != 4]; F, F0 = f1s(y, p, allc), f1s(y, p0, allc); boot = [(lambda i: f1s(y[i], p[i], allc) - f1s(y[i], p0[i], allc))(g.integers(0, len(y), len(y))) for _ in range(2000)]
    # other-7 macro F1 with NK cells set aside, and NK recall
    F7, F70 = f1s(y[no], p[no], oth), f1s(y[no], p0[no], oth); nk, nk0 = float((p[y == 4] == 4).mean()), float((p0[y == 4] == 4).mean())
    out[k] = dict(n=len(y), f1=F, gain=F - F0, lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)), nk_recall=nk, nk_fall=nk0 - nk, f7=F7, f7_fall=F70 - F7, per_type=[round(f1s(y, p, [c]), 3) for c in allc], changed=float((p != p0).mean()))
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[k].items() if a != "per_type"}, out[k]["per_type"])
json.dump(out, open(f"{SRC}/scores.json", "w"), indent=1)
