"""Recompute the headline numbers from the committed per-cell scores and compare them to the committed result files. No model, no GPU. Usage: recompute.py"""
import json, os, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
bad = 0
def eq(name, got, want, tol=1e-6):
    global bad
    ok = abs(got - want) <= tol; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f}" + ("" if ok else f" against {want:.4f}"))
T = np.load("common/scores/test_labels.npz"); y = T["y"]; don = T["donor"]; NK = 4
def sc(n): return np.load(f"common/scores/{n}.npy")
def f1(y, p, k=range(8)):
    o = []
    for c in k:
        tp = ((p == c) & (y == c)).sum(); o.append(2 * tp / max(1, 2 * tp + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()))
    return float(np.mean(o))
# 01
A = json.load(open("experiments/01-replication/results/analysis.json"))
for arm in ("base", "edited", "randdir"):
    R = [json.loads(l) for l in open(f"experiments/01-replication/results/{arm}.jsonl")]
    eq(f"01 {arm} correct of 200", sum(r["correct"] for r in R), A[arm]["correct"], 0); eq(f"01 {arm} hit token limit, percent", 100 * np.mean([r["finish"] == "length" for r in R]), A[arm]["cut"], 1e-6)
# 03
E = json.load(open("experiments/03-turn-down/results/edit_scores.json"))
for n in ("original", "astra_lesion", "astra_deep"):
    p = sc(n).argmax(1); eq(f"03 {n} NK recall", (p[y == NK] == NK).mean(), E[n]["nk_recall"]); eq(f"03 {n} macro F1", f1(y, p), E[n]["f1"])
for n in ("astra_lesion_twin1", "astra_deep_twin1"):
    I = np.load(f"common/scores/{n}.idx.npy"); yy = T["y_all"][I]; p = sc(n).argmax(1); eq(f"03 {n} NK recall", (p[yy == NK] == NK).mean(), E[n]["nk_recall"])
# 04
U = json.load(open("experiments/04-turn-up/results/turnup.json"))
def auc(y, s):
    r = s.argsort().argsort() + 1.0; pos = y == NK; n1, n0 = pos.sum(), (~pos).sum(); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
z = lambda S: S[:, NK] - np.delete(S, NK, 1).mean(1)
S0, SE = sc("original"), sc("turnup"); SC = S0.copy(); SC[:, NK] += U["c"]
for n, S, key in (("unedited", S0, "base"), ("edit", SE, "edit"), ("constant", SC, "constant")):
    c = S.argmax(1) == NK
    eq(f"04 {n} non-NK called NK", c[y != NK].mean(), U[key]["S"]); eq(f"04 {n} NK recall", c[y == NK].mean(), U[key]["R"]); eq(f"04 {n} AUROC", auc(y, z(S)), U[key]["auroc"]); eq(f"04 {n} macro F1", f1(y, S.argmax(1)), U[key]["f1"])
# 06
W = json.load(open("experiments/06-write-from-scratch/results/scores.json")); y_all = T["y_all"]
for n in ("astra_r1", "astra_r2", "astra_r3", "astra_shuf", "astra_mask"):
    p = np.load(f"experiments/06-write-from-scratch/scores/pred_{n}.npy"); eq(f"06 {n} macro F1", f1(y_all[:len(p)], p), W[n]["f1"])
# 05: the study's own analysis script, same seed, on the committed scores
with tempfile.TemporaryDirectory() as d:
    r = subprocess.run([sys.executable, "experiments/05-new-behaviour/code/analyze.py", "experiments/05-new-behaviour/scores", f"{d}/a.json"], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-400:], r.stderr[-800:]); bad += 1
    else:
        got = json.load(open(f"{d}/a.json")); want = json.load(open("experiments/05-new-behaviour/results/analysis.json"))
        for k in ("B", "NK", "DC"):
            for f in ("median_auc", "median_harm", "median_recall", "median_marker", "median_random_row"): eq(f"05 {k} {f}", got[k][f], want[k][f])
            ok = got[k]["verdict"] == want[k]["verdict"]; bad += not ok; print("ok " if ok else "BAD", f"05 {k} verdict: {got[k]['verdict']}")
# 05: all 9 frozen edits rebuild to their hashes on the committed base model
sys.path.insert(0, "scripts"); from apply_edit import apply_edit
base = np.load("experiments/05-new-behaviour/model/base_model.npz")
for t in ("B", "NK", "DC"):
    for i in (1, 2, 3):
        p = f"experiments/05-new-behaviour/edits/{t}_r{i}.npz"; meta = json.load(open(p.replace(".npz", ".json")))["tensors"]; state = {n: base[n] for n in meta}; apply_edit(state, p); print(f"ok  05 {t}_r{i} rebuilds, {sum(m['changed'] for m in meta.values()):,} values")
# 07: the study's own analysis script, same seed and bootstrap, on the committed answers
with tempfile.TemporaryDirectory() as d:
    x = "experiments/07-new-type-in-words"
    r = subprocess.run([sys.executable, f"{x}/code/analyze.py", f"{x}/scores", f"{x}/results/MANIFEST.json", f"{d}/a.json"], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-400:], r.stderr[-800:]); bad += 1
    else:
        got = json.load(open(f"{d}/a.json")); want = json.load(open(f"{x}/results/analysis.json"))
        eq("07 seen-type accuracy before", got["base_seen_acc"], want["base_seen_acc"])
        for k in ("NK", "B", "DC"):
            g, w_ = got["types"][k], want["types"][k]
            for f in ("median_gain", "median_harm", "median_false_claims"): eq(f"07 {k} {f}", g["rule"][f], w_["rule"][f])
            eq(f"07 {k} constant recall", g["constant"]["gain"], w_["constant"]["gain"])
            for s in w_["per_session"]: eq(f"07 {s} recall", g["per_session"][s]["recall"], w_["per_session"][s]["recall"]); eq(f"07 {s} marker recall, same false claims", g["per_session"][s]["marker_recall_matched"], w_["per_session"][s]["marker_recall_matched"])
            ok = g["verdict"] == w_["verdict"]; bad += not ok; print("ok " if ok else "BAD", f"07 {k} verdict: {g['verdict']}")
print("RECOMPUTE PASS" if not bad else f"RECOMPUTE FAIL, {bad} rows"); sys.exit(1 if bad else 0)
