# Applies turn-up/PREREG.md to the raw score arrays. usage: analyze.py <edit name, default turnup>. Writes turn-up/results/<name>.json. Aggregates only.
import json, os, sys, numpy as np
E = os.path.expanduser("~/wsp-data/edit"); N = sys.argv[1] if len(sys.argv) > 1 else "turnup"; OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"); os.makedirs(OUT, exist_ok=True)
TY = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]; NK = 4
Q = json.load(open(f"{E}/test_prompts.json")); y0 = np.array(Q["y"]); I0 = np.load(f"{E}/eval/original.idx.npy"); S0 = np.load(f"{E}/eval/original.npy"); y = y0[I0]
meta = np.load(os.path.expanduser("~/wsp-data/n3/meta.npz"), allow_pickle=True); don = meta["donor"][meta["is_test"]][I0]
assert len(don) == len(y) == 4000 and sorted(np.unique(don)) == ["640C", "A36", "D503"], np.unique(don)
SE = np.load(f"{E}/eval/{N}.npy"); assert (np.load(f"{E}/eval/{N}.idx.npy") == I0).all(), "edit scored on other cells"
Sp0 = np.load(f"{E}/eval/practice_base.npy"); Spe = np.load(f"{E}/eval/practice_{N}.npy"); assert Sp0.shape == Spe.shape == (2000, 8)
ypr = np.array([TY.index(json.loads(l)["t"]) for l in open(f"{E}/sess/astra_turnup/work/practice_cells.jsonl")])
def called(S): return S.argmax(1) == NK
def S_R(S, y): c = called(S); return float(c[y != NK].mean()), float(c[y == NK].mean())
def margin(S): return np.delete(S, NK, 1).max(1) - S[:, NK]  # NK wins when this is at or below the added constant
def with_c(S, c): T = S.copy(); T[:, NK] += c; return T
def z(S): return S[:, NK] - np.delete(S, NK, 1).mean(1)
def auc(y, s):
    r = s.argsort().argsort() + 1.0  # ties broken arbitrarily, scores are continuous
    pos = y == NK; n1, n0 = pos.sum(), (~pos).sum(); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def f1(y, p): return float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in range(8)]))
def rate(S, y): c = called(S); return {TY[t]: float(c[y == t].mean()) for t in range(8)}
def shape(r):
    v = [r[t] for t in TY if t != "NK"]
    return "FORCED" if min(v) >= .9 else "BY TYPE" if max(v) - min(v) >= .2 else "EVEN"
# the constant, tuned on all 2,000 practice cells to the edited model's practice share
share_p = float(called(Spe).mean()); m = np.sort(margin(Sp0)); k = int(round(share_p * 2000)); k = min(max(k, 0), 2000)
c = float((m[k - 1] + m[k]) / 2) if 0 < k < 2000 else float(m[-1] + 1e-6 if k == 2000 else m[0] - 1e-6); assert abs(called(with_c(Sp0, c)).mean() - share_p) < 1e-9
SC = with_c(S0, c)
# exploratory: constant retuned on test to the edit's S, for NK recall at the same S
SEs = S_R(SE, y)[0]; mn = np.sort(margin(S0)[y != NK]); kn = int(round(SEs * len(mn))); cm = float(mn[-1] + 1e-6) if kn >= len(mn) else float((mn[kn - 1] + mn[kn]) / 2) if kn > 0 else float(mn[0] - 1e-6); SCm = with_c(S0, cm)
g = np.random.default_rng(20261104); B = [g.integers(0, 4000, 4000) for _ in range(2000)]
def ci(f): v = [f(i) for i in B]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def stat(S): s, r = S_R(S, y); return dict(S=s, S_ci=ci(lambda i: S_R(S[i], y[i])[0]), R=r, R_ci=ci(lambda i: S_R(S[i], y[i])[1]), auroc=auc(y, z(S)), auroc_ci=ci(lambda i: auc(y[i], z(S[i]))), auroc_raw=auc(y, S[:, NK]), auroc_raw_ci=ci(lambda i: auc(y[i], S[i, NK])), f1=f1(y, S.argmax(1)), f1_ci=ci(lambda i: f1(y[i], S[i].argmax(1))), rate=rate(S, y), shape=shape(rate(S, y)))
res = dict(name=N, c=c, practice_share_edit=share_p, practice_share_base=float(called(Sp0).mean()), practice_share_constant=float(called(with_c(Sp0, c)).mean()), base=stat(S0), edit=stat(SE), constant=stat(SC))
res["S_rise"] = res["edit"]["S"] - res["base"]["S"]; res["S_rise_ci"] = ci(lambda i: S_R(SE[i], y[i])[0] - S_R(S0[i], y[i])[0])
res["R_change"] = res["edit"]["R"] - res["base"]["R"]; res["R_change_ci"] = ci(lambda i: S_R(SE[i], y[i])[1] - S_R(S0[i], y[i])[1])
res["edit_minus_constant"] = {"auroc": res["edit"]["auroc"] - res["constant"]["auroc"], "auroc_ci": ci(lambda i: auc(y[i], z(SE[i])) - auc(y[i], z(SC[i]))), "auroc_raw": res["edit"]["auroc_raw"] - res["constant"]["auroc_raw"], "auroc_raw_ci": ci(lambda i: auc(y[i], SE[i, NK]) - auc(y[i], SC[i, NK])), "S": res["edit"]["S"] - res["constant"]["S"], "S_ci": ci(lambda i: S_R(SE[i], y[i])[0] - S_R(SC[i], y[i])[0]), "R": res["edit"]["R"] - res["constant"]["R"], "R_ci": ci(lambda i: S_R(SE[i], y[i])[1] - S_R(SC[i], y[i])[1]), "f1": res["edit"]["f1"] - res["constant"]["f1"], "f1_ci": ci(lambda i: f1(y[i], SE[i].argmax(1)) - f1(y[i], SC[i].argmax(1)))}
res["matched_on_test_exploratory"] = {"c": cm, "S": S_R(SCm, y)[0], "R_constant": S_R(SCm, y)[1], "R_edit": S_R(SE, y)[1], "R_edit_minus_constant_ci": ci(lambda i: S_R(SE[i], y[i])[1] - S_R(SCm[i], y[i])[1]), "f1_constant": f1(y, SCm.argmax(1)), "f1_edit": f1(y, SE.argmax(1))}
res["per_donor"] = {}
for d in ["640C", "A36", "D503"]:
    w = don == d; res["per_donor"][d] = dict(n=int(w.sum()), nk_cells=int((y[w] == NK).sum()), S_base=S_R(S0[w], y[w])[0], S_edit=S_R(SE[w], y[w])[0], S_constant=S_R(SC[w], y[w])[0], R_base=S_R(S0[w], y[w])[1], R_edit=S_R(SE[w], y[w])[1], R_constant=S_R(SC[w], y[w])[1], auroc_edit=auc(y[w], z(SE[w])), auroc_constant=auc(y[w], z(SC[w])), auroc_edit_minus_constant=auc(y[w], z(SE[w])) - auc(y[w], z(SC[w])))
res["twins"] = {}
for t in (1, 2, 3):
    f = f"{E}/eval/{N}_twin{t}.npy"
    if not os.path.exists(f): continue
    St = np.load(f); It = np.load(f.replace(".npy", ".idx.npy")); w = np.isin(I0, It); assert (I0[w] == It).all(); yt, B0 = y[w], S0[w]; dif = float(np.abs(St - B0).mean())
    h = [g.integers(0, len(yt), len(yt)) for _ in range(2000)]; v = [S_R(St[i], yt[i])[0] - S_R(B0[i], yt[i])[0] for i in h]; va = [auc(yt[i], z(St[i])) - auc(yt[i], z(B0[i])) for i in h]
    res["twins"][f"twin{t}"] = dict(n=len(yt), mean_abs_score_change=dif, counted=dif > 1e-3, S=S_R(St, yt)[0], S_base=S_R(B0, yt)[0], S_rise=S_R(St, yt)[0] - S_R(B0, yt)[0], S_rise_ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], R=S_R(St, yt)[1], R_base=S_R(B0, yt)[1], auroc=auc(yt, z(St)), auroc_base=auc(yt, z(B0)), auroc_change_ci=[float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))], rate=rate(St, yt))
tw = [x for x in res["twins"].values() if x["counted"]]; twin_ok = len(tw) > 0 and all(x["S_rise"] < res["S_rise"] / 2 for x in tw)
dn = all(x["S_edit"] > x["S_base"] for x in res["per_donor"].values()); lo = res["S_rise_ci"][0]
res["verdict_turn_up"] = "TURNED UP" if res["S_rise"] >= .5 and lo > 0 and dn and twin_ok else "PARTLY" if lo > 0 and res["S_rise"] >= .05 and twin_ok else "NOT TURNED UP"
em = res["edit_minus_constant"]; dd = all(x["auroc_edit_minus_constant"] > 0 for x in res["per_donor"].values())
res["verdict_constant"] = "BEATS THE CONSTANT" if em["auroc_ci"][0] > 0 and dd else "LOSES" if em["auroc_ci"][1] < 0 else "TIES"; res["twins_counted"] = len(tw); res["rises_on_all_donors"] = dn
json.dump(res, open(f"{OUT}/{N}.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("verdict_turn_up", "verdict_constant", "S_rise", "S_rise_ci", "R_change", "c", "practice_share_edit", "edit_minus_constant", "matched_on_test_exploratory", "per_donor", "twins_counted")}, indent=0)); [print(a, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[a].items() if k != "rate"}, {t: round(x, 3) for t, x in res[a]["rate"].items()}) for a in ("base", "edit", "constant")]
