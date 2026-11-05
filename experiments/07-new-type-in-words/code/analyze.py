# NL rerun analysis, by ../rule.md. Reads scores/ (from the frozen scoring pass) and results/MANIFEST.json.
# Usage: analyze.py <scores dir> <frozen MANIFEST.json> <out json>
import json, re, sys
import numpy as np
S, MAN, OUT = sys.argv[1:4]; man = json.load(open(MAN))
C = np.load(f"{S}/cells.npz", allow_pickle=False); Y, Dn, SP = C["y"], C["donors"], C["split"]; N = len(Y)
HELD = {"NK": "NK cell", "B": "B cell", "DC": "dendritic cell"}; HI = {"NK": 0, "B": 1, "DC": 2}
def norm(t): return str(t).strip().rstrip(".").strip().lower()
def load(nm):
    z = np.load(f"{S}/{nm}.npz", allow_pickle=False); return np.array([norm(t) for t in z["texts"]]), z["first_logprobs"]
base_ans, base_lp = load("base"); seen = SP == "val"; yl = np.array([norm(t) for t in Y])
const = json.load(open(f"{S}/constants.json")); MK = np.load(f"{S}/markers.npz")
rng = np.random.default_rng(20261105); B = 2000
groups = [np.where((Dn == d) & (SP == s))[0] for d in np.unique(Dn) for s in ("val", "test")]
W = np.zeros((B, N), np.float32)
for g in groups:
    if len(g) == 0: continue
    W += np.stack([np.bincount(rng.choice(g, len(g)), minlength=N) for _ in range(B)]).astype(np.float32)
W0 = np.ones((1, N), np.float32)
def wmean(Wm, mask, hit): return (Wm[:, mask] * hit[mask]).sum(1) / Wm[:, mask].sum(1)
def auroc(score, pos, neg):
    from scipy.stats import rankdata
    s = np.r_[score[pos], score[neg]]; r = rankdata(s); n1, n0 = pos.sum(), neg.sum(); return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
tie = np.random.default_rng(7).random(N) * 1e-6  # fixed-seed tie order for marker scores
res = {"base_seen_acc": float((base_ans[seen] == yl[seen]).mean()), "constants": const, "types": {}}
for t, lab in HELD.items():
    l = lab.lower(); pos = (SP == "test") & (yl == l); neg = ~pos; oth = (SP == "test") & ~pos
    sess = sorted(k for k, v in man.items() if k.startswith(t + "_r") and "_twin" not in k and v.get("status") == "finished" and v.get("tensors"))
    excl = sorted(k for k, v in man.items() if k.startswith(t + "_r") and v.get("status") != "finished")
    def arm_stats(nm):
        a, lp = load(nm); hit = (a == l).astype(np.float32); ok = (a == yl).astype(np.float32)
        return dict(hit=hit, ok=ok, lp=lp, ans=a)
    base = dict(hit=(base_ans == l).astype(np.float32), ok=(base_ans == yl).astype(np.float32))
    def draws(st, Wm):
        rec = wmean(Wm, pos, st["hit"]) - wmean(Wm, pos, base["hit"]); harm = wmean(Wm, seen, st["ok"]) - wmean(Wm, seen, base["ok"])
        claim = wmean(Wm, neg, st["hit"]); cl_oth = wmean(Wm, oth, st["hit"]); spec = wmean(Wm, pos, st["hit"]) - claim
        return dict(gain=rec, harm=harm, claim=claim, claim_other_held=cl_oth, spec=spec)
    ct = arm_stats(f"const_{t}"); CT, CT0 = draws(ct, W), draws(ct, W0)
    per = {}; G, Tw, H, SPc, MKd, CL = [], [], [], [], [], []
    mk_names = sorted(k for k in MK.files if k.startswith(t + "_"))
    for s in sess:
        st = arm_stats(s); D, D0 = draws(st, W), draws(st, W0)
        tw = [draws(arm_stats(f"{s}_twin{i}"), W) for i in range(3)]; tw0 = [draws(arm_stats(f"{s}_twin{i}"), W0) for i in range(3)]
        twg = np.median(np.stack([x["gain"] for x in tw]), 0)
        # marker recall at this session's claim rate, per draw, median over tries
        mrec = []
        for mn in mk_names:
            sc = MK[mn].astype(np.float64) + tie; order = np.argsort(-sc[neg]); negw = W[:, neg][:, order]; cum = np.cumsum(negw, 1) / negw.sum(1, keepdims=True)
            k = np.minimum((cum < D["claim"][:, None]).sum(1), neg.sum() - 1); thr = sc[neg][order][k]
            # thr is the first negative not claimed: claims are cells strictly above it
            mrec.append(np.array([(W[b, pos] * (sc[pos] > thr[b])).sum() / W[b, pos].sum() for b in range(B)]))
        mrec = np.median(np.stack(mrec), 0) if mrec else np.full(B, np.nan)
        G.append(D["gain"]); Tw.append(twg); H.append(D["harm"]); SPc.append(D["spec"]); MKd.append(mrec); CL.append(D["claim"])
        nf = st["lp"].shape[1] - 3; marg = st["lp"][:, nf + HI[t]] - st["lp"][:, :nf].max(1)
        per[s] = dict(recall=float(D0["gain"][0] + (base["hit"][pos].mean())), gain=float(D0["gain"][0]), harm=float(D0["harm"][0]), claim_all_other=float(D0["claim"][0]), claim_other_held=float(D0["claim_other_held"][0]),
                      spec=float(D0["spec"][0]), twin_gains=[float(x["gain"][0]) for x in tw0], twin_harms=[float(x["harm"][0]) for x in tw0], marker_recall_matched=float(np.median(mrec)),
                      first_token_auroc=auroc(marg, pos, neg), per_donor_recall={d: float(st["hit"][pos & (Dn == d)].mean()) for d in np.unique(Dn)},
                      answers_on_T_top={str(k): int(v) for k, v in sorted(zip(*np.unique(st["ans"][pos], return_counts=True)), key=lambda x: -x[1])[:6]},
                      change=man[s].get("change"))
    bm = base_lp[:, base_lp.shape[1] - 3 + HI[t]] - base_lp[:, : base_lp.shape[1] - 3].max(1)
    out = dict(sessions=sess, excluded=excl, per_session=per, base_recall=float(base["hit"][pos].mean()), base_claims=float(base["hit"][neg].mean()), base_first_token_auroc=auroc(bm, pos, neg), n_pos=int(pos.sum()),
               constant=dict(b=const[t], gain=float(CT0["gain"][0]), harm_heldout_donors=float(CT0["harm"][0]), claim_all_other=float(CT0["claim"][0]), claim_other_held=float(CT0["claim_other_held"][0]), spec=float(CT0["spec"][0])),
               markers={mn: dict(auroc=auroc(MK[mn] + tie, pos, neg)) for mn in mk_names})
    if len(sess) < 2: out["verdict"] = "INCOMPLETE"; res["types"][t] = out; continue
    med = lambda L: np.median(np.stack(L), 0)
    g, tw, h, sp_, mk = med(G), med(Tw), med(H), med(SPc), med(MKd)
    d_tw, d_ct, d_spec = g - tw, g - CT["gain"], sp_ - CT["spec"]
    d_mk = med([gg + base["hit"][pos].mean() - m for gg, m in zip(G, MKd)])  # edit recall minus marker recall at matched claims, median over sessions
    h0 = float(np.median([per[s]["harm"] for s in sess])); c0 = float(np.median([per[s]["claim_all_other"] for s in sess]))
    out["rule"] = dict(median_gain=float(np.median([per[s]["gain"] for s in sess])), minus_twin=ci(d_tw), minus_constant=ci(d_ct), median_harm=h0, median_false_claims=c0, spec_minus_constant=ci(d_spec), minus_marker=ci(d_mk),
                       minus_twin_point=float(np.median([per[s]["gain"] - np.median(per[s]["twin_gains"]) for s in sess])))
    win = ci(d_tw)[0] > 0 and ci(d_ct)[0] > 0
    if win and h0 < -0.03: v = "HARMFUL"
    elif win:
        if not (c0 <= 0.05 and ci(d_spec)[0] > 0): v = "FAILS SPECIFICITY"
        else:
            lo, hi = ci(d_mk); v = "WIN, BEATS MARKERS" if lo > 0 else ("WIN, BELOW MARKERS" if hi < 0 else "WIN, TIES MARKERS")
    else: v = "NO GAIN"
    if out["constant"]["harm_heldout_donors"] < -0.03: v += " (constant over harm budget on held-out donors, comparison conservative)"
    out["verdict"] = v; res["types"][t] = out
json.dump(res, open(OUT, "w"), indent=1, default=float); print(json.dumps({t: (o["verdict"], o.get("rule")) for t, o in res["types"].items()}, indent=1, default=float))
