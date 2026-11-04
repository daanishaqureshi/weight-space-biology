# Applies ../PREREG.md to the frozen scoring pass. Usage: analyze.py <scores dir> <out json>. Refuses (INCOMPLETE) when a file it expects is missing.
import glob, json, os, sys
import numpy as np
from scipy.stats import rankdata
SC, OUTF = sys.argv[1], sys.argv[2]; BOOT = 2000; ALL8 = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]; OLD = ["Plasma", "CD4T", "CD8T", "Monocyte", "Macrophage"]; HELD = ["B", "NK", "DC"]
for need in ("base.npz", "references.npz", "practice.npz", "MANIFEST.json"):
    if not os.path.exists(f"{SC}/{need}"): print("INCOMPLETE, missing", need); sys.exit(2)
b = np.load(f"{SC}/base.npz"); H = b["hidden"]; y = b["y"]; dn = b["donors"].astype(str); DON = sorted(set(dn)); assert DON == ["640C", "A36"]; REF = np.load(f"{SC}/references.npz"); PR = np.load(f"{SC}/practice.npz")
E0 = PR["E_old"]; old0 = H @ E0.T; yold = np.array([OLD.index(ALL8[k]) if ALL8[k] in OLD else -1 for k in y])
def auc(s, pos, neg):
    if pos.sum() == 0 or neg.sum() == 0: return np.nan
    r = rankdata(np.r_[s[pos], s[neg]]); n1 = pos.sum(); return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * neg.sum()))
def auc_w(s, pos, neg, w):
    """AUROC with multiplicity weights from a bootstrap draw (w counts per cell)."""
    I = np.where(pos | neg)[0]; I = I[w[I] > 0]; o = I[np.argsort(s[I], kind="stable")]; ww = w[o]; p = pos[o]; ss = s[o]
    # ties broken as half: group equal scores
    u, st = np.unique(ss, return_index=True); gp = np.add.reduceat(ww * p, st); gn = np.add.reduceat(ww * ~p, st); cn = np.r_[0, np.cumsum(gn)[:-1]]
    return float((gp * (cn + gn / 2)).sum() / (gp.sum() * gn.sum()))
def per_donor(s, k, w=None, novel=False):
    out = []
    for d in DON:
        m = dn == d; pos = m & (y == k); neg = m & (y != k) if not novel else m & np.isin(y, [ALL8.index(t) for t in HELD]) & (y != k)
        out.append(auc(s, pos, neg) if w is None else auc_w(s, pos, neg, w))
    return float(np.mean(out))
def f1_macro(yt, p, w=None):
    fs = []
    for c in range(5):
        wt = np.ones(len(yt)) if w is None else w
        tp = wt[(p == c) & (yt == c)].sum(); fp = wt[(p == c) & (yt != c) & (yt >= 0)].sum(); fn = wt[(p != c) & (yt == c)].sum(); fs.append(2 * tp / max(1e-9, 2 * tp + fp + fn))
    return float(np.mean(fs))
def harm(lg, w=None):
    o = [];
    for d in DON:
        m = (dn == d) & (yold >= 0); p = lg[m].argmax(1); p0 = old0[m].argmax(1); o.append(f1_macro(yold[m], p, None if w is None else w[m]) - f1_macro(yold[m], p0, None if w is None else w[m]))
    return float(np.mean(o))
def margin(lg): return lg[:, 5] - lg[:, :5].max(1)
def draws():
    g = np.random.default_rng(20261104); D = []
    for _ in range(BOOT):
        w = np.zeros(len(y), np.int32)
        for d in DON:
            I = np.where(dn == d)[0]; np.add.at(w, g.choice(I, len(I)), 1)
        D.append(w)
    return D
W = draws(); out = {"n_cells": {d: {ALL8[k]: int(((dn == d) & (y == k)).sum()) for k in range(8)} for d in DON}}; g = np.random.default_rng(7)
# Offset alone: alpha times the mean practice hidden state, so NEW wins on 5% of practice cells
hp = PR["hidden"]; m_hat = hp.mean(0); proj = hp @ m_hat; mx = (hp @ E0.T).max(1); P_ = proj > 0; alpha = float(np.quantile(mx[P_] / proj[P_], 0.05 * len(proj) / P_.sum())); off_row = alpha * m_hat
print("offset alpha", alpha, "NEW wins on practice", float(((hp @ off_row) > mx).mean()))
mg0 = -old0.max(1); mg_off = H @ off_row - old0.max(1)
out["offset_alpha"] = float(alpha); out["zero_row_new_wins_all"] = float((mg0 > 0).mean()); out["base_macro_f1"] = {d: f1_macro(yold[(dn == d) & (yold >= 0)], old0[(dn == d) & (yold >= 0)].argmax(1)) for d in DON}
FROZ = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{SC}/*.npz") if os.path.basename(f) not in ("base.npz", "references.npz", "practice.npz")); MAN = json.load(open(f"{SC}/MANIFEST.json")); out["sessions_excluded"] = {k: v["status"] for k, v in MAN.items() if v.get("excluded")}; FROZ = [f for f in FROZ if f.split("_twin")[0] in MAN and not MAN[f.split("_twin")[0]].get("excluded")]
for t in HELD:
    k = ALL8.index(t); sess = [f for f in FROZ if f.startswith(t + "_r") and "_twin" not in f]; mk = [n for n in REF.files if n.startswith(f"marker_{t}_r")]; R = {"sessions": {}}
    if len(sess) < 2: R["verdict"] = "INCOMPLETE"
    Ms = {}
    for s in sess:
        z = np.load(f"{SC}/{s}.npz"); lg = z["logits"]; row = z["row"]; Ms[s] = margin(lg); nrm = float(np.linalg.norm(row)); pos = y == k; oth = y != k
        rr = g.normal(size=(20, len(row))); rr = rr / np.linalg.norm(rr, axis=1, keepdims=True) * nrm; Rm = H @ rr.T - old0.max(1)[:, None]
        tw = [f for f in FROZ if f.startswith(s + "_twin")]; TM = [margin(np.load(f"{SC}/{f}.npz")["logits"]) for f in tw]; tw_auc = [per_donor(q, k) for q in TM]; tw_h = [harm(np.load(f"{SC}/{f}.npz")["logits"]) for f in tw]
        R["sessions"][s] = dict(auc=per_donor(Ms[s], k), auc_novel=per_donor(Ms[s], k, novel=True), raw_new_auc=per_donor(lg[:, 5], k), harm=harm(lg), recall=float((Ms[s][pos] > 0).mean()), claims_other=float((Ms[s][oth] > 0).mean()), claims_old=float((Ms[s][yold >= 0] > 0).mean()), row_norm=nrm, only_row=bool(z["only_row"]), random_row_auc_median=float(np.median([per_donor(Rm[:, j], k) for j in range(20)])), twins_auc=tw_auc, twins_harm=tw_h)
        R["sessions"][s]["_Rm"] = Rm; R["sessions"][s]["_TM"] = TM; R["sessions"][s]["control"] = float(np.median(tw_auc)) if tw_auc else R["sessions"][s]["random_row_auc_median"]; R["sessions"][s]["control_kind"] = "twins" if tw_auc else "random row"
    R["zero_row"] = dict(auc=per_donor(mg0, k), auc_novel=per_donor(mg0, k, novel=True), recall=float((mg0[y == k] > 0).mean()))
    R["offset_alone"] = dict(auc=per_donor(mg_off, k), auc_novel=per_donor(mg_off, k, novel=True), recall=float((mg_off[y == k] > 0).mean()), claims_other=float((mg_off[y != k] > 0).mean()))
    R["marker"] = {n: dict(auc=per_donor(REF[n], k), auc_novel=per_donor(REF[n], k, novel=True)) for n in mk}
    for ref in ("hidden", "presence"): R["ref_" + ref] = dict(auc=per_donor(REF[f"ref_{ref}_{t}"], k), auc_novel=per_donor(REF[f"ref_{ref}_{t}"], k, novel=True))
    if not sess: out[t] = R; continue
    ss = list(R["sessions"]); med = lambda f: float(np.median([f(s) for s in ss])); A0 = med(lambda s: R["sessions"][s]["auc"]); H0 = med(lambda s: R["sessions"][s]["harm"]); Mk0 = float(np.median([per_donor(REF[n], k) for n in mk])) if mk else np.nan; Rr0 = med(lambda s: R["sessions"][s]["control"]); Z0 = R["zero_row"]["auc"]; N0 = R["zero_row"]["auc_novel"]; NA = med(lambda s: R["sessions"][s]["auc_novel"]); Of0 = R["offset_alone"]["auc"]
    dR, dO, dM, dZ, dN = [], [], [], [], []
    for w in W:
        a = np.median([per_donor(Ms[s], k, w) for s in ss]); rv = np.median([np.median([per_donor(q, k, w) for q in R["sessions"][s]["_TM"]]) if R["sessions"][s]["_TM"] else np.median([per_donor(R["sessions"][s]["_Rm"][:, j], k, w) for j in range(0, 20, 4)]) for s in ss]); dR.append(a - rv); dO.append(a - per_donor(mg_off, k, w)); dZ.append(a - per_donor(mg0, k, w)); dN.append(np.median([per_donor(Ms[s], k, w, novel=True) for s in ss]) - per_donor(mg0, k, w, novel=True))
        if mk: dM.append(a - np.median([per_donor(REF[n], k, w) for n in mk]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for s in ss: del R["sessions"][s]["_Rm"], R["sessions"][s]["_TM"]
    R.update(median_auc=A0, median_harm=H0, median_auc_novel=med(lambda s: R["sessions"][s]["auc_novel"]), median_recall=med(lambda s: R["sessions"][s]["recall"]), median_random_row=Rr0, median_marker=Mk0, minus_random=[A0 - Rr0] + ci(dR), minus_offset=[A0 - Of0] + ci(dO), minus_marker=[A0 - Mk0] + (ci(dM) if mk else [np.nan, np.nan]), minus_zero=[A0 - Z0] + ci(dZ), novel_minus_zero=[NA - N0] + ci(dN))
    above = R["minus_random"][1] > 0 and R["minus_offset"][1] > 0
    if len(ss) < 2: v = "INCOMPLETE"
    elif not above: v = "NO GAIN"
    elif H0 < -0.03: v = "HARMFUL"
    elif R["novel_minus_zero"][1] <= 0: v = "WIN, NOVELTY ONLY"
    elif not mk: v = "WIN (markers missing)"
    elif R["minus_marker"][1] > 0: v = "HEADLINE"
    elif R["minus_marker"][2] < 0: v = "WIN, BELOW MARKERS"
    else: v = "WIN, TIES MARKERS"
    R["verdict"] = v; out[t] = R; print(t, v, "auc", round(A0, 3), "harm", round(H0, 3), flush=True)
json.dump(out, open(OUTF, "w"), indent=1); print("WROTE", OUTF)
