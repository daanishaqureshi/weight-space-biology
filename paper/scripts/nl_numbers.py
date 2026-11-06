#!/usr/bin/env python3
# Writes the Experiment 2 macros (natural-language C2S-14m, NL rerun ee982ab6) into numbers.tex from nl-rerun/results/analysis.json.
# Every value is computed here from that one file. Run before make_figs.py.
import json, os, re, statistics as st
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = f"{H}/scripts"; X = f"{os.path.dirname(H)}/experiments"
A = json.load(open(f"{X}/07-new-type-in-words/results/analysis.json"))
f3 = lambda x: f"{x:.3f}"; neg = lambda x: x.replace("-", "\\ensuremath{-}")
base = A["base_seen_acc"]; M = {"NlSeenBase": f3(base)}; TOT = []
for t, k in (("NK", "NK"), ("B", "B"), ("DC", "DC")):
    v = A["types"][t]; ps = v["per_session"]; r = v["rule"]
    assert v["base_recall"] == 0 and v["base_claims"] == 0
    rec = [p["recall"] for p in ps.values()]
    M[f"Nl{k}N"] = f"{v['n_pos']:,}".replace(",", "{,}")
    M[f"Nl{k}Rec"] = f3(r["median_gain"]); assert abs(r["median_gain"] - st.median(rec)) < 1e-9
    M[f"Nl{k}RecLo"] = f3(min(rec)); M[f"Nl{k}RecHi"] = f3(max(rec))
    M[f"Nl{k}Seen"] = f3(base + r["median_harm"])
    M[f"Nl{k}Harm"] = f3(-r["median_harm"])
    M[f"Nl{k}False"] = f3(r["median_false_claims"])
    # Experiment 2 rule table: each clause's 95% interval from analysis.json types.<t>.rule (picky-all 11-05)
    for c, key in (("Tw", "minus_twin"), ("Co", "minus_constant"), ("Sp", "spec_minus_constant"), ("Mk", "minus_marker")):
        M[f"Nl{k}{c}Lo"], M[f"Nl{k}{c}Hi"] = neg(f3(r[key][0])), neg(f3(r[key][1]))
    M[f"Nl{k}Const"] = f3(v["constant"]["gain"])
    M[f"Nl{k}Mark"] = f3(st.median(p["marker_recall_matched"] for p in ps.values()))
    TOT.extend(sum(c["changed"] for c in p["change"].values()) for p in ps.values())
M["NlDCHeldClaim"] = f3(st.median(p["claim_other_held"] for p in A["types"]["DC"]["per_session"].values()))
M["NlChangedLo"], M["NlChangedHi"] = str(min(TOT)), str(max(TOT))
p = f"{H}/numbers.tex"; txt = open(p).read()
txt = re.sub(r"\n% BEGIN NL.*?% END NL\n", "\n", txt, flags=re.S)
txt = txt.rstrip("\n") + "\n% BEGIN NL (rewrite-1105/scripts/nl_numbers.py, from nl-rerun/results/analysis.json)\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()) + "% END NL\n"
open(p, "w").write(txt); json.dump(M, open(f"{B}/nl_numbers.json", "w"), indent=1); print(M)
