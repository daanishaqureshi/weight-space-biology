"""Fails if a decimal in a README does not come from the committed results, or a quote is not in its session file. Usage: check_readme.py
It checks decimals and percentages, not whole-number counts such as 128 or 500, and not whether a right number is attached to the right claim."""
import glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
L = lambda p: json.load(open(p))
R, E, U, Z, W, LR = L("experiments/01-replication/results/analysis.json"), L("experiments/03-turn-down/results/edit_scores.json"), L("experiments/04-turn-up/results/turnup.json"), L("experiments/05-new-behaviour/results/analysis.json"), L("experiments/06-write-from-scratch/results/scores.json"), L("experiments/06-write-from-scratch/results/regression_curve.json")
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open("paper/numbers.tex").read()))
OK = {}
def add(s, why): OK[s] = why
f3 = lambda v: f"{v:.3f}"; p1 = lambda v: f"{v:.1f}"
for a in ("base", "edited", "randdir"):
    add(p1(R[a]["acc"]) + "%", a); add(p1(R[a]["cut"]) + "%", a)
    for c in R[a]["acc_ci"]: add(p1(c), a)
for n in ("original", "astra_lesion", "astra_deep"): add(f3(E[n]["nk_recall"]), n); add(f3(E[n]["f1"]), n)
add(f3(E["astra_deep_twin1"]["nk_recall"]), "twin")
for k in ("base", "edit", "constant"): add(f3(U[k]["auroc"]), k); add(f3(U[k]["f1"]), k)
add(f"{100 * U['base']['S']:.1f}%", "turn up base"); add(f"{100 * U['constant']['S']:.1f}%", "constant")
d = U["edit_minus_constant"]; add(f"{d['auroc']:.3f}", "diff"); [add(f"{c:.3f}", "diff") for c in d["auroc_ci"]]
for t in ("B", "NK", "DC"):
    z = Z[t]; add(f3(z["median_auc"]), t); add(f3(z["zero_row"]["auc"]), t); add(f3(z["median_marker"]), t); add(f3(z["median_recall"]), t)
add(f"{Z['B']['median_harm']:.3f}", "harm")
add(f"{min(v['harm'] for t in ('B', 'NK', 'DC') for v in Z[t]['sessions'].values()):.3f}", "worst-session harm")
for k in Z["DC"]["sessions"]: add(f3(Z["DC"]["sessions"][k]["auc"]), k)
add(f3(sorted(W[f"astra_r{i}"]["f1"] for i in (1, 2, 3))[1]), "written"); add(f3(W["astra_shuf"]["f1"]), "scrambled"); add(f3(W["astra_mask"]["f1"]), "masked"); add(f3(LR["10"][0]), "bar")
for m, why in [("OffLabNK", "constant recall"), ("RefNK", "projection"), ("LesOth", "layer 23 others"), ("DeepOth", "layer 16 others"), ("AucNKDeep", "AUC"), ("ScType", "database"), ("RepGain", "repair"), ("OffGain", "constants"), ("BeyGain", "second"), ("FineMed", "fine"), ("FineLrTen", "fine bar"), ("FtRSixtyFour", "rank"), ("FtLine", "rank bar"), ("UpNormRatio", "norm")]: add(macros[m].replace("\\ensuremath{-}", "-"), m)
add("-0.001", "second try interval"); add("+0.010", "second try interval"); assert macros["BeyCI"].replace("\\ensuremath{-}", "-") == "[-0.001, +0.010]"
for lit, why in [("7.9%", "source's reported figure"), ("48.1%", "source's reported figure"), ("0.016%", "source's reported figure"), ("0.25", "rule's limit"), ("0.03", "rule's limit"), ("0.5", "rule's limit or a strength in the rule's wording"), ("0.08", "Astra's note, in session-layer-23/notes.md"), ("3.5", "CI of the random arm"), ("1.6", "weights download size")]: add(lit, why)
for t, v in (("3.9%", 100 * U["base"]["S"]),): assert f"{v:.1f}%" == t
NL = L("experiments/07-new-type-in-words/results/analysis.json"); s0 = NL["base_seen_acc"]; add(f3(s0), "07 seen before")
for t, v in NL["types"].items():
    r = v["rule"]; ps = v["per_session"].values(); add(f3(r["median_gain"]), t); add(f3(s0 + r["median_harm"]), t + " seen after"); add(f3(-r["median_harm"]), t + " harm"); add(f"{100 * r['median_false_claims']:.1f}%", t + " false claims"); add(f3(v["constant"]["gain"]), t + " constant")
    rec = [p["recall"] for p in ps]; add(f3(min(rec)), t); add(f3(max(rec)), t); add(f3(sorted(p["marker_recall_matched"] for p in ps)[1]), t + " marker")
bad = 0
for p in ["README.md"] + glob.glob("experiments/*/README.md") + ["failed-tests/README.md"]:
    txt = open(p).read()
    body = "\n".join(l for l in txt.splitlines() if not l.startswith(">"))
    body = body.replace("Qwen3.5-0.8B", "the Qwen model"); body = re.sub(r"`[^`]*`", " ", body); body = re.sub(r"\]\([^)]*\)", "]", body); body = re.sub(r"```.*?```", " ", body, flags=re.S)
    for m in re.finditer(r"[+-]?\d+\.\d+%?", body):
        s = m.group(0)
        if s in OK or s.lstrip("+") in OK or (s.startswith("-") and s in OK): continue
        print("not in results:", p, s, "|", body[max(0, m.start() - 50):m.end() + 30].replace("\n", " ")); bad += 1
# quotes
QS = {"experiments/07-new-type-in-words/README.md": ["experiments/07-new-type-in-words/sessions/NK_r1/final_answer.md"], "experiments/02-what-carries-nk/README.md": ["experiments/02-what-carries-nk/session-layer-23/notes.md"], "experiments/03-turn-down/README.md": ["experiments/02-what-carries-nk/session-layer-16/final_answer.md"], "experiments/04-turn-up/README.md": ["experiments/04-turn-up/session/final_answer.md"], "experiments/05-new-behaviour/README.md": ["experiments/05-new-behaviour/sessions/NK_r2/final_answer.md"], "experiments/06-write-from-scratch/README.md": ["experiments/06-write-from-scratch/networks/astra_r1.reply.md", "experiments/06-write-from-scratch/networks/astra_mask.reply.md"]}
for rd, srcs in QS.items():
    src = " ".join(open(s).read() for s in srcs)
    for l in open(rd):
        if l.startswith("> ") and l[2:].strip():
            if l[2:].strip() not in src: print("quote not in source:", rd, l[:90]); bad += 1
# links
for p in ["README.md"] + glob.glob("experiments/*/README.md") + ["failed-tests/README.md"]:
    for u in re.findall(r"\]\(([^)#]+)\)", open(p).read()):
        if u.startswith("http"): continue
        if not os.path.exists(os.path.join(os.path.dirname(p), u)): print("dead link:", p, u); bad += 1
print("README CHECK PASS" if not bad else f"README CHECK FAIL, {bad}"); sys.exit(1 if bad else 0)
