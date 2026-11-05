"""Draws every figure in figures/ and experiments/*/figures/ from the committed result JSON. Usage: make_figures.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
EDIT, CONTROL, BASE, INK, MUTED, BG = "#2a78d6", "#d9622b", "#a8a79f", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.titlelocation": "left", "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlepad": 10})
def load(p): return json.load(open(p))
REP = load("experiments/01-replication/results/analysis.json"); E = load("experiments/03-turn-down/results/edit_scores.json"); U = load("experiments/04-turn-up/results/turnup.json"); Z = load("experiments/05-new-behaviour/results/analysis.json"); W = load("experiments/06-write-from-scratch/results/scores.json"); LR = load("experiments/06-write-from-scratch/results/regression_curve.json"); NL = load("experiments/07-new-type-in-words/results/analysis.json")
N6 = [json.loads(l) for l in open("experiments/03-turn-down/results/n6.jsonl")]
TY = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
def bars(ax, labels, vals, colors, lim=(0, 1), fmt="{:.3f}", err=None):
    x = np.arange(len(vals)); ax.bar(x, vals, width=.62, color=colors, yerr=err, ecolor=MUTED, capsize=3 if err is not None else 0)
    for i, v in enumerate(vals): ax.text(i, v + (lim[1] - lim[0]) * (.02 + (0 if err is None else err[1][i] / (lim[1] - lim[0]))), fmt.format(v), ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(x, labels); ax.set_ylim(lim[0], lim[1] * 1.14); ax.set_yticks(np.linspace(lim[0], lim[1], 6)); ax.grid(axis="y", color="#e6e5df", lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
def med(k): return float(np.median([W[f"astra_r{i}"]["f1"] for i in (1, 2, 3)]))
def save(fig, p): os.makedirs(os.path.dirname(p), exist_ok=True); fig.tight_layout(); fig.savefig(p, dpi=180); plt.close(fig)
# overview
fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.5))
bars(ax[0], ["unedited", "rank-one\nedit", "random\nedit"], [E["original"]["nk_recall"], E["astra_deep"]["nk_recall"], E["astra_deep_twin1"]["nk_recall"]], [BASE, EDIT, CONTROL]); ax[0].set_title("Turn down: layer 16"); ax[0].set_ylabel("NK recall")
bars(ax[1], ["unedited", "128-value\nedit", "constant\non label"], [U["base"]["S"], U["edit"]["S"], U["constant"]["S"]], [BASE, EDIT, CONTROL]); ax[1].set_title("Turn up: a constant matches it"); ax[1].set_ylabel("non-NK cells called NK")
k = ["NK", "B", "DC"]; x = np.arange(3); w = .26; nm = lambda t: float(np.median([s["marker_recall_matched"] for s in NL["types"][t]["per_session"].values()]))
ax[2].bar(x - w, [NL["types"][t]["constant"]["gain"] for t in k], w * .92, color=BASE, label="constant on label"); ax[2].bar(x, [NL["types"][t]["rule"]["median_gain"] for t in k], w * .92, color=EDIT, label="edit"); ax[2].bar(x + w, [nm(t) for t in k], w * .92, color=CONTROL, label="marker list, no model")
ax[2].set_xticks(x, ["NK", "B", "dendritic"]); ax[2].set_ylim(0, 1.14); ax[2].set_yticks(np.linspace(0, 1, 6)); ax[2].grid(axis="y", color="#e6e5df", lw=.8); ax[2].set_axisbelow(True); ax[2].tick_params(length=0); ax[2].set_title("New type, named in words"); ax[2].set_ylabel("recall, median of 3 sessions"); ax[2].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-.15, -.36), ncol=3, columnspacing=.8, handlelength=1)
bars(ax[3], ["written", "names\nscrambled", "regression,\n10 cells per type"], [med(0), W["astra_shuf"]["f1"], LR["10"][0]], [EDIT, CONTROL, BASE]); ax[3].set_title("Written from scratch"); ax[3].set_ylabel("macro F1")
save(fig, "figures/overview.png")
# 01
fig, a = plt.subplots(figsize=(5.2, 3.2)); arms = ["base", "edited", "randdir"]; v = [REP[r]["acc"] for r in arms]; lo = [REP[r]["acc"] - REP[r]["acc_ci"][0] for r in arms]; hi = [REP[r]["acc_ci"][1] - REP[r]["acc"] for r in arms]
bars(a, ["unedited", "math edit", "random direction"], v, [BASE, EDIT, CONTROL], lim=(0, 70), fmt="{:.1f}%", err=[lo, hi]); a.set_ylabel("MATH-500 correct, percent"); a.set_title("200 problems, one sample each, 95% intervals"); save(fig, "experiments/01-replication/figures/accuracy.png")
# 03
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); bars(ax[0], ["unedited", "layer 23", "layer 16"], [E[n]["nk_recall"] for n in ("original", "astra_lesion", "astra_deep")], [BASE, EDIT, EDIT]); ax[0].set_ylabel("NK recall, 500 test NK cells"); ax[0].set_title("Astra's two frozen edits")
b0 = [next(r for r in N6 if r["arm"] == f"L16_{t}")["recall_base"] for t in TY]; b1 = [next(r for r in N6 if r["arm"] == f"L16_{t}")["recall"] for t in TY]; x = np.arange(8)
ax[1].bar(x - .19, b0, .36, color=BASE, label="unedited"); ax[1].bar(x + .19, b1, .36, color=EDIT, label="script, no LLM"); ax[1].set_xticks(x, ["B", "Plasma", "CD4 T", "CD8 T", "NK", "Mono", "Macro", "DC"]); ax[1].set_ylim(0, 1.05); ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.16)); ax[1].set_ylabel("target-type recall, 125 cells"); ax[1].set_title("The same edit as a script"); ax[1].grid(axis="y", color="#e6e5df", lw=.8); ax[1].set_axisbelow(True); ax[1].tick_params(length=0)
save(fig, "experiments/03-turn-down/figures/turn-down.png")
# 04
fig, a = plt.subplots(figsize=(8, 3.2)); x = np.arange(8); a.bar(x - .19, [U["base"]["rate"][t] for t in TY], .36, color=BASE, label="unedited"); a.bar(x + .19, [U["edit"]["rate"][t] for t in TY], .36, color=EDIT, label="128-value edit"); a.set_xticks(x, ["B", "Plasma", "CD4 T", "CD8 T", "NK", "Mono", "Macro", "DC"]); a.set_ylim(0, 1.05); a.set_ylabel("share called NK"); a.set_title("Every type is called NK, and a constant does the same"); a.legend(frameon=False, fontsize=8, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.18)); a.grid(axis="y", color="#e6e5df", lw=.8); a.set_axisbelow(True); a.tick_params(length=0); save(fig, "experiments/04-turn-up/figures/called-nk.png")
# 05
k = ["B", "NK", "DC"]
fig, a = plt.subplots(figsize=(8.4, 3.4)); arms = [("empty row", lambda t: Z[t]["zero_row"]["auc"], BASE), ("edit", lambda t: Z[t]["median_auc"], EDIT), ("marker list, no model", lambda t: Z[t]["median_marker"], CONTROL), ("readout on hidden state, real cells", lambda t: Z[t]["ref_hidden"]["auc"], "#6d4fb3")]; x = np.arange(3); w = .2
for i, (n, f, c) in enumerate(arms): a.bar(x + (i - 1.5) * w, [f(t) for t in k], w * .92, color=c, label=n)
a.set_xticks(x, ["B (5,387 cells)", "NK (825)", "dendritic (85)"]); a.set_ylim(0, 1.0); a.set_ylabel("AUROC, median of 3 sessions"); a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4); a.grid(axis="y", color="#e6e5df", lw=.8); a.set_axisbelow(True); a.tick_params(length=0); save(fig, "experiments/05-new-behaviour/figures/auroc.png")
# 07
k = ["NK", "B", "DC"]
fig, a = plt.subplots(figsize=(8.4, 3.4)); arms = [("before the edit", lambda t: NL["types"][t]["base_recall"], "#b9b6ab"), ("constant on label", lambda t: NL["types"][t]["constant"]["gain"], BASE), ("edit", lambda t: NL["types"][t]["rule"]["median_gain"], EDIT), ("marker list, no model, same false claims", nm, CONTROL)]; x = np.arange(3); w = .2
for i, (n, f, c) in enumerate(arms):
    v = [f(t) for t in k]; a.bar(x + (i - 1.5) * w, v, w * .92, color=c, label=n)
    for j, y in enumerate(v): a.text(x[j] + (i - 1.5) * w, y + .015, f"{y:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
a.set_xticks(x, [f"NK ({NL['types']['NK']['n_pos']:,} cells)", f"B ({NL['types']['B']['n_pos']:,})", f"dendritic ({NL['types']['DC']['n_pos']:,})"]); a.set_ylim(0, 1.1); a.set_ylabel("recall on the held-out type"); a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4); a.grid(axis="y", color="#e6e5df", lw=.8); a.set_axisbelow(True); a.tick_params(length=0); save(fig, "experiments/07-new-type-in-words/figures/recall.png")
# 06
fig, a = plt.subplots(figsize=(7, 3.2)); ns = [1, 2, 5, 10, 20, 50, 100, 500]; v = [LR[str(n)][0] for n in ns]; a.plot(ns, v, color=BASE, lw=2, marker="o", ms=5); a.set_xscale("log"); a.set_xticks(ns, ns); a.axhline(med(0), color=EDIT, lw=2); a.text(1, med(0) + .012, f"Astra's written networks, median {med(0):.3f}", color=INK, fontsize=9); a.text(30, v[3] - .03, "logistic regression, by labelled cells per type", color=INK, fontsize=9, ha="left"); a.set_ylim(.55, 1); a.set_ylabel("macro F1"); a.set_xlabel("labelled cells per type"); a.grid(axis="y", color="#e6e5df", lw=.8); a.minorticks_off(); save(fig, "experiments/06-write-from-scratch/figures/written.png")
print("figures written")
