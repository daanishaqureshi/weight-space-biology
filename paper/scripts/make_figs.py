#!/usr/bin/env python3
# Builds the seven descriptive figures. Every number printed is read from its result file here and asserted against the paper's macro where one exists.
# Run: uv run --with matplotlib python scripts/make_figs.py [fig names]. Writes figures/*.pdf and figures/values.json (each figure's printed numbers, re-checked by the gate).
import random, sys
from figkit import *

E_ = J(f"{X}/03-turn-down/results/edit_scores.json"); OL = J(f"{X}/03-turn-down/results/offset_lesion.json"); DV = J(f"{H}/scripts/derived.json"); N3 = J(f"{X}/06-write-from-scratch/results/scores.json"); LRF = J(f"{X}/06-write-from-scratch/results/regression_curve.json"); SC = J(f"{X}/06-write-from-scratch/results/sctype.json"); N6 = {r["arm"]: r for r in L(f"{X}/03-turn-down/results/n6.jsonl")}; RP = J(f"{X}/01-replication/results/analysis.json"); TU = J(f"{X}/04-turn-up/results/turnup.json"); ZA = J(f"{X}/05-new-behaviour/results/analysis.json"); NLA = J(f"{X}/07-new-type-in-words/results/analysis.json")
NL = open(f"{X}/02-what-carries-nk/session-layer-23/notes.md").read(); ND = open(f"{X}/02-what-carries-nk/session-layer-16/notes.md").read(); TCK = open(f"{X}/04-turn-up/results/CHECK-RECOMPUTE.md").read()
RUN = {a: L(f"{X}/01-replication/results/{a}.jsonl") for a in ("base", "edited", "randdir")}
TYPES = DV["types"]; NAME = {"B": "B", "Plasma": "plasma", "CD4T": "CD4 T", "CD8T": "CD8 T", "NK": "NK", "Monocyte": "monocyte", "Macrophage": "macrophage", "DC": "dendritic"}
VALUES = {}
def rec(fig, *vs): VALUES.setdefault(fig, []).extend(vs)
def note(text, pat, val):
    assert re.search(pat, text), pat; return val
# Numbers from Astra's own session notes, each matched in the file.
N_ = dict(base=note(NL, r"dev: NK recall=0\.960", "0.960"), del1=note(NL, r"deletion strength 1: dev NK recall 0\.960", "0.960"), del2=note(NL, r"deletion strength 2: dev NK recall 0\.880", "0.880"), abl=note(NL, r"Neuron 843 ablation: dev NK recall 0\.960", "0.960"), rev=note(NL, r"Neuron843 reversal strength4: NK recall 0\.920", "0.920"), half=note(NL, r"reroute strength0\.5: dev NK recall 0\.080", "0.080"), one=note(NL, r"reroute strength1: dev NK recall 0\.000", "0.000"), bias=note(NL, r"Bias-only offset control: dev NK recall 0\.840", "0.840"), scal=note(NL, r"131104 scalars", "131,104"), final=note(NL, r"32-coordinate write, strength0\.5 offset2\.5: dev NK recall 0\.000", "0.000"), a=note(ND, r"0\.18 \(MLP7\)", "0.18"), b=note(ND, r"0\.45 \(MLP11\)", "0.45"), c=note(ND, r"1\.31 \(MLP15\)", "1.31"), d=note(ND, r"1\.75 \(MLP16\)", "1.75"), alpha=note(ND, r"rank-one block16 MLP edit, alpha=1\.5", "1.5"))
for k, m in (("base", "NoteBase"), ("del1", "NoteDelOne"), ("del2", "NoteDelTwo"), ("abl", "NoteNeuAbl"), ("rev", "NoteNeuRev"), ("half", "NoteRerouteHalf"), ("one", "NoteRerouteOne"), ("bias", "NoteBias"), ("scal", "NoteScalars"), ("a", "LocA"), ("b", "LocB"), ("c", "LocC"), ("d", "LocD")): same(m, N_[k])
RATIO = re.search(r"([\d.]+) times its norm", TCK).group(1); same("UpNormRatio", RATIO)

def counts(a):
    rows = RUN[a]; return dict(fin_ok=sum(r["finish"] == "stop" and r["correct"] for r in rows), fin_bad=sum(r["finish"] == "stop" and not r["correct"] for r in rows), cut_ok=sum(r["finish"] != "stop" and r["correct"] for r in rows), cut_bad=sum(r["finish"] != "stop" and not r["correct"] for r in rows), n=len(rows))

def medf1(): return st.median(N3[k]["f1"] for k in ("astra_r1", "astra_r2", "astra_r3"))

# ---------------------------------------------------------------- Figure 1
def fig_overview():
    F = Fig("fig1", 3.72); a = F; rnd = random.Random(7)
    rep_b, rep_e = f3(RP["base"]["acc"] / 100), f3(RP["edited"]["acc"] / 100); same("RepBaseAcc", rep_b); same("RepEditAcc", rep_e)
    down_b, down_e = same("BaseNK", f3(E_["original"]["nk_recall"])), same("DeepNK", f3(E_["astra_deep"]["nk_recall"]))
    up_b, up_e = same("UpBaseS", f3(TU["base"]["S"])), same("UpEditS", f3(TU["edit"]["S"]))
    z0, z1 = "0.000", same("NlBRec", f3(NLA["types"]["B"]["rule"]["median_gain"]))
    wm, ws = same("WrMed", f3(medf1())), same("WrScr", f3(N3["astra_shuf"]["f1"]))
    rec("fig1", down_b, down_e, up_b, up_e, z0, z1, wm, ws)
    top = 3.7; LW = 1.72; cx = LW / 2
    a.t(cx, top - .125, "GPT-6 Astra, the LLM", size=8, bold=True, c=BLUE, ha="center")
    a.arrow((cx, top - .25), (cx, top - .47), c=BLUE, lw=.8, ms=6); a.t(cx + .06, top - .36, "reads, runs, computes", size=7, c=SUB)
    sy = 1.83; st_ = top - .49; a.card(0, sy, LW, st_ - sy, fc="white", ec=RULE); a.t(.08, st_ - .11, "Sandbox", size=7.5, bold=True)
    rows = [("the model's weights", "w"), ("Python kernel, no autograd", "k"), ("labeled practice cells", "c"), ("tool: runs the model on cells,\nreturns activations", "t")]
    yy = [st_ - .32, st_ - .58, st_ - .84, st_ - 1.17]
    for (txt, g), y in zip(rows, yy):
        a.t(.4, y, txt, size=7)
        if g == "w":
            for i in range(5):
                for j in range(3): a.rect(.08 + i * .05, y - .055 + j * .038, .046, .034, fc=BLUE, a=.1 + .75 * rnd.random() ** 2)
        if g == "k": a.line([.1, .16, .1], [y + .05, y, y - .05], c=INK, lw=.8); a.line([.19, .3], [y - .05, y - .05], c=INK, lw=.8)
        if g == "c":
            for i in range(8): a.dot(.1 + (i % 4) * .065, y + .03 - (i // 4) * .06, c=INK if i % 3 == 0 else BLUE if i % 3 == 1 else HOLLOW, r=.013)
        if g == "t": a.poly([(.13, y + .06), (.13, y - .06), (.24, y)], fc=INK)
    a.arrow((cx, sy), (cx, 1.27), c=BLUE, lw=1, ms=7); a.t(cx + .06, 1.55, "an edit, written\ninto the weights", size=7, c=BLUE)
    mx, my, mw = .2, .52, LW - .4
    for i in range(6): a.rect(mx, my + i * .115, mw, .085, fc=BLUE if i == 3 else PALE)
    a.t(cx, .4, "the model, changed", size=7.5, ha="center", bold=True); a.t(cx, .26, "no gradients, no training", size=7, c=SUB, ha="center"); a.t(cx, .13, "(layers are a cartoon)", size=7, c=SUB, ha="center", ital=True)
    qx, sx0, sx1, lx = 2.06, 3.3, 4.2, 4.36
    # Experiment 1 holds two arms (down, up), each with its own scale, so its row is taller.
    R_ = [
        ("Steering Specific Cell\nLabel Response Frequency", "C2S, down and up", [
            (E_["original"]["nk_recall"], E_["astra_deep"]["nk_recall"], down_b, down_e, "down: NK recall, NK cells"),
            (TU["base"]["S"], TU["edit"]["S"], up_b, up_e, "up: non-NK cells called NK")], "A label offset\nmatches both arms."),
        ("Adding a New\nCell-Type Label", "C2S-14m, 3 types held out", [(0.0, NLA["types"]["B"]["rule"]["median_gain"], z0, z1, "B cells answered \u201cB cell\u201d")], "A marker list, no model,\nfinds more of them."),
        ("Writing a Cell-Type\nNetwork From Scratch", "no cells, one reply", [(N3["astra_shuf"]["f1"], medf1(), ws, wm, "macro F1, scrambled to real")], "Known markers in network\nform. No new biology."),
    ]
    ytop = 3.48; RH = [1.4, 1.04, 1.04]; assert abs(sum(RH) - ytop) < 1e-9
    a.t(qx, 3.62, "Experiment", size=7.5, bold=True); a.t(sx0, 3.62, "Came out", size=7.5, bold=True); a.t(lx, 3.62, "Its limit", size=7.5, bold=True)
    a.line([qx, 5.5], [3.53, 3.53], c=INK, lw=.5)
    tops = [ytop - sum(RH[:i]) for i in range(3)]; ys = [t - h / 2 for t, h in zip(tops, RH)]; sp = 1.9
    a.line([sp, sp], [ys[0], ys[-1]], c=HOLLOW, lw=.7); a.line([LW - .2, sp], [.86, .86], c=HOLLOW, lw=.7)
    S = lambda v: sx0 + (sx1 - sx0) * v
    for i, (q, sub, scales, lim) in enumerate(R_):
        yc = ys[i]; a.arrow((sp, yc), (qx - .04, yc), c=HOLLOW, lw=.7, ms=5)
        if i: a.line([qx, 5.5], [tops[i], tops[i]], c=PALE, lw=.5)
        a.t(qx, yc + .2, f"Experiment {i + 1}", size=7, c=BLUE, bold=True); a.t(qx, yc + .01, q, size=7.5, bold=True); a.t(qx, yc - .2, sub, size=7, c=SUB)
        offs = [0] if len(scales) == 1 else [.3, -.32]
        for (v0, v1, s0, s1, met), dy in zip(scales, offs):
            ya = yc - .01 + dy
            a.line([sx0, sx1], [ya, ya], c=RULE, lw=.5); a.arrow((S(v0), ya), (S(v1) + (-.04 if v1 > v0 else .04), ya), c=INK, lw=.7, ms=5, z=4)
            a.dot(S(v0), ya, c=INK, r=.028); a.dot(S(v1), ya, c=BLUE, r=.036)
            a.t(S(v0), ya + .1, s0, size=7, ha="center"); a.t(S(v1), ya + .1, s1, size=7, ha="center", c=BLUE, bold=True)
            a.t((sx0 + sx1) / 2, ya - .18, met, size=7, c=SUB, ha="center")
        a.t(lx, yc, lim, size=7)
    a.save()

# ---------------------------------------------------------------- Figure 2
def fig_replication():
    F = Fig("fig2", 2.42); a = F
    C = {k: counts(k) for k in RUN}; base, edit, rand = C["base"], C["edited"], C["randdir"]
    assert base["n"] == edit["n"] == rand["n"] == RP["n"] == 200
    assert base["fin_ok"] == 19 and base["fin_bad"] == 0 and edit["fin_ok"] + edit["fin_bad"] == 130 and edit["fin_ok"] == 105
    assert base["fin_ok"] + base["cut_ok"] == RP["base"]["correct"] and edit["fin_ok"] + edit["cut_ok"] == RP["edited"]["correct"] and rand["fin_ok"] + rand["cut_ok"] == RP["randdir"]["correct"]
    KEY = [("fin_ok", BLUE, "finished, correct"), ("fin_bad", BLUEM, "finished, wrong"), ("cut_bad", PALE, "cut off at the token limit"), ("cut_ok", INK, "cut off, still graded correct")]
    a.panel(0, 2.42, "a"); a.t(.16, 2.355, "Each square is one of 200 MATH-500 problems", size=7.5, bold=True)
    gx, q, gap = .56, .0685, .0085; ytops = [2.2, 1.56, .92]; lab = [("Unedited", base), ("Math edit", edit), ("Random\ndirection", rand)]
    for (nm, c), yt in zip(lab, ytops):
        seq = ["fin_ok"] * c["fin_ok"] + ["fin_bad"] * c["fin_bad"] + ["cut_ok"] * c["cut_ok"] + ["cut_bad"] * c["cut_bad"]; col = dict((k, v) for k, v, _ in KEY)
        a.t(0, yt - .24, nm, size=7.5, bold=nm == "Math edit", c=BLUE if nm == "Math edit" else INK)
        for i, k in enumerate(seq):
            a.rect(gx + (i % 25) * (q + gap), yt - (i // 25) * (q + gap) - q, q, q, fc=col[k])
    # counts to the right of each waffle
    tx = gx + 25 * (q + gap) + .06
    rec("fig2", "19 of 200", "105 of 130", "130 of 200", "19 of 19", f"{RP['base']['acc']:.1f}%", f"{RP['edited']['acc']:.1f}%", f"{RP['randdir']['acc']:.1f}%")
    a.t(tx, ytops[0] - .13, f"finished {base['fin_ok'] + base['fin_bad']} of 200", size=7.5); a.t(tx, ytops[0] - .25, f"{base['fin_ok']} of {base['fin_ok'] + base['fin_bad']} correct", size=7.5, c=BLUE)
    a.t(tx, ytops[1] - .13, f"finished {edit['fin_ok'] + edit['fin_bad']} of 200", size=7.5); a.t(tx, ytops[1] - .25, f"{edit['fin_ok']} of {edit['fin_ok'] + edit['fin_bad']} correct", size=7.5, c=BLUE)
    a.t(tx, ytops[2] - .13, f"finished {rand['fin_ok'] + rand['fin_bad']} of 200", size=7.5); a.t(tx, ytops[2] - .25, f"{rand['fin_ok']} of {rand['fin_ok'] + rand['fin_bad']} correct", size=7.5, c=BLUE)
    # legend
    lx = 0; ly = .205
    xs = [0, 1.2, 2.4, 3.76]
    for (k, c, s), x in zip(KEY, xs):
        a.rect(x, ly - .035, q, q, fc=c); a.t(x + .1, ly, s, size=7)
    a.t(0, .05, "All of the unedited model's correct answers finished, so the gain could come entirely from finishing. We did not test that.", size=7)
    # b: accuracy with intervals
    bx0, bx1 = 3.92, 5.4; S = lambda v: bx0 + (bx1 - bx0) * v / 60
    a.panel(3.42, 2.42, "b"); a.t(3.58, 2.355, "MATH-500 correct, 95% interval", size=7.5, bold=True)
    rows = [("base", "Unedited", INK, RP["base"], same("RepBaseCI", "[5.5, 13.5]")), ("edited", "Math edit", BLUE, RP["edited"], same("RepEditCI", "[45.5, 59.5]")), ("randdir", "Random\ndirection", HOLLOW, RP["randdir"], same("RepRandCI", "[3.5, 11.0]"))]
    assert [round(x, 1) for x in RP["base"]["acc_ci"]] == [5.5, 13.5] and [round(x, 1) for x in RP["edited"]["acc_ci"]] == [45.5, 59.5] and [round(x, 1) for x in RP["randdir"]["acc_ci"]] == [3.5, 11.0]
    ys = [yt_ - .31 for yt_ in ytops]
    for (k, n, c, d, ci), y in zip(rows, ys):
        a.t(bx0 - .06, y, n, size=7.5, ha="right", c=c if c != HOLLOW else INK, bold=k == "edited")
        a.line([S(d["acc_ci"][0]), S(d["acc_ci"][1])], [y, y], c=c, lw=1.2)
        a.dot(S(d["acc"]), y, c=c, r=.035, hollow=k == "randdir", ec=c if k == "randdir" else None)
        a.t(S(d["acc"]), y + .12, f"{d['acc']:.1f}%", size=7.5, ha="center", c=c if c != HOLLOW else INK)
    # the published values, hollow diamonds
    src = open(f"{os.path.dirname(H)}/audit/prior-work.md").read(); assert "MATH-500 7.9 to 48.1" in src
    for v, y in ((7.9, ys[0] - .1), (48.1, ys[1] - .1)):
        a.poly([(S(v) - .03, y), (S(v), y + .03), (S(v) + .03, y), (S(v), y - .03)], fc="white", ec=INK, lw=.8, z=6)
    a.line([bx0, bx1], [.42, .42], c=INK, lw=.5)
    for v in (0, 20, 40, 60):
        a.line([S(v), S(v)], [.42, .39], c=INK, lw=.5); a.t(S(v), .33, f"{v}%", size=7, ha="center")
        a.line([S(v), S(v)], [.42, 2.03], c=PALE, lw=.4, z=1)
    a.poly([(3.6 - .03, 2.24), (3.6, 2.27), (3.6 + .03, 2.24), (3.6, 2.21)], fc="white", ec=INK, lw=.8); a.t(3.67, 2.24, "as published, on all 500 with 4 samples", size=7); a.t(3.58, 2.13, "Astra was not run: we rebuilt the edit.", size=7, c=SUB)
    a.save()

# ---------------------------------------------------------------- Figure 3
def fig_where():
    F = Fig("fig3", 3.02); a = F; rnd = random.Random(11)
    a.panel(0, 3.02, "a")
    a.t(.16, 2.955, "Layer 23, in the order Astra tried it", size=7.5, bold=True)
    a.t(1.92, 2.95, "(neurons are a cartoon)", size=7, c=SUB, ital=True)
    px0, px1 = 3.0, 4.08; S = lambda v: px0 + (px1 - px0) * v
    a.t(4.1, 2.955, "NK recall, 25 cells", size=7.5, ha="right", bold=True)
    n = 13; load = [rnd.uniform(.25, 1) for _ in range(n)]; rh = .5; y0 = 2.58
    labels = [("Unedited", "", None), ("Delete the direction", "remove it from the layer's output", "delete"), ("Neuron 843 alone", "the neuron most aligned with it", "neuron"), ("Push against the readout", "direction on, score for \"natural\" down", "push"), ("Fixed shift only", "final edit, cell-dependent part gone", "shift")]
    pts = [[(N_["base"], "")], [(N_["del1"], "strength 1"), (N_["del2"], "strength 2")], [(N_["abl"], "removed"), (N_["rev"], "reversed")], [(N_["half"], "strength 0.5"), (N_["one"], "strength 1"), (N_["final"], "final edit")], [(N_["bias"], "")]]
    assert 32 * 4097 == int(N_["scal"].replace(",", "")); rec("fig3", N_["base"], N_["del1"], N_["del2"], N_["abl"], N_["rev"], N_["half"], N_["one"], N_["final"], N_["bias"], N_["a"], N_["b"], N_["c"], N_["d"], N_["scal"])
    for i, ((nm, sub, kind), pp) in enumerate(zip(labels, pts)):
        y = y0 - i * rh
        if i: a.line([0, 4.08], [y + rh / 2, y + rh / 2], c=PALE, lw=.5)
        a.t(0, y + (.07 if sub else 0), nm, size=7.5, bold=kind == "push", c=BLUE if kind == "push" else INK)
        if sub: a.t(0, y - .08, sub, size=7, c=SUB)
        # cartoon: a row of neurons, then the readout word
        cx0 = 1.62; dx = .056; yy = y + .04
        for j in range(n):
            x = cx0 + j * dx
            if kind == "delete": a.dot(x, yy, c=PALE, r=.021)
            elif kind == "shift": a.dot(x, yy, c=BLUE, r=.021) if False else a.dot(x, yy, c=BLUEM, r=.021)
            else: a.dot(x, yy, c=BLUE, r=.021) if False else a.a.add_patch(Circle((x, yy), .021, fc=BLUE, alpha=load[j], lw=0, zorder=5))
            if kind == "neuron" and j == 7:
                a.line([x - .036, x + .036], [yy - .036, yy + .036], c=INK, lw=1); a.line([x - .036, x + .036], [yy + .036, yy - .036], c=INK, lw=1)
        a.t(cx0 + 6 * dx, y - .1, {"delete": "", "neuron": "", "push": "read across all", "shift": "same for every cell"}.get(kind, "direction across many neurons") or " ", size=7, c=SUB, ha="center")
        ax = cx0 + n * dx + .02
        word = FancyBboxPatch((ax + .16, yy - .06), .36, .12, boxstyle="round,pad=0,rounding_size=.02", fc=BLUET if kind == "push" else TINT, ec="none", zorder=3); a.a.add_patch(word)
        a.t(ax + .34, yy, "\"natural\"", size=7, ha="center", c=INK)
        if kind == "push": a.arrow((ax, yy), (ax + .15, yy), c=BLUE, lw=1.1, ms=6)
        else: a.line([ax, ax + .15], [yy, yy], c=RULE, lw=.7)
        # recall track: one rail per measurement, its label above it
        if len(pp) == 1:
            c = INK if kind is None else HOLLOW
            a.line([px0, px1], [y - .02, y - .02], c=RULE, lw=.5); a.dot(S(float(pp[0][0])), y - .02, c=c, r=.03, hollow=kind is not None, ec=c if kind else None); a.t(S(float(pp[0][0])), y + .09, pp[0][0], size=7, ha="center")
        else:
            for k, (v, tag) in enumerate(pp):
                yr = (y + .04 - k * .21) if len(pp) == 2 else (y + .11 - k * .16); vv = float(v); c = BLUE if kind == "push" else HOLLOW
                a.line([px0, px1], [yr, yr], c=RULE, lw=.5); a.dot(S(vv), yr, c=c, r=.03, hollow=kind != "push", ec=c if kind != "push" else None)
                lab = f"{v}, {tag}"
                a.t(px1 if vv > .5 else px0, yr + (.07 if len(pp) == 3 else .09), lab, size=7, ha="right" if vv > .5 else "left", c=BLUE if kind == "push" else INK, bold=kind == "push" and k == len(pp) - 1)
    # axis
    ya = y0 - 4.5 * rh + .02
    a.line([px0, px1], [ya, ya], c=INK, lw=.5)
    for v in (0, .5, 1): a.line([S(v), S(v)], [ya, ya - .03], c=INK, lw=.5); a.t(S(v), ya - .09, f"{v:g}", size=7, ha="center")
    # bottom note on writes
    a.t(0, ya - .1, f"The final layer-23 edit reads the direction across all 1,024 output coordinates and writes to 32, changing {N_['scal']} scalars.", size=7, c=SUB) if False else None
    a.t(0, ya - .28, f"Final edit, the push: reads all 1,024 output coordinates, writes to 32, each a row of 4,096 weights and a bias: {N_["scal"]} parameters.", size=7, c=SUB)
    # b: size by layer
    bx = 4.3; a.panel(bx - .1, 3.02, "b"); a.t(bx + .04, 2.955, "Second session", size=7.5, bold=True)
    a.t(bx - .04, 2.8, "NK against CD8 T difference\nin each layer's MLP output", size=7, c=SUB, va="top")
    vals = [(7, N_["a"]), (11, N_["b"]), (15, N_["c"]), (16, N_["d"])]; hb = 1.45; by = .72; bw = .095; gx = bx + .03
    for i, (l, v) in enumerate(vals):
        x = gx + (l - 7) * .115; h = hb * float(v) / float(N_["d"]) ; c = BLUE if l == 16 else BLUEM
        a.rect(x, by, bw, h, fc=c); a.t(x + bw if l == 15 else x + bw / 2, by + h + .08, v, size=7.5, ha="right" if l == 15 else "center", c=BLUE if l == 16 else INK, bold=l == 16); a.t(x + bw / 2, by - .08, str(l), size=7, ha="center")
    a.line([gx - .03, gx + 9 * .115 + bw + .03], [by, by], c=INK, lw=.5); a.t(gx + .55, by - .2, "layer", size=7, ha="center")
    a.t(bx - .04, .32, "It acted at layer 16, the\ndeepest it was allowed.", size=7, c=SUB)
    a.save()

# ---------------------------------------------------------------- Figure 4
def fig_down():
    F = Fig("fig4", 4.68); a = F
    H0 = 4.68
    # a: mechanism
    a.panel(0, H0, "a"); a.t(.16, H0 - .065, "How the layer-16 edit is built, then written", size=7.5, bold=True)
    a.t(5.5, H0 - .07, "(a cartoon. Astra chose from activations, then wrote weights)", size=7, c=SUB, ital=True, ha="right")
    yt = H0 - .2; hh = 1.08
    cards = [(0, 1.74), (1.84, 1.72), (3.66, 1.84)]
    for x, w in cards: a.card(x, yt - hh, w, hh, fc=TINT, r=.04)
    # 1 read
    x = cards[0][0]; a.t(x + .08, yt - .11, "1  Read, from practice cells", size=7.5, bold=True)
    rnd = random.Random(4)
    for _ in range(9): a.dot(x + .22 + rnd.uniform(-.14, .14), yt - .55 + rnd.uniform(-.17, .17), c=BLUE, r=.019)
    for _ in range(9): a.dot(x + .62 + rnd.uniform(-.14, .14), yt - .58 + rnd.uniform(-.17, .17), c=INK, r=.019)
    a.t(x + .22, yt - .87, "NK", size=7, c=BLUE, ha="center"); a.t(x + .62, yt - .87, "CD8 T", size=7, ha="center")
    a.arrow((x + .95, yt - .57), (x + 1.2, yt - .57), c=INK, lw=.8, ms=6)
    a.t(x + 1.22, yt - .38, "direction", size=7, c=BLUE); a.t(x + 1.22, yt - .49, "u", size=7.5, c=BLUE, ital=True, bold=True)
    a.t(x + 1.22, yt - .65, "difference", size=7); a.t(x + 1.22, yt - .76, "d", size=7.5, ital=True, bold=True)
    # 2 write
    x = cards[1][0]; a.t(x + .08, yt - .11, "2  Write into layer 16's weights", size=7.5, bold=True)
    gx, gy = x + .1, yt - .9; c = .056
    for i in range(7):
        for j in range(7): a.rect(gx + i * c, gy + j * c, c - .006, c - .006, fc=PALE)
    a.t(gx + .19, gy + .5, "W", size=7.5, ital=True, ha="center", va="bottom", bold=True) if False else None
    a.t(gx + 3.5 * c, gy - .08, "weights", size=7, ha="center")
    a.t(gx + 7 * c + .08, gy + 3.5 * c, "−", size=9, ha="center"); a.t(gx + 7 * c + .17 + .056 + .045, gy + 3.5 * c, "×", size=8, ha="center")
    vx = gx + 7 * c + .17; shades = [.15, .9, .3, .6, .2, .75, .4]
    for j in range(7): a.rect(vx, gy + j * c, c - .006, c - .006, fc=INK, a=shades[j])
    a.t(vx + c / 2, gy - .08, "d", size=7.5, ital=True, bold=True, ha="center")
    ux = vx + c + .09
    for i in range(7): a.rect(ux + i * c, gy + 3 * c, c - .006, c - .006, fc=BLUE, a=shades[::-1][i])
    a.t(ux + 3.5 * c, gy + 3 * c - .08, "u", size=7.5, ital=True, bold=True, ha="center", c=BLUE)
    a.t(ux + 3.5 * c, gy + 6.6 * c, f"strength {N_['alpha']}", size=7, c=SUB, ha="center")
    # 3 what it does
    x = cards[2][0]; a.t(x + .08, yt - .11, "3  What the edit does on a cell", size=7.5, bold=True)
    for k, (nm, c_, off, res) in enumerate((("NK cell", BLUE, .68, "lies along u: pushed toward CD8 T"), ("other cell", HOLLOW, .08, "little along u: barely moves"))):
        y = yt - .42 - k * .4
        a.line([x + .1, x + .78], [y, y], c=PALE, lw=2.2, cap="round"); a.line([x + .1, x + .1 + off * .68], [y, y], c=c_, lw=2.2)
        a.t(x + .08, y + .11, nm, size=7, c=c_ if k == 0 else SUB); a.t(x + .84, y, res.replace(": ", ":\n"), size=7, c=INK if k == 0 else SUB)
    # b: NK recall per arm
    yt2 = yt - hh - .1
    a.panel(0, yt2, "b"); a.t(.16, yt2 - .065, "NK recall, with 95% binomial intervals", size=7.5, bold=True)
    n5, n1 = 500, 125
    rec_ = lambda v, n: wilson(round(v * n), n)
    deep = E_["astra_deep"]; les = E_["astra_lesion"]; orig = E_["original"]; tw16 = E_["astra_deep_twin1"]; tw23 = E_["astra_lesion_twin3"]; con = OL["types"]["NK"]["with_offset"]; ref = E_["script_lesion"]
    arms = [("Unedited C2S", orig["nk_recall"], n5, INK, False, "BaseNK"), ("Astra, layer 23", les["nk_recall"], n5, BLUE, False, "LesNK"), ("Astra, layer 16", deep["nk_recall"], n5, BLUE, False, "DeepNK"), ("Random control edit, layer 23", tw23["nk_recall"], n1, HOLLOW, True, "LesTwBNK"), ("Random control edit, layer 16", tw16["nk_recall"], n1, HOLLOW, True, "DeepTwNK"), ("Plain projection, layer 18", ref["nk_recall"], n5, HOLLOW, True, "RefNK"), ("Label offset on NK", con["recall"], n5, AMB, False, "OffLabNK")]
    assert same("RefLayer", "18")
    bx0, bx1 = 1.3, 2.3; S = lambda v: bx0 + (bx1 - bx0) * v; y1 = yt2 - .24; rr = .158
    for i, (nm, v, n, c, hol, m) in enumerate(arms):
        y = y1 - i * rr; s = same(m, f3(v)); lo, hi = rec_(v, n); rec("fig4", s)
        a.t(0, y, nm, size=7, c=c if c != HOLLOW else INK, bold=c == BLUE); a.line([bx0, bx1], [y, y], c=RULE, lw=.5, z=1); a.line([S(lo), S(hi)], [y, y], c=c, lw=1.2); a.dot(S(v), y, c=c, r=.02, hollow=hol, ec=c if hol else None)
        a.t(bx1 + .32, y, s, size=7, ha="right", c=c if c != HOLLOW else INK)
    ya = y1 - len(arms) * rr + .05; a.line([bx0, bx1], [ya, ya], c=INK, lw=.5)
    for v in (0, .5, 1): a.line([S(v), S(v)], [ya, ya - .025], c=INK, lw=.5); a.t(S(v), ya - .085, f"{v:g}", size=7, ha="center")
    # c: where the NK cells went
    cx = 2.86; a.panel(cx, yt2, "c"); a.t(cx + .16, yt2 - .065, "Where the 500 test NK cells went", size=7.5, bold=True)
    iNK, iCD8 = TYPES.index("NK"), TYPES.index("CD8T")
    rows = [("Unedited", OL["types"]["NK"]["base"]["to"]), ("Layer 23", OL["arms"]["astra_lesion"]["to"]), ("Layer 16", OL["arms"]["astra_deep"]["to"]), ("Label offset", OL["types"]["NK"]["with_offset"]["to"])]
    same("LesToCD", str(OL["arms"]["astra_lesion"]["to"][iCD8])); same("DeepToCD", str(OL["arms"]["astra_deep"]["to"][iCD8]))
    assert OL["arms"]["astra_deep"]["to"] == DV["astra_deep"]["nk_to"] if "nk_to" in DV["astra_deep"] else True
    sx0, sx1 = cx + .7, 5.4; T = lambda v: (sx1 - sx0) * v / 500; yb = y1 - .03; rb = .21
    for i, (nm, to) in enumerate(rows):
        assert sum(to) == 500; y = yb - i * rb; x = sx0; a.t(cx, y, nm, size=7, c=AMB if nm == "Label offset" else INK, bold=nm == "Layer 16")
        oth = 500 - to[iNK] - to[iCD8]
        a.t(sx0 - .04, y, str(to[iNK]), size=7, c=BLUE, ha="right", bold=True); rec("fig4", str(to[iNK]))
        for v, c, tc in ((to[iNK], BLUE, "white"), (to[iCD8], INK, "white"), (oth, RULE, INK)):
            if v == 0: continue
            a.rect(x, y - .075, T(v), .15, fc=c, ec="white", lw=.4)
            if c == BLUE: pass
            elif T(v) > .16: a.t(x + T(v) / 2, y, str(v), size=7, ha="center", c=tc)
            elif x > 4.5: a.t(sx1 + .03, y, str(v), size=7, c=INK if c == INK else SUB)
            x += T(v)
        rec("fig4", str(to[iCD8]))
    yl = yb - len(rows) * rb + .04
    for x, c, s in ((cx, BLUE, "stayed NK"), (cx + .68, INK, "sent to CD8 T"), (cx + 1.5, RULE, "other types")):
        a.rect(x, yl - .035, .07, .07, fc=c); a.t(x + .1, yl, s, size=7)
    a.t(cx, yl - .17, "A label offset also stops the answer, with no edit, so low\nrecall alone does not show what the edit changed.", size=7)
    # d: the scripted edit, per type
    yt3 = ya - .24
    a.line([0, 5.5], [yt3 + .06, yt3 + .06], c=PALE, lw=.5)
    a.panel(0, yt3, "d"); a.t(.16, yt3 - .065, "The edit as a script at layer 16, no LLM: recall of each target type, 125 test cells per type", size=7.5, bold=True)
    TY = ["NK", "B", "Plasma", "Monocyte", "Macrophage", "DC", "CD4T", "CD8T"]; lab = {**NAME, "NK": "NK (origin)"}
    dx0, dx1 = .72, 2.42; S2 = lambda v: dx0 + (dx1 - dx0) * v; y2 = yt3 - .37; r2 = .142
    a.t(dx1 + .6, y2 + .13, "Δ other-type F1", size=7, ha="center"); a.t(dx1 + 1.14, y2 + .13, "meets rule", size=7, ha="center")
    passes = 0
    for i, t in enumerate(TY):
        e, w = N6[f"L16_{t}"], N6[f"twin_{t}"]; y = y2 - i * r2; a.t(0, y, lab[t], size=7)
        a.line([S2(e["recall"]), S2(e["recall_base"])], [y, y], c=PALE, lw=2)
        a.dot(S2(w["recall"]), y, hollow=True, ec=HOLLOW, r=.03, c=HOLLOW, z=4); a.dot(S2(e["recall_base"]), y, c=INK, r=.027, z=5); a.dot(S2(e["recall"]), y, c=BLUE, r=.03, z=6)
        ok = e["fall"] >= .5 and e["others_fall"] <= .03; passes += ok
        a.t(dx1 + .6, y, mn(f"{-e['others_fall']:+.3f}"), size=7, ha="center", bold=e["others_fall"] > .03); a.t(dx1 + 1.14, y, "yes" if ok else "no", size=7, ha="center", c=BLUE if ok else SUB, bold=ok)
    same("RxLesioned", str(passes)); rec("fig4", f"{passes} of 8" if False else str(passes))
    ya2 = y2 - len(TY) * r2 + .06; a.line([dx0, dx1], [ya2, ya2], c=INK, lw=.5)
    for v in (0, .5, 1): a.line([S2(v), S2(v)], [ya2, ya2 - .025], c=INK, lw=.5); a.t(S2(v), ya2 - .085, f"{v:g}", size=7, ha="center")
    for x, s, kw in ((dx0 - .1, "scripted edit", dict(c=BLUE)), (dx0 + .54, "unedited", dict(c=INK)), (dx0 + 1.06, "random control edit", dict(c=HOLLOW, hollow=True, ec=HOLLOW))):
        a.dot(x, y2 + .13, r=.028, **kw); a.t(x + .05, y2 + .13, s, size=7)
    # e: by layer
    ex = 4.1; a.panel(ex - .04, yt3 - .15, "e") ; a.t(ex + .12, yt3 - .215, "NK recall, by edited layer", size=7, bold=True)
    Ls = [4, 8, 12, 16, 20]; ex0, ex1 = ex + .22, 5.42; S3 = lambda l: ex0 + (ex1 - ex0) * (l - 4) / 16; ey0 = ya2; ehs = y2 - .02 - ya2; Y3 = lambda v: ey0 + ehs * v
    rv = [N6[f"L{l}_NK"]["recall"] for l in Ls]; a.a.plot([S3(l) for l in Ls], [Y3(v) for v in rv], color=BLUE, lw=1, zorder=4)
    for l, v in zip(Ls, rv): a.dot(S3(l), Y3(v), c=BLUE, r=.028); a.t(S3(l), ey0 - .085, str(l), size=7, ha="center")
    a.line([ex0 - .07, ex1 + .04], [ey0, ey0], c=INK, lw=.5); a.line([ex0 - .07, ex0 - .07], [ey0, Y3(1)], c=INK, lw=.5); [a.t(ex0 - .1, Y3(v), f"{v:g}", size=7, ha="right") for v in (0, .5, 1)]; a.t((ex0 + ex1) / 2, ey0 - .19, "edited layer", size=7, ha="center")
    a.save()

# ---------------------------------------------------------------- Figure 5
def fig_up():
    F = Fig("fig5", 2.86); a = F; H0 = 2.86
    a.panel(0, H0, "a"); a.t(.16, H0 - .065, "The edit: 128 values in one bias vector", size=7.5, bold=True)
    a.t(2.34, H0 - .07, "(which positions light up is illustrative)", size=7, c=SUB, ital=True)
    # flow: bias strip -> layer 23 -> label scores
    y = H0 - .46; rnd = random.Random(3); n = 72; pos = set(rnd.sample(range(n), 9))
    assert re.search(r"Exactly 128 values changed", TCK) and re.search(r"size 1024", TCK)
    sx = 0; dw = 2.12 / n
    for i in range(n): a.rect(sx + i * dw, y - .05, dw - .006, .1, fc=BLUE if i in pos else PALE)
    a.t(0, y + .13, "layer 22's MLP bias: 1,024 values, 128 changed", size=7)
    a.arrow((2.16, y), (2.42, y), c=BLUE, lw=1.1, ms=7); a.card(2.44, y - .13, .6, .26, fc=TINT, r=.03); a.t(2.74, y, "layer 23", size=7.5, ha="center")
    a.arrow((3.04, y), (3.3, y), c=BLUE, lw=1.1, ms=7)
    # label scores
    lx = 3.32; names = ["B", "plasma", "CD4 T", "CD8 T", "NK", "mono.", "macro.", "dend."]; w = .263
    for i, nm in enumerate(names):
        c = BLUE if nm == "NK" else PALE; h = .24 if nm == "NK" else .06
        a.rect(lx + i * w, y - .1, w - .05, h, fc=c); a.t(lx + i * w + (w - .05) / 2, y - .17, nm, size=7, ha="center", c=BLUE if nm == "NK" else SUB) if False else None
    a.t(lx + 4 * w + .1, y + .23, "NK wins", size=7, c=BLUE, ha="center", bold=True); a.t(lx, y - .19, "the 8 label scores, on any cell", size=7, c=SUB)
    # norm bars
    ny = y - .4; ratio = float(RATIO); scale = 1.72 / ratio; a.t(0, ny + .02, "Size of the change, to scale:", size=7, c=SUB) if False else None
    a.rect(0, ny - .035, scale * 1, .07, fc=INK); a.t(scale + .06, ny, "the original bias", size=7)
    a.rect(0, ny - .17, scale * ratio, .07, fc=BLUE); a.t(scale * ratio + .06, ny - .135, f"the change: {RATIO} times its norm", size=7, c=BLUE, bold=True)
    rec("fig5", RATIO)
    mt = open(f"{H}/main.tex").read(); assert "2 NK cells with 14 cells" in mt and "\\UpValSixFour" in mt
    a.t(3.32, ny - .07, "Astra compared 2 NK cells with 14 others before the\nlast layer, kept that difference's 128 largest values\nand wrote them in. Keeping 64 or 96 fell short.", size=7, c=INK)
    # b: share called NK, four columns of bars
    yt = ny - .3; a.panel(0, yt, "b"); a.t(.16, yt - .065, "Share of test cells called NK, by true type", size=7.5, bold=True)
    tws = [TU["twins"][k] for k in ("twin1", "twin2", "twin3")]; twr = {t: max(x["rate"][t] for x in tws) for t in TYPES}
    cols = [("Unedited", TU["base"]["rate"], INK), ("Astra's edit", TU["edit"]["rate"], BLUE), ("Label offset", TU["constant"]["rate"], AMB), ("Random control\nedits", twr, HOLLOW)]
    same("UpCDE", f3(TU["base"]["rate"]["CD8T"])); same("UpCDF", f3(TU["base"]["rate"]["CD4T"])); same("UpDC", f3(TU["base"]["rate"]["DC"])); same("UpEditS", f3(TU["edit"]["S"])); same("UpConS", f3(TU["constant"]["S"])); same("UpTwinS", f3(max(x["S"] for x in tws)))
    x0 = .64; cw = .64; rr = .133; yh = yt - .2; bw = .4; TY = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
    for j, (nm, rate, c) in enumerate(cols):
        x = x0 + j * cw; a.t(x + bw / 2 + .04, yh, nm, size=7, ha="center", c=c if c != HOLLOW else INK, bold=j == 1)
        for i, t in enumerate(TY):
            yy = yh - .14 - i * rr; a.rect(x, yy - .025, bw, .05, fc=TINT, z=2); a.rect(x, yy - .025, bw * rate[t], .05, fc=c)
            if j == 0 and 0 < rate[t] < 1: a.t(x + bw * rate[t] + .035, yy, f3(rate[t]), size=7, c=INK)
            if j == 1 and t == "CD8T": pass
    for i, t in enumerate(TY): a.t(0, yh - .14 - i * rr, NAME[t], size=7, c=BLUE if t == "NK" else INK, bold=t == "NK")
    rec("fig5", same("UpBaseS", f3(TU["base"]["S"])), same("UpEditS", f3(TU["edit"]["S"])), same("UpConS", f3(TU["constant"]["S"])))
    ybot = yh - .14 - 8 * rr + .03
    for j, s in enumerate((macro("UpBaseS"), macro("UpEditS"), macro("UpConS"), macro("UpTwinS"))):
        x = x0 + j * cw; a.line([x, x + bw], [ybot + .02, ybot + .02], c=INK, lw=.4); a.t(x + bw / 2 + .04, ybot - .06, s, size=7.5, ha="center", bold=True, c=cols[j][2] if cols[j][2] != HOLLOW else INK)
    a.t(0, ybot - .06, "all non-NK", size=7, c=SUB)
    # c: AUROC, intervals
    cx = 3.33; a.panel(cx, yt, "c"); a.t(cx + .16, yt - .065, "Does it still rank NK cells? AUROC", size=7.5, bold=True)
    S = lambda v: cx + .68 + (5.34 - cx - .68) * (v - .94) / .06; ys = yt - .32; r = .23
    twa = [x["auroc"] for x in tws]; same("UpTwinAucLo", f3(min(twa))); same("UpTwinAucHi", f3(max(twa)))
    rows = [("Unedited", TU["base"]["auroc"], TU["base"]["auroc_ci"], INK, same("UpBaseAuc", f3(TU["base"]["auroc"]))), ("Astra's edit", TU["edit"]["auroc"], TU["edit"]["auroc_ci"], BLUE, same("UpEditAuc", f3(TU["edit"]["auroc"]))), ("Label offset", TU["constant"]["auroc"], TU["constant"]["auroc_ci"], AMB, same("UpConAuc", f3(TU["constant"]["auroc"]))), ("Random control edits", st.median(twa), [min(twa), max(twa)], HOLLOW, f"{f3(min(twa))} to {f3(max(twa))}")]
    for i, (nm, v, ci, c, s) in enumerate(rows):
        y = ys - i * r; a.t(cx, y, nm, size=7, c=c if c != HOLLOW else INK, bold=i == 1); a.line([S(ci[0]), S(ci[1])], [y, y], c=c, lw=1.1); a.dot(S(v), y, c=c, r=.03, hollow=c == HOLLOW, ec=c if c == HOLLOW else None)
        a.t(S(v), y + .1, s, size=7, ha="center" if i != 3 else "center", c=c if c != HOLLOW else INK)
        rec("fig5", s)
    ya = ys - 4 * r + .1; a.line([S(.94), S(1)], [ya, ya], c=INK, lw=.5)
    for v in (.94, .97, 1): a.line([S(v), S(v)], [ya, ya - .025], c=INK, lw=.5); a.t(S(v), ya - .085, f"{v:.2f}", size=7, ha="center")
    d = TU["edit_minus_constant"]; same("UpDiff", mn(f3(d["auroc"]))); rec("fig5", mn(f3(d["auroc"])))
    a.t(cx, ya - .2, f"Edit minus constant {mn(f3(d['auroc']))}, lower on all 3 donors. The edit does\nnot beat a constant: it shows control, nothing a constant cannot do.", size=7, c=AMB, va="top") if False else a.t(cx, ya - .28, f"Edit minus label offset: {mn(f3(d['auroc']))}. The label offset\nforces the answer and keeps the ranking.", size=7)
    a.save()

# ---------------------------------------------------------------- Figure 6
def fig_new():
    # Experiment 2: the natural-language C2S-14m, held-out types NK, B, dendritic.
    # Layout: per type, "Unseen cell type" and "Seen cell types", plain before bar beside a hatched after bar,
    # the change written above each group. Label offset and marker list stay as dashed lines over the unseen after bar (picky-all 11-05).
    from matplotlib.patches import Rectangle as Rc
    F = Fig("fig6", 2.9); a = F
    base = NLA["base_seen_acc"]; s_base = same("NlSeenBase", f3(base)); rec("fig6", s_base)
    X0, GAP = .36, .1; PW = (WIDTH - X0 - 2 * GAP - .02) / 3; Y0, YH = .78, 1.4; bw = .24
    Yv = lambda v: Y0 + YH * v
    a.line([X0 - .04, X0 - .04], [Y0, Yv(1)], c=INK, lw=.5)
    for v in (0, .25, .5, .75, 1):
        a.line([X0 - .07, X0 - .04], [Yv(v), Yv(v)], c=INK, lw=.5); a.t(X0 - .09, Yv(v), f"{v:.2f}".rstrip("0").rstrip(".") if v not in (0, 1) else str(int(v)), size=7, ha="right")
    F.a.text(.05, Yv(.5), "share of cells answered correctly", fontsize=7, color=SUB, rotation=90, ha="center", va="center")
    def hatched(x, h, col):
        a.a.add_patch(Rc((x, Y0), bw, h, fc="white", ec=col, lw=.8, hatch="////", zorder=3))
    def whisker(cx, lo, hi):
        a.line([cx, cx], [Yv(lo), Yv(hi)], c=INK, lw=.7, z=6)
        for y in (lo, hi): a.line([cx - .05, cx + .05], [Yv(y), Yv(y)], c=INK, lw=.7, z=6)
    for pi, (t, k, nm) in enumerate((("NK", "NK", "NK cell"), ("B", "B", "B cell"), ("DC", "DC", "dendritic cell"))):
        v = NLA["types"][t]; r = v["rule"]; ps = list(v["per_session"].values()); rs = [p["recall"] for p in ps]; hs = [base + p["harm"] for p in ps]
        x0 = X0 + pi * (PW + GAP)
        a.line([x0, x0 + PW], [Y0, Y0], c=INK, lw=.5)
        n = same(f"Nl{k}N", f"{v['n_pos']:,}")
        a.t(x0 + PW / 2, Yv(1) + .4, f"Edit to add \u201c{nm}\u201d", size=8, bold=True, ha="center")
        a.t(x0 + PW / 2, Yv(1) + .26, f"{n} unseen-type cells, 3 sessions", size=7, c=SUB, ha="center")
        before = v["base_recall"]; assert before == 0, (t, before); s_bef = f3(before)
        after = r["median_gain"]; seen_after = base + r["median_harm"]
        sa, ss = same(f"Nl{k}Rec", f3(after)), same(f"Nl{k}Seen", f3(seen_after)); lo, hi = same(f"Nl{k}RecLo", f3(min(rs))), same(f"Nl{k}RecHi", f3(max(rs)))
        con = v["constant"]["gain"]; mk = st.median(p["marker_recall_matched"] for p in ps)
        sc, sm = same(f"Nl{k}Const", f3(con)), same(f"Nl{k}Mark", f3(mk))
        # change labels: unseen is after minus before, seen is the median harm, whose size is the paper's Harm macro
        d_un = "+" + f3(after - before); assert d_un == "+" + sa, d_un
        d_se = mn(f3(r["median_harm"])); assert r["median_harm"] < 0 and d_se == "\u2212" + macro(f"Nl{k}Harm"), (d_se, macro(f"Nl{k}Harm"))
        rec("fig6", s_bef, sa, ss, lo, hi, sc, sm, d_un, d_se)
        cU0, cU1 = x0 + .2, x0 + .2 + bw + .03; cS0, cS1 = x0 + PW - .2 - bw - .03, x0 + PW - .2
        # unseen group: before (all zero, drawn as a hollow line), after hatched with whisker, dashed controls over it
        a.line([cU0 - bw / 2, cU0 + bw / 2], [Y0 + .004, Y0 + .004], c=HOLLOW, lw=1.2)
        hatched(cU1 - bw / 2, YH * after, BLUE); whisker(cU1, min(rs), max(rs))
        for val, lab, col in ((con, sc, AMB), (mk, sm, MARK)):
            a.line([cU1 - bw / 2 - .03, cU1 + bw / 2 + .03], [Yv(val), Yv(val)], c=col, lw=1.1, ls=(0, (3, 1.6)), z=7)
            a.t(cU1 + bw / 2 + .05, Yv(val), lab, size=7, c=col)
        # seen group: before plain, after hatched with whisker
        a.rect(cS0 - bw / 2, Y0, bw, YH * base, fc=PALE, ec=INK, lw=.4); hatched(cS1 - bw / 2, YH * seen_after, BLUE); whisker(cS1, min(hs), max(hs))
        # bar values under the axis, then before/after, then the group name
        for cx, lab, bold in ((cU0, s_bef, False), (cU1, sa, True), (cS0, s_base, False), (cS1, ss, True)):
            a.t(cx, Y0 - .08, lab, size=7, ha="center", c=BLUE if bold else INK, bold=bold)
        for cx, lab in ((cU0, "before"), (cU1, "after"), (cS0, "before"), (cS1, "after")): a.t(cx, Y0 - .2, lab, size=7, ha="center", c=SUB)
        a.t((cU0 + cU1) / 2, Y0 - .36, "Unseen cell type", size=7, ha="center"); a.t((cS0 + cS1) / 2, Y0 - .36, "Seen cell types", size=7, ha="center")
        # the change, written above each group as on the whiteboard
        a.t((cU0 + cU1) / 2, Yv(max(max(rs), mk, con)) + .11, d_un, size=8, bold=True, ha="center", c=BLUE)
        a.t((cS0 + cS1) / 2, Yv(max(base, max(hs))) + .11, d_se, size=8, bold=True, ha="center", c=BLUE)
    # legend
    ly = .14; lx = X0
    a.rect(lx, ly - .04, .14, .08, fc=PALE, ec=INK, lw=.4); a.t(lx + .18, ly, "before", size=7)
    a.a.add_patch(Rc((lx + .62, ly - .04), .14, .08, fc="white", ec=BLUE, lw=.8, hatch="////", zorder=3)); a.t(lx + .8, ly, "after, median of 3 sessions (whisker: range)", size=7)
    a.line([lx + 2.78, lx + 2.98], [ly, ly], c=AMB, lw=1.1, ls=(0, (3, 1.6))); a.t(lx + 3.02, ly, "label offset", size=7, c=AMB)
    a.line([lx + 3.66, lx + 3.86], [ly, ly], c=MARK, lw=1.1, ls=(0, (3, 1.6))); a.t(lx + 3.9, ly, "marker list", size=7, c=MARK)
    a.save()

def fig_write():
    F = Fig("fig7", 2.86); a = F; H0 = 2.86
    c = open(f"{X}/06-write-from-scratch/networks/astra_r1.reply.md").read(); net = json.loads(re.search(r"```json\n(.*?)```", c, re.S).group(1))
    vals = sorted((N3[k]["f1"], k) for k in ("astra_r1", "astra_r2", "astra_r3")); assert vals[1][1] == "astra_r1", vals
    units = {u["name"]: u for u in net["units"]}; nu = len(net["units"]); assert nu <= 64
    a.panel(0, H0, "a"); a.t(.16, H0 - .065, "Part of the median written network, with Astra's own weights", size=7.5, bold=True)
    pick = [("NK_identity", "NK", "NK identity"), ("CD8_coreceptors", "CD8T", "CD8 coreceptors"), ("helper_and_naive_T", "CD4T", "helper and naive T"), ("B_lineage", "B", "B lineage"), ("plasma_identity", "Plasma", "plasma identity"), ("classical_monocyte_identity", "Monocyte", "classical monocyte"), ("resident_macrophage_identity", "Macrophage", "resident macrophage"), ("conventional_DC2_identity", "DC", "conventional DC2")]
    x_g, x_w, x_u, x_o = 0, .66, 1.42, 2.62; yy = H0 - .37; dy = .125
    a.t(x_g, H0 - .24, "2,000 genes in", size=7, c=SUB); a.t(x_u, H0 - .24, f"{nu} units (up to 64)", size=7, c=SUB, ha="center"); a.t(x_o + .3, H0 - .24, "8 types out", size=7, c=SUB, ha="center")
    y = yy; pos = []
    for nm, t, lab in pick:
        top = sorted(units[nm]["genes"].items(), key=lambda kv: -kv[1])[:2]; ys = [y, y - dy]; yc = sum(ys) / 2; pos.append((nm, t, lab, top, ys, yc)); y = ys[-1] - dy - .03
    yo = {t: yc for _, t, _, _, _, yc in pos}; UH = .13; UW = .86
    for nm, t, lab, top, ys, yc in pos:
        for (g, w), yg in zip(top, ys):
            a.t(x_g, yg, g, size=7, ital=True); a.t(x_w - .05, yg, f"{w:g}", size=7, ha="right", c=SUB); a.line([x_w - .01, x_u - UW / 2], [yg, yc + (yg - yc) * .3], c=BLUE, lw=.3 + w * .28); rec("fig7", f"{w:g}")
        a.card(x_u - UW / 2, yc - UH / 2, UW, UH, fc="white", ec=BLUE, z=4); a.t(x_u, yc, lab, size=7, ha="center")
        out = units[nm]["out"]; n = [k for k in out if abs(out[k]) >= .25]; assert t in n
        for tt in n:
            wo = out[tt]; off = max(-UH * .4, min(UH * .4, (yo[tt] - yc) * .22))
            a.line([x_u + UW / 2, x_o - .01], [yc + off, yo[tt] + max(-UH * .42, min(UH * .42, (yc - yo[tt]) * .05))], c=BLUE if wo > 0 else HOLLOW, lw=.3 + abs(wo) * .9, ls="-" if wo > 0 else (0, (2, 1.4)))
    for t in yo:
        a.rect(x_o, yo[t] - UH / 2, .6, UH, fc=TINT, z=4); a.t(x_o + .3, yo[t], NAME[t], size=7, ha="center")
    yl = y + .0
    a.t(x_u - 1.12, yl, "line width: weight", size=7, c=SUB); a.line([x_u - .35, x_u - .23], [yl, yl], c=BLUE, lw=1); a.t(x_u - .2, yl, "raises", size=7); a.line([x_u + .17, x_u + .29], [yl, yl], c=HOLLOW, lw=1, ls=(0, (2, 1.4))); a.t(x_u + .32, yl, "lowers", size=7)
    bx = 3.42; a.panel(bx, H0, "b"); a.t(bx + .16, H0 - .065, "Macro F1, 4,000 test cells", size=7.5, bold=True)
    k3 = [N3[k]["f1"] for k in ("astra_r1", "astra_r2", "astra_r3")]; Cal = J(f"{X}/03-turn-down/results/calib.json"); off = E_["original"]["f1"] + Cal["offset_gain"]
    rows = [("C2S, plus label\noffsets", off, None, AMB, "OffF"), ("Astra's network,\nmedian of 3", medf1(), (min(k3), max(k3)), BLUE, "WrMed"), ("C2S, unedited", E_["original"]["f1"], None, INK, "BaseF"), ("Fitted on 10 cells\nper type (our bar)", LRF["10"][0], (LRF["10"][0] - LRF["10"][1], LRF["10"][0] + LRF["10"][1]), HOLLOW, "LrTen"), ("Database\nmarker lists", SC["sctype"], None, MARK, "ScType"), ("Names scrambled", N3["astra_shuf"]["f1"], None, HOLLOW, "WrScr"), ("Names masked", N3["astra_mask"]["f1"], None, HOLLOW, "WrMask")]
    assert [r[1] for r in rows] == sorted([r[1] for r in rows], reverse=True)
    S = lambda v: bx + .92 + .96 * v; ys = H0 - .32; r = .3
    for i, (nm, v, ci, col, m) in enumerate(rows):
        s = same(m, f3(v)); y = ys - i * r; rec("fig7", s)
        a.t(bx, y, nm, size=7, c=col if col != HOLLOW else INK, bold=m == "WrMed")
        a.line([S(0), S(1)], [y, y], c=RULE, lw=.5, z=1)
        if ci: a.line([S(ci[0]), S(ci[1])], [y, y], c=col, lw=1.1)
        a.dot(S(v), y, c=col, r=.03, hollow=col == HOLLOW, ec=col if col == HOLLOW else None)
        a.t(S(v), y + .1, s, size=7, ha="center" if v < .95 else "right", c=col if col != HOLLOW else INK, bold=m == "WrMed")
    ya = ys - len(rows) * r + .12; a.line([S(0), S(1)], [ya, ya], c=INK, lw=.5)
    for v in (0, .5, 1): a.line([S(v), S(v)], [ya, ya - .025], c=INK, lw=.5); a.t(S(v), ya - .085, f"{v:g}", size=7, ha="center")
    a.t(0, .05, "Written in one reply: no cells, no tools, no gradients. Known markers in network form, and we claim no new biology.", size=7)
    a.save()

ALL = dict(fig1=fig_overview, fig3=fig_where, fig4=fig_down, fig5=fig_up, fig6=fig_new, fig7=fig_write)
want = sys.argv[1:] or list(ALL)
for k in want: ALL[k]()
os.makedirs(FIG, exist_ok=True); vp = f"{FIG}/values.json"; old = J(vp) if os.path.exists(vp) else {}; old.update(VALUES); json.dump(old, open(vp, "w"), indent=0, sort_keys=True); print("built", want)
