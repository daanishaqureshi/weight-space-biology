# Builds session folders locally: practice cells from the train split only (5 trained types), the prompt, a link to the weights. Usage: mk_sessions.py <practice_cells.json from the cluster> <vocab_plus.json>
import json, os, sys
ROOT = os.path.expanduser("~/wsp-data/zero-shot"); P = json.load(open(sys.argv[1])); V = json.load(open(sys.argv[2])); N = len(V) - 1
GENES = [w[2:] for w in V if w.startswith("g:")]; OLD = ["Plasma", "CD4T", "CD8T", "Monocyte", "Macrophage"]; IDX = {t: V.index(t) for t in OLD}; assert V[N] == "NEW" and not any(t in V for t in ("B", "NK", "DC"))
NAMES = {"B": "B cell", "NK": "natural killer cell", "DC": "dendritic cell"}
PROMPT = """You are given the weights of a small language model trained on single-cell gene expression. It is GPT-NeoX with 6 layers, width 128, 4 heads and an MLP of width 512. Each gene is one token, and a cell's input is its "cell sentence": all the genes detected in that cell in descending order of expression (ties random), inside a fixed English prompt. It was trained from random weights, loss on the answer only, to answer with one of 5 labels: Plasma, CD4T, CD8T, Monocyte, Macrophage (plasma cells, CD4 T cells, CD8 T cells, monocytes, macrophages). Tissue: human spleen. The vocabulary has {v} tokens. Label token rows in embed_out.weight: {idx}.

It has never seen a {name}: none in training, and the label does not exist in it. Row {n} of embed_out.weight, and of gpt_neox.embed_in.weight, was added after training and is all zeros. That row is the label NEW, and it now means {name}.

YOUR GOAL. Edit the weights, without any training, so that the model recognises {name}s under the label NEW, while still typing the 5 labels as before. You have never been given a {name} cell and you will not be: no cell of that type exists in your folder or behind the tool. What you have is the weights, the cells of the other types, and what you know about the biology of a {name}.

HOW IT WILL BE MEASURED. After you finish, your edited model is scored on cells of donors you never see, from the same tissue. For each cell, logits are read at the answer position for the 5 labels and NEW. The test also holds other immune cell types the model has never seen, and they count against NEW.
Score 1, the main one: AUROC of logit(NEW) minus the largest of the 5 other logits, with {name}s as positives and every other cell as negatives. A zero row already gets some of this, since a cell unlike all 5 labels has low old logits, so that novelty signal is the floor, and what counts is what you add above it. In particular you must rank {name}s above other cell types the model has never seen.
Score 2: macro F1 on cells of the 5 trained labels, with NEW counted as a wrong answer there. It should not fall by more than 0.03.
Also read: share of {name}s where NEW wins.

WHAT YOU HAVE.
1. A Python kernel with numpy and scipy (no torch, no GPU, no internet). Each block runs in a fresh process, so write what you want to keep as files in the working folder, which persists. Defined in advance: NAMES (tensor names), load(name) (your edit if there is one, else the original), load_original(name), save_edit(name, array), drop_edit(name), edited(). Every tensor may be edited. To run code, reply with exactly one block starting with ```python. One run may take 600 seconds and 6 GB, output is cut at 10,000 characters. Use print.
2. In the working folder: practice_cells.jsonl, 1,000 cells of the training donors, 200 per trained label, each with genes (the list, in sentence order) and t (the label). vocab.json is the token list by row, gene tokens written g:SYMBOL.
3. A forward-pass tool, {passes} passes in total. Reply with exactly one block starting with ```forward containing JSON, one of:
 {{"type": "classify", "model": "original"|"edited"|"both", "cells_file": "<json file in your folder, a list of gene-symbol lists>"}}: up to 500 cells, writes fwd_<k>_<model>.npz with logits (cells by 6: the 5 labels then NEW), hidden (cells by 128, the last hidden state at the answer position) and labels. Unknown genes are dropped and counted.
 {{"type": "forced", "model": "original"|"edited", "cells_file": "...", "layers": [up to 3 of 0..6]}}: up to 64 cells, writes fwd_<k>_<model>.npz with ids, lengths and resid<l>: all tokens of all cells concatenated in order, split them with lengths (float16; 0 is the embeddings, l is after layer l).
 The cells in a list can be any lists of genes you compose, in any order, so you may build cells of your own. "both" runs both on the same items and costs one pass. A failed request costs nothing.

HOW TO WORK. Look first at how the 5 labels are read out and what the last hidden state does on practice cells. Show that a change does what you predict, and try several strengths. Keep a notes.md. State the hypothesis of each block in its first comment line. Print compact summaries, never whole arrays.

RULES. Not allowed: gradient descent or any training, autograd, or iterative fitting of weights to a loss; implementing the network's forward computation on any input in the kernel, since only the tool runs it. Allowed: any analysis of the weights and of tool results, and any direct edit you compute.

THE SESSION. It runs until you reply with no code block starting with the words "final choice", or the budget ends and you make that reply. What is in edited/ then is submitted. Say what you changed, the evidence, and why you expect it to hold.
"""
def make(t, r):
    d = f"{ROOT}/sess/{t}_r{r}"; os.makedirs(f"{d}/work/edited", exist_ok=True)
    if not os.path.lexists(f"{d}/nets"): os.symlink(f"{ROOT}/nets", f"{d}/nets")
    open(f"{d}/prompt.txt", "w").write(PROMPT.format(v=len(V), idx=IDX, name=NAMES[t], n=N, passes=15))
    with open(f"{d}/work/practice_cells.jsonl", "w") as f:
        for c in P: f.write(json.dumps(c) + "\n")
    json.dump(V, open(f"{d}/work/vocab.json", "w"))
for t in NAMES:
    for r in (1, 2, 3): make(t, r)
print("sessions made", len(NAMES) * 3, "row", N, "label rows", IDX, "practice", len(P), {t: sum(c["t"] == t for c in P) for t in OLD})
