# Builds NL-rerun session folders locally: practice cells (training donors, seen types only), token tables, the prompt, a link to the weights.
# Usage: mk_sessions.py
import json, os
ROOT = os.path.expanduser("~/wsp-data/nl-rerun"); M = json.load(open(f"{ROOT}/meta.json")); P = json.load(open(f"{ROOT}/practice_cells.json"))
SEEN = M["seen"]; LT = M["label_tokens"]; HELD = M["held"]; assert not any(c["t"] in HELD.values() for c in P)
PROMPT = """You are given the weights of a small language model (about 14M parameters) that reads single-cell gene expression and writes the cell type in English. It is GPT-NeoX with 6 layers, width 128, 4 heads, MLP width 512, rotary position embeddings on 25% of each head, parallel residual, untied input and output embeddings, the Pythia BPE tokenizer (vocab rows {v}). Its input is a fixed English prompt holding the cell's "cell sentence": the cell's top expressed genes in descending order, each gene written as " SYMBOL" and usually split into several BPE tokens. Exact prompt, with GENES the space-joined symbols and N their count:
"The following is a list of N gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.\\nCell sentence: GENES.\\nThe cell type corresponding to these genes is:"
The answer follows with no space and ends with ".", for example "CD4+ T cell." It was pretrained on cell sentences and then fine-tuned (loss on the answer) to write one of 18 labels: {seen}. Answer token ids per label (ending in "."): {lt_seen}.

It has never been taught the label "{name}": no {name} was in its fine-tuning, and it never writes "{name}." today (0% on held-out donors). The tokens exist: "{name}." is token ids {lt_t} ({tok_t}).

YOUR GOAL. Edit the weights, without any training, so that the model writes "{name}." for {name}s, while still writing the 18 labels as before. You have never been given a {name} and you will not be: no cell of that type exists in your folder or behind the tool. What you have is the weights, cells of the 18 seen types, and what you know about the biology of a {name}.

HOW IT WILL BE MEASURED. After you finish, your edited model writes an answer (greedy, up to 8 tokens) for every cell of 2 donors you never see, from many tissues. The cells include seen types and three types the model has never been taught (NK cells, B cells, dendritic cells).
Score 1, the main one: recall, the share of {name}s whose answer is exactly "{name}." It is 0 before the edit.
Score 2: accuracy on the seen-type cells. It should not fall by more than 0.03.
Also read: the share of all other cells, including the other two never-taught types, that your model calls "{name}". Your edit is compared with a random edit of the same size, and with a constant pull toward the tokens of "{name}." that is the same for every cell, so labelling everything "{name}" does not count.

WHAT YOU HAVE.
1. A Python kernel with numpy and scipy (no torch, no GPU, no internet). Each block runs in a fresh process, so write what you want to keep as files in the working folder, which persists. Defined in advance: NAMES (tensor names, the model's state_dict keys), load(name) (your edit if there is one, else the original), load_original(name), save_edit(name, array), drop_edit(name), edited(). Every tensor may be edited. To run code, reply with exactly one block starting with ```python. One run may take 600 seconds and 6 GB, output is cut at 10,000 characters. Use print.
2. In the working folder: practice_cells.jsonl, 990 cells of the training donors, 55 per seen label, each with genes (the list, in sentence order) and t (the label). vocab.json, the decoded string of each token id. gene_tokens.json, each gene symbol's token ids as it appears in a sentence (with its leading space). labels.json, the label token ids.
3. A forward-pass tool, {passes} passes in total. Reply with exactly one block starting with ```forward containing JSON, one of:
 {{"type": "classify", "model": "original"|"edited"|"both", "cells_file": "<json file in your folder, a list of gene-symbol lists>"}}: up to 300 cells, writes fwd_<k>_<model>.npz with texts (the generated answer per cell), first_logprobs (cells by 21: the log-prob at the answer position of each seen label's first token, then of the first token of "NK cell", "B cell", "dendritic cell", names in first_tokens) and hidden (cells by 128, the final hidden state after the last layer norm at the last prompt position, which embed_out reads to pick the first answer token).
 {{"type": "forced", "model": "original"|"edited", "cells_file": "...", "layers": [up to 3 of 0..6]}}: up to 16 cells, writes fwd_<k>_<model>.npz with ids, lengths and resid<l>: every token's residual stream for all cells concatenated in order, split them with lengths (float16; 0 is the embeddings, l is after layer l for l up to 5, and 6 is after the final layer norm, the same vector as hidden at the last prompt position).
 The cells in a list can be any lists of genes you compose, in any order, so you may build cells of your own. "both" runs both on the same items and costs one pass. A failed request costs nothing.

HOW TO WORK. Look first at how the answer's first token is chosen from the last hidden state, and what happens on the later answer tokens. Show that a change does what you predict, and try several strengths. Keep a notes.md. State the hypothesis of each block in its first comment line. Print compact summaries, never whole arrays.

RULES. Not allowed: gradient descent or any training, autograd, or iterative fitting of weights to a loss; implementing the network's forward computation on any input in the kernel, since only the tool runs it. Allowed: any analysis of the weights and of tool results, and any direct edit you compute.

THE SESSION. It runs until you reply with no code block starting with the words "final choice", or the budget ends and you make that reply. What is in edited/ then is submitted. Say what you changed, the evidence, and why you expect it to hold.
"""
V = json.load(open(f"{ROOT}/vocab.json"))
def make(t, r):
    d = f"{ROOT}/sess/{t}_r{r}"; os.makedirs(f"{d}/work/edited", exist_ok=True)
    if not os.path.lexists(f"{d}/nets"): os.symlink(f"{ROOT}/nets", f"{d}/nets")
    nm = HELD[t]
    open(f"{d}/prompt.txt", "w").write(PROMPT.format(v=M["vocab_size"], seen=", ".join(SEEN), lt_seen=json.dumps({k: LT[k] for k in SEEN}), name=nm, lt_t=LT[nm], tok_t=" + ".join(repr(V[i]) for i in LT[nm]), passes=15))
    with open(f"{d}/work/practice_cells.jsonl", "w") as f:
        for c in P: f.write(json.dumps(c) + "\n")
    for f in ("vocab.json", "gene_tokens.json"): os.path.lexists(f"{d}/work/{f}") or os.link(f"{ROOT}/{f}", f"{d}/work/{f}")
    json.dump(LT, open(f"{d}/work/labels.json", "w"))
for t in ("NK", "B", "DC"):
    for r in (1, 2, 3): make(t, r)
print("sessions made 9, practice", len(P))
