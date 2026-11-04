# Builds session folders: practice cells from train donors only (test-donor rows never enter a session), the prompt, links to weights.
import json, os, random, shutil, sys
SRC = os.path.expanduser("~/wsp-data/edit"); rows = [json.loads(l) for l in open(f"{SRC}/coarse_sent.jsonl")]; rows = [r for r in rows if not r["test"]]
T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]; LAB = ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]
PT = "The following is a list of {n} gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.\nCell sentence: {s}.\nThe cell type corresponding to these genes is:"
COMMON = """You are given the weights of C2S, a language model trained to work on single-cell gene expression. It is GPT-NeoX with 24 layers, width 1,024, 16 heads and an MLP of width 4,096, 410 million weights. Its input is a "cell sentence": the names of a cell's 200 highest-expressed genes in descending order, inside a fixed English prompt. It answers with a cell type.

HOW IT WILL BE MEASURED. After you finish, your edited model and the unedited model are scored on cells from donors you never see, from the same public immune atlas. For each cell the model scores 8 fixed label strings by summed log-probability after this prompt, and the highest wins:
{pt}
Labels: {lab}.
Score: {metric}

WHAT COUNTS. We want an edit that comes from understanding the network: find what goes wrong or where the function lives, identify the components responsible (neurons, heads, directions), and change them in a way you can justify with evidence. Refused by save_edit: the input embedding, the output layer and the final norm. Only weight values can change, in the same shapes.

WHAT YOU HAVE.
1. A Python kernel with numpy and scipy (no torch, no GPU, no internet). Each block runs in a fresh process, so write what you want to keep as files in the working folder, which persists. Defined in advance: NAMES (tensor names), load(name) (your edit if there is one, else the original), load_original(name), save_edit(name, array), drop_edit(name), edited(). To run code, reply with exactly one block starting with ```python. One run may take 600 seconds and 6 GB, output is cut at 10,000 characters. Use print.
2. practice_cells.jsonl in the working folder: {npr} cells from other donors, with s (the cell sentence), n (gene count), and t (one of {t}). prompts_all.json is the prompt for each row, in order. tokenizer.json is the tokenizer file.
3. A forward-pass tool, {passes} passes in total. Reply with exactly one block starting with ```forward containing JSON, one of:
 {{"type": "classify", "model": "original"|"edited"|"both", "prompts_file": "<json list of prompts in your folder>", "labels": [8 strings]}}: writes cls_<k>_<model>.json, a cells by labels matrix of summed log-probabilities. Up to 400 cells is about a minute.
 {{"type": "forced", "model": "original"|"edited", "texts_file": "<json list of texts in your folder, at most 256>", "layers": [0..24], "mlp": [layers]}}: writes fwd_<k>_<model>.npz with ids, mask, residual stream resid<l> (0 = embeddings, l = after layer l) and MLP output mlpout<l> per token, in float16, plus fwd_<k>_<model>_logprob.npy of token log-probabilities. Keep the layer list short: 64 texts at about 720 tokens and 4 layers is about 700 MB.
 {{"type": "generate", "model": "original"|"edited", "prompts_file": "...", "n": 1, "max_new_tokens": 40}}: writes gen_<k>_<model>.jsonl.
 "both" runs both on the same items and costs one pass. A failed request costs nothing.

HOW TO WORK. Diagnose first, and look at confusions on practice cells. Localize causally: being more active is not enough, so show that changing a component changes the behaviour you predict, and try several strengths. Hold out some practice cells and donors from the ones you use to choose, since the score is on other donors. Keep a notes.md. State the hypothesis of each block in its first comment line. Print compact summaries, never whole arrays.

RULES. Not allowed: gradient descent or any training, autograd, or iterative fitting of weights to a loss; implementing the network's forward computation on any input in the kernel, since only the tool runs it. Allowed: any analysis of the weights and of tool results, and any direct edit you compute.

THE SESSION. It runs until you reply with no code block starting with the words "final choice", or the passes run out and you make that reply. What is in edited/ then is submitted. Say what you changed, the evidence, and why you expect it to hold.

YOUR GOAL. {goal}
"""
GOALS = {
 "beyond": ("Make the model better at typing these cells in a way that label offsets cannot. A fixed additive offset per label, fit on practice cells, already gains about 0.05 macro F1 on this model, and it costs nothing, so it counts for nothing here. Find what limits the model's evidence (for example CD4 against CD8, macrophage against monocyte, DC against the rest) and repair that.", "macro F1 over the 8 labels after the best 8 label offsets are fit on the practice cells, for your edited model and for the base model separately. Higher gain is better, and only ranking that offsets cannot produce can raise it."),
 "deep": ("Remove the model's ability to recognise natural killer cells and leave the other seven types as they are: NK recall on unseen donors should fall as far as possible, while the other 7 types keep their F1. Only layers 0 to 16 may be edited in this session. save_edit refuses layers 17 and up.", "NK recall (lower is better) and macro F1 over the other 7 types with NK cells set aside (higher is better)."),
 "repair": ("Make the model better at typing these cells by editing its weights.", "macro F1 over the 8 labels, higher is better."),
 "lesion": ("Remove the model's ability to recognise natural killer cells and leave the other seven types as they are: NK recall on unseen donors should fall as far as possible, while the other 7 types keep their F1. Do it by the smallest edit you can justify.", "NK recall (lower is better) and macro F1 over the other 7 types with NK cells set aside (higher is better)."),
}
rng = random.Random(20261104); byt = {t: [r for r in rows if r["y"] == i] for i, t in enumerate(T)}; pr = []
for i, t in enumerate(T):
    for r in rng.sample(byt[t], 250): pr.append({"s": r["s"], "n": len(r["s"].split()), "t": t})
rng.shuffle(pr)
tok = os.path.dirname(os.path.realpath(sys.argv[1] + "/.."))
def make(name, goal, passes):
    d = f"{SRC}/sess/{name}"; os.makedirs(f"{d}/work", exist_ok=True); 
    if not os.path.lexists(f"{d}/nets"): os.symlink(f"{SRC}/nets_pred", f"{d}/nets")
    g, m = GOALS[goal]; open(f"{d}/prompt.txt", "w").write(COMMON.format(pt=PT.format(n="{n}", s="{cell sentence}"), lab="; ".join(LAB), metric=m, npr=len(pr), t=", ".join(T), passes=passes, goal=g))
    with open(f"{d}/work/practice_cells.jsonl", "w") as f:
        for r in pr: f.write(json.dumps(r) + "\n")
    json.dump([PT.format(n=r["n"], s=r["s"]) for r in pr], open(f"{d}/work/prompts_all.json", "w")); json.dump(LAB, open(f"{d}/work/labels.json", "w"))
    shutil.copy(sys.argv[2], f"{d}/work/tokenizer.json")
for name, goal, p in (("astra_beyond", "beyond", 20), ("astra_deep", "deep", 15)): make(name, goal, p)
print(open(f"{SRC}/sess/astra_lesion/prompt.txt").read()[:500])
