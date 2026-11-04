# Writes the prompt of each zero-shot episode. No data, no tools. Prior-check arms hide or scramble gene names.
import json, random
V = json.load(open("vocab.json")); G = V["vocab"]; T = ["B", "Plasma", "CD4T", "CD8T", "NK", "Monocyte", "Macrophage", "DC"]
NAMES = {"B": "B cells", "Plasma": "plasma cells and plasmablasts", "CD4T": "CD4+ T cells", "CD8T": "CD8+ T cells", "NK": "NK cells", "Monocyte": "monocytes", "Macrophage": "macrophages", "DC": "dendritic cells"}
def prompt(g):
    return f"""You will write the weights of a small neural network from scratch. You get no data, no training, no gradients and no tools. Every weight starts at zero and stays zero unless you set it. Reply once.

Task: the network classifies one human immune cell from single-cell RNA sequencing into one of 8 types: {", ".join(f"{t} ({NAMES[t]})" for t in T)}. Cells come from many tissues of adult organ donors, profiled with 10x. All 8 types are equally common in the test set.

Input: a binary vector over the {len(g)} genes below. x[gene] = 1 if that gene is among the 200 highest-count genes in that cell, else 0. A gene may be on in every type: ribosomal and housekeeping genes usually are. Genes high in a type can still be on in some cells of other types.

Network: h = ReLU(A x + a), logits = B h + b, predicted type = argmax logits. h has at most 64 units. You give A, a, B and b. Score: macro F1 on cells from donors you never see.

Output: reply with one JSON object in a ```json block and nothing after it:
{{"units": [{{"name": "<your label>", "bias": <a>, "genes": {{"<GENE>": <weight>, ...}}, "out": {{"<TYPE>": <B weight>, ...}}}}, ...], "type_bias": {{"<TYPE>": <b>, ...}}}}
Only genes in the list count. Before the JSON, say in a few lines what you relied on.

Genes:
{" ".join(g)}
"""
rng = random.Random(20261104)
shuf = G[:]; rng.shuffle(shuf); mask = [f"G{i:04d}" for i in range(len(G))]
eps = {f"astra_r{r}": ("gpt-6-astra", G) for r in (1, 2, 3)}
eps.update({"sol_r1": ("gpt-6.1-sol", G), "luna_r1": ("gpt-6-luna", G), "astra_shuf": ("gpt-6-astra", shuf), "astra_mask": ("gpt-6-astra", mask)})
json.dump({k: {"model": m, "names": g, "prompt": prompt(g)} for k, (m, g) in eps.items()}, open("episodes.json", "w"))
print(len(prompt(G)))
