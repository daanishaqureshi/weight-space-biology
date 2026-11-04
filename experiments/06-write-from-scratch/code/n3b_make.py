# Fine-label episodes: same network form, 23 labels
import json, numpy as np, os
V = json.load(open("vocab.json"))["vocab"]; m = np.load(os.path.expanduser("~/wsp-data/n3/fine_meta.npz"), allow_pickle=True); F = m["types"].tolist()
P = f"""You will write the weights of a small neural network from scratch. You get no data, no training, no gradients and no tools. Every weight starts at zero and stays zero unless you set it. Reply once.

Task: the network classifies one human immune cell from single-cell RNA sequencing into one of {len(F)} types, labels from a multi-tissue organ-donor immune atlas: {"; ".join(F)}. Cells come from many tissues of adult organ donors, profiled with 10x. All labels are equally common in the test set.

Input: a binary vector over the {len(V)} genes below. x[gene] = 1 if that gene is among the 200 highest-count genes in that cell, else 0. A gene may be on in every type: ribosomal and housekeeping genes usually are. Genes high in a type can still be on in some cells of other types.

Network: h = ReLU(A x + a), logits = B h + b, predicted type = argmax logits. h has at most 64 units. You give A, a, B and b. Score: macro F1 on cells from donors you never see.

Output: reply with one JSON object in a ```json block and nothing after it:
{{"units": [{{"name": "<your label>", "bias": <a>, "genes": {{"<GENE>": <weight>, ...}}, "out": {{"<LABEL>": <B weight>, ...}}}}, ...], "type_bias": {{"<LABEL>": <b>, ...}}}}
Only genes in the list count. Before the JSON, say in a few lines what you relied on.

Genes:
{" ".join(V)}
"""
open("fine_prompt.txt", "w").write(P); print(len(P), len(F))
