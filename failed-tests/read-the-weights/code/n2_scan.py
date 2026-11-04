# Does the C2S generator have an obstacle like Qwen's loop? Generates sentences and counts repeats, stops and gene validity, with no edit.
import json, os, sys, glob, numpy as np, torch, collections
from transformers import AutoModelForCausalLM, AutoTokenizer
W = os.environ["W"]; DEV = "cuda" if torch.cuda.is_available() else "cpu"
snap = lambda r: glob.glob(f"{os.environ['HF_HOME']}/hub/models--{r.replace('/','--')}/snapshots/*")[0]
R = "vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation"
tok = AutoTokenizer.from_pretrained(snap(R)); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(snap(R), dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()
TY = {"B": "B cell", "Plasma": "plasma cell", "CD4T": "CD4-positive, alpha-beta T cell", "CD8T": "CD8-positive, alpha-beta T cell", "NK": "natural killer cell", "Monocyte": "monocyte", "Macrophage": "macrophage", "DC": "dendritic cell"}
P = "Generate a list of {n} genes in order of descending expression which represent a Homo sapiens cell of cell type {c}.\nCell sentence:"
real = [json.loads(l) for l in open(f"{W}/data/cells.jsonl")]; vocab = collections.Counter(g for r in real for g in r["s"].split())
NS = int(os.environ.get("NS", 16)); out = []
for name, kw in {"t1_k50": dict(do_sample=True, temperature=1.0, top_k=50), "t07_p9": dict(do_sample=True, temperature=0.7, top_p=0.9)}.items():
    torch.manual_seed(0)
    for k, c in TY.items():
        x = tok([P.format(n=200, c=c)] * NS, return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad(): g = m.generate(**x, max_new_tokens=int(os.environ.get("MAXNEW", 1024)), pad_token_id=tok.pad_token_id, **kw)
        for s in tok.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True):
            gs = s.strip().rstrip(".").split(); u = len(set(gs))
            out.append({"mode": name, "t": k, "n": len(gs), "uniq": u, "dup_frac": 1 - u / max(1, len(gs)), "in_vocab": sum(x in vocab for x in gs) / max(1, len(gs)), "head": " ".join(gs[:30]), "tail": " ".join(gs[-20:])})
json.dump(out, open(f"{W}/bio/n2_scan.json", "w"))
for mode in ("t1_k50", "t07_p9"):
    o = [r for r in out if r["mode"] == mode]
    print(mode, "mean n", np.mean([r["n"] for r in o]), "dup", np.mean([r["dup_frac"] for r in o]), "in_vocab", np.mean([r["in_vocab"] for r in o]), "uniq", np.mean([r["uniq"] for r in o]))
    print(o[0]["head"], "...", o[0]["tail"])
