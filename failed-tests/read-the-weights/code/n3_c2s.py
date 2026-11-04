# Public C2S 410M prediction model on the coarse test cells used for the written networks. Reference only.
import json, os, glob, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
W = os.environ["W"]; snap = lambda r: glob.glob(f"{os.environ['HF_HOME']}/hub/models--{r.replace('/','--')}/snapshots/*")[0]; R = "vandijklab/C2S-Pythia-410m-cell-type-prediction"; DEV = "cuda"
tok = AutoTokenizer.from_pretrained(snap(R)); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"; m = AutoModelForCausalLM.from_pretrained(snap(R), dtype=torch.float32, attn_implementation="eager").to(DEV).eval()
TY = ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]
P = "The following is a list of {n} gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.\nCell sentence: {s}.\nThe cell type corresponding to these genes is:"
rows = [json.loads(l) for l in open(f"{W}/data/n3/coarse_sent.jsonl")]; rows = [r for r in rows if r["test"]]; y = np.array([r["y"] for r in rows])
labs = [tok(" " + t).input_ids for t in TY]; pr = [tok(P.format(n=len(r["s"].split()), s=r["s"])).input_ids for r in rows]; S = np.zeros((len(pr), 8))
@torch.no_grad()
def run():
    order = np.argsort([len(p) for p in pr]); pairs = [(i, j) for i in order for j in range(8)]
    for b in range(0, len(pairs), 48):
        q = pairs[b:b + 48]; seqs = [pr[i] + labs[j] for i, j in q]; L = max(map(len, seqs)); x = torch.full((len(seqs), L), tok.pad_token_id); a = torch.zeros_like(x)
        for k, s in enumerate(seqs): x[k, :len(s)] = torch.tensor(s); a[k, :len(s)] = 1
        lp = torch.log_softmax(m(input_ids=x.to(DEV), attention_mask=a.to(DEV)).logits.float(), -1)
        for k, (i, j) in enumerate(q): n, ln = len(pr[i]), len(labs[j]); S[i, j] = lp[k, n - 1:n + ln - 1].gather(1, torch.tensor(labs[j], device=DEV)[:, None]).sum().item()
run(); np.save(f"{W}/data/n3/c2s_scores.npy", S); p = S.argmax(1)
f = lambda y, p: np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in range(8)])
print("C2S coarse test macro F1", f(y, p), "acc", (p == y).mean(), "pred counts", np.bincount(p, minlength=8).tolist(), flush=True)
