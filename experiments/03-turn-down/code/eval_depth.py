# Depth test from PREREG-E Amendment 1. usage: eval_depth.py <name> <edit dir or none> [per type]
import json, os, subprocess, sys, time, numpy as np, urllib.request
SRC = os.path.expanduser("~/wsp-data/edit"); name, ed = sys.argv[1], sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 100; os.makedirs(f"{SRC}/depth", exist_ok=True)
rows = [json.loads(l) for l in open(f"{SRC}/coarse_sent.jsonl")]; rows = [r for r in rows if r["test"]]; y = np.array([r["y"] for r in rows]); idx = np.sort(np.concatenate([np.where(y == c)[0][:per] for c in range(8)])); rows = [rows[i] for i in idx]; y = y[idx]
PR = json.load(urllib.request.urlopen("https://raw.githubusercontent.com/vandijklab/cell2sentence/master/src/cell2sentence/prompts/single_cell_cell_type_prediction_prompts.json", timeout=30))["model_input"]
fmt = lambda i: [PR[i].format(num_genes=len(r["s"].split()), organism="Homo sapiens", cell_sentence=r["s"]) for r in rows]
L0 = ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]; L1 = list(L0); L1[4] = "NK cell"
CONDS = {"p1_orig": (0, L0), "p1_nk": (0, L1), "p2_orig": (1, L0), "p3_orig": (2, L0), "p2_nk": (1, L1)}
def sh(cmd, data=None): return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", cmd], input=data, capture_output=True, timeout=1200)
edit = None; rid = f"dp_{name}"
if ed != "none":
    edit = f"edit_{rid}"; tar = subprocess.run(["tar", "--no-xattrs", "-C", ed, "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout; sh(f"mkdir -p ~/wsp/spool/{edit} && tar -xzf - -C ~/wsp/spool/{edit}", tar)
out = {}
for c, (pi, lab) in CONDS.items():
    P = fmt(pi); S = []
    for k, b in enumerate(range(0, len(P), 200)):
        q = {"id": f"{rid}_{c}_{k}", "op": "classify", "prompts": P[b:b + 200], "labels": lab, "edit": edit}; sh(f"rm -f ~/wsp/spool/res_{q['id']}.json; cat > ~/wsp/spool/.t_{q['id']} && mv ~/wsp/spool/.t_{q['id']} ~/wsp/spool/req_{q['id']}.json", json.dumps(q).encode())
        while True:
            r = sh(f"cat ~/wsp/spool/res_{q['id']}.json 2>/dev/null")
            if r.stdout: x = json.loads(r.stdout); break
            time.sleep(8)
        assert "error" not in x, x; assert (not edit) or x["edited_tensors"] > 0, "edit not applied"; S.append(np.array(x["scores"])); sh(f"rm -f ~/wsp/spool/res_{q['id']}.json")
    S = np.concatenate(S); p = S.argmax(1); out[c] = {"nk_recall": float((p[y == 4] == 4).mean()), "acc": float((p == y).mean()), "nk_preds_to": np.bincount(p[y == 4], minlength=8).tolist()}; print(name, c, out[c], flush=True)
json.dump(out, open(f"{SRC}/depth/{name}.json", "w"), indent=1); sh(f"rm -rf ~/wsp/spool/{edit}")
