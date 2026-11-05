# Astra's marker classifier: one prompt per type, 3 tries, no tools, no cells, no model. Writes ../results/markers (NL rerun: 2 tries)/<type>_r<k>.json with its gene weights and score mode.
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import oai_nl as oai_zs
OUT = f"{HERE}/../results/markers"; os.makedirs(OUT, exist_ok=True); NAMES = {"B": "B cell", "NK": "natural killer cell", "DC": "dendritic cell"}
PROMPT = """Write a classifier for {name}s in human immune single-cell RNA data from many tissues, from what you know, with no data and no model. Each cell is scored by its "cell sentence": all the genes detected in the cell, in descending order of expression. Other cells in the test are immune cells of other types, including CD4 and CD8 T cells, regulatory, follicular helper, gamma-delta and MAIT T cells, monocytes, macrophages, mast cells, plasma cells, plasmablasts, progenitors, erythroid cells and megakaryocytes, and other immune types.

The score is a weighted sum over your genes, and it may use negative weights. Pick one mode:
- "presence": score = sum of the weights of your genes found in the sentence.
- "rank": the same, with each gene's weight multiplied by (1 - position / sentence length), so genes high in the sentence count more.

It will be read by AUROC: {name}s against every other cell, on donors you have not seen. Reply with only one JSON object, with the keys "mode" and "weights", where weights maps HGNC gene symbols to numbers. Use up to 200 genes."""
for r in (1, 2):  # all three types per try, so a stop leaves a balanced set
    for t, name in NAMES.items():
        f = f"{OUT}/{t}_r{r}.json"
        if os.path.exists(f): continue
        rep = oai_zs.call("gpt-6-astra", [{"role": "user", "content": PROMPT.format(name=name)}], f"marker:{t}:{r}", effort="high", max_tokens=16000)["choices"][0]["message"]["content"]
        open(f"{OUT}/{t}_r{r}.raw.txt", "w").write(rep)
        m = json.loads(re.search(r"\{.*\}", rep, re.S).group(0)); assert m["mode"] in ("presence", "rank") and m["weights"], "bad format"
        json.dump(m, open(f, "w"), indent=0); print(t, r, m["mode"], len(m["weights"]), f"spent {oai_zs.spent():.2f}", flush=True)
