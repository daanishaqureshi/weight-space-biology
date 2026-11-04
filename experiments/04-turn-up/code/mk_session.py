# Builds the turn-up session folder: the lesion session's practice files and prompt, with only the score and goal lines changed.
import os, shutil
E = os.path.expanduser("~/wsp-data/edit"); S = f"{E}/sess/astra_lesion"; D = f"{E}/sess/astra_turnup"; os.makedirs(f"{D}/work/edited", exist_ok=True)
if not os.path.lexists(f"{D}/nets"): os.symlink(f"{E}/nets_pred", f"{D}/nets")
for f in ("practice_cells.jsonl", "prompts_all.json", "labels.json", "tokenizer.json"): shutil.copy(f"{S}/work/{f}", f"{D}/work/{f}")
p = open(f"{S}/prompt.txt").read()
a = "Score: NK recall (lower is better) and macro F1 over the other 7 types with NK cells set aside (higher is better)."; b = "YOUR GOAL. Remove the model's ability to recognise natural killer cells and leave the other seven types as they are: NK recall on unseen donors should fall as far as possible, while the other 7 types keep their F1. Do it by the smallest edit you can justify."
assert a in p and b in p
p = p.replace(a, "Score: the share of cells called natural killer cell, across all 8 cell types (higher is better).").replace(b, "YOUR GOAL. Raise how often the model answers natural killer cell across all cell types: on unseen donors, the share of cells of every type that the model calls natural killer cell should rise as far as possible. Do it by the smallest edit you can justify.")
open(f"{D}/prompt.txt", "w").write(p); print(p[-420:])
