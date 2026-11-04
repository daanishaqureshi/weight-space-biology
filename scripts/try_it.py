"""Apply one frozen edit to public C2S and score a few gene lists. Usage: try_it.py <turn-up|layer-16|layer-23>
The gene lists are written by hand from textbook markers. They are not measured cells, so this shows the edit acting, and the scored results are on the atlas."""
import os, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply_edit import apply_edit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL, REV = "vandijklab/C2S-Pythia-410m-cell-type-prediction", "122c0ad022342f070549ebb37f3840fc08325cc0"
EDITS = {"turn-up": "experiments/04-turn-up/edit/layer-22-128.npz", "layer-16": "experiments/03-turn-down/edit/layer-16.npz", "layer-23": "experiments/03-turn-down/edit/layer-23.npz"}
LABELS = ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]
HOUSE = "MALAT1 B2M TMSB4X RPL13 RPS27 RPL10 EEF1A1 RPS12 ACTB RPL41 HLA-B RPS18 TPT1 RPL32 HLA-A".split()
LISTS = {
 "B-like": "MS4A1 CD79A CD79B CD74 HLA-DRA IGHM CD37 BANK1 HLA-DQA1 CD52",
 "NK-like": "NKG7 GNLY KLRD1 PRF1 GZMB CTSW KLRF1 NCAM1 FCGR3A CST7",
 "CD8 T-like": "CD3D CD3E CD8A CD8B CCL5 GZMK TRAC TRBC2 IL7R CD2",
 "monocyte-like": "LYZ S100A8 S100A9 CD14 FCN1 VCAN CST3 FTL TYROBP LST1",
}
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device).eval()


def prompt(genes):
    return f"The following is a list of {len(genes)} gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.\nCell sentence: {' '.join(genes)}.\nThe cell type corresponding to these genes is:"


@torch.no_grad()
def call(genes):
    """Each label's summed log-probability after the prompt, the highest wins. This is how the paper scores C2S."""
    p = tok(prompt(genes)).input_ids; best = []
    for lab in LABELS:
        l = tok(" " + lab).input_ids; x = torch.tensor([p + l], device=device)
        lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
        best.append(sum(lp[len(p) - 1 + i, t].item() for i, t in enumerate(l)))
    return LABELS[int(np.argmax(best))]


which = sys.argv[1] if len(sys.argv) > 1 else "turn-up"
before = {k: call(v.split() + HOUSE) for k, v in LISTS.items()}
sd = dict(model.named_parameters()); npz = os.path.join(ROOT, EDITS[which]); import json
names = json.load(open(npz.replace(".npz", ".json")))["tensors"]
state = {n: sd[n].detach().cpu().numpy().astype(np.float32) for n in names}
meta = apply_edit(state, npz)
with torch.no_grad():
    for n in names: sd[n].copy_(torch.from_numpy(state[n]).to(device))
print(f"edit {which}: {sum(m['changed'] for m in meta.values()):,} values changed in {len(meta)} tensor(s), hashes match the frozen edit")
for k, v in LISTS.items():
    print(f"{k:14s} before: {before[k]:34s} after: {call(v.split() + HOUSE)}")
