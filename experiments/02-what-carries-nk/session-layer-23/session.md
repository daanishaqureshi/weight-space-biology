# Session log: the layer-23 session (Lesion)
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

(empty reply: the API returned no text this turn)

## Turn 2 (forward passes used so far: 0)

```python
# Hypothesis: NK recognition has a separable late-network component; first establish confusions and untouched evaluation splits.
import os, json, numpy as np
from collections import Counter
rows = [json.loads(x) for x in open("practice_cells.jsonl")]
prompts = json.load(open("prompts_all.json"))
types = ["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
labels = ["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]
print("Files:", os.listdir("."))
print("Fields:", list(rows[0]), "counts:", dict(Counter(x["t"] for x in rows)))
print("Tensor names:", NAMES[:16], "...", NAMES[-12:], "total", len(NAMES))
rng = np.random.default_rng(731)
dev, hold, final_hold, diag = [], [], [], []
for t in types:
    ix = np.array([i for i,r in enumerate(rows) if r["t"] == t])
    rng.shuffle(ix)
    dev.extend(ix[:25].tolist())
    hold.extend(ix[25:50].tolist())
    final_hold.extend(ix[50:100].tolist())
    diag.extend(ix[:8].tolist())
splits = {"dev":dev,"hold":hold,"final_hold":final_hold,"diag":diag,"baseline":dev+hold}
json.dump(splits, open("splits.json","w"))
json.dump(labels, open("labels.json","w"))
for k, ix in splits.items():
    json.dump([prompts[i] for i in ix], open(k+"_prompts.json","w"))
print("Split sizes:", {k:len(v) for k,v in splits.items()})
tok = json.load(open("tokenizer.json"))
print("Tokenizer model:", tok["model"]["type"])
vocab = tok["model"].get("vocab", {})
for word in ["natural","Ġnatural","Ġkiller","Ġcell","Ġmonocyte","Ġdendritic","ĠCD","ĠB"]:
    print("token",repr(word),vocab.get(word))
with open("notes.md","w") as f:
    f.write("# C2S NK circuit edit\n\n"
            "Goal: suppress NK recognition with minimal internal-weight edit, preserving other classes.\n"
            "No training or kernel network forwards. Deterministic stratified splits: "
            "25/type development, 25/type reserved validation, next 50/type final holdout; "
            "8/type development diagnostic subset.\n"
            "Donor identifiers will be used if provided; otherwise donor-level splitting cannot be guaranteed "
            "within the practice file. All practice donors differ from scored donors.\n"
            "Initial hypothesis: a selective late MLP output component mediates NK evidence.\n")
```

**Kernel output:**

~~~text
Files: ['labels.json', 'tokenizer.json', 'edited', 'practice_cells.jsonl', 'prompts_all.json']
Fields: ['s', 'n', 't'] counts: {'Monocyte': 250, 'Macrophage': 250, 'NK': 250, 'CD4T': 250, 'Plasma': 250, 'B': 250, 'CD8T': 250, 'DC': 250}
Tensor names: ['embed_out.weight', 'gpt_neox.embed_in.weight', 'gpt_neox.final_layer_norm.bias', 'gpt_neox.final_layer_norm.weight', 'gpt_neox.layers.0.attention.dense.bias', 'gpt_neox.layers.0.attention.dense.weight', 'gpt_neox.layers.0.attention.query_key_value.bias', 'gpt_neox.layers.0.attention.query_key_value.weight', 'gpt_neox.layers.0.input_layernorm.bias', 'gpt_neox.layers.0.input_layernorm.weight', 'gpt_neox.layers.0.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.0.mlp.dense_4h_to_h.weight', 'gpt_neox.layers.0.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.0.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.0.post_attention_layernorm.bias', 'gpt_neox.layers.0.post_attention_layernorm.weight'] ... ['gpt_neox.layers.9.attention.dense.bias', 'gpt_neox.layers.9.attention.dense.weight', 'gpt_neox.layers.9.attention.query_key_value.bias', 'gpt_neox.layers.9.attention.query_key_value.weight', 'gpt_neox.layers.9.input_layernorm.bias', 'gpt_neox.layers.9.input_layernorm.weight', 'gpt_neox.layers.9.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.9.mlp.dense_4h_to_h.weight', 'gpt_neox.layers.9.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.9.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.9.post_attention_layernorm.bias', 'gpt_neox.layers.9.post_attention_layernorm.weight'] total 292
Split sizes: {'dev': 200, 'hold': 200, 'final_hold': 400, 'diag': 64, 'baseline': 400}
Tokenizer model: BPE
token 'natural' 19293
token 'Ġnatural' 3626
token 'Ġkiller' 17830
token 'Ġcell' 894
token 'Ġmonocyte' 48251
token 'Ġdendritic' 30279
token 'ĠCD' 3437
token 'ĠB' 378
~~~

## Turn 3 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","prompts_file":"baseline_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 400 cells or texts. Returned: `Forward pass 1 of 20 done. {"original": {"file": "cls_1_original.json", "s": 46.3}}`

## Turn 4 (forward passes used so far: 1)

```python
# Hypothesis: baseline NK errors and late MLP writes will distinguish a class-specific circuit from generic cytotoxic-cell evidence.
import json, numpy as np
from collections import Counter
rows=[json.loads(x) for x in open("practice_cells.jsonl")]
sp=json.load(open("splits.json")); labels=json.load(open("labels.json"))
types=["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
scores=np.array(json.load(open("cls_1_original.json")))
print("Score shape:", scores.shape)
def metrics(s,ix):
    y=np.array([types.index(rows[i]["t"]) for i in ix]); p=s.argmax(1)
    cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
    keep=y!=4
    fs=[]
    for c in range(8):
        if c==4: continue
        tp=np.sum(keep&(y==c)&(p==c)); fp=np.sum(keep&(y!=c)&(p==c)); fn=np.sum(keep&(y==c)&(p!=c))
        fs.append(2*tp/max(2*tp+fp+fn,1))
    return cm, float(np.mean(p[y==4]==4)), float(np.mean(fs))
for name, ss in [("dev",scores[:200]),("hold",scores[200:])]:
    cm,rec,f1=metrics(ss,sp[name])
    print(name,"NK recall",rec,"non-NK macro F1",round(f1,4))
    print("Rows truth / columns prediction",types); print(cm)
prompts=json.load(open("prompts_all.json"))
json.dump([prompts[i]+" "+labels[types.index(rows[i]["t"])] for i in sp["diag"]],open("diag_texts.json","w"))
v=json.load(open("tokenizer.json"))["model"]["vocab"]
E=load_original("embed_out.weight").astype(np.float32)
print("Output shape",E.shape)
for s in ["natural","Ġnatural","killer","Ġkiller","plasma","Ġplasma","monocyte","Ġmonocyte","macrophage","Ġmacrophage"]:
    print(s,v.get(s))
# Weight-only localization: which MLP columns most strongly write the natural-token direction?
d=E[v["Ġnatural"]]; d=d-d.mean(); d=d/np.linalg.norm(d)
np.save("natural_direction.npy",d)
summ=[]
for l in range(24):
    W=load_original(f"gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight").astype(np.float32)
    proj=d@W
    norms=np.linalg.norm(W,axis=0)
    js=np.argsort(proj)[-3:][::-1]
    summ.append((l,round(float(proj.max()),3),round(float((proj/norms).max()),3),js.tolist()))
print("MLP natural projections (layer,max projection,max cosine,top columns):")
for z in summ: print(z)
with open("notes.md","a") as f:
    f.write("\n## Baseline\n")
    for name,ss in [("dev",scores[:200]),("hold",scores[200:])]:
        cm,r,m=metrics(ss,sp[name]); f.write(f"{name}: NK recall={r:.3f}, other-7 macro F1={m:.4f}.\n")
    f.write("Practice rows expose only s,n,t, not donor identifiers; splits are stratified cell holdouts, not claimed donor holdouts.\n")
```

**Kernel output:**

~~~text
Score shape: (400, 8)
dev NK recall 0.96 non-NK macro F1 0.876
Rows truth / columns prediction ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']
[[25  0  0  0  0  0  0  0]
 [ 4 21  0  0  0  0  0  0]
 [ 0  0 24  1  0  0  0  0]
 [ 0  0  2 20  3  0  0  0]
 [ 0  0  0  1 24  0  0  0]
 [ 0  0  0  0  0 25  0  0]
 [ 0  0  0  0  0  7 18  0]
 [ 2  0  0  0  0  3  1 19]]
hold NK recall 1.0 non-NK macro F1 0.894
Rows truth / columns prediction ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']
[[25  0  0  0  0  0  0  0]
 [ 2 23  0  0  0  0  0  0]
 [ 0  0 22  2  1  0  0  0]
 [ 0  0  2 21  2  0  0  0]
 [ 0  0  0  0 25  0  0  0]
 [ 0  0  0  0  0 25  0  0]
 [ 0  0  0  0  0  7 18  0]
 [ 1  0  0  0  0  3  0 21]]
Output shape (50304, 1024)
natural 19293
Ġnatural 3626
killer None
Ġkiller 17830
plasma None
Ġplasma 6532
monocyte None
Ġmonocyte 48251
macrophage None
Ġmacrophage 30719
MLP natural projections (layer,max projection,max cosine,top columns):
(0, 0.061, 0.095, [2472, 1569, 1507])
(1, 0.067, 0.109, [508, 3446, 4017])
(2, 0.075, 0.119, [2411, 1333, 3475])
(3, 0.079, 0.107, [3495, 950, 3606])
(4, 0.079, 0.107, [2547, 2070, 3623])
(5, 0.08, 0.102, [943, 2709, 154])
(6, 0.091, 0.106, [2424, 902, 3622])
(7, 0.092, 0.11, [2934, 928, 1814])
(8, 0.068, 0.111, [1818, 3926, 2314])
(9, 0.074, 0.1, [3281, 1500, 3240])
(10, 0.071, 0.104, [1288, 2187, 462])
(11, 0.074, 0.119, [2195, 12, 3831])
(12, 0.074, 0.108, [502, 3102, 1370])
(13, 0.078, 0.122, [4005, 2058, 1777])
(14, 0.074, 0.11, [1842, 692, 4012])
(15, 0.09, 0.102, [816, 3170, 267])
(16, 0.106, 0.126, [413, 1977, 479])
(17, 0.091, 0.135, [1496, 414, 1187])
(18, 0.093, 0.113, [194, 3706, 1725])
(19, 0.114, 0.145, [2956, 3175, 3019])
(20, 0.108, 0.122, [1670, 805, 4073])
(21, 0.109, 0.129, [600, 3163, 2487])
(22, 0.115, 0.097, [427, 2884, 3506])
(23, 0.128, 0.11, [3684, 3404, 2063])
~~~

## Turn 5 (forward passes used so far: 1)

```forward
{"type":"forced","model":"original","texts_file":"diag_texts.json","layers":[18,20,22,23,24],"mlp":[19,21,22,23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 64 cells or texts. Returned: `Forward pass 2 of 20 done. {"original": {"shapes": {"ids": [64, 760], "mask": [64, 760], "resid18": [64, 760, 1024], "resid20": [64, 760, 1024], "resid22": [64, 760, 1024], "resid23": [64, 760, 1024], "resid24": [64, 760, 1024], "mlpout19": [64, 760, 1024], "mlpout21": [64, 760, 1024], "mlpout22": [64, 760, 1024], "mlpout23": [64, 760, 1024]}, "mean_logprob": -1.5044462054867531, "s": 17.4}}`

## Turn 6 (forward passes used so far: 2)

```python
# Hypothesis: NK-specific evidence is written at the answer boundary by one of the late MLPs, not merely throughout gene tokens.
import json, numpy as np, os
z=np.load("fwd_2_original.npz")
ids=z["ids"]; mask=z["mask"]
tok=json.load(open("tokenizer.json")); v=tok["model"]["vocab"]; iv={i:s for s,i in v.items()}
for i in [0,8,16,24,32,40,48,56]:
    n=int(mask[i].sum()); print(i,[(int(t),iv.get(int(t),"?")) for t in ids[i,n-18:n]])
print("files",z.files)
# Exact prompt endpoint is immediately before space-prefixed label token.
starts=[v[x] for x in ["ĠB","Ġplasma","ĠCD","ĠCD","Ġnatural","Ġmonocyte","Ġmacrophage","Ġdendritic"]]
pos=[]
for i in range(64):
    n=int(mask[i].sum()); hits=np.flatnonzero(ids[i,:n]==starts[i//8])
    pos.append(int(hits[-1]-1))
print("Answer positions",pos)
np.save("diag_positions.npy",pos)
# Analysis of recorded activations and output weights only (no network forward).
E=load_original("embed_out.weight").astype(np.float32)
ln=load_original("gpt_neox.final_layer_norm.weight").astype(np.float32)
labelvec=E[starts]*ln[None,:]; labelvec-=labelvec.mean(axis=1,keepdims=True)
d=labelvec[4]-np.mean(labelvec[[0,1,2,5,6,7]],axis=0); d/=np.linalg.norm(d)
np.save("nk_read_direction.npy",d)
compact={}
for key in z.files:
    if not (key.startswith("resid") or key.startswith("mlpout")): continue
    a=z[key]
    x=a[np.arange(64),pos].astype(np.float32)
    compact[key]=x
    # Final-answer state, not tokens after the actual answer.
    proj=x@d
    means=proj.reshape(8,8).mean(1)
    dif=x[32:40].mean(0)-np.concatenate([x[:32],x[40:]]).mean(0)
    compact[key+"_nkdiff"]=dif
    nd=dif/np.linalg.norm(dif)
    sep=(x@nd).reshape(8,8).mean(1)
    print(key, "norm",round(float(np.linalg.norm(x,axis=1).mean()),2),
          "NK read projections",np.round(means,2),
          "own diff projections",np.round(sep,2),
          "NKdiff norm",round(float(np.linalg.norm(dif)),2),"read alignment",round(float(nd@d),3))
    del a
np.savez("diag_compact.npz",**compact)
print("Size compact",os.path.getsize("diag_compact.npz"))
with open("notes.md","a") as f:
    f.write("\n## Localization\nCollected original residuals and MLP outputs at answer boundary for 8/type development cells, with true label forced only after boundary. Analyzing writes in layers 19,21,22,23 and residuals 18,20,22,23,24.\n")
```

**Kernel output:**

~~~text
0 [(367, 'ĠP'), (15930, 'OLD'), (21, '4'), (9975, 'ĠSP'), (2313, '100'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (378, 'ĠB'), (894, 'Ġcell')]
8 [(39, 'F'), (19, '2'), (31077, 'ĠGST'), (49, 'P'), (18, '1'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (6532, 'Ġplasma'), (894, 'Ġcell')]
16 [(894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (3437, 'ĠCD'), (21, '4'), (14, '-'), (10247, 'positive'), (13, ','), (9765, 'Ġalpha'), (14, '-'), (2461, 'beta'), (308, 'ĠT'), (894, 'Ġcell')]
24 [(894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (3437, 'ĠCD'), (25, '8'), (14, '-'), (10247, 'positive'), (13, ','), (9765, 'Ġalpha'), (14, '-'), (2461, 'beta'), (308, 'ĠT'), (894, 'Ġcell')]
32 [(36, 'C'), (7282, 'BP'), (32614, 'ĠRH'), (8575, 'OH'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (3626, 'Ġnatural'), (17830, 'Ġkiller'), (894, 'Ġcell')]
40 [(10189, 'NR'), (47, 'N'), (4899, 'PA'), (19, '2'), (35, 'B'), (18, '1'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (48251, 'Ġmonocyte')]
48 [(8016, 'NF'), (14231, '144'), (35, 'B'), (24743, 'ĠHLA'), (14, '-'), (34, 'A'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (30719, 'Ġmacrophage')]
56 [(34, 'A'), (18, '1'), (24743, 'ĠHLA'), (14, '-'), (38, 'E'), (15, '.'), (187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (30279, 'Ġdendritic'), (894, 'Ġcell')]
files ['ids', 'mask', 'resid18', 'resid20', 'resid22', 'resid23', 'resid24', 'mlpout19', 'mlpout21', 'mlpout22', 'mlpout23']
Answer positions [730, 713, 738, 747, 720, 729, 714, 735, 757, 726, 711, 714, 705, 716, 715, 730, 709, 722, 715, 718, 722, 714, 719, 721, 698, 704, 731, 715, 716, 719, 736, 708, 724, 703, 737, 706, 718, 713, 719, 710, 716, 726, 729, 711, 709, 701, 706, 697, 709, 702, 714, 745, 703, 705, 701, 711, 717, 724, 724, 707, 706, 731, 732, 719]
resid18 norm 26.56 NK read projections [0.22 0.68 0.63 1.02 1.06 0.62 0.62 0.34] own diff projections [-7.03 -6.41  1.09  5.5   9.44 -4.75 -6.92 -6.83] NKdiff norm 13.06 read alignment 0.036
resid20 norm 33.81 NK read projections [ 0.36  1.    0.73  1.37  1.89  0.58 -0.36 -0.24] own diff projections [-4.7  -6.1   6.56 12.61 18.61 -2.4  -6.22 -4.72] NKdiff norm 19.32 read alignment 0.072
resid22 norm 37.63 NK read projections [1.87 1.12 2.62 3.47 4.44 1.07 0.8  0.8 ] own diff projections [-6.   -6.61  7.17 14.58 21.92 -2.1  -6.89 -5.19] NKdiff norm 22.64 read alignment 0.122
resid23 norm 38.88 NK read projections [2.39 1.11 2.27 3.25 3.99 0.9  0.37 0.55] own diff projections [-7.29 -6.79  6.92 14.67 22.63 -2.45 -7.03 -5.81] NKdiff norm 23.75 read alignment 0.103
resid24 norm 111.78 NK read projections [ 2.91 -0.52  1.65  4.67  8.36 -0.73 -3.47 -3.  ] own diff projections [-15.08 -17.05  26.79  46.3   69.07  -5.99 -20.4  -15.55] NKdiff norm 69.21 read alignment 0.118
mlpout19 norm 17.47 NK read projections [ 0.03  0.42  0.21  0.37  0.49  0.26 -0.24 -0.12] own diff projections [-1.59 -2.13  3.91  7.99 11.58 -0.85 -1.67 -1.4 ] NKdiff norm 10.97 read alignment 0.033
mlpout21 norm 18.14 NK read projections [ 0.63 -0.15  0.37  0.64  0.9   0.27  0.54  0.58] own diff projections [-0.73 -1.9   4.95  9.83 13.27 -0.16 -2.49 -1.32] NKdiff norm 12.1 read alignment 0.04
mlpout22 norm 18.11 NK read projections [ 0.37 -0.15 -0.49 -0.36 -0.58 -0.31 -0.53 -0.39] own diff projections [-2.61 -1.72  5.57  9.34 13.17  0.43 -2.7  -1.23] NKdiff norm 12.16 read alignment -0.026
mlpout23 norm 22.05 NK read projections [-1.43 -1.25 -1.64 -1.49 -0.98 -1.01 -1.58 -1.57] own diff projections [-1.46 -2.06  4.85  7.63 11.92 -1.97 -2.16 -3.09] NKdiff norm 11.67 read alignment 0.038
Size compact 2400752
~~~

## Turn 7 (forward passes used so far: 2)

```python
# Hypothesis: the unusually large final-layer residual jump is attention-mediated; a particular head writes NK-versus-CD8 evidence.
import numpy as np, json
c=np.load("diag_compact.npz")
r=c["resid24"]-c["resid23"]-c["mlpout23"]
name="gpt_neox.layers.23.attention.dense.weight"
W=load_original(name).astype(np.float64); b=load_original(name.replace("weight","bias")).astype(np.float64)
print("Final attention shape",W.shape,"condition",round(float(np.linalg.cond(W)),1))
# Invert the recorded output projection, not a network forward, to attribute observed writes to heads.
from scipy.linalg import solve
h=solve(W,(r-b).T).T
recon=h@W.T+b
print("Inversion residual",float(np.max(np.abs(recon-r))),"context norm",np.round(np.linalg.norm(h,axis=1).reshape(8,8).mean(1),1))
np.save("last_attn_contexts.npy",h.astype(np.float32))
v=json.load(open("tokenizer.json"))["model"]["vocab"]
E=load_original("embed_out.weight").astype(np.float64)
ln=load_original("gpt_neox.final_layer_norm.weight").astype(np.float64)
d=(E[v["Ġnatural"]]-E[v["ĠCD"]])*ln; d-=d.mean(); d/=np.linalg.norm(d)
np.save("nk_vs_cd_read.npy",d.astype(np.float32))
print("Class mean final-attention projections",np.round((r@d).reshape(8,8).mean(1),2))
for head in range(16):
    sl=slice(head*64,(head+1)*64)
    write=h[:,sl]@W[:,sl].T
    p=write@d
    m=p.reshape(8,8).mean(1); sd=p.reshape(8,8).std(1)
    print("head",head,"proj",np.round(m,2),"NK/CD8 std",np.round(sd[[4,3]],2),
          "write norm",round(float(np.linalg.norm(write,axis=1).mean()),1))
np.savez("last_attn_analysis.npz",attn=r,context=h,read=d)
# Inspect class-selective residual direction after controlling common non-NK class means.
for key in ["resid23","mlpout23"]:
    x=c[key]; means=x.reshape(8,8,-1).mean(1)
    dif=means[4]-means[3]; dif-=dif.mean(); dif/=np.linalg.norm(dif)
    print(key,"NK-CD8 axis",np.round((x@dif).reshape(8,8).mean(1),2))
with open("notes.md","a") as f:
    f.write("Final residual norm rises from ~39 to ~112, while MLP23 output is only ~22 and has weak/negative natural-label projection. Hypothesis sharpened to final-layer attention; recover its observed per-head writes by inverting its output matrix (activation attribution, no input forward computation).\n")
```

**Kernel output:**

~~~text
Final attention shape (1024, 1024) condition 6270.5
Inversion residual 9.608647211223342e-12 context norm [4894.9 7345.6 5968.6 6685.9 7391.1 4628.6 4633.1 4588.9]
Class mean final-attention projections [-0.38 -0.31 -4.31 -2.76 -0.24 -4.44 -2.95 -2.59]
head 0 proj [19.03 30.28 29.26 33.8  32.98 16.34 10.93  6.42] NK/CD8 std [3.91 3.75] write norm 764.9
head 1 proj [ -9.37 -15.23 -17.88 -17.91 -13.62 -17.57  -4.48  -2.59] NK/CD8 std [3.08 4.6 ] write norm 887.8
head 2 proj [ -0.68 -18.61 -18.78 -17.68 -12.06   1.21 -11.4   -6.61] NK/CD8 std [5.32 3.31] write norm 520.0
head 3 proj [ -2.03  -2.39 -10.31  -7.93  -5.38 -21.34  -8.02  -7.67] NK/CD8 std [1.88 2.54] write norm 583.4
head 4 proj [4.01 6.97 2.95 2.55 2.65 0.17 4.6  1.87] NK/CD8 std [2.46 2.29] write norm 729.3
head 5 proj [-15.8  -15.21  -7.63 -12.4  -19.21   0.84   1.3   -0.18] NK/CD8 std [2.76 5.29] write norm 575.9
head 6 proj [ -8.31 -14.12  -2.95  -9.43 -16.53   8.38   7.1    6.42] NK/CD8 std [3.3  4.44] write norm 481.9
head 7 proj [10.66 25.82 23.22 24.49 23.11 10.16 10.09  5.01] NK/CD8 std [4.45 1.65] write norm 1102.7
head 8 proj [-34.22 -45.41 -27.68 -42.95 -55.76 -15.93 -10.93  -7.27] NK/CD8 std [4.68 9.29] write norm 525.9
head 9 proj [-10.12 -11.3   -9.63  -7.47  -6.19 -11.09  -7.3   -4.26] NK/CD8 std [2.13 1.9 ] write norm 566.2
head 10 proj [12.17 11.5   5.02  5.91 11.51  4.98  6.65  5.26] NK/CD8 std [2.57 2.32] write norm 549.4
head 11 proj [ 3.55  8.66  6.63 13.45 13.94 14.81 -5.68 -5.77] NK/CD8 std [6.56 5.23] write norm 454.3
head 12 proj [-0.24  1.67 -0.8  -1.9  -0.73 -7.91 -2.07 -3.08] NK/CD8 std [2.3  2.03] write norm 734.2
head 13 proj [15.3  25.15 23.68 24.66 24.37  2.49  6.48  5.13] NK/CD8 std [4.95 2.39] write norm 491.3
head 14 proj [18.84 19.95 12.95 13.36 12.13 19.26 11.51 14.69] NK/CD8 std [3.24 2.26] write norm 576.4
head 15 proj [ -3.15  -8.01 -12.33  -3.29   8.59  -9.21 -11.72  -9.92] NK/CD8 std [3.64 5.76] write norm 799.4
resid23 NK-CD8 axis [ -4.13  -4.   -10.47  -5.83   9.79   1.27   4.18   2.76]
mlpout23 NK-CD8 axis [-3.45 -3.06 -6.9  -5.3   2.71 -3.83 -0.06 -2.14]
~~~

## Turn 8 (forward passes used so far: 2)

```python
# Hypothesis: MLP23 carries an NK-versus-T-cell direction; remove that internal write while preserving non-NK class means.
import numpy as np, json
c=np.load("diag_compact.npz")
for k in ["resid23","resid24"]:
    x=c[k]
    print(k,"row norm range",np.round([np.linalg.norm(x,axis=1).min(),np.linalg.norm(x,axis=1).max()],2),
          "row std range",np.round([x.std(1).min(),x.std(1).max()],2))
g=load_original("gpt_neox.final_layer_norm.weight").astype(np.float32)
b=load_original("gpt_neox.final_layer_norm.bias").astype(np.float32)
z=(c["resid24"]-b)/g
print("resid24 reverse final affine: row mean/std",np.round([z.mean(1).mean(),z.std(1).mean(),z.std(1).std()],4))
# The last residual may already be final-normalized; discard the unreliable attention inversion.
x=c["mlpout23"].astype(np.float64)
means=x.reshape(8,8,-1).mean(1)
non=[0,1,2,3,5,6,7]
center=means[non].mean(0)
d=means[4]-means[3]
# Remove nuisance directions spanned by between-class non-NK variation and uniform residual shift.
A=np.column_stack([(means[j]-center) for j in non[:-1]]+[np.ones(1024)])
Q,_=np.linalg.qr(A)
d=d-Q@(Q.T@d); d/=np.linalg.norm(d)
p=(x-center)@d
print("MLP23 NK-specific direction mean",np.round(p.reshape(8,8).mean(1),3))
print("within-class sd",np.round(p.reshape(8,8).std(1),3))
print("direction read alignment",round(float(d@np.load("nk_vs_cd_read.npy")),4))
np.savez("edit_direction23.npz",direction=d,center=center)
strength=1.0
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight"; bn=wn.replace("weight","bias")
W=load_original(wn); bias=load_original(bn)
out=W.astype(np.float64)-strength*np.outer(d,d@W)
bout=bias.astype(np.float64)-strength*d*(d@(bias-center))
save_edit(wn,out.astype(W.dtype)); save_edit(bn,bout.astype(bias.dtype))
print("Applied rank-one centered MLP23 projection strength",strength,
      "relative Frobenius change",round(float(np.linalg.norm(out-W)/np.linalg.norm(W)),4),
      "bias change norm",round(float(np.linalg.norm(bout-bias)),3))
with open("notes.md","a") as f:
    f.write("\nAttention inversion was rejected: resid24 is likely final-normalized, making resid24-resid23-mlp23 an invalid attention write; inferred head contexts were implausibly large. No head attribution is used.\n"
            "First causal edit: rank-one centered deletion of the NK-versus-CD8 MLP23 output direction after orthogonalizing against non-NK class-mean contrasts. One output matrix and its bias changed; strength 1. No fitting or training.\n")
```

**Kernel output:**

~~~text
resid23 row norm range [36.54 41.31] row std range [1.14 1.29]
resid24 row norm range [110.66 112.62] row std range [3.46 3.52]
resid24 reverse final affine: row mean/std [0. 1. 0.]
MLP23 NK-specific direction mean [ 0.     0.    -0.    -0.     7.322  0.     0.     0.   ]
within-class sd [0.474 0.902 1.666 2.472 1.562 1.243 1.181 1.6  ]
direction read alignment 0.0531
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.060886234045028687
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 2.483711004257202
Applied rank-one centered MLP23 projection strength 1.0 relative Frobenius change 0.0609 bias change norm 2.139
~~~

## Turn 9 (forward passes used so far: 2)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `FAILED sending edits: mkdir: No space left on device
`

## Turn 10 (forward passes used so far: 2)

```python
# Hypothesis: compact boundary activations suffice for the causal tests; remove large raw dumps so the tool can transmit the edit.
import os, numpy as np, shutil
for fn in os.listdir("."):
    if fn.startswith("fwd_2") and fn.endswith(".npz"):
        print("Deleting archived raw dump",fn,"GB",round(os.path.getsize(fn)/1e9,2))
        os.remove(fn)
print("Disk",shutil.disk_usage("."))
print("Saved edits",edited())
```

**Kernel output:**

~~~text
Deleting archived raw dump fwd_2_original.npz GB 0.9
Disk usage(total=994662584320, used=977938325504, free=16724258816)
Saved edits ['gpt_neox.layers.23.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.23.mlp.dense_4h_to_h.weight']
~~~

## Turn 11 (forward passes used so far: 2)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `FAILED sending edits: mkdir: No space left on device
`

## Turn 12 (forward passes used so far: 2)

```python
# Hypothesis: the failed tool transfer is a storage issue rather than an invalid edit; inspect local footprints and retain compact evidence.
import os, shutil, subprocess
for root,dirs,files in os.walk("."):
    if root.count(os.sep)>1:
        dirs[:]=[]; continue
    for f in files:
        p=os.path.join(root,f)
        if os.path.getsize(p)>1000000: print(p,round(os.path.getsize(p)/1e6,2),"MB")
print("cwd",os.getcwd())
for args in [["df","-h","."],["df","-i","."],["df","-h","/tmp"]]:
    r=subprocess.run(args,capture_output=True,text=True); print(r.stdout[:2000],r.stderr[:500])
print("Edit dtype",load("gpt_neox.layers.23.mlp.dense_4h_to_h.weight").dtype)
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 27, in <module>
  File "~/.local/share/uv/python/cpython-3.12.14-macos-aarch64-none/lib/python3.12/subprocess.py", line 548, in run
    with Popen(*popenargs, **kwargs) as process:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/.local/share/uv/python/cpython-3.12.14-macos-aarch64-none/lib/python3.12/subprocess.py", line 1026, in __init__
    self._execute_child(args, executable, preexec_fn, close_fds,
  File "~/.local/share/uv/python/cpython-3.12.14-macos-aarch64-none/lib/python3.12/subprocess.py", line 1955, in _execute_child
    raise child_exception_type(errno_num, err_msg, err_filename)
PermissionError: [Errno 1] Operation not permitted: 'df'
./diag_compact.npz 2.4 MB
./tokenizer.json 2.11 MB
./practice_cells.jsonl 2.5 MB
./prompts_all.json 2.96 MB
./edited/gpt_neox.layers.23.mlp.dense_4h_to_h.weight.npy 16.78 MB
cwd ~/wsp-data/edit/sess/astra_lesion/work
~~~

## Turn 13 (forward passes used so far: 2)

```python
# Hypothesis: a few MLP23 neurons jointly detect NK evidence and write its label direction, permitting a smaller edit than a full projection.
import numpy as np,json
c=np.load("diag_compact.npz")
x=c["resid23"].astype(np.float64); means=x.reshape(8,8,-1).mean(1)
non=[0,1,2,3,5,6,7]; center=means[non].mean(0)
d=means[4]-means[3]
A=np.column_stack([means[j]-center for j in non[:-1]]+[np.ones(1024)])
Q,_=np.linalg.qr(A); d-=Q@(Q.T@d); d/=np.linalg.norm(d)
print("Residual NK-specific projection means",np.round(((x-center)@d).reshape(8,8).mean(1),2))
np.save("resid23_nk_direction.npy",d)
I=load_original("gpt_neox.layers.23.mlp.dense_h_to_4h.weight").astype(np.float64)
O=load_original("gpt_neox.layers.23.mlp.dense_4h_to_h.weight").astype(np.float64)
g=load_original("gpt_neox.layers.23.post_attention_layernorm.weight").astype(np.float64)
dkey=g*d; dkey/=np.linalg.norm(dkey)
keycos=I@dkey/np.linalg.norm(I,axis=1)
read=np.load("nk_vs_cd_read.npy").astype(np.float64)
out=read@O
s=np.maximum(keycos,0)*np.maximum(out,0)
js=np.argsort(s)[-20:][::-1]
print("Neuron, NK-key cosine, NK-v-CD output projection, score")
for j in js: print(int(j),round(float(keycos[j]),4),round(float(out[j]),4),round(float(s[j]),5))
np.savez("mlp23_candidates.npz",neurons=js,keycos=keycos,output=out,score=s)
with open("notes.md","a") as f:
    f.write("Edited classify has twice failed before execution with remote mkdir 'No space left on device'. Raw diagnostic dump was removed locally after preserving boundary summaries. No causal conclusion yet.\n")
```

**Kernel output:**

~~~text
Residual NK-specific projection means [-0.    0.    0.    0.   13.77 -0.   -0.   -0.  ]
Neuron, NK-key cosine, NK-v-CD output projection, score
843 0.0385 0.2577 0.00991
2258 0.1002 0.0537 0.00538
2959 0.0403 0.1334 0.00537
2838 0.0958 0.0555 0.00532
2063 0.0692 0.0656 0.00454
2195 0.0981 0.0447 0.00438
649 0.091 0.0449 0.00408
3064 0.0734 0.054 0.00396
1446 0.0861 0.0419 0.00361
3404 0.0374 0.0915 0.00343
614 0.0476 0.0719 0.00342
3560 0.0561 0.0607 0.00341
3603 0.0735 0.0447 0.00329
1619 0.065 0.0494 0.00322
209 0.057 0.0489 0.00279
387 0.0567 0.0474 0.00269
2512 0.0836 0.0314 0.00263
802 0.0607 0.0425 0.00258
2075 0.0602 0.0426 0.00256
1622 0.0545 0.0456 0.00249
~~~

## Turn 14 (forward passes used so far: 2)

```forward
{"type":"classify","model":"original","prompts_file":"diag_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 64 cells or texts. Returned: `FAILED, no pass charged: server disk was full, request lost, please resend`

## Turn 15 (forward passes used so far: 2)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 3 of 20 done. {"edited": {"file": "cls_3_edited.json", "s": 23.9}}`

## Turn 16 (forward passes used so far: 3)

```python
# Hypothesis: deleting the identified MLP23 direction selectively reduces NK preference; doubling the deletion tests causal dose-response.
import numpy as np,json
rows=[json.loads(s) for s in open("practice_cells.jsonl")]; sp=json.load(open("splits.json"))
types=["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
code='''import numpy as np, json
TYPES=["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
def summarize(path, split, baseline=None):
    rows=[json.loads(s) for s in open("practice_cells.jsonl")]
    ix=json.load(open("splits.json"))[split]
    s=np.array(json.load(open(path))); y=np.array([TYPES.index(rows[i]["t"]) for i in ix]); p=s.argmax(1)
    cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
    keep=y!=4; fs=[]
    for c in range(8):
        if c==4: continue
        tp=np.sum(keep&(y==c)&(p==c)); fp=np.sum(keep&(y!=c)&(p==c)); fn=np.sum(keep&(y==c)&(p!=c))
        fs.append(2*tp/max(2*tp+fp+fn,1))
    nk=float(np.mean(p[y==4]==4)); f1=float(np.mean(fs))
    margin=s[:,4]-np.max(s[:,[0,1,2,3,5,6,7]],axis=1)
    print(path,split,"NK recall",round(nk,4),"other7 F1",round(f1,4),"per-class F1",np.round(fs,3))
    print("NK predictions",cm[4].tolist(),"mean NK margin by truth",np.round([margin[y==j].mean() for j in range(8)],2))
    if baseline is not None:
        q=baseline.argmax(1)
        print("Non-NK changed",int(np.sum(keep&(p!=q))),"non-NK corrected",int(np.sum(keep&(p==y)&(q!=y))),"non-NK damaged",int(np.sum(keep&(p!=y)&(q==y))))
        print("Mean score changes",np.round((s-baseline).mean(0),2))
    return nk,f1,cm
'''
open("analysis_utils.py","w").write(code)
from analysis_utils import summarize
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_3_edited.json","dev",base)
with open("notes.md","a") as out: out.write(f"\nMLP23 rank-one deletion strength 1: dev NK recall {r:.3f}, other7 F1 {f:.4f}.\n")
a=np.load("edit_direction23.npz"); d=a["direction"]; center=a["center"]
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight"; bn=wn.replace("weight","bias")
W=load_original(wn); b=load_original(bn); strength=2
save_edit(wn,(W-strength*np.outer(d,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*d*(d@(b-center))).astype(b.dtype))
print("Testing deletion strength",strength)
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 44, in <module>
ModuleNotFoundError: No module named 'analysis_utils'
~~~

## Turn 17 (forward passes used so far: 3)

```python
# Hypothesis: deleting the identified MLP23 direction selectively reduces NK preference; doubling deletion tests dose-response.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_3_edited.json","dev",base)
with open("notes.md","a") as out: out.write(f"\nMLP23 rank-one deletion strength 1: dev NK recall {r:.3f}, other7 F1 {f:.4f}.\n")
a=np.load("edit_direction23.npz"); d=a["direction"]; center=a["center"]
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight"; bn=wn.replace("weight","bias")
W=load_original(wn); b=load_original(bn); strength=2
save_edit(wn,(W-strength*np.outer(d,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*d*(d@(b-center))).astype(b.dtype))
print("Testing deletion strength",strength)
```

**Kernel output:**

~~~text
cls_3_edited.json dev NK recall 0.96 other7 F1 0.8734 per-class F1 [0.877 0.913 0.941 0.894 0.833 0.818 0.837]
NK predictions [0, 0, 0, 1, 24, 0, 0, 0] mean NK margin by truth [-3.82 -4.7  -4.45 -2.32  3.66 -4.86 -7.35 -5.66]
Non-NK changed 2 non-NK corrected 1 non-NK damaged 1
Mean score changes [-0.    0.04 -0.01 -0.07 -0.06  0.11  0.09  0.08]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.12177247554063797
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 4.967422008514404
Testing deletion strength 2
~~~

## Turn 18 (forward passes used so far: 3)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 4 of 20 done. {"edited": {"file": "cls_4_edited.json", "s": 23.6}}`

## Turn 19 (forward passes used so far: 4)

```python
# Hypothesis: the NK direction is distributed but a highly NK-writing MLP23 neuron (843) may be a much smaller causal bottleneck.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_4_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"MLP23 direction deletion strength 2: dev NK recall {r:.3f}, other7 F1 {f:.4f}. Weak effect argues against simple direction ablation as sufficient.\n")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight"; bn=wn.replace("weight","bias")
for name in list(edited()):drop_edit(name)
W=load_original(wn)
read=np.load("nk_vs_cd_read.npy")
pr=read@W
js=np.argsort(pr)[-12:][::-1]
print("Top NK-v-CD output neurons",[(int(j),round(float(pr[j]),3),round(float(np.linalg.norm(W[:,j])),2)) for j in js])
j=843
new=W.copy(); new[:,j]=0
save_edit(wn,new)
print("Ablating MLP23 output neuron",j,"changed weights",1024)
with open("notes.md","a") as o:o.write("Testing MLP23 neuron 843: highest positive NK-v-CD output projection (0.258), with positive NK-key alignment. Single-column ablation, 1024 scalars.\n")
```

**Kernel output:**

~~~text
cls_4_edited.json dev NK recall 0.88 other7 F1 0.8673 per-class F1 [0.862 0.913 0.941 0.894 0.833 0.818 0.81 ]
NK predictions [0, 0, 0, 3, 22, 0, 0, 0] mean NK margin by truth [-3.82 -4.71 -4.47 -2.36  2.73 -4.86 -7.34 -5.61]
Non-NK changed 3 non-NK corrected 1 non-NK damaged 2
Mean score changes [-0.02  0.08 -0.04 -0.17 -0.14  0.21  0.16  0.15]
Top NK-v-CD output neurons [(1723, 0.305, 1.43), (843, 0.258, 1.04), (2959, 0.133, 1.77), (616, 0.128, 1.26), (768, 0.096, 0.8), (3404, 0.092, 1.14), (2373, 0.086, 0.8), (1174, 0.084, 1.39), (1995, 0.08, 0.85), (3496, 0.079, 0.81), (2808, 0.079, 1.85), (3667, 0.078, 0.93)]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.01986214704811573
Ablating MLP23 output neuron 843 changed weights 1024
~~~

## Turn 20 (forward passes used so far: 4)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 5 of 20 done. {"edited": {"file": "cls_5_edited.json", "s": 26.9}}`

## Turn 21 (forward passes used so far: 5)

```python
# Hypothesis: a sparse output neuron causally promotes NK labels; its token affinities distinguish NK-specific writing from generic T-cell suppression.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_5_edited.json","dev",base)
v=json.load(open("tokenizer.json"))["model"]["vocab"]; iv={i:s for s,i in v.items()}
E=load_original("embed_out.weight").astype(np.float32)
g=load_original("gpt_neox.final_layer_norm.weight").astype(np.float32)
W=load_original("gpt_neox.layers.23.mlp.dense_4h_to_h.weight")
I=load_original("gpt_neox.layers.23.mlp.dense_h_to_4h.weight")
d=np.load("resid23_nk_direction.npy"); g2=load_original("gpt_neox.layers.23.post_attention_layernorm.weight")
for j in [843,1723,2959,616]:
    vec=W[:,j].astype(np.float32);vec-=vec.mean()
    logit=E@(g*vec)
    top=np.argsort(logit)[-12:][::-1]; bot=np.argsort(logit)[:8]
    print("Neuron",j,"key alignment",round(float(I[j]@(g2*d)/np.linalg.norm(I[j])/np.linalg.norm(g2*d)),4),
          "natural/CD writes",np.round(logit[[v["Ġnatural"],v["ĠCD"]]],2),
          "top",[(iv.get(int(k),str(k)),round(float(logit[k]),2)) for k in top],
          "bottom",[iv.get(int(k),str(k)) for k in bot])
with open("notes.md","a") as o:o.write(f"Neuron 843 ablation: dev NK recall {r:.3f}, other7 F1 {f:.4f}.\n")
# Test stronger reversal of the same single column.
j=843; strength=4
new=W.copy();new[:,j]=(1-strength)*W[:,j]
save_edit("gpt_neox.layers.23.mlp.dense_4h_to_h.weight",new)
print("Testing neuron",j,"ablation strength",strength,"(column becomes -3x original)")
```

**Kernel output:**

~~~text
cls_5_edited.json dev NK recall 0.96 other7 F1 0.876 per-class F1 [0.893 0.913 0.941 0.87  0.833 0.818 0.864]
NK predictions [0, 0, 0, 1, 24, 0, 0, 0] mean NK margin by truth [-3.83 -4.69 -4.47 -2.33  4.14 -4.87 -7.37 -5.71]
Non-NK changed 0 non-NK corrected 0 non-NK damaged 0
Mean score changes [-0.02 -0.01  0.03  0.03 -0.01 -0.01 -0.01 -0.01]
Neuron 843 key alignment 0.0385 natural/CD writes [-0.02 -0.89] top [('\\!\\!\\!', 0.46), ('\\!\\!\\!\\!', 0.45), ('UNITED', 0.41), ('argo', 0.41), ('\\!\\', 0.4), ('\\!\\!', 0.39), ('ĠAr', 0.38), ('aceous', 0.38), ('ĠPROVID', 0.37), ('\\!', 0.36), ('ĠAustria', 0.36), ('ENTER', 0.36)] bottom ['ĠDM', 'ĠCD', 'ĠMS', 'ĠCB', 'CD', 'ĠDP', 'ĠHP', 'ĠPC']
Neuron 1723 key alignment 0.0077 natural/CD writes [ 0.02 -1.01] top [('ibaba', 0.5), ('isman', 0.46), ('stad', 0.46), ('stÃ¤', 0.45), ('Ã¤s', 0.44), ('ĠLaden', 0.44), ('ogan', 0.43), ('idase', 0.43), ('ĠVikings', 0.43), ('rÃ¥', 0.43), ('ĠViking', 0.42), ('dala', 0.41)] bottom ['C', 'ĠC', 'Ġc', 'ĠCP', 'CP', 'CS', 'CM', 'ĠCM']
Neuron 2959 key alignment 0.0403 natural/CD writes [ 0.08 -0.37] top [('$.[]{', 0.61), ('ĠPf', 0.58), ('ĠWikipedia', 0.58), ('izumab', 0.58), ('amacare', 0.57), ('ĠBoltzmann', 0.57), ('ĠXbox', 0.56), ('))/', 0.56), ('âĪĴ', 0.56), ('ĠAviv', 0.56), ('ĠLaser', 0.56), ('ĠCable', 0.55)] bottom ['ĠST', 'ĠSH', 'ĠCL', 'ĠPL', 'ĠAL', 'ĠME', 'ĠSL', 'ĠCR']
Neuron 616 key alignment -0.0126 natural/CD writes [ 0.11 -0.32] top [('iduc', 0.4), ('otyp', 0.37), ('ipore', 0.35), ('Blob', 0.34), ('ĠTitans', 0.33), ('Ġserialized', 0.33), ('inity', 0.33), ('ycler', 0.32), ('Âħ', 0.31), ('à®¤', 0.31), ('Ġfilament', 0.31), ('ikawa', 0.3)] bottom ['Ġsound', 'sound', 'Ġsounds', 'Ġhearing', 'Ġsounded', 'Ġacoustic', 'Sound', 'éŁ']
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.07944858819246292
Testing neuron 843 ablation strength 4 (column becomes -3x original)
~~~

## Turn 22 (forward passes used so far: 5)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 6 of 20 done. {"edited": {"file": "cls_6_edited.json", "s": 25.4}}`

## Turn 23 (forward passes used so far: 6)

```python
# Hypothesis: the diagnosed NK-selective MLP direction is causal but writes weakly to the label; rerouting only that signal should suppress NK selectively.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_6_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"Neuron843 reversal strength4: NK recall {r:.3f}, other7 F1 {f:.4f}. Token affinities reveal generic CD suppression, so reject neuron843 as NK-specific.\n")
for name in list(edited()):drop_edit(name)
v=json.load(open("tokenizer.json"))["model"]["vocab"]
E=load_original("embed_out.weight").astype(np.float64)
g=load_original("gpt_neox.final_layer_norm.weight").astype(np.float64)
tokens=["ĠB","Ġplasma","ĠCD","4","8","Ġmonocyte","Ġmacrophage","Ġdendritic","Ġcell","Ġkiller"]
A=(E[[v[t] for t in tokens]]*g).T
A=np.column_stack([A,np.ones(1024)])
Q,_=np.linalg.qr(A)
u=E[v["Ġnatural"]]*g
u-=Q@(Q.T@u); u/=np.linalg.norm(u)
np.save("natural_protected_write.npy",u)
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"]
x=np.load("diag_compact.npz")["mlpout23"]
print("Gate center",float(center@d),"gate NK mean",float(((x-center)@d)[32:40].mean()))
print("Read natural",float((E[v["Ġnatural"]]*g)@u),"max protected read",float(np.max(np.abs(A.T@u))))
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn)
strength=.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center))).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength},open("current_edit.json","w"))
with open("notes.md","a") as o:o.write("Next intervention reroutes the observed NK-selective MLP23 write into a negative natural-label read direction, orthogonal to other label readouts (including CD4/CD8 suffixes). This is one rank-one internal weight update plus its centering bias, not an output-layer edit. Gate derived from original MLP class contrasts. Test strength 0.5.\n")
```

**Kernel output:**

~~~text
cls_6_edited.json dev NK recall 0.92 other7 F1 0.8768 per-class F1 [0.893 0.913 0.941 0.917 0.82  0.791 0.864]
NK predictions [0, 0, 0, 2, 23, 0, 0, 0] mean NK margin by truth [-3.88 -4.7  -4.57 -2.54  3.53 -4.92 -7.4  -5.72]
Non-NK changed 3 non-NK corrected 2 non-NK damaged 1
Mean score changes [-0.1  -0.08  0.09  0.12 -0.08 -0.06 -0.07 -0.07]
Gate center -2.1547763682530507 gate NK mean 7.32177350280764
Read natural 2.508452108593908 max protected read 6.106226635438361e-16
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.030443118885159492
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 1.241855502128601
~~~

## Turn 24 (forward passes used so far: 6)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 7 of 20 done. {"edited": {"file": "cls_7_edited.json", "s": 24.6}}`

## Turn 25 (forward passes used so far: 7)

```python
# Hypothesis: selective rerouting has a strong dose-response while leaving non-NK label logits nearly invariant; increase strength to 1.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_7_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"NK-gated MLP23 reroute strength0.5: dev NK recall {r:.3f}, other7 F1 {f:.4f}.\n")
a=np.load("edit_direction23.npz"); d=a["direction"]; center=a["center"];u=np.load("natural_protected_write.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=1
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center))).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
cls_7_edited.json dev NK recall 0.08 other7 F1 0.8799 per-class F1 [0.893 0.913 0.941 0.917 0.814 0.818 0.864]
NK predictions [0, 0, 0, 23, 2, 0, 0, 0] mean NK margin by truth [-3.75 -4.71 -4.25 -2.7  -1.86 -4.89 -7.28 -5.33]
Non-NK changed 5 non-NK corrected 3 non-NK damaged 2
Mean score changes [ 0.1   0.1   0.05  0.08 -0.66  0.1   0.1   0.1 ]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.060886237770318985
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 2.483711004257202
~~~

## Turn 26 (forward passes used so far: 7)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 8 of 20 done. {"edited": {"file": "cls_8_edited.json", "s": 26.1}}`

## Turn 27 (forward passes used so far: 8)

```python
# Hypothesis: rank-one rerouting fully suppresses NK, and most of its gate may be concentrated in a small subset of MLP columns.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_8_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"NK-gated MLP23 reroute strength1: dev NK recall {r:.3f}, other7 F1 {f:.4f}.\n")
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_protected_write.npy")
W=load_original("gpt_neox.layers.23.mlp.dense_4h_to_h.weight")
p=d@W
order=np.argsort(np.abs(p))[::-1]
for k in [1,4,16,64,128,256,512,1024]:
    print("Top columns",k,"squared gate weight energy",round(float(np.sum(p[order[:k]]**2)/np.sum(p**2)),3))
print("Top columns/coefficient",[(int(j),round(float(p[j]),3)) for j in order[:16]])
np.save("gate_column_order.npy",order)
# Set centered rank-one edit at a moderate 0.75, smaller than 1, before reserved validation.
strength=.75
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
b=load_original(bn)
save_edit(wn,(W-strength*np.outer(u,p)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center))).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
cls_8_edited.json dev NK recall 0.0 other7 F1 0.8575 per-class F1 [0.893 0.913 0.875 0.826 0.814 0.818 0.864]
NK predictions [0, 0, 0, 25, 0, 0, 0, 0] mean NK margin by truth [-3.69 -4.74 -4.07 -3.16 -8.13 -4.92 -7.21 -4.96]
Non-NK changed 12 non-NK corrected 3 non-NK damaged 8
Mean score changes [ 0.1   0.09 -0.01  0.04 -1.45  0.1   0.1   0.1 ]
Top columns 1 squared gate weight energy 0.008
Top columns 4 squared gate weight energy 0.019
Top columns 16 squared gate weight energy 0.058
Top columns 64 squared gate weight energy 0.157
Top columns 128 squared gate weight energy 0.245
Top columns 256 squared gate weight energy 0.375
Top columns 512 squared gate weight energy 0.551
Top columns 1024 squared gate weight energy 0.758
Top columns/coefficient [(3684, 0.282), (1031, 0.207), (2506, 0.194), (3839, 0.192), (1618, 0.19), (2362, -0.189), (1477, -0.186), (1408, 0.184), (1314, 0.183), (157, 0.183), (2063, 0.181), (3451, 0.179), (2838, 0.175), (239, 0.175), (935, 0.173), (3562, -0.171)]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.045664675533771515
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 1.8627833127975464
~~~

## Turn 28 (forward passes used so far: 8)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 9 of 20 done. {"edited": {"file": "cls_9_edited.json", "s": 25.5}}`

## Turn 29 (forward passes used so far: 9)

```python
# Hypothesis: non-NK damage at high strength comes from negative gate tails boosting NK; a small conservative gate offset should prevent that.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_9_edited.json","dev",base)
sp=json.load(open("splits.json")); rows=[json.loads(s) for s in open("practice_cells.jsonl")]
s=np.array(json.load(open("cls_9_edited.json")))
y=np.array([TYPES.index(rows[i]["t"]) for i in sp["dev"]])
p=s.argmax(1);q=base.argmax(1)
print("Non-NK changed transitions",[(TYPES[y[i]],TYPES[q[i]],TYPES[p[i]]) for i in range(200) if y[i]!=4 and p[i]!=q[i]])
with open("notes.md","a") as o:o.write(f"NK-gated reroute strength0.75: dev NK recall {r:.3f}, other7 F1 {f:.4f}. Testing gate offset +2.5 to avoid amplifying NK on negative non-NK gate tails. This offset is smaller than 2*the observed pooled within-class gate SD, not fitted to a loss.\n")
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_protected_write.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn)
strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength,"offset":offset},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
cls_9_edited.json dev NK recall 0.04 other7 F1 0.8759 per-class F1 [0.893 0.913 0.941 0.889 0.814 0.818 0.864]
NK predictions [0, 0, 0, 24, 1, 0, 0, 0] mean NK margin by truth [-3.72 -4.73 -4.16 -2.93 -5.   -4.9  -7.25 -5.15]
Non-NK changed 8 non-NK corrected 3 non-NK damaged 4
Mean score changes [ 0.11  0.1   0.02  0.06 -1.05  0.1   0.1   0.1 ]
Non-NK changed transitions [('CD4T', 'CD8T', 'NK'), ('CD8T', 'CD8T', 'NK'), ('CD8T', 'CD8T', 'NK'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'CD8T', 'NK'), ('CD8T', 'NK', 'CD8T'), ('Monocyte', 'Monocyte', 'NK')]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.030443118885159492
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 2.693291425704956
~~~

## Turn 30 (forward passes used so far: 9)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 10 of 20 done. {"edited": {"file": "cls_10_edited.json", "s": 29.5}}`

## Turn 31 (forward passes used so far: 10)

```python
# Hypothesis: the NK-gated edit works without negative-tail collateral, and its write can be confined to 64 residual coordinates.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_10_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"Reroute strength0.5, gate offset2.5: dev NK recall {r:.3f}, other7 F1 {f:.4f}. Preserved full-rank-one variant as fallback.\n")
v=json.load(open("tokenizer.json"))["model"]["vocab"]
E=load_original("embed_out.weight").astype(np.float64)
g=load_original("gpt_neox.final_layer_norm.weight").astype(np.float64)
tokens=["ĠB","Ġplasma","ĠCD","4","8","Ġmonocyte","Ġmacrophage","Ġdendritic","Ġcell","Ġkiller"]
A=np.column_stack([(E[[v[t] for t in tokens]]*g).T,np.ones(1024)])
nat=E[v["Ġnatural"]]*g
u=np.load("natural_protected_write.npy");target=nat@u
for k in [16,32,64,128]:
    ix=np.argsort(np.abs(u))[-k:]
    Q,_=np.linalg.qr(A[ix])
    sub=nat[ix]-Q@(Q.T@nat[ix])
    sub*=target/(nat[ix]@sub)
    sparse=np.zeros(1024);sparse[ix]=sub
    print("Write support",k,"norm",round(float(np.linalg.norm(sparse)),3),"protected leak",round(float(np.max(np.abs(A.T@sparse))),8))
    np.save("natural_write_"+str(k)+".npy",sparse)
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_write_64.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength,"offset":offset,"support":64},open("current_edit.json","w"))
print("Edited scalars",64*4096+64)
```

**Kernel output:**

~~~text
cls_10_edited.json dev NK recall 0.0 other7 F1 0.8744 per-class F1 [0.893 0.913 0.898 0.902 0.833 0.818 0.864]
NK predictions [0, 0, 0, 25, 0, 0, 0, 0] mean NK margin by truth [-6.24 -7.3  -6.45 -5.   -4.29 -7.55 -9.82 -7.87]
Non-NK changed 5 non-NK corrected 3 non-NK damaged 2
Mean score changes [ 0.19  0.17  0.07  0.11 -3.05  0.18  0.18  0.18]
Write support 16 norm 4.062 protected leak 0.0
Write support 32 norm 2.296 protected leak 0.0
Write support 64 norm 1.799 protected leak 0.0
Write support 128 norm 1.428 protected leak 0.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.05475320667028427
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 4.843992233276367
Edited scalars 262208
~~~

## Turn 32 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 11 of 20 done. {"edited": {"file": "cls_11_edited.json", "s": 28.7}}`

## Turn 33 (forward passes used so far: 11)

```python
# Hypothesis: sparsifying the protected write leaves the causal NK suppression intact; remaining non-NK changes arise during multi-token T labels.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_11_edited.json","dev",base)
sp=json.load(open("splits.json")); rows=[json.loads(s) for s in open("practice_cells.jsonl")]
s=np.array(json.load(open("cls_11_edited.json")));y=np.array([TYPES.index(rows[i]["t"]) for i in sp["dev"]])
p=s.argmax(1);q=base.argmax(1)
print("Non-NK changed",[(TYPES[y[i]],TYPES[q[i]],TYPES[p[i]]) for i in range(200) if y[i]!=4 and p[i]!=q[i]])
with open("notes.md","a") as o:o.write(f"64-coordinate protected write, strength0.5 offset2.5: dev NK recall {r:.3f}, other7 F1 {f:.4f}, 262208 changed scalars. Next inspect forced-label continuation MLP23 outputs to prevent unwanted continuation effects.\n")
```

**Kernel output:**

~~~text
cls_11_edited.json dev NK recall 0.0 other7 F1 0.8802 per-class F1 [0.893 0.913 0.92  0.92  0.833 0.818 0.864]
NK predictions [0, 0, 0, 25, 0, 0, 0, 0] mean NK margin by truth [-6.2  -7.29 -6.45 -4.98 -4.47 -7.54 -9.8  -7.86]
Non-NK changed 4 non-NK corrected 3 non-NK damaged 1
Mean score changes [ 0.21  0.21  0.14  0.16 -3.02  0.21  0.21  0.21]
Non-NK changed [('CD4T', 'CD4T', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'NK', 'CD8T')]
~~~

## Turn 34 (forward passes used so far: 11)

```python
# Hypothesis: the same NK circuit can be rerouted through only 32 residual coordinates with similar selectivity.
import numpy as np,json
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_write_32.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength,"offset":offset,"support":32},open("current_edit.json","w"))
print("Testing",32*4096+32,"changed scalars; no edit outside MLP23 output projection and bias.")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.06990714371204376
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 6.184654235839844
Testing 131104 changed scalars; no edit outside MLP23 output projection and bias.
~~~

## Turn 35 (forward passes used so far: 11)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 12 of 20 done. {"edited": {"file": "cls_12_edited.json", "s": 26.7}}`

## Turn 36 (forward passes used so far: 12)

```python
# Hypothesis: a 16-coordinate protected write is the smallest practical reroute with the same NK gate and label-preservation constraints.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_12_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"32-coordinate write, strength0.5 offset2.5: dev NK recall {r:.3f}, other7 F1 {f:.4f}, 131104 changed scalars. Test 16-coordinate support, 65552 changed scalars.\n")
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_write_16.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength,"offset":offset,"support":16},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
cls_12_edited.json dev NK recall 0.0 other7 F1 0.8859 per-class F1 [0.893 0.913 0.941 0.939 0.833 0.818 0.864]
NK predictions [0, 0, 0, 23, 0, 0, 0, 2] mean NK margin by truth [-6.2  -7.29 -6.55 -4.96 -4.19 -7.53 -9.79 -7.85]
Non-NK changed 3 non-NK corrected 3 non-NK damaged 0
Mean score changes [ 0.22  0.22  0.11  0.1  -3.01  0.22  0.22  0.22]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.12364771962165833
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 10.939059257507324
~~~

## Turn 37 (forward passes used so far: 12)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 13 of 20 done. {"edited": {"file": "cls_13_edited.json", "s": 25.7}}`

## Turn 38 (forward passes used so far: 13)

```python
# Hypothesis: excessive sparsity increases residual distortion; choose the smallest support preserving all previously correct non-NK development predictions.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_13_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"16-coordinate write: dev NK recall {r:.3f}, other7 F1 {f:.4f}, 65552 changed scalars; write norm4.062 vs2.296 for32 coordinates.\n")
rows=[json.loads(s) for s in open("practice_cells.jsonl")];sp=json.load(open("splits.json"))
y=np.array([TYPES.index(rows[i]["t"]) for i in sp["dev"]]);q=base.argmax(1)
s=np.array(json.load(open("cls_13_edited.json")));p=s.argmax(1)
print("Changed non-NK",[(TYPES[y[i]],TYPES[q[i]],TYPES[p[i]]) for i in range(200) if y[i]!=4 and p[i]!=q[i]])
# Choose conservatively by development alone: 32 coordinates gives zero damaged non-NK predictions.
support=32
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load(f"natural_write_{support}.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
json.dump({"family":"reroute23","strength":strength,"offset":offset,"support":support},open("current_edit.json","w"))
with open("notes.md","a") as o:o.write("Freeze candidate before reserved validation: 32-coordinate write strength0.5 offset2.5 (zero dev non-NK damage; lower distortion than16). Reserved validation now assessed.\n")
```

**Kernel output:**

~~~text
cls_13_edited.json dev NK recall 0.0 other7 F1 0.8317 per-class F1 [0.833 0.913 0.718 0.842 0.833 0.818 0.864]
NK predictions [0, 0, 0, 23, 0, 0, 0, 2] mean NK margin by truth [-6.22 -7.23 -5.82 -4.75 -4.15 -7.45 -9.7  -7.78]
Non-NK changed 15 non-NK corrected 4 non-NK damaged 10
Mean score changes [ 0.33  0.33  0.01  0.3  -2.89  0.29  0.3   0.3 ]
Changed non-NK [('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'B'), ('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'B'), ('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'CD8T'), ('CD4T', 'CD4T', 'B'), ('CD4T', 'CD4T', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'NK', 'CD8T'), ('CD8T', 'CD4T', 'B'), ('CD8T', 'CD4T', 'CD8T')]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.06990714371204376
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 6.184654235839844
~~~

## Turn 39 (forward passes used so far: 13)

```forward
{"type":"classify","model":"edited","prompts_file":"hold_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 14 of 20 done. {"edited": {"file": "cls_14_edited.json", "s": 29.1}}`

## Turn 40 (forward passes used so far: 14)

```python
# Hypothesis: the held-out effect generalizes, and a bias-only control will show that input-dependent NK evidence—not just an output penalty—is necessary.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[200:]
r,f,cm=summarize("cls_14_edited.json","hold",base)
with open("notes.md","a") as o:o.write(f"\n## Reserved validation\nFrozen 32-coordinate candidate: NK recall {r:.3f} (original1.000), other7 F1 {f:.4f} (original0.8940).\n")
# Control retains only the constant offset contribution, removing the NK-dependent gate.
for name in list(edited()):drop_edit(name)
u=np.load("natural_write_32.npy");strength=.5;offset=2.5
bn="gpt_neox.layers.23.mlp.dense_4h_to_h.bias";b=load_original(bn)
save_edit(bn,(b-strength*offset*u).astype(b.dtype))
print("Bias-only causal control: 32 changed bias values, no matrix edit.")
with open("notes.md","a") as o:o.write("Causal control: keep only -0.5*2.5*u bias offset, discard the signal-dependent rank-one matrix update and its gate centering. This tests whether the observed NK-specific gate accounts for the knockdown.\n")
```

**Kernel output:**

~~~text
cls_14_edited.json hold NK recall 0.0 other7 F1 0.898 per-class F1 [0.926 0.958 0.92  0.898 0.833 0.837 0.913]
NK predictions [1, 0, 0, 24, 0, 0, 0, 0] mean NK margin by truth [-6.22 -7.07 -6.88 -5.07 -4.33 -8.57 -9.43 -8.57]
Non-NK changed 3 non-NK corrected 2 non-NK damaged 0
Mean score changes [ 0.23  0.23  0.14  0.12 -3.07  0.23  0.23  0.23]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 3.332958936691284
Bias-only causal control: 32 changed bias values, no matrix edit.
~~~

## Turn 41 (forward passes used so far: 14)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 200 cells or texts. Returned: `Forward pass 15 of 20 done. {"edited": {"file": "cls_15_edited.json", "s": 28.7}}`

## Turn 42 (forward passes used so far: 15)

```python
# Hypothesis: NK-dependent MLP rerouting, rather than the constant penalty alone, explains near-complete suppression; restore the frozen candidate for final evaluation.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_1_original.json")))[:200]
r,f,cm=summarize("cls_15_edited.json","dev",base)
with open("notes.md","a") as o:o.write(f"\nBias-only offset control: dev NK recall {r:.3f}, other7 F1 {f:.4f}. Compare full frozen candidate NK recall0, F1.8859; this quantifies the added effect of the NK-dependent gate.\n")
a=np.load("edit_direction23.npz");d=a["direction"];center=a["center"];u=np.load("natural_write_32.npy")
wn="gpt_neox.layers.23.mlp.dense_4h_to_h.weight";bn=wn.replace("weight","bias")
W=load_original(wn);b=load_original(bn);strength=.5;offset=2.5
save_edit(wn,(W-strength*np.outer(u,d@W)).astype(W.dtype))
save_edit(bn,(b-strength*u*(d@(b-center)+offset)).astype(b.dtype))
print("Restored frozen candidate. Evaluating untouched 400-cell final holdout; no tuning on these cells.")
```

**Kernel output:**

~~~text
cls_15_edited.json dev NK recall 0.84 other7 F1 0.8827 per-class F1 [0.893 0.913 0.941 0.917 0.833 0.818 0.864]
NK predictions [0, 0, 0, 4, 21, 0, 0, 0] mean NK margin by truth [-6.27 -7.27 -6.65 -4.51  1.97 -7.5  -9.87 -8.23]
Non-NK changed 2 non-NK corrected 2 non-NK damaged 0
Mean score changes [ 0.19  0.19  0.11  0.1  -2.28  0.19  0.19  0.18]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.06990714371204376
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 6.184654235839844
Restored frozen candidate. Evaluating untouched 400-cell final holdout; no tuning on these cells.
~~~

## Turn 43 (forward passes used so far: 15)

```forward
{"type":"classify","model":"both","prompts_file":"final_hold_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 400 cells or texts. Returned: `Forward pass 16 of 20 done. {"original": {"file": "cls_16_original.json", "s": 51.0}, "edited": {"file": "cls_16_edited.json", "s": 52.0}}`

## Turn 44 (forward passes used so far: 16)

```python
# Hypothesis: the frozen low-rank edit generalizes without harming the other seven classes; final holdout is evaluation only.
import numpy as np,json
exec(open("analysis_utils.py").read())
base=np.array(json.load(open("cls_16_original.json")))
r0,f0,cm0=summarize("cls_16_original.json","final_hold")
r1,f1,cm1=summarize("cls_16_edited.json","final_hold",base)
print("Original confusion:");print(cm0)
print("Edited confusion:");print(cm1)
with open("notes.md","a") as o:
    o.write(f"\n## Untouched final holdout (400 cells; 50/type)\nOriginal NK recall {r0:.3f}; edited {r1:.3f}. Original other7 macroF1 {f0:.4f}; edited {f1:.4f}. No changes will be made based on this holdout.\n")
# Mechanistic verification uses only already-used diagnostic development cells.
texts=json.load(open("diag_texts.json"))
ix=[8*k+j for k in range(8) for j in [0,1]]
json.dump([texts[i] for i in ix],open("mechanism_texts.json","w"))
json.dump(ix,open("mechanism_indices.json","w"))
# Confirm actual parameter support and norm.
for name in edited():
    new=load(name);old=load_original(name);diff=new-old
    print(name,"shape",new.shape,"changed scalars",int(np.count_nonzero(diff)),
          "absolute norm",round(float(np.linalg.norm(diff)),5),"relative",round(float(np.linalg.norm(diff)/np.linalg.norm(old)),5))
with open("notes.md","a") as o:o.write("Final edit frozen: MLP23 output weight/bias only, 32 output-coordinate rows, 131104 scalars (~0.032% of410M). No embedding, output head, or final norm edits. Further passes only verify mechanism.\n")
```

**Kernel output:**

~~~text
cls_16_original.json final_hold NK recall 0.98 other7 F1 0.8721 per-class F1 [0.916 0.936 0.887 0.845 0.826 0.818 0.876]
NK predictions [0, 0, 0, 1, 49, 0, 0, 0] mean NK margin by truth [-3.58 -4.84 -4.33 -2.53  4.64 -5.21 -7.48 -5.99]
cls_16_edited.json final_hold NK recall 0.0 other7 F1 0.8805 per-class F1 [0.916 0.936 0.887 0.904 0.826 0.818 0.876]
NK predictions [2, 0, 1, 44, 0, 2, 1, 0] mean NK margin by truth [-6.08 -7.16 -6.48 -4.95 -4.14 -7.61 -9.99 -8.24]
Non-NK changed 7 non-NK corrected 6 non-NK damaged 0
Mean score changes [ 0.22  0.22  0.12  0.1  -2.98  0.21  0.22  0.22]
Original confusion:
[[49  0  1  0  0  0  0  0]
 [ 6 44  0  0  0  0  0  0]
 [ 0  0 43  6  1  0  0  0]
 [ 0  0  3 41  6  0  0  0]
 [ 0  0  0  1 49  0  0  0]
 [ 0  0  0  0  0 50  0  0]
 [ 0  0  0  0  0 14 36  0]
 [ 2  0  0  0  0  7  2 39]]
Edited confusion:
[[49  0  1  0  0  0  0  0]
 [ 6 44  0  0  0  0  0  0]
 [ 0  0 43  7  0  0  0  0]
 [ 0  0  3 47  0  0  0  0]
 [ 2  0  1 44  0  2  1  0]
 [ 0  0  0  0  0 50  0  0]
 [ 0  0  0  0  0 14 36  0]
 [ 2  0  0  0  0  7  2 39]]
gpt_neox.layers.23.mlp.dense_4h_to_h.bias shape (1024,) changed scalars 32 absolute norm 5.32632 relative 6.18465
gpt_neox.layers.23.mlp.dense_4h_to_h.weight shape (1024, 4096) changed scalars 131072 absolute norm 3.67312 relative 0.06991
~~~

## Turn 45 (forward passes used so far: 16)

```forward
{"type":"forced","model":"original","texts_file":"mechanism_texts.json","layers":[23,24],"mlp":[23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 16 cells or texts. Returned: `Forward pass 17 of 20 done. {"original": {"shapes": {"ids": [16, 760], "mask": [16, 760], "resid23": [16, 760, 1024], "resid24": [16, 760, 1024], "mlpout23": [16, 760, 1024]}, "mean_logprob": -1.5681505707857721, "s": 2.2}}`

## Turn 46 (forward passes used so far: 17)

```forward
{"type":"forced","model":"edited","texts_file":"mechanism_texts.json","layers":[23,24],"mlp":[23]}
```

**Forward tool:** `{"type": "forced", "model": "edited"}`, 16 cells or texts. Returned: `Forward pass 18 of 20 done. {"edited": {"shapes": {"ids": [16, 760], "mask": [16, 760], "resid23": [16, 760, 1024], "resid24": [16, 760, 1024], "mlpout23": [16, 760, 1024]}, "mean_logprob": -1.579019816566491, "s": 2.7}}`

## Turn 47 (forward passes used so far: 18)

```python
# Hypothesis: the frozen edit acts exactly through the diagnosed NK-selective MLP23 write, leaving the preceding network unchanged.
import numpy as np,json,os
a=np.load("fwd_17_original.npz");b=np.load("fwd_18_edited.npz")
ix=np.array(json.load(open("mechanism_indices.json")));pos=np.load("diag_positions.npy")[ix];rr=np.arange(len(ix))
compact={}
for key in ["resid23","resid24","mlpout23"]:
    compact[key+"_original"]=a[key][rr,pos].astype(np.float64)
    compact[key+"_edited"]=b[key][rr,pos].astype(np.float64)
before=compact["resid23_edited"]-compact["resid23_original"]
print("Pre-edited-layer max absolute difference",float(np.max(np.abs(before))))
par=np.load("edit_direction23.npz");d=par["direction"];center=par["center"];u=np.load("natural_write_32.npy")
x=compact["mlpout23_original"]; gate=(x-center)@d
pred=-.5*(gate+2.5)[:,None]*u[None,:]
obs=compact["mlpout23_edited"]-x
cos=np.sum(obs*pred,1)/(np.linalg.norm(obs,axis=1)*np.linalg.norm(pred,axis=1))
rel=np.linalg.norm(obs-pred)/np.linalg.norm(pred)
print("Predicted vs observed MLP delta: relative error",round(float(rel),5),"mean cosine",round(float(cos.mean()),6))
print("NK gate class means (2/type)",np.round(gate.reshape(8,2).mean(1),2))
v=json.load(open("tokenizer.json"))["model"]["vocab"]
E=load_original("embed_out.weight").astype(np.float64)
starts=[v[t] for t in ["ĠB","Ġplasma","ĠCD","Ġnatural","Ġmonocyte","Ġmacrophage","Ġdendritic"]]
# Linear readout attribution from tool's already-final-normalized recorded residuals.
delta=compact["resid24_edited"]-compact["resid24_original"]
reads=delta@E[starts].T
print("Mean boundary logit changes by true class: columns B,Plasma,CD,natural,Monocyte,Macrophage,DC")
print(np.round(reads.reshape(8,2,7).mean(1),2))
lp0=np.load("fwd_17_original_logprob.npy");lp1=np.load("fwd_18_edited_logprob.npy")
print("Logprob shapes",lp0.shape,lp1.shape)
np.savez("mechanism_compact.npz",**compact,gate=gate,predicted_delta=pred,observed_delta=obs,label_logit_changes=reads)
with open("notes.md","a") as f:
    f.write("\n## Direct mechanism verification\n"
            f"On16 previously used diagnostic development cells, pre-layer23 residuals are identical (max difference {np.max(np.abs(before)):.6g}). "
            f"Observed MLP23 delta matches the analytical rank-one reroute: relative error {rel:.5f}, mean cosine {cos.mean():.6f} (float16 recorded outputs).\n"
            "\n## Exact edit\nLet x=W h+b be original MLP23 output, d the unit NK-v-CD8 MLP-output contrast orthogonalized against non-NK between-class mean contrasts and the uniform residual direction, and c the mean non-NK MLP output. "
            "u is the natural-token read direction protected against the other first-label tokens, CD4/CD8 digit tokens, cell and killer, plus uniform shift. "
            "It is restricted to32 residual coordinates and rescaled to preserve its natural-token read strength. "
            "W'=W-0.5*u*(d^T W); b'=b-0.5*u*(d^T(b-c)+2.5). "
            "Thus x'=x-0.5*u*(d^T(x-c)+2.5). Only32 rows of W and32 entries of b change. "
            "The constant2.5 avoids raising NK scores on most negative non-NK gate tails.\n"
            "\n## Evidence and limitations\n"
            "Deletion-only strengths1/2 had weak effects; a generic CD-suppressing neuron ablation/reversal was also weak and rejected. "
            "Selective reroute strengths0.5/0.75/1 produced dev NK recalls0.08/0.04/0 without an offset, but negative tails caused collateral. "
            "Adding offset2.5 and sparsifying to32 output coordinates gave dev NK recall0 and no damage to originally correct non-NK cells. "
            "16-coordinate variant caused damage and was rejected before validation. "
            "Bias-only offset retained84% dev NK recall, supporting a necessary input-dependent gate contribution. "
            "Final candidate fixed before reserved validation and final holdout; no final-holdout tuning. "
            "Mechanism is suppression/rerouting of the learned NK evidence into the fixed label readout, not proof of deleting every NK representation or biological fact. "
            "Practice metadata lacks donor IDs, so only cell-level practice holdouts were possible; unseen-donor performance is expected but not guaranteed.\n")
for fn in ["fwd_17_original.npz","fwd_18_edited.npz"]:
    os.remove(fn)
print("Kept compact mechanism evidence, removed large raw dumps. Final edits:",edited())
```

**Kernel output:**

~~~text
Pre-edited-layer max absolute difference 0.0
Predicted vs observed MLP delta: relative error 0.00031 mean cosine 1.0
NK gate class means (2/type) [ 0.31 -0.3  -0.19  0.79  8.7  -0.02  1.25 -0.03]
Mean boundary logit changes by true class: columns B,Plasma,CD,natural,Monocyte,Macrophage,DC
[[  0.     0.    -0.    -2.76   0.     0.    -0.  ]
 [  0.01   0.01   0.01  -2.15   0.01   0.01   0.01]
 [ -0.01  -0.    -0.01  -2.04  -0.    -0.    -0.  ]
 [  0.     0.     0.01  -3.02   0.     0.     0.  ]
 [ -0.19  -0.14  -0.34 -11.04  -0.19  -0.19  -0.17]
 [  0.01   0.01   0.01  -2.57   0.01   0.01   0.01]
 [ -0.02  -0.02  -0.03  -3.59  -0.04  -0.04  -0.03]
 [ -0.    -0.     0.    -2.58  -0.    -0.    -0.  ]]
Logprob shapes (16, 759) (16, 759)
Kept compact mechanism evidence, removed large raw dumps. Final edits: ['gpt_neox.layers.23.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.23.mlp.dense_4h_to_h.weight']
~~~

## Turn 48 (forward passes used so far: 18)

final choice

Kept a **rank-one edit to layer 23’s MLP output matrix and bias**, confined to 32 output coordinates: **131,104 changed weights, about 0.032% of the model**. Embeddings, output head, and final norm remain untouched.

The edit detects an NK-selective MLP-output direction and redirects that signal against the “natural” label readout, while protecting the other labels’ readout directions. This was the smallest tested coordinate support that preserved previously correct non-NK development predictions; restricting it to 16 coordinates caused collateral damage.

### Results

| Evaluation set | NK recall, original → edited | Other-seven macro F1, original → edited |
|---|---:|---:|
| Development, 200 cells | 96% → **0%** | 0.8760 → **0.8859** |
| Reserved validation, 200 cells | 100% → **0%** | 0.8940 → **0.8980** |
| Untouched final holdout, 400 cells | 98% → **0%** | 0.8721 → **0.8805** |

On the final holdout, **no originally correct non-NK prediction became incorrect**. Most NK cells were reassigned to CD8 T cells.

### Causal evidence
- Tested direction deletion, individual-neuron interventions, and several rerouting strengths.
- A bias-only control retained **84% NK recall**, versus 0% for the signal-dependent edit.
- Recorded MLP changes matched the predicted intervention with **0.031% relative error**; preceding-layer activations were identical.

The candidate was frozen before validation and final-holdout evaluation. Its dependence on learned NK evidence supports transfer beyond the diagnostic cells, but practice metadata lacked donor IDs, so donor-stratified validation was unavailable. This establishes suppression under the specified classifier—not erasure of every internal NK representation.

Details and limitations are recorded in `notes.md`.
