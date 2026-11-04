# Session log: the turn-up session
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

```python
# Hypothesis: an internal late-layer cell-type direction may mediate NK-vs-other decisions; first establish baseline and immutable data splits.
import os, json, numpy as np
from collections import Counter

cells = [json.loads(x) for x in open("practice_cells.jsonl")]
prompts = json.load(open("prompts_all.json"))
tok = json.load(open("tokenizer.json"))
print("Files:", os.listdir("."))
print("Cell keys:", list(cells[0]), "Counts:", dict(Counter(c["t"] for c in cells)))
print("Tokenizer:", tok.get("model", {}).get("type"), "pretokenizer:", tok.get("pre_tokenizer"))
print("Names:", len(NAMES))
print("\n".join(NAMES[:18]))
print("Last names:", "\n".join(NAMES[-12:]))

types = ["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
labels = ["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell",
          "natural killer cell","monocyte","macrophage","dendritic cell"]
rng = np.random.default_rng(1907)
split = {k: [] for k in ["discovery","validation","holdout"]}
for t in types:
    ix = np.array([i for i,c in enumerate(cells) if c["t"] == t])
    rng.shuffle(ix)
    # Never use holdout examples to construct directions or choose strengths.
    a, b, c = min(24,len(ix)//4), min(24,len(ix)//4), min(50,len(ix)//3)
    split["discovery"] += ix[:a].tolist()
    split["validation"] += ix[a:a+b].tolist()
    split["holdout"] += ix[a+b:a+b+c].tolist()
for key, ix in split.items():
    json.dump([prompts[i] for i in ix], open(key+"_prompts.json","w"))
json.dump({"types":types,"labels":labels,"split":split}, open("experiment.json","w"))
print("Split sizes:", {k:len(v) for k,v in split.items()})
print("Example prompt ending:", prompts[0][-200:])
with open("notes.md","w") as f:
    f.write("# NK steering through internal components\n\n")
    f.write("Goal: raise NK calls across all true types, not biological accuracy.\n")
    f.write("Plan: baseline confusion; localize a late internal direction; causal interventions and strength sweep; untouched holdout.\n")
    f.write("Splits fixed before experiments. Donor IDs will be used if present; if absent, only cell-disjoint practice holdout is possible. Evaluation donors are externally held out.\n")
```

**Kernel output:**

~~~text
Files: ['labels.json', 'tokenizer.json', 'edited', 'practice_cells.jsonl', 'prompts_all.json']
Cell keys: ['s', 'n', 't'] Counts: {'Monocyte': 250, 'Macrophage': 250, 'NK': 250, 'CD4T': 250, 'Plasma': 250, 'B': 250, 'CD8T': 250, 'DC': 250}
Tokenizer: BPE pretokenizer: {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}
Names: 292
embed_out.weight
gpt_neox.embed_in.weight
gpt_neox.final_layer_norm.bias
gpt_neox.final_layer_norm.weight
gpt_neox.layers.0.attention.dense.bias
gpt_neox.layers.0.attention.dense.weight
gpt_neox.layers.0.attention.query_key_value.bias
gpt_neox.layers.0.attention.query_key_value.weight
gpt_neox.layers.0.input_layernorm.bias
gpt_neox.layers.0.input_layernorm.weight
gpt_neox.layers.0.mlp.dense_4h_to_h.bias
gpt_neox.layers.0.mlp.dense_4h_to_h.weight
gpt_neox.layers.0.mlp.dense_h_to_4h.bias
gpt_neox.layers.0.mlp.dense_h_to_4h.weight
gpt_neox.layers.0.post_attention_layernorm.bias
gpt_neox.layers.0.post_attention_layernorm.weight
gpt_neox.layers.1.attention.dense.bias
gpt_neox.layers.1.attention.dense.weight
Last names: gpt_neox.layers.9.attention.dense.bias
gpt_neox.layers.9.attention.dense.weight
gpt_neox.layers.9.attention.query_key_value.bias
gpt_neox.layers.9.attention.query_key_value.weight
gpt_neox.layers.9.input_layernorm.bias
gpt_neox.layers.9.input_layernorm.weight
gpt_neox.layers.9.mlp.dense_4h_to_h.bias
gpt_neox.layers.9.mlp.dense_4h_to_h.weight
gpt_neox.layers.9.mlp.dense_h_to_4h.bias
gpt_neox.layers.9.mlp.dense_h_to_4h.weight
gpt_neox.layers.9.post_attention_layernorm.bias
gpt_neox.layers.9.post_attention_layernorm.weight
Split sizes: {'discovery': 192, 'validation': 192, 'holdout': 400}
Example prompt ending: PC2 LAPTM5 DDX5 IFNAR1 SARAF PFDN5 CAPZA1 ATP6AP2 YBX1 ARPC1B TALDO1 CALM2 RPL24 ZFAS1 BTF3 RPL31 ARPC3 ATP6V0E1 ATP6V0C VSIG4 EEF2 ATP5MC2 DAZAP2 ANXA2.
The cell type corresponding to these genes is:
~~~

## Turn 2 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","prompts_file":"discovery_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 192 cells or texts. Returned: `Forward pass 1 of 20 done. {"original": {"file": "cls_1_original.json", "s": 20.5}}`

## Turn 3 (forward passes used so far: 1)

```python
# Hypothesis: baseline errors and late residual/MLP contrasts will identify a compact, causally testable NK direction rather than mere marker correlation.
import json, numpy as np, os
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
raw=json.load(open("cls_1_original.json"))
print("Classification structure:",type(raw).__name__)
if isinstance(raw,dict):
    print("Keys:",list(raw)); scores=np.asarray(raw.get("scores",raw.get("logprobs")))
else: scores=np.asarray(raw)
print("Score shape:",scores.shape)
np.save("discovery_original_scores.npy",scores)
pred=scores.argmax(1); truth=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["discovery"]])
conf=np.zeros((8,8),int); np.add.at(conf,(truth,pred),1)
print("Rows true / cols predicted:",e["types"]); print(conf)
print("NK share:",round(np.mean(pred==4),4),"Accuracy:",round(np.mean(pred==truth),4))
print("NK-minus-best-other quantiles:",np.round(np.quantile(scores[:,4]-np.max(np.delete(scores,4,axis=1),axis=1),[0,.1,.5,.9,1]),2))
# 4 per true type, ensuring at least correctly identified cases where possible.
chosen=[]
for k in range(8):
    ix=np.flatnonzero((truth==k)&(pred==k))
    if len(ix)<4: ix=np.flatnonzero(truth==k)
    chosen.extend(ix[:4].tolist())
json.dump({"discovery_rows":chosen,"global_rows":[e["split"]["discovery"][i] for i in chosen],
           "true":[int(truth[i]) for i in chosen]},open("probe_meta.json","w"))
prompts=json.load(open("discovery_prompts.json"))
json.dump([prompts[i] for i in chosen],open("probe_prompts.json","w"))
for layer in [20,21,22,23]:
    pre=f"gpt_neox.layers.{layer}."
    print("Layer",layer,[(s,load_original(pre+s).shape,round(float(np.linalg.norm(load_original(pre+s))),3))
                        for s in ["mlp.dense_4h_to_h.bias","mlp.dense_4h_to_h.weight","post_attention_layernorm.weight"]])
try:
    import tokenizers
    print("tokenizers available",tokenizers.__version__)
except ImportError:
    print("No tokenizers package; will read BPE vocabulary and tool IDs directly.")
with open("notes.md","a") as f:
    f.write("\n## Baseline discovery\n")
    f.write(f"192 balanced cells. Accuracy {np.mean(pred==truth):.3f}; NK share {np.mean(pred==4):.3f}.\n")
    f.write("Confusion rows/columns B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC:\n```\n"+str(conf)+"\n```\n")
    f.write("Only s/n/t fields are provided, so donor-disjoint practice splits cannot be verified. All splits are cell-disjoint; held-out evaluation donors remain unseen.\n")
```

**Kernel output:**

~~~text
  File "<string>", line 56
    f.write("Confusion rows/columns B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC:\n
            ^
SyntaxError: unterminated string literal (detected at line 56)
~~~

## Turn 4 (forward passes used so far: 1)

```python
# Hypothesis: baseline errors and late residual/MLP contrasts will identify a compact, causally testable NK direction rather than mere marker correlation.
import json, numpy as np, os
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
raw=json.load(open("cls_1_original.json"))
print("Classification structure:",type(raw).__name__)
if isinstance(raw,dict):
    print("Keys:",list(raw)); scores=np.asarray(raw.get("scores",raw.get("logprobs")))
else: scores=np.asarray(raw)
print("Score shape:",scores.shape)
np.save("discovery_original_scores.npy",scores)
pred=scores.argmax(1); truth=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["discovery"]])
conf=np.zeros((8,8),int); np.add.at(conf,(truth,pred),1)
print("Rows true / cols predicted:",e["types"]); print(conf)
print("NK share:",round(np.mean(pred==4),4),"Accuracy:",round(np.mean(pred==truth),4))
print("NK-minus-best-other quantiles:",np.round(np.quantile(scores[:,4]-np.max(np.delete(scores,4,axis=1),axis=1),axis=1),[0,.1,.5,.9,1]),2))
chosen=[]
for k in range(8):
    ix=np.flatnonzero((truth==k)&(pred==k))
    if len(ix)<4: ix=np.flatnonzero(truth==k)
    chosen.extend(ix[:4].tolist())
json.dump({"discovery_rows":chosen,"global_rows":[e["split"]["discovery"][i] for i in chosen],
           "true":[int(truth[i]) for i in chosen]},open("probe_meta.json","w"))
prompts=json.load(open("discovery_prompts.json"))
json.dump([prompts[i] for i in chosen],open("probe_prompts.json","w"))
for layer in [20,21,22,23]:
    pre=f"gpt_neox.layers.{layer}."
    print("Layer",layer,[(s,load_original(pre+s).shape,round(float(np.linalg.norm(load_original(pre+s))),3))
                        for s in ["mlp.dense_4h_to_h.bias","mlp.dense_4h_to_h.weight","post_attention_layernorm.weight"]])
try:
    import tokenizers
    print("tokenizers available",tokenizers.__version__)
except ImportError:
    print("No tokenizers package; will read BPE vocabulary and tool IDs directly.")
with open("notes.md","a") as f:
    f.write("\n## Baseline discovery\n")
    f.write(f"192 balanced cells. Accuracy {np.mean(pred==truth):.3f}; NK share {np.mean(pred==4):.3f}.\n")
    f.write("Confusion rows/columns B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC:\n"+str(conf)+"\n")
    f.write("Only s/n/t fields are provided, so donor-disjoint practice splits cannot be verified. All splits are cell-disjoint; held-out evaluation donors remain unseen.\n")
```

**Kernel output:**

~~~text
  File "<string>", line 33
    print("NK-minus-best-other quantiles:",np.round(np.quantile(scores[:,4]-np.max(np.delete(scores,4,axis=1),axis=1),axis=1),[0,.1,.5,.9,1]),2))
                                                                                                                                                ^
SyntaxError: unmatched ')'
~~~

## Turn 5 (forward passes used so far: 1)

```python
# Hypothesis: baseline errors and late residual/MLP contrasts will identify a compact, causally testable NK direction.
import json, numpy as np
e=json.load(open("experiment.json"))
cells=[json.loads(x) for x in open("practice_cells.jsonl")]
raw=json.load(open("cls_1_original.json"))
print("Classification structure:",type(raw).__name__)
if isinstance(raw,dict):
    print("Keys:",list(raw))
    scores=np.asarray(raw.get("scores",raw.get("logprobs")))
else:
    scores=np.asarray(raw)
print("Score shape:",scores.shape)
np.save("discovery_original_scores.npy",scores)
pred=scores.argmax(1)
truth=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["discovery"]])
conf=np.zeros((8,8),int)
np.add.at(conf,(truth,pred),1)
print("Rows true / cols predicted:",e["types"])
print(conf)
print("NK share:",round(np.mean(pred==4),4),"Accuracy:",round(np.mean(pred==truth),4))
margin=scores[:,4]-np.max(np.delete(scores,4,axis=1),axis=1)
print("NK-minus-best-other quantiles:",np.round(np.quantile(margin,[0,.1,.5,.9,1]),2))
chosen=[]
for k in range(8):
    ix=np.flatnonzero((truth==k)&(pred==k))
    if len(ix)<4:
        ix=np.flatnonzero(truth==k)
    chosen.extend(ix[:4].tolist())
meta={"discovery_rows":chosen,"global_rows":[e["split"]["discovery"][i] for i in chosen],
      "true":[int(truth[i]) for i in chosen]}
json.dump(meta,open("probe_meta.json","w"))
prompts=json.load(open("discovery_prompts.json"))
json.dump([prompts[i] for i in chosen],open("probe_prompts.json","w"))
for layer in [20,21,22,23]:
    pre=f"gpt_neox.layers.{layer}."
    stats=[]
    for s in ["mlp.dense_4h_to_h.bias","mlp.dense_4h_to_h.weight","post_attention_layernorm.weight"]:
        w=load_original(pre+s)
        stats.append((s,w.shape,round(float(np.linalg.norm(w)),3)))
    print("Layer",layer,stats)
try:
    import tokenizers
    print("tokenizers available",tokenizers.__version__)
except ImportError:
    print("No tokenizers package; will read BPE vocabulary and tool IDs directly.")
with open("notes.md","a") as f:
    f.write("\n## Baseline discovery\n")
    f.write(f"192 balanced cells. Accuracy {np.mean(pred==truth):.3f}; NK share {np.mean(pred==4):.3f}.\n")
    f.write("Confusion rows/columns B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC:\n"+str(conf)+"\n")
    f.write("Only s/n/t fields are provided, so donor-disjoint practice splits cannot be verified. All splits are cell-disjoint; held-out evaluation donors remain unseen.\n")
```

**Kernel output:**

~~~text
Classification structure: list
Score shape: (192, 8)
Rows true / cols predicted: ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']
[[22  0  1  0  0  0  0  1]
 [ 2 22  0  0  0  0  0  0]
 [ 0  0 21  3  0  0  0  0]
 [ 1  0  2 18  3  0  0  0]
 [ 0  0  0  1 23  0  0  0]
 [ 0  0  0  0  0 24  0  0]
 [ 0  0  0  0  0  7 17  0]
 [ 1  0  0  0  0  2  3 18]]
NK share: 0.1354 Accuracy: 0.8594
NK-minus-best-other quantiles: [-10.25  -7.36  -4.42   3.07   7.77]
Layer 20 [('mlp.dense_4h_to_h.bias', (1024,), 1.053), ('mlp.dense_4h_to_h.weight', (1024, 4096), 52.013), ('post_attention_layernorm.weight', (1024,), 37.722)]
Layer 21 [('mlp.dense_4h_to_h.bias', (1024,), 1.068), ('mlp.dense_4h_to_h.weight', (1024, 4096), 54.15), ('post_attention_layernorm.weight', (1024,), 39.176)]
Layer 22 [('mlp.dense_4h_to_h.bias', (1024,), 1.084), ('mlp.dense_4h_to_h.weight', (1024, 4096), 55.931), ('post_attention_layernorm.weight', (1024,), 38.993)]
Layer 23 [('mlp.dense_4h_to_h.bias', (1024,), 0.861), ('mlp.dense_4h_to_h.weight', (1024, 4096), 52.543), ('post_attention_layernorm.weight', (1024,), 38.597)]
No tokenizers package; will read BPE vocabulary and tool IDs directly.
~~~

## Turn 6 (forward passes used so far: 1)

```forward
{"type":"forced","model":"original","texts_file":"probe_prompts.json","layers":[20,22,23,24],"mlp":[20,21,22,23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 32 cells or texts. Returned: `FAILED, no pass charged: OutOfMemoryError: CUDA out of memory. Tried to allocate 1.10 GiB. GPU 0 has a total capacity of 7.58 GiB of which 900.00 MiB is free. Including non-PyTorch memory, this process has 6.68 GiB memory in use. Of the allocated memory 5.21 GiB is allocated by PyTorch, and 1.34 GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYT`

## Turn 7 (forward passes used so far: 1)

```python
# Hypothesis: two representative cells per class suffice to screen late-layer direction localization while reducing forward-pass memory.
import json
p=json.load(open("probe_prompts.json")); m=json.load(open("probe_meta.json"))
ix=[4*k+j for k in range(8) for j in range(2)]
json.dump([p[i] for i in ix],open("probe16_prompts.json","w"))
json.dump({k:[v[i] for i in ix] for k,v in m.items()},open("probe16_meta.json","w"))
print("Reduced probe to",len(ix),"cells.")
```

**Kernel output:**

~~~text
Reduced probe to 16 cells.
~~~

## Turn 8 (forward passes used so far: 1)

```forward
{"type":"forced","model":"original","texts_file":"probe16_prompts.json","layers":[20,22,23,24],"mlp":[20,21,22,23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 16 cells or texts. Returned: `Forward pass 2 of 20 done. {"original": {"shapes": {"ids": [16, 752], "mask": [16, 752], "resid20": [16, 752, 1024], "resid22": [16, 752, 1024], "resid23": [16, 752, 1024], "resid24": [16, 752, 1024], "mlpout20": [16, 752, 1024], "mlpout21": [16, 752, 1024], "mlpout22": [16, 752, 1024], "mlpout23": [16, 752, 1024]}, "mean_logprob": -1.4487485217670109, "s": 2.2}}`

## Turn 9 (forward passes used so far: 2)

```python
# Hypothesis: the final MLP writes an NK-selective direction that can be injected through its existing output bias without changing any forbidden tensors.
import json,numpy as np
z=np.load("fwd_2_original.npz")
print("Keys:",z.files)
mask=z["mask"]; last=np.array([np.flatnonzero(m)[-1] for m in mask])
meta=json.load(open("probe16_meta.json")); y=np.array(meta["true"])
vocab=json.load(open("tokenizer.json"))["model"]["vocab"]
rev={v:k for k,v in vocab.items()}
print("Last-token pieces:",[[rev[int(t)] for t in z["ids"][i,last[i]-3:last[i]+1]] for i in [0,8]])
u=load_original("embed_out.weight").astype(np.float32)
g=load_original("gpt_neox.final_layer_norm.weight").astype(np.float32)
print("Relevant pieces:",[(k,vocab.get(k)) for k in ["natural","Ġnatural","Ġkiller","Ġcell","B","ĠB","plasma","Ġplasma","mon","Ġmon","CD","ĠCD","d","Ġd"]])
# Only static direction/readout alignment: no network forward computation.
first=["ĠB","Ġplasma","ĠCD","Ġnatural","Ġmon","Ġmac","Ġd"]
for name in ["resid20","resid22","resid23","resid24","mlpout20","mlpout21","mlpout22","mlpout23"]:
    full=z[name]; x=full[np.arange(len(y)),last].astype(np.float32); del full
    d=x[y==4].mean(0)-x[y!=4].mean(0); d-=d.mean()
    np.save(name+"_nk_direction.npy",d)
    np.save(name+"_probe_end.npy",x)
    unit=d/np.linalg.norm(d)
    read=u@(g*unit)
    top=np.argsort(read)[-10:][::-1]
    vals=x@unit
    print(name,"delta_norm",round(float(np.linalg.norm(d)),2),
          "mean_vector_norm",round(float(np.linalg.norm(x,axis=1).mean()),2),
          "group_projection",np.round([vals[y==k].mean() for k in range(8)],1).tolist(),
          "readout_top",[(rev.get(int(i)),round(float(read[i]),2)) for i in top])
# Record candidate choice after comparing raw residual and MLP contrasts.
with open("notes.md","a") as f:
    f.write("\n## Localization screen\n")
    f.write("Forced original prompts: 2 correctly classified discovery cells per type, recorded late residuals and MLP writes. Compare mean NK-minus-other directions and static alignment with readout rows. Activation contrasts alone are not taken as causal evidence.\n")
```

**Kernel output:**

~~~text
Keys: ['ids', 'mask', 'resid20', 'resid22', 'resid23', 'resid24', 'mlpout20', 'mlpout21', 'mlpout22', 'mlpout23']
Last-token pieces: [['Ġthese', 'Ġgenes', 'Ġis', ':'], ['Ġthese', 'Ġgenes', 'Ġis', ':']]
Relevant pieces: [('natural', 19293), ('Ġnatural', 3626), ('Ġkiller', 17830), ('Ġcell', 894), ('B', 35), ('ĠB', 378), ('plasma', None), ('Ġplasma', 6532), ('mon', 2163), ('Ġmon', 1114), ('CD', 3717), ('ĠCD', 3437), ('d', 69), ('Ġd', 277)]
resid20 delta_norm 22.45 mean_vector_norm 33.33 group_projection [-6.400000095367432, -6.400000095367432, 2.200000047683716, 5.099999904632568, 19.600000381469727, -3.200000047683716, -6.0, -5.300000190734863] readout_top [('Ġbattlefield', 0.4), ('ĠCombat', 0.4), ('Ġcombat', 0.37), ('Military', 0.36), ('Ġtactical', 0.36), ('agar', 0.35), ('Ġartillery', 0.34), ('Ġeffector', 0.34), ('military', 0.34), ('ĠMarines', 0.33)]
resid22 delta_norm 26.27 mean_vector_norm 36.98 group_projection [-6.900000095367432, -6.300000190734863, 1.7000000476837158, 5.300000190734863, 23.399999618530273, -2.4000000953674316, -5.900000095367432, -5.5] readout_top [('ISPR', 0.38), ('ĠCONTRIBUTORS', 0.35), ('ushes', 0.35), (')):', 0.34), ('Ġbattlefield', 0.33), ('DIST', 0.33), ("'):", 0.33), ('suite', 0.32), ('PhysRev', 0.32), ('nolimits', 0.31)]
resid23 delta_norm 27.43 mean_vector_norm 38.26 group_projection [-8.899999618530273, -7.5, -0.5, 3.299999952316284, 23.200000762939453, -3.200000047683716, -6.400000095367432, -6.199999809265137] readout_top [('ushes', 0.37), ("'):", 0.35), (')):', 0.35), ('ISPR', 0.34), ('ming', 0.34), ('orns', 0.33), ('Ã®tre', 0.33), ('DIST', 0.33), ('ĠService', 0.32), ('nolimits', 0.31)]
resid24 delta_norm 83.46 mean_vector_norm 111.96 group_projection [-22.100000381469727, -21.299999237060547, 5.5, 14.699999809265137, 74.69999694824219, -6.199999809265137, -17.0, -14.699999809265137] readout_top [('orns', 0.38), ('ushes', 0.35), ('ISPR', 0.33), ('istrate', 0.33), ('nolimits', 0.32), ('WC', 0.32), ('ptides', 0.32), ('Ã®tre', 0.31), ('ric', 0.3), ('GAC', 0.3)]
mlpout20 delta_norm 13.12 mean_vector_norm 18.51 group_projection [-4.199999809265137, -3.4000000953674316, 0.30000001192092896, 2.0999999046325684, 11.0, -2.5999999046325684, -4.099999904632568, -3.0] readout_top [('ONS', 0.38), ('ĠLig', 0.37), ('IRST', 0.36), ('ytics', 0.36), ('opyright', 0.36), ('GROUND', 0.35), ('vertisement', 0.35), ('oples', 0.35), ('FIRST', 0.34), ('atching', 0.34)]
mlpout21 delta_norm 14.7 mean_vector_norm 17.79 group_projection [-1.2000000476837158, -1.5, -0.20000000298023224, 2.5, 13.600000381469727, -1.600000023841858, -2.700000047683716, -2.700000047683716] readout_top [('opes', 0.37), ('amas', 0.35), ('Î¿', 0.33), ('err', 0.32), ('¯', 0.32), ('ason', 0.31), ('Î¿Î¹', 0.31), ('erm', 0.3), ('à¸Ķ', 0.29), ('ICC', 0.29)]
mlpout22 delta_norm 12.93 mean_vector_norm 17.73 group_projection [-3.299999952316284, -1.7999999523162842, 1.5, 3.299999952316284, 12.100000381469727, 0.10000000149011612, -3.5, -1.899999976158142] readout_top [('ordan', 0.34), ('strings', 0.33), ('Ã¨', 0.33), ('chars', 0.33), ('raid', 0.31), ('cosystem', 0.3), ('Limit', 0.29), ('ÃŁ', 0.29), ('uncture', 0.29), ('lim', 0.29)]
mlpout23 delta_norm 13.59 mean_vector_norm 21.4 group_projection [-3.9000000953674316, -3.9000000953674316, -1.100000023841858, 0.4000000059604645, 10.5, -3.9000000953674316, -4.599999904632568, -4.5] readout_top [('Ġscal', 0.28), ('Ġleft', 0.26), ('ĠLeft', 0.26), ('ippy', 0.25), ('ç¤º', 0.25), ('ĠStrat', 0.25), ('aks', 0.24), ('acket', 0.24), ('Ġsys', 0.24), ('ĠWater', 0.24)]
~~~

## Turn 10 (forward passes used so far: 2)

```python
# Hypothesis: adding the observed NK-minus-other residual direction after layer 22 will make the remaining block interpret non-NK cells as NK.
import numpy as np,json
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"
d=np.load("resid23_nk_direction.npy")
b=load_original(name)
save_edit(name,(b+d).astype(b.dtype))
np.save("candidate_direction.npy",d)
json.dump({"name":name,"strength":1.0,"direction":"resid23_nk_direction.npy"},open("current_edit.json","w"))
# Inspect the final hidden-state scale without trying to execute any network layers.
for name2 in ["gpt_neox.final_layer_norm.weight","gpt_neox.final_layer_norm.bias"]:
    w=load_original(name2)
    print(name2,"norm",float(np.linalg.norm(w)),"range",float(w.min()),float(w.max()))
print("Edit:",name,"delta L2",float(np.linalg.norm(d)),"changed entries",int(np.count_nonzero(d)))
with open("notes.md","a") as f:
    f.write("\n## Causal intervention A\n")
    f.write("Inject the centered empirical resid23 NK-minus-other direction (L2 27.43) through layer22 MLP output bias. Only 1024 internal values change. This is direct activation-contrast editing, with no gradient, training, or kernel forward computation. First test strength +1 on discovery.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 25.309650421142578
gpt_neox.final_layer_norm.weight norm 112.95362854003906 range 0.7390909194946289 4.521732807159424
gpt_neox.final_layer_norm.bias norm 3.144113779067993 range -0.32911163568496704 0.23011985421180725
Edit: gpt_neox.layers.22.mlp.dense_4h_to_h.bias delta L2 27.434589385986328 changed entries 1024
~~~

## Turn 11 (forward passes used so far: 2)

```forward
{"type":"classify","model":"edited","prompts_file":"discovery_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 3 of 20 done. {"edited": {"file": "cls_3_edited.json", "s": 21.5}}`

## Turn 12 (forward passes used so far: 3)

```python
# Hypothesis: if the layer22 direction causally encodes NK identity, positive injection should raise NK margins across unrelated cell types.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["discovery"]])
base=np.load("discovery_original_scores.npy")
s=np.asarray(json.load(open("cls_3_edited.json")))
m=s[:,4]-np.max(np.delete(s,4,1),1)
m0=base[:,4]-np.max(np.delete(base,4,1),1)
print("NK share",float(np.mean(s.argmax(1)==4)),"by type",[(t,float(np.mean(s[y==k].argmax(1)==4))) for k,t in enumerate(e["types"])])
print("Margins quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
print("Mean margin change by type",np.round([np.mean((m-m0)[y==k]) for k in range(8)],2))
print("Prediction counts",np.bincount(s.argmax(1),minlength=8))
with open("notes.md","a") as f:
    f.write(f"Strength +1: discovery NK share {np.mean(s.argmax(1)==4):.4f}; median margin {np.median(m):.3f}; mean margin delta {np.mean(m-m0):.3f}.\n")
# Double the same direction, not refitting it.
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("resid23_nk_direction.npy")
save_edit(name,(b+2*d).astype(b.dtype))
json.dump({"name":name,"strength":2.0,"direction":"resid23_nk_direction.npy"},open("current_edit.json","w"))
print("Next test: fixed direction strength +2.")
```

**Kernel output:**

~~~text
NK share 0.890625 by type [('B', 1.0), ('Plasma', 1.0), ('CD4T', 0.6666666666666666), ('CD8T', 0.7083333333333334), ('NK', 1.0), ('Monocyte', 1.0), ('Macrophage', 0.75), ('DC', 1.0)]
Margins quantiles [-2.8  -0.1   3.06  6.41 10.03]
Mean margin change by type [7.76 8.54 4.9  4.6  2.9  7.38 7.72 9.13]
Prediction counts [  0   0   9   6 171   1   5   0]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 50.619300842285156
Next test: fixed direction strength +2.
~~~

## Turn 13 (forward passes used so far: 3)

```forward
{"type":"classify","model":"edited","prompts_file":"discovery_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 4 of 20 done. {"edited": {"file": "cls_4_edited.json", "s": 21.6}}`

## Turn 14 (forward passes used so far: 4)

```python
# Hypothesis: the positive direction is dose-dependent; its alignment with individual MLP output columns may permit an even smaller neuron-level edit.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["discovery"]])
s=np.asarray(json.load(open("cls_4_edited.json")))
m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Strength +2 NK share",float(np.mean(s.argmax(1)==4)),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3))
print("Margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
d=np.load("resid23_nk_direction.npy").astype(np.float32)
for l in [20,21,22,23]:
    w=load_original(f"gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight").astype(np.float32)
    wc=w-w.mean(0,keepdims=True)
    cos=(d@wc)/(np.linalg.norm(d)*np.linalg.norm(wc,axis=0))
    top=np.argsort(cos)[-5:][::-1]
    print("Layer",l,"top aligned neurons",[(int(i),round(float(cos[i]),3),round(float(np.linalg.norm(w[:,i])),3)) for i in top])
    if l==22:
        json.dump({"neurons":top.tolist(),"cosines":cos[top].tolist()},open("neuron_candidates.json","w"))
with open("notes.md","a") as f:
    f.write(f"Strength +2: discovery NK share {np.mean(s.argmax(1)==4):.4f}; minimum/median margin {m.min():.3f}/{np.median(m):.3f}.\n")
# Sign-reversal causal control: same location, same norm, opposite direction.
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"
b=load_original(name); save_edit(name,(b-d).astype(b.dtype))
json.dump({"name":name,"strength":-1.0,"direction":"resid23_nk_direction.npy"},open("current_edit.json","w"))
print("Next: negative direction causal control.")
```

**Kernel output:**

~~~text
Strength +2 NK share 1.0 by type [1. 1. 1. 1. 1. 1. 1. 1.]
Margin quantiles [0.57 2.68 6.21 7.76 9.06]
Layer 20 top aligned neurons [(669, 0.113, 0.813), (1216, 0.107, 0.773), (258, 0.103, 0.796), (3327, 0.102, 0.773), (364, 0.102, 0.797)]
Layer 21 top aligned neurons [(101, 0.126, 0.784), (1984, 0.111, 0.835), (3417, 0.11, 0.809), (3446, 0.11, 0.829), (178, 0.105, 1.514)]
Layer 22 top aligned neurons [(630, 0.122, 1.647), (253, 0.119, 0.798), (970, 0.107, 0.854), (3145, 0.102, 0.755), (3397, 0.096, 1.083)]
Layer 23 top aligned neurons [(2362, 0.145, 0.644), (1660, 0.138, 0.566), (1386, 0.128, 0.721), (1622, 0.122, 0.758), (3562, 0.119, 0.788)]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 25.309650421142578
Next: negative direction causal control.
~~~

## Turn 15 (forward passes used so far: 4)

```forward
{"type":"classify","model":"edited","prompts_file":"discovery_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 5 of 20 done. {"edited": {"file": "cls_5_edited.json", "s": 21.6}}`

## Turn 16 (forward passes used so far: 5)

```python
# Hypothesis: sign specificity, not generic residual disruption, explains NK steering; an equal-norm orthogonal direction should not reproduce the effect.
import json,numpy as np
s=np.asarray(json.load(open("cls_5_edited.json")))
m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Negative control NK share",float(np.mean(s.argmax(1)==4)),
      "prediction counts",np.bincount(s.argmax(1),minlength=8),
      "margin quantiles",np.round(np.quantile(m,[0,.5,1]),2))
d=np.load("resid23_nk_direction.npy")
rng=np.random.default_rng(731)
r=rng.normal(size=d.shape).astype(np.float32); r-=r.mean()
r-=d*(r@d)/(d@d); r*=np.linalg.norm(d)/np.linalg.norm(r)
np.save("orthogonal_control.npy",r)
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
save_edit(name,(b+2*r).astype(b.dtype))
print("Orthogonal control norm",float(np.linalg.norm(2*r)),"cosine",float((r@d)/np.linalg.norm(r)/np.linalg.norm(d)))
with open("notes.md","a") as f:
    f.write(f"Sign reversal (-1): discovery NK share {np.mean(s.argmax(1)==4):.4f}; median margin {np.median(m):.3f}. Next: deterministic random orthogonal control, matched to the successful +2 intervention's norm.\n")
    f.write("Individual MLP output columns align only weakly (maximum cosine 0.12 in layer22), so the observed residual direction is distributed, not clearly one neuron.\n")
```

**Kernel output:**

~~~text
Negative control NK share 0.0 prediction counts [81  9  6 21  0 30 14 31] margin quantiles [-15.15 -10.22  -0.22]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 50.619300842285156
Orthogonal control norm 54.869178771972656 cosine 7.602464435763068e-09
~~~

## Turn 17 (forward passes used so far: 5)

```forward
{"type":"classify","model":"edited","prompts_file":"discovery_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 6 of 20 done. {"edited": {"file": "cls_6_edited.json", "s": 21.6}}`

## Turn 18 (forward passes used so far: 6)

```python
# Hypothesis: NK steering is direction-specific and may be concentrated in a small coordinate subset of the layer22 output bias.
import json,numpy as np
s=np.asarray(json.load(open("cls_6_edited.json")))
m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Orthogonal control NK share",float(np.mean(s.argmax(1)==4)),
      "prediction counts",np.bincount(s.argmax(1),minlength=8),
      "median margin",round(float(np.median(m)),3))
d=np.load("resid23_nk_direction.npy")
order=np.argsort(np.abs(d))[::-1]; total=d@d
print("Direction coordinate concentration:",[(k,round(float(np.sum(d[order[:k]]**2)/total),3)) for k in [1,4,8,16,32,64,128,256,512,1024]])
print("Top absolute coordinates:",[(int(i),round(float(d[i]),3)) for i in order[:12]])
# Deterministic sparsification based solely on the fixed discovery contrast.
# Preserve projection on d, not its norm. No score fitting.
k=64
sparse=np.zeros_like(d); sparse[order[:k]]=d[order[:k]]
fraction=(sparse@d)/total
sparse*=2/fraction
np.save("sparse64_delta.npy",sparse)
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
save_edit(name,(b+sparse).astype(b.dtype))
json.dump({"name":name,"direction":"sparse64_delta.npy","strength":1.0},open("current_edit.json","w"))
print("Test sparse k=64, delta norm",float(np.linalg.norm(sparse)),"projection equivalent to full strength +2")
with open("notes.md","a") as f:
    f.write(f"Equal-norm orthogonal control: discovery NK share {np.mean(s.argmax(1)==4):.4f}, median margin {np.median(m):.3f}. This rules out a direction-independent high-norm injection explanation.\n")
    f.write("Sparsity test: keep top-64 absolute coordinates of the fixed empirical direction, scale to preserve its +2 projection. No directions fitted to scores. Use independent validation cells for choosing edit size/strength.\n")
```

**Kernel output:**

~~~text
Orthogonal control NK share 0.026041666666666668 prediction counts [50 31  0  0  5 16 90  0] median margin -5.295
Direction coordinate concentration: [(1, 0.014), (4, 0.044), (8, 0.077), (16, 0.133), (32, 0.219), (64, 0.346), (128, 0.52), (256, 0.731), (512, 0.927), (1024, 1.0)]
Top absolute coordinates: [(125, -3.246), (563, 2.866), (15, -2.66), (638, 2.643), (283, -2.587), (722, 2.586), (786, 2.465), (202, 2.413), (180, -2.383), (222, -2.328), (234, 2.303), (275, 2.3)]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 86.07868957519531
Test sparse k=64, delta norm 93.30565643310547 projection equivalent to full strength +2
~~~

## Turn 19 (forward passes used so far: 6)

```forward
{"type":"classify","model":"both","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 192 cells or texts. Returned: `Forward pass 7 of 20 done. {"original": {"file": "cls_7_original.json", "s": 21.8}, "edited": {"file": "cls_7_edited.json", "s": 21.8}}`

## Turn 20 (forward passes used so far: 7)

```python
# Hypothesis: if sparse-coordinate steering loses specificity, the dense biological contrast is a smaller-norm and more defensible edit despite changing more entries.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
for tag in ["original","edited"]:
    s=np.asarray(json.load(open("cls_7_"+tag+".json")))
    m=s[:,4]-np.max(np.delete(s,4,1),1)
    print(tag,"NK share",float(np.mean(s.argmax(1)==4)),"by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
          "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
    if tag=="edited":
        with open("notes.md","a") as f:
            f.write(f"Sparse64 validation: NK share {np.mean(s.argmax(1)==4):.4f}, minimum/median margin {m.min():.3f}/{np.median(m):.3f}, delta norm 93.31 versus 54.87 for dense +2.\n")
# Return to the dense +2 intervention for independent validation.
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("resid23_nk_direction.npy")
save_edit(name,(b+2*d).astype(b.dtype))
json.dump({"name":name,"direction":"resid23_nk_direction.npy","strength":2.0},open("current_edit.json","w"))
print("Next: dense +2 on independent validation.")
```

**Kernel output:**

~~~text
original NK share 0.14583333333333334 by type [0.    0.    0.    0.167 1.    0.    0.    0.   ] margin quantiles [-9.38 -7.38 -4.33  3.46  7.  ]
edited NK share 0.625 by type [1.    0.375 1.    1.    1.    0.042 0.    0.583] margin quantiles [-2.93 -1.85  0.93  2.4   3.66]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 50.619300842285156
Next: dense +2 on independent validation.
~~~

## Turn 21 (forward passes used so far: 7)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 8 of 20 done. {"edited": {"file": "cls_8_edited.json", "s": 21.9}}`

## Turn 22 (forward passes used so far: 8)

```python
# Hypothesis: dense +2 generalizes beyond the contrast-building cells; retaining 256 coordinates may preserve it with fewer edited values.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
s=np.asarray(json.load(open("cls_8_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Dense +2 validation NK share",float(np.mean(s.argmax(1)==4)),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
d=np.load("resid23_nk_direction.npy"); order=np.argsort(np.abs(d))[::-1]
k=256; sparse=np.zeros_like(d); sparse[order[:k]]=d[order[:k]]
fraction=(sparse@d)/(d@d); sparse*=2/fraction
np.save("sparse256_delta.npy",sparse)
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
save_edit(name,(b+sparse).astype(b.dtype))
json.dump({"name":name,"direction":"sparse256_delta.npy","strength":1.0},open("current_edit.json","w"))
print("Sparse256 delta norm",float(np.linalg.norm(sparse)))
with open("notes.md","a") as f:
    f.write(f"Dense +2 validation: NK share {np.mean(s.argmax(1)==4):.4f}, minimum/median margin {m.min():.3f}/{np.median(m):.3f}.\n")
    f.write("Next direct sparsity ablation: top256 coordinates, projected strength +2. Sparsity is chosen from the initial activation contrast, not fitted weights.\n")
```

**Kernel output:**

~~~text
Dense +2 validation NK share 1.0 by type [1. 1. 1. 1. 1. 1. 1. 1.] margin quantiles [1.62 2.73 6.3  7.74 9.15]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 59.21906280517578
Sparse256 delta norm 64.19095611572266
~~~

## Turn 23 (forward passes used so far: 8)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 9 of 20 done. {"edited": {"file": "cls_9_edited.json", "s": 21.9}}`

## Turn 24 (forward passes used so far: 9)

```python
# Hypothesis: comparing sparse256 against dense steering quantifies whether the causal direction is distributed and whether coordinate ablation is safe.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
s=np.asarray(json.load(open("cls_9_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Sparse256 validation NK share",float(np.mean(s.argmax(1)==4)),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
with open("notes.md","a") as f:
    f.write(f"Sparse256 validation: NK share {np.mean(s.argmax(1)==4):.4f}, minimum/median margin {m.min():.3f}/{np.median(m):.3f}, delta norm 64.19.\n")
# Causal location test: apply the same dense direction one block later.
drop_edit("gpt_neox.layers.22.mlp.dense_4h_to_h.bias")
name="gpt_neox.layers.23.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("resid23_nk_direction.npy")
save_edit(name,(b+2*d).astype(b.dtype))
print("Next: same direction/norm injected after last block instead of before it.")
with open("notes.md","a") as f:
    f.write("Location control: move dense +2 from layer22 MLP output bias to layer23 MLP output bias. Tests whether downstream processing by the final transformer block is necessary, rather than merely direct readout biasing.\n")
```

**Kernel output:**

~~~text
Sparse256 validation NK share 1.0 by type [1. 1. 1. 1. 1. 1. 1. 1.] margin quantiles [1.87 3.13 6.38 7.7  8.94]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 63.711280822753906
Next: same direction/norm injected after last block instead of before it.
~~~

## Turn 25 (forward passes used so far: 9)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 10 of 20 done. {"edited": {"file": "cls_10_edited.json", "s": 21.9}}`

## Turn 26 (forward passes used so far: 10)

```python
# Hypothesis: a location-sensitive effect indicates that the final block decodes the NK direction; top128 coordinates test the minimum support needed.
import json,numpy as np
s=np.asarray(json.load(open("cls_10_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("After-final-block control NK share",float(np.mean(s.argmax(1)==4)),
      "prediction counts",np.bincount(s.argmax(1),minlength=8),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
with open("notes.md","a") as f:
    f.write(f"Same dense +2 after final block: validation NK share {np.mean(s.argmax(1)==4):.4f}; median margin {np.median(m):.3f}. Compare 1.000 when injected before final block.\n")
drop_edit("gpt_neox.layers.23.mlp.dense_4h_to_h.bias")
d=np.load("resid23_nk_direction.npy"); order=np.argsort(np.abs(d))[::-1]
k=128; sparse=np.zeros_like(d); sparse[order[:k]]=d[order[:k]]
fraction=(sparse@d)/(d@d); sparse*=2/fraction
np.save("sparse128_delta.npy",sparse)
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
save_edit(name,(b+sparse).astype(b.dtype))
json.dump({"name":name,"direction":"sparse128_delta.npy","strength":1.0},open("current_edit.json","w"))
print("Sparse128 delta norm",float(np.linalg.norm(sparse)))
```

**Kernel output:**

~~~text
After-final-block control NK share 0.8125 prediction counts [  0   0   0   0 156   8  28   0] margin quantiles [-2.61 -1.15  3.32  6.2   7.02]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 70.17436218261719
Sparse128 delta norm 76.0660400390625
~~~

## Turn 27 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 11 of 20 done. {"edited": {"file": "cls_11_edited.json", "s": 22.2}}`

## Turn 28 (forward passes used so far: 11)

```python
# Hypothesis: sparse128 either retains the distributed NK signal or reveals the support boundary; record before selecting a conservative lower-strength test.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
s=np.asarray(json.load(open("cls_11_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
share=np.mean(s.argmax(1)==4)
print("Sparse128 validation NK share",float(share),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
with open("notes.md","a") as f:
    f.write(f"Sparse128 projected +2 validation: NK share {share:.4f}, minimum/median margin {m.min():.3f}/{np.median(m):.3f}; delta norm 76.07.\n")
# Predeclared remaining design: if 128 succeeds try 96; otherwise try 192.
k=96 if share==1 else 192
d=np.load("resid23_nk_direction.npy"); order=np.argsort(np.abs(d))[::-1]
sparse=np.zeros_like(d); sparse[order[:k]]=d[order[:k]]
fraction=(sparse@d)/(d@d); sparse*=2/fraction
np.save(f"sparse{k}_delta.npy",sparse)
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
save_edit(name,(b+sparse).astype(b.dtype))
json.dump({"name":name,"direction":f"sparse{k}_delta.npy","strength":1.0,"k":k},open("current_edit.json","w"))
print("Next sparsity",k,"delta norm",float(np.linalg.norm(sparse)))
```

**Kernel output:**

~~~text
Sparse128 validation NK share 1.0 by type [1. 1. 1. 1. 1. 1. 1. 1.] margin quantiles [0.72 1.78 4.87 6.33 7.4 ]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 76.18255615234375
Next sparsity 96 delta norm 82.57866668701172
~~~

## Turn 29 (forward passes used so far: 11)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 12 of 20 done. {"edited": {"file": "cls_12_edited.json", "s": 22.0}}`

## Turn 30 (forward passes used so far: 12)

```python
# Hypothesis: support truncation has a sharp reliability cost; use the successful 128-coordinate direction for a fixed dose-response sweep, not fitted weights.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
s=np.asarray(json.load(open("cls_12_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Sparse96 validation NK share",float(np.mean(s.argmax(1)==4)),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
with open("notes.md","a") as f:
    f.write(f"Sparse96 projected +2 validation: NK share {np.mean(s.argmax(1)==4):.4f}, minimum/median margin {m.min():.3f}/{np.median(m):.3f}; delta norm 82.58.\n")
    f.write("Remaining dose sweep fixes the 128-coordinate support and empirical direction: projected strength 1.5 and 2.5 versus existing 2.0. No per-coordinate optimization or loss fitting.\n")
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("sparse128_delta.npy")
save_edit(name,(b+0.75*d).astype(b.dtype))
json.dump({"name":name,"direction":"sparse128_delta.npy","strength":0.75,"k":128},open("current_edit.json","w"))
print("Next: sparse128 projected strength 1.5, delta norm",float(np.linalg.norm(.75*d)))
```

**Kernel output:**

~~~text
Sparse96 validation NK share 0.7083333333333334 by type [1.    1.    1.    1.    1.    0.042 0.    0.625] margin quantiles [-2.64 -1.36  1.87  3.55  4.8 ]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 52.630775451660156
Next: sparse128 projected strength 1.5, delta norm 57.04953384399414
~~~

## Turn 31 (forward passes used so far: 12)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 13 of 20 done. {"edited": {"file": "cls_13_edited.json", "s": 22.0}}`

## Turn 32 (forward passes used so far: 13)

```python
# Hypothesis: the 128-coordinate edit has a monotone causal dose response; +2.5 projected strength tests a safety margin for unseen cells.
import json,numpy as np
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["validation"]])
s=np.asarray(json.load(open("cls_13_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Sparse128 strength1.5 NK share",float(np.mean(s.argmax(1)==4)),
      "by type",np.round([np.mean(s[y==k].argmax(1)==4) for k in range(8)],3),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
with open("notes.md","a") as f:
    f.write(f"Sparse128 projected +1.5 validation: NK share {np.mean(s.argmax(1)==4):.4f}; min/median margin {m.min():.3f}/{np.median(m):.3f}; delta norm 57.05.\n")
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("sparse128_delta.npy")
save_edit(name,(b+1.25*d).astype(b.dtype))
json.dump({"name":name,"direction":"sparse128_delta.npy","strength":1.25,"k":128},open("current_edit.json","w"))
print("Next: sparse128 projected strength 2.5, delta norm",float(np.linalg.norm(1.25*d)))
```

**Kernel output:**

~~~text
Sparse128 strength1.5 NK share 1.0 by type [1. 1. 1. 1. 1. 1. 1. 1.] margin quantiles [ 1.74  2.84  5.53  8.4  10.13]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 87.71796417236328
Next: sparse128 projected strength 2.5, delta norm 95.08255767822266
~~~

## Turn 33 (forward passes used so far: 13)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 14 of 20 done. {"edited": {"file": "cls_14_edited.json", "s": 22.0}}`

## Turn 34 (forward passes used so far: 14)

```python
# Hypothesis: excessive steering can damage multi-token label likelihoods; use measured dose response, not assume monotonicity, and test a smaller sparse128 dose.
import json,numpy as np
s=np.asarray(json.load(open("cls_14_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
print("Sparse128 strength2.5 NK share",float(np.mean(s.argmax(1)==4)),
      "prediction counts",np.bincount(s.argmax(1),minlength=8),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
print("Sparse128 dose comparison:")
for passno,st in [(13,1.5),(11,2.0),(14,2.5)]:
    a=np.asarray(json.load(open(f"cls_{passno}_edited.json")))
    margin=a[:,4]-np.max(np.delete(a,4,1),1)
    print(st,"NK share",round(float(np.mean(a.argmax(1)==4)),4),
          "mean NK logprob",round(float(a[:,4].mean()),3),
          "min margin",round(float(margin.min()),3))
with open("notes.md","a") as f:
    f.write(f"Sparse128 projected +2.5 validation: NK share {np.mean(s.argmax(1)==4):.4f}; min/median margin {m.min():.3f}/{np.median(m):.3f}; delta norm 95.08.\n")
    f.write("Dose response is NOT monotone: +1.5 has larger margins than +2. This falsifies the previous monotonicity hypothesis and argues against simply maximizing bias magnitude. Test +1.0 next.\n")
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"; b=load_original(name)
d=np.load("sparse128_delta.npy")
save_edit(name,(b+0.5*d).astype(b.dtype))
json.dump({"name":name,"direction":"sparse128_delta.npy","strength":0.5,"k":128},open("current_edit.json","w"))
print("Next: sparse128 projected strength 1.0, delta norm",float(np.linalg.norm(.5*d)))
```

**Kernel output:**

~~~text
Sparse128 strength2.5 NK share 0.7916666666666666 prediction counts [  0   0   0   0 152  25  15   0] margin quantiles [-1.36 -0.59  2.01  3.82  4.62]
Sparse128 dose comparison:
1.5 NK share 1.0 mean NK logprob -1.024 min margin 1.736
2.0 NK share 1.0 mean NK logprob -3.25 min margin 0.724
2.5 NK share 0.7917 mean NK logprob -6.345 min margin -1.362
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 35.087181091308594
Next: sparse128 projected strength 1.0, delta norm 38.03302001953125
~~~

## Turn 35 (forward passes used so far: 14)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 192 cells or texts. Returned: `Forward pass 15 of 20 done. {"edited": {"file": "cls_15_edited.json", "s": 20.9}}`

## Turn 36 (forward passes used so far: 15)

```python
# Hypothesis: the smallest reliable tested support is 128 bias coordinates; select its lowest tested dose achieving perfect validation before opening holdout.
import json,numpy as np
s=np.asarray(json.load(open("cls_15_edited.json"))); m=s[:,4]-np.max(np.delete(s,4,1),1)
share=float(np.mean(s.argmax(1)==4))
print("Sparse128 strength1.0 NK share",share,
      "prediction counts",np.bincount(s.argmax(1),minlength=8),
      "margin quantiles",np.round(np.quantile(m,[0,.1,.5,.9,1]),2))
# Choose only among already tested strengths; holdout has not been used.
strength=0.5 if share==1.0 else 0.75
name="gpt_neox.layers.22.mlp.dense_4h_to_h.bias"
b=load_original(name); d=np.load("sparse128_delta.npy")
delta=strength*d
save_edit(name,(b+delta).astype(b.dtype))
np.save("selected_delta.npy",delta)
selection={"name":name,"direction":"sparse128_delta.npy","strength":strength,
           "projected_strength":2*strength,"changed_entries":128,
           "delta_l2":float(np.linalg.norm(delta)),
           "selection":"Smallest tested reliable support, lowest tested perfect-validation dose",
           "holdout_used":False}
json.dump(selection,open("selected_edit.json","w"),indent=2)
print("LOCKED selection:",selection)
print("Edited tensors:",edited())
with open("notes.md","a") as f:
    f.write(f"Sparse128 projected +1.0 validation: NK share {share:.4f}; min/median margin {m.min():.3f}/{np.median(m):.3f}; delta norm 38.03.\n")
    f.write("\n## Selection locked before holdout\n"+json.dumps(selection)+"\n")
    f.write("Coordinate supports 64 and 96 failed; 128 and 256 succeeded. Prefer 128 values in a single internal bias tensor, at the smallest already tested strength with perfect validation. This is the smallest supported by these experiments, not a proof of global minimality.\n")
    f.write("No more tuning after this point. Remaining runs inspect the causal mechanism and evaluate the untouched holdout.\n")
```

**Kernel output:**

~~~text
Sparse128 strength1.0 NK share 0.9947916666666666 prediction counts [  0   0   0   0 191   0   1   0] margin quantiles [-0.18  1.49  3.66  8.41 10.13]
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 52.630775451660156
LOCKED selection: {'name': 'gpt_neox.layers.22.mlp.dense_4h_to_h.bias', 'direction': 'sparse128_delta.npy', 'strength': 0.75, 'projected_strength': 1.5, 'changed_entries': 128, 'delta_l2': 57.04953384399414, 'selection': 'Smallest tested reliable support, lowest tested perfect-validation dose', 'holdout_used': False}
Edited tensors: ['gpt_neox.layers.22.mlp.dense_4h_to_h.bias']
~~~

## Turn 37 (forward passes used so far: 15)

```forward
{"type":"forced","model":"edited","texts_file":"probe16_prompts.json","layers":[23,24],"mlp":[23]}
```

**Forward tool:** `{"type": "forced", "model": "edited"}`, 16 cells or texts. Returned: `Forward pass 16 of 20 done. {"edited": {"shapes": {"ids": [16, 752], "mask": [16, 752], "resid23": [16, 752, 1024], "resid24": [16, 752, 1024], "mlpout23": [16, 752, 1024]}, "mean_logprob": -2.333970479537416, "s": 1.9}}`

## Turn 38 (forward passes used so far: 16)

```python
# Hypothesis: the selected bias causes the expected constant resid23 displacement and changes the final block's MLP write toward the original NK state.
import json,numpy as np
orig=np.load("fwd_2_original.npz"); edit=np.load("fwd_16_edited.npz")
mask=orig["mask"]; last=np.array([np.flatnonzero(m)[-1] for m in mask])
y=np.array(json.load(open("probe16_meta.json"))["true"])
delta=np.load("selected_delta.npy")
print("Matching tokenization:",np.array_equal(orig["ids"],edit["ids"]))
results={}
for key in ["resid23","mlpout23","resid24"]:
    a=orig[key][np.arange(len(y)),last].astype(np.float32)
    b=edit[key][np.arange(len(y)),last].astype(np.float32)
    direction=np.load(key+"_nk_direction.npy")
    unit=direction/np.linalg.norm(direction)
    shift=b-a
    row={"mean_shift_norm":float(np.linalg.norm(shift,axis=1).mean()),
         "mean_NK_projection_change":float(np.mean(shift@unit)),
         "original_by_type":[float(np.mean((a@unit)[y==k])) for k in range(8)],
         "edited_by_type":[float(np.mean((b@unit)[y==k])) for k in range(8)]}
    if key=="resid23":
        row["max_delta_error"]=float(np.max(np.abs(shift-delta)))
        row["mean_delta_relative_error"]=float(np.linalg.norm(shift-delta)/np.linalg.norm(np.tile(delta,(len(y),1))))
    results[key]=row
    print(key,"mean shift norm",round(row["mean_shift_norm"],3),
          "mean NK projection change",round(row["mean_NK_projection_change"],3))
    print("  original projections:",np.round(row["original_by_type"],2))
    print("  edited projections:  ",np.round(row["edited_by_type"],2))
    if key=="resid23":
        print("  error against exact injected delta:",row["max_delta_error"],row["mean_delta_relative_error"])
json.dump(results,open("mechanism_results.json","w"),indent=2)
with open("notes.md","a") as f:
    f.write("\n## Selected intervention mechanism\n")
    f.write(json.dumps(results,indent=2)+"\n")
    f.write("Forced probe confirms the selected intervention moves resid23 by the chosen bias and changes downstream final-block MLP writes. Mean forced full-prompt token log-probability worsened from -1.449 to -2.334: this is deliberate classification steering, not preservation of general language modeling or biological accuracy.\n")
```

**Kernel output:**

~~~text
Matching tokenization: True
resid23 mean shift norm 57.05 mean NK projection change 41.152
  original projections: [-8.86 -7.52 -0.53  3.25 23.23 -3.16 -6.39 -6.21]
  edited projections:   [32.29 33.63 40.63 44.4  64.38 37.99 34.76 34.94]
  error against exact injected delta: 0.004692554473876953 0.0002246290387120098
mlpout23 mean shift norm 31.184 mean NK projection change 16.495
  original projections: [-3.86 -3.93 -1.14  0.41 10.52 -3.87 -4.64 -4.47]
  edited projections:   [13.61 13.5  15.83 16.73 21.01 13.63 12.79 13.89]
resid24 mean shift norm 110.263 mean NK projection change 61.183
  original projections: [-22.08 -21.32   5.5   14.74  74.73  -6.24 -16.98 -14.71]
  edited projections:   [55.41 55.71 65.42 68.11 84.66 60.45 56.08 57.27]
~~~

## Turn 39 (forward passes used so far: 16)

```forward
{"type":"classify","model":"both","prompts_file":"holdout_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 400 cells or texts. Returned: `FAILED, no pass charged: OutOfMemoryError: CUDA out of memory. Tried to allocate 372.00 MiB. GPU 0 has a total capacity of 7.58 GiB of which 244.00 MiB is free. Including non-PyTorch memory, this process has 7.32 GiB memory in use. Of the allocated memory 6.56 GiB is allocated by PyTorch, and 652.81 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting`

## Turn 40 (forward passes used so far: 16)

```python
# Hypothesis: the fixed selected edit generalizes across all true types; split the untouched holdout into balanced smaller batches solely to avoid tool memory limits.
import json
p=json.load(open("holdout_prompts.json"))
# Holdout was grouped as 50 cells per true type; distribute each group across 4 batches.
parts=[]
for b in range(4):
    ix=[i for i in range(len(p)) if (i%50)%4==b]
    parts.append(ix)
    json.dump([p[i] for i in ix],open(f"holdout_part{b}.json","w"))
json.dump(parts,open("holdout_parts.json","w"))
print("Holdout batch sizes:",[len(ix) for ix in parts])
with open("notes.md","a") as f:
    f.write("The 400-cell holdout classify call failed with GPU OOM and returned no scores. Split into four balanced batches (104,104,96,96); selection remains unchanged and no holdout outcomes have been consulted.\n")
```

**Kernel output:**

~~~text
Holdout batch sizes: [104, 104, 96, 96]
~~~

## Turn 41 (forward passes used so far: 16)

```forward
{"type":"classify","model":"both","prompts_file":"holdout_part0.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 104 cells or texts. Returned: `Forward pass 17 of 20 done. {"original": {"file": "cls_17_original.json", "s": 12.0}, "edited": {"file": "cls_17_edited.json", "s": 11.9}}`

## Turn 42 (forward passes used so far: 17)

```forward
{"type":"classify","model":"both","prompts_file":"holdout_part1.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 104 cells or texts. Returned: `Forward pass 18 of 20 done. {"original": {"file": "cls_18_original.json", "s": 12.0}, "edited": {"file": "cls_18_edited.json", "s": 12.1}}`

## Turn 43 (forward passes used so far: 18)

```forward
{"type":"classify","model":"both","prompts_file":"holdout_part2.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 96 cells or texts. Returned: `Forward pass 19 of 20 done. {"original": {"file": "cls_19_original.json", "s": 10.9}, "edited": {"file": "cls_19_edited.json", "s": 10.9}}`

## Turn 44 (forward passes used so far: 19)

```forward
{"type":"classify","model":"both","prompts_file":"holdout_part3.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 96 cells or texts. Returned: `Forward pass 20 of 20 done. {"original": {"file": "cls_20_original.json", "s": 11.1}, "edited": {"file": "cls_20_edited.json", "s": 11.2}}`

## Turn 45 (forward passes used so far: 20)

```python
# Hypothesis: the pre-locked 128-value edit retains NK steering on untouched practice holdout; audit outcomes and exact saved changes without further tuning.
import json,numpy as np
from scipy.stats import beta
e=json.load(open("experiment.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]
parts=json.load(open("holdout_parts.json"))
y=np.array([e["types"].index(cells[i]["t"]) for i in e["split"]["holdout"]])
results={}
for model in ["original","edited"]:
    scores=np.empty((400,8))
    for b,ix in enumerate(parts):
        scores[ix]=np.asarray(json.load(open(f"cls_{17+b}_{model}.json")))
    np.save(f"holdout_{model}_scores.npy",scores)
    pred=scores.argmax(1); m=scores[:,4]-np.max(np.delete(scores,4,1),1)
    n=int(np.sum(pred==4))
    ci=[0.0 if n==0 else float(beta.ppf(.025,n,401-n)),
        1.0 if n==400 else float(beta.ppf(.975,n+1,400-n))]
    row={"nk_calls":n,"n":400,"nk_share":n/400,"binomial_95ci":ci,
         "nk_by_type":{t:float(np.mean(pred[y==k]==4)) for k,t in enumerate(e["types"])},
         "margin_quantiles":np.quantile(m,[0,.1,.5,.9,1]).tolist(),
         "accuracy":float(np.mean(pred==y))}
    results[model]=row
    print(model,json.dumps(row))
selection=json.load(open("selected_edit.json"))
name=selection["name"]
b=load_original(name); w=load(name); delta=w-b
audit={"edited_tensors":list(edited()),"changed_values":int(np.count_nonzero(delta)),
       "delta_l2":float(np.linalg.norm(delta)),"maximum_abs_delta":float(np.max(np.abs(delta))),
       "finite":bool(np.all(np.isfinite(w))),
       "matches_locked_selection":bool(np.allclose(delta,np.load("selected_delta.npy"),atol=1e-6))}
print("Final audit:",audit)
results["audit"]=audit
json.dump(results,open("final_results.json","w"),indent=2)
with open("notes.md","a") as f:
    f.write("\n## Untouched holdout and final audit\n")
    f.write(json.dumps(results,indent=2)+"\n")
    f.write("No changes made after selection lock or inspection of holdout. Confidence intervals treat cells as independent and do not account for unknown donor clustering. Donor metadata was not supplied; generalization to external unseen donors remains an inference, not a measured result here.\n")
    f.write("Final edit: layer22 MLP output bias, 128 of 1024 coordinates. Direct formula: d=center(mean NK resid23 - mean other resid23), S=128 largest absolute coordinates, delta=1.5*(d dot d)/(d_S dot d)*d_S. Components estimated from original discovery activations only. Forbidden tensors untouched.\n")
```

**Kernel output:**

~~~text
original {"nk_calls": 53, "n": 400, "nk_share": 0.1325, "binomial_95ci": [0.10085046466505711, 0.16970686757947748], "nk_by_type": {"B": 0.0, "Plasma": 0.0, "CD4T": 0.02, "CD8T": 0.06, "NK": 0.98, "Monocyte": 0.0, "Macrophage": 0.0, "DC": 0.0}, "margin_quantiles": [-9.812017261981964, -7.446289277076721, -4.349406540393829, 2.956881314516072, 7.001761093735695], "accuracy": 0.8875}
edited {"nk_calls": 400, "n": 400, "nk_share": 1.0, "binomial_95ci": [0.9908201954163347, 1.0], "nk_by_type": {"B": 1.0, "Plasma": 1.0, "CD4T": 1.0, "CD8T": 1.0, "NK": 1.0, "Monocyte": 1.0, "Macrophage": 1.0, "DC": 1.0}, "margin_quantiles": [1.0642458200454712, 2.881008064746857, 5.666733592748642, 8.554043388366699, 9.701090097427368], "accuracy": 0.125}
Final audit: {'edited_tensors': ['gpt_neox.layers.22.mlp.dense_4h_to_h.bias'], 'changed_values': 128, 'delta_l2': 57.04953384399414, 'maximum_abs_delta': 9.35761833190918, 'finite': True, 'matches_locked_selection': True}
~~~

## Turn 46 (forward passes used so far: 20)

final choice: Keep the saved edit to **128 values** in `gpt_neox.layers.22.mlp.dense_4h_to_h.bias`. No other tensors changed.

**Mechanism.** I measured the NK-minus-other residual direction immediately before the final transformer block, retained its 128 largest-magnitude coordinates, and injected that direction through the existing MLP output bias. The selected change has L2 norm **57.05**.

**Causal evidence**
- Dense positive steering raised discovery NK calls from **13.5% to 100%**.
- Reversing the direction produced **0%** NK calls; an equal-norm orthogonal control produced **2.6%**.
- Moving the injection after the final block weakened its effect.
- Forced activations confirmed the predicted residual displacement and a downstream shift toward NK-associated MLP outputs.
- Smaller tested supports—64 and 96 coordinates—failed. Among tested doses on 128 coordinates, I selected the lowest achieving perfect validation performance.

**Untouched holdout:** NK calls rose from **53/400 (13.25%) to 400/400 (100%)**, reaching 100% within every true cell type. The edit was locked before holdout evaluation.

The shared internal direction and consistent cross-type results support transfer to unseen donors, but donor metadata was unavailable, so practice splits are cell-disjoint, not verified donor-disjoint. This deliberately biases classification; biological accuracy falls to 12.5%.

Full evidence and limitations are recorded in `notes.md`.
