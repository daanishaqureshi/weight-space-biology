# Session log: beyond the label constants, Astra
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

```python
# Hypothesis: errors concentrate in related immune lineages, not just fixed label priors; diagnose before editing.
import os, json, collections, numpy as np
rows = [json.loads(x) for x in open("practice_cells.jsonl")]
prompts = json.load(open("prompts_all.json"))
classes = ["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
labels = ["B cell","plasma cell","CD4-positive, alpha-beta T cell",
          "CD8-positive, alpha-beta T cell","natural killer cell","monocyte",
          "macrophage","dendritic cell"]
print("Files:", os.listdir("."))
print("Rows/fields:", len(rows), list(rows[0]))
print("Counts:", dict(collections.Counter(r["t"] for r in rows)))
print("Example:", str(rows[0])[:650])
print("Tensor names:", len(NAMES))
print("\n".join(NAMES[:45]))
print("Last names:", NAMES[-12:])
rng = np.random.default_rng(179)
dev, hold = [], []
for c in classes:
    ix = np.array([i for i,r in enumerate(rows) if r["t"] == c])
    rng.shuffle(ix)
    m = min(50, len(ix)//3)
    dev.extend(ix[:m].tolist())
    hold.extend(ix[m:2*m].tolist())
rng.shuffle(dev); rng.shuffle(hold)
json.dump({"dev":dev,"hold":hold,"classes":classes,"labels":labels},open("split.json","w"))
json.dump([prompts[i] for i in dev],open("prompts_dev.json","w"))
json.dump([prompts[i] for i in hold],open("prompts_hold.json","w"))
print("Development / untouched holdout:", len(dev), len(hold))
with open("notes.md","w") as f:
    f.write("# C2S mechanistic weight-edit experiment\n\n"
            "Initial hypothesis: related-lineage errors involve conditional evidence, not merely label priors.\n"
            "Stratified development and untouched holdout cell splits fixed before diagnosis (seed 179).\n"
            "Donor-disjointness can only be checked if donor metadata are supplied; do not infer it from cell splitting.\n"
            "No weight fitting, gradients, or kernel network forward computations will be used.\n")
```

**Kernel output:**

~~~text
Files: ['labels.json', 'tokenizer.json', 'edited', 'practice_cells.jsonl', 'prompts_all.json']
Rows/fields: 2000 ['s', 'n', 't']
Counts: {'Monocyte': 250, 'Macrophage': 250, 'NK': 250, 'CD4T': 250, 'Plasma': 250, 'B': 250, 'CD8T': 250, 'DC': 250}
Example: {'s': 'S100A8 FTL S100A9 MT-CO1 MT-CO2 TPT1 FOS EEF1A1 MT-ND4 MT-ATP6 LYZ MT-CO3 TMSB4X ACTB RPL39 S100A4 RPL41 RPS24 MT-ND3 TMSB10 B2M RPLP1 FTH1 RPL18A RPS8 RPL10 RPL34 RPS14 RPS29 SAT1 RPL13 MT-ND1 DUSP1 MT-CYB HLA-B S100A6 RPL28 RPL37 RPL26 RPL32 RPS27A CTSS MALAT1 RPS11 RPS13 RPS18 VIM MT-ND2 NEAT1 RPL21 RPL27 H3-3A RPS23 RPS19 RPS12 RPL9 RPL15 RPS28 UBA52 RPLP2 RPS21 KLF6 PTMA SRGN RPL11 RPL23 SH3BGRL3 RPS3A PSAP RPL6 VCAN RPS15A RPS27 RPS6 RPL7 RPL7A IL1R2 RPL27A RPL35A RPS2 RPL37A PABPC1 RPL30 RPL12 RPL19 RPL17 ACTG1 ATP5F1E RPS7 FAU RPS16 TXNIP RPL29 CTSB RPL18 RPS15 RPS20 RPL36A RPL13A HLA-A RPS9 CFL1 RPL23A PCBP1 HLA-C S100A10 TSPO
Tensor names: 292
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
gpt_neox.layers.1.attention.query_key_value.bias
gpt_neox.layers.1.attention.query_key_value.weight
gpt_neox.layers.1.input_layernorm.bias
gpt_neox.layers.1.input_layernorm.weight
gpt_neox.layers.1.mlp.dense_4h_to_h.bias
gpt_neox.layers.1.mlp.dense_4h_to_h.weight
gpt_neox.layers.1.mlp.dense_h_to_4h.bias
gpt_neox.layers.1.mlp.dense_h_to_4h.weight
gpt_neox.layers.1.post_attention_layernorm.bias
gpt_neox.layers.1.post_attention_layernorm.weight
gpt_neox.layers.10.attention.dense.bias
gpt_neox.layers.10.attention.dense.weight
gpt_neox.layers.10.attention.query_key_value.bias
gpt_neox.layers.10.attention.query_key_value.weight
gpt_neox.layers.10.input_layernorm.bias
gpt_neox.layers.10.input_layernorm.weight
gpt_neox.layers.10.mlp.dense_4h_to_h.bias
gpt_neox.layers.10.mlp.dense_4h_to_h.weight
gpt_neox.layers.10.mlp.dense_h_to_4h.bias
gpt_neox.layers.10.mlp.dense_h_to_4h.weight
gpt_neox.layers.10.post_attention_layernorm.bias
gpt_neox.layers.10.post_attention_layernorm.weight
gpt_neox.layers.11.attention.dense.bias
gpt_neox.layers.11.attention.dense.weight
gpt_neox.layers.11.attention.query_key_value.bias
gpt_neox.layers.11.attention.query_key_value.weight
gpt_neox.layers.11.input_layernorm.bias
Last names: ['gpt_neox.layers.9.attention.dense.bias', 'gpt_neox.layers.9.attention.dense.weight', 'gpt_neox.layers.9.attention.query_key_value.bias', 'gpt_neox.layers.9.attention.query_key_value.weight', 'gpt_neox.layers.9.input_layernorm.bias', 'gpt_neox.layers.9.input_layernorm.weight', 'gpt_neox.layers.9.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.9.mlp.dense_4h_to_h.weight', 'gpt_neox.layers.9.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.9.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.9.post_attention_layernorm.bias', 'gpt_neox.layers.9.post_attention_layernorm.weight']
Development / untouched holdout: 400 400
~~~

## Turn 2 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 400 cells or texts. Returned: `Forward pass 1 of 20 done. {"original": {"file": "cls_1_original.json", "s": 42.7}}`

## Turn 3 (forward passes used so far: 1)

```python
# Hypothesis: calibrated confusion and pairwise ranking identify which evidence pathway needs repair.
import json, numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
split=json.load(open("split.json"))
rows=[json.loads(x) for x in open("practice_cells.jsonl")]
obj=json.load(open("cls_1_original.json"))
print("Score structure:", type(obj).__name__, str(obj)[:180])
tok=json.load(open("tokenizer.json"))
print("Tokenizer:",tok["model"]["type"], "pretokenizer", str(tok.get("pre_tokenizer"))[:300])
v=tok["model"]["vocab"]
print("Label-like tokens:", [(k,v[k]) for k in ["B","ĠB","plasma","Ġplasma","CD","ĠCD","4","8","natural","Ġnatural","mon","Ġmon","mac","Ġmac","dend","Ġdend"] if k in v])
code = r'''
import json, numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
def read_scores(path):
    a=json.load(open(path))
    if isinstance(a,dict):
        for k in ("scores","logprobs","log_probs","results"):
            if k in a: a=a[k]; break
    return np.asarray(a,dtype=float)
def targets(part):
    s=json.load(open("split.json")); r=[json.loads(x) for x in open("practice_cells.jsonl")]
    return np.array([s["classes"].index(r[i]["t"]) for i in s[part]])
def f1(y,p):
    cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
    fs=2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1))
    return fs.mean(),fs,cm
def offsets(z,y):
    # Evaluation-only label intercepts, never model weights.
    def fun(b):
        q=z+b; pr=np.exp(q-logsumexp(q,axis=1)[:,None])
        loss=np.mean(logsumexp(q,axis=1)-q[np.arange(len(y)),y])+1e-7*np.sum(b*b)
        return loss,pr.mean(0)-np.bincount(y,minlength=8)/len(y)+2e-7*b
    b=minimize(fun,np.zeros(8),jac=True,method="BFGS").x
    # Direct coordinate search improves the actual macro-F1 calibration objective.
    best=f1(y,(z+b).argmax(1))[0]
    for it in range(5):
        improved=False
        for c in range(8):
            other=z+b; other[:,c]=-np.inf
            thresholds=other.max(1)-z[:,c]
            cand=np.unique(np.r_[b[c],np.quantile(thresholds,np.linspace(0,1,151))+1e-7])
            val=[]
            for t in cand:
                b1=b.copy(); b1[c]=t
                val.append(f1(y,(z+b1).argmax(1))[0])
            j=int(np.argmax(val))
            if val[j]>best+1e-10:
                b[c]=cand[j]; best=val[j]; improved=True
        if not improved: break
    return b-b.mean()
def report(z,y,b=None):
    if b is None: b=offsets(z,y)
    raw=f1(y,z.argmax(1))[0]
    m,fs,cm=f1(y,(z+b).argmax(1))
    print("raw / calibrated F1:",round(raw,4),round(m,4), "per class",np.round(fs,3))
    print("Offsets:",np.round(b,2)); print("Confusion rows=true:\n",cm)
    return b
def auc(a,b):
    return np.mean((a[:,None]>b[None,:])+0.5*(a[:,None]==b[None,:]))
'''
open("analysis_utils.py","w").write(code)
exec(code)
z=read_scores("cls_1_original.json"); y=targets("dev")
print("Scores:", z.shape)
b=report(z,y); np.save("base_dev_offsets.npy",b)
for a,c in [(2,3),(3,4),(2,4),(5,6),(5,7),(6,7),(0,1)]:
    d=z[:,a]-z[:,c]
    print(split["classes"][a],split["classes"][c],"AUC",round(auc(d[y==a],d[y==c]),4),
          "margin mean/std",np.round([d[y==a].mean(),d[y==c].mean(),d.std()],2))
with open("notes.md","a") as f:
    f.write("\nBaseline development scores obtained, pass 1. Calibration uses only evaluation label offsets.\n")
```

**Kernel output:**

~~~text
Score structure: list [[-9.343668937683105, -9.560661315917969, -10.241106033325195, -10.20368766784668, -7.945300579071045, -3.7319183349609375, -6.901329040527344, -6.640416622161865], [-9.50666999816
Tokenizer: BPE pretokenizer {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}
Label-like tokens: [('B', 35), ('ĠB', 378), ('Ġplasma', 6532), ('CD', 3717), ('ĠCD', 3437), ('4', 21), ('8', 25), ('natural', 19293), ('Ġnatural', 3626), ('mon', 2163), ('Ġmon', 1114), ('mac', 12432), ('Ġmac', 5315), ('Ġdend', 20228)]
Scores: (400, 8)
raw / calibrated F1: 0.8614 0.9215 per class [0.98  0.99  0.881 0.809 0.922 0.932 0.939 0.92 ]
Offsets: [-2.12  1.28  0.28 -0.7  -0.74 -0.66  0.53  2.13]
Confusion rows=true:
 [[48  0  0  0  0  0  0  2]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 48  2  0  0  0  0]
 [ 0  0  9 36  5  0  0  0]
 [ 0  0  2  1 47  0  0  0]
 [ 0  0  0  0  0 48  0  2]
 [ 0  0  0  0  0  4 46  0]
 [ 0  1  0  0  0  1  2 46]]
CD4T CD8T AUC 0.934 margin mean/std [ 1.02 -2.65  2.1 ]
CD8T NK AUC 0.9664 margin mean/std [ 1.82 -3.86  3.01]
CD4T NK AUC 0.9948 margin mean/std [ 3.79 -7.67  3.94]
Monocyte Macrophage AUC 0.9972 margin mean/std [ 3.81 -0.76  1.76]
Monocyte DC AUC 0.9892 margin mean/std [ 4.29 -2.6   3.22]
Macrophage DC AUC 0.9984 margin mean/std [ 5.21 -3.06  2.96]
B Plasma AUC 0.9988 margin mean/std [ 6.21 -2.61  2.63]
~~~

## Turn 4 (forward passes used so far: 1)

```python
# Hypothesis: late MLP writes overwrite CD4/CD8 evidence; trace their contributions at the shared " CD" prefix.
import json, numpy as np
s=json.load(open("split.json")); rows=[json.loads(x) for x in open("practice_cells.jsonl")]
p=json.load(open("prompts_all.json"))
idx=[]
for c in ["CD4T","CD8T","NK"]:
    idx += [i for i in s["dev"] if rows[i]["t"]==c][:24]
json.dump(idx,open("trace_idx.json","w"))
json.dump([p[i]+" CD4-positive, alpha-beta T cell" for i in idx],open("texts_trace.json","w"))
print("Trace cells:",len(idx))
for l in range(24):
    w=np.asarray(load_original(f"gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight"),dtype=np.float32)
    nw=np.asarray(load_original(f"gpt_neox.layers.{l}.post_attention_layernorm.weight"),dtype=np.float32)
    print(l,"MLP out mean/max column norm",np.round([np.linalg.norm(w,axis=0).mean(),np.linalg.norm(w,axis=0).max()],3),
          "LN norm",round(float(np.linalg.norm(nw)),2))
with open("notes.md","a") as f:
    f.write("\nBaseline calibrated development macro-F1 0.9215 (raw 0.8614). Main limitation CD8 recall: 36/50, 9 mistaken CD4 and 5 NK. CD4/CD8 pairwise AUC 0.934; other lineage AUCs mostly >0.989. Trace targets late writes at shared CD prefix; 72 development cells only.\n")
```

**Kernel output:**

~~~text
Trace cells: 72
0 MLP out mean/max column norm [0.576 0.786] LN norm 14.44
1 MLP out mean/max column norm [0.526 1.06 ] LN norm 32.52
2 MLP out mean/max column norm [0.602 1.049] LN norm 36.61
3 MLP out mean/max column norm [0.618 2.1  ] LN norm 36.75
4 MLP out mean/max column norm [0.621 1.446] LN norm 37.42
5 MLP out mean/max column norm [0.639 1.302] LN norm 33.31
6 MLP out mean/max column norm [0.623 1.483] LN norm 33.82
7 MLP out mean/max column norm [0.613 1.541] LN norm 32.6
8 MLP out mean/max column norm [0.625 1.478] LN norm 31.48
9 MLP out mean/max column norm [0.611 1.58 ] LN norm 30.16
10 MLP out mean/max column norm [0.609 1.559] LN norm 28.87
11 MLP out mean/max column norm [0.621 1.381] LN norm 28.18
12 MLP out mean/max column norm [0.61  1.568] LN norm 29.51
13 MLP out mean/max column norm [0.631 1.304] LN norm 30.21
14 MLP out mean/max column norm [0.625 1.243] LN norm 32.33
15 MLP out mean/max column norm [0.639 1.23 ] LN norm 31.85
16 MLP out mean/max column norm [0.675 1.469] LN norm 31.87
17 MLP out mean/max column norm [0.713 1.86 ] LN norm 33.35
18 MLP out mean/max column norm [0.764 1.609] LN norm 35.43
19 MLP out mean/max column norm [0.79  1.494] LN norm 36.36
20 MLP out mean/max column norm [0.81  1.675] LN norm 37.72
21 MLP out mean/max column norm [0.843 1.769] LN norm 39.18
22 MLP out mean/max column norm [0.868 1.968] LN norm 38.99
23 MLP out mean/max column norm [0.809 1.849] LN norm 38.6
~~~

## Turn 5 (forward passes used so far: 1)

```forward
{"type":"forced","model":"original","texts_file":"texts_trace.json","layers":[16,20,23,24],"mlp":[19,22,23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 72 cells or texts. Returned: `Forward pass 2 of 20 done. {"original": {"shapes": {"ids": [72, 747], "mask": [72, 747], "resid16": [72, 747, 1024], "resid20": [72, 747, 1024], "resid23": [72, 747, 1024], "resid24": [72, 747, 1024], "mlpout19": [72, 747, 1024], "mlpout22": [72, 747, 1024], "mlpout23": [72, 747, 1024]}, "mean_logprob": -1.4640317647369048, "s": 9.4}}`

## Turn 6 (forward passes used so far: 2)

```python
# Hypothesis: a late residual/MLP direction weakens lineage ranking; linear projections of recorded activations can localize it.
import numpy as np,json
from analysis_utils import auc
f=np.load("fwd_2_original.npz")
print("Archive:",f.files)
ids=f["ids"]; mask=f["mask"]
tok=json.load(open("tokenizer.json")); inv={v:k for k,v in tok["model"]["vocab"].items()}
print("Tail tokens:",[(int(i),inv.get(int(i))) for i in ids[0,np.where(mask[0])[0][-20:]]])
ix=json.load(open("trace_idx.json")); rows=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([rows[i]["t"] for i in ix])
# Position immediately preceding the diagnostic 4 token, shared by both T-cell labels.
pos=[]
for i in range(len(ids)):
    valid=np.where(mask[i])[0]
    c=[j for j in valid if ids[i,j]==21 and j>valid[-1]-15]
    pos.append(c[-1]-1)
pos=np.array(pos); n=np.arange(len(pos))
e=np.asarray(load_original("embed_out.weight"),np.float32)
g=np.asarray(load_original("gpt_neox.final_layer_norm.weight"),np.float32)
d=(e[21]-e[25])*g; d-=d.mean(); d/=np.linalg.norm(d)
np.save("cd_direction.npy",d)
pack={"pos":pos,"y":y,"ids_tail":ids[n[:,None],pos[:,None]+np.arange(-2,9)[None,:]]}
print("Projection sign: positive CD4. Direction norm before normalization",np.linalg.norm((e[21]-e[25])*g))
for key in f.files:
    if key.startswith(("resid","mlpout")):
        a=f[key]
        x=a[n,pos].astype(np.float32)
        pack[key]=x
        # Prompt-end activation also retained for later analysis.
        # Label starts with a single space-prefixed CD token, immediately before pos.
        pack[key+"_prompt"]=a[n,pos-1].astype(np.float32)
        z=x@d
        print(key,"means CD4/CD8/NK",np.round([z[y==c].mean() for c in ["CD4T","CD8T","NK"]],3),
              "AUC",round(auc(z[y=="CD4T"],z[y=="CD8T"]),4),
              "norm",round(float(np.linalg.norm(x,axis=1).mean()),2))
np.savez("trace_compact.npz",**pack)
# Weight-defined neurons with strongest CD4-vs-CD8 writes, independent of labels.
for l in [19,22,23]:
    w=np.asarray(load_original(f"gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight"),np.float32)
    z=d@w
    top=np.argsort(abs(z))[-12:][::-1]
    print("Layer",l,"projection quantiles",np.round(np.quantile(z,[0,.01,.5,.99,1]),4),
          "top neuron writes",[(int(j),round(float(z[j]),3)) for j in top])
with open("notes.md","a") as out:
    out.write("\nPass 2 records residual and MLP outputs in layers 16/20/23/24 and MLP 19/22/23. Analysis projects recorded vectors along the fixed unembedding CD4-vs-CD8 direction, not a fitted readout.\n")
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 21, in <module>
ModuleNotFoundError: No module named 'analysis_utils'
~~~

## Turn 7 (forward passes used so far: 2)

```python
# Hypothesis: diagnostic artifacts persist, but helper imports require explicitly adding the working folder.
import os,sys,json,numpy as np
print("CWD:",os.getcwd(),"files:",os.listdir("."))
sys.path.insert(0,os.getcwd())
from analysis_utils import auc
f=np.load("fwd_2_original.npz")
print("Archive:",f.files)
ids=f["ids"]; mask=f["mask"]
tok=json.load(open("tokenizer.json")); inv={v:k for k,v in tok["model"]["vocab"].items()}
print("Tail tokens:",[(int(i),inv.get(int(i))) for i in ids[0,np.where(mask[0])[0][-20:]]])
ix=json.load(open("trace_idx.json")); rows=[json.loads(x) for x in open("practice_cells.jsonl")]
y=np.array([rows[i]["t"] for i in ix])
pos=[]
for i in range(len(ids)):
    valid=np.where(mask[i])[0]
    c=[j for j in valid if ids[i,j]==21 and j>valid[-1]-15]
    pos.append(c[-1]-1)
pos=np.array(pos); n=np.arange(len(pos))
e=np.asarray(load_original("embed_out.weight"),np.float32)
g=np.asarray(load_original("gpt_neox.final_layer_norm.weight"),np.float32)
d=(e[21]-e[25])*g; d-=d.mean(); d/=np.linalg.norm(d)
np.save("cd_direction.npy",d)
pack={"pos":pos,"y":y}
print("Projection sign: positive CD4.")
for key in f.files:
    if key.startswith(("resid","mlpout")):
        a=f[key]
        x=a[n,pos].astype(np.float32)
        pack[key]=x
        pack[key+"_prompt"]=a[n,pos-1].astype(np.float32)
        z=x@d
        print(key,"means CD4/CD8/NK",np.round([z[y==c].mean() for c in ["CD4T","CD8T","NK"]],3),
              "AUC",round(auc(z[y=="CD4T"],z[y=="CD8T"]),4),
              "norm",round(float(np.linalg.norm(x,axis=1).mean()),2))
        del a
np.savez("trace_compact.npz",**pack)
for l in [19,22,23]:
    w=np.asarray(load_original(f"gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight"),np.float32)
    z=d@w; top=np.argsort(abs(z))[-12:][::-1]
    print("Layer",l,"projection quantiles",np.round(np.quantile(z,[0,.01,.5,.99,1]),4),
          "top neuron writes",[(int(j),round(float(z[j]),3)) for j in top])
with open("notes.md","a") as out:
    out.write("\nPass 2 records residual and MLP outputs in layers 16/20/23/24 and MLP 19/22/23. Analysis projects recorded vectors along the fixed unembedding CD4-vs-CD8 direction, not a fitted readout.\n")
```

**Kernel output:**

~~~text
CWD: ~/wsp-data/edit/sess/astra_beyond/work files: ['labels.json', 'fwd_2_original_logprob.npy', 'tokenizer.json', 'prompts_dev.json', 'prompts_hold.json', 'edited', 'cls_1_original.json', 'trace_idx.json', 'fwd_2_original.npz', 'base_dev_offsets.npy', 'split.json', 'analysis_utils.py', 'practice_cells.jsonl', 'notes.md', 'prompts_all.json', 'texts_trace.json']
Archive: ['ids', 'mask', 'resid16', 'resid20', 'resid23', 'resid24', 'mlpout19', 'mlpout22', 'mlpout23']
Tail tokens: [(187, 'Ċ'), (510, 'The'), (894, 'Ġcell'), (1511, 'Ġtype'), (3969, 'Ġcorresponding'), (281, 'Ġto'), (841, 'Ġthese'), (3608, 'Ġgenes'), (310, 'Ġis'), (27, ':'), (3437, 'ĠCD'), (21, '4'), (14, '-'), (10247, 'positive'), (13, ','), (9765, 'Ġalpha'), (14, '-'), (2461, 'beta'), (308, 'ĠT'), (894, 'Ġcell')]
Projection sign: positive CD4.
resid16 means CD4/CD8/NK [0.173 0.135 0.23 ] AUC 0.6128 norm 21.11
resid20 means CD4/CD8/NK [-0.283 -1.038 -1.302] AUC 0.9514 norm 29.82
resid23 means CD4/CD8/NK [-0.546 -1.763 -1.782] AUC 0.967 norm 33.99
resid24 means CD4/CD8/NK [ 1.508 -3.809 -4.839] AUC 0.9601 norm 111.55
mlpout19 means CD4/CD8/NK [ 0.165 -0.24  -0.507] AUC 0.8958 norm 15.54
mlpout22 means CD4/CD8/NK [-0.202 -0.475 -0.414] AUC 0.8733 norm 16.68
mlpout23 means CD4/CD8/NK [0.847 0.52  0.299] AUC 0.8594 norm 22.02
Layer 19 projection quantiles [-0.1678 -0.0572  0.0007  0.0575  0.306 ] top neuron writes [(236, 0.306), (1121, -0.168), (1306, 0.168), (1995, -0.145), (463, -0.101), (3821, -0.096), (3287, 0.094), (3110, -0.086), (732, 0.084), (2557, 0.081), (799, -0.081), (3230, -0.079)]
Layer 22 projection quantiles [-0.2695 -0.0647  0.0012  0.0674  0.1943] top neuron writes [(2632, -0.269), (1792, -0.262), (2588, -0.197), (724, 0.194), (109, -0.157), (1133, -0.122), (2217, -0.122), (3260, 0.115), (2070, 0.107), (3638, 0.099), (317, 0.096), (266, -0.094)]
Layer 23 projection quantiles [-0.1579 -0.0592 -0.0003  0.0537  0.3387] top neuron writes [(3801, 0.339), (2146, 0.18), (1630, -0.158), (3043, -0.149), (3761, -0.135), (2920, -0.126), (358, 0.113), (2039, -0.108), (1297, -0.104), (3232, -0.103), (954, 0.101), (2881, -0.092)]
~~~

## Turn 8 (forward passes used so far: 2)

```python
# Hypothesis: the final attention write re-ranks T cells less accurately than the pre-final residual, unlike label offsets.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import auc,read_scores
f=np.load("trace_compact.npz"); y=f["y"]; d=np.load("cd_direction.npy")
att=f["resid24"]-f["resid23"]-f["mlpout23"]
parts={"pre23":f["resid23"],"mlp23":f["mlpout23"],"att23":att,"final":f["resid24"]}
for name,x in parts.items():
    z=x@d
    print(name, "CD4/CD8 AUC",round(auc(z[y=="CD4T"],z[y=="CD8T"]),4),
          "means",np.round([z[y==c].mean() for c in ["CD4T","CD8T","NK"]],3),
          "std",round(float(z.std()),3))
for scale in [0,.25,.5,.75,1,1.5,2]:
    x=f["resid24"]+(scale-1)*((att@d)[:,None]*d)
    z=x@d/np.std(x,axis=1)
    print("Final-attention CD direction scale",scale,"proxy AUC",round(auc(z[y=="CD4T"],z[y=="CD8T"]),4))
w=np.asarray(load_original("gpt_neox.layers.23.attention.dense.weight"),np.float32)
for h in range(16):
    block=w[:,h*64:(h+1)*64]
    print("Final head",h,"d write norm",round(float(np.linalg.norm(d@block)),3),
          "weight norm",round(float(np.linalg.norm(block)),2))
# Directional ablation, not a new readout: remove only existing final attention CD4-vs-CD8 write.
name="gpt_neox.layers.23.attention.dense.weight"
np.save("att23_original_projection.npy",d@w)
save_edit(name,(w-np.outer(d,d@w)).astype(load_original(name).dtype))
bn="gpt_neox.layers.23.attention.dense.bias"
b=np.asarray(load_original(bn),np.float32)
save_edit(bn,(b-d*(d@b)).astype(load_original(bn).dtype))
json.dump({"experiment":"att23_cd_projection","scale":0},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nCausal test A: remove only the final attention output component in the fixed, mean-centered LN-weighted CD4-vs-CD8 unembedding direction. Output projection W -> W - d(d^T W), similarly bias. This changes conditional evidence, not a fixed logit intercept. Trace AUC before final layer exceeds final AUC (0.967 vs 0.960).\n")
```

**Kernel output:**

~~~text
pre23 CD4/CD8 AUC 0.967 means [-0.546 -1.763 -1.782] std 0.684
mlp23 CD4/CD8 AUC 0.8594 means [0.847 0.52  0.299] std 0.302
att23 CD4/CD8 AUC 0.9601 means [ 1.207 -2.566 -3.356] std 2.349
final CD4/CD8 AUC 0.9601 means [ 1.508 -3.809 -4.839] std 3.282
Final-attention CD direction scale 0 proxy AUC 0.9618
Final-attention CD direction scale 0.25 proxy AUC 0.9618
Final-attention CD direction scale 0.5 proxy AUC 0.9618
Final-attention CD direction scale 0.75 proxy AUC 0.9618
Final-attention CD direction scale 1 proxy AUC 0.9601
Final-attention CD direction scale 1.5 proxy AUC 0.9601
Final-attention CD direction scale 2 proxy AUC 0.9601
Final head 0 d write norm 0.079 weight norm 4.06
Final head 1 d write norm 0.07 weight norm 3.65
Final head 2 d write norm 0.139 weight norm 5.66
Final head 3 d write norm 0.063 weight norm 4.0
Final head 4 d write norm 0.098 weight norm 4.3
Final head 5 d write norm 0.047 weight norm 3.34
Final head 6 d write norm 0.088 weight norm 3.6
Final head 7 d write norm 0.037 weight norm 2.86
Final head 8 d write norm 0.053 weight norm 3.61
Final head 9 d write norm 0.083 weight norm 4.25
Final head 10 d write norm 0.051 weight norm 3.05
Final head 11 d write norm 0.064 weight norm 3.22
Final head 12 d write norm 0.049 weight norm 3.87
Final head 13 d write norm 0.057 weight norm 3.42
Final head 14 d write norm 0.071 weight norm 3.21
Final head 15 d write norm 0.037 weight norm 2.63
saved gpt_neox.layers.23.attention.dense.weight relative change 0.01940125972032547
saved gpt_neox.layers.23.attention.dense.bias relative change 0.06896821409463882
~~~

## Turn 9 (forward passes used so far: 2)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 3 of 20 done. {"edited": {"file": "cls_3_edited.json", "s": 42.8}}`

## Turn 10 (forward passes used so far: 3)

```python
# Hypothesis: a specific final attention head, rather than all attention, causes CD4/CD8 evidence degradation.
import os,sys,json,numpy as np
from scipy.linalg import lstsq
sys.path.insert(0,os.getcwd())
from analysis_utils import *
z=read_scores("cls_3_edited.json"); base=read_scores("cls_1_original.json"); y=targets("dev")
b=report(z,y)
print("CD4/CD8 base,edited AUC",auc((base[:,2]-base[:,3])[y==2],(base[:,2]-base[:,3])[y==3]),
      auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3]))
print("Conditional score-change std",np.round((z-base).std(0),3))
f=np.load("trace_compact.npz"); ty=f["y"]; d=np.load("cd_direction.npy")
w=np.asarray(load_original("gpt_neox.layers.23.attention.dense.weight"),np.float64)
bias=np.asarray(load_original("gpt_neox.layers.23.attention.dense.bias"),np.float64)
att=f["resid24"].astype(float)-f["resid23"]-f["mlpout23"]
# Invert a recorded linear output to decompose it, not compute any network forward.
u,_,rank,sv=lstsq(w,(att-bias).T,cond=1e-4,lapack_driver="gelsd")
print("Inverse residual relative error",np.linalg.norm((w@u).T+bias-att)/np.linalg.norm(att),
      "rank",rank,"condition",sv[0]/sv[-1])
headproj=np.array([d@w[:,h*64:(h+1)*64]@u[h*64:(h+1)*64] for h in range(16)]).T
final=f["resid24"]@d
for h in range(16):
    zh=headproj[:,h]; minus=final-zh
    print("Head",h,"mean4/8/NK",np.round([zh[ty==c].mean() for c in ["CD4T","CD8T","NK"]],3),
          "std",round(zh.std(),3),
          "headAUC",round(auc(zh[ty=="CD4T"],zh[ty=="CD8T"]),3),
          "removeAUC",round(auc(minus[ty=="CD4T"],minus[ty=="CD8T"]),4))
np.savez("final_head_decomposition.npz",headproj=headproj,u=u,sv=sv)
with open("notes.md","a") as out:
    out.write("\nPass 3 final-attention directional ablation development F1: %.4f, CD4/CD8 AUC %.4f. Linear inversion of recorded final attention writes used to localize individual head contributions, not to run network forward.\n"%(f1(y,(z+b).argmax(1))[0],auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3])))
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.8592 0.9214 per class [0.98  0.98  0.881 0.809 0.922 0.932 0.939 0.929]
Offsets: [-1.9   1.39  0.43 -0.77 -0.83 -0.72  0.44  1.97]
Confusion rows=true:
 [[48  1  0  0  0  0  0  1]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 48  2  0  0  0  0]
 [ 0  0  9 36  5  0  0  0]
 [ 0  0  2  1 47  0  0  0]
 [ 0  0  0  0  0 48  0  2]
 [ 0  0  0  0  0  4 46  0]
 [ 0  1  0  0  0  1  2 46]]
CD4/CD8 base,edited AUC 0.934 0.9336
Conditional score-change std [0.011 0.007 0.048 0.039 0.006 0.006 0.006 0.007]
Inverse residual relative error 1.2773680457543605e-13 rank 1024 condition 6270.479054680271
Head 0 mean4/8/NK [-4.762 -3.172 -5.731] std 3.001 headAUC 0.321 removeAUC 0.9236
Head 1 mean4/8/NK [2.828 2.876 1.082] std 4.132 headAUC 0.497 removeAUC 0.8125
Head 2 mean4/8/NK [33.222 34.276 47.923] std 12.23 headAUC 0.427 removeAUC 0.7101
Head 3 mean4/8/NK [9.711 8.267 9.55 ] std 2.743 headAUC 0.658 removeAUC 0.8299
Head 4 mean4/8/NK [-9.953 -6.749 -5.758] std 4.161 headAUC 0.293 removeAUC 0.8733
Head 5 mean4/8/NK [-4.098 -5.349 -7.86 ] std 2.791 headAUC 0.66 removeAUC 0.8368
Head 6 mean4/8/NK [-3.235 -1.399  1.887] std 3.417 headAUC 0.318 removeAUC 0.8976
Head 7 mean4/8/NK [20.995 20.521 21.432] std 5.211 headAUC 0.528 removeAUC 0.7483
Head 8 mean4/8/NK [-20.712 -22.307 -32.031] std 7.553 headAUC 0.608 removeAUC 0.6927
Head 9 mean4/8/NK [-0.631 -0.613  1.998] std 2.732 headAUC 0.47 removeAUC 0.8681
Head 10 mean4/8/NK [-11.475 -11.825 -13.978] std 5.261 headAUC 0.562 removeAUC 0.7604
Head 11 mean4/8/NK [-19.417 -21.279 -23.952] std 5.749 headAUC 0.62 removeAUC 0.7014
Head 12 mean4/8/NK [6.521 5.516 5.382] std 1.613 headAUC 0.675 removeAUC 0.9306
Head 13 mean4/8/NK [ -4.122  -6.332 -16.755] std 7.298 headAUC 0.663 removeAUC 0.6944
Head 14 mean4/8/NK [-1.536 -4.456 -5.609] std 3.33 headAUC 0.814 removeAUC 0.7708
Head 15 mean4/8/NK [ 7.812  9.4   19.005] std 7.071 headAUC 0.391 removeAUC 0.8021
~~~

## Turn 11 (forward passes used so far: 3)

```python
# Hypothesis: resid24 is post-final-normalization, so prior head inversion is invalid; test late MLP evidence directly.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import auc
f=np.load("trace_compact.npz"); y=f["y"]
g=np.asarray(load_original("gpt_neox.final_layer_norm.weight"),np.float32)
b=np.asarray(load_original("gpt_neox.final_layer_norm.bias"),np.float32)
e=np.asarray(load_original("embed_out.weight"),np.float32)
print("Final norm gamma range",np.quantile(g,[0,.1,.5,.9,1]))
v=(f["resid24"]-b)/g
print("Inverted final LN mean/std across cells",np.quantile(v.mean(1),[0,.5,1]),np.quantile(v.std(1),[0,.5,1]))
for key in ["resid16","resid20","resid23","resid24"]:
    x=f[key]
    if key=="resid24": z=x@(e[21]-e[25])
    else:
        # Diagnostic logit lens is analysis of recorded residual, not network execution.
        d=np.load("cd_direction.npy")
        z=(x@d)/x.std(1)
    print(key,"normalized readout AUC",round(auc(z[y=="CD4T"],z[y=="CD8T"]),4))
print("Current edits:",edited())
for name in ["gpt_neox.layers.23.attention.dense.weight","gpt_neox.layers.23.attention.dense.bias"]:
    drop_edit(name)
# A uniform output attenuation is a mechanistic ablation, not fitted weights.
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    w=load_original(name)
    save_edit(name,(np.asarray(w,np.float32)*0.5).astype(w.dtype))
json.dump({"experiment":"mlp23_scale","scale":.5},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nCorrection: resid24 is post-final-LN (confirmed by inverting its affine parameters); subtracting it from raw resid23 does NOT recover attention output. Prior head decomposition is invalid and discarded. Final-attention directional ablation had negligible effect and was reverted. Test B attenuates final MLP output to 0.5 to test whether late lexical processing suppresses upstream lineage evidence.\n")
```

**Kernel output:**

~~~text
Final norm gamma range [0.7391 3.2995 3.5478 3.718  4.5217]
Inverted final LN mean/std across cells [-0.  0.  0.] [1. 1. 1.]
resid16 normalized readout AUC 0.6181
resid20 normalized readout AUC 0.9479
resid23 normalized readout AUC 0.9653
resid24 normalized readout AUC 0.9618
Current edits: ['gpt_neox.layers.23.attention.dense.bias', 'gpt_neox.layers.23.attention.dense.weight']
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.5
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.5
~~~

## Turn 12 (forward passes used so far: 3)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 4 of 20 done. {"edited": {"file": "cls_4_edited.json", "s": 42.8}}`

## Turn 13 (forward passes used so far: 4)

```python
# Hypothesis: final-MLP attenuation preserves upstream cell evidence and changes rank beyond class priors.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_4_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4),
          "margin-change std",round(float((dz-db).std()),3))
print("Offset-free centered score-change std",np.round((z-base).std(0),3))
with open("notes.md","a") as f:
    f.write("\nPass 4 MLP23 scale 0.5 calibrated development macro-F1 %.4f.\n"%f1(y,(z+b).argmax(1))[0])
# Test stronger ablation on the same localized component.
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    w=load_original(name); save_edit(name,np.zeros_like(w))
json.dump({"experiment":"mlp23_scale","scale":0},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.8204 0.9229 per class [0.98  0.98  0.889 0.833 0.903 0.948 0.943 0.905]
Offsets: [-1.32  1.73 -0.32 -0.64 -2.75 -0.5   1.66  2.13]
Confusion rows=true:
 [[49  1  0  0  0  0  0  0]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 44  6  0  0  0  0]
 [ 0  0  4 45  1  0  0  0]
 [ 0  0  1  7 42  0  0  0]
 [ 0  0  0  0  0 46  2  2]
 [ 0  0  0  0  0  0 50  0]
 [ 1  1  0  0  0  1  4 43]]
2 3 base/edit AUC 0.934 0.9468 margin-change std 0.525
3 4 base/edit AUC 0.9664 0.96 margin-change std 0.605
5 6 base/edit AUC 0.9972 0.9984 margin-change std 0.299
5 7 base/edit AUC 0.9892 0.9924 margin-change std 0.422
6 7 base/edit AUC 0.9984 0.9988 margin-change std 0.404
Offset-free centered score-change std [0.567 0.456 0.704 0.65  0.477 0.533 0.411 0.523]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 1.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 1.0
~~~

## Turn 14 (forward passes used so far: 4)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 5 of 20 done. {"edited": {"file": "cls_5_edited.json", "s": 42.9}}`

## Turn 15 (forward passes used so far: 5)

```python
# Hypothesis: removing only the final MLP's CD4/CD8 write retains benefits without disturbing other lineages.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_5_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
# Fixed output direction, no activation fitting and no learned weights.
d=np.load("cd_direction.npy")
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    z=w-np.outer(d,d@w) if suffix=="weight" else w-d*(d@w)
    save_edit(name,z.astype(a.dtype))
json.dump({"experiment":"mlp23_cd_projection","scale":0},open("current_edit.json","w"))
with open("notes.md","a") as f:
    f.write("\nPass 5 full MLP23 ablation calibrated development macro-F1 %.4f. Next isolate fixed CD4/CD8 write direction to avoid broad lexical side effects.\n"%f1(y,(read_scores("cls_5_edited.json")+b).argmax(1))[0])
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.5915 0.9234 per class [0.98  0.99  0.875 0.829 0.903 0.929 0.97  0.911]
Offsets: [-1.34  0.83  0.62 -0.71 -4.03 -0.29  1.43  3.48]
Confusion rows=true:
 [[49  1  0  0  0  0  0  0]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 42  8  0  0  0  0]
 [ 0  0  3 46  1  0  0  0]
 [ 0  0  0  7 42  0  0  1]
 [ 0  0  0  0  0 46  0  4]
 [ 0  0  0  0  0  2 48  0]
 [ 1  0  1  0  0  1  1 46]]
2 3 base/edit AUC 0.934 0.9532
3 4 base/edit AUC 0.9664 0.9584
5 6 base/edit AUC 0.9972 0.9996
5 7 base/edit AUC 0.9892 0.9928
6 7 base/edit AUC 0.9984 0.998
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.029292000457644463
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.06903822720050812
~~~

## Turn 16 (forward passes used so far: 5)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 6 of 20 done. {"edited": {"file": "cls_6_edited.json", "s": 42.8}}`

## Turn 17 (forward passes used so far: 6)

```python
# Hypothesis: the harmful late MLP signal is directional rather than a generic scaling or bias effect.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_6_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
print("Conditional change std",np.round((z-base).std(0),4))
# Record pre-layer23 residual and MLP23 outputs for independent evidence contrast:
# include both true CD4 and true CD8 forced continuations to inspect decision positions.
s=json.load(open("split.json")); rows=[json.loads(x) for x in open("practice_cells.jsonl")]
p=json.load(open("prompts_all.json")); ix=json.load(open("trace_idx.json"))
json.dump([p[i]+" CD8-positive, alpha-beta T cell" for i in ix],open("texts_trace8.json","w"))
with open("notes.md","a") as f:
    f.write("\nPass 6 MLP23 CD-direction ablation calibrated development macro-F1 %.4f, CD4/CD8 AUC %.4f.\n"%(f1(y,(z+b).argmax(1))[0],auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3])))
# Test direction-reversal strength, preserving all orthogonal output dimensions.
d=np.load("cd_direction.npy")
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    z=w-2*np.outer(d,d@w) if suffix=="weight" else w-2*d*(d@w)
    save_edit(name,z.astype(a.dtype))
json.dump({"experiment":"mlp23_cd_projection","scale":-1},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.7594 0.9223 per class [0.98  0.98  0.878 0.82  0.922 0.932 0.939 0.928]
Offsets: [-1.39  2.17  0.57 -1.05 -1.24 -0.97  0.19  1.7 ]
Confusion rows=true:
 [[49  1  0  0  0  0  0  0]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 43  7  0  0  0  0]
 [ 0  0  4 41  5  0  0  0]
 [ 0  0  1  2 47  0  0  0]
 [ 0  0  0  0  0 48  0  2]
 [ 0  0  0  0  0  4 46  0]
 [ 1  1  0  0  0  1  2 45]]
2 3 base/edit AUC 0.934 0.9336
3 4 base/edit AUC 0.9664 0.9692
5 6 base/edit AUC 0.9972 0.9972
5 7 base/edit AUC 0.9892 0.9892
6 7 base/edit AUC 0.9984 0.9984
Conditional change std [0.0715 0.049  0.4485 0.4368 0.0445 0.0424 0.0436 0.0457]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.058584000915288925
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.13807645440101624
~~~

## Turn 18 (forward passes used so far: 6)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 7 of 20 done. {"edited": {"file": "cls_7_edited.json", "s": 42.2}}`

## Turn 19 (forward passes used so far: 7)

```python
# Hypothesis: CD4/CD8 summed-score errors arise after the discriminating digit, where label continuation fluency distorts evidence.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
z=read_scores("cls_7_edited.json"); y=targets("dev"); b=report(z,y)
print("CD4/CD8 AUC",auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3]))
for name in list(edited()): drop_edit(name)
with open("notes.md","a") as f:
    f.write("\nPass 7 final MLP CD-direction reversal macro-F1 %.4f. Direction-only edits did not recover full-ablation CD4/CD8 ranking gain, so next localize digit versus suffix contributions. All edits reverted for diagnosis.\n"%f1(y,(z+b).argmax(1))[0])
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.7287 0.9269 per class [0.98  0.99  0.906 0.83  0.911 0.932 0.939 0.928]
Offsets: [-1.66  1.88  2.64 -1.14 -1.46 -1.36 -0.2   1.3 ]
Confusion rows=true:
 [[49  1  0  0  0  0  0  0]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 48  2  0  0  0  0]
 [ 0  0  6 39  5  0  0  0]
 [ 0  0  1  3 46  0  0  0]
 [ 0  0  0  0  0 48  0  2]
 [ 0  0  0  0  0  4 46  0]
 [ 1  0  1  0  0  1  2 45]]
CD4/CD8 AUC 0.9144
~~~

## Turn 20 (forward passes used so far: 7)

```forward
{"type":"forced","model":"original","texts_file":"texts_trace8.json","layers":[22,23],"mlp":[22,23]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 72 cells or texts. Returned: `Forward pass 8 of 20 done. {"original": {"shapes": {"ids": [72, 747], "mask": [72, 747], "resid22": [72, 747, 1024], "resid23": [72, 747, 1024], "mlpout22": [72, 747, 1024], "mlpout23": [72, 747, 1024]}, "mean_logprob": -1.4613954035051493, "s": 8.5}}`

## Turn 21 (forward passes used so far: 8)

```python
# Hypothesis: late MLP suppresses upstream CD4/CD8 discrimination; compare digit and suffix likelihoods before testing layer22.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
f4=np.load("fwd_2_original.npz"); f8=np.load("fwd_8_original.npz")
lp4=np.load("fwd_2_original_logprob.npy"); lp8=np.load("fwd_8_original_logprob.npy")
print("logprob shape",lp4.shape,"ids",f4["ids"].shape)
idx=json.load(open("trace_idx.json")); split=json.load(open("split.json"))
rows=[json.loads(x) for x in open("practice_cells.jsonl")]; y=np.array([rows[i]["t"] for i in idx])
pos=np.load("trace_compact.npz")["pos"]; n=np.arange(len(pos))
tok=json.load(open("tokenizer.json")); inv={v:k for k,v in tok["model"]["vocab"].items()}
print("Digit index",pos[0]+1,"logprob4/8 around digit:")
for offset in range(-1,10):
    j=pos+offset
    if j.max()>=lp4.shape[1]: continue
    dz=lp4[n,j]-lp8[n,j]
    print(offset,inv.get(int(f4["ids"][0,j[0]])),np.round([lp4[n,j].mean(),lp8[n,j].mean()],3),
          "delta means",np.round([dz[y==c].mean() for c in ["CD4T","CD8T","NK"]],3))
# Compare scores using suffix indices to infer logprob alignment.
base=read_scores("cls_1_original.json")
z=np.array([base[split["dev"].index(i),2]-base[split["dev"].index(i),3] for i in idx])
for shift in [-1,0]:
    digit=lp4[n,pos+1+shift]-lp8[n,pos+1+shift]
    suffix=np.zeros(len(n))
    for j in range(2,10):
        jj=pos+j+shift
        suffix+=lp4[n,jj]-lp8[n,jj]
    total=digit+suffix
    print("alignment",shift,"total-error",np.max(abs(total-z)),
          "digit AUC",auc(digit[y=="CD4T"],digit[y=="CD8T"]),
          "suffix AUC",auc(suffix[y=="CD4T"],suffix[y=="CD8T"]))
# Obtain before-final raw component at shared prefix for further directional diagnostics.
compact={"y":y}
for key in ["resid22","resid23","mlpout22","mlpout23"]:
    a=f8[key]; compact[key]=a[n,pos].astype(np.float32)
np.savez("trace8_compact.npz",**compact)
# Layer22 MLP attenuation contrasts earlier evidence processing with the final MLP.
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.22.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,(np.asarray(a,np.float32)*0.5).astype(a.dtype))
json.dump({"experiment":"mlp22_scale","scale":.5},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nPass 8 compares forced CD8 versus CD4 likelihoods on matched cells. Next causal control is half-strength MLP22, to distinguish upstream evidence processing from final MLP lexical overwrite.\n")
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 45, in <module>
IndexError: index 746 is out of bounds for axis 1 with size 746
logprob shape (72, 746) ids (72, 747)
Digit index 714 logprob4/8 around digit:
-1 : [-1.951 -1.951] delta means [0. 0. 0.]
0 ĠCD [-3.014 -1.319] delta means [ 0.921 -2.649 -3.359]
1 4 [-0. -0.] delta means [0. 0. 0.]
2 - [-0.    -0.001] delta means [0.001 0.    0.   ]
3 positive [-0.174 -0.006] delta means [-0.341 -0.138 -0.027]
4 , [-0. -0.] delta means [ 0. -0. -0.]
5 Ġalpha [-0. -0.] delta means [0. 0. 0.]
6 - [-0. -0.] delta means [-0. -0. -0.]
7 beta [-1.132 -1.085] delta means [ 0.38  -0.086 -0.436]
8 ĠT [-0. -0.] delta means [-0. -0. -0.]
alignment -1 total-error 0.00014227256906451657 digit AUC 0.9618055555555556 suffix AUC 0.7222222222222222
~~~

## Turn 22 (forward passes used so far: 8)

```python
# Hypothesis: the penultimate MLP may discard useful evidence before the final lexical stage.
import json,numpy as np
f8=np.load("fwd_8_original.npz"); pos=np.load("trace_compact.npz")["pos"]; n=np.arange(len(pos))
compact={"y":np.load("trace_compact.npz")["y"]}
for key in ["resid22","resid23","mlpout22","mlpout23"]:
    a=f8[key]; compact[key]=a[n,pos].astype(np.float32)
np.savez("trace8_compact.npz",**compact)
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.22.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,(np.asarray(a,np.float32)*0.5).astype(a.dtype))
json.dump({"experiment":"mlp22_scale","scale":.5},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nPass 8 matched labels: digit-only CD4/CD8 trace AUC 0.9618, suffix-only 0.7222; total matches classify margins within 0.00015. The conditional suffix likelihood (comma and T tokens) also contributes errors. Next causal test halves MLP22 output.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.22.mlp.dense_4h_to_h.weight relative change 0.5
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 0.5
~~~

## Turn 23 (forward passes used so far: 8)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 9 of 20 done. {"edited": {"file": "cls_9_edited.json", "s": 42.7}}`

## Turn 24 (forward passes used so far: 9)

```python
# Hypothesis: earlier late-layer attenuation improves evidence quality more than editing label-output directions.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_9_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
with open("notes.md","a") as f:
    f.write("\nPass 9 MLP22 half-strength: calibrated development macro-F1 %.4f.\n"%f1(y,(z+b).argmax(1))[0])
# Stronger intervention on the same localized component.
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.22.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,np.zeros_like(a))
json.dump({"experiment":"mlp22_scale","scale":0},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.8672 0.9223 per class [0.99  0.99  0.885 0.796 0.898 0.939 0.95  0.931]
Offsets: [-1.37  1.7  -0.21 -0.97 -1.75 -0.18  0.97  1.82]
Confusion rows=true:
 [[49  0  0  0  0  0  0  1]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 46  4  0  0  0  0]
 [ 0  0  7 39  4  0  0  0]
 [ 0  0  1  5 44  0  0  0]
 [ 0  0  0  0  0 46  1  3]
 [ 0  0  0  0  0  2 48  0]
 [ 0  1  0  0  0  0  2 47]]
2 3 base/edit AUC 0.934 0.9208
3 4 base/edit AUC 0.9664 0.964
5 6 base/edit AUC 0.9972 0.9952
5 7 base/edit AUC 0.9892 0.9864
6 7 base/edit AUC 0.9984 0.996
saved gpt_neox.layers.22.mlp.dense_4h_to_h.weight relative change 1.0
saved gpt_neox.layers.22.mlp.dense_4h_to_h.bias relative change 1.0
~~~

## Turn 25 (forward passes used so far: 9)

```python
# Hypothesis: a low-rank, template-locked final-MLP write obscures conditional evidence; remove that instead of the entire MLP.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import auc
# MLP22 attenuation worsened pairwise evidence; do not pursue full ablation.
for name in list(edited()): drop_edit(name)
f4=np.load("fwd_2_original.npz"); f8=np.load("fwd_8_original.npz")
pos=np.load("trace_compact.npz")["pos"]; n=np.arange(len(pos))
a4=f4["mlpout23"]; a8=f8["mlpout23"]
means=[]; xs=[]
for off in range(-1,9):
    x4=a4[n,pos+off].astype(np.float32)
    x8=a8[n,pos+off].astype(np.float32)
    x=np.concatenate([x4,x8])
    means.append(x.mean(0)); xs.append(x)
    print("offset",off,"mean norm",round(float(np.linalg.norm(x.mean(0))),2),
          "total RMS norm",round(float(np.sqrt(np.mean(np.sum(x*x,1)))),2),
          "context variance fraction",round(float(np.sum(np.var(x,axis=0))/np.mean(np.sum(x*x,1))),3))
means=np.array(means)
u,sv,vh=np.linalg.svd(means,full_matrices=False)
print("Mean-template singular values",np.round(sv,3))
np.save("mlp23_template_basis.npy",vh)
np.save("mlp23_template_means.npy",means)
# Top 3 template directions chosen by label-position means, not class separation.
rank=3; q=vh[:rank].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":rank,"scale":0},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nMLP22 ablation rejected on pairwise AUC degradation; the queued full ablation was not run. Test final MLP template subspace: SVD of 10 position means across matched CD4/CD8 forced labels, with biological classes pooled. Remove top three output directions. This is an analytic nuisance-subspace edit, not a trained readout; preserves all orthogonal MLP writes.\n")
```

**Kernel output:**

~~~text
offset -1 mean norm 21.28 total RMS norm 22.86 context variance fraction 0.134
offset 0 mean norm 20.73 total RMS norm 22.07 context variance fraction 0.117
offset 1 mean norm 20.62 total RMS norm 22.13 context variance fraction 0.131
offset 2 mean norm 19.85 total RMS norm 20.69 context variance fraction 0.079
offset 3 mean norm 17.41 total RMS norm 18.46 context variance fraction 0.111
offset 4 mean norm 22.92 total RMS norm 23.49 context variance fraction 0.047
offset 5 mean norm 19.79 total RMS norm 20.25 context variance fraction 0.045
offset 6 mean norm 24.92 total RMS norm 25.31 context variance fraction 0.031
offset 7 mean norm 19.86 total RMS norm 20.92 context variance fraction 0.099
offset 8 mean norm 22.77 total RMS norm 23.34 context variance fraction 0.048
Mean-template singular values [53.018 23.106 16.048 14.498 12.473 11.772 10.909  9.45   8.887  7.857]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.11913707852363586
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.4747230112552643
~~~

## Turn 26 (forward passes used so far: 9)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 10 of 20 done. {"edited": {"file": "cls_10_edited.json", "s": 42.7}}`

## Turn 27 (forward passes used so far: 10)

```python
# Hypothesis: template-subspace removal improves conditional ranking with less disruption than full final-MLP ablation.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_10_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
print("Centered conditional score-change std",np.round((z-base).std(0),3))
with open("notes.md","a") as f:
    f.write("\nPass 10 rank-three final-MLP template removal: calibrated development macro-F1 %.4f, CD4/CD8 AUC %.4f.\n"%(f1(y,(z+b).argmax(1))[0],auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3])))
# Larger template rank tests strength of exactly the same nuisance-subspace mechanism.
q=np.load("mlp23_template_basis.npy")[:8].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":8,"scale":0},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.755 0.9271 per class [0.97  0.98  0.898 0.816 0.923 0.939 0.95  0.94 ]
Offsets: [-1.5   1.49 -0.67 -0.84 -3.15 -0.23  1.38  3.52]
Confusion rows=true:
 [[49  1  0  0  0  0  0  0]
 [ 1 49  0  0  0  0  0  0]
 [ 0  0 44  6  0  0  0  0]
 [ 0  0  4 40  6  0  0  0]
 [ 0  0  0  2 48  0  0  0]
 [ 0  0  0  0  0 46  1  3]
 [ 0  0  0  0  0  2 48  0]
 [ 1  0  0  0  0  0  2 47]]
2 3 base/edit AUC 0.934 0.9412
3 4 base/edit AUC 0.9664 0.9712
5 6 base/edit AUC 0.9972 0.9976
5 7 base/edit AUC 0.9892 0.992
6 7 base/edit AUC 0.9984 0.9984
Centered conditional score-change std [0.576 0.501 0.654 0.616 0.479 0.502 0.541 0.675]
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.1686629354953766
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.49749457836151123
~~~

## Turn 28 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 11 of 20 done. {"edited": {"file": "cls_11_edited.json", "s": 42.6}}`

## Turn 29 (forward passes used so far: 11)

```python
# Hypothesis: the leading common final-MLP template direction alone explains most harmful interference.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_11_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
q=np.load("mlp23_template_basis.npy")[:1].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":1,"scale":0},open("current_edit.json","w"))
with open("notes.md","a") as f:
    f.write("\nPass 11 rank-eight template removal calibrated development macro-F1 %.4f. Test rank-one ablation to localize the minimal causal subspace.\n"%f1(y,(z+b).argmax(1))[0])
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.7504 0.9153 per class [0.97  0.97  0.879 0.812 0.903 0.939 0.933 0.917]
Offsets: [-2.07  0.64  1.87  0.31 -3.96 -0.45  1.23  2.43]
Confusion rows=true:
 [[48  2  0  0  0  0  0  0]
 [ 1 49  0  0  0  0  0  0]
 [ 0  0 47  3  0  0  0  0]
 [ 0  0  8 41  1  0  0  0]
 [ 0  0  1  7 42  0  0  0]
 [ 0  0  0  0  0 46  2  2]
 [ 0  0  0  0  0  1 49  0]
 [ 0  0  1  0  0  1  4 44]]
2 3 base/edit AUC 0.934 0.938
3 4 base/edit AUC 0.9664 0.9684
5 6 base/edit AUC 0.9972 0.9976
5 7 base/edit AUC 0.9892 0.9924
6 7 base/edit AUC 0.9984 0.9976
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.06725329905748367
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.4439173936843872
~~~

## Turn 30 (forward passes used so far: 11)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 12 of 20 done. {"edited": {"file": "cls_12_edited.json", "s": 42.6}}`

## Turn 31 (forward passes used so far: 12)

```python
# Hypothesis: selective attenuation, rather than removal, of the rank-three template subspace best preserves cell evidence.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev"); base=read_scores("cls_1_original.json"); z=read_scores("cls_12_edited.json")
b=report(z,y)
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    db=base[:,a]-base[:,c]; dz=z[:,a]-z[:,c]
    print(a,c,"base/edit AUC",round(auc(db[y==a],db[y==c]),4),round(auc(dz[y==a],dz[y==c]),4))
q=np.load("mlp23_template_basis.npy")[:3].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-0.5*q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":3,"scale":.5},open("current_edit.json","w"))
# A fresh selection-validation split, independent of trace and development.
s=json.load(open("split.json")); rows=[json.loads(x) for x in open("practice_cells.jsonl")]
used=set(s["dev"]+s["hold"]); rng=np.random.default_rng(819)
val=[]
for c in s["classes"]:
    available=[i for i,r in enumerate(rows) if r["t"]==c and i not in used]
    rng.shuffle(available); val+=available[:50]
rng.shuffle(val); s["val"]=val
json.dump(s,open("split.json","w"))
p=json.load(open("prompts_all.json")); json.dump([p[i] for i in val],open("prompts_val.json","w"))
with open("notes.md","a") as f:
    f.write("\nPass 12 rank-one removal calibrated development macro-F1 %.4f. Next test rank-three attenuation 0.5; validation split of 400 unused cells created, final 400-cell holdout remains untouched. No donor IDs are available.\n"%f1(y,(z+b).argmax(1))[0])
```

**Kernel output:**

~~~text
raw / calibrated F1: 0.8124 0.9222 per class [0.958 0.971 0.898 0.816 0.923 0.939 0.95  0.922]
Offsets: [-1.84  1.4  -0.95 -0.75 -2.16 -0.15  1.15  3.31]
Confusion rows=true:
 [[46  2  0  0  0  0  0  2]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 44  6  0  0  0  0]
 [ 0  0  4 40  6  0  0  0]
 [ 0  0  0  2 48  0  0  0]
 [ 0  0  0  0  0 46  1  3]
 [ 0  0  0  0  0  2 48  0]
 [ 0  1  0  0  0  0  2 47]]
2 3 base/edit AUC 0.934 0.9412
3 4 base/edit AUC 0.9664 0.9708
5 6 base/edit AUC 0.9972 0.9972
5 7 base/edit AUC 0.9892 0.9908
6 7 base/edit AUC 0.9984 0.9984
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.05956853926181793
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.23736150562763214
~~~

## Turn 32 (forward passes used so far: 12)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_dev.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 13 of 20 done. {"edited": {"file": "cls_13_edited.json", "s": 42.7}}`

## Turn 33 (forward passes used so far: 13)

```python
# Hypothesis: rank-three template suppression has a reproducible strength response, not an offset-only improvement.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("dev")
files=[("base","cls_1_original.json"),("MLP23 half","cls_4_edited.json"),
       ("MLP23 zero","cls_5_edited.json"),("template rank3 zero","cls_10_edited.json"),
       ("template rank1 zero","cls_12_edited.json"),("template rank3 half","cls_13_edited.json")]
for title,path in files:
    z=read_scores(path); b=offsets(z,y)
    print(title,"cal F1",round(f1(y,(z+b).argmax(1))[0],4),
          "AUC 4/8,8/NK",round(auc((z[:,2]-z[:,3])[y==2],(z[:,2]-z[:,3])[y==3]),4),
          round(auc((z[:,3]-z[:,4])[y==3],(z[:,3]-z[:,4])[y==4]),4))
    np.save(path.replace(".json","_offsets.npy"),b)
q=np.load("mlp23_template_basis.npy")[:3].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":3,"scale":0},open("current_edit.json","w"))
with open("notes.md","a") as f:
    z=read_scores("cls_13_edited.json"); b=offsets(z,y)
    f.write("\nPass 13 half-strength rank-three template attenuation calibrated development macro-F1 %.4f. Development selection: test rank-three full suppression on independent validation first, because both CD4/CD8 and CD8/NK AUC improve, unlike whole-MLP ablation.\n"%f1(y,(z+b).argmax(1))[0])
```

**Kernel output:**

~~~text
base cal F1 0.9215 AUC 4/8,8/NK 0.934 0.9664
MLP23 half cal F1 0.9229 AUC 4/8,8/NK 0.9468 0.96
MLP23 zero cal F1 0.9234 AUC 4/8,8/NK 0.9532 0.9584
template rank3 zero cal F1 0.9271 AUC 4/8,8/NK 0.9412 0.9712
template rank1 zero cal F1 0.9222 AUC 4/8,8/NK 0.9412 0.9708
template rank3 half cal F1 0.9272 AUC 4/8,8/NK 0.94 0.9692
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.11913707852363586
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.4747230112552643
~~~

## Turn 34 (forward passes used so far: 13)

```forward
{"type":"classify","model":"both","prompts_file":"prompts_val.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 400 cells or texts. Returned: `Forward pass 14 of 20 done. {"original": {"file": "cls_14_original.json", "s": 42.8}, "edited": {"file": "cls_14_edited.json", "s": 42.8}}`

## Turn 35 (forward passes used so far: 14)

```python
# Hypothesis: template suppression generalizes to unused cells with development-fitted offsets and offset-invariant AUC.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("val")
for model,devpath in [("original","cls_1_original.json"),("edited","cls_10_edited.json")]:
    z=read_scores(f"cls_14_{model}.json")
    bd=offsets(read_scores(devpath),targets("dev"))
    print("\n",model,"FIXED development offsets")
    report(z,y,bd)
    print("Validation-recalibrated ceiling")
    b=offsets(z,y); print("F1",f1(y,(z+b).argmax(1))[0])
    for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7),(0,1)]:
        d=z[:,a]-z[:,c]
        print(a,c,"AUC",round(auc(d[y==a],d[y==c]),4))
# Half-strength is the other prespecified finalist, not a newly fitted edit.
q=np.load("mlp23_template_basis.npy")[:3].T
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); w=np.asarray(a,np.float32)
    save_edit(name,(w-.5*q@(q.T@w)).astype(a.dtype))
json.dump({"experiment":"mlp23_template","rank":3,"scale":.5},open("current_edit.json","w"))
with open("notes.md","a") as out:
    for model,devpath in [("original","cls_1_original.json"),("edited","cls_10_edited.json")]:
        z=read_scores(f"cls_14_{model}.json"); b=offsets(read_scores(devpath),targets("dev"))
        out.write("\nPass 14 validation %s: frozen-development-offset F1 %.4f, validation-recalibrated F1 %.4f.\n"%(model,f1(y,(z+b).argmax(1))[0],f1(y,(z+offsets(z,y)).argmax(1))[0]))
```

**Kernel output:**

~~~text

 original FIXED development offsets
raw / calibrated F1: 0.8943 0.916 per class [0.926 0.98  0.931 0.805 0.901 0.918 0.959 0.907]
Offsets: [-2.12  1.28  0.28 -0.7  -0.74 -0.66  0.53  2.13]
Confusion rows=true:
 [[44  2  0  0  0  0  0  4]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 47  2  1  0  0  0]
 [ 1  0  4 35 10  0  0  0]
 [ 0  0  0  0 50  0  0  0]
 [ 0  0  0  0  0 45  0  5]
 [ 0  0  0  0  0  3 47  0]
 [ 0  0  0  0  0  0  1 49]]
Validation-recalibrated ceiling
F1 0.9520743195296767
2 3 AUC 0.9524
3 4 AUC 0.9856
5 6 AUC 0.998
5 7 AUC 0.9988
6 7 AUC 1.0
0 1 AUC 1.0

 edited FIXED development offsets
raw / calibrated F1: 0.7946 0.9169 per class [0.938 1.    0.907 0.796 0.917 0.907 0.969 0.901]
Offsets: [-1.5   1.49 -0.67 -0.84 -3.15 -0.23  1.38  3.52]
Confusion rows=true:
 [[45  0  0  0  0  0  0  5]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 44  6  0  0  0  0]
 [ 1  0  3 37  9  0  0  0]
 [ 0  0  0  0 50  0  0  0]
 [ 0  0  0  0  0 44  0  6]
 [ 0  0  0  0  0  3 47  0]
 [ 0  0  0  0  0  0  0 50]]
Validation-recalibrated ceiling
F1 0.9497811135116652
2 3 AUC 0.94
3 4 AUC 0.9884
5 6 AUC 0.998
5 7 AUC 0.9988
6 7 AUC 1.0
0 1 AUC 1.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.05956853926181793
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.23736150562763214
~~~

## Turn 36 (forward passes used so far: 14)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_val.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 15 of 20 done. {"edited": {"file": "cls_15_edited.json", "s": 42.8}}`

## Turn 37 (forward passes used so far: 15)

```python
# Hypothesis: full-MLP attenuation improves digit discrimination more robustly than template-only suppression.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("val"); z=read_scores("cls_15_edited.json"); bd=offsets(read_scores("cls_13_edited.json"),targets("dev"))
print("Half-template validation fixed offsets"); report(z,y,bd)
print("Validation recalibrated",f1(y,(z+offsets(z,y)).argmax(1))[0])
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    d=z[:,a]-z[:,c]; print(a,c,"AUC",round(auc(d[y==a],d[y==c]),4))
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,(np.asarray(a,np.float32)*.5).astype(a.dtype))
json.dump({"experiment":"mlp23_scale","scale":.5},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nPass 15 half-template validation: frozen-offset F1 %.4f, recalibrated %.4f. Template suppression did not robustly improve CD4/CD8 validation AUC, motivating validation of the already-tested whole-MLP half-strength intervention.\n"%(f1(y,(z+bd).argmax(1))[0],f1(y,(z+offsets(z,y)).argmax(1))[0]))
```

**Kernel output:**

~~~text
Half-template validation fixed offsets
raw / calibrated F1: 0.8685 0.9188 per class [0.926 0.99  0.884 0.787 0.909 0.961 0.959 0.933]
Offsets: [-2.05  1.3  -0.78 -0.58 -1.69 -0.19  1.54  2.45]
Confusion rows=true:
 [[44  1  0  0  0  0  0  5]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 42  7  1  0  0  0]
 [ 1  0  3 37  9  0  0  0]
 [ 0  0  0  0 50  0  0  0]
 [ 0  0  0  0  0 49  0  1]
 [ 0  0  0  0  0  3 47  0]
 [ 0  0  0  0  0  0  1 49]]
Validation recalibrated 0.9495472862141002
2 3 AUC 0.9436
3 4 AUC 0.9868
5 6 AUC 0.998
5 7 AUC 0.9988
6 7 AUC 1.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.5
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.5
~~~

## Turn 38 (forward passes used so far: 15)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_val.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 16 of 20 done. {"edited": {"file": "cls_16_edited.json", "s": 42.8}}`

## Turn 39 (forward passes used so far: 16)

```python
# Hypothesis: broad final-MLP attenuation has a consistent dose response across independent cell splits.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("val"); z=read_scores("cls_16_edited.json"); bd=offsets(read_scores("cls_4_edited.json"),targets("dev"))
print("Half-MLP validation fixed offsets"); report(z,y,bd)
print("Validation recalibrated",f1(y,(z+offsets(z,y)).argmax(1))[0])
for a,c in [(2,3),(3,4),(5,6),(5,7),(6,7)]:
    d=z[:,a]-z[:,c]; print(a,c,"AUC",round(auc(d[y==a],d[y==c]),4))
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,np.zeros_like(a))
json.dump({"experiment":"mlp23_scale","scale":0},open("current_edit.json","w"))
with open("notes.md","a") as out:
    out.write("\nPass 16 whole-MLP half-strength validation frozen-offset F1 %.4f, recalibrated %.4f. Validate full removal before freezing final candidate.\n"%(f1(y,(z+bd).argmax(1))[0],f1(y,(z+offsets(z,y)).argmax(1))[0]))
```

**Kernel output:**

~~~text
Half-MLP validation fixed offsets
raw / calibrated F1: 0.856 0.9396 per class [0.959 0.99  0.907 0.837 0.942 0.969 0.962 0.95 ]
Offsets: [-1.32  1.73 -0.32 -0.64 -2.75 -0.5   1.66  2.13]
Confusion rows=true:
 [[47  1  0  0  0  0  0  2]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 44  6  0  0  0  0]
 [ 1  0  3 41  5  0  0  0]
 [ 0  0  0  1 49  0  0  0]
 [ 0  0  0  0  0 47  2  1]
 [ 0  0  0  0  0  0 50  0]
 [ 0  0  0  0  0  0  2 48]]
Validation recalibrated 0.9548073814445809
2 3 AUC 0.9412
3 4 AUC 0.9864
5 6 AUC 0.9984
5 7 AUC 0.9988
6 7 AUC 1.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 1.0
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 1.0
~~~

## Turn 40 (forward passes used so far: 16)

```forward
{"type":"classify","model":"edited","prompts_file":"prompts_val.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 17 of 20 done. {"edited": {"file": "cls_17_edited.json", "s": 42.8}}`

## Turn 41 (forward passes used so far: 17)

```python
# Hypothesis: choose final attenuation by pooled, cross-calibrated evidence, then freeze it before untouched holdout.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
yd=targets("dev"); yv=targets("val"); yy=np.r_[yd,yv]
candidates=[
("base","cls_1_original.json","cls_14_original.json",1.0),
("MLP23 half","cls_4_edited.json","cls_16_edited.json",.5),
("MLP23 zero","cls_5_edited.json","cls_17_edited.json",0.0),
("template3 zero","cls_10_edited.json","cls_14_edited.json",None),
("template3 half","cls_13_edited.json","cls_15_edited.json",None)]
summary={}
for title,dp,vp,scale in candidates:
    zd=read_scores(dp); zv=read_scores(vp)
    b=offsets(zd,yd); bv=offsets(zv,yv); z=np.vstack([zd,zv])
    bp=offsets(z,yy)
    # Only evaluation intercepts are optimized. No model parameters are fitted.
    cross=.5*(f1(yv,(zv+b).argmax(1))[0]+f1(yd,(zd+bv).argmax(1))[0])
    pooled=f1(yy,(z+bp).argmax(1))[0]
    val=f1(yv,(zv+bv).argmax(1))[0]
    a1=auc((z[:,2]-z[:,3])[yy==2],(z[:,2]-z[:,3])[yy==3])
    a2=auc((z[:,3]-z[:,4])[yy==3],(z[:,3]-z[:,4])[yy==4])
    print(title,"pooled F1",round(pooled,4),"bidirectional cross-cal F1",round(cross,4),
          "val fitted",round(val,4),"pooled AUC 4/8,8/NK",round(a1,4),round(a2,4))
    summary[title]={"pooled":pooled,"cross":cross,"val":val,"AUC48":a1,"AUC8NK":a2}
    np.save(dp.replace(".json","_pooled_offsets.npy"),bp)
json.dump(summary,open("selection_summary.json","w"))
print("Full ablation validation:"); report(read_scores("cls_17_edited.json"),yv,offsets(read_scores("cls_5_edited.json"),yd))
with open("notes.md","a") as out:
    out.write("\nPass 17 and pre-holdout comparison:\n```json\n"+json.dumps(summary,indent=2)+"\n```\n")
```

**Kernel output:**

~~~text
  File "<string>", line 48
    out.write("\nPass 17 and pre-holdout comparison:\n
              ^
SyntaxError: unterminated string literal (detected at line 48)
~~~

## Turn 42 (forward passes used so far: 17)

```python
# Hypothesis: choose final attenuation by pooled, cross-calibrated evidence, then freeze it before untouched holdout.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
yd=targets("dev"); yv=targets("val"); yy=np.r_[yd,yv]
candidates=[
("base","cls_1_original.json","cls_14_original.json",1.0),
("MLP23 half","cls_4_edited.json","cls_16_edited.json",.5),
("MLP23 zero","cls_5_edited.json","cls_17_edited.json",0.0),
("template3 zero","cls_10_edited.json","cls_14_edited.json",None),
("template3 half","cls_13_edited.json","cls_15_edited.json",None)]
summary={}
for title,dp,vp,scale in candidates:
    zd=read_scores(dp); zv=read_scores(vp)
    b=offsets(zd,yd); bv=offsets(zv,yv); z=np.vstack([zd,zv])
    bp=offsets(z,yy)
    cross=.5*(f1(yv,(zv+b).argmax(1))[0]+f1(yd,(zd+bv).argmax(1))[0])
    pooled=f1(yy,(z+bp).argmax(1))[0]
    val=f1(yv,(zv+bv).argmax(1))[0]
    a1=auc((z[:,2]-z[:,3])[yy==2],(z[:,2]-z[:,3])[yy==3])
    a2=auc((z[:,3]-z[:,4])[yy==3],(z[:,3]-z[:,4])[yy==4])
    print(title,"pooled F1",round(pooled,4),"bidirectional cross-cal F1",round(cross,4),
          "val fitted",round(val,4),"pooled AUC 4/8,8/NK",round(a1,4),round(a2,4))
    summary[title]={"pooled":pooled,"cross":cross,"val":val,"AUC48":a1,"AUC8NK":a2}
    np.save(dp.replace(".json","_pooled_offsets.npy"),bp)
json.dump(summary,open("selection_summary.json","w"))
print("Full ablation validation:"); report(read_scores("cls_17_edited.json"),yv,offsets(read_scores("cls_5_edited.json"),yd))
with open("notes.md","a") as out:
    out.write("\nPass 17 and pre-holdout comparison:\n"+json.dumps(summary,indent=2)+"\n")
```

**Kernel output:**

~~~text
base pooled F1 0.9288 bidirectional cross-cal F1 0.9092 val fitted 0.9521 pooled AUC 4/8,8/NK 0.9454 0.9749
MLP23 half pooled F1 0.9391 bidirectional cross-cal F1 0.9213 val fitted 0.9548 pooled AUC 4/8,8/NK 0.9454 0.9744
MLP23 zero pooled F1 0.9391 bidirectional cross-cal F1 0.9277 val fitted 0.9551 pooled AUC 4/8,8/NK 0.9467 0.9741
template3 zero pooled F1 0.9353 bidirectional cross-cal F1 0.9125 val fitted 0.9498 pooled AUC 4/8,8/NK 0.941 0.9781
template3 half pooled F1 0.9313 bidirectional cross-cal F1 0.9133 val fitted 0.9495 pooled AUC 4/8,8/NK 0.9425 0.9767
Full ablation validation:
raw / calibrated F1: 0.6254 0.9349 per class [0.948 0.99  0.896 0.84  0.951 0.949 0.969 0.935]
Offsets: [-1.34  0.83  0.62 -0.71 -4.03 -0.29  1.43  3.48]
Confusion rows=true:
 [[46  1  0  0  0  0  0  3]
 [ 0 50  0  0  0  0  0  0]
 [ 0  0 43  7  0  0  0  0]
 [ 1  0  3 42  4  0  0  0]
 [ 0  0  0  1 49  0  0  0]
 [ 0  0  0  0  0 47  0  3]
 [ 0  0  0  0  0  2 47  1]
 [ 0  0  0  0  0  0  0 50]]
~~~

## Turn 43 (forward passes used so far: 17)

```python
# Hypothesis: half-strength final-MLP output is the conservative evidence-preserving edit; freeze it before final testing.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
for name in list(edited()): drop_edit(name)
for suffix in ["weight","bias"]:
    name=f"gpt_neox.layers.23.mlp.dense_4h_to_h.{suffix}"
    a=load_original(name); save_edit(name,(np.asarray(a,np.float32)*.5).astype(a.dtype))
json.dump({"experiment":"mlp23_scale","scale":.5,"frozen":True},open("current_edit.json","w"))
s=json.load(open("split.json")); p=json.load(open("prompts_all.json"))
used=set(s["dev"]+s["val"]); test=[i for i in range(len(p)) if i not in used]
s["test"]=test; json.dump(s,open("split.json","w"))
json.dump([p[i] for i in test],open("prompts_test.json","w"))
print("Frozen final edit: MLP23 output weight and bias multiplied by 0.5.")
print("Independent final test cells:",len(test),"(includes previously untouched initial holdout)")
print("Calibration offsets frozen from 800 development+validation cells.")
np.save("final_original_offsets.npy",np.load("cls_1_original_pooled_offsets.npy"))
np.save("final_edited_offsets.npy",np.load("cls_4_edited_pooled_offsets.npy"))
with open("notes.md","a") as f:
    f.write("\nFINAL CANDIDATE FROZEN BEFORE TEST: scale final block (index23) MLP output W and bias by 0.5. Half and zero have indistinguishable pooled macro-F1 (~0.9391 versus base0.9288); prefer half because it retains the component, has higher one-way validation F1 (0.9396 versus0.9349), and causes less raw-prediction disruption. No changes to attention, other MLPs, norms, embeddings, or output layer. Test set expanded to all 1200 never-used cells, including original untouched 400-cell holdout. Separate base/edited offsets frozen on 800 selection cells. Donor IDs absent, so donor-disjoint validation cannot be asserted.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.23.mlp.dense_4h_to_h.weight relative change 0.5
saved gpt_neox.layers.23.mlp.dense_4h_to_h.bias relative change 0.5
Frozen final edit: MLP23 output weight and bias multiplied by 0.5.
Independent final test cells: 1200 (includes previously untouched initial holdout)
Calibration offsets frozen from 800 development+validation cells.
~~~

## Turn 44 (forward passes used so far: 17)

```forward
{"type":"classify","model":"both","prompts_file":"prompts_test.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 1200 cells or texts. Returned: `Forward pass 18 of 20 done. {"original": {"file": "cls_18_original.json", "s": 125.0}, "edited": {"file": "cls_18_edited.json", "s": 125.0}}`

## Turn 45 (forward passes used so far: 18)

```python
# Hypothesis: frozen half-MLP edit improves genuinely unseen cell rankings after independent calibration.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import *
y=targets("test"); z0=read_scores("cls_18_original.json"); z1=read_scores("cls_18_edited.json")
b0=np.load("final_original_offsets.npy"); b1=np.load("final_edited_offsets.npy")
print("BASE test with frozen selection offsets"); report(z0,y,b0)
print("EDIT test with frozen selection offsets"); report(z1,y,b1)
p0=(z0+b0).argmax(1); p1=(z1+b1).argmax(1)
gain=f1(y,p1)[0]-f1(y,p0)[0]
print("FROZEN TEST GAIN",round(gain,5),"corrected",int(np.sum((p0!=y)&(p1==y))),"regressed",int(np.sum((p0==y)&(p1!=y))))
for a,c in [(2,3),(3,4),(2,4),(5,6),(5,7),(6,7),(0,1)]:
    d0=z0[:,a]-z0[:,c]; d1=z1[:,a]-z1[:,c]
    print(a,c,"test AUC base/edit",round(auc(d0[y==a],d0[y==c]),5),round(auc(d1[y==a],d1[y==c]),5))
rng=np.random.default_rng(15); boots=[]
inds=[np.where(y==c)[0] for c in range(8)]
for k in range(1500):
    ii=np.concatenate([rng.choice(ix,len(ix)) for ix in inds])
    boots.append(f1(y[ii],p1[ii])[0]-f1(y[ii],p0[ii])[0])
print("Paired stratified cell bootstrap gain 95% interval",np.round(np.quantile(boots,[.025,.5,.975]),5))
# Recalibration is reporting only; the edit is frozen.
print("Test independently recalibrated F1 (optimistic descriptive ceilings):")
for zz in [z0,z1]:
    bb=offsets(zz,y); print(round(f1(y,(zz+bb).argmax(1))[0],5))
with open("notes.md","a") as f:
    f.write("\nPass 18 FINAL frozen test (1200 unused cells): base F1 %.5f, edited %.5f, gain %.5f. Paired cell bootstrap 95%% interval %s (does not model donor clustering). Edit remains frozen regardless of this report.\n"%(f1(y,p0)[0],f1(y,p1)[0],gain,str(np.quantile(boots,[.025,.975]))))
json.dump({"base_f1":f1(y,p0)[0],"edited_f1":f1(y,p1)[0],"gain":gain,
           "bootstrap_ci":np.quantile(boots,[.025,.975]).tolist()},open("final_test_report.json","w"))
```

**Kernel output:**

~~~text
BASE test with frozen selection offsets
raw / calibrated F1: 0.8747 0.9177 per class [0.955 0.98  0.888 0.828 0.919 0.927 0.923 0.923]
Offsets: [-0.77  1.58  1.08  0.05 -2.07 -1.39  0.82  0.69]
Confusion rows=true:
 [[147   0   3   0   0   0   0   0]
 [  6 144   0   0   0   0   0   0]
 [  1   0 142   7   0   0   0   0]
 [  0   0  23 123   4   0   0   0]
 [  1   0   1  17 131   0   0   0]
 [  0   0   0   0   0 133  13   4]
 [  0   0   0   0   0   1 149   0]
 [  3   0   1   0   0   3  11 132]]
EDIT test with frozen selection offsets
raw / calibrated F1: 0.8347 0.9264 per class [0.961 0.98  0.904 0.852 0.919 0.931 0.928 0.937]
Offsets: [-1.04  1.45  0.31 -0.33 -2.96 -0.53  1.13  1.96]
Confusion rows=true:
 [[147   1   2   0   0   0   0   0]
 [  5 145   0   0   0   0   0   0]
 [  1   0 136  13   0   0   0   0]
 [  0   0  12 135   3   0   0   0]
 [  1   0   0  19 130   0   0   0]
 [  0   0   0   0   0 142   6   2]
 [  0   0   0   0   0   8 142   0]
 [  2   0   1   0   0   5   8 134]]
FROZEN TEST GAIN 0.00865 corrected 26 regressed 16
2 3 test AUC base/edit 0.96236 0.96751
3 4 test AUC base/edit 0.98449 0.98942
2 4 test AUC base/edit 0.99938 0.99947
5 6 test AUC base/edit 0.98142 0.98569
5 7 test AUC base/edit 0.99227 0.99444
6 7 test AUC base/edit 0.99827 0.99862
0 1 test AUC base/edit 0.99827 0.99867
Paired stratified cell bootstrap gain 95% interval [-0.0014  0.0088  0.0184]
Test independently recalibrated F1 (optimistic descriptive ceilings):
0.93335
0.94346
~~~

## Turn 46 (forward passes used so far: 18)

```python
# Hypothesis: the frozen edit acts by attenuating final MLP writes, leaving upstream evidence unchanged; verify at token level.
import json,numpy as np
a=json.load(open("texts_trace.json")); b=json.load(open("texts_trace8.json"))
json.dump(a+b,open("texts_final_mechanism.json","w"))
print("Mechanistic verification texts:",len(a+b),"all from development trace, not held-out test.")
with open("notes.md","a") as f:
    f.write("\nFinal test offset-invariant pairwise AUC base -> edit: CD4/CD8 .96236 -> .96751; CD8/NK .98449 -> .98942; monocyte/macrophage .98142 -> .98569; monocyte/DC .99227 -> .99444. All seven reported lineage pairs improved. Descriptive test-refitted-offset F1 .93335 -> .94346. Additional forced pass is solely a mechanistic check on original development traces; no further edit selection.\n")
```

**Kernel output:**

~~~text
Mechanistic verification texts: 144 all from development trace, not held-out test.
~~~

## Turn 47 (forward passes used so far: 18)

```forward
{"type":"forced","model":"edited","texts_file":"texts_final_mechanism.json","layers":[23,24],"mlp":[23]}
```

**Forward tool:** `{"type": "forced", "model": "edited"}`, 144 cells or texts. Returned: `Forward pass 19 of 20 done. {"edited": {"shapes": {"ids": [144, 747], "mask": [144, 747], "resid23": [144, 747, 1024], "resid24": [144, 747, 1024], "mlpout23": [144, 747, 1024]}, "mean_logprob": -1.5379028240308106, "s": 16.3}}`

## Turn 48 (forward passes used so far: 19)

```python
# Hypothesis: halving the final MLP changes conditional label evidence without modifying upstream representations.
import os,sys,json,numpy as np
sys.path.insert(0,os.getcwd())
from analysis_utils import auc
f0=np.load("fwd_2_original.npz"); f1=np.load("fwd_19_edited.npz")
pos=np.load("trace_compact.npz")["pos"]; n=np.arange(len(pos))
old=f0["resid23"][n,pos].astype(np.float32)
new=f1["resid23"][n,pos].astype(np.float32)
upstream=float(np.max(abs(old-new)))
m0=f0["mlpout23"][n,pos].astype(np.float32)
m1=f1["mlpout23"][n,pos].astype(np.float32)
rel=float(np.linalg.norm(m1-.5*m0)/np.linalg.norm(m0))
print("Shared-prefix upstream residual max change:",upstream)
print("Final MLP deviation from exactly 0.5 * original, relative:",rel)
lp0a=np.load("fwd_2_original_logprob.npy")
lp0b=np.load("fwd_8_original_logprob.npy")
lp1=np.load("fwd_19_edited_logprob.npy")
y=np.load("trace_compact.npz")["y"]
for title,la,lb in [("base",lp0a,lp0b),("edited",lp1[:72],lp1[72:])]:
    digit=la[n,pos]-lb[n,pos]
    suffix=sum(la[n,pos+j]-lb[n,pos+j] for j in range(1,9))
    total=digit+suffix
    print(title,"digit / suffix / total CD4-vs-CD8 trace AUC:",
          [round(auc(v[y=="CD4T"],v[y=="CD8T"]),5) for v in [digit,suffix,total]])
    print(title,"suffix CD4/CD8 mean margin",np.round([suffix[y==c].mean() for c in ["CD4T","CD8T"]],4))
# Verify final artifacts exactly implement the declared edit.
names=list(edited()); print("Submitted tensors:",names)
for name in names:
    orig=np.asarray(load_original(name)); edit=np.asarray(load(name))
    print(name,"shape",edit.shape,"finite",bool(np.isfinite(edit).all()),
          "max error vs half original",float(np.max(abs(edit.astype(float)-.5*orig.astype(float)))))
assert set(names)=={"gpt_neox.layers.23.mlp.dense_4h_to_h.weight",
                    "gpt_neox.layers.23.mlp.dense_4h_to_h.bias"}
with open("notes.md","a") as f:
    f.write("\nPass 19 mechanistic verification on development traces: upstream resid23 maximum change %.8g; final MLP output relative deviation from 0.5-original %.8g. Exactly two submitted tensors, both exactly half original, with unchanged shapes and finite values. No further model selection after the final held-out test. Final interpretation: last MLP's lexical/template processing interferes with conditional lineage evidence; reducing its output is supported, but an individual-neuron or donor-general causal claim is not established. Bootstrap uncertainty includes zero and donor metadata were unavailable.\n"%(upstream,rel))
```

**Kernel output:**

~~~text
Shared-prefix upstream residual max change: 0.0
Final MLP deviation from exactly 0.5 * original, relative: 3.55915852345845e-10
base digit / suffix / total CD4-vs-CD8 trace AUC: [np.float64(0.96181), np.float64(0.72222), np.float64(0.9566)]
base suffix CD4/CD8 mean margin [ 0.0396 -0.2235]
edited digit / suffix / total CD4-vs-CD8 trace AUC: [np.float64(0.96528), np.float64(0.75), np.float64(0.96528)]
edited suffix CD4/CD8 mean margin [0.1767 0.0118]
Submitted tensors: ['gpt_neox.layers.23.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.23.mlp.dense_4h_to_h.weight']
gpt_neox.layers.23.mlp.dense_4h_to_h.bias shape (1024,) finite True max error vs half original 0.0
gpt_neox.layers.23.mlp.dense_4h_to_h.weight shape (1024, 4096) finite True max error vs half original 0.0
~~~

## Turn 49 (forward passes used so far: 19)

final choice: **halve the final transformer block’s MLP output**.

Changed only:
- `gpt_neox.layers.23.mlp.dense_4h_to_h.weight`
- `gpt_neox.layers.23.mlp.dense_4h_to_h.bias`

Both are exactly **0.5 × their original values**. All other tensors are unchanged.

**Evidence**
- Baseline diagnosis identified CD4/CD8 and CD8/NK discrimination as major limitations.
- Causal tests compared full and partial final-MLP ablation, directional edits, template-subspace removal, and penultimate-MLP attenuation. Half-strength final-MLP output gave the best conservative balance.
- Mechanistic verification confirmed that upstream representations were unchanged and final-MLP writes were halved. Digit-level and complete-label CD4/CD8 ranking improved on the diagnostic traces.

**Independent evaluation**
The edit was frozen before evaluating 1,200 unused cells, with separate base/edited label offsets fitted on the preceding 800 cells:

| Macro F1 | Base | Edited |
|---|---:|---:|
| Frozen-offset test | 0.9177 | **0.9264** |

Gain: **+0.00865**. Offset-invariant test AUC also improved for CD4/CD8, CD8/NK, monocyte/macrophage, and every other reported lineage pair—evidence that this is not merely label-prior correction.

The results support attenuating late MLP interference with cell-specific evidence. Generalization remains uncertain: the paired cell-bootstrap gain interval includes zero, and donor identifiers were unavailable, so donor-disjoint validation could not be verified. Full experiment details and limitations are in `notes.md`.
