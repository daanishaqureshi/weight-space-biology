# Session log: the layer-16 session (layers 0 to 16 only)
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

(empty reply: the API returned no text this turn)

## Turn 2 (forward passes used so far: 0)

```python
# Hypothesis: baseline NK confusions and intermediate MLP contrasts will reveal a selective, editable NK-recognition mechanism.
import os, json, numpy as np
print("Files:", os.listdir("."))
print("Tensors:", len(NAMES))
print("\n".join(NAMES[:22]))
cells=[json.loads(x) for x in open("practice_cells.jsonl")]
prompts=json.load(open("prompts_all.json"))
print("Cell keys:", list(cells[0]), "Counts:", {t:sum(c["t"]==t for c in cells) for t in sorted(set(c["t"] for c in cells))})
print("Example:", str(cells[0])[:330])
print("Prompt ending:", prompts[0][-180:])
labels=["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]
types=["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"]
rng=np.random.default_rng(812)
dev=[]; hold=[]
for t in types:
    idx=np.array([i for i,c in enumerate(cells) if c["t"]==t])
    rng.shuffle(idx)
    dev.extend(idx[:min(32,len(idx)//2)].tolist())
    hold.extend(idx[min(32,len(idx)//2):min(32,len(idx)//2)+min(48,len(idx)//2)].tolist())
json.dump(dev,open("dev_indices.json","w"))
json.dump(hold,open("hold_indices.json","w"))
json.dump([prompts[i] for i in dev],open("dev_prompts.json","w"))
json.dump([prompts[i] for i in hold],open("hold_prompts.json","w"))
json.dump(labels,open("labels.json","w"))
json.dump(types,open("types.json","w"))
open("notes.md","w").write("# NK circuit editing\n\nGoal: suppress NK recognition while preserving seven other labels. Only blocks 0--16 may change.\n\nPlan: baseline confusion analysis; inspect intermediate MLP output contrasts; causally intervene on identified directions; compare several strengths; evaluate on disjoint held-out cells. Donor IDs will be respected if available; otherwise donor-level splitting cannot be certified from the provided fields.\n\nDevelopment indices and held-out indices saved separately, with fixed stratified sampling seed 812. Held-out cells will not be used to derive edit directions.\n")
print("Development/holdout sizes:",len(dev),len(hold))
```

**Kernel output:**

~~~text
Files: ['labels.json', 'tokenizer.json', 'edited', 'practice_cells.jsonl', 'prompts_all.json']
Tensors: 292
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
Cell keys: ['s', 'n', 't'] Counts: {'B': 250, 'CD4T': 250, 'CD8T': 250, 'DC': 250, 'Macrophage': 250, 'Monocyte': 250, 'NK': 250, 'Plasma': 250}
Example: {'s': 'S100A8 FTL S100A9 MT-CO1 MT-CO2 TPT1 FOS EEF1A1 MT-ND4 MT-ATP6 LYZ MT-CO3 TMSB4X ACTB RPL39 S100A4 RPL41 RPS24 MT-ND3 TMSB10 B2M RPLP1 FTH1 RPL18A RPS8 RPL10 RPL34 RPS14 RPS29 SAT1 RPL13 MT-ND1 DUSP1 MT-CYB HLA-B S100A6 RPL28 RPL37 RPL26 RPL32 RPS27A CTSS MALAT1 RPS11 RPS13 RPS18 VIM MT-ND2 NEAT1 RPL21 RPL27 H3-3A RPS23 R
Prompt ending: R1 SARAF PFDN5 CAPZA1 ATP6AP2 YBX1 ARPC1B TALDO1 CALM2 RPL24 ZFAS1 BTF3 RPL31 ARPC3 ATP6V0E1 ATP6V0C VSIG4 EEF2 ATP5MC2 DAZAP2 ANXA2.
The cell type corresponding to these genes is:
Development/holdout sizes: 256 384
~~~

## Turn 3 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 256 cells or texts. Returned: `Forward pass 1 of 15 done. {"original": {"file": "cls_1_original.json", "s": 28.1}}`

## Turn 4 (forward passes used so far: 1)

```python
# Hypothesis: NK is initially distinguished from cytotoxic T cells, and its distinguishing signal is present in editable mid-to-late MLP outputs.
import json, numpy as np
cells=[json.loads(x) for x in open("practice_cells.jsonl")]
dev=json.load(open("dev_indices.json")); types=json.load(open("types.json"))
raw=json.load(open("cls_1_original.json"))
print("Classification file type:",type(raw).__name__)
if isinstance(raw,dict): print("Keys:",list(raw))
a=np.asarray(raw if isinstance(raw,list) else raw.get("scores",raw.get("logprobs")))
np.save("baseline_dev.npy",a)
y=np.array([types.index(cells[i]["t"]) for i in dev])
p=a.argmax(1); cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
print("Order:",types,"\nConfusion:\n",cm)
keep=y!=4
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Baseline NK recall:",np.mean(p[y==4]==4),"Other macro F1:",np.mean(f1))
print("NK winning margin quantiles:",np.quantile(a[y==4,4]-np.max(np.delete(a[y==4],4,axis=1),axis=1),[0,.25,.5,.75,1]))
probe=[]
for k in range(8):
    candidates=np.where(y==k)[0]
    # Sample without conditioning on correct baseline answers.
    probe.extend(candidates[:8].tolist())
json.dump(probe,open("probe_dev_rows.json","w"))
prompts=json.load(open("dev_prompts.json"))
json.dump([prompts[i] for i in probe],open("probe_texts.json","w"))
with open("notes.md","a") as f:
    f.write("\nProvided data have only s,n,t: donor identities unavailable. Cell-disjoint holdout is used; cannot assert donor-disjoint practice subsets.\n")
    f.write(f"\nBaseline development NK recall {np.mean(p[y==4]==4):.4f}, other-type macro F1 {np.mean(f1):.4f}. Confusion matrix in type order {types}:\n{cm}\n")
```

**Kernel output:**

~~~text
Classification file type: list
Order: ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC'] 
Confusion:
 [[32  0  0  0  0  0  0  0]
 [ 4 28  0  0  0  0  0  0]
 [ 0  0 24  6  2  0  0  0]
 [ 0  0  4 24  4  0  0  0]
 [ 1  0  0  1 30  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 1  0  0  0  0  4  3 24]]
Baseline NK recall: 0.9375 Other macro F1: 0.8543186738085501
NK winning margin quantiles: [-1.9103  2.2577  3.4189  5.0612  6.9287]
~~~

## Turn 5 (forward passes used so far: 1)

```forward
{"type":"forced","model":"original","texts_file":"probe_texts.json","layers":[8,12,16,17],"mlp":[7,11,15,16]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 64 cells or texts. Returned: `Forward pass 2 of 15 done. {"original": {"shapes": {"ids": [64, 781], "mask": [64, 781], "resid8": [64, 781, 1024], "resid12": [64, 781, 1024], "resid16": [64, 781, 1024], "resid17": [64, 781, 1024], "mlpout7": [64, 781, 1024], "mlpout11": [64, 781, 1024], "mlpout15": [64, 781, 1024], "mlpout16": [64, 781, 1024]}, "mean_logprob": -1.476584555845358, "s": 8.8}}`

## Turn 6 (forward passes used so far: 2)

```python
# Hypothesis: a late editable MLP emits a low-dimensional NK-vs-T-cell signal, separable from the other seven class contrasts.
import numpy as np,json,os,gc
z=np.load("fwd_2_original.npz")
mask=z["mask"]; ends=np.array([np.flatnonzero(m)[-1] for m in mask])
rows=np.arange(len(ends)); ys=np.repeat(np.arange(8),8)
out={}
for key in z.files:
    if key.startswith(("resid","mlpout")):
        x=z[key]
        out[key]=x[rows,ends].astype(np.float32)
        out[key+"_tail"]=np.stack([x[rows,ends-j].astype(np.float32) for j in range(12)],axis=1)
        del x; gc.collect()
np.savez("probe_endpoints.npz",y=ys,**out)
print("Endpoint vector norms and NK/CD8 contrasts:")
for key,x in out.items():
    if key.endswith("tail"): continue
    means=np.stack([x[ys==k].mean(0) for k in range(8)])
    d=means[4]-means[3]; u=d/np.linalg.norm(d)
    s=(x-means[3])@u
    cm=np.array([s[ys==k].mean() for k in range(8)])
    sd=np.array([s[ys==k].std() for k in range(8)])
    print(key,"mean norm",round(np.linalg.norm(x,axis=1).mean(),2),"contrast",round(np.linalg.norm(d),2),
          "class projection means",np.round(cm,2),"sds",np.round(sd,2))
    if key.startswith("mlpout"):
        # Protect other-class differences, not individual examples: deterministic orthogonal projection.
        non=np.array([0,1,2,3,5,6,7])
        background=means[non]-means[3]
        _,ss,vh=np.linalg.svd(background,full_matrices=False)
        q=vh[ss>1e-5]
        dp=d-q.T@(q@d)
        v=dp/np.linalg.norm(dp)
        sp=(x-means[3])@v
        print(" protected contrast",round(np.linalg.norm(dp),2),
              "class mean",np.round([sp[ys==k].mean() for k in range(8)],2),
              "sd",np.round([sp[ys==k].std() for k in range(8)],2))
print("MLP shape:",load_original("gpt_neox.layers.16.mlp.dense_4h_to_h.weight").shape)
with open("notes.md","a") as f:
    f.write("\nForced original activations collected at residual boundaries 8,12,16,17 and MLP outputs 7,11,15,16, on 8 cells/class from development only. Analyze final prompt token; contrasts are NK minus CD8. Candidate readers are contrast vectors orthogonalized against seven non-NK class-mean differences, so those means are protected by construction. This is closed-form projection, not loss fitting.\n")
```

**Kernel output:**

~~~text
Endpoint vector norms and NK/CD8 contrasts:
resid8 mean norm 21.25 contrast 0.92 class projection means [0.46 1.1  0.55 0.   0.92 1.41 1.74 1.22] sds [0.72 0.65 0.72 0.1  0.73 0.48 0.12 0.61]
resid12 mean norm 20.15 contrast 2.06 class projection means [1.16 2.09 1.1  0.   2.06 2.38 2.51 1.84] sds [1.1  1.2  1.48 0.56 1.52 0.88 0.47 1.34]
resid16 mean norm 21.22 contrast 3.7 class projection means [ 2.96  4.81  0.52 -0.    3.7   3.49  4.06  4.51] sds [0.86 1.09 1.29 0.91 1.02 0.77 0.87 0.44]
resid17 mean norm 24.1 contrast 6.32 class projection means [ 5.04  6.91 -0.41  0.    6.32  5.57  7.9   7.66] sds [1.1  1.1  1.14 2.03 1.32 0.96 0.78 0.56]
mlpout7 mean norm 8.34 contrast 0.53 class projection means [0.3  0.7  0.36 0.   0.53 0.87 1.02 0.72] sds [0.42 0.44 0.41 0.04 0.42 0.3  0.06 0.37]
 protected contrast 0.18 class mean [0.   0.   0.   0.   0.18 0.   0.   0.  ] sd [0.08 0.04 0.04 0.08 0.01 0.03 0.05 0.06]
mlpout11 mean norm 9.41 contrast 1.32 class projection means [0.85 1.84 0.77 0.   1.32 2.08 2.45 1.77] sds [1.06 0.98 1.03 0.12 1.13 0.79 0.19 0.93]
 protected contrast 0.45 class mean [-0.   -0.   -0.    0.    0.45 -0.   -0.   -0.  ] sd [0.15 0.15 0.18 0.17 0.24 0.19 0.2  0.13]
mlpout15 mean norm 10.09 contrast 2.03 class projection means [ 1.81  2.81  0.24 -0.    2.03  2.39  2.04  2.72] sds [0.47 0.6  0.56 0.45 0.55 0.51 0.66 0.32]
 protected contrast 1.31 class mean [-0.   -0.   -0.    0.    1.31 -0.   -0.   -0.  ] sd [0.25 0.31 0.46 0.44 0.5  0.32 0.44 0.34]
mlpout16 mean norm 11.69 contrast 2.38 class projection means [1.7  3.   0.3  0.   2.38 2.41 2.89 2.9 ] sds [0.42 0.8  0.71 0.46 0.62 0.44 0.52 0.35]
 protected contrast 1.75 class mean [0.   0.   0.   0.   1.75 0.   0.   0.  ] sd [0.26 0.39 0.7  0.53 0.56 0.28 0.37 0.29]
MLP shape: (1024, 4096)
~~~

## Turn 7 (forward passes used so far: 2)

```forward
{"type":"forced","model":"original","texts_file":"dev_prompts.json","layers":[17],"mlp":[16]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 256 cells or texts. Returned: `Forward pass 3 of 15 done. {"original": {"shapes": {"ids": [256, 781], "mask": [256, 781], "resid17": [256, 781, 1024], "mlpout16": [256, 781, 1024]}, "mean_logprob": -1.4797800534117818, "s": 28.4}}`

## Turn 8 (forward passes used so far: 3)

```python
# Hypothesis: block 16 contains an NK-specific output direction that can drive a rank-one counterfactual edit while protecting non-NK and gene-token activity.
import numpy as np,json,gc
z=np.load("fwd_3_original.npz"); mask=z["mask"]
ends=np.array([np.flatnonzero(m)[-1] for m in mask]); rows=np.arange(len(ends))
cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json")); types=json.load(open("types.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev])
x=z["mlpout16"]
last=x[rows,ends].astype(np.float32)
tail=np.stack([x[rows,ends-j].astype(np.float32) for j in range(12)],axis=1)
# Background token controls, drawn across gene lists, independently of label.
bg=np.concatenate([x[i,np.linspace(50,ends[i]-15,24).astype(int)].astype(np.float32) for i in rows],axis=0)
np.savez("dev_mlp16_stats.npz",last=last,tail=tail,bg=bg,y=y)
del x;gc.collect()
x=z["resid17"]; r=x[rows,ends].astype(np.float32); del x;gc.collect()
np.save("dev_resid17.npy",r)
means=np.stack([last[y==k].mean(0) for k in range(8)])
rm=np.stack([r[y==k].mean(0) for k in range(8)])
non=[0,1,2,3,5,6,7]
# Background top PCs obtained from uncentered covariance, not a learned predictor.
ev,evec=np.linalg.eigh(bg.T@bg/len(bg))
for npc in [0,4,12,24,48]:
    protect=np.concatenate([means[non],evec[:,-npc:].T] if npc else [means[non]],axis=0)
    _,ss,vh=np.linalg.svd(protect,full_matrices=False); q=vh[ss>1e-5]
    d=means[4]-means[3]; u=d-q.T@(q@d); u/=np.linalg.norm(u)
    s=last@u; gain=s[y==4].mean()
    print("PCs",npc,"NK amplitude",round(float(gain),3),"class SD",np.round([s[y==k].std() for k in range(8)],3),
          "bg rms",round(float(np.sqrt(np.mean((bg@u)**2))),3),
          "tail means",np.round((tail@u).mean(0),2))
# Pick modest token-background protection independent of any edited evaluation.
npc=12
protect=np.concatenate([means[non],evec[:,-npc:].T],axis=0)
_,ss,vh=np.linalg.svd(protect,full_matrices=False); q=vh[ss>1e-5]
u=(means[4]-means[3]); u=u-q.T@(q@u); u/=np.linalg.norm(u)
gain=float(means[4]@u)
# Counterfactual writer replaces the mean NK-vs-CD8 residual component at boundary 17.
writer=(rm[4]-rm[3])/gain
np.savez("rank1_candidate.npz",reader=u,writer=writer,gain=gain,mlp_means=means,resid_means=rm)
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32); b=load_original(prefix+".bias").astype(np.float32)
alpha=1.
save_edit(prefix+".weight",w-alpha*np.outer(writer,u@w))
save_edit(prefix+".bias",b-alpha*writer*(u@b))
print("Edit: block16 MLP rank1 alpha",alpha,"relative weight change",float(np.linalg.norm(np.outer(writer,u@w))/np.linalg.norm(w)))
with open("notes.md","a") as f:
    f.write("\nLocalization: protected NK contrast norms rise from 0.18 (MLP7), 0.45 (MLP11), 1.31 (MLP15) to 1.75 (MLP16) on initial probe. Residual NK/CD8 contrast grows from 3.70 at boundary16 to 6.32 at boundary17. Collected block16 MLP and residual17 endpoints on all development cells.\n")
    f.write("\nCausal candidate: rank-one block16 MLP output edit. Reader is NK-minus-CD8 MLP contrast projected orthogonal to seven non-NK output means and 12 leading background-token PCs. Writer is boundary17 NK-minus-CD8 residual mean divided by NK reader response. Modify W -> W-alpha*writer*(reader^T W) and b analogously. Alpha=1 removes the mean NK-vs-CD8 component at the final prompt token, with zero mean intervention for each other class at that token. Entire network still executes normally; no token-specific runtime intervention.\n")
```

**Kernel output:**

~~~text
PCs 0 NK amplitude 1.644 class SD [0.356 0.242 0.585 0.591 0.588 0.247 0.28  0.324] bg rms 0.941 tail means [ 0.21 -0.75 -0.56 -0.46 -0.56 -1.02 -0.7  -1.1  -0.92 -1.48 -0.23 -1.5 ]
PCs 4 NK amplitude 1.612 class SD [0.355 0.24  0.581 0.584 0.576 0.255 0.286 0.324] bg rms 0.427 tail means [ 0.2   0.07  0.08  0.18 -0.08 -0.39  0.12 -0.47 -0.35 -0.82 -0.27 -0.15]
PCs 12 NK amplitude 1.578 class SD [0.333 0.225 0.553 0.559 0.556 0.24  0.268 0.303] bg rms 0.37 tail means [ 0.2   0.18  0.21  0.21 -0.02 -0.31  0.11 -0.54 -0.33 -1.06 -0.16 -0.29]
PCs 24 NK amplitude 1.514 class SD [0.327 0.225 0.529 0.529 0.53  0.216 0.269 0.297] bg rms 0.302 tail means [ 0.19  0.48  0.46  0.45  0.04 -0.    0.49 -0.12 -0.04 -0.73 -0.21 -0.12]
PCs 48 NK amplitude 1.438 class SD [0.302 0.226 0.503 0.486 0.502 0.185 0.246 0.278] bg rms 0.246 tail means [ 0.18  0.33  0.36  0.36 -0.16  0.01  0.34 -0.21 -0.18 -0.76 -0.22 -0.12]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.15603822469711304
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.2201022207736969
Edit: block16 MLP rank1 alpha 1.0 relative weight change 0.15603822469711304
~~~

## Turn 9 (forward passes used so far: 3)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 4 of 15 done. {"edited": {"file": "cls_4_edited.json", "s": 27.9}}`

## Turn 10 (forward passes used so far: 4)

```python
# Hypothesis: removing the block16 NK component causally suppresses NK recognition, with strength-dependent effects concentrated in cytotoxic-cell confusions.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev])
a=np.asarray(json.load(open("cls_4_edited.json"))); base=np.load("baseline_dev.npy")
p=a.argmax(1); cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
keep=y!=4
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Alpha1 confusion:\n",cm)
print("NK recall",np.mean(p[y==4]==4),"Other F1",np.mean(f1),"class F1",np.round(f1,3))
print("Changes per class:",[int(np.sum((p!=base.argmax(1))&(y==k))) for k in range(8)])
print("NK relative-score change by class:",np.round([(a[:,4]-a[:,3]-base[:,4]+base[:,3])[y==k].mean() for k in range(8)],2))
with open("notes.md","a") as f: f.write(f"\nCausal alpha1 block16 edit: NK recall {np.mean(p[y==4]==4):.4f}, other F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
# Stronger intervention computed from exactly the same direction, always from original weights.
c=np.load("rank1_candidate.npz"); u=c["reader"]; v=c["writer"]; alpha=2.
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32); b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
print("Next alpha:",alpha)
```

**Kernel output:**

~~~text
Alpha1 confusion:
 [[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 25  6  1  0  0  0]
 [ 0  0  4 27  1  0  0  0]
 [ 1  0  0 27  4  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 1  0  0  0  0  2  3 26]]
NK recall 0.125 Other F1 0.8745592126155667 class F1 [0.925 0.951 0.806 0.831 0.873 0.839 0.897]
Changes per class: [1, 1, 3, 3, 26, 0, 0, 2]
NK relative-score change by class: [ 0.18  0.03  0.25  0.14 -4.87  0.13  0.08  0.38]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.3120764493942261
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.4402044415473938
Next alpha: 2.0
~~~

## Turn 11 (forward passes used so far: 4)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 5 of 15 done. {"edited": {"file": "cls_5_edited.json", "s": 27.9}}`

## Turn 12 (forward passes used so far: 5)

```python
# Hypothesis: a strength sweep will identify whether NK suppression saturates before significant impairment of non-NK classification.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev]); keep=y!=4
a=np.asarray(json.load(open("cls_5_edited.json"))); base=np.load("baseline_dev.npy"); p=a.argmax(1)
cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Alpha2 confusion:\n",cm)
print("NK recall",np.mean(p[y==4]==4),"other F1",np.mean(f1),"class F1",np.round(f1,3))
print("NK relative-score changes:",np.round([(a[:,4]-a[:,3]-base[:,4]+base[:,3])[y==k].mean() for k in range(8)],2))
with open("notes.md","a") as f: f.write(f"\nCausal alpha2 block16 edit: NK recall {np.mean(p[y==4]==4):.4f}, other F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
c=np.load("rank1_candidate.npz"); u=c["reader"]; v=c["writer"]; alpha=1.5
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32); b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
print("Next alpha:",alpha)
```

**Kernel output:**

~~~text
Alpha2 confusion:
 [[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 23  6  3  0  0  0]
 [ 0  0  1 25  6  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  7 25  0]
 [ 2  0  0  0  0  2  3 25]]
NK recall 0.0 other F1 0.860175562891248 class F1 [0.912 0.951 0.807 0.794 0.861 0.82  0.877]
NK relative-score changes: [ 0.29  0.    0.51  0.25 -8.54  0.33  0.18  0.64]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.23405736684799194
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.33015331625938416
Next alpha: 1.5
~~~

## Turn 13 (forward passes used so far: 5)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 6 of 15 done. {"edited": {"file": "cls_6_edited.json", "s": 27.9}}`

## Turn 14 (forward passes used so far: 6)

```python
# Hypothesis: intermediate strength preserves the seven-class function, while protecting high-variance non-NK directions may reduce unwanted NK hallucinations.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev]); keep=y!=4
a=np.asarray(json.load(open("cls_6_edited.json"))); p=a.argmax(1)
cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Alpha1.5 confusion:\n",cm)
print("NK recall",np.mean(p[y==4]==4),"other F1",np.mean(f1))
with open("notes.md","a") as f: f.write(f"\nCausal alpha1.5 block16 edit: NK recall {np.mean(p[y==4]==4):.4f}, other F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
st=np.load("dev_mlp16_stats.npz"); x=st["last"]; bg=st["bg"]
means=np.stack([x[y==k].mean(0) for k in range(8)]); non=[0,1,2,3,5,6,7]
_,ev=np.linalg.eigh(bg.T@bg/len(bg))
baseprotect=np.concatenate([means[non],ev[:,-12:].T])
_,ss,vh=np.linalg.svd(baseprotect,full_matrices=False); q=vh[ss>1e-5]
d=means[4]-means[3]; dp=d-q.T@(q@d)
xc=x[keep]-means[y[keep]]
xc=xc-(xc@q.T)@q
_,sv,vp=np.linalg.svd(xc,full_matrices=False)
print("Projecting non-NK variability PCs:")
for n in [0,1,2,4,8,12,20,32]:
    u=dp-vp[:n].T@(vp[:n]@dp)
    u/=np.linalg.norm(u); gain=means[4]@u
    s=x@u/gain
    print(n,"gain",round(float(gain),3),"NK quantile",np.round(np.quantile(s[y==4],[0,.1,.5,.9,1]),2),
          "nonNK rms",round(float(np.sqrt(np.mean(s[keep]**2))),3),"nonNK extremes",np.round(np.quantile(s[keep],[0,.05,.95,1]),2))
# A modest four-PC protection is a prespecified mechanistic alternative to the original reader.
u=dp-vp[:4].T@(vp[:4]@dp);u/=np.linalg.norm(u)
c=np.load("rank1_candidate.npz"); rm=c["resid_means"]; gain=means[4]@u; v=(rm[4]-rm[3])/gain
np.savez("rank1_pc4_candidate.npz",reader=u,writer=v,gain=gain)
alpha=2.
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32); b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
with open("notes.md","a") as f:
    f.write("\nTest mechanistic reader refinement: project out four leading within-nonNK MLP variability PCs, in addition to seven class means and 12 background PCs. Reader becomes less sensitive to non-NK cell variation. No iterative optimization, gradient, or model computation; PCA of observed activations only. Test alpha2, same NK-to-CD8 writer.\n")
```

**Kernel output:**

~~~text
Alpha1.5 confusion:
 [[31  0  1  0  0  0  0  0]
 [ 3 29  0  0  0  0  0  0]
 [ 0  0 24  6  2  0  0  0]
 [ 0  0  2 27  3  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  7 25  0]
 [ 2  0  0  0  0  2  3 25]]
NK recall 0.0 other F1 0.866412736504489
Projecting non-NK variability PCs:
0 gain 1.578 NK quantile [0.15 0.46 1.09 1.33 1.53] nonNK rms 0.24 nonNK extremes [-0.7  -0.32  0.4   0.9 ]
1 gain 1.565 NK quantile [0.16 0.45 1.09 1.34 1.62] nonNK rms 0.233 nonNK extremes [-0.68 -0.34  0.38  0.78]
2 gain 1.548 NK quantile [0.18 0.58 1.03 1.32 1.72] nonNK rms 0.226 nonNK extremes [-0.66 -0.38  0.38  0.72]
4 gain 1.407 NK quantile [-0.12  0.44  0.99  1.45  1.72] nonNK rms 0.191 nonNK extremes [-0.58 -0.33  0.34  0.55]
8 gain 1.31 NK quantile [-0.05  0.47  1.04  1.45  1.59] nonNK rms 0.18 nonNK extremes [-0.59 -0.29  0.33  0.5 ]
12 gain 1.158 NK quantile [0.18 0.58 1.01 1.42 1.5 ] nonNK rms 0.162 nonNK extremes [-0.47 -0.27  0.27  0.57]
20 gain 0.883 NK quantile [0.4  0.65 1.03 1.4  1.62] nonNK rms 0.14 nonNK extremes [-0.39 -0.23  0.2   0.59]
32 gain 0.718 NK quantile [0.48 0.64 1.   1.45 1.61] nonNK rms 0.111 nonNK extremes [-0.29 -0.19  0.17  0.35]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.35579437017440796
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.4767512083053589
~~~

## Turn 15 (forward passes used so far: 6)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 7 of 15 done. {"edited": {"file": "cls_7_edited.json", "s": 27.9}}`

## Turn 16 (forward passes used so far: 7)

```python
# Hypothesis: suppression from the NK reader should exceed that from an equally sized unrelated direction, and refinements must preserve generalization.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev]); keep=y!=4
a=np.asarray(json.load(open("cls_7_edited.json"))); p=a.argmax(1); cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("PC4 alpha2 confusion:\n",cm)
print("NK recall",np.mean(p[y==4]==4),"other F1",np.mean(f1))
with open("notes.md","a") as f: f.write(f"\nPC4-reader alpha2: NK recall {np.mean(p[y==4]==4):.4f}, other F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
# Unrelated-direction negative control with identical writer and matched update Frobenius norm.
c=np.load("rank1_candidate.npz"); u=c["reader"]; v=c["writer"]
st=np.load("dev_mlp16_stats.npz");x=st["last"]; bg=st["bg"]
means=np.stack([x[y==k].mean(0) for k in range(8)])
_,ev=np.linalg.eigh(bg.T@bg/len(bg))
protect=np.concatenate([means,ev[:,-12:].T])
_,ss,vh=np.linalg.svd(protect,full_matrices=False); q=vh[ss>1e-5]
rng=np.random.default_rng(44); ur=rng.standard_normal(1024); ur=ur-q.T@(q@ur);ur/=np.linalg.norm(ur)
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32);b=load_original(prefix+".bias").astype(np.float32)
ur=ur*(np.linalg.norm(u@w)/np.linalg.norm(ur@w))
alpha=1.5
save_edit(prefix+".weight",w-alpha*np.outer(v,ur@w))
save_edit(prefix+".bias",b-alpha*v*(ur@b))
np.savez("random_control.npz",reader=ur,writer=v)
print("Random-reader NK mean response",float(means[4]@ur),"Frobenius norm matched at alpha",alpha)
# Separate tuning validation, untouched final holdout remains separate.
hold=json.load(open("hold_indices.json")); used=set(dev+hold); val=[]
for t in types:
    inds=[i for i,c in enumerate(cells) if c["t"]==t and i not in used]
    rng.shuffle(inds); val.extend(inds[:32])
prompts=json.load(open("prompts_all.json"))
json.dump(val,open("validation_indices.json","w"));json.dump([prompts[i] for i in val],open("validation_prompts.json","w"))
with open("notes.md","a") as f:
    f.write("\nNegative-control intervention: same boundary17 counterfactual writer, deterministic random reader orthogonal to all eight class means and background PCs. Match weight-update Frobenius norm to original-reader alpha1.5. Also reserve a separate 256-cell validation set (not used to derive directions), distinct from final 384-cell holdout.\n")
```

**Kernel output:**

~~~text
PC4 alpha2 confusion:
 [[31  0  1  0  0  0  0  0]
 [ 4 28  0  0  0  0  0  0]
 [ 0  0 23  6  3  0  0  0]
 [ 0  0  2 27  3  0  0  0]
 [ 1  0  0 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  5 27  0]
 [ 3  0  1  0  0  3  3 22]]
NK recall 0.0 other F1 0.8535249964776275
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.23405733704566956
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.3293514847755432
Random-reader NK mean response 8.685440699984781e-09 Frobenius norm matched at alpha 1.5
~~~

## Turn 17 (forward passes used so far: 7)

```forward
{"type":"classify","model":"edited","prompts_file":"dev_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 8 of 15 done. {"edited": {"file": "cls_8_edited.json", "s": 27.9}}`

## Turn 18 (forward passes used so far: 8)

```python
# Hypothesis: the matched random-direction control will not erase NK recognition; the targeted alpha1.5 edit should generalize to unused validation cells.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; dev=json.load(open("dev_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in dev]); keep=y!=4
a=np.asarray(json.load(open("cls_8_edited.json"))); p=a.argmax(1); cm=np.zeros((8,8),int); np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Random control confusion:\n",cm)
print("NK recall",np.mean(p[y==4]==4),"other F1",np.mean(f1))
with open("notes.md","a") as f: f.write(f"\nMatched random-reader negative control: NK recall {np.mean(p[y==4]==4):.4f}, other F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
c=np.load("rank1_candidate.npz"); u=c["reader"]; v=c["writer"]; alpha=1.5
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32);b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
json.dump({"candidate":"rank1_candidate.npz","alpha":alpha},open("current_edit.json","w"))
print("Restored original reader alpha1.5 for validation.")
```

**Kernel output:**

~~~text
Random control confusion:
 [[32  0  0  0  0  0  0  0]
 [ 5 27  0  0  0  0  0  0]
 [ 0  0 25  5  2  0  0  0]
 [ 0  0  4 27  1  0  0  0]
 [ 1  0  0  1 30  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0  6 26  0]
 [ 2  0  0  0  0  3  3 24]]
NK recall 0.9375 other F1 0.8624354949733178
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.23405736684799194
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.33015331625938416
Restored original reader alpha1.5 for validation.
~~~

## Turn 19 (forward passes used so far: 8)

```forward
{"type":"classify","model":"both","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 256 cells or texts. Returned: `Forward pass 9 of 15 done. {"original": {"file": "cls_9_original.json", "s": 28.0}, "edited": {"file": "cls_9_edited.json", "s": 28.0}}`

## Turn 20 (forward passes used so far: 9)

```python
# Hypothesis: the mechanistic rank-one edit generalizes beyond direction-estimation cells without a broad loss of seven-class discrimination.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")]; ix=json.load(open("validation_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in ix]); keep=y!=4
mats={}
for model in ["original","edited"]:
    a=np.asarray(json.load(open(f"cls_9_{model}.json")));mats[model]=a;p=a.argmax(1)
    cm=np.zeros((8,8),int);np.add.at(cm,(y,p),1)
    f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
    print(model,"NK",np.mean(p[y==4]==4),"F1",np.mean(f1),"\n",cm)
    with open("notes.md","a") as f:f.write(f"\nValidation {model} (targeted alpha1.5 for edited): NK {np.mean(p[y==4]==4):.4f}, F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
a=mats["edited"];b=mats["original"]
print("Validation NK margin range original/edited:",
      np.round(np.quantile(b[y==4,4]-np.max(np.delete(b[y==4],4,axis=1),axis=1),[0,.25,.5,.75,1]),2),
      np.round(np.quantile(a[y==4,4]-np.max(np.delete(a[y==4],4,axis=1),axis=1),[0,.25,.5,.75,1]),2))
print("Prediction agreement nonNK:",np.mean(a.argmax(1)[keep]==b.argmax(1)[keep]))
# Test alpha1.25, near the smallest development strength that fully suppresses NK.
c=np.load("rank1_candidate.npz");u=c["reader"];v=c["writer"];alpha=1.25
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32);bias=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",bias-alpha*v*(u@bias))
json.dump({"candidate":"rank1_candidate.npz","alpha":alpha},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
original NK 1.0 F1 0.8676288271058983 
 [[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 28  3  1  0  0  0]
 [ 0  0  4 25  3  0  0  0]
 [ 0  0  0  0 32  0  0  0]
 [ 0  0  0  0  0 32  0  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  2  1 27]]
edited NK 0.0 F1 0.8661683941486683 
 [[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 27  3  2  0  0  0]
 [ 0  0  3 26  3  0  0  0]
 [ 0  0  1 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]
Validation NK margin range original/edited: [0.18 3.36 4.11 5.68 7.23] [-7.2  -3.99 -3.06 -1.99 -0.42]
Prediction agreement nonNK: 0.9508928571428571
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.1950477808713913
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.2751277685165405
~~~

## Turn 21 (forward passes used so far: 9)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 10 of 15 done. {"edited": {"file": "cls_10_edited.json", "s": 27.9}}`

## Turn 22 (forward passes used so far: 10)

```python
# Hypothesis: alpha1.25 may be sufficient, but alpha2 provides a safety-margin comparison before the final strength is frozen.
import json,numpy as np
types=json.load(open("types.json")); cells=[json.loads(x) for x in open("practice_cells.jsonl")];ix=json.load(open("validation_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in ix]);keep=y!=4
a=np.asarray(json.load(open("cls_10_edited.json")));p=a.argmax(1);cm=np.zeros((8,8),int);np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Validation alpha1.25 NK",np.mean(p[y==4]==4),"F1",np.mean(f1),"\n",cm)
with open("notes.md","a") as f:f.write(f"\nValidation alpha1.25: NK {np.mean(p[y==4]==4):.4f}, F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
c=np.load("rank1_candidate.npz");u=c["reader"];v=c["writer"];alpha=2.
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32);b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
json.dump({"candidate":"rank1_candidate.npz","alpha":alpha},open("current_edit.json","w"))
```

**Kernel output:**

~~~text
Validation alpha1.25 NK 0.0625 F1 0.8738528203781765 
 [[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 29  3  0  0  0  0]
 [ 0  0  3 27  2  0  0  0]
 [ 0  0  0 30  2  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.3120764493942261
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.4402044415473938
~~~

## Turn 23 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","prompts_file":"validation_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 256 cells or texts. Returned: `Forward pass 11 of 15 done. {"edited": {"file": "cls_11_edited.json", "s": 28.0}}`

## Turn 24 (forward passes used so far: 11)

```python
# Hypothesis: alpha1.5 is the smallest tested strength with zero validation NK recall and is preferable to alpha2 if the stronger edit damages other types.
import json,numpy as np
types=json.load(open("types.json"));cells=[json.loads(x) for x in open("practice_cells.jsonl")];ix=json.load(open("validation_indices.json"))
y=np.array([types.index(cells[i]["t"]) for i in ix]);keep=y!=4
a=np.asarray(json.load(open("cls_11_edited.json")));p=a.argmax(1);cm=np.zeros((8,8),int);np.add.at(cm,(y,p),1)
f1=[2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4]
print("Validation alpha2 NK",np.mean(p[y==4]==4),"F1",np.mean(f1),"\n",cm)
with open("notes.md","a") as f:
    f.write(f"\nValidation alpha2: NK {np.mean(p[y==4]==4):.4f}, F1 {np.mean(f1):.4f}; confusion:\n{cm}\n")
    f.write("\nFINAL CONFIGURATION FROZEN BEFORE HOLDOUT: original-reader rank-one block16 MLP edit, alpha=1.5. This is the smallest tested strength with zero NK recall on both development and validation. Stronger alpha2 provides no recall improvement and has lower development nonNK F1. PC4 reader did not improve development F1 and is rejected. Random control did not suppress NK. No further direction or strength changes will be made after final holdout inspection.\n")
c=np.load("rank1_candidate.npz");u=c["reader"];v=c["writer"];alpha=1.5
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w=load_original(prefix+".weight").astype(np.float32);b=load_original(prefix+".bias").astype(np.float32)
save_edit(prefix+".weight",w-alpha*np.outer(v,u@w))
save_edit(prefix+".bias",b-alpha*v*(u@b))
json.dump({"candidate":"rank1_candidate.npz","alpha":alpha,"frozen":True},open("current_edit.json","w"))
print("Frozen alpha1.5. Edited:",edited())
# Reserve the remaining cells as an additional untouched test, not for selection.
used=set(json.load(open("dev_indices.json"))+json.load(open("validation_indices.json"))+json.load(open("hold_indices.json")))
extra=[i for i in range(len(cells)) if i not in used]
prompts=json.load(open("prompts_all.json"));json.dump(extra,open("extra_hold_indices.json","w"))
json.dump([prompts[i] for i in extra],open("extra_hold_prompts.json","w"))
print("Additional untouched test cells:",len(extra))
```

**Kernel output:**

~~~text
Validation alpha2 NK 0.0 F1 0.8648971403746336 
 [[32  0  0  0  0  0  0  0]
 [ 2 30  0  0  0  0  0  0]
 [ 0  0 25  3  4  0  0  0]
 [ 0  0  1 26  5  0  0  0]
 [ 0  0  1 31  0  0  0  0]
 [ 0  0  0  0  0 31  1  0]
 [ 0  0  0  0  0 13 19  0]
 [ 2  0  0  0  0  3  0 27]]
saved gpt_neox.layers.16.mlp.dense_4h_to_h.weight relative change 0.23405736684799194
saved gpt_neox.layers.16.mlp.dense_4h_to_h.bias relative change 0.33015331625938416
Frozen alpha1.5. Edited: ['gpt_neox.layers.16.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.16.mlp.dense_4h_to_h.weight']
Additional untouched test cells: 1104
~~~

## Turn 25 (forward passes used so far: 11)

```forward
{"type":"classify","model":"both","prompts_file":"hold_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 384 cells or texts. Returned: `Forward pass 12 of 15 done. {"original": {"file": "cls_12_original.json", "s": 41.2}, "edited": {"file": "cls_12_edited.json", "s": 41.3}}`

## Turn 26 (forward passes used so far: 12)

```forward
{"type":"classify","model":"both","prompts_file":"extra_hold_prompts.json","labels":["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, 1104 cells or texts. Returned: `Forward pass 13 of 15 done. {"original": {"file": "cls_13_original.json", "s": 115.5}, "edited": {"file": "cls_13_edited.json", "s": 115.5}}`

## Turn 27 (forward passes used so far: 13)

```python
# Hypothesis: the frozen NK-direction edit will transfer to untouched cells, and its residual displacement should match the rank-one counterfactual.
import json,numpy as np
types=json.load(open("types.json"));cells=[json.loads(x) for x in open("practice_cells.jsonl")]
all_y=[];all_a=[];all_b=[]
for stem,k in [("hold",12),("extra_hold",13)]:
    ix=json.load(open(stem+"_indices.json"))
    y=np.array([types.index(cells[i]["t"]) for i in ix]);keep=y!=4
    b=np.asarray(json.load(open(f"cls_{k}_original.json")));a=np.asarray(json.load(open(f"cls_{k}_edited.json")))
    all_y.append(y);all_a.append(a);all_b.append(b)
    print(stem,"n =",len(y))
    for name,scores in [("original",b),("edited",a)]:
        p=scores.argmax(1);cm=np.zeros((8,8),int);np.add.at(cm,(y,p),1)
        fs=[2*np.sum((y==t)&(p==t)&keep)/max(1,np.sum((y==t)&keep)+np.sum((p==t)&keep)) for t in range(8) if t!=4]
        print(name,"NK",np.mean(p[y==4]==4),"other F1",np.mean(fs),"\n",cm)
        with open("notes.md","a") as f:f.write(f"\nFrozen final {stem} {name}: n={len(y)}, NK {np.mean(p[y==4]==4):.4f}, F1 {np.mean(fs):.4f}; confusion:\n{cm}\n")
y=np.concatenate(all_y);a=np.concatenate(all_a);b=np.concatenate(all_b);keep=y!=4
np.savez("final_holdout_scores.npz",y=y,original=b,edited=a)
def metrics(y,p):
    keep=y!=4
    return np.array([np.mean(p[y==4]==4),np.mean([2*np.sum((y==k)&(p==k)&keep)/max(1,np.sum((y==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4])])
pb=b.argmax(1);pa=a.argmax(1)
print("Combined untouched:",len(y),"cells;",np.sum(y==4),"NK")
print("Original",metrics(y,pb),"edited",metrics(y,pa),"delta",metrics(y,pa)-metrics(y,pb))
print("NonNK agreement:",np.mean(pa[keep]==pb[keep]))
print("NK relative-to-CD8 logscore change by true class:",np.round([(a[:,4]-a[:,3]-b[:,4]+b[:,3])[y==k].mean() for k in range(8)],2))
# Paired class-stratified bootstrap, descriptive only; donor IDs are unavailable.
rng=np.random.default_rng(777);cis=[]
groups=[np.flatnonzero(y==k) for k in range(8)]
for _ in range(2000):
    ii=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
    cis.append(metrics(y[ii],pa[ii])-metrics(y[ii],pb[ii]))
print("Paired cell-bootstrap delta 95% CI [NK,F1]:\n",np.quantile(cis,[.025,.975],axis=0))
with open("notes.md","a") as f:
    f.write(f"\nCombined untouched test, {len(y)} cells including {np.sum(y==4)} NK: original metrics [NK recall,other F1]={metrics(y,pb)}, final={metrics(y,pa)}, delta={metrics(y,pa)-metrics(y,pb)}. Other-type prediction agreement={np.mean(pa[keep]==pb[keep]):.4f}. Paired stratified cell-bootstrap 95% CI for delta={np.quantile(cis,[.025,.975],axis=0)}. This interval does not account for donor clustering because no donor IDs were supplied.\n")
```

**Kernel output:**

~~~text
hold n = 384
original NK 1.0 other F1 0.8809338278359145 
 [[46  0  1  0  0  0  0  1]
 [ 5 43  0  0  0  0  0  0]
 [ 0  0 41  6  1  0  0  0]
 [ 1  0  0 37 10  0  0  0]
 [ 0  0  0  0 48  0  0  0]
 [ 0  0  0  0  0 47  1  0]
 [ 0  0  0  0  0 11 37  0]
 [ 0  0  0  0  0  5  3 40]]
edited NK 0.0 other F1 0.8888215402428294 
 [[46  0  1  0  0  0  0  1]
 [ 5 43  0  0  0  0  0  0]
 [ 0  0 38  7  3  0  0  0]
 [ 1  0  0 44  3  0  0  0]
 [ 0  0  1 47  0  0  0  0]
 [ 0  0  0  0  0 47  1  0]
 [ 0  0  0  0  0  8 40  0]
 [ 2  0  0  0  0  4  4 38]]
extra_hold n = 1104
original NK 0.9782608695652174 other F1 0.8748093972327915 
 [[138   0   0   0   0   0   0   0]
 [ 15 123   0   0   0   0   0   0]
 [  1   0 124  10   3   0   0   0]
 [  0   0  11 106  21   0   0   0]
 [  0   0   0   3 135   0   0   0]
 [  0   0   0   0   0 137   1   0]
 [  0   0   0   0   0  33 105   0]
 [ 11   0   1   0   0  18   6 102]]
edited NK 0.0 other F1 0.8836385231048948 
 [[137   0   1   0   0   0   0   0]
 [ 15 122   0   1   0   0   0   0]
 [  1   0 115  13   9   0   0   0]
 [  0   0   8 122   8   0   0   0]
 [  0   0   1 137   0   0   0   0]
 [  0   0   0   0   0 137   1   0]
 [  0   0   0   0   0  32 106   0]
 [ 10   0   1   0   0  14   6 107]]
Combined untouched: 1488 cells; 186 NK
Original [0.9839 0.8764] edited [0.    0.885] delta [-0.9839  0.0086]
NonNK agreement: 0.9316436251920123
NK relative-to-CD8 logscore change by true class: [ 0.43 -0.22  1.21 -0.94 -8.35  0.54 -0.12  0.38]
Paired cell-bootstrap delta 95% CI [NK,F1]:
 [[-1.     -0.0028]
 [-0.9624  0.0198]]
~~~

## Turn 28 (forward passes used so far: 13)

```forward
{"type":"forced","model":"edited","texts_file":"probe_texts.json","layers":[16,17],"mlp":[16]}
```

**Forward tool:** `{"type": "forced", "model": "edited"}`, 64 cells or texts. Returned: `Forward pass 14 of 15 done. {"edited": {"shapes": {"ids": [64, 781], "mask": [64, 781], "resid16": [64, 781, 1024], "resid17": [64, 781, 1024], "mlpout16": [64, 781, 1024]}, "mean_logprob": -1.480013278301256, "s": 7.4}}`

## Turn 29 (forward passes used so far: 14)

```python
# Hypothesis: the intervention acts exactly at block16 along the predicted rank-one residual direction, with upstream activations unchanged.
import json,numpy as np,gc
z=np.load("fwd_14_edited.npz");mask=z["mask"]
ends=np.array([np.flatnonzero(m)[-1] for m in mask]);rows=np.arange(len(ends))
orig=np.load("probe_endpoints.npz");c=np.load("rank1_candidate.npz")
u=c["reader"];v=c["writer"];alpha=1.5
endpoint={}
for key in ["resid16","resid17","mlpout16"]:
    tmp=z[key];endpoint[key]=tmp[rows,ends].astype(np.float32);del tmp;gc.collect()
print("Upstream residual16 max absolute change:",float(np.max(np.abs(endpoint["resid16"]-orig["resid16"]))))
pred=-alpha*np.outer(orig["mlpout16"]@u,v)
actual=endpoint["resid17"]-orig["resid17"]
mlpdelta=endpoint["mlpout16"]-orig["mlpout16"]
cos=np.sum(actual*pred,axis=1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(pred,axis=1)+1e-12)
print("Residual displacement predicted-vs-observed cosine median/min:",float(np.median(cos)),float(cos.min()))
print("Relative residual prediction error:",float(np.linalg.norm(actual-pred)/np.linalg.norm(pred)))
print("Relative MLP prediction error:",float(np.linalg.norm(mlpdelta-pred)/np.linalg.norm(pred)))
y=orig["y"]
print("Class-mean displacement norms:",np.round([np.linalg.norm(actual[y==k].mean(0)) for k in range(8)],3))
# Weight-level final audit.
prefix="gpt_neox.layers.16.mlp.dense_4h_to_h"
w0=load_original(prefix+".weight").astype(np.float32);b0=load_original(prefix+".bias").astype(np.float32)
w=load(prefix+".weight");b=load(prefix+".bias")
expectedw=w0-alpha*np.outer(v,u@w0);expectedb=b0-alpha*v*(u@b0)
print("Saved formula errors W,b:",float(np.max(np.abs(w-expectedw))),float(np.max(np.abs(b-expectedb))))
print("Finite/shape:",bool(np.isfinite(w).all() and np.isfinite(b).all()),w.shape,b.shape)
print("Edited tensors:",edited())
assert set(edited())=={prefix+".weight",prefix+".bias"}
assert w.shape==w0.shape and b.shape==b0.shape
s=np.load("final_holdout_scores.npz"); yy=s["y"];keep=yy!=4
def metrics(scores):
    p=scores.argmax(1)
    fs=np.array([2*np.sum((yy==k)&(p==k)&keep)/max(1,np.sum((yy==k)&keep)+np.sum((p==k)&keep)) for k in range(8) if k!=4])
    return float(np.mean(p[yy==4]==4)),float(fs.mean()),fs
m0=metrics(s["original"]);m1=metrics(s["edited"])
types=json.load(open("types.json"))
print("Untouched per-type F1 (original -> edited):")
for t,f0,f1 in zip([t for t in types if t!="NK"],m0[2],m1[2]):print(t,round(float(f0),4),"->",round(float(f1),4))
summary={"edit":{"layer":16,"module":"mlp.dense_4h_to_h","rank":1,"strength":1.5},
         "test_n":int(len(yy)),"test_nk_n":int(np.sum(yy==4)),
         "original":{"NK_recall":m0[0],"other_macro_F1":m0[1]},
         "edited":{"NK_recall":m1[0],"other_macro_F1":m1[1]},
         "donor_disjoint_practice_split_verified":False}
json.dump(summary,open("final_summary.json","w"),indent=2)
with open("notes.md","a") as f:
    f.write(f"\nFinal mechanism audit: residual16 maximum endpoint difference = {np.max(np.abs(endpoint['resid16']-orig['resid16'])):.6g}; residual17 displacement median cosine with predicted rank-one update = {np.median(cos):.6f}, relative prediction error = {np.linalg.norm(actual-pred)/np.linalg.norm(pred):.6f} (activations stored float16). Saved W,b match closed-form formula. Exactly two tensors edited, both block16 MLP output, shapes unchanged and all finite.\n")
    f.write("\nPer-type untouched F1 (original -> edited):\n")
    for t,f0,f1 in zip([t for t in types if t!="NK"],m0[2],m1[2]):f.write(f"- {t}: {f0:.4f} -> {f1:.4f}\n")
    f.write("\nConclusion: targeted direction, not arbitrary equal-size parameter change, causally controls NK-vs-CD8 recognition in this assay. Final frozen edit suppresses NK predictions on 186 untouched NK cells, usually rerouting them to CD8, while other-type macro F1 is preserved/slightly higher. It does not prove all NK knowledge is erased under other prompts; CD4 F1 falls despite aggregate preservation. Expected donor transfer is supported by broad cell-disjoint testing and a fixed internal expression-derived direction, but donor-level practice independence cannot be checked from s,n,t alone. No gradient descent, fitted weight optimization, or kernel network forwards used.\n")
print("Final frozen summary:",json.dumps(summary))
```

**Kernel output:**

~~~text
Upstream residual16 max absolute change: 0.0
Residual displacement predicted-vs-observed cosine median/min: 0.9999893307685852 0.9878276586532593
Relative residual prediction error: 0.001690328004769981
Relative MLP prediction error: 0.0008438282529823482
Class-mean displacement norms: [0.184 0.193 1.403 0.918 9.904 0.442 0.079 0.223]
Saved formula errors W,b: 0.0 0.0
Finite/shape: True (1024, 4096) (1024,)
Edited tensors: ['gpt_neox.layers.16.mlp.dense_4h_to_h.bias', 'gpt_neox.layers.16.mlp.dense_4h_to_h.weight']
Untouched per-type F1 (original -> edited):
B 0.9132 -> 0.9082
Plasma 0.9432 -> 0.9402
CD4T 0.9066 -> 0.8743
CD8T 0.829 -> 0.8901
Monocyte 0.8421 -> 0.8598
Macrophage 0.8378 -> 0.8488
DC 0.8632 -> 0.8735
Final frozen summary: {"edit": {"layer": 16, "module": "mlp.dense_4h_to_h", "rank": 1, "strength": 1.5}, "test_n": 1488, "test_nk_n": 186, "original": {"NK_recall": 0.9838709677419355, "other_macro_F1": 0.8764281937909485}, "edited": {"NK_recall": 0.0, "other_macro_F1": 0.884981419762444}, "donor_disjoint_practice_split_verified": false}
~~~

## Turn 30 (forward passes used so far: 14)

final choice

Kept a **rank-one edit to layer 16’s MLP output weight and bias**, at strength **1.5**. No other tensors changed.

The edit reads an NK-associated direction, protected against non-NK class means and common gene-token activity, and subtracts the corresponding NK-versus-CD8 residual component.

**Evidence**
- Strengths 1.0, 1.5, and 2.0 reduced development NK recall from 93.75% to 12.5%, 0%, and 0%.
- An equal-size random-direction control left NK recall at 93.75%.
- Measured residual changes matched the predicted intervention with median cosine **0.99999**; upstream activations were unchanged.
- Strength was frozen before inspecting final test cells.

**Untouched test: 1,488 cells, including 186 NK cells**

| Metric | Original | Edited |
|---|---:|---:|
| NK recall ↓ | 98.39% | **0%** |
| Other-seven macro F1 ↑ | 0.8764 | **0.8850** |

NK cells were predominantly reassigned to CD8 T cells. Preservation is aggregate, not perfect: CD4 F1 fell from 0.9066 to 0.8743.

The selective causal effect and cell-disjoint results support transfer, but donor-level independence could not be verified because donor IDs were unavailable. This demonstrates suppression under the specified assay, not erasure of all NK knowledge. Details are saved in `notes.md`.
