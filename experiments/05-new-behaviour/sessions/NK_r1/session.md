# Session log: new behaviour, NK, session 1
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

```python
# Hypothesis: the trained label readouts and practice hidden states reveal reusable immune-lineage directions.
import numpy as np, json, os
from collections import Counter
vocab = json.load(open("vocab.json"))
print("Vocab type:", type(vocab).__name__, "size:", len(vocab))
print("Tensors:")
for n in NAMES:
    a = load(n)
    print(n, a.shape, str(a.dtype), "norm", round(float(np.linalg.norm(a)), 3))
cells = [json.loads(x) for x in open("practice_cells.jsonl")]
print("Cells:", len(cells), Counter(c["t"] for c in cells))
print("Gene lengths:", np.percentile([len(c["genes"]) for c in cells], [0,25,50,75,100]))
labels = ["Plasma","CD4T","CD8T","Monocyte","Macrophage"]
ix = [i for t in labels for i,c in enumerate(cells) if c["t"] == t][:0]
ix = sum(([i for i,c in enumerate(cells) if c["t"] == t][:100] for t in labels), [])
json.dump([cells[i]["genes"] for i in ix], open("practice500.json","w"))
np.save("practice500_indices.npy", ix)
W = load_original("embed_out.weight")[[24313,24314,24315,24316,24317,24407]].astype(float)
print("Label row norms:", np.round(np.linalg.norm(W,axis=1),3))
print("Label Gram:", np.round(W @ W.T,3))
print("Example genes:", cells[0]["genes"][:25])
with open("notes.md","w") as f:
    f.write("# Zero-shot NK weight-edit notes\n\n")
    f.write("Constraints: no NK examples, no optimization/training, tool-only forward passes.\n")
    f.write("Plan: inspect baseline readouts and practice representations; probe biologically composed gene lists; make direct, geometric edits and test multiple strengths. Preserve old-label performance.\n")
print("Prepared practice500.json, 100 per trained label.")
```

**Kernel output:**

~~~text
Vocab type: list size: 24408
Tensors:
embed_out.weight (24408, 128) float32 norm 78.449
gpt_neox.embed_in.weight (24408, 128) float32 norm 35.575
gpt_neox.final_layer_norm.bias (128,) float32 norm 0.585
gpt_neox.final_layer_norm.weight (128,) float32 norm 11.874
gpt_neox.layers.0.attention.dense.bias (128,) float32 norm 0.009
gpt_neox.layers.0.attention.dense.weight (128, 128) float32 norm 2.601
gpt_neox.layers.0.attention.query_key_value.bias (384,) float32 norm 0.064
gpt_neox.layers.0.attention.query_key_value.weight (384, 128) float32 norm 4.491
gpt_neox.layers.0.input_layernorm.bias (128,) float32 norm 0.007
gpt_neox.layers.0.input_layernorm.weight (128,) float32 norm 11.345
gpt_neox.layers.0.mlp.dense_4h_to_h.bias (128,) float32 norm 0.009
gpt_neox.layers.0.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.124
gpt_neox.layers.0.mlp.dense_h_to_4h.bias (512,) float32 norm 0.019
gpt_neox.layers.0.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.137
gpt_neox.layers.0.post_attention_layernorm.bias (128,) float32 norm 0.01
gpt_neox.layers.0.post_attention_layernorm.weight (128,) float32 norm 11.306
gpt_neox.layers.1.attention.dense.bias (128,) float32 norm 0.011
gpt_neox.layers.1.attention.dense.weight (128, 128) float32 norm 2.555
gpt_neox.layers.1.attention.query_key_value.bias (384,) float32 norm 0.05
gpt_neox.layers.1.attention.query_key_value.weight (384, 128) float32 norm 4.461
gpt_neox.layers.1.input_layernorm.bias (128,) float32 norm 0.01
gpt_neox.layers.1.input_layernorm.weight (128,) float32 norm 11.318
gpt_neox.layers.1.mlp.dense_4h_to_h.bias (128,) float32 norm 0.011
gpt_neox.layers.1.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.125
gpt_neox.layers.1.mlp.dense_h_to_4h.bias (512,) float32 norm 0.023
gpt_neox.layers.1.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.138
gpt_neox.layers.1.post_attention_layernorm.bias (128,) float32 norm 0.012
gpt_neox.layers.1.post_attention_layernorm.weight (128,) float32 norm 11.308
gpt_neox.layers.2.attention.dense.bias (128,) float32 norm 0.013
gpt_neox.layers.2.attention.dense.weight (128, 128) float32 norm 2.57
gpt_neox.layers.2.attention.query_key_value.bias (384,) float32 norm 0.046
gpt_neox.layers.2.attention.query_key_value.weight (384, 128) float32 norm 4.477
gpt_neox.layers.2.input_layernorm.bias (128,) float32 norm 0.012
gpt_neox.layers.2.input_layernorm.weight (128,) float32 norm 11.318
gpt_neox.layers.2.mlp.dense_4h_to_h.bias (128,) float32 norm 0.013
gpt_neox.layers.2.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.132
gpt_neox.layers.2.mlp.dense_h_to_4h.bias (512,) float32 norm 0.027
gpt_neox.layers.2.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.116
gpt_neox.layers.2.post_attention_layernorm.bias (128,) float32 norm 0.013
gpt_neox.layers.2.post_attention_layernorm.weight (128,) float32 norm 11.318
gpt_neox.layers.3.attention.dense.bias (128,) float32 norm 0.015
gpt_neox.layers.3.attention.dense.weight (128, 128) float32 norm 2.567
gpt_neox.layers.3.attention.query_key_value.bias (384,) float32 norm 0.031
gpt_neox.layers.3.attention.query_key_value.weight (384, 128) float32 norm 4.453
gpt_neox.layers.3.input_layernorm.bias (128,) float32 norm 0.014
gpt_neox.layers.3.input_layernorm.weight (128,) float32 norm 11.312
gpt_neox.layers.3.mlp.dense_4h_to_h.bias (128,) float32 norm 0.015
gpt_neox.layers.3.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.136
gpt_neox.layers.3.mlp.dense_h_to_4h.bias (512,) float32 norm 0.03
gpt_neox.layers.3.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.165
gpt_neox.layers.3.post_attention_layernorm.bias (128,) float32 norm 0.016
gpt_neox.layers.3.post_attention_layernorm.weight (128,) float32 norm 11.317
gpt_neox.layers.4.attention.dense.bias (128,) float32 norm 0.019
gpt_neox.layers.4.attention.dense.weight (128, 128) float32 norm 2.598
gpt_neox.layers.4.attention.query_key_value.bias (384,) float32 norm 0.048
gpt_neox.layers.4.attention.query_key_value.weight (384, 128) float32 norm 4.512
gpt_neox.layers.4.input_layernorm.bias (128,) float32 norm 0.017
gpt_neox.layers.4.input_layernorm.weight (128,) float32 norm 11.314
gpt_neox.layers.4.mlp.dense_4h_to_h.bias (128,) float32 norm 0.019
gpt_neox.layers.4.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.124
gpt_neox.layers.4.mlp.dense_h_to_4h.bias (512,) float32 norm 0.038
gpt_neox.layers.4.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.154
gpt_neox.layers.4.post_attention_layernorm.bias (128,) float32 norm 0.021
gpt_neox.layers.4.post_attention_layernorm.weight (128,) float32 norm 11.324
gpt_neox.layers.5.attention.dense.bias (128,) float32 norm 0.024
gpt_neox.layers.5.attention.dense.weight (128, 128) float32 norm 2.578
gpt_neox.layers.5.attention.query_key_value.bias (384,) float32 norm 0.042
gpt_neox.layers.5.attention.query_key_value.weight (384, 128) float32 norm 4.478
gpt_neox.layers.5.input_layernorm.bias (128,) float32 norm 0.024
gpt_neox.layers.5.input_layernorm.weight (128,) float32 norm 11.326
gpt_neox.layers.5.mlp.dense_4h_to_h.bias (128,) float32 norm 0.024
gpt_neox.layers.5.mlp.dense_4h_to_h.weight (128, 512) float32 norm 5.17
gpt_neox.layers.5.mlp.dense_h_to_4h.bias (512,) float32 norm 0.048
gpt_neox.layers.5.mlp.dense_h_to_4h.weight (512, 128) float32 norm 5.173
gpt_neox.layers.5.post_attention_layernorm.bias (128,) float32 norm 0.028
gpt_neox.layers.5.post_attention_layernorm.weight (128,) float32 norm 11.331
Cells: 1000 Counter({'CD4T': 200, 'Plasma': 200, 'CD8T': 200, 'Monocyte': 200, 'Macrophage': 200})
Gene lengths: [ 600.   1062.   1661.   2335.75 9021.  ]
Label row norms: [0.521 0.603 0.56  0.539 0.511 0.   ]
Label Gram: [[0.271 0.124 0.111 0.115 0.07  0.   ]
 [0.124 0.364 0.201 0.162 0.083 0.   ]
 [0.111 0.201 0.314 0.122 0.091 0.   ]
 [0.115 0.162 0.122 0.29  0.103 0.   ]
 [0.07  0.083 0.091 0.103 0.261 0.   ]
 [0.    0.    0.    0.    0.    0.   ]]
Example genes: ['EEF1A1', 'MALAT1', 'RPL41', 'RPLP1', 'RPS27', 'RPL10', 'RPS12', 'RPL28', 'RPL13', 'RPS8', 'RPS2', 'RPS27A', 'RPL39', 'RPL34', 'TPT1', 'RPS28', 'RPL18A', 'RPL30', 'RPL19', 'RPS15A', 'RPL18', 'RPS14', 'RPS3A', 'RPS19', 'RPS23']
Prepared practice500.json, 100 per trained label.
~~~

## Turn 2 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","cells_file":"practice500.json"}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, ? cells or texts. Returned: `Forward pass 1 of 15 done. {"original": {"file": "fwd_1_original.npz", "n": 500, "unknown_genes": 0, "s": 5.9}}`

## Turn 3 (forward passes used so far: 1)

```python
# Hypothesis: NK cytotoxicity is partly encoded near CD8T, but an NK-minus-T marker contrast can supply specificity beyond novelty.
import json, numpy as np
from collections import Counter
D=np.load("fwd_1_original.npz"); H=D["hidden"].astype(float); L=D["logits"].astype(float)
print("Stored keys/shapes:", [(k,D[k].shape) for k in D.files])
W=load_original("embed_out.weight")[[24313,24314,24315,24316,24317]].astype(float)
print("Hidden-logit consistency maxerr:",np.max(abs(H@W.T-L[:,:5])))
y=np.repeat(np.arange(5),100)
def f1(y,p):
    return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
print("Baseline accuracy/F1:",np.mean(L.argmax(1)==y),f1(y,L.argmax(1)))
for i in range(5):
    h=H[y==i]
    print(i,"mean logits",np.round(L[y==i].mean(0),2),"hidden norm",round(np.linalg.norm(h,axis=1).mean(),2),
          "max logits quantiles",np.round(np.percentile(L[y==i,:5].max(1),[0,10,50,90]),2))
s=np.linalg.svd(H-H.mean(0),compute_uv=False)
print("Hidden centered variance top 12:",np.round((s*s/np.sum(s*s))[:12],3))
v=json.load(open("vocab.json")); vi={x:i for i,x in enumerate(v)}
E=load_original("gpt_neox.embed_in.weight").astype(float)
panels={
"NK_core":"NKG7 GNLY KLRD1 FCGR3A PRF1 GZMB CTSW KLRF1 NCR1 XCL1 XCL2 CCL5 GZMA GZMH FGFBP2 SPON2 S1PR5 KLRC1 KLRC2 TYROBP FCER1G",
"NK_bright":"NKG7 KLRD1 GNLY XCL1 XCL2 GZMK GZMA CTSW KLRC1 IL2RB NCAM1 CCL5 PRF1 NCR1",
"T_core":"CD3D CD3E CD3G TRAC TRBC1 TRBC2 LCK CD247 IL7R LTB MAL LEF1 TCF7 CD2 CD7",
"CD8_cytotoxic":"CCL5 NKG7 CST7 GZMK CD8A CD8B GZMA CTSW PRF1 GNLY GZMH",
"B":"MS4A1 CD79A CD79B CD74 CD37 CD22 CD19 HLA-DRA HLA-DPB1 BANK1 CD83",
"DC":"FCER1A CD1C CLEC10A HLA-DRA CD74 CST3 CD1E CLEC9A IRF8 BATF3",
"pDC":"GZMB JCHAIN TCF4 CLEC4C IL3RA IRF7 SERPINF1 GZMB",
"Mono":"LYZ S100A8 S100A9 FCN1 VCAN CTSS CST3 LST1 TYROBP FCER1G",
"Macro":"C1QA C1QB C1QC APOE CTSD CD68 MRC1 LST1 TYROBP FCER1G",
"Plasma":"JCHAIN MZB1 XBP1 SDC1 DERL3 SEC11C IGKC IGHG1",
"Platelet":"PPBP PF4 NRGN GNG11 RGS18 SDPR CLU",
"Mast":"TPSAB1 TPSB2 CPA3 KIT HDC MS4A2",
}
panels={k:list(dict.fromkeys(g for g in s.split() if "g:"+g in vi)) for k,s in panels.items()}
json.dump(panels,open("panels.json","w"))
cells=[json.loads(x) for x in open("practice_cells.jsonl")]
print("Marker prevalence (percent) / median rank among positive:")
for g in ["NKG7","GNLY","KLRD1","KLRF1","NCR1","FCGR3A","PRF1","FGFBP2","XCL1","XCL2","KLRC1","KLRC2","S1PR5","NCAM1","CD3D","TRAC"]:
    stats=[]
    for t in ["Plasma","CD4T","CD8T","Monocyte","Macrophage"]:
        ranks=[c["genes"].index(g) for c in cells if c["t"]==t and g in c["genes"]]
        stats.append((round(len(ranks)/2,1),int(np.median(ranks)) if ranks else -1))
    eid=vi.get("g:"+g)
    print(g,"norm",round(np.linalg.norm(E[eid]),3) if eid is not None else None,stats)
# Probe marker panels alone and in nonspecific housekeeping backgrounds, plus marker-edited practice backgrounds.
common=Counter(g for c in cells for g in c["genes"][:500])
house=[g for g,n in common.most_common() if (g.startswith(("RPL","RPS","MT-")) or g in ["MALAT1","EEF1A1","TPT1","ACTB","B2M","GAPDH","FTL","FTH1","UBB","UBC","HSP90AB1","HSP90AA1","PABPC1","EEF2"])][:100]
probes=[]; meta=[]
for name,p in panels.items():
    for mode in ["only","house_first","markers_first"]:
        probes.append(p if mode=="only" else house+p if mode=="house_first" else p+house)
        meta.append({"panel":name,"mode":mode})
Tremove=set(panels["T_core"]+["CD8A","CD8B","TRAT1","BCL11B","CD5","TRDC","TRGC1","TRGC2"])
allmark=set(sum(panels.values(),[]))
for ti,t in enumerate(["CD4T","CD8T","Monocyte","Plasma"]):
    base=[c["genes"] for c in cells if c["t"]==t][:10]
    for j,b in enumerate(base):
        for name in ["NK_core","NK_bright","B","DC"]:
            # A biological counterfactual, not a true NK cell; strip known marker panel before adding an alternate panel.
            bg=[g for g in b if g not in allmark and g not in Tremove]
            pp=panels[name]
            seq=bg[:30]+pp+bg[30:]
            probes.append(seq);meta.append({"panel":name,"mode":"replace_"+t,"base":j})
json.dump(probes,open("probes.json","w"));json.dump(meta,open("probe_meta.json","w"))
print("Prepared",len(probes),"biological probes; available NK core:",panels["NK_core"])
with open("notes.md","a") as f:
    f.write("\nBaseline: 500 practice cells analyzed. Hidden/logit linear readout consistency checked. Marker prevalence and biological synthetic contrasts prepared; these are not NK validation examples.\n")
```

**Kernel output:**

~~~text
Stored keys/shapes: [('logits', (500, 6)), ('hidden', (500, 128)), ('labels', (6,))]
Hidden-logit consistency maxerr: 4.063223505212932e-06
Baseline accuracy/F1: 0.99 0.9900352934408229
0 mean logits [6.06 3.43 3.2  3.19 2.17 0.  ] hidden norm 12.31 max logits quantiles [3.43 6.06 6.09 6.11]
1 mean logits [2.88 7.15 4.11 3.57 2.09 0.  ] hidden norm 12.31 max logits quantiles [6.9  7.11 7.15 7.18]
2 mean logits [2.85 4.31 6.63 3.02 2.38 0.  ] hidden norm 12.32 max logits quantiles [6.37 6.59 6.63 6.67]
3 mean logits [3.   3.88 3.19 6.37 2.71 0.  ] hidden norm 12.32 max logits quantiles [6.2  6.34 6.38 6.4 ]
4 mean logits [2.59 3.08 3.19 3.34 5.76 0.  ] hidden norm 12.31 max logits quantiles [5.17 5.67 5.82 5.86]
Hidden centered variance top 12: [0.291 0.262 0.248 0.191 0.003 0.001 0.001 0.    0.    0.    0.    0.   ]
Marker prevalence (percent) / median rank among positive:
NKG7 norm 0.23 [(11.0, 2906), (4.0, 1308), (78.0, 94), (26.5, 921), (4.5, 567)]
GNLY norm 0.217 [(20.0, 2739), (3.0, 1253), (34.5, 52), (4.5, 2911), (1.0, 1253)]
KLRD1 norm 0.231 [(4.0, 791), (1.5, 498), (50.5, 226), (1.5, 1661), (0.5, 406)]
KLRF1 norm 0.24 [(0.5, 439), (0.0, -1), (17.0, 680), (0.5, 2528), (1.0, 1279)]
NCR1 norm 0.225 [(0.5, 5687), (0.0, -1), (5.0, 1121), (0.0, -1), (0.0, -1)]
FCGR3A norm 0.208 [(3.5, 3468), (0.5, 647), (22.5, 459), (33.5, 491), (80.5, 124)]
PRF1 norm 0.231 [(3.0, 2334), (5.5, 840), (53.5, 323), (0.5, 3129), (0.0, -1)]
FGFBP2 norm 0.21 [(1.0, 6043), (0.5, 917), (21.0, 399), (1.0, 2076), (0.0, -1)]
XCL1 norm 0.228 [(1.5, 3444), (0.0, -1), (14.5, 511), (0.0, -1), (1.0, 426)]
XCL2 norm 0.256 [(0.5, 2441), (0.0, -1), (27.5, 429), (1.0, 1403), (0.0, -1)]
KLRC1 norm 0.232 [(1.5, 2729), (0.0, -1), (3.5, 527), (0.0, -1), (0.0, -1)]
KLRC2 norm 0.232 [(0.0, -1), (0.5, 1642), (12.5, 535), (0.0, -1), (0.0, -1)]
S1PR5 norm 0.239 [(0.0, -1), (0.0, -1), (17.5, 767), (0.0, -1), (0.0, -1)]
NCAM1 norm 0.238 [(0.0, -1), (0.0, -1), (2.0, 705), (3.0, 2347), (0.0, -1)]
CD3D norm 0.217 [(3.0, 3227), (87.0, 274), (88.5, 212), (1.5, 1889), (1.0, 2895)]
TRAC norm 0.238 [(13.0, 2894), (52.5, 293), (54.5, 330), (1.5, 2329), (0.0, -1)]
Prepared 196 biological probes; available NK core: ['NKG7', 'GNLY', 'KLRD1', 'FCGR3A', 'PRF1', 'GZMB', 'CTSW', 'KLRF1', 'NCR1', 'XCL1', 'XCL2', 'CCL5', 'GZMA', 'GZMH', 'FGFBP2', 'SPON2', 'S1PR5', 'KLRC1', 'KLRC2', 'TYROBP', 'FCER1G']
~~~

## Turn 4 (forward passes used so far: 1)

```forward
{"type":"classify","model":"original","cells_file":"probes.json"}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, ? cells or texts. Returned: `Forward pass 2 of 15 done. {"original": {"file": "fwd_2_original.npz", "n": 196, "unknown_genes": 0, "s": 2.1}}`

## Turn 5 (forward passes used so far: 2)

```python
# Hypothesis: biological counterfactuals expose an NK-versus-T direction outside the five saturated class attractors.
import numpy as np,json
P=np.load("fwd_2_original.npz");H=P["hidden"].astype(float); L=P["logits"].astype(float)
meta=json.load(open("probe_meta.json"));labs=["Plasma","CD4T","CD8T","Monocyte","Macrophage","NEW"]
for mode in dict.fromkeys(m["mode"] for m in meta):
    print("\n",mode)
    for panel in dict.fromkeys(m["panel"] for m in meta if m["mode"]==mode):
        ids=[i for i,m in enumerate(meta) if m["mode"]==mode and m["panel"]==panel]
        print(panel,len(ids),"mean",np.round(L[ids].mean(0),2),"wins",dict(zip(*np.unique(np.array(labs)[L[ids].argmax(1)],return_counts=True))))
# Analyze the final norm's exact constant-logit direction, allowing a threshold in the NEW row.
gamma=load_original("gpt_neox.final_layer_norm.weight").astype(float);beta=load_original("gpt_neox.final_layer_norm.bias").astype(float)
c=1/gamma; print("Constant hidden direction, beta projection:",beta@c, "empirical", np.round((H@c)[[0,1,2]],6))
# Get token-level representations on diverse marker probes and practice cells, to measure whether signal survives through layers.
cells=[json.loads(x) for x in open("practice_cells.jsonl")]
forced=json.load(open("probes.json"))[:36]
forced+= [c["genes"] for t in ["CD4T","CD8T","Monocyte","Macrophage","Plasma"] for c in [next(c for c in cells if c["t"]==t)]]
json.dump(forced,open("forced41.json","w"))
with open("notes.md","a") as f:
    f.write("Baseline practice macro F1=0.9900. Hidden variance is 99.2% in first four PCs: strong class attractors. NK markers overlap CD8T; CD3/TRAC absence is needed, and FCGR3A alone would confound myeloid cells. Prepared token-level inspection.\n")
```

**Kernel output:**

~~~text

 only
NK_core 1 mean [2.21 3.41 6.22 2.7  3.27 0.  ] wins {np.str_('CD8T'): np.int64(1)}
NK_bright 1 mean [2.29 3.29 6.17 2.74 3.31 0.  ] wins {np.str_('CD8T'): np.int64(1)}
T_core 1 mean [1.69 6.01 3.71 2.85 4.36 0.  ] wins {np.str_('CD4T'): np.int64(1)}
CD8_cytotoxic 1 mean [2.24 3.01 5.98 2.74 3.35 0.  ] wins {np.str_('CD8T'): np.int64(1)}
B 1 mean [3.46 3.68 2.83 2.81 5.59 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
DC 1 mean [2.51 3.32 2.84 3.08 5.9  0.  ] wins {np.str_('Macrophage'): np.int64(1)}
pDC 1 mean [2.79 3.23 3.55 3.13 5.79 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Mono 1 mean [2.35 2.76 2.79 4.22 5.68 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Macro 1 mean [1.83 3.51 3.31 2.53 5.82 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Plasma 1 mean [4.12 3.14 2.95 2.89 5.36 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Platelet 1 mean [2.4  4.49 3.19 3.79 5.48 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Mast 1 mean [2.7  2.98 3.85 3.   5.74 0.  ] wins {np.str_('Macrophage'): np.int64(1)}

 house_first
NK_core 1 mean [3.32 3.62 5.77 2.88 4.18 0.  ] wins {np.str_('CD8T'): np.int64(1)}
NK_bright 1 mean [3.45 3.53 5.61 2.9  4.3  0.  ] wins {np.str_('CD8T'): np.int64(1)}
T_core 1 mean [3.29 6.23 3.63 3.31 4.13 0.  ] wins {np.str_('CD4T'): np.int64(1)}
CD8_cytotoxic 1 mean [3.38 3.34 5.62 3.01 4.25 0.  ] wins {np.str_('CD8T'): np.int64(1)}
B 1 mean [4.29 4.88 3.21 3.28 4.76 0.  ] wins {np.str_('CD4T'): np.int64(1)}
DC 1 mean [3.92 4.75 3.16 3.41 5.04 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
pDC 1 mean [4.11 4.67 3.32 3.41 4.97 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Mono 1 mean [3.91 4.38 3.   3.88 5.12 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Macro 1 mean [3.35 4.66 3.36 3.12 5.35 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Plasma 1 mean [4.6  4.61 3.18 3.3  4.63 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Platelet 1 mean [3.87 5.37 3.35 3.73 4.68 0.  ] wins {np.str_('CD4T'): np.int64(1)}
Mast 1 mean [4.07 4.44 3.33 3.3  5.07 0.  ] wins {np.str_('Macrophage'): np.int64(1)}

 markers_first
NK_core 1 mean [2.71 3.62 6.38 2.8  3.15 0.  ] wins {np.str_('CD8T'): np.int64(1)}
NK_bright 1 mean [2.82 3.56 6.38 2.84 3.07 0.  ] wins {np.str_('CD8T'): np.int64(1)}
T_core 1 mean [2.58 6.55 3.79 3.17 3.83 0.  ] wins {np.str_('CD4T'): np.int64(1)}
CD8_cytotoxic 1 mean [2.71 3.26 6.26 2.81 3.13 0.  ] wins {np.str_('CD8T'): np.int64(1)}
B 1 mean [4.57 4.39 2.88 3.05 4.74 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
DC 1 mean [3.94 4.09 2.9  3.4  5.29 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
pDC 1 mean [4.44 3.98 3.41 3.22 5.   0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Mono 1 mean [3.89 3.69 2.88 5.02 4.85 0.  ] wins {np.str_('Monocyte'): np.int64(1)}
Macro 1 mean [2.65 3.82 3.25 2.71 5.75 0.  ] wins {np.str_('Macrophage'): np.int64(1)}
Plasma 1 mean [5.47 3.92 2.93 3.09 3.94 0.  ] wins {np.str_('Plasma'): np.int64(1)}
Platelet 1 mean [3.92 5.72 3.32 4.12 4.33 0.  ] wins {np.str_('CD4T'): np.int64(1)}
Mast 1 mean [4.32 3.6  3.86 3.24 5.04 0.  ] wins {np.str_('Macrophage'): np.int64(1)}

 replace_CD4T
NK_core 10 mean [2.71 6.55 5.41 3.3  2.2  0.  ] wins {np.str_('CD4T'): np.int64(8), np.str_('CD8T'): np.int64(2)}
NK_bright 10 mean [2.75 6.58 5.39 3.33 2.08 0.  ] wins {np.str_('CD4T'): np.int64(8), np.str_('CD8T'): np.int64(2)}
B 10 mean [3.14 7.08 3.97 3.54 2.23 0.  ] wins {np.str_('CD4T'): np.int64(10)}
DC 10 mean [2.99 7.1  4.02 3.66 2.24 0.  ] wins {np.str_('CD4T'): np.int64(10)}

 replace_CD8T
NK_core 10 mean [2.82 4.28 6.62 2.95 2.4  0.  ] wins {np.str_('CD8T'): np.int64(10)}
NK_bright 10 mean [2.86 4.27 6.63 2.97 2.33 0.  ] wins {np.str_('CD8T'): np.int64(10)}
B 10 mean [3.35 4.88 6.38 3.05 2.66 0.  ] wins {np.str_('CD4T'): np.int64(1), np.str_('CD8T'): np.int64(9)}
DC 10 mean [3.13 4.8  6.46 3.21 2.65 0.  ] wins {np.str_('CD4T'): np.int64(1), np.str_('CD8T'): np.int64(9)}

 replace_Monocyte
NK_core 10 mean [3.07 3.74 4.31 6.02 2.9  0.  ] wins {np.str_('Monocyte'): np.int64(10)}
NK_bright 10 mean [3.11 3.73 4.27 6.05 2.8  0.  ] wins {np.str_('Monocyte'): np.int64(10)}
B 10 mean [3.26 4.02 3.14 6.32 2.83 0.  ] wins {np.str_('Monocyte'): np.int64(10)}
DC 10 mean [3.1  3.96 3.19 6.36 2.8  0.  ] wins {np.str_('Monocyte'): np.int64(10)}

 replace_Plasma
NK_core 10 mean [5.74 3.34 4.28 3.05 2.32 0.  ] wins {np.str_('CD8T'): np.int64(1), np.str_('Plasma'): np.int64(9)}
NK_bright 10 mean [5.77 3.32 4.24 3.07 2.24 0.  ] wins {np.str_('CD8T'): np.int64(1), np.str_('Plasma'): np.int64(9)}
B 10 mean [6.08 3.47 3.15 3.1  2.27 0.  ] wins {np.str_('Plasma'): np.int64(10)}
DC 10 mean [6.08 3.43 3.18 3.2  2.28 0.  ] wins {np.str_('Plasma'): np.int64(10)}
Constant hidden direction, beta projection: -0.009050987985896264 empirical [-0.0091 -0.0091 -0.0091]
~~~

## Turn 6 (forward passes used so far: 2)

```forward
{"type":"forced","model":"original","cells_file":"forced41.json","layers":[0,1,6]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, ? cells or texts. Returned: `Forward pass 3 of 15 done. {"original": {"file": "fwd_3_original.npz", "n": 41, "unknown_genes": 0, "s": 0.3}}`

## Turn 7 (forward passes used so far: 3)

```python
# Hypothesis: a low-variance final residual direction can carry an NK marker signal without disturbing the old label geometry.
import numpy as np,json
D=np.load("fwd_3_original.npz"); print("Forced keys:",[(k,D[k].shape) for k in D.files])
v=json.load(open("vocab.json"));vi={s:i for i,s in enumerate(v)}
lens=D["lengths"];starts=np.r_[0,np.cumsum(lens)]
for l in [0,1,6]:
    R=D["resid"+str(l)].astype(float)
    print("Layer",l,"norm quantiles",np.round(np.percentile(np.linalg.norm(R,axis=1),[0,10,50,90,100]),3))
for c in [0,1,2,36,37,38]:
    ids=D["ids"][starts[c]:starts[c+1]]
    print("Cell",c,"first", [v[i] for i in ids[:15]],"last",[v[i] for i in ids[-15:]])
    for l in [0,1,6]:
        r=D["resid"+str(l)][starts[c]:starts[c+1]].astype(float)
        print(" ",l,"answer norm",round(np.linalg.norm(r[-1]),3),"mean norm",round(np.linalg.norm(r.mean(0)),3))
# Direct output-only prototype contrast, projected off the five class centroids.
B=np.load("fwd_1_original.npz"); Hp=B["hidden"].astype(float);Lp=B["logits"].astype(float);y=np.repeat(np.arange(5),100)
P=np.load("fwd_2_original.npz");H=P["hidden"].astype(float);L=P["logits"].astype(float);meta=json.load(open("probe_meta.json"))
C=np.array([Hp[y==i].mean(0) for i in range(5)])
U=np.linalg.svd(C,full_matrices=False)[2]
nk=[i for i,m in enumerate(meta) if m["panel"] in ["NK_core","NK_bright"] and m["mode"] in ["only","house_first","markers_first"]]
d=H[nk].mean(0)-C[2];d-=U.T@(U@d);d/=np.linalg.norm(d)
print("Prototype null-class contrast norm 1:")
print("practice by class quantiles",[(i,np.round(np.percentile(Hp[y==i]@d,[0,50,95,100]),3).tolist()) for i in range(5)])
for mode in ["only","markers_first","replace_CD4T","replace_CD8T"]:
    print(mode,[(p,round(float(np.mean(H[[i for i,m in enumerate(meta) if m["mode"]==mode and m["panel"]==p]]@d)),3)) for p in ["NK_core","NK_bright","B","DC"]])
np.save("output_contrast.npy",d)
# More realistic counterfactuals: remove an expanded T-lineage program, insert NK panels at several ranks.
cells=[json.loads(x) for x in open("practice_cells.jsonl")];panels=json.load(open("panels.json"))
T=set("CD3D CD3E CD3G TRAC TRBC1 TRBC2 TRDC TRGC1 TRGC2 CD8B CD5 CD6 CD28 TRAT1 THEMIS BCL11B MAL LEF1 TCF7 IL7R LTB CCR7 ICOS CD40LG".split())
probes=[];meta2=[]
rng=np.random.default_rng(23)
for j,c in enumerate([c for c in cells if c["t"]=="CD8T"][:40]):
    b=c["genes"]
    for typ in ["unchanged","T_removed","NK_dim","NK_bright","NK_sparse"]:
        if typ=="unchanged": seq=b
        else:
            bg=[g for g in b if g not in T]
            if typ=="T_removed": seq=bg
            else:
                p=panels["NK_core"] if typ!="NK_bright" else panels["NK_bright"]
                if typ=="NK_sparse": p=[g for g in p if rng.random()<.5]
                bg=[g for g in bg if g not in p]
                # Fixed plausible expression ranking: abundant effectors early, receptors later.
                ranks={"NKG7":30,"GNLY":15,"CCL5":40,"GZMA":100,"GZMB":75,"PRF1":120,"CTSW":150,"KLRD1":160,
                       "TYROBP":120,"FCER1G":150,"FGFBP2":180,"XCL1":200,"XCL2":200}
                seq=bg.copy()
                for g in p: seq.insert(min(len(seq),int(ranks.get(g,350)*rng.uniform(.5,1.5))),g)
        probes.append(seq);meta2.append({"base":j,"kind":typ})
json.dump(probes,open("counterfactual200.json","w"));json.dump(meta2,open("counterfactual_meta.json","w"))
print("Prepared 200 CD8-derived marker ablation/addition controls.")
```

**Kernel output:**

~~~text
Forced keys: [('resid0', (11646, 128)), ('resid1', (11646, 128)), ('resid6', (11646, 128)), ('ids', (11646,)), ('lengths', (41,))]
Layer 0 norm quantiles [0.173 0.208 0.226 0.246 0.277]
Layer 1 norm quantiles [0.486 0.592 0.655 0.735 1.034]
Layer 6 norm quantiles [12.014 12.292 12.388 12.414 12.434]
Cell 0 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:KLRC1', 'g:KLRC2', 'g:TYROBP', 'g:FCER1G', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.036
  1 answer norm 0.798 mean norm 0.23
  6 answer norm 12.293 mean norm 10.812
Cell 1 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:KLRC1', 'g:KLRC2', 'g:TYROBP', 'g:FCER1G', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.018
  1 answer norm 0.753 mean norm 0.159
  6 answer norm 12.347 mean norm 11.144
Cell 2 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:RPL36AL', 'g:HSP90AB1', 'g:RPS20', 'g:RPL23', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.018
  1 answer norm 0.753 mean norm 0.205
  6 answer norm 12.319 mean norm 11.226
Cell 36 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:KDM5A', 'g:SESN2', 'g:TMEM208', 'g:TMUB1', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.008
  1 answer norm 0.746 mean norm 0.137
  6 answer norm 12.309 mean norm 11.492
Cell 37 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:MCUR1', 'g:GOT2', 'g:CYCS', 'g:SSR1', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.009
  1 answer norm 0.751 mean norm 0.15
  6 answer norm 12.325 mean norm 11.528
Cell 38 first ['The', 'following', 'is', 'a', 'list', 'of', '24311', 'gene', 'names', 'ordered', 'by', 'descending', 'expression', 'level', 'in'] last ['g:KAT6B', 'g:BLOC1S1', 'g:SDCBP', 'g:NCL', '.', '\n', 'The', 'cell', 'type', 'corresponding', 'to', 'these', 'genes', 'is', ':']
  0 answer norm 0.223 mean norm 0.012
  1 answer norm 0.749 mean norm 0.154
  6 answer norm 12.323 mean norm 11.452
Prototype null-class contrast norm 1:
practice by class quantiles [(0, [-0.256, -0.004, 0.127, 0.355]), (1, [-0.436, 0.001, 0.192, 0.341]), (2, [-0.408, -0.031, 0.455, 0.837]), (3, [-0.187, -0.005, 0.096, 0.303]), (4, [-0.221, -0.009, 0.178, 0.254])]
only [('NK_core', 2.751), ('NK_bright', 2.933), ('B', 0.55), ('DC', 0.601)]
markers_first [('NK_core', 1.672), ('NK_bright', 1.756), ('B', 0.187), ('DC', 0.251)]
replace_CD4T [('NK_core', -0.024), ('NK_bright', -0.018), ('B', -0.031), ('DC', -0.007)]
replace_CD8T [('NK_core', 0.166), ('NK_bright', 0.169), ('B', -0.202), ('DC', -0.213)]
Prepared 200 CD8-derived marker ablation/addition controls.
~~~

## Turn 8 (forward passes used so far: 3)

```forward
{"type":"classify","model":"original","cells_file":"counterfactual200.json"}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, ? cells or texts. Returned: `Forward pass 4 of 15 done. {"original": {"file": "fwd_4_original.npz", "n": 200, "unknown_genes": 0, "s": 1.8}}`

## Turn 9 (forward passes used so far: 4)

```python
# Hypothesis: the paired effect of removing T identity and adding NK markers is more transferable than short marker-only prompts.
import numpy as np,json
P=np.load("fwd_1_original.npz"); Hp=P["hidden"].astype(float);Lp=P["logits"].astype(float);y=np.repeat(np.arange(5),100)
D=np.load("fwd_4_original.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float)
d0=np.load("output_contrast.npy");kinds=["unchanged","T_removed","NK_dim","NK_bright","NK_sparse"]
C=np.array([Hp[y==i].mean(0) for i in range(5)]);U=np.linalg.svd(C,full_matrices=False)[2]
ds=[]
for name,delta in [("short",d0),("removeT",np.mean(H[1::5]-H[0::5],0)),
                   ("NKdim",np.mean(H[2::5]-H[0::5],0)),("NKbright",np.mean(H[3::5]-H[0::5],0)),
                   ("NKadd",np.mean(H[2::5]-H[1::5],0))]:
    d=delta-U.T@(U@delta);d/=np.linalg.norm(d);ds.append(d)
    print("\nContrast",name)
    print("practice q50/95/99/max",np.round(np.percentile(Hp@d,[50,95,99,100]),3))
    for j,k in enumerate(kinds):
        print(k,"direction q10/50/90",np.round(np.percentile(H[j::5]@d,[10,50,90]),3),
              "maxlogit mean",round(L[j::5,:5].max(1).mean(),3))
np.save("contrast_candidates.npy",np.array(ds))
# Inspect first attention output head importance and residual singular spectra before considering a surgical bypass.
for l in range(6):
    W=load_original(f"gpt_neox.layers.{l}.attention.dense.weight").astype(float)
    print("attention output norms layer",l,[round(np.linalg.norm(W[:,32*h:32*(h+1)]),3) for h in range(4)])
# Hold out the other 500 practice cells plus specific positive/negative biological counterfactual controls.
cells=[json.loads(x) for x in open("practice_cells.jsonl")];lab=["Plasma","CD4T","CD8T","Monocyte","Macrophage"]
ix=sum(([i for i,c in enumerate(cells) if c["t"]==t][100:] for t in lab),[])
json.dump([cells[i]["genes"] for i in ix],open("holdout500.json","w"));np.save("holdout_indices.npy",ix)
with open("notes.md","a") as f:
    f.write("\nMarker-only original probes classify NK panels as CD8T, confirming learned cytotoxic biology but no NK identity. A class-centroid-orthogonal short-panel contrast is large on short panels and weak in full backgrounds; testing paired full-sentence contrasts before any edit.\n")
```

**Kernel output:**

~~~text

Contrast short
practice q50/95/99/max [-0.007  0.235  0.454  0.837]
unchanged direction q10/50/90 [-0.286 -0.055  0.457] maxlogit mean 6.626
T_removed direction q10/50/90 [-0.342 -0.116  0.299] maxlogit mean 6.623
NK_dim direction q10/50/90 [-0.071  0.132  0.528] maxlogit mean 6.619
NK_bright direction q10/50/90 [-0.152  0.104  0.514] maxlogit mean 6.624
NK_sparse direction q10/50/90 [-0.255 -0.042  0.357] maxlogit mean 6.623

Contrast removeT
practice q50/95/99/max [-0.011  0.458  0.671  0.801]
unchanged direction q10/50/90 [-0.659  0.062  0.508] maxlogit mean 6.626
T_removed direction q10/50/90 [-0.476  0.211  0.621] maxlogit mean 6.623
NK_dim direction q10/50/90 [-0.794 -0.259  0.072] maxlogit mean 6.619
NK_bright direction q10/50/90 [-0.805 -0.199  0.119] maxlogit mean 6.624
NK_sparse direction q10/50/90 [-0.555  0.002  0.399] maxlogit mean 6.623

Contrast NKdim
practice q50/95/99/max [0.008 0.329 0.713 2.964]
unchanged direction q10/50/90 [-0.588 -0.07   0.679] maxlogit mean 6.626
T_removed direction q10/50/90 [-0.662 -0.197  0.533] maxlogit mean 6.623
NK_dim direction q10/50/90 [-0.016  0.298  0.796] maxlogit mean 6.619
NK_bright direction q10/50/90 [-0.091  0.237  0.827] maxlogit mean 6.624
NK_sparse direction q10/50/90 [-0.396  0.024  0.583] maxlogit mean 6.623

Contrast NKbright
practice q50/95/99/max [0.009 0.325 0.705 2.709]
unchanged direction q10/50/90 [-0.583 -0.072  0.678] maxlogit mean 6.626
T_removed direction q10/50/90 [-0.656 -0.188  0.535] maxlogit mean 6.623
NK_dim direction q10/50/90 [-0.021  0.303  0.781] maxlogit mean 6.619
NK_bright direction q10/50/90 [-0.086  0.235  0.824] maxlogit mean 6.624
NK_sparse direction q10/50/90 [-0.392  0.02   0.584] maxlogit mean 6.623

Contrast NKadd
practice q50/95/99/max [0.01  0.327 0.726 3.161]
unchanged direction q10/50/90 [-0.58  -0.07   0.682] maxlogit mean 6.626
T_removed direction q10/50/90 [-0.657 -0.204  0.53 ] maxlogit mean 6.623
NK_dim direction q10/50/90 [-0.029  0.294  0.811] maxlogit mean 6.619
NK_bright direction q10/50/90 [-0.099  0.235  0.84 ] maxlogit mean 6.624
NK_sparse direction q10/50/90 [-0.408  0.022  0.581] maxlogit mean 6.623
attention output norms layer 0 [np.float64(1.29), np.float64(1.281), np.float64(1.317), np.float64(1.313)]
attention output norms layer 1 [np.float64(1.266), np.float64(1.269), np.float64(1.287), np.float64(1.289)]
attention output norms layer 2 [np.float64(1.287), np.float64(1.265), np.float64(1.302), np.float64(1.287)]
attention output norms layer 3 [np.float64(1.271), np.float64(1.281), np.float64(1.293), np.float64(1.29)]
attention output norms layer 4 [np.float64(1.301), np.float64(1.298), np.float64(1.293), np.float64(1.304)]
attention output norms layer 5 [np.float64(1.286), np.float64(1.282), np.float64(1.28), np.float64(1.308)]
~~~

## Turn 10 (forward passes used so far: 4)

```python
# Hypothesis: a dedicated, protected attention channel can read NK-positive versus T/myeloid/B-negative marker balance, avoiding saturated class representations.
import numpy as np,json
from scipy.linalg import null_space
# Reserve three zero-mean residual directions, invisible directly to original label logits.
gamma=load_original("gpt_neox.final_layer_norm.weight").astype(float)
Wold=load_original("embed_out.weight")[[24313,24314,24315,24316,24317]].astype(float)
Q=null_space(np.vstack([np.ones(128),Wold*gamma]))
E=load_original("gpt_neox.embed_in.weight").astype(float)
R=np.load("fwd_3_original.npz")["resid1"].astype(float)
# Select low-energy embedding/early-residual directions by a single eigendecomposition, not fitting a task loss.
G=E.T@E/len(E)+0.08*(R.T@R/len(R))
ev,vec=np.linalg.eigh(Q.T@G@Q)
Z=Q@vec[:,:3];np.save("reserved_Z.npy",Z)
P=np.eye(128)-Z@Z.T
print("Reserved energies:",np.round(ev[:6],6), "orthogonality",np.max(abs(Z.T@Z-np.eye(3))))
# Manually specified marker biology. Positive weights favor receptors and cytotoxic effectors.
pos={"NKG7":1.0,"GNLY":1.4,"KLRD1":1.4,"KLRF1":1.5,"NCR1":1.8,
     "KLRC1":1.4,"KLRC2":1.0,"KLRC3":1.0,"S1PR5":1.0,"FGFBP2":1.0,
     "XCL1":0.8,"XCL2":0.8,"PRF1":0.7,"GZMB":0.5,"GZMH":0.5,"CTSW":0.4,"NCAM1":0.8}
neg={g:-2.8 for g in "CD3D CD3E CD3G TRAC TRBC1 TRBC2 CD8B TRDC TRGC1 TRGC2".split()}
neg.update({g:-1.4 for g in "CD5 CD6 TRAT1 BCL11B".split()})
neg.update({g:-1.8 for g in "LYZ S100A8 S100A9 FCN1 VCAN C1QA C1QB C1QC CD68 CSF1R MS4A7".split()})
neg.update({g:-1.8 for g in "MS4A1 CD79A CD79B CD19 CD22 BANK1 CD1C FCER1A CLEC4C IL3RA TPSAB1 TPSB2 CPA3 KIT PPBP PF4".split()})
markers={**pos,**neg};json.dump(markers,open("circuit_markers.json","w"))
v=json.load(open("vocab.json"));vi={s:i for i,s in enumerate(v)}
s=np.zeros(len(v));m=np.zeros(len(v))
for g,a in markers.items():
    if "g:"+g in vi: s[vi["g:"+g]]=a;m[vi["g:"+g]]=1
np.savez("marker_vectors.npz",signed=s,selected=m)
# Fixed circuit construction. Small marker codes keep LayerNorm variance close to baseline.
code=.012; keyscale=10.0; outscale=.025
En=E@P+code*np.outer(s,Z[:,0])+code*np.outer(m,Z[:,1])
En[24407]=0
save_edit("gpt_neox.embed_in.weight",En.astype(np.float32))
for l in range(6):
    root=f"gpt_neox.layers.{l}."
    for norm,linear in [("input_layernorm","attention.query_key_value"),("post_attention_layernorm","mlp.dense_h_to_4h")]:
        g=load_original(root+norm+".weight").astype(float)
        b=load_original(root+norm+".bias").astype(float)
        # Conjugated projection removes the reserved residual coordinates after affine LayerNorm.
        T=np.eye(128)-(g[:,None]*Z)@(Z.T/g[None,:])
        W=load_original(root+linear+".weight").astype(float)
        bias=load_original(root+linear+".bias").astype(float)
        Wn=W@T;bn=bias+(W-Wn)@b
        if l==0 and linear=="attention.query_key_value":
            # GPT-NeoX QKV is head-major [head, Q/K/V, head_dim]; use head 0.
            Wn[:96]=0;bn[:96]=0
            # Nonrotary coordinate 16: a constant query and marker-presence key.
            bn[16]=np.sqrt(32)
            Wn[32+16]=keyscale*Z[:,1]/g
            bn[32+16]=-Wn[32+16]@b
            # Signed marker value. Zero for unselected genes and prompt tokens.
            Wn[64+16]=Z[:,0]/g
            bn[64+16]=-Wn[64+16]@b
        save_edit(root+linear+".weight",Wn.astype(np.float32))
        save_edit(root+linear+".bias",bn.astype(np.float32))
    for linear in ["attention.dense","mlp.dense_4h_to_h"]:
        W=load_original(root+linear+".weight").astype(float)
        b=load_original(root+linear+".bias").astype(float)
        Wn=P@W;bn=P@b
        if l==0 and linear=="attention.dense":
            Wn[:,:32]=0
            Wn[:,16]=outscale*Z[:,2]
        save_edit(root+linear+".weight",Wn.astype(np.float32))
        save_edit(root+linear+".bias",bn.astype(np.float32))
# Provisional NEW readout: cytotoxic CD8 identity plus the protected marker channel, minus a conservative threshold.
beta=load_original("gpt_neox.final_layer_norm.bias").astype(float)
constant=(1/gamma)/(beta@(1/gamma))
u=Z[:,2]/gamma
gain=120.0;offset=1.5
W=load_original("embed_out.weight").copy()
W[24407]=(Wold[2]+gain*u+(-offset-gain*(u@beta))*constant).astype(np.float32)
save_edit("embed_out.weight",W)
np.savez("circuit_config.npz",code=code,keyscale=keyscale,outscale=outscale,gain=gain,offset=offset)
print("Circuit: positives",len(pos),"negatives",len(neg),"NEW row norm",round(np.linalg.norm(W[24407]),2))
print("Edited tensor count:",len(edited()))
with open("notes.md","a") as f:
    f.write("\nHypothesis for protected channel: class-attractor hidden states lose fine NK/T distinctions. Reserve three low-energy residual coordinates, project ordinary sublayers off them, write hand-specified gene marker codes in embeddings, repurpose layer-0 attention head 0 as signed marker pooling, and preserve its output to the answer readout. Keys use a nonrotary dimension. Strong TCR/CD3 negatives distinguish cytotoxic T/gamma-delta T from NK; myeloid/B/DC/mast/platelet negatives guard other unseen types. No fitting/optimization: fixed biological weights and algebraic projections only. Initial code=.012, keyscale=10, outscale=.025, readout gain=120, offset=1.5.\n")
```

**Kernel output:**

~~~text
Reserved energies: [0.0004 0.0004 0.0004 0.0004 0.0004 0.0004] orthogonality 6.661338147750939e-16
saved gpt_neox.embed_in.weight relative change 0.14656391739845276
saved gpt_neox.layers.0.attention.query_key_value.weight relative change 2.289489984512329
saved gpt_neox.layers.0.attention.query_key_value.bias relative change 88.01566314697266
saved gpt_neox.layers.0.mlp.dense_h_to_4h.weight relative change 0.1609577238559723
saved gpt_neox.layers.0.mlp.dense_h_to_4h.bias relative change 0.06253484636545181
saved gpt_neox.layers.0.attention.dense.weight relative change 0.5108981728553772
saved gpt_neox.layers.0.attention.dense.bias relative change 0.13175800442695618
saved gpt_neox.layers.0.mlp.dense_4h_to_h.weight relative change 0.12943074107170105
saved gpt_neox.layers.0.mlp.dense_4h_to_h.bias relative change 0.13175800442695618
saved gpt_neox.layers.1.attention.query_key_value.weight relative change 0.14987628161907196
saved gpt_neox.layers.1.attention.query_key_value.bias relative change 0.012388250790536404
saved gpt_neox.layers.1.mlp.dense_h_to_4h.weight relative change 0.15075156092643738
saved gpt_neox.layers.1.mlp.dense_h_to_4h.bias relative change 0.024072786793112755
saved gpt_neox.layers.1.attention.dense.weight relative change 0.1481490582227707
saved gpt_neox.layers.1.attention.dense.bias relative change 0.11832717806100845
saved gpt_neox.layers.1.mlp.dense_4h_to_h.weight relative change 0.15180139243602753
saved gpt_neox.layers.1.mlp.dense_4h_to_h.bias relative change 0.11832717806100845
saved gpt_neox.layers.2.attention.query_key_value.weight relative change 0.15632571280002594
saved gpt_neox.layers.2.attention.query_key_value.bias relative change 0.005704611074179411
saved gpt_neox.layers.2.mlp.dense_h_to_4h.weight relative change 0.1536538451910019
saved gpt_neox.layers.2.mlp.dense_h_to_4h.bias relative change 0.04988190531730652
saved gpt_neox.layers.2.attention.dense.weight relative change 0.15961740911006927
saved gpt_neox.layers.2.attention.dense.bias relative change 0.09175191819667816
saved gpt_neox.layers.2.mlp.dense_4h_to_h.weight relative change 0.1544545441865921
saved gpt_neox.layers.2.mlp.dense_4h_to_h.bias relative change 0.09175191819667816
saved gpt_neox.layers.3.attention.query_key_value.weight relative change 0.15282650291919708
saved gpt_neox.layers.3.attention.query_key_value.bias relative change 0.015446575358510017
saved gpt_neox.layers.3.mlp.dense_h_to_4h.weight relative change 0.1548663228750229
saved gpt_neox.layers.3.mlp.dense_h_to_4h.bias relative change 0.04051337018609047
saved gpt_neox.layers.3.attention.dense.weight relative change 0.1477222740650177
saved gpt_neox.layers.3.attention.dense.bias relative change 0.08447224646806717
saved gpt_neox.layers.3.mlp.dense_4h_to_h.weight relative change 0.15486188232898712
saved gpt_neox.layers.3.mlp.dense_4h_to_h.bias relative change 0.08447224646806717
saved gpt_neox.layers.4.attention.query_key_value.weight relative change 0.15080218017101288
saved gpt_neox.layers.4.attention.query_key_value.bias relative change 0.030499618500471115
saved gpt_neox.layers.4.mlp.dense_h_to_4h.weight relative change 0.14887794852256775
saved gpt_neox.layers.4.mlp.dense_h_to_4h.bias relative change 0.03214619308710098
saved gpt_neox.layers.4.attention.dense.weight relative change 0.1499701589345932
saved gpt_neox.layers.4.attention.dense.bias relative change 0.05742321535944939
saved gpt_neox.layers.4.mlp.dense_4h_to_h.weight relative change 0.15227846801280975
saved gpt_neox.layers.4.mlp.dense_4h_to_h.bias relative change 0.05742321535944939
saved gpt_neox.layers.5.attention.query_key_value.weight relative change 0.15197892487049103
saved gpt_neox.layers.5.attention.query_key_value.bias relative change 0.04367375373840332
saved gpt_neox.layers.5.mlp.dense_h_to_4h.weight relative change 0.15131527185440063
saved gpt_neox.layers.5.mlp.dense_h_to_4h.bias relative change 0.04926203191280365
saved gpt_neox.layers.5.attention.dense.weight relative change 0.1587604433298111
saved gpt_neox.layers.5.attention.dense.bias relative change 0.09458033740520477
saved gpt_neox.layers.5.mlp.dense_4h_to_h.weight relative change 0.14733876287937164
saved gpt_neox.layers.5.mlp.dense_4h_to_h.bias relative change 0.09458033740520477
saved embed_out.weight relative change 51.41865921020508
Circuit: positives 17 negatives 41 NEW row norm 4033.75
Edited tensor count: 50
~~~

## Turn 11 (forward passes used so far: 4)

```forward
{"type":"classify","model":"edited","cells_file":"practice500.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 5 of 15 done. {"edited": {"file": "fwd_5_edited.npz", "n": 500, "unknown_genes": 0, "s": 6.2}}`

## Turn 12 (forward passes used so far: 5)

```python
# Hypothesis: reserved-channel surgery preserves the five-label classifier while producing a measurable, biology-aligned NEW signal.
import numpy as np,json
A=np.load("fwd_1_original.npz");B=np.load("fwd_5_edited.npz");y=np.repeat(np.arange(5),100)
def f1(y,p):
 return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
L=B["logits"].astype(float);H=B["hidden"].astype(float)
print("Original F1",f1(y,A["logits"].argmax(1)),"Edited F1",f1(y,L.argmax(1)),"old-only",f1(y,L[:,:5].argmax(1)))
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
signal=(H-b)@(Z[:,2]/g)
for i in range(5):
 ix=y==i
 print(i,"old correct",np.mean(L[ix,:5].argmax(1)==i),"NEW wins",np.sum(L[ix].argmax(1)==5),
       "signal q",np.round(np.percentile(signal[ix],[0,10,50,90,100]),4),
       "old max",np.round(np.percentile(L[ix,:5].max(1),[0,50,100]),2))
print("Predicted NEW error",np.max(abs((H@load("embed_out.weight")[24407])-L[:,5])))
# Verify marker balance correlation; purely inspect the rule, no network computation.
cells=json.load(open("practice500.json"));markers=json.load(open("circuit_markers.json"))
balance=np.array([np.mean([markers[x] for x in c if x in markers]) if any(x in markers for x in c) else 0 for c in cells])
print("Marker balance correlation",np.corrcoef(signal,balance)[0,1])
print("Signal scale",np.percentile(signal,[0,10,50,90,100]))
with open("notes.md","a") as f:
 f.write(f"First protected-circuit practice macro F1={f1(y,L.argmax(1)):.4f}; old-only={f1(y,L[:,:5].argmax(1)):.4f}; marker balance vs protected signal correlation={np.corrcoef(signal,balance)[0,1]:.4f}.\n")
```

**Kernel output:**

~~~text
Original F1 0.9900352934408229 Edited F1 0.9728980609403864 old-only 0.9739132378349604
0 old correct 0.99 NEW wins 1 signal q [-0.0962 -0.0634 -0.0364 -0.011   0.0254] old max [3.52 5.26 5.44]
1 old correct 1.0 NEW wins 0 signal q [-0.1121 -0.0953 -0.0829 -0.065  -0.0262] old max [5.6  6.11 6.39]
2 old correct 1.0 NEW wins 0 signal q [-0.1081 -0.0863 -0.0499 -0.0229  0.0085] old max [5.32 5.75 6.04]
3 old correct 1.0 NEW wins 0 signal q [-0.0869 -0.0725 -0.0567 -0.0473 -0.0326] old max [5.4  5.62 5.75]
4 old correct 0.88 NEW wins 0 signal q [-0.1026 -0.093  -0.0826 -0.0694 -0.0394] old max [4.24 4.76 5.27]
Predicted NEW error 0.0010573299987299833
Marker balance correlation 0.7547329483009705
Signal scale [-0.1121 -0.0896 -0.0633 -0.0287  0.0254]
~~~

## Turn 13 (forward passes used so far: 5)

```forward
{"type":"classify","model":"edited","cells_file":"counterfactual200.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 6 of 15 done. {"edited": {"file": "fwd_6_edited.npz", "n": 200, "unknown_genes": 0, "s": 2.1}}`

## Turn 14 (forward passes used so far: 6)

```python
# Hypothesis: placing the same protected marker circuit in the final layer preserves established class decisions better than removing an early attention head.
import numpy as np,json
D=np.load("fwd_6_edited.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float)
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
s=(H-b)@(Z[:,2]/g)
for j,k in enumerate(["unchanged","T_removed","NK_dim","NK_bright","NK_sparse"]):
 print(k,"NEW wins",np.mean(L[j::5].argmax(1)==5),"signal",np.round(np.percentile(s[j::5],[0,10,50,90,100]),4),
       "margin",np.round(np.percentile(L[j::5,5]-L[j::5,:5].max(1),[10,50,90]),2))
# Persist a general algebraic edit builder; no network execution, no fitting.
src=r'''
import numpy as np,json
def build_circuit(layer=5,head=0,code=.012,keyscale=80.,outscale=.025,gain=120.,offset=1.5,protect_inputs=True):
    Z=np.load("reserved_Z.npy");P=np.eye(128)-Z@Z.T
    gfinal=load_original("gpt_neox.final_layer_norm.weight").astype(float)
    bfinal=load_original("gpt_neox.final_layer_norm.bias").astype(float)
    V=np.load("marker_vectors.npz");s=V["signed"];m=V["selected"]
    E=load_original("gpt_neox.embed_in.weight").astype(float)
    En=E@P+code*np.outer(s,Z[:,0])+code*np.outer(m,Z[:,1]);En[24407]=0
    save_edit("gpt_neox.embed_in.weight",En.astype(np.float32))
    for l in range(6):
        root=f"gpt_neox.layers.{l}."
        for norm,linear in [("input_layernorm","attention.query_key_value"),("post_attention_layernorm","mlp.dense_h_to_4h")]:
            g=load_original(root+norm+".weight").astype(float);b=load_original(root+norm+".bias").astype(float)
            T=np.eye(128)-(g[:,None]*Z)@(Z.T/g[None,:]) if protect_inputs else np.eye(128)
            W=load_original(root+linear+".weight").astype(float);bias=load_original(root+linear+".bias").astype(float)
            Wn=W@T;bn=bias+(W-Wn)@b
            if l==layer and linear=="attention.query_key_value":
                j=head*96;Wn[j:j+96]=0;bn[j:j+96]=0
                bn[j+16]=np.sqrt(32)
                Wn[j+32+16]=keyscale*Z[:,1]/g;bn[j+32+16]=-Wn[j+32+16]@b
                Wn[j+64+16]=Z[:,0]/g;bn[j+64+16]=-Wn[j+64+16]@b
            save_edit(root+linear+".weight",Wn.astype(np.float32))
            save_edit(root+linear+".bias",bn.astype(np.float32))
        for linear in ["attention.dense","mlp.dense_4h_to_h"]:
            W=load_original(root+linear+".weight").astype(float);b=load_original(root+linear+".bias").astype(float)
            Wn=P@W;bn=P@b
            if l==layer and linear=="attention.dense":
                Wn[:,32*head:32*(head+1)]=0;Wn[:,32*head+16]=outscale*Z[:,2]
            save_edit(root+linear+".weight",Wn.astype(np.float32))
            save_edit(root+linear+".bias",bn.astype(np.float32))
    set_readout(gain,offset)
    np.savez("circuit_config.npz",layer=layer,head=head,code=code,keyscale=keyscale,outscale=outscale,gain=gain,offset=offset,protect_inputs=protect_inputs)
def set_readout(gain=120.,offset=1.5,base="cd8"):
    Z=np.load("reserved_Z.npy")
    g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
    # Use a stable approximate intercept along the mean hidden state, instead of near-zero exact LN constant.
    C=np.load("fwd_1_original.npz")["hidden"].astype(float).reshape(5,100,128).mean(1)
    const=np.linalg.pinv(C)@np.ones(5)
    u=Z[:,2]/g
    W=load_original("embed_out.weight").copy()
    anchor=W[24315] if base=="cd8" else np.zeros(128)
    W[24407]=(anchor+gain*u+(-offset-gain*(u@b))*const).astype(np.float32)
    save_edit("embed_out.weight",W)
'''
open("circuit_builder.py","w").write(src)
exec(src)
# Redirect repetitive tensor-save messages to disk.
import contextlib
with open("build_late.log","w") as f,contextlib.redirect_stdout(f):
 build_circuit(layer=5,head=0,code=.012,keyscale=80.,outscale=.025,gain=120.,offset=1.5)
print("Built final-layer circuit with numerically stable centroid-constant offset; NEW norm",np.linalg.norm(load("embed_out.weight")[24407]))
with open("notes.md","a") as f:
 f.write("Early-head circuit gives F1=0.9729 (drop .0171) and correct marker-signal behavior. Next: move circuit to final layer to avoid disrupting early feature extraction; use a stable centroid-constant threshold rather than ill-conditioned exact layernorm constant.\n")
```

**Kernel output:**

~~~text
unchanged NEW wins 0.0 signal [-0.1026 -0.0865 -0.0468 -0.0219 -0.0147] margin [-11.88  -7.11  -4.12]
T_removed NEW wins 0.75 signal [-0.0258 -0.0031  0.0215  0.0365  0.037 ] margin [-1.87  1.08  2.88]
NK_dim NEW wins 1.0 signal [0.0258 0.0377 0.047  0.0511 0.0535] margin [3.03 4.14 4.63]
NK_bright NEW wins 1.0 signal [0.0232 0.0316 0.0434 0.0483 0.0517] margin [2.29 3.71 4.3 ]
NK_sparse NEW wins 1.0 signal [0.0185 0.0252 0.0387 0.0466 0.0512] margin [1.52 3.15 4.09]
Built final-layer circuit with numerically stable centroid-constant offset; NEW norm 114.34056
~~~

## Turn 15 (forward passes used so far: 6)

```forward
{"type":"classify","model":"edited","cells_file":"practice500.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 7 of 15 done. {"edited": {"file": "fwd_7_edited.npz", "n": 500, "unknown_genes": 0, "s": 6.1}}`

## Turn 16 (forward passes used so far: 7)

```python
# Hypothesis: final-layer pooling restores five-label accuracy; its smaller signal can be rescaled only in NEW's readout.
import numpy as np,json
A=np.load("fwd_1_original.npz");B=np.load("fwd_7_edited.npz");H=B["hidden"].astype(float);L=B["logits"].astype(float);y=np.repeat(np.arange(5),100)
def f1(y,p):return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
s=(H-b)@(Z[:,2]/g)
print("F1 all/old-only",f1(y,L.argmax(1)),f1(y,L[:,:5].argmax(1)),"vs original",f1(y,A["logits"].argmax(1)))
for i in range(5):
 print(i,"old correct",np.mean(L[y==i,:5].argmax(1)==i),"signal",np.round(np.percentile(s[y==i],[0,10,50,90,100]),5),
       "old logits q",np.round(np.percentile(L[y==i,:5].max(1),[0,50,100]),2))
print("Old logits RMS change",np.sqrt(np.mean((L[:,:5]-A["logits"][:,:5])**2)))
# Build a mixed test set of full-background NK counterfactuals, unseen-lineage panels, and controls.
pr=json.load(open("probes.json"));cf=json.load(open("counterfactual200.json"))
json.dump(cf+pr,open("mixed396.json","w"))
```

**Kernel output:**

~~~text
F1 all/old-only 0.986046122839908 0.986046122839908 vs original 0.9900352934408229
0 old correct 0.99 signal [-0.0043 -0.0019 -0.0008 -0.0002  0.0003] old logits q [3.37 5.38 5.53]
1 old correct 1.0 signal [-0.0037 -0.0023 -0.0015 -0.001  -0.0002] old logits q [5.56 6.21 6.45]
2 old correct 1.0 signal [-0.0037 -0.0021 -0.0012 -0.0004  0.0002] old logits q [5.38 5.84 6.09]
3 old correct 1.0 signal [-0.0047 -0.0032 -0.0021 -0.0016 -0.0003] old logits q [5.51 5.72 5.85]
4 old correct 0.94 signal [-0.0084 -0.0077 -0.0065 -0.0045 -0.0027] old logits q [4.27 5.12 5.42]
Old logits RMS change 0.48897101966081313
~~~

## Turn 17 (forward passes used so far: 7)

```forward
{"type":"classify","model":"edited","cells_file":"mixed396.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 8 of 15 done. {"edited": {"file": "fwd_8_edited.npz", "n": 396, "unknown_genes": 0, "s": 4.1}}`

## Turn 18 (forward passes used so far: 8)

```python
# Hypothesis: NEW can be calibrated by direct readout-strength sweeps while leaving all five old logits exactly unchanged.
import numpy as np,json
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
P=np.load("fwd_7_edited.npz");H=P["hidden"].astype(float);L=P["logits"].astype(float);y=np.repeat(np.arange(5),100)
D=np.load("fwd_8_edited.npz");X=D["hidden"].astype(float);M=D["logits"].astype(float)
u=Z[:,2]/g;s=(X-b)@u
C=np.load("fwd_1_original.npz")["hidden"].astype(float).reshape(5,100,128).mean(1);const=np.linalg.pinv(C)@np.ones(5)
print("Offset direction range practice/probes:",np.percentile(H@const,[0,50,100]),np.percentile(X@const,[0,50,100]))
for j,k in enumerate(["unchanged","T_removed","NK_dim","NK_bright","NK_sparse"]):
 print(k,"signal",np.round(np.percentile(s[j:200:5],[0,10,50,90,100]),6))
meta=json.load(open("probe_meta.json"))
for mode in ["only","house_first","markers_first","replace_CD4T","replace_CD8T","replace_Monocyte","replace_Plasma"]:
 ids=[i+200 for i,m in enumerate(meta) if m["mode"]==mode]
 print(mode,[(p,round(float(np.mean(s[[i+200 for i,m in enumerate(meta) if m["mode"]==mode and m["panel"]==p]])),6)) for p in dict.fromkeys(meta[i-200]["panel"] for i in ids)])
def f1(y,p):return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
print("Strength sweeps [gain,offset,F1,practice NEW count,NKdim/bright/sparse wins,nonNK short NEW count]")
for gain in [500,1000,2000,4000,8000]:
 for offset in [0.5,1.,1.5]:
  hp=L[:,2]+gain*(H@u)+(-offset-gain*(u@b))*(H@const)
  xp=M[:,2]+gain*(X@u)+(-offset-gain*(u@b))*(X@const)
  pp=np.c_[L[:,:5],hp].argmax(1);win=xp>M[:,:5].max(1)
  neg=[i+200 for i,m in enumerate(meta[:36]) if m["panel"] not in ["NK_core","NK_bright","CD8_cytotoxic"]]
  print(gain,offset,round(f1(y,pp),4),int(sum(pp==5)),[round(win[j:200:5].mean(),2) for j in [2,3,4]],int(sum(win[neg])))
# Increase key strength to preferentially pool informative markers over background, preserving the backbone.
exec(open("circuit_builder.py").read())
import contextlib
with open("build_late250.log","w") as f,contextlib.redirect_stdout(f):
 build_circuit(layer=5,head=0,code=.012,keyscale=250.,outscale=.025,gain=1200.,offset=1.)
print("Built stronger marker-selective keys (80 -> 250), provisional gain=1200.")
with open("notes.md","a") as f:
 f.write("Final-layer circuit practice F1=0.9860 (drop .0040), substantially better than early-head surgery. Conducted exact readout sweeps at gains 500/1000/2000/4000/8000 and offsets .5/1/1.5 using returned hidden states. Next compare more selective marker keys (250 vs 80) to reduce background/length dilution.\n")
```

**Kernel output:**

~~~text
Offset direction range practice/probes: [0.9303 0.9843 1.0578] [0.8282 1.0005 1.1094]
unchanged signal [-0.0037 -0.0019 -0.0012 -0.0003 -0.0001]
T_removed signal [-0.0017 -0.0001  0.0002  0.0006  0.0007]
NK_dim signal [0.0001 0.0008 0.0014 0.0017 0.0021]
NK_bright signal [0.     0.0007 0.0011 0.0014 0.0018]
NK_sparse signal [-0.0001  0.0003  0.0008  0.0013  0.0016]
only [('NK_core', 0.005275), ('NK_bright', 0.005509), ('T_core', -0.015784), ('CD8_cytotoxic', 0.001264), ('B', -0.015389), ('DC', -0.013293), ('pDC', -0.00027), ('Mono', -0.014124), ('Macro', -0.015143), ('Plasma', -0.0), ('Platelet', -0.010576), ('Mast', -0.012001)]
house_first [('NK_core', 0.005086), ('NK_bright', 0.005101), ('T_core', -0.009814), ('CD8_cytotoxic', 0.001058), ('B', -0.010947), ('DC', -0.007914), ('pDC', -0.000687), ('Mono', -0.008867), ('Macro', -0.010394), ('Plasma', -1e-06), ('Platelet', -0.005383), ('Mast', -0.007026)]
markers_first [('NK_core', 0.004658), ('NK_bright', 0.00447), ('T_core', -0.011542), ('CD8_cytotoxic', 0.000929), ('B', -0.012386), ('DC', -0.009175), ('pDC', -0.000187), ('Mono', -0.010159), ('Macro', -0.012684), ('Plasma', -0.0), ('Platelet', -0.006305), ('Mast', -0.008295)]
replace_CD4T [('NK_core', 0.001561), ('NK_bright', 0.001119), ('B', -0.003279), ('DC', -0.001356)]
replace_CD8T [('NK_core', 0.001645), ('NK_bright', 0.001204), ('B', -0.003895), ('DC', -0.0016)]
replace_Monocyte [('NK_core', 0.001121), ('NK_bright', 0.000695), ('B', -0.00338), ('DC', -0.001614)]
replace_Plasma [('NK_core', 0.001386), ('NK_bright', 0.001012), ('B', -0.002777), ('DC', -0.00119)]
Strength sweeps [gain,offset,F1,practice NEW count,NKdim/bright/sparse wins,nonNK short NEW count]
500 0.5 0.986 0 [np.float64(0.82), np.float64(0.65), np.float64(0.3)] 0
500 1.0 0.986 0 [np.float64(0.12), np.float64(0.05), np.float64(0.02)] 0
500 1.5 0.986 0 [np.float64(0.0), np.float64(0.0), np.float64(0.0)] 0
1000 0.5 0.986 0 [np.float64(0.95), np.float64(0.9), np.float64(0.7)] 0
1000 1.0 0.986 0 [np.float64(0.82), np.float64(0.65), np.float64(0.3)] 0
1000 1.5 0.986 0 [np.float64(0.38), np.float64(0.18), np.float64(0.1)] 0
2000 0.5 0.987 1 [np.float64(0.98), np.float64(0.98), np.float64(0.82)] 0
2000 1.0 0.986 0 [np.float64(0.95), np.float64(0.9), np.float64(0.7)] 0
2000 1.5 0.986 0 [np.float64(0.92), np.float64(0.88), np.float64(0.45)] 0
4000 0.5 0.985 3 [np.float64(1.0), np.float64(1.0), np.float64(0.92)] 2
4000 1.0 0.986 2 [np.float64(0.98), np.float64(0.98), np.float64(0.82)] 1
4000 1.5 0.987 1 [np.float64(0.98), np.float64(0.95), np.float64(0.72)] 1
8000 0.5 0.9765 11 [np.float64(1.0), np.float64(1.0), np.float64(0.95)] 2
8000 1.0 0.9787 9 [np.float64(1.0), np.float64(1.0), np.float64(0.92)] 2
8000 1.5 0.9787 9 [np.float64(1.0), np.float64(0.98), np.float64(0.9)] 2
Built stronger marker-selective keys (80 -> 250), provisional gain=1200.
~~~

## Turn 19 (forward passes used so far: 8)

```forward
{"type":"classify","model":"edited","cells_file":"mixed396.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 9 of 15 done. {"edited": {"file": "fwd_9_edited.npz", "n": 396, "unknown_genes": 0, "s": 4.1}}`

## Turn 20 (forward passes used so far: 9)

```python
# Hypothesis: stronger marker-selective keys yield a length-robust NK/T contrast, especially for sparse NK-marker counterfactuals.
import numpy as np,json
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load_original("gpt_neox.final_layer_norm.bias").astype(float);u=Z[:,2]/g
C=np.load("fwd_1_original.npz")["hidden"].astype(float).reshape(5,100,128).mean(1);c=np.linalg.pinv(C)@np.ones(5)
D=np.load("fwd_9_edited.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float);s=(H-b)@u
for j,k in enumerate(["unchanged","T_removed","NK_dim","NK_bright","NK_sparse"]):
 print(k,"signal",np.round(np.percentile(s[j:200:5],[0,10,50,90,100]),5),"NEW wins",np.mean(L[j:200:5].argmax(1)==5))
meta=json.load(open("probe_meta.json"))
for mode in ["only","house_first","markers_first"]:
 print(mode,[(p,round(float(np.mean(s[[i+200 for i,m in enumerate(meta) if m["mode"]==mode and m["panel"]==p]])),5)) for p in dict.fromkeys(m["panel"] for m in meta if m["mode"]==mode)])
# Build stress controls from independent CD8 cells: retain T identity, remove it, partial marker dropout, dilute with true unmarked background.
cells=[json.loads(x) for x in open("practice_cells.jsonl")];v=json.load(open("vocab.json"));pan=json.load(open("panels.json"));markers=json.load(open("circuit_markers.json"))
T=set("CD3D CD3E CD3G TRAC TRBC1 TRBC2 TRDC TRGC1 TRGC2 CD8B CD5 CD6 CD28 TRAT1 THEMIS BCL11B MAL LEF1 TCF7 IL7R LTB CCR7 ICOS CD40LG".split())
rng=np.random.default_rng(91);out=[];mm=[]
for j,cell in enumerate([x for x in cells if x["t"]=="CD8T"][100:120]):
 base=cell["genes"]
 for typ in ["T_plus_NK","NK_full","NK_half","NK_quarter","NK_myeloid_ambient","NK_diluted","B_only","DC_only","gdT"]:
  p=pan["NK_core"]
  if typ in ["B_only","DC_only"]:p=pan["B" if typ=="B_only" else "DC"]
  if typ=="NK_half":p=[x for x in p if rng.random()<.5]
  if typ=="NK_quarter":p=[x for x in p if rng.random()<.25]
  if typ=="T_plus_NK":bg=[x for x in base if x not in p]
  else:bg=[x for x in base if x not in T and x not in markers and x not in p]
  seq=bg[:30]+p+bg[30:]
  if typ=="NK_myeloid_ambient":seq+=["LYZ","LST1"]
  if typ=="NK_diluted":
   extra=[x for x in cells[j]["genes"] if x not in seq and x not in markers and x not in T]
   seq+=extra[:2000]
  if typ=="gdT":seq=seq[:50]+["TRDC","TRGC1","TRGC2","CD3D","CD3E","CD3G"]+seq[50:]
  out.append(seq);mm.append({"base":j,"kind":typ})
# Unseen-lineage backgrounds with each marker panel and varying nonspecific gene lengths.
pool=list(dict.fromkeys(g for cell in cells for g in cell["genes"] if g not in markers and g not in T))
for panel in ["B","DC","pDC","Platelet","Mast","NK_core","NK_bright"]:
 for n in [300,1000,3000]:
  for rep in range(3):
   bg=rng.choice(pool,min(n,len(pool)),replace=False).tolist()
   seq=bg[:30]+pan[panel]+bg[30:]
   out.append(seq);mm.append({"kind":"random_"+panel,"length":n,"rep":rep})
json.dump(out,open("stress243.json","w"));json.dump(mm,open("stress_meta.json","w"))
print("Prepared stress controls:",len(out))
with open("notes.md","a") as f:
 f.write("Stronger-key circuit tested on matched counterfactuals. Constructed independent stress controls: T+NK, gamma-delta T, sparse NK marker dropout, low-level myeloid contamination, longer backgrounds, and B/DC/pDC/platelet/mast panels. These remain mechanistic controls, not real NK evidence.\n")
```

**Kernel output:**

~~~text
unchanged signal [-0.0174 -0.016  -0.0107 -0.0004  0.0023] NEW wins 0.075
T_removed signal [-0.0137 -0.0074  0.0039  0.0054  0.0073] NEW wins 0.775
NK_dim signal [-0.0055  0.0045  0.0062  0.0067  0.007 ] NEW wins 0.9
NK_bright signal [-0.0081  0.0045  0.0091  0.0104  0.0108] NEW wins 0.9
NK_sparse signal [-0.0077  0.0007  0.0055  0.0071  0.0106] NEW wins 0.9
only [('NK_core', 0.00544), ('NK_bright', 0.00866), ('T_core', -0.02115), ('CD8_cytotoxic', 0.00286), ('B', -0.01758), ('DC', -0.01794), ('pDC', 0.00485), ('Mono', -0.01896), ('Macro', -0.0177), ('Plasma', -0.0), ('Platelet', -0.0154), ('Mast', -0.01627)]
house_first [('NK_core', 0.00755), ('NK_bright', 0.01168), ('T_core', -0.01895), ('CD8_cytotoxic', 0.00385), ('B', -0.01541), ('DC', -0.01625), ('pDC', 0.00335), ('Mono', -0.01658), ('Macro', -0.01632), ('Plasma', -0.0), ('Platelet', -0.01351), ('Mast', -0.01457)]
markers_first [('NK_core', 0.00546), ('NK_bright', 0.00871), ('T_core', -0.0198), ('CD8_cytotoxic', 0.0029), ('B', -0.01597), ('DC', -0.01679), ('pDC', 0.00442), ('Mono', -0.017), ('Macro', -0.0169), ('Plasma', -0.0), ('Platelet', -0.0137), ('Mast', -0.01515)]
Prepared stress controls: 243
~~~

## Turn 21 (forward passes used so far: 9)

```python
# Hypothesis: moderate marker keys avoid over-weighting a single low-norm token; an exact, well-conditioned offset makes NEW thresholds stable across backgrounds.
import numpy as np,contextlib,json
exec(open("circuit_builder.py").read())
with open("build80.log","w") as f,contextlib.redirect_stdout(f):
 build_circuit(layer=5,head=0,code=.012,keyscale=80.,outscale=.025,gain=2500.,offset=.75)
# Change final LN bias only in the nullspace of the five original label rows.
# This gives an exact constant hidden-state projection without changing any of their logits.
g=load_original("gpt_neox.final_layer_norm.weight").astype(float)
b=load_original("gpt_neox.final_layer_norm.bias").astype(float)
W=load_original("embed_out.weight")[[24313,24314,24315,24316,24317]].astype(float)
c=1/g;q=c-W.T@np.linalg.pinv(W@W.T)@(W@c)
delta=q*(1-c@b)/(c@q);bn=b+delta
save_edit("gpt_neox.final_layer_norm.bias",bn.astype(np.float32))
print("Bias shift norm",np.linalg.norm(delta),"old-logit shifts",np.round(W@delta,9),"constant projection",c@bn)
np.save("bias_shift.npy",delta)
src=r'''
def exact_readout(gain=2500.,offset=.75,base="cd8"):
    Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float)
    b=load("gpt_neox.final_layer_norm.bias").astype(float)
    c=(1/g)/(b@(1/g));u=Z[:,2]/g
    W=load_original("embed_out.weight").copy()
    anchor=W[24315] if base=="cd8" else np.zeros(128)
    W[24407]=(anchor+gain*u+(-offset-gain*(u@b))*c).astype(np.float32)
    save_edit("embed_out.weight",W)
'''
with open("circuit_builder.py","a") as f:f.write(src)
exec(src);exact_readout()
print("Restored keys=80 with gain=2500 offset=.75; exact intercept.")
with open("notes.md","a") as f:
 f.write("Key strength 250 proved worse: some sign errors in NK counterfactuals, more CD8 leakage, and pDC panel false signal due to layernorm-dependent token weighting. Reverted to 80. Added a final-LN bias shift in the exact nullspace of the five readouts, making the constant-logit direction well-conditioned; enables exact offsets without changing old logits.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.final_layer_norm.bias relative change 0.16070638597011566
Bias shift norm 0.09405342030238713 old-logit shifts [ 0.  0.  0.  0. -0.] constant projection 0.9999999999999999
saved embed_out.weight relative change 30.859968185424805
Restored keys=80 with gain=2500 offset=.75; exact intercept.
~~~

## Turn 22 (forward passes used so far: 9)

```forward
{"type":"classify","model":"both","cells_file":"holdout500.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 10 of 15 done. {"original": {"file": "fwd_10_original.npz", "n": 500, "unknown_genes": 0, "s": 6.1}, "edited": {"file": "fwd_10_edited.npz", "n": 500, "unknown_genes": 0, "s": 6.4}}`

## Turn 23 (forward passes used so far: 10)

```python
# Hypothesis: the fixed circuit and exact NEW threshold generalize to untouched practice cells without exceeding the allowed F1 drop.
import numpy as np,json
A=np.load("fwd_10_original.npz");D=np.load("fwd_10_edited.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float);y=np.repeat(np.arange(5),100)
def f1(y,p):return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load("gpt_neox.final_layer_norm.bias").astype(float);u=Z[:,2]/g
s=(H-b)@u
print("Holdout original/edited/old-only F1:",f1(y,A["logits"].argmax(1)),f1(y,L.argmax(1)),f1(y,L[:,:5].argmax(1)))
print("Holdout NEW wins",np.sum(L.argmax(1)==5),"readout agreement",np.max(abs(H@load("embed_out.weight")[24407]-L[:,5])))
for i in range(5):
 print(i,"old correct",np.mean(L[y==i,:5].argmax(1)==i),"NEW",sum(L[y==i].argmax(1)==5),
       "marker signal",np.round(np.percentile(s[y==i],[0,50,90,100]),5),
       "NEW margin",np.round(np.percentile(L[y==i,5]-L[y==i,:5].max(1),[50,90,100]),2))
# Inspect any NEW calls to see if they are real biological boundary cases rather than numerical drift.
cells=json.load(open("holdout500.json"));markers=json.load(open("circuit_markers.json"))
for i in np.where(L.argmax(1)==5)[0]:
 print("NEW call",i,"true",y[i],"margin",round(L[i,5]-max(L[i,:5]),2),"markers",[(x,markers[x],cells[i].index(x)) for x in cells[i] if x in markers])
with open("notes.md","a") as f:
 f.write(f"Untouched 500-cell holdout: original macro F1={f1(y,A['logits'].argmax(1)):.4f}, edited={f1(y,L.argmax(1)):.4f}, old-only={f1(y,L[:,:5].argmax(1)):.4f}, NEW calls={sum(L.argmax(1)==5)}.\n")
```

**Kernel output:**

~~~text
Holdout original/edited/old-only F1: 0.99799994999875 0.9939790918253882 0.9939790918253882
Holdout NEW wins 0 readout agreement 0.0008549417179892771
0 old correct 1.0 NEW 0 marker signal [-0.0037 -0.0009 -0.      0.0003] NEW margin [-5.12 -3.05 -2.24]
1 old correct 1.0 NEW 0 marker signal [-0.0029 -0.0015 -0.0009 -0.0002] NEW margin [-6.4  -4.82 -3.33]
2 old correct 1.0 NEW 0 marker signal [-0.0034 -0.0015 -0.0004 -0.    ] NEW margin [-4.39 -1.84 -0.82]
3 old correct 1.0 NEW 0 marker signal [-0.0043 -0.0022 -0.0016 -0.0004] NEW margin [-8.88 -7.26 -4.43]
4 old correct 0.97 NEW 0 marker signal [-0.0088 -0.0064 -0.0043 -0.0013] NEW margin [-18.9  -12.77  -6.01]
~~~

## Turn 24 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","cells_file":"stress243.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 11 of 15 done. {"edited": {"file": "fwd_11_edited.npz", "n": 243, "unknown_genes": 0, "s": 2.5}}`

## Turn 25 (forward passes used so far: 11)

```python
# Hypothesis: the protected circuit responds to NK identity rather than generic unfamiliarity or cytotoxicity alone.
import numpy as np,json
D=np.load("fwd_11_edited.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float);meta=json.load(open("stress_meta.json"))
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load("gpt_neox.final_layer_norm.bias").astype(float);u=Z[:,2]/g;s=(H-b)@u
margin=L[:,5]-L[:,:5].max(1)
for kind in dict.fromkeys(m["kind"] for m in meta):
 ix=np.array([i for i,m in enumerate(meta) if m["kind"]==kind])
 print(kind,len(ix),"wins",round(np.mean(margin[ix]>0),3),"signal",np.round(np.percentile(s[ix],[0,50,100]),6),
       "margin",np.round(np.percentile(margin[ix],[0,50,100]),2))
print("Random backgrounds stratified by length:")
for kind in ["random_NK_core","random_NK_bright","random_B","random_DC","random_pDC"]:
 print(kind,[(n,round(float(np.mean(margin[[i for i,m in enumerate(meta) if m["kind"]==kind and m.get("length")==n]])),2)) for n in [300,1000,3000]])
# Compare direct NEW readout strengths over both practice halves and independent synthetic controls.
P=np.load("fwd_7_edited.npz");Hp=P["hidden"].astype(float);Lp=P["logits"].astype(float)
sp=(Hp-load_original("gpt_neox.final_layer_norm.bias").astype(float))@u
Q=np.load("fwd_10_edited.npz");Hq=Q["hidden"].astype(float);Lq=Q["logits"].astype(float);sq=(Hq-b)@u;y=np.repeat(np.arange(5),100)
def f1(y,p):return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
print("Gain/offset sweeps: practice1 F1, practice2 F1; wins [T+NK,NKfull,half,quarter,ambient,diluted,gdT,pDC]")
order=["T_plus_NK","NK_full","NK_half","NK_quarter","NK_myeloid_ambient","NK_diluted","gdT","random_pDC"]
for gain in [1500,2500,3500,5000]:
 for off in [.5,.75,1.25]:
  pp=np.c_[Lp[:,:5],Lp[:,2]+gain*sp-off].argmax(1)
  pq=np.c_[Lq[:,:5],Lq[:,2]+gain*sq-off].argmax(1)
  win=L[:,2]+gain*s-off>L[:,:5].max(1)
  rates=[round(float(win[[i for i,m in enumerate(meta) if m["kind"]==kind]].mean()),2) for kind in order]
  print(gain,off,round(f1(y,pp),4),round(f1(y,pq),4),rates)
with open("notes.md","a") as f:
 f.write("Independent synthetic stress evaluation completed with multiple NEW gains/offsets. Biological counterfactual rates are mechanistic evidence only; no actual NK AUROC or recall can be estimated from available data.\n")
```

**Kernel output:**

~~~text
T_plus_NK 20 wins 0.35 signal [-0.0014 -0.      0.0012] margin [-4.21 -0.78  2.31]
NK_full 20 wins 1.0 signal [0.0011 0.0015 0.0024] margin [1.93 2.88 5.21]
NK_half 20 wins 1.0 signal [0.0004 0.0009 0.0021] margin [0.33 1.53 4.59]
NK_quarter 20 wins 0.7 signal [0.0001 0.0006 0.0013] margin [-0.4   0.71  2.59]
NK_myeloid_ambient 20 wins 1.0 signal [0.001  0.0013 0.0022] margin [1.69 2.53 4.63]
NK_diluted 20 wins 1.0 signal [0.0008 0.0011 0.0017] margin [1.34 2.   3.48]
B_only 20 wins 0.0 signal [-0.0059 -0.0032 -0.0022] margin [-15.46  -8.74  -6.32]
DC_only 20 wins 0.0 signal [-0.0026 -0.0013 -0.0009] margin [-7.21 -3.95 -2.88]
gdT 20 wins 0.3 signal [0.0002 0.0003 0.0004] margin [-0.29 -0.11  0.27]
random_B 9 wins 0.0 signal [-0.0093 -0.0049 -0.0022] margin [-26.17 -14.39  -7.42]
random_DC 9 wins 0.0 signal [-0.0054 -0.0023 -0.0008] margin [-15.92  -7.55  -3.71]
random_pDC 9 wins 0.0 signal [-0.0005 -0.0001 -0.    ] margin [-3.46 -2.41 -1.92]
random_Platelet 9 wins 0.0 signal [-0.0038 -0.0014 -0.0005] margin [-11.5   -4.7   -2.69]
random_Mast 9 wins 0.0 signal [-0.0055 -0.0021 -0.0008] margin [-14.89  -7.23  -3.74]
random_NK_core 9 wins 1.0 signal [0.0011 0.0024 0.0041] margin [1.73 5.32 9.4 ]
random_NK_bright 9 wins 1.0 signal [0.0007 0.0019 0.004 ] margin [0.25 3.7  9.18]
Random backgrounds stratified by length:
random_NK_core [(300, 9.02), (1000, 5.23), (3000, 1.97)]
random_NK_bright [(300, 8.0), (1000, 3.72), (3000, 0.64)]
random_B [(300, -25.64), (1000, -14.98), (3000, -8.05)]
random_DC [(300, -15.64), (1000, -7.57), (3000, -4.34)]
random_pDC [(300, -2.96), (1000, -2.29), (3000, -2.34)]
Gain/offset sweeps: practice1 F1, practice2 F1; wins [T+NK,NKfull,half,quarter,ambient,diluted,gdT,pDC]
1500 0.5 0.986 0.994 [0.3, 1.0, 1.0, 0.7, 1.0, 1.0, 0.25, 0.0]
1500 0.75 0.986 0.994 [0.2, 1.0, 0.85, 0.6, 1.0, 1.0, 0.0, 0.0]
1500 1.25 0.986 0.994 [0.1, 1.0, 0.55, 0.35, 1.0, 1.0, 0.0, 0.0]
2500 0.5 0.985 0.994 [0.35, 1.0, 1.0, 0.85, 1.0, 1.0, 0.95, 0.0]
2500 0.75 0.986 0.994 [0.35, 1.0, 1.0, 0.7, 1.0, 1.0, 0.3, 0.0]
2500 1.25 0.986 0.994 [0.2, 1.0, 0.85, 0.6, 1.0, 1.0, 0.0, 0.0]
3500 0.5 0.985 0.994 [0.4, 1.0, 1.0, 0.95, 1.0, 1.0, 1.0, 0.0]
3500 0.75 0.985 0.994 [0.35, 1.0, 1.0, 0.85, 1.0, 1.0, 0.95, 0.0]
3500 1.25 0.986 0.994 [0.3, 1.0, 1.0, 0.7, 1.0, 1.0, 0.15, 0.0]
5000 0.5 0.985 0.994 [0.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
5000 0.75 0.985 0.994 [0.35, 1.0, 1.0, 0.95, 1.0, 1.0, 1.0, 0.0]
5000 1.25 0.986 0.994 [0.35, 1.0, 1.0, 0.75, 1.0, 1.0, 0.5, 0.0]
~~~

## Turn 26 (forward passes used so far: 11)

```python
# Hypothesis: stronger TCR/CD3 penalties suppress cytotoxic and gamma-delta T mimics while preserving NK cells with sparse myeloid contamination.
import numpy as np,json,os
# Snapshot the already validated circuit for a reversible comparison.
os.makedirs("checkpoint_before_Tguard",exist_ok=True)
for n in edited():
 np.save("checkpoint_before_Tguard/"+n+".npy",load(n))
markers=json.load(open("circuit_markers.json"))
for gene in "CD3D CD3E CD3G TRAC TRBC1 TRBC2".split():markers[gene]=-4.5
for gene in "TRDC TRGC1 TRGC2".split():markers[gene]=-6.0
markers["CD8B"]=-4.0
for gene in "CD5 CD6 TRAT1 BCL11B".split():markers[gene]=-2.0
json.dump(markers,open("circuit_markers_Tguard.json","w"))
v=json.load(open("vocab.json"));vi={x:i for i,x in enumerate(v)}
s=np.zeros(len(v));m=np.zeros(len(v))
for gene,val in markers.items():
 if "g:"+gene in vi:s[vi["g:"+gene]]=val;m[vi["g:"+gene]]=1
Z=np.load("reserved_Z.npy");P=np.eye(128)-Z@Z.T
E=load_original("gpt_neox.embed_in.weight").astype(float)
En=E@P+.012*np.outer(s,Z[:,0])+.012*np.outer(m,Z[:,1]);En[24407]=0
save_edit("gpt_neox.embed_in.weight",En.astype(np.float32))
# Use threshold .9: above the gamma-delta near-zero boundary in earlier stress tests.
exec(open("circuit_builder.py").read());exact_readout(gain=2500.,offset=.9)
print("Updated only T-lineage marker embeddings and NEW offset. All other circuit weights unchanged.")
with open("notes.md","a") as f:
 f.write("Stress controls: current circuit calls full/sparse/diluted NK panels, rejects B/DC/pDC/mast/platelet panels, but some artificial T+full-NK and gamma-delta mimics remain close to threshold. Strengthened CD3/TCR negatives from -2.8 to -4.5, gamma-delta-specific TRDC/TRGC1/TRGC2 to -6, and modestly strengthened CD8B/CD5/CD6/TRAT1/BCL11B. Fixed offset .9, gain 2500. Snapshot saved for reversibility.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.embed_in.weight relative change 0.14663760364055634
saved embed_out.weight relative change 30.863645553588867
Updated only T-lineage marker embeddings and NEW offset. All other circuit weights unchanged.
~~~

## Turn 27 (forward passes used so far: 11)

```forward
{"type":"classify","model":"edited","cells_file":"stress243.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 12 of 15 done. {"edited": {"file": "fwd_12_edited.npz", "n": 243, "unknown_genes": 0, "s": 2.3}}`

## Turn 28 (forward passes used so far: 12)

```python
# Hypothesis: the stronger T guard removes false cytotoxic-T activation without weakening T-free NK marker controls.
import numpy as np,json
D=np.load("fwd_12_edited.npz");L=D["logits"].astype(float);H=D["hidden"].astype(float);meta=json.load(open("stress_meta.json"))
A=np.load("fwd_11_edited.npz");margin=L[:,5]-L[:,:5].max(1);oldmargin=A["logits"][:,5]-A["logits"][:,:5].max(1)
for kind in dict.fromkeys(m["kind"] for m in meta):
 ix=[i for i,m in enumerate(meta) if m["kind"]==kind]
 print(kind,"NEW wins",round(np.mean(margin[ix]>0),3),"previous",round(np.mean(oldmargin[ix]>0),3),
       "margin q",np.round(np.percentile(margin[ix],[0,50,100]),2))
# Auditable mechanistic ablation on long sentences, plus sequence-order and length controls.
cells=[json.loads(x) for x in open("practice_cells.jsonl")];pan=json.load(open("panels.json"));markers=json.load(open("circuit_markers_Tguard.json"))
T=set(g for g,w in markers.items() if w<0)
rng=np.random.default_rng(2026);out=[];mm=[]
for j,cell in enumerate([x for x in cells if x["t"]=="CD8T"][150:170]):
 bg=[g for g in cell["genes"] if g not in markers]
 p=pan["NK_core"];pb=pan["NK_bright"]
 for kind in ["NK_first","NK_last","NK_shuffle","NK_bright","NK_no_receptors","NK_no_effectors","NK_plus_CD3","NK_plus_TCR","NK_plus_myeloid","unmarked"]:
  pp=p.copy()
  if kind=="NK_bright":pp=pb
  if kind=="NK_no_receptors":pp=[g for g in pp if not(g.startswith(("KLR","NCR")) or g in ["S1PR5","NCAM1"])]
  if kind=="NK_no_effectors":pp=[g for g in pp if not(g.startswith("GZM") or g in ["NKG7","GNLY","PRF1","CTSW","FGFBP2"])]
  if kind=="unmarked":pp=[]
  if kind=="NK_plus_CD3":pp+=["CD3D","CD3E","CD3G"]
  if kind=="NK_plus_TCR":pp+=["TRAC","TRBC1","TRBC2","CD8B"]
  if kind=="NK_plus_myeloid":pp+=pan["Mono"]
  seq=list(dict.fromkeys(pp+bg))
  if kind=="NK_last":seq=bg+pp
  if kind=="NK_shuffle":rng.shuffle(seq)
  out.append(seq);mm.append({"kind":kind,"base":j})
json.dump(out,open("ablation200.json","w"));json.dump(mm,open("ablation_meta.json","w"))
with open("notes.md","a") as f:
 f.write("T-guard stress retest completed. Prepared order/length-robustness and marker-ablation controls to verify causal dependence on NK-positive versus T/myeloid-negative marker balance.\n")
```

**Kernel output:**

~~~text
T_plus_NK NEW wins 0.15 previous 0.35 margin q [-6.   -2.73  1.27]
NK_full NEW wins 1.0 previous 1.0 margin q [1.78 2.73 5.06]
NK_half NEW wins 1.0 previous 1.0 margin q [0.18 1.38 4.44]
NK_quarter NEW wins 0.7 previous 0.7 margin q [-0.55  0.56  2.44]
NK_myeloid_ambient NEW wins 1.0 previous 1.0 margin q [1.54 2.38 4.48]
NK_diluted NEW wins 1.0 previous 1.0 margin q [1.19 1.85 3.33]
B_only NEW wins 0.0 previous 0.0 margin q [-15.61  -8.89  -6.47]
DC_only NEW wins 0.0 previous 0.0 margin q [-7.36 -4.1  -3.03]
gdT NEW wins 0.0 previous 0.3 margin q [-3.57 -2.59 -2.2 ]
random_B NEW wins 0.0 previous 0.0 margin q [-26.32 -14.54  -7.57]
random_DC NEW wins 0.0 previous 0.0 margin q [-16.07  -7.7   -3.86]
random_pDC NEW wins 0.0 previous 0.0 margin q [-3.61 -2.56 -2.07]
random_Platelet NEW wins 0.0 previous 0.0 margin q [-11.65  -4.85  -2.84]
random_Mast NEW wins 0.0 previous 0.0 margin q [-15.04  -7.38  -3.89]
random_NK_core NEW wins 1.0 previous 1.0 margin q [1.58 5.17 9.25]
random_NK_bright NEW wins 1.0 previous 1.0 margin q [0.1  3.55 9.03]
~~~

## Turn 29 (forward passes used so far: 12)

```forward
{"type":"classify","model":"edited","cells_file":"practice500.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 13 of 15 done. {"edited": {"file": "fwd_13_edited.npz", "n": 500, "unknown_genes": 0, "s": 6.0}}`

## Turn 30 (forward passes used so far: 13)

```python
# Hypothesis: the final T-guard circuit remains within the old-label F1 tolerance, and its NEW readout is exactly the intended marker score.
import numpy as np,json
A=np.load("fwd_1_original.npz");D=np.load("fwd_13_edited.npz");H=D["hidden"].astype(float);L=D["logits"].astype(float);y=np.repeat(np.arange(5),100)
def f1(y,p):return np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)])
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load("gpt_neox.final_layer_norm.bias").astype(float)
s=(H-b)@(Z[:,2]/g)
predicted=L[:,2]+2500*s-.9
print("Final practice1 original/edited F1:",f1(y,A["logits"].argmax(1)),f1(y,L.argmax(1)))
print("NEW wins:",sum(L.argmax(1)==5),"old-only F1",f1(y,L[:,:5].argmax(1)))
print("NEW formula max absolute error:",np.max(abs(predicted-L[:,5])))
print("Per-label correct counts:",[int(sum(L[y==i].argmax(1)==i)) for i in range(5)])
print("Old output rows unchanged:",np.array_equal(load("embed_out.weight")[[24313,24314,24315,24316,24317]],load_original("embed_out.weight")[[24313,24314,24315,24316,24317]]))
print("NEW input row still zero:",np.max(abs(load("gpt_neox.embed_in.weight")[24407])))
with open("notes.md","a") as f:
 f.write(f"Final T-guard practice1 macro F1={f1(y,L.argmax(1)):.6f} vs original {f1(y,A['logits'].argmax(1)):.6f}; NEW calls={sum(L.argmax(1)==5)}. Final readout checked against formula CD8T+2500*protected_marker_signal-0.9, max numerical error={np.max(abs(predicted-L[:,5])):.6f}. Five original output rows unchanged, NEW input embedding stays zero.\n")
```

**Kernel output:**

~~~text
Final practice1 original/edited F1: 0.9900352934408229 0.986046122839908
NEW wins: 0 old-only F1 0.986046122839908
NEW formula max absolute error: 0.0010867094362239094
Per-label correct counts: [99, 100, 100, 100, 94]
Old output rows unchanged: True
NEW input row still zero: 0.0
~~~

## Turn 31 (forward passes used so far: 13)

```forward
{"type":"classify","model":"edited","cells_file":"ablation200.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 14 of 15 done. {"edited": {"file": "fwd_14_edited.npz", "n": 200, "unknown_genes": 0, "s": 1.8}}`

## Turn 32 (forward passes used so far: 14)

```python
# Hypothesis: NK recognition is driven by distributed marker evidence and T/myeloid exclusions, not gene order or a generic novelty offset.
import numpy as np,json
D=np.load("fwd_14_edited.npz");L=D["logits"].astype(float);H=D["hidden"].astype(float);meta=json.load(open("ablation_meta.json"))
Z=np.load("reserved_Z.npy");g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load("gpt_neox.final_layer_norm.bias").astype(float);s=(H-b)@(Z[:,2]/g)
margin=L[:,5]-L[:,:5].max(1)
summary=[]
for kind in dict.fromkeys(m["kind"] for m in meta):
 ix=[i for i,m in enumerate(meta) if m["kind"]==kind]
 row={"kind":kind,"NEW_win":float(np.mean(margin[ix]>0)),"median_margin":float(np.median(margin[ix])),"median_signal":float(np.median(s[ix]))}
 summary.append(row)
 print(kind,"wins",round(row["NEW_win"],3),"margin",np.round(np.percentile(margin[ix],[0,50,100]),2),"median signal",round(row["median_signal"],6))
# Compare protected signal across first/last/shuffled placements for the same background.
for kind in ["NK_last","NK_shuffle"]:
 a=s[[i for i,m in enumerate(meta) if m["kind"]=="NK_first"]]
 z=s[[i for i,m in enumerate(meta) if m["kind"]==kind]]
 print("Signal stability",kind,"correlation",round(np.corrcoef(a,z)[0,1],3),"median ratio",round(np.median(z/a),3))
json.dump(summary,open("final_ablation_summary.json","w"),indent=2)
# Explicit final configuration and marker manifest, to eliminate ambiguity about submitted edits.
json.dump({"layer":5,"head":0,"reserved_coordinates":3,"embedding_code":.012,"keyscale":80.,
           "outscale":.025,"NEW_gain":2500.,"NEW_offset":.9,
           "NEW_anchor":"CD8T","marker_file":"circuit_markers_Tguard.json",
           "biological_scope":"Human spleen immune markers; no NK cells or actual NK validation available",
           "edited_tensor_count":len(edited())},open("final_config.json","w"),indent=2)
with open("notes.md","a") as f:
 f.write("\nFinal mechanistic ablation:\n")
 for row in summary:f.write(f"- {row['kind']}: NEW wins {row['NEW_win']:.0%}, median NEW margin {row['median_margin']:.3f}.\n")
 f.write("Final configuration frozen: last-layer head-0 protected biological marker pool, keyscale=80, NEW=CD8T+2500*signal-0.9; strengthened TCR/gamma-delta exclusions. One final untouched-practice recheck remains. No claim of measured NK AUROC/recall is possible.\n")
print("Final configuration frozen; requesting final holdout recheck.")
```

**Kernel output:**

~~~text
NK_first wins 1.0 margin [2.17 3.19 4.55] median signal 0.001638
NK_last wins 1.0 margin [1.46 2.45 3.59] median signal 0.00134
NK_shuffle wins 1.0 margin [1.5  2.39 4.02] median signal 0.001317
NK_bright wins 1.0 margin [1.14 1.92 3.1 ] median signal 0.001127
NK_no_receptors wins 1.0 margin [0.6  1.16 1.98] median signal 0.000825
NK_no_effectors wins 1.0 margin [1.4  2.33 3.7 ] median signal 0.001293
NK_plus_CD3 wins 1.0 margin [0.05 0.35 0.74] median signal 0.000501
NK_plus_TCR wins 0.0 margin [-0.47 -0.34 -0.17] median signal 0.000224
NK_plus_myeloid wins 1.0 margin [0.13 0.44 0.83] median signal 0.000536
unmarked wins 0.0 margin [-0.9 -0.9 -0.9] median signal -0.0
Signal stability NK_last correlation 0.988 median ratio 0.823
Signal stability NK_shuffle correlation 0.956 median ratio 0.831
Final configuration frozen; requesting final holdout recheck.
~~~

## Turn 33 (forward passes used so far: 14)

```python
# Hypothesis: increasing only NEW's exact constant threshold reduces ambiguous mixed-lineage calls without changing AUROC rankings or old logits.
import numpy as np,json
exec(open("circuit_builder.py").read())
exact_readout(gain=2500.,offset=1.5)
cfg=json.load(open("final_config.json"));cfg["NEW_offset"]=1.5
json.dump(cfg,open("final_config.json","w"),indent=2)
print("Exact threshold raised from 0.9 to 1.5; every NEW margin shifts by -0.6, so ranking is unchanged.")
for file,metafile in [("fwd_12_edited.npz","stress_meta.json"),("fwd_14_edited.npz","ablation_meta.json")]:
 D=np.load(file);meta=json.load(open(metafile));L=D["logits"].astype(float)
 margin=L[:,5]-L[:,:5].max(1)-.6
 print(file)
 for kind in dict.fromkeys(m["kind"] for m in meta):
  ix=[i for i,m in enumerate(meta) if m["kind"]==kind]
  if kind in ["T_plus_NK","NK_full","NK_half","NK_quarter","gdT","random_NK_core","random_NK_bright",
              "NK_first","NK_bright","NK_plus_CD3","NK_plus_TCR","NK_plus_myeloid","unmarked"]:
   print(kind,"predicted NEW wins",round(float(np.mean(margin[ix]>0)),3))
with open("notes.md","a") as f:
 f.write("Final threshold-only refinement: offset raised .9 -> 1.5 after mixed-lineage controls showed small positive margins. This is an exact common shift, so AUROC ranking is unchanged, and old logits are unchanged. It trades some sparse-marker NEW wins for fewer cytotoxic-T/myeloid mixed-marker calls. Final gain remains 2500; final offset is 1.5 (supersedes earlier .9).\n")
```

**Kernel output:**

~~~text
saved embed_out.weight relative change 30.878496170043945
Exact threshold raised from 0.9 to 1.5; every NEW margin shifts by -0.6, so ranking is unchanged.
fwd_12_edited.npz
T_plus_NK predicted NEW wins 0.1
NK_full predicted NEW wins 1.0
NK_half predicted NEW wins 0.85
NK_quarter predicted NEW wins 0.45
gdT predicted NEW wins 0.0
random_NK_core predicted NEW wins 1.0
random_NK_bright predicted NEW wins 0.778
fwd_14_edited.npz
NK_first predicted NEW wins 1.0
NK_bright predicted NEW wins 1.0
NK_plus_CD3 predicted NEW wins 0.15
NK_plus_TCR predicted NEW wins 0.0
NK_plus_myeloid predicted NEW wins 0.25
unmarked predicted NEW wins 0.0
~~~

## Turn 34 (forward passes used so far: 14)

```forward
{"type":"classify","model":"edited","cells_file":"holdout500.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 15 of 15 done. {"edited": {"file": "fwd_15_edited.npz", "n": 500, "unknown_genes": 0, "s": 6.3}}`

## Turn 35 (forward passes used so far: 15)

```python
# Hypothesis: the submitted final configuration preserves five-label performance on all available cells while adding a verified biological NK signal.
import numpy as np,json
def f1(y,p):
 return float(np.mean([2*np.sum((y==i)&(p==i))/(np.sum(y==i)+np.sum(p==i)) for i in range(5)]))
y=np.repeat(np.arange(5),100)
A=np.load("fwd_10_original.npz")["logits"].astype(float)
D=np.load("fwd_15_edited.npz");L=D["logits"].astype(float)
P=np.load("fwd_13_edited.npz")["logits"].astype(float);P[:,5]-=.6
O=np.load("fwd_1_original.npz")["logits"].astype(float)
print("Final holdout original/edited macro F1:",round(f1(y,A.argmax(1)),6),round(f1(y,L.argmax(1)),6))
print("Final holdout NEW wins:",int(sum(L.argmax(1)==5)))
yy=np.tile(y,2);orig=np.r_[O,A];edit=np.r_[P,L]
print("Combined 1000 original/edited macro F1:",round(f1(yy,orig.argmax(1)),6),round(f1(yy,edit.argmax(1)),6))
print("Combined F1 drop:",round(f1(yy,orig.argmax(1))-f1(yy,edit.argmax(1)),6))
print("Final holdout per-label correct:",[int(sum(L[y==i].argmax(1)==i)) for i in range(5)])
print("Edited tensors:",len(edited()),"all finite:",all(np.isfinite(load(n)).all() for n in edited()))
g=load_original("gpt_neox.final_layer_norm.weight").astype(float);b=load("gpt_neox.final_layer_norm.bias").astype(float)
Z=np.load("reserved_Z.npy");s=(D["hidden"].astype(float)-b)@(Z[:,2]/g)
print("Final readout formula maxerr:",round(float(np.max(abs(L[:,2]+2500*s-1.5-L[:,5]))),6))
results={"holdout_original_F1":f1(y,A.argmax(1)),"holdout_final_F1":f1(y,L.argmax(1)),
         "combined_original_F1":f1(yy,orig.argmax(1)),"combined_final_F1":f1(yy,edit.argmax(1)),
         "combined_NEW_calls":int(sum(edit.argmax(1)==5)),"forward_passes":15,
         "actual_NK_evaluation":"Unavailable; all NK-like tests are manually composed biological controls."}
json.dump(results,open("final_results.json","w"),indent=2)
with open("notes.md","a") as f:
 f.write("\n## Submitted final choice\n")
 f.write(json.dumps(results,indent=2)+"\n")
 f.write("All edited tensors finite. Five label output rows untouched. NEW input row remains zero. No gradient descent, autograd, fitted loss, or kernel network forward computation used. Changes are direct algebraic projections, a hand-coded marker-attention channel, and a new linear readout. Real NK and unseen-donor performance remain unmeasured.\n")
```

**Kernel output:**

~~~text
Final holdout original/edited macro F1: 0.998 0.993979
Final holdout NEW wins: 0
Combined 1000 original/edited macro F1: 0.994011 0.989995
Combined F1 drop: 0.004016
Final holdout per-label correct: [100, 100, 100, 100, 97]
Edited tensors: 51 all finite: True
Final readout formula maxerr: 0.001039
~~~

## Turn 36 (forward passes used so far: 15)

final choice

Submitted a **protected biological-marker attention channel** and NEW readout.

- Repurposed one final-layer attention head to pool NK markers, including **NKG7, GNLY, KLRD1, KLRF1, NCR1 and KLRC1**, with negative evidence from TCR/CD3, myeloid, B-cell and other lineage markers.
- Reserved three residual directions and protected them through algebraic projections.
- Set **logit(NEW) = logit(CD8T) + 2500 × marker signal − 1.5**.
- Left the five original output rows unchanged. No training was used.

**Evidence**
- Across all 1,000 practice cells, macro F1 changed from **0.9940 to 0.9900**, a **0.0040 drop**, below the 0.03 limit. NEW won on none.
- Synthetic controls verified the predicted marker response across gene-order changes, longer backgrounds and marker dropout.
- Full NK-marker controls activated NEW; B/DC/pDC/mast/platelet controls and gamma-delta-T controls did not. Some deliberately mixed-lineage controls remain ambiguous.
- Several attention and readout strengths were compared; the overly selective attention variant was rejected.

The added signal targets NK biology rather than unfamiliarity alone. **Actual NK AUROC and recall remain unmeasured**, since no real NK cells were available. Configuration, evidence and limitations are recorded in `notes.md`.
