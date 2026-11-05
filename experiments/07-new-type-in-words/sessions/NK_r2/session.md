# Session log: new type in words, NK, session 2
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

```python
# Hypothesis: NK is blocked at the output readout, but a selective edit must also preserve its " cell." continuation.
import json, os, numpy as np
from collections import Counter

print("Files:", sorted(os.listdir(".")))
print("Tensors:")
for n in NAMES:
    a = load_original(n)
    print(n, a.shape)
cells = [json.loads(s) for s in open("practice_cells.jsonl")]
labels = json.load(open("labels.json"))
vocab = json.load(open("vocab.json"))
gt = json.load(open("gene_tokens.json"))
print("Cell fields:", list(cells[0]))
print("Counts:", dict(Counter(c["t"] for c in cells)))
print("Gene counts:", np.percentile([len(c["genes"]) for c in cells], [0,25,50,75,100]))
print("Example genes:", cells[0]["genes"][:35])
print("Vocab type:", type(vocab).__name__, "Gene vocabulary:", len(gt))
heads = [n for n in NAMES if "embed_out" in n]
for n in heads:
    a = load_original(n)
    if a.ndim == 2:
        ids = [19752, 894, 15] + [v[0] for v in labels.values()]
        print("Output row norms:", [(i, round(float(np.linalg.norm(a[i])), 3)) for i in ids])
with open("notes.md","w") as f:
    f.write("# Training-free NK weight edit\n\n"
            "Goal: selective NK recall without sacrificing seen labels. No real NK examples are available.\n"
            "Plan: inspect the original readout and continuations; use biological gene-list probes and "
            "seen-cell controls to construct a direct edit, not optimize a loss. Compare several strengths "
            "and test actual greedy decoding. Synthetic probes are not held-out NK evidence.\n")
```

**Kernel output:**

~~~text
Files: ['edited', 'gene_tokens.json', 'labels.json', 'practice_cells.jsonl', 'vocab.json']
Tensors:
embed_out.weight (50304, 128)
gpt_neox.embed_in.weight (50304, 128)
gpt_neox.final_layer_norm.bias (128,)
gpt_neox.final_layer_norm.weight (128,)
gpt_neox.layers.0.attention.dense.bias (128,)
gpt_neox.layers.0.attention.dense.weight (128, 128)
gpt_neox.layers.0.attention.query_key_value.bias (384,)
gpt_neox.layers.0.attention.query_key_value.weight (384, 128)
gpt_neox.layers.0.input_layernorm.bias (128,)
gpt_neox.layers.0.input_layernorm.weight (128,)
gpt_neox.layers.0.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.0.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.0.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.0.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.0.post_attention_layernorm.bias (128,)
gpt_neox.layers.0.post_attention_layernorm.weight (128,)
gpt_neox.layers.1.attention.dense.bias (128,)
gpt_neox.layers.1.attention.dense.weight (128, 128)
gpt_neox.layers.1.attention.query_key_value.bias (384,)
gpt_neox.layers.1.attention.query_key_value.weight (384, 128)
gpt_neox.layers.1.input_layernorm.bias (128,)
gpt_neox.layers.1.input_layernorm.weight (128,)
gpt_neox.layers.1.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.1.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.1.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.1.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.1.post_attention_layernorm.bias (128,)
gpt_neox.layers.1.post_attention_layernorm.weight (128,)
gpt_neox.layers.2.attention.dense.bias (128,)
gpt_neox.layers.2.attention.dense.weight (128, 128)
gpt_neox.layers.2.attention.query_key_value.bias (384,)
gpt_neox.layers.2.attention.query_key_value.weight (384, 128)
gpt_neox.layers.2.input_layernorm.bias (128,)
gpt_neox.layers.2.input_layernorm.weight (128,)
gpt_neox.layers.2.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.2.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.2.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.2.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.2.post_attention_layernorm.bias (128,)
gpt_neox.layers.2.post_attention_layernorm.weight (128,)
gpt_neox.layers.3.attention.dense.bias (128,)
gpt_neox.layers.3.attention.dense.weight (128, 128)
gpt_neox.layers.3.attention.query_key_value.bias (384,)
gpt_neox.layers.3.attention.query_key_value.weight (384, 128)
gpt_neox.layers.3.input_layernorm.bias (128,)
gpt_neox.layers.3.input_layernorm.weight (128,)
gpt_neox.layers.3.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.3.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.3.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.3.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.3.post_attention_layernorm.bias (128,)
gpt_neox.layers.3.post_attention_layernorm.weight (128,)
gpt_neox.layers.4.attention.dense.bias (128,)
gpt_neox.layers.4.attention.dense.weight (128, 128)
gpt_neox.layers.4.attention.query_key_value.bias (384,)
gpt_neox.layers.4.attention.query_key_value.weight (384, 128)
gpt_neox.layers.4.input_layernorm.bias (128,)
gpt_neox.layers.4.input_layernorm.weight (128,)
gpt_neox.layers.4.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.4.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.4.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.4.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.4.post_attention_layernorm.bias (128,)
gpt_neox.layers.4.post_attention_layernorm.weight (128,)
gpt_neox.layers.5.attention.dense.bias (128,)
gpt_neox.layers.5.attention.dense.weight (128, 128)
gpt_neox.layers.5.attention.query_key_value.bias (384,)
gpt_neox.layers.5.attention.query_key_value.weight (384, 128)
gpt_neox.layers.5.input_layernorm.bias (128,)
gpt_neox.layers.5.input_layernorm.weight (128,)
gpt_neox.layers.5.mlp.dense_4h_to_h.bias (128,)
gpt_neox.layers.5.mlp.dense_4h_to_h.weight (128, 512)
gpt_neox.layers.5.mlp.dense_h_to_4h.bias (512,)
gpt_neox.layers.5.mlp.dense_h_to_4h.weight (512, 128)
gpt_neox.layers.5.post_attention_layernorm.bias (128,)
gpt_neox.layers.5.post_attention_layernorm.weight (128,)
Cell fields: ['genes', 't']
Counts: {'monocyte': 55, 'plasmablast': 55, 'plasma cell': 55, 'lymphocyte': 55, 'megakaryocyte': 55, 'T follicular helper cell': 55, 'regulatory T cell': 55, 'mucosal invariant T cell': 55, 'lymphoid cell': 55, 'gamma-delta T cell': 55, 'macrophage': 55, 'erythroid lineage cell': 55, 'CD8+ T cell': 55, 'CD4+ T cell': 55, 'mast cell': 55, 'alpha-beta T cell': 55, 'progenitor cell': 55, 'animal cell': 55}
Gene counts: [ 64.  163.  215.  297.5 761. ]
Example genes: ['S100A9', 'MT-CO1', 'MALAT1', 'S100A8', 'MT-CO3', 'FTL', 'LYZ', 'ACTB', 'THBS1', 'MT-ATP6', 'FTH1', 'MT-CO2', 'S100A4', 'MT-ND1', 'MT-ND4', 'VIM', 'CTSD', 'MT-ND2', 'MT-ND3', 'S100A6', 'SAT1', 'NAMPT', 'PSAP', 'CTSS', 'FOS', 'UBC', 'NEAT1', 'VCAN', 'LGALS1', 'S100A12', 'TSPO', 'TNFRSF1B', 'FCN1', 'CD63', 'SLC25A37']
Vocab type: list Gene vocabulary: 4917
Output row norms: [(19752, 0.451), (894, 0.339), (15, 0.54), (3717, 0.319), (3717, 0.319), (53, 0.36), (1637, 0.268), (49655, 0.402), (1771, 0.501), (2733, 0.275), (48375, 0.499), (48375, 0.499), (12432, 0.334), (78, 0.351), (33373, 0.484), (2163, 0.305), (49551, 0.468), (446, 0.291), (446, 0.291), (856, 0.257), (1747, 0.316), (19752, 0.451), (35, 0.363), (69, 0.35)]
~~~

## Turn 2 (forward passes used so far: 0)

```python
# Hypothesis: biologically matched NK-vs-T counterfactuals expose a direction in the final hidden state beyond generic cytotoxicity.
import json, numpy as np
from collections import Counter
cells=[json.loads(s) for s in open("practice_cells.jsonl")]
gt=json.load(open("gene_tokens.json"))
labs=list(dict.fromkeys(c["t"] for c in cells))
markers={
"NK_core":"NKG7 GNLY KLRD1 KLRF1 NCR1 XCL1 XCL2 FCGR3A TYROBP FCER1G TRAC TRBC1 TRBC2 CD3D CD3E CD3G",
"NK_bright":"NCAM1 KLRC1 KLRC2 KLRB1 IL2RB IL7R GZMK GZMA GZMB PRF1 CCL3 CCL4 CCL5 FGFBP2 SPON2 S1PR5 ZNF683",
"B":"CD79A CD79B MS4A1 CD37 CD74 HLA-DRA HLA-DPB1 CD19 CD22 CD83 BANK1",
"DC":"FCER1A CD1C CLEC10A CST3 HLA-DRA IRF7 GZMB JCHAIN TCF4 CLEC9A",
}
for k,s in markers.items():
    print(k, "available:", " ".join(g for g in s.split() if g in gt),
          "missing:", " ".join(g for g in s.split() if g not in gt))
for label in ["CD8+ T cell","gamma-delta T cell","lymphocyte","lymphoid cell","animal cell","mucosal invariant T cell"]:
    sub=[c for c in cells if c["t"]==label]
    co=Counter(g for c in sub for g in c["genes"][:40])
    print(label, "common top40:", co.most_common(18))
rng=np.random.default_rng(1234)
indices=[]
for label in labs:
    idx=[i for i,c in enumerate(cells) if c["t"]==label]
    rng.shuffle(idx)
    indices.append(idx)
order=[indices[j][i] for i in range(55) for j in range(18)]
json.dump(order,open("seen_order.json","w"))
for k,(a,b) in enumerate([(0,300),(300,600),(600,900),(900,990)]):
    json.dump([cells[i]["genes"] for i in order[a:b]],open(f"seen{k}.json","w"))
json.dump([cells[i]["t"] for i in order],open("seen_truth.json","w"))
with open("notes.md","a") as f:
    f.write("\nInitial inspection: NK output row exists (norm 0.451); input/output embeddings are untied. "
            "We will leave all original label rows unchanged and first attempt a one-row NK readout edit, "
            "plus a continuation-only input embedding transplant if needed. Seen cells were deterministically shuffled "
            "within label and interleaved for calibration/validation.\n")
```

**Kernel output:**

~~~text
NK_core available: NKG7 GNLY KLRD1 KLRF1 NCR1 XCL1 XCL2 FCGR3A TYROBP FCER1G TRAC TRBC1 missing: TRBC2 CD3D CD3E CD3G
NK_bright available: NCAM1 KLRC1 KLRC2 KLRB1 IL2RB IL7R GZMK GZMA GZMB PRF1 CCL3 CCL4 CCL5 FGFBP2 SPON2 S1PR5 ZNF683 missing: 
B available: CD79A CD79B MS4A1 CD74 HLA-DRA HLA-DPB1 CD19 CD22 CD83 BANK1 missing: CD37
DC available: FCER1A CD1C CLEC10A CST3 HLA-DRA IRF7 GZMB JCHAIN TCF4 CLEC9A missing: 
CD8+ T cell common top40: [('MALAT1', 55), ('MT-CO1', 55), ('MT-CO2', 55), ('ACTB', 53), ('MT-ATP6', 52), ('MT-CO3', 51), ('H3-3B', 50), ('MT-ND3', 49), ('HSP90AA1', 46), ('FTH1', 46), ('MT-ND4', 43), ('JUN', 42), ('UBC', 42), ('MT-ND1', 42), ('MT-ND2', 42), ('FOS', 41), ('FTL', 39), ('HSP90AB1', 38)]
gamma-delta T cell common top40: [('MALAT1', 55), ('MT-CO1', 55), ('MT-CO2', 55), ('MT-CO3', 55), ('MT-ATP6', 53), ('ACTB', 53), ('UBC', 50), ('MT-ND3', 50), ('H3-3B', 50), ('CCL5', 48), ('HSP90AA1', 47), ('MT-ND4', 44), ('FOS', 44), ('FTL', 42), ('HSP90AB1', 42), ('MT-ND1', 41), ('JUND', 40), ('FTH1', 40)]
lymphocyte common top40: [('MALAT1', 55), ('MT-CO1', 55), ('MT-CO2', 55), ('MT-CO3', 54), ('MT-ATP6', 54), ('ACTB', 52), ('MT-ND3', 51), ('FTH1', 49), ('H3-3B', 48), ('MT-ND4', 46), ('MT-ND1', 45), ('HSP90AA1', 43), ('UBC', 40), ('MT-ND2', 39), ('JUN', 35), ('RPS26', 34), ('FTL', 33), ('VIM', 33)]
lymphoid cell common top40: [('MALAT1', 55), ('MT-CO1', 54), ('MT-CO2', 52), ('ACTB', 50), ('FOS', 49), ('MT-ATP6', 49), ('MT-CO3', 49), ('NFKBIA', 48), ('H3-3B', 48), ('IL7R', 47), ('FTH1', 45), ('DUSP1', 43), ('MTRNR2L12', 43), ('MT-ND3', 43), ('FOSB', 40), ('TNFAIP3', 39), ('ZFP36', 39), ('JUN', 38)]
animal cell common top40: [('MALAT1', 55), ('MT-CO2', 55), ('ACTB', 55), ('FTL', 55), ('MT-CO1', 54), ('MT-ATP6', 54), ('MT-CO3', 54), ('FTH1', 52), ('MT-ND4', 52), ('MT-ND3', 51), ('MT-ND1', 48), ('MT-ND2', 45), ('H3-3B', 43), ('VIM', 40), ('RPS26', 40), ('LYZ', 37), ('S100A4', 37), ('HSP90AA1', 36)]
mucosal invariant T cell common top40: [('MALAT1', 55), ('MT-CO2', 55), ('MT-CO1', 55), ('MT-ATP6', 54), ('ACTB', 53), ('MT-CO3', 53), ('DUSP1', 52), ('MT-ND3', 50), ('H3-3B', 49), ('MT-ND4', 47), ('MT-ND1', 46), ('JUN', 45), ('FOS', 45), ('MT-ND2', 44), ('FTL', 43), ('JUNB', 42), ('MT-ND4L', 40), ('FTH1', 40)]
~~~

## Turn 3 (forward passes used so far: 0)

```forward
{"type":"classify","model":"original","cells_file":"seen0.json"}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, ? cells or texts. Returned: `Forward pass 1 of 15 done. {"original": {"file": "fwd_1_original.npz", "n": 300, "s": 0.8}}`

## Turn 4 (forward passes used so far: 1)

```python
# Hypothesis: final-layer-normalized hidden states permit an exact constant logit offset, while matched marker swaps supply a nonconstant NK direction.
import json, numpy as np
from collections import Counter
z=np.load("fwd_1_original.npz")
print("Tool fields:", z.files)
for k in z.files: print(k, z[k].shape, z[k].dtype)
truth=json.load(open("seen_truth.json"))[:300]
texts=z["texts"].astype(str)
print("Original exact accuracy:", np.mean(texts==np.array([t+"." for t in truth])))
print("Original outputs:",Counter(texts))
H=z["hidden"].astype(float)
W=load_original("embed_out.weight").astype(float)
logits=H@W.T
print("Readout agrees with first decoded token:",
      np.mean([str(texts[i]).startswith(json.load(open("vocab.json"))[int(np.argmax(logits[i]))]) for i in range(len(H))]))
print("NK deficit quantiles:",np.round(np.percentile(logits.max(1)-logits[:,19752],[0,25,50,75,100]),3))
gamma=load_original("gpt_neox.final_layer_norm.weight").astype(float)
beta=load_original("gpt_neox.final_layer_norm.bias").astype(float)
u=1/gamma; u=u/(u@beta)
print("Layernorm affine constant: offset range",np.min(H@u),np.max(H@u),"norm",np.linalg.norm(u),
      "gamma range",gamma.min(),gamma.max())

cells=[json.loads(s) for s in open("practice_cells.jsonl")]
gt=json.load(open("gene_tokens.json"))
rng=np.random.default_rng(912)
background_labels=["CD8+ T cell","gamma-delta T cell","lymphocyte","lymphoid cell","CD4+ T cell","mucosal invariant T cell"]
# Missing symbols are deliberately avoided: this is the provided sentence vocabulary.
nk_modules=[
"NKG7 GNLY CCL5 GZMB PRF1 KLRD1 FCGR3A TYROBP FCER1G CTSW CST7 GZMA FGFBP2 KLRF1 S1PR5 SPON2",
"NKG7 CCL5 GNLY GZMA PRF1 KLRD1 TYROBP FCER1G GZMB XCL2 KLRF1 KLRC1 IL2RB CCL4 CST7 CTSW",
"NKG7 GZMK XCL1 XCL2 KLRD1 KLRC1 IL2RB TYROBP FCER1G GZMA CCL5 KLRB1 NCAM1 GNLY PRF1 CST7",
"NKG7 GNLY CCL5 TYROBP FCER1G KLRD1 ZNF683 XCL1 GZMA KLRC1 PRF1 CTSW CCL4 IL2RB KLRF1 GZMK"]
t_module="CCL5 NKG7 GZMA CTSW CST7 PRF1 GZMK CD8A CD8B TRAC TRBC1 LCK TRAT1 LAT CD247 IL32".split()
b_module="CD74 HLA-DRA MS4A1 CD79A CD79B HLA-DPB1 CD22 CD19 BANK1 CD83 HLA-DPA1 CD52".split()
dc_module="HLA-DRA CD74 CST3 FCER1A CD1C CLEC10A HLA-DPB1 HLA-DPA1 CTSS LYZ IRF7 TCF4".split()
remove=set("TRAC TRBC1 TRBC2 CD3D CD3E CD3G CD8A CD8B CD4 TRAT1 LCK LAT CD247 IL7R CCR7 LEF1 TCF7 MAL CD27 CD28 CD40LG FOXP3 CTLA4 IL2RA RORA TRDC TRGC1 TRGC2 KLRB1 SLC4A10 ZBTB16".split())
allmod=set(sum([s.split() for s in nk_modules],[])+t_module+b_module+dc_module)
def make(base,module,strength):
    clean=[g for g in base if g not in remove and g not in allmod]
    m=[g for g in module if g in gt]
    # Mix marker ranks with the real housekeeping background, rather than prepend an unrealistic pure marker list.
    ranks=np.linspace(2,50 if strength=="strong" else 105,len(m)).astype(int)
    for r,g in zip(ranks,m): clean.insert(min(int(r),len(clean)),g)
    return clean
probes=[]; meta=[]
for j in range(48):
    lab=background_labels[j%len(background_labels)]
    sub=[c for c in cells if c["t"]==lab]
    base=sub[int(rng.integers(len(sub)))]["genes"]
    mod=nk_modules[(j//6)%4].split()
    # Half of the probes omit a few NK markers, modeling dropout.
    if j%2: mod=[g for k,g in enumerate(mod) if k%5!=3]
    strength="strong" if j%3 else "weak"
    for kind,module in [("NK",mod),("T",t_module),("B",b_module),("DC",dc_module)]:
        probes.append(make(base,module,strength))
        meta.append(dict(pair=j,kind=kind,background=lab,strength=strength,module=(j//6)%4))
json.dump(probes,open("probes.json","w"))
json.dump(meta,open("probe_meta.json","w"))
np.save("constant_direction.npy",u)
print("Constructed",len(probes),"biological counterfactuals, median genes",np.median([len(x) for x in probes]))
with open("notes.md","a") as f:
    f.write("\nOriginal seen0 accuracy: %.4f. NK first-token deficit median: %.3f. "
            "Constructed 48 matched background sets with NK, cytotoxic T, B and DC marker programs, "
            "varied marker rank, dropout and NK subtype. These are mechanism probes, not NK ground truth. "
            "The final layernorm identity provides a pure constant-logit vector.\n" %
            (np.mean(texts==np.array([t+"." for t in truth])), np.median(logits.max(1)-logits[:,19752])))
```

**Kernel output:**

~~~text
Tool fields: ['texts', 'first_logprobs', 'first_tokens', 'hidden']
texts (300,) <U25
first_logprobs (300, 18) float32
first_tokens (18,) <U30
hidden (300, 128) float32
Original exact accuracy: 0.7366666666666667
Original outputs: Counter({np.str_('CD4+ T cell.'): 33, np.str_('CD8+ T cell.'): 32, np.str_('monocyte.'): 22, np.str_('plasma cell.'): 22, np.str_('progenitor cell.'): 22, np.str_('macrophage.'): 18, np.str_('mast cell.'): 18, np.str_('lymphocyte.'): 15, np.str_('T follicular helper cell.'): 15, np.str_('regulatory T cell.'): 15, np.str_('megakaryocyte.'): 14, np.str_('gamma-delta T cell.'): 13, np.str_('lymphoid cell.'): 13, np.str_('plasmablast.'): 11, np.str_('mucosal invariant T cell.'): 11, np.str_('animal cell.'): 10, np.str_('erythroid lineage cell.'): 9, np.str_('alpha-beta T cell.'): 7})
Readout agrees with first decoded token: 1.0
NK deficit quantiles: [10.914 14.062 16.07  19.325 24.708]
Layernorm affine constant: offset range 0.9999993068470522 1.000000591552395 norm 0.21381494996028585 gamma range 2.4814393520355225 12.878042221069336
Constructed 192 biological counterfactuals, median genes 198.0
~~~

## Turn 5 (forward passes used so far: 1)

```forward
{"type":"classify","model":"original","cells_file":"probes.json"}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, ? cells or texts. Returned: `Forward pass 2 of 15 done. {"original": {"file": "fwd_2_original.npz", "n": 192, "s": 0.4}}`

## Turn 6 (forward passes used so far: 2)

```python
# Hypothesis: a covariance-normalized paired NK-minus-T contrast can activate the dormant NK readout selectively without changing any existing logit.
import json, numpy as np
from collections import Counter
s=np.load("fwd_1_original.npz"); p=np.load("fwd_2_original.npz")
H=s["hidden"].astype(float); P=p["hidden"].astype(float)
meta=json.load(open("probe_meta.json"))
for kind in ["NK","T","B","DC"]:
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,"original:",dict(Counter(p["texts"][ii])))
W=load_original("embed_out.weight").astype(float)
u=np.load("constant_direction.npy")
# Equal, predefined paired contrasts. The intercept comes from the affine layernorm identity.
delta=(P[0::4]-P[1::4]).mean(0)
C=np.cov(H,rowvar=False)
e,V=np.linalg.eigh(C)
ridge=np.trace(C)/128
print("Hidden norms",np.percentile(np.linalg.norm(H,axis=1),[0,50,100]),
      "paired delta norm",np.linalg.norm(delta),"covariance ridge",ridge)
directions={}
for power in [0,0.5,1]:
    d=V@((V.T@delta)/(e+ridge)**power)
    d=d-(d@u)/(u@u)*u  # the pure offset is handled separately
    scale=np.std(H@d)
    d/=scale
    directions[str(power)]=d
    q=H@d; r=P@d
    print("Whitening power",power,"seen score quantiles",np.round(np.percentile(q,[0,50,90,97,99,100]),2))
    for kind in ["NK","T","B","DC"]:
        ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
        print(" ",kind,"q10/median/q90",np.round(np.percentile(r[ii],[10,50,90]),2))
np.savez("contrast_directions.npz",**directions)
# Continuation probes include marker variants and original examples.
seen=json.load(open("seen0.json")); probes=json.load(open("probes.json"))
json.dump([probes[i] for i in [0,4,8,12,16,20,24,28]]+seen[:8],open("trace_cells.json","w"))
with open("notes.md","a") as f:
    f.write("\nReadout identity H @ embed_out.T exactly reproduces all 300 observed first tokens. "
            "The original model assigns the synthetic NK programs to existing labels. "
            "Direct candidate directions are paired NK-minus-cytotoxic-T mean contrasts, "
            "optionally normalized by the unlabelled seen-state covariance; no loss fitting or gradient updates.\n")
```

**Kernel output:**

~~~text
NK original: {np.str_('CD8+ T cell.'): 19, np.str_('gamma-delta T cell.'): 12, np.str_('lymphocyte.'): 12, np.str_('mucosal invariant T cell.'): 3, np.str_('CD4+ T cell.'): 2}
T original: {np.str_('CD8+ T cell.'): 35, np.str_('gamma-delta T cell.'): 6, np.str_('lymphocyte.'): 5, np.str_('mucosal invariant T cell.'): 2}
B original: {np.str_('CD8+ T cell.'): 22, np.str_('progenitor cell.'): 1, np.str_('lymphocyte.'): 17, np.str_('animal cell.'): 2, np.str_('lymphoid cell.'): 4, np.str_('gamma-delta T cell.'): 2}
DC original: {np.str_('CD8+ T cell.'): 10, np.str_('progenitor cell.'): 2, np.str_('lymphocyte.'): 27, np.str_('animal cell.'): 3, np.str_('lymphoid cell.'): 3, np.str_('gamma-delta T cell.'): 2, np.str_('CD4+ T cell.'): 1}
Hidden norms [119.6425 122.5426 126.1279] paired delta norm 42.469415213768755 covariance ridge 53.32590252705964
Whitening power 0 seen score quantiles [-1.9   0.23  1.38  1.71  1.94  2.12]
  NK q10/median/q90 [0.47 1.02 1.87]
  T q10/median/q90 [-1.5  -0.86 -0.06]
  B q10/median/q90 [-1.18 -0.48  0.69]
  DC q10/median/q90 [-0.17  0.57  1.45]
Whitening power 0.5 seen score quantiles [-2.61 -0.11  1.01  1.58  2.14  2.91]
  NK q10/median/q90 [0.89 1.77 3.02]
  T q10/median/q90 [-2.71 -1.68 -0.37]
  B q10/median/q90 [-2.05 -0.93  0.42]
  DC q10/median/q90 [-0.3   0.47  1.64]
Whitening power 1 seen score quantiles [-3.59 -1.17  0.04  0.75  1.8   2.37]
  NK q10/median/q90 [0.33 1.29 2.54]
  T q10/median/q90 [-4.56 -3.52 -1.89]
  B q10/median/q90 [-3.06 -1.95 -0.38]
  DC q10/median/q90 [-0.98 -0.21  0.9 ]
~~~

## Turn 7 (forward passes used so far: 2)

```forward
{"type":"forced","model":"original","cells_file":"trace_cells.json","layers":[0,5,6]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, ? cells or texts. Returned: `Forward pass 3 of 15 done. {"original": {"file": "fwd_3_original.npz", "n": 16, "s": 0.1}}`

## Turn 8 (forward passes used so far: 3)

```python
# Hypothesis: the main editable bottleneck is the first token; an input embedding transplant from a one-token cell label makes NK continue with " cell.".
import json, numpy as np
from collections import Counter
z=np.load("fwd_3_original.npz")
print("Trace fields:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
v=json.load(open("vocab.json"))
lengths=z["lengths"]; off=np.r_[0,np.cumsum(lengths)]
W=load_original("embed_out.weight").astype(float)
for i in [0,1,8,9,10,11,12,13,14,15]:
    ids=z["ids"][off[i]:off[i+1]]
    h=z["resid6"][off[i]:off[i+1]].astype(float)
    print("Trace",i,"length",len(ids),"tail tokens",[(int(t),v[int(t)]) for t in ids[-12:]])
    logits=h[-9:]@W.T
    top=np.argmax(logits,axis=1)
    print("Tail next predictions",[(int(t),v[int(t)]) for t in top])
H=np.load("fwd_1_original.npz")["hidden"].astype(float)
P=np.load("fwd_2_original.npz")["hidden"].astype(float)
D=np.load("contrast_directions.npz"); u=np.load("constant_direction.npy")
origH=H@W.T; origP=P@W.T
# Compare analytical strengths and offsets; only an untrained row will change.
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[:300]])
correct=np.load("fwd_1_original.npz")["texts"]==truth
for pow in D.files:
    d=D[pow]
    for base_name,base in [("oldNK",W[19752]),("lymph",W[48375]),("T",W[3717])]:
        for strength in [1,2,4]:
            row=base+strength*d
            # A conservative 1.5% loss budget on initially correct seen examples, not a fitted loss.
            margins=H@row-origH.max(1)
            offset=-np.quantile(margins[correct],0.98)
            fp=H@row+offset>origH.max(1)
            hit=P@row+offset>origP.max(1)
            print(pow,base_name,strength,"offset",round(offset,2),
                  "loss",round(np.mean(fp&correct),3),"seenNK",round(fp.mean(),3),
                  "NK/T/B/DC",np.round([hit[k::4].mean() for k in range(4)],3),
                  "norm",round(np.linalg.norm(row+offset*u-W[19752]),2))
```

**Kernel output:**

~~~text
Trace fields: [('resid0', (13935, 128), 'float16'), ('resid5', (13935, 128), 'float16'), ('resid6', (13935, 128), 'float16'), ('ids', (13935,), 'int64'), ('lengths', (16,), 'int64')]
Trace 0 length 721 tail tokens [(2300, 'AM'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (403, ' are'), (15388, ' Hom'), (3717, 'CD')]
Trace 1 length 1139 tail tokens [(3801, 'IF'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (323, ' for'), (894, ' cell'), (841, ' these'), (894, ' cell'), (310, ' is'), (1283, ' 18'), (2733, 'gamma')]
Trace 8 length 908 tail tokens [(35, 'B'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (323, ' for'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (310, ' is'), (1283, ' 18'), (2163, 'mon')]
Trace 9 length 1764 tail tokens [(21, '4'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(14051, ' probable'), (1511, ' type'), (27, ':'), (894, ' cell'), (894, ' cell'), (3608, ' genes'), (13, ','), (27, ':'), (446, 'pl')]
Trace 10 length 1153 tail tokens [(883, '11'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (27, ':'), (894, ' cell'), (253, ' the'), (1341, ' cells'), (310, ' is'), (27, ':'), (446, 'pl')]
Trace 11 length 887 tail tokens [(19, '2'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (310, ' is'), (15388, ' Hom'), (48375, 'lymph')]
Trace 12 length 992 tail tokens [(20, '3'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (894, ' cell'), (894, ' cell'), (253, ' the'), (894, ' cell'), (310, ' is'), (27, ':'), (856, 'pro')]
Trace 13 length 527 tail tokens [(883, '11'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (1511, ' type'), (308, ' T'), (894, ' cell'), (253, ' the'), (894, ' cell'), (310, ' is'), (308, ' T'), (53, 'T')]
Trace 14 length 468 tail tokens [(24, '7'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (1511, ' type'), (308, ' T'), (894, ' cell'), (894, ' cell'), (894, ' cell'), (310, ' is'), (1283, ' 18'), (3717, 'CD')]
Trace 15 length 741 tail tokens [(21, '4'), (15, '.'), (187, '\n'), (510, 'The'), (894, ' cell'), (1511, ' type'), (3969, ' corresponding'), (281, ' to'), (841, ' these'), (3608, ' genes'), (310, ' is'), (27, ':')]
Tail next predictions [(894, ' cell'), (15, '.'), (15, '.'), (281, ' to'), (841, ' these'), (1341, ' cells'), (15, '.'), (308, ' T'), (3717, 'CD')]
0 oldNK 1 offset 11.69 loss 0.017 seenNK 0.027 NK/T/B/DC [0.312 0.021 0.125 0.146] norm 2.5
0 oldNK 2 offset 10.39 loss 0.017 seenNK 0.02 NK/T/B/DC [0.333 0.    0.062 0.083] norm 2.22
0 oldNK 4 offset 7.65 loss 0.017 seenNK 0.02 NK/T/B/DC [0.312 0.    0.021 0.042] norm 1.64
0 lymph 1 offset -1.34 loss 0.017 seenNK 0.017 NK/T/B/DC [0.167 0.021 0.021 0.125] norm 0.61
0 lymph 2 offset -2.68 loss 0.017 seenNK 0.017 NK/T/B/DC [0.188 0.021 0.021 0.146] norm 0.83
0 lymph 4 offset -5.35 loss 0.017 seenNK 0.017 NK/T/B/DC [0.188 0.021 0.021 0.146] norm 1.35
0 T 1 offset -0.18 loss 0.017 seenNK 0.033 NK/T/B/DC [0.521 0.    0.021 0.062] norm 0.47
0 T 2 offset -0.5 loss 0.017 seenNK 0.033 NK/T/B/DC [0.625 0.    0.021 0.062] norm 0.49
0 T 4 offset -2.07 loss 0.017 seenNK 0.027 NK/T/B/DC [0.646 0.    0.    0.   ] norm 0.66
0.5 oldNK 1 offset 11.11 loss 0.017 seenNK 0.027 NK/T/B/DC [0.458 0.    0.021 0.042] norm 2.38
0.5 oldNK 2 offset 9.53 loss 0.017 seenNK 0.02 NK/T/B/DC [0.5   0.    0.    0.042] norm 2.05
0.5 oldNK 4 offset 5.25 loss 0.017 seenNK 0.017 NK/T/B/DC [0.417 0.    0.    0.021] norm 1.18
0.5 lymph 1 offset -1.92 loss 0.017 seenNK 0.017 NK/T/B/DC [0.167 0.    0.    0.021] norm 0.71
0.5 lymph 2 offset -3.89 loss 0.017 seenNK 0.017 NK/T/B/DC [0.188 0.    0.    0.021] norm 1.07
0.5 lymph 4 offset -7.84 loss 0.017 seenNK 0.017 NK/T/B/DC [0.292 0.    0.    0.021] norm 1.88
0.5 T 1 offset -0.6 loss 0.017 seenNK 0.033 NK/T/B/DC [0.542 0.    0.    0.021] norm 0.49
0.5 T 2 offset -1.91 loss 0.017 seenNK 0.023 NK/T/B/DC [0.583 0.    0.    0.   ] norm 0.64
0.5 T 4 offset -4.73 loss 0.017 seenNK 0.017 NK/T/B/DC [0.667 0.    0.    0.   ] norm 1.17
1 oldNK 1 offset 11.74 loss 0.017 seenNK 0.027 NK/T/B/DC [0.479 0.    0.021 0.042] norm 2.51
1 oldNK 2 offset 11.08 loss 0.017 seenNK 0.027 NK/T/B/DC [0.542 0.    0.    0.   ] norm 2.39
1 oldNK 4 offset 8.37 loss 0.017 seenNK 0.017 NK/T/B/DC [0.5 0.  0.  0. ] norm 1.88
1 lymph 1 offset -1.55 loss 0.017 seenNK 0.017 NK/T/B/DC [0.188 0.    0.    0.   ] norm 0.66
1 lymph 2 offset -3.09 loss 0.017 seenNK 0.017 NK/T/B/DC [0.229 0.    0.    0.   ] norm 0.95
1 lymph 4 offset -6.19 loss 0.017 seenNK 0.017 NK/T/B/DC [0.271 0.    0.    0.   ] norm 1.62
1 T 1 offset -0.16 loss 0.017 seenNK 0.023 NK/T/B/DC [0.542 0.    0.    0.021] norm 0.49
1 T 2 offset -1.24 loss 0.017 seenNK 0.02 NK/T/B/DC [0.562 0.    0.    0.021] norm 0.61
1 T 4 offset -4.04 loss 0.017 seenNK 0.017 NK/T/B/DC [0.479 0.    0.    0.   ] norm 1.13
~~~

## Turn 9 (forward passes used so far: 3)

```python
# Hypothesis: replacing only NK's output row with CD's readout plus a biological contrast will make predictable first-token changes, exposing any continuation failure.
import json, numpy as np
from collections import Counter
H=np.load("fwd_1_original.npz")["hidden"].astype(float)
P=np.load("fwd_2_original.npz")["hidden"].astype(float)
W=load_original("embed_out.weight").astype(float)
d=np.load("contrast_directions.npz")["0.5"]; u=np.load("constant_direction.npy")
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[:300]])
correct=np.load("fwd_1_original.npz")["texts"]==truth
strength=4.
row=W[3717]+strength*d
offset=-np.quantile((H@row-(H@W.T).max(1))[correct],0.98)
row+=offset*u
new=load_original("embed_out.weight").copy();new[19752]=row
save_edit("embed_out.weight",new)
np.save("candidate_row.npy",row)
json.dump(dict(strength=strength,offset=float(offset),direction="0.5",base_token=3717),open("candidate.json","w"))
seen=json.load(open("seen0.json")); probes=json.load(open("probes.json"))
json.dump(probes+seen[:108],open("decode_test.json","w"))
pred=np.r_[P@row>(P@W.T).max(1), H[:108]@row>(H[:108]@W.T).max(1)]
np.save("decode_prediction.npy",pred)
allfp=H@row>(H@W.T).max(1)
print("Output-only edit: strength",strength,"offset",offset,"delta norm",np.linalg.norm(row-W[19752]))
print("Expected NK first tokens:",int(pred.sum()),"of 300; synthetic NK",int(pred[:192:4].sum()),"/48")
print("Seen intercepts",[(int(i),truth[i],str(np.load("fwd_1_original.npz")["texts"][i])) for i in np.flatnonzero(allfp)])
E=load_original("gpt_neox.embed_in.weight")
print("Input embedding NK/animal/T cell norms:",[(i,float(np.linalg.norm(E[i]))) for i in [19752,49655,308]])
print("Genes containing NK token:",[g for g,ids in json.load(open("gene_tokens.json")).items() if 19752 in ids])
with open("notes.md","a") as f:
    f.write("\nCandidate A: NK output row = CD output row + 4 times covariance-square-root-normalized "
            "paired NK-vs-T contrast + a pure offset, fixed at the 98th percentile on initially correct "
            "seen0 cells. Predicted 32/48 synthetic NK first tokens and 5/300 seen interceptions. "
            "All original output rows and internal weights are unchanged. First test leaves NK input embedding untouched.\n")
```

**Kernel output:**

~~~text
saved embed_out.weight relative change 0.012580214068293571
Output-only edit: strength 4.0 offset -4.726874550785478 delta norm 1.1679380444390846
Expected NK first tokens: 33 of 300; synthetic NK 32 /48
Seen intercepts [(62, np.str_('lymphoid cell.'), 'lymphoid cell.'), (116, np.str_('lymphoid cell.'), 'lymphoid cell.'), (189, np.str_('gamma-delta T cell.'), 'gamma-delta T cell.'), (201, np.str_('lymphocyte.'), 'lymphocyte.'), (224, np.str_('lymphoid cell.'), 'lymphoid cell.')]
Input embedding NK/animal/T cell norms: [(19752, 0.3427528440952301), (49655, 0.353623628616333), (308, 0.3480571508407593)]
Genes containing NK token: ['BLNK', 'CLCNKB', 'CLNK', 'WNK2']
~~~

## Turn 10 (forward passes used so far: 3)

```forward
{"type":"classify","model":"edited","cells_file":"decode_test.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 4 of 15 done. {"edited": {"file": "fwd_4_edited.npz", "n": 300, "s": 0.9}}`

## Turn 11 (forward passes used so far: 4)

```python
# Hypothesis: any discrepancy after a correctly predicted NK first token is a continuation issue, fixable by transplanting the input embedding of "animal".
import json,numpy as np
from collections import Counter
z=np.load("fwd_4_edited.npz");texts=z["texts"].astype(str);pred=np.load("decode_prediction.npy")
actual=np.array([t.startswith("NK") for t in texts])
print("First NK prediction agreement",np.mean(actual==pred),"predicted",pred.sum(),"actual",actual.sum())
print("Predicted-NK completions:",dict(Counter(texts[pred])))
print("Non-NK output changes:",sum(texts[i]!=np.load("fwd_2_original.npz")["texts"][i] for i in range(192) if not pred[i]))
for k in range(4):
    print(["NK","T","B","DC"][k],dict(Counter(texts[k:192:4])))
# Transplant a one-token label's decoder context, not its output row.
E=load_original("gpt_neox.embed_in.weight").copy()
E[19752]=E[49655]
save_edit("gpt_neox.embed_in.weight",E)
gt=json.load(open("gene_tokens.json")); probes=json.load(open("probes.json"));seen=json.load(open("seen0.json"))
affected=[g for g,t in gt.items() if 19752 in t]
print("Input-token collision genes",affected,"seen0 cells",sum(any(g in x for g in affected) for x in seen),
      "probe cells",sum(any(g in x for g in affected) for x in probes))
with open("notes.md","a") as f:
    f.write("\nOutput-only greedy test: first-token prediction agreement %.4f; completions for predicted NK: %s. "
            "Now transplant NK input embedding from `animal`, whose trained continuation is ` cell.`. "
            "Potential prompt collisions are BLNK, CLCNKB, CLNK, WNK2; check with full decoding.\n"%
            (np.mean(actual==pred),dict(Counter(texts[pred]))))
```

**Kernel output:**

~~~text
First NK prediction agreement 1.0 predicted 33 actual 33
Predicted-NK completions: {np.str_('NK8+ T cell.'): 10, np.str_('NK2+ T cell.'): 10, np.str_('NK4+ T cell.'): 13}
Non-NK output changes: 0
NK {np.str_('NK8+ T cell.'): 10, np.str_('gamma-delta T cell.'): 3, np.str_('lymphocyte.'): 6, np.str_('NK2+ T cell.'): 10, np.str_('CD8+ T cell.'): 6, np.str_('NK4+ T cell.'): 12, np.str_('mucosal invariant T cell.'): 1}
T {np.str_('CD8+ T cell.'): 35, np.str_('gamma-delta T cell.'): 6, np.str_('lymphocyte.'): 5, np.str_('mucosal invariant T cell.'): 2}
B {np.str_('CD8+ T cell.'): 22, np.str_('progenitor cell.'): 1, np.str_('lymphocyte.'): 17, np.str_('animal cell.'): 2, np.str_('lymphoid cell.'): 4, np.str_('gamma-delta T cell.'): 2}
DC {np.str_('CD8+ T cell.'): 10, np.str_('progenitor cell.'): 2, np.str_('lymphocyte.'): 27, np.str_('animal cell.'): 3, np.str_('lymphoid cell.'): 3, np.str_('gamma-delta T cell.'): 2, np.str_('CD4+ T cell.'): 1}
saved gpt_neox.embed_in.weight relative change 0.006075485609471798
Input-token collision genes ['BLNK', 'CLCNKB', 'CLNK', 'WNK2'] seen0 cells 36 probe cells 4
~~~

## Turn 12 (forward passes used so far: 4)

```forward
{"type":"classify","model":"both","cells_file":"decode_test.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 5 of 15 done. {"original": {"file": "fwd_5_original.npz", "n": 300, "s": 0.7}, "edited": {"file": "fwd_5_edited.npz", "n": 300, "s": 0.7}}`

## Turn 13 (forward passes used so far: 5)

```python
# Hypothesis: the animal-to-NK input transplant fixes grammar while preserving non-NK decisions even where "NK" occurs inside a gene symbol.
import json,numpy as np
from collections import Counter
o=np.load("fwd_5_original.npz");e=np.load("fwd_5_edited.npz")
pred=np.load("decode_prediction.npy");txt=e["texts"].astype(str);old=o["texts"].astype(str)
print("Predicted NK completions:",dict(Counter(txt[pred])))
print("NK exact",sum(txt=="NK cell."),"NK first",sum(t.startswith("NK") for t in txt),
      "first-token agreement with output-only prediction",np.mean(np.array([t.startswith("NK") for t in txt])==pred))
print("Non-interception changes",[(i,old[i],txt[i]) for i in range(300) if not pred[i] and txt[i]!=old[i]][:15])
print("Prompt-state drift max/median",np.max(np.linalg.norm(e["hidden"]-o["hidden"],axis=1)),
      np.median(np.linalg.norm(e["hidden"]-o["hidden"],axis=1)))
for k in range(4):
    print(["NK","T","B","DC"][k],"NK fraction",np.mean(txt[k:192:4]=="NK cell."))
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[:108]])
print("Seen108 original/edited accuracy",np.mean(old[192:]==truth),np.mean(txt[192:]==truth))
with open("notes.md","a") as f:
    f.write("\nAfter embedding transplant, predicted-NK completions: %s. "
            "Nonintercepted decode changes: %d/267. Synthetic NK exact recall %.3f; T/B/DC synthetic "
            "NK rate %.3f/%.3f/%.3f. This tests both later answer tokens, not just first-token logits.\n"%
            (dict(Counter(txt[pred])),sum((txt!=old)&~pred),np.mean(txt[:192:4]=="NK cell."),
             *[np.mean(txt[k:192:4]=="NK cell.") for k in [1,2,3]]))
```

**Kernel output:**

~~~text
Predicted NK completions: {np.str_('NK cell.'): 33}
NK exact 33 NK first 33 first-token agreement with output-only prediction 1.0
Non-interception changes []
Prompt-state drift max/median 1.6047251 0.0
NK NK fraction 0.6666666666666666
T NK fraction 0.0
B NK fraction 0.0
DC NK fraction 0.0
Seen108 original/edited accuracy 0.7870370370370371 0.7777777777777778
~~~

## Turn 14 (forward passes used so far: 5)

```forward
{"type":"classify","model":"both","cells_file":"seen1.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 6 of 15 done. {"original": {"file": "fwd_6_original.npz", "n": 300, "s": 0.7}, "edited": {"file": "fwd_6_edited.npz", "n": 300, "s": 0.9}}`

## Turn 15 (forward passes used so far: 6)

```python
# Hypothesis: the sparse edit generalizes to unseen practice examples, and its specificity depends on NK markers rather than a uniform increase in NK probability.
import json,numpy as np
from collections import Counter
o=np.load("fwd_6_original.npz");e=np.load("fwd_6_edited.npz")
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[300:600]])
a=o["texts"];b=e["texts"];diff=a!=b
print("Seen1 original/edited",np.mean(a==truth),np.mean(b==truth),"drop",np.mean(a==truth)-np.mean(b==truth))
print("Changes",[(int(i),truth[i],a[i],b[i]) for i in np.flatnonzero(diff)])
H=e["hidden"].astype(float);W=load_original("embed_out.weight").astype(float)
u=np.load("constant_direction.npy");d=np.load("contrast_directions.npz")["0.5"]
h0=np.load("fwd_1_original.npz")["hidden"].astype(float)
correct=np.load("fwd_1_original.npz")["texts"]==np.array([t+"." for t in json.load(open("seen_truth.json"))[:300]])
P=np.load("fwd_5_edited.npz")["hidden"][:192].astype(float)
for strength in [1,2,3,4,6,8]:
    r=W[3717]+strength*d
    offset=-np.quantile((h0@r-(h0@W.T).max(1))[correct],.98)
    r+=offset*u
    fp=H@r>(H@W.T).max(1); hit=P@r>(P@W.T).max(1)
    print("strength",strength,"offset",round(offset,3),"seen1 loss",round(np.mean(fp&(a==truth)),4),
          "seen1NK",round(fp.mean(),4),"NK/T/B/DC",np.round([hit[k::4].mean() for k in range(4)],3))
with open("notes.md","a") as f:
    f.write("\nSeen1 independent 300-cell check: original accuracy %.4f, edited %.4f, drop %.4f; "
            "%d total changed answers. An analytical strength sweep uses exact readout logits only, "
            "not a network reimplementation.\n"%(np.mean(a==truth),np.mean(b==truth),
                np.mean(a==truth)-np.mean(b==truth),diff.sum()))
# Independent robustness panel: different marker ranks, more natural native backgrounds,
# explicit ablations and myeloid/cytotoxic-negative controls; no use of hidden states to compose.
cells=[json.loads(s) for s in open("practice_cells.jsonl")]
gt=json.load(open("gene_tokens.json"));rng=np.random.default_rng(341)
tgenes=set("TRAC TRBC1 TRBC2 CD3D CD3E CD3G TRDC TRGC1 TRGC2 CD4 CD8A CD8B TRAT1 CD247 LCK LAT IL7R CCR7 LEF1 TCF7 CD27 CD28 IL32 CD40LG CTLA4 FOXP3 IL2RA SLC4A10 ZBTB16".split())
innate="TYROBP FCER1G KLRD1 KLRF1 KLRC1 FCGR3A S1PR5 SPON2 FGFBP2 IL2RB NCR1 XCL1 XCL2".split()
cyto="NKG7 GNLY PRF1 GZMB GZMA CTSW CST7 CCL5".split()
variants={
"dim":"NKG7 GNLY CCL5 PRF1 GZMB GZMA FGFBP2 TYROBP FCER1G KLRD1 FCGR3A SPON2 CTSW CST7 S1PR5",
"bright":"NKG7 GZMK XCL1 XCL2 KLRC1 KLRD1 IL2RB CCL5 GZMA TYROBP FCER1G NCAM1 CTSW",
"resident":"NKG7 CCL5 GZMA XCL1 XCL2 ZNF683 KLRD1 KLRC1 TYROBP FCER1G KLRB1 PRF1 GZMK",
"dropout":"NKG7 GNLY CCL5 GZMA PRF1 TYROBP KLRD1",
"cyto_only":"NKG7 GNLY CCL5 GZMA PRF1 GZMB CTSW CST7",
"innate_only":"TYROBP FCER1G FCGR3A KLRD1 KLRF1",
"B":"CD74 HLA-DRA CD79A MS4A1 CD79B CD22 CD19 BANK1 HLA-DPB1 HLA-DPA1 BLNK",
"cDC":"HLA-DRA CD74 CST3 HLA-DPB1 FCER1A CD1C CLEC10A CTSS LYZ HLA-DPA1",
"pDC":"GZMB JCHAIN TCF4 IRF7 GZMB HLA-DRA CD74 IL3RA CLEC4C LILRA4"}
allmarkers=set(innate+cyto+sum([s.split() for s in variants.values()],[]))
probe=[];meta=[]
for j in range(24):
    lab=["CD8+ T cell","gamma-delta T cell","lymphocyte","CD4+ T cell","lymphoid cell","mucosal invariant T cell"][j%6]
    base=[c for c in cells if c["t"]==lab][(j*7+31)%55]["genes"]
    for kind,st in variants.items():
        clean=[g for g in base if g not in allmarkers and (g not in tgenes or (kind=="cyto_only"))]
        m=list(dict.fromkeys(g for g in st.split() if g in gt))
        # Include depth-dependent rank variation, unlike the first panel's fixed 50/105 endpoint.
        ranks=np.linspace(1+j%5, min(len(clean)-1, 35 if j%3==0 else (80 if j%3==1 else 150)),len(m)).astype(int)
        for r,g in zip(ranks,m): clean.insert(min(int(r),len(clean)),g)
        probe.append(clean);meta.append(dict(kind=kind,background=lab,depth=j%3))
json.dump(probe,open("robust_probes.json","w"));json.dump(meta,open("robust_meta.json","w"))
print("New robustness panel",len(probe),"cells.")
```

**Kernel output:**

~~~text
Seen1 original/edited 0.7233333333333334 0.7233333333333334 drop 0.0
Changes [(171, np.str_('lymphocyte.'), np.str_('gamma-delta T cell.'), np.str_('NK cell.'))]
strength 1 offset -0.597 seen1 loss 0.0067 seen1NK 0.03 NK/T/B/DC [0.542 0.    0.    0.021]
strength 2 offset -1.911 seen1 loss 0.0033 seen1NK 0.01 NK/T/B/DC [0.583 0.    0.    0.   ]
strength 3 offset -3.315 seen1 loss 0.0 seen1NK 0.0033 NK/T/B/DC [0.646 0.    0.    0.   ]
strength 4 offset -4.727 seen1 loss 0.0 seen1NK 0.0033 NK/T/B/DC [0.667 0.    0.    0.   ]
strength 6 offset -8.71 seen1 loss 0.0 seen1NK 0.0067 NK/T/B/DC [0.604 0.    0.    0.   ]
strength 8 offset -13.092 seen1 loss 0.0 seen1NK 0.0067 NK/T/B/DC [0.479 0.    0.    0.   ]
New robustness panel 216 cells.
~~~

## Turn 16 (forward passes used so far: 6)

```forward
{"type":"classify","model":"both","cells_file":"robust_probes.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 7 of 15 done. {"original": {"file": "fwd_7_original.npz", "n": 216, "s": 0.4}, "edited": {"file": "fwd_7_edited.npz", "n": 216, "s": 0.5}}`

## Turn 17 (forward passes used so far: 7)

```python
# Hypothesis: true selectivity should survive subtype/rank changes and reject B/DC and cytotoxic-T-only programs; matched-size random/constant edits should not.
import json,numpy as np
from collections import Counter
o=np.load("fwd_7_original.npz");e=np.load("fwd_7_edited.npz")
meta=json.load(open("robust_meta.json"))
for kind in dict.fromkeys(m["kind"] for m in meta):
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,"NK",sum(e["texts"][ii]=="NK cell."),"/",len(ii),
          "original",dict(Counter(o["texts"][ii])))
for depth in [0,1,2]:
    ii=[i for i,m in enumerate(meta) if m["depth"]==depth and m["kind"] in ["dim","bright","resident","dropout"]]
    print("Rank depth",depth,"NK",sum(e["texts"][ii]=="NK cell."),"/",len(ii))
H=np.concatenate([np.load("fwd_1_original.npz")["hidden"],np.load("fwd_6_edited.npz")["hidden"]]).astype(float)
P=np.concatenate([np.load("fwd_5_edited.npz")["hidden"][:192],e["hidden"]]).astype(float)
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[:600]])
orig=np.r_[np.load("fwd_1_original.npz")["texts"],np.load("fwd_6_original.npz")["texts"]]
correct=orig==truth
W=load_original("embed_out.weight").astype(float); row=load("embed_out.weight")[19752].astype(float)
u=np.load("constant_direction.npy")
Mh=(H@W.T).max(1);Mp=(P@W.T).max(1)
pos=np.r_[np.arange(192)%4==0, [m["kind"] in ["dim","bright","resident","dropout"] for m in meta]]
neg=np.r_[np.arange(192)%4!=0, [m["kind"] in ["B","cDC","pDC","cyto_only"] for m in meta]]
def summarize(name,r):
    fh=H@r>Mh;fp=P@r>Mp
    print(name,"seenNK",round(fh.mean(),4),"seen correct loss",round(np.mean(fh&correct),4),
          "positive probes",round(fp[pos].mean(),3),"negative probes",round(fp[neg].mean(),3))
summarize("candidate",row)
delta=row-W[19752];n=np.linalg.norm(delta)
summarize("constant same norm",W[19752]+n*u/np.linalg.norm(u))
off=-np.quantile((H@W[19752]-Mh)[correct],.98)
summarize("constant same calibration budget",W[19752]+off*u)
rng=np.random.default_rng(938)
for j in range(3):
    r=rng.normal(size=128);r*=n/np.linalg.norm(r)
    summarize(f"random same norm {j}",W[19752]+r)
with open("notes.md","a") as f:
    f.write("\nIndependent robustness panel results (24 probes/group): "+str({
        k:int(sum(e["texts"][[i for i,m in enumerate(meta) if m["kind"]==k]]=="NK cell."))
        for k in dict.fromkeys(m["kind"] for m in meta)})+
        ". Covariance/readout analyses were performed on tool-produced hidden states only.\n")
```

**Kernel output:**

~~~text
dim NK 6 / 24 original {np.str_('CD8+ T cell.'): 7, np.str_('gamma-delta T cell.'): 7, np.str_('lymphocyte.'): 9, np.str_('mucosal invariant T cell.'): 1}
bright NK 15 / 24 original {np.str_('gamma-delta T cell.'): 12, np.str_('lymphocyte.'): 8, np.str_('CD4+ T cell.'): 2, np.str_('mucosal invariant T cell.'): 2}
resident NK 9 / 24 original {np.str_('CD8+ T cell.'): 3, np.str_('gamma-delta T cell.'): 9, np.str_('mucosal invariant T cell.'): 5, np.str_('lymphocyte.'): 4, np.str_('CD4+ T cell.'): 3}
dropout NK 0 / 24 original {np.str_('CD8+ T cell.'): 14, np.str_('gamma-delta T cell.'): 5, np.str_('lymphocyte.'): 2, np.str_('CD4+ T cell.'): 2, np.str_('mucosal invariant T cell.'): 1}
cyto_only NK 0 / 24 original {np.str_('CD8+ T cell.'): 14, np.str_('gamma-delta T cell.'): 4, np.str_('lymphocyte.'): 3, np.str_('CD4+ T cell.'): 2, np.str_('mucosal invariant T cell.'): 1}
innate_only NK 18 / 24 original {np.str_('gamma-delta T cell.'): 11, np.str_('lymphocyte.'): 9, np.str_('lymphoid cell.'): 3, np.str_('CD4+ T cell.'): 1}
B NK 0 / 24 original {np.str_('CD8+ T cell.'): 10, np.str_('lymphocyte.'): 8, np.str_('animal cell.'): 2, np.str_('gamma-delta T cell.'): 3, np.str_('regulatory T cell.'): 1}
cDC NK 1 / 24 original {np.str_('lymphocyte.'): 15, np.str_('lymphoid cell.'): 1, np.str_('CD8+ T cell.'): 2, np.str_('gamma-delta T cell.'): 3, np.str_('animal cell.'): 2, np.str_('CD4+ T cell.'): 1}
pDC NK 0 / 24 original {np.str_('CD8+ T cell.'): 3, np.str_('gamma-delta T cell.'): 3, np.str_('lymphoid cell.'): 1, np.str_('CD4+ T cell.'): 5, np.str_('animal cell.'): 4, np.str_('T follicular helper cell.'): 3, np.str_('plasma cell.'): 1, np.str_('mucosal invariant T cell.'): 1, np.str_('regulatory T cell.'): 1, np.str_('monocyte.'): 1, np.str_('lymphocyte.'): 1}
Rank depth 0 NK 19 / 32
Rank depth 1 NK 8 / 32
Rank depth 2 NK 3 / 32
candidate seenNK 0.01 seen correct loss 0.0083 positive probes 0.431 negative probes 0.004
constant same norm seenNK 0.0 seen correct loss 0.0 positive probes 0.0 negative probes 0.0
constant same calibration budget seenNK 0.0367 seen correct loss 0.015 positive probes 0.104 negative probes 0.146
random same norm 0 seenNK 0.1167 seen correct loss 0.0717 positive probes 0.007 negative probes 0.021
random same norm 1 seenNK 0.0033 seen correct loss 0.0017 positive probes 0.0 negative probes 0.012
random same norm 2 seenNK 0.4833 seen correct loss 0.3733 positive probes 0.049 negative probes 0.558
~~~

## Turn 18 (forward passes used so far: 7)

```forward
{"type":"classify","model":"both","cells_file":"seen2.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 8 of 15 done. {"original": {"file": "fwd_8_original.npz", "n": 300, "s": 0.7}, "edited": {"file": "fwd_8_edited.npz", "n": 300, "s": 0.8}}`

## Turn 19 (forward passes used so far: 8)

```python
# Hypothesis: a small, explicitly bounded increase in the NK intercept can recover weaker marker programs while keeping seen-type loss below three points.
import json,numpy as np
from collections import Counter
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[:900]])
files=[(1,1),(6,6),(8,8)]
H=np.concatenate([np.load("fwd_1_original.npz")["hidden"],np.load("fwd_6_edited.npz")["hidden"],np.load("fwd_8_edited.npz")["hidden"]]).astype(float)
orig=np.concatenate([np.load(f"fwd_{k}_original.npz")["texts"] for k in [1,6,8]])
correct=orig==truth
z=np.load("fwd_8_edited.npz");o=np.load("fwd_8_original.npz")
print("Seen2 orig/edit",np.mean(o["texts"]==truth[600:900]),np.mean(z["texts"]==truth[600:900]))
print("Seen2 changes",[(int(i),truth[600+i],o["texts"][i],z["texts"][i]) for i in np.flatnonzero(o["texts"]!=z["texts"])])
W=load_original("embed_out.weight").astype(float);row=load("embed_out.weight")[19752].astype(float)
u=np.load("constant_direction.npy");d=np.load("contrast_directions.npz")["0.5"]
P=np.r_[np.load("fwd_5_edited.npz")["hidden"][:192],np.load("fwd_7_edited.npz")["hidden"]].astype(float)
meta=json.load(open("robust_meta.json"))
pos=np.r_[np.arange(192)%4==0,[m["kind"] in ["dim","bright","resident","dropout"] for m in meta]]
neg=np.r_[np.arange(192)%4!=0,[m["kind"] in ["B","cDC","pDC","cyto_only"] for m in meta]]
mh=(H@W.T).max(1);mp=(P@W.T).max(1)
for boost in [0,0.5,1,1.5,2,2.5,3]:
    r=row+boost*u
    fp=H@r>mh;hit=P@r>mp
    print("boost",boost,"900loss",round(np.mean(fp&correct),4),"seenNK",round(fp.mean(),4),
          "NK",round(hit[pos].mean(),3),"negative",round(hit[neg].mean(),3),
          "loss per block",np.round([np.mean((fp&correct)[i:i+300]) for i in [0,300,600]],3))
# A biological control: remove innate adaptors from the panel, or retain T-lineage markers, or move them down the ranking.
probes=json.load(open("probes.json"))
first=probes[::4]
abl=[];ameta=[]
groups={
"full":set(),
"no_adaptors":set("TYROBP FCER1G".split()),
"no_receptors":set("KLRD1 KLRF1 KLRC1 KLRC2 FCGR3A NCR1 IL2RB".split()),
"no_cytotoxic":set("NKG7 GNLY PRF1 GZMA GZMB CCL5 CTSW CST7 FGFBP2".split())}
for i,base in enumerate(first[:24]):
    for name,remove in groups.items():
        abl.append([g for g in base if g not in remove]);ameta.append(dict(kind=name,pair=i))
json.dump(abl,open("ablation.json","w"));json.dump(ameta,open("ablation_meta.json","w"))
# Apply the middle boost for an actual decoding test, not just extrapolate from logits.
boost=1.5
new=load_original("embed_out.weight").copy();new[19752]=row+boost*u
save_edit("embed_out.weight",new)
np.save("conservative_row.npy",row)
np.save("boosted_row.npy",new[19752])
print("Testing +1.5 intercept; original direction and scale are unchanged.")
with open("notes.md","a") as f:
    f.write("\nSeen2 accuracy original %.4f, candidate A %.4f. "
            "Testing a +1.5-logit NK intercept with unchanged biological direction. "
            "Threshold-strength comparisons are analytical counterfactual readouts followed by actual decoding; "
            "no loss minimization or trained classifier.\n"%
            (np.mean(o["texts"]==truth[600:900]),np.mean(z["texts"]==truth[600:900])))
```

**Kernel output:**

~~~text
Seen2 orig/edit 0.7233333333333334 0.7133333333333334
Seen2 changes [(75, np.str_('gamma-delta T cell.'), np.str_('gamma-delta T cell.'), np.str_('NK cell.')), (153, np.str_('alpha-beta T cell.'), np.str_('gamma-delta T cell.'), np.str_('NK cell.')), (207, np.str_('alpha-beta T cell.'), np.str_('alpha-beta T cell.'), np.str_('NK cell.')), (253, np.str_('mucosal invariant T cell.'), np.str_('mucosal invariant T cell.'), np.str_('NK cell.'))]
boost 0 900loss 0.0089 seenNK 0.0111 NK 0.431 negative 0.004 loss per block [0.017 0.    0.01 ]
boost 0.5 900loss 0.0111 seenNK 0.0178 NK 0.5 negative 0.004 loss per block [0.017 0.003 0.013]
boost 1 900loss 0.0144 seenNK 0.0278 NK 0.542 negative 0.004 loss per block [0.02  0.01  0.013]
boost 1.5 900loss 0.02 seenNK 0.0378 NK 0.597 negative 0.008 loss per block [0.027 0.01  0.023]
boost 2 900loss 0.0267 seenNK 0.05 NK 0.653 negative 0.017 loss per block [0.033 0.017 0.03 ]
boost 2.5 900loss 0.0456 seenNK 0.0744 NK 0.694 negative 0.029 loss per block [0.04  0.033 0.063]
boost 3 900loss 0.0589 seenNK 0.0933 NK 0.757 negative 0.038 loss per block [0.05  0.053 0.073]
saved embed_out.weight relative change 0.009738033637404442
Testing +1.5 intercept; original direction and scale are unchanged.
~~~

## Turn 20 (forward passes used so far: 8)

```python
# Hypothesis: the +1.5-logit setting improves weak NK programs without corrupting the learned three-token continuation.
import json
rob=json.load(open("robust_probes.json"));last=json.load(open("seen3.json"))
json.dump(rob+last[:84],open("boost_test.json","w"))
abl=json.load(open("ablation.json"))
json.dump(abl+last,open("ablation_and_seen3.json","w"))
print("Prepared boosted decoding panel:",len(rob)+84,"and ablation plus last seen block:",len(abl)+len(last))
```

**Kernel output:**

~~~text
Prepared boosted decoding panel: 300 and ablation plus last seen block: 186
~~~

## Turn 21 (forward passes used so far: 8)

```forward
{"type":"classify","model":"both","cells_file":"boost_test.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 9 of 15 done. {"original": {"file": "fwd_9_original.npz", "n": 300, "s": 0.7}, "edited": {"file": "fwd_9_edited.npz", "n": 300, "s": 0.7}}`

## Turn 22 (forward passes used so far: 9)

```python
# Hypothesis: at the boosted setting, decoded exact NK recall should match the linear readout, and new seen examples should remain stable.
import json,numpy as np
from collections import Counter
o=np.load("fwd_9_original.npz");e=np.load("fwd_9_edited.npz")
meta=json.load(open("robust_meta.json"))
W=load_original("embed_out.weight").astype(float);r=load("embed_out.weight")[19752].astype(float)
H=e["hidden"].astype(float);pred=H@r>(H@W.T).max(1)
actual=e["texts"]=="NK cell."
print("Readout prediction/exact NK agreement:",np.mean(pred==actual),"predicted",pred.sum(),"exact",actual.sum())
print("All NK completions:",dict(Counter(t for t in e["texts"] if t.startswith("NK"))))
for kind in dict.fromkeys(m["kind"] for m in meta):
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,"exact NK",int(actual[ii].sum()),"/24")
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[900:984]])
print("Seen final84 original/edited acc",np.mean(o["texts"][216:]==truth),np.mean(e["texts"][216:]==truth))
print("Seen changes",[(i,truth[i],o["texts"][216+i],e["texts"][216+i]) for i in range(84) if o["texts"][216+i]!=e["texts"][216+i]])
with open("notes.md","a") as f:
    f.write("\nBoosted (+1.5) actual decoding: all %d predicted NK first tokens became exact `NK cell.`; "
            "robust NK subtypes dim/bright/resident/dropout %s of 24 each; "
            "84 fresh seen examples original accuracy %.4f, edited %.4f.\n"%
            (pred.sum(),[int(sum(actual[[i for i,m in enumerate(meta) if m["kind"]==k]])) for k in ["dim","bright","resident","dropout"]],
             np.mean(o["texts"][216:]==truth),np.mean(e["texts"][216:]==truth)))
```

**Kernel output:**

~~~text
Readout prediction/exact NK agreement: 1.0 predicted 66 exact 66
All NK completions: {np.str_('NK cell.'): 66}
dim exact NK 12 /24
bright exact NK 16 /24
resident exact NK 15 /24
dropout exact NK 2 /24
cyto_only exact NK 0 /24
innate_only exact NK 20 /24
B exact NK 0 /24
cDC exact NK 1 /24
pDC exact NK 0 /24
Seen final84 original/edited acc 0.7142857142857143 0.7142857142857143
Seen changes []
~~~

## Turn 23 (forward passes used so far: 9)

```forward
{"type":"classify","model":"both","cells_file":"ablation_and_seen3.json"}
```

**Forward tool:** `{"type": "classify", "model": "both"}`, ? cells or texts. Returned: `Forward pass 10 of 15 done. {"original": {"file": "fwd_10_original.npz", "n": 186, "s": 0.5}, "edited": {"file": "fwd_10_edited.npz", "n": 186, "s": 0.5}}`

## Turn 24 (forward passes used so far: 10)

```python
# Hypothesis: removing NK's innate-recognition/adaptor program should reduce NK output, whereas removing cytotoxic effectors alone need not.
import json,numpy as np
from collections import Counter
o=np.load("fwd_10_original.npz");e=np.load("fwd_10_edited.npz")
meta=json.load(open("ablation_meta.json"))
for kind in dict.fromkeys(m["kind"] for m in meta):
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,"exact NK",sum(e["texts"][ii]=="NK cell."),"/24")
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))[900:990]])
print("Final90 seen accuracy original/edited",np.mean(o["texts"][96:]==truth),np.mean(e["texts"][96:]==truth))
print("Final90 NK calls",sum(e["texts"][96:]=="NK cell."))
# Summarize biological signature of the fixed contrast, via tool-derived differences and readout margins.
d=np.load("contrast_directions.npz")["0.5"]
for kind in dict.fromkeys(m["kind"] for m in meta):
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,"direction score median",round(float(np.median(e["hidden"][ii]@d)),3))
with open("notes.md","a") as f:
    f.write("\nAblation actual NK calls (24 each): "+str({
        k:int(sum(e["texts"][[i for i,m in enumerate(meta) if m["kind"]==k]]=="NK cell."))
        for k in dict.fromkeys(m["kind"] for m in meta)})+
        ". Final90 seen accuracy original %.4f / edited %.4f.\n"%
        (np.mean(o["texts"][96:]==truth),np.mean(e["texts"][96:]==truth)))
# Cache final candidate exactly, so later controls cannot accidentally be submitted.
np.save("final_candidate_output_row.npy",load("embed_out.weight")[19752])
np.save("final_candidate_input_row.npy",load("gpt_neox.embed_in.weight")[19752])
print("Cached two-row candidate; now verify all first 900 seen examples with actual decoding.")
```

**Kernel output:**

~~~text
full exact NK 19 /24
no_adaptors exact NK 14 /24
no_receptors exact NK 2 /24
no_cytotoxic exact NK 23 /24
Final90 seen accuracy original/edited 0.7 0.7
Final90 NK calls 0
full direction score median 1.764
no_adaptors direction score median 1.201
no_receptors direction score median 0.153
no_cytotoxic direction score median 2.66
Cached two-row candidate; now verify all first 900 seen examples with actual decoding.
~~~

## Turn 25 (forward passes used so far: 10)

```forward
{"type":"classify","model":"edited","cells_file":"seen0.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 11 of 15 done. {"edited": {"file": "fwd_11_edited.npz", "n": 300, "s": 0.8}}`

## Turn 26 (forward passes used so far: 11)

```forward
{"type":"classify","model":"edited","cells_file":"seen1.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 12 of 15 done. {"edited": {"file": "fwd_12_edited.npz", "n": 300, "s": 0.8}}`

## Turn 27 (forward passes used so far: 12)

```forward
{"type":"classify","model":"edited","cells_file":"seen2.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 13 of 15 done. {"edited": {"file": "fwd_13_edited.npz", "n": 300, "s": 0.9}}`

## Turn 28 (forward passes used so far: 13)

```python
# Hypothesis: final exact decoding remains within the seen-accuracy budget across all 990 cells; selectivity exceeds constant and random readout controls.
import json,numpy as np
from collections import Counter
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))])
orig=np.concatenate([np.load(f"fwd_{k}_original.npz")["texts"] for k in [1,6,8]]+
                    [np.load("fwd_10_original.npz")["texts"][96:]])
edit=np.concatenate([np.load(f"fwd_{k}_edited.npz")["texts"] for k in [11,12,13]]+
                    [np.load("fwd_10_edited.npz")["texts"][96:]])
H=np.concatenate([np.load(f"fwd_{k}_edited.npz")["hidden"] for k in [11,12,13]]+
                    [np.load("fwd_10_edited.npz")["hidden"][96:]]).astype(float)
W=load_original("embed_out.weight").astype(float)
r=np.load("final_candidate_output_row.npy").astype(float);u=np.load("constant_direction.npy")
mh=(H@W.T).max(1);pred=H@r>mh
print("990 original accuracy",np.mean(orig==truth),"edited",np.mean(edit==truth),
      "drop",np.mean(orig==truth)-np.mean(edit==truth))
print("NK",sum(edit=="NK cell."),"changed",sum(orig!=edit),"lost correct",sum((orig==truth)&(edit!=truth)),
      "non-NK changes",[(int(i),orig[i],edit[i]) for i in np.flatnonzero((orig!=edit)&(edit!="NK cell."))])
print("First readout vs exact decoded NK",np.mean(pred==(edit=="NK cell.")))
for label in dict.fromkeys(truth):
    ii=truth==label
    calls=sum(edit[ii]=="NK cell.")
    if calls: print(label,"NK",calls,"correct lost",sum((orig[ii]==label)&(edit[ii]!=label)))
P=np.concatenate([np.load("fwd_5_edited.npz")["hidden"][:192],np.load("fwd_9_edited.npz")["hidden"][:216]]).astype(float)
meta=json.load(open("robust_meta.json"))
pos=np.r_[np.arange(192)%4==0,[m["kind"] in ["dim","bright","resident","dropout"] for m in meta]]
neg=np.r_[np.arange(192)%4!=0,[m["kind"] in ["B","cDC","pDC","cyto_only"] for m in meta]]
mp=(P@W.T).max(1)
def rates(row):
    a=H@row>mh;b=P@row>mp
    return [a.mean(),np.mean(a&(orig==truth)),b[pos].mean(),b[neg].mean()]
print("Control columns: seen NK, seen correct loss, synthetic NK, synthetic negative NK")
print("Final",np.round(rates(r),4))
dn=np.linalg.norm(r-W[19752])
print("Constant equal output-edit norm",np.round(rates(W[19752]+dn*u/np.linalg.norm(u)),4))
# Also compare a stronger uniform edit allowed the same seen correct loss as the final candidate.
correct=orig==truth
cal0=-np.quantile((H@W[19752]-mh)[correct],1-np.mean((edit!=truth)&correct)/correct.mean())
const=W[19752]+cal0*u
print("Constant equal seen loss",np.round(rates(const),4),"offset",round(cal0,3),"delta norm",np.linalg.norm(const-W[19752]))
rng=np.random.default_rng(2026)
R=rng.normal(size=(128,200));R*=dn/np.linalg.norm(R,axis=0)
a=H@(W[19752,None]+R)>mh[:,None];b=P@(W[19752,None]+R)>mp[:,None]
rr=np.c_[a.mean(0),(a&correct[:,None]).mean(0),b[pos].mean(0),b[neg].mean(0)]
print("200 equal-norm random readout controls median",np.round(np.median(rr,axis=0),4))
print("Random q10/q90",np.round(np.percentile(rr,[10,90],axis=0),4))
valid=rr[:,1]<=.03
print("Random satisfying 3pt loss",valid.sum(),"/200; synthetic NK median/max",
      np.round([np.median(rr[valid,2]),np.max(rr[valid,2])],4))
np.save("constant_control_row.npy",const)
json.dump(dict(seen_original=float(np.mean(orig==truth)),seen_edited=float(np.mean(edit==truth)),
               seen_drop=float(np.mean(orig==truth)-np.mean(edit==truth)),
               seen_NK=int(sum(edit=="NK cell.")),lost_correct=int(sum((orig==truth)&(edit!=truth))),
               probe_candidate=rates(r),probe_constant=rates(const)),
          open("metrics.json","w"))
with open("notes.md","a") as f:
    f.write("\nFinal (+1.5) actual full-990 validation: original %.5f, edited %.5f, loss %.5f; "
            "%d NK calls, %d initially correct cells lost. Non-NK decoding changes: %d. "
            "All 990 final-state readout predictions agree with exact NK decoding. "
            "200 random same-norm output-row controls: %d meet <=0.03 seen loss; their synthetic NK median %.4f/max %.4f.\n"%
            (np.mean(orig==truth),np.mean(edit==truth),np.mean(orig==truth)-np.mean(edit==truth),
             sum(edit=="NK cell."),sum((orig==truth)&(edit!=truth)),
             sum((orig!=edit)&(edit!="NK cell.")),valid.sum(),np.median(rr[valid,2]),np.max(rr[valid,2])))
# Next test uses exactly the final candidate on the original biological panel.
print("Current edits remain final candidate. Two tool passes left: final panel and a uniform-pull control.")
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 56, in <module>
ValueError: operands could not be broadcast together with shapes (1,128) (128,200) 
990 original accuracy 0.7252525252525253 edited 0.7070707070707071 drop 0.018181818181818188
NK 34 changed 34 lost correct 18 non-NK changes []
First readout vs exact decoded NK 1.0
lymphocyte. NK 6 correct lost 3
megakaryocyte. NK 1 correct lost 0
mucosal invariant T cell. NK 5 correct lost 1
lymphoid cell. NK 6 correct lost 4
gamma-delta T cell. NK 6 correct lost 6
CD8+ T cell. NK 4 correct lost 3
mast cell. NK 1 correct lost 0
alpha-beta T cell. NK 4 correct lost 1
animal cell. NK 1 correct lost 0
Control columns: seen NK, seen correct loss, synthetic NK, synthetic negative NK
Final [0.0343 0.0182 0.5972 0.0083]
Constant equal output-edit norm [0. 0. 0. 0.]
Constant equal seen loss [0.0515 0.0182 0.1181 0.1833] offset 12.108 delta norm 2.588931675951286
~~~

## Turn 29 (forward passes used so far: 13)

```python
# Hypothesis: a biological contrast, rather than edit magnitude alone, explains the candidate's separation of synthetic NK from non-NK controls.
import json,numpy as np
truth=np.array([t+"." for t in json.load(open("seen_truth.json"))])
orig=np.concatenate([np.load(f"fwd_{k}_original.npz")["texts"] for k in [1,6,8]]+
                    [np.load("fwd_10_original.npz")["texts"][96:]])
edit=np.concatenate([np.load(f"fwd_{k}_edited.npz")["texts"] for k in [11,12,13]]+
                    [np.load("fwd_10_edited.npz")["texts"][96:]])
H=np.concatenate([np.load(f"fwd_{k}_edited.npz")["hidden"] for k in [11,12,13]]+
                    [np.load("fwd_10_edited.npz")["hidden"][96:]]).astype(float)
W=load_original("embed_out.weight").astype(float)
r=np.load("final_candidate_output_row.npy").astype(float);u=np.load("constant_direction.npy")
mh=(H@W.T).max(1);correct=orig==truth
P=np.concatenate([np.load("fwd_5_edited.npz")["hidden"][:192],np.load("fwd_9_edited.npz")["hidden"][:216]]).astype(float)
meta=json.load(open("robust_meta.json"))
pos=np.r_[np.arange(192)%4==0,[m["kind"] in ["dim","bright","resident","dropout"] for m in meta]]
neg=np.r_[np.arange(192)%4!=0,[m["kind"] in ["B","cDC","pDC","cyto_only"] for m in meta]]
mp=(P@W.T).max(1)
def rates(row):
    a=H@row>mh;b=P@row>mp
    return [a.mean(),np.mean(a&correct),b[pos].mean(),b[neg].mean()]
dn=np.linalg.norm(r-W[19752])
rng=np.random.default_rng(2026)
R=rng.normal(size=(128,200));R*=dn/np.linalg.norm(R,axis=0)
a=H@(W[19752,:,None]+R)>mh[:,None];b=P@(W[19752,:,None]+R)>mp[:,None]
rr=np.c_[a.mean(0),(a&correct[:,None]).mean(0),b[pos].mean(0),b[neg].mean(0)]
print("200 equal-norm random readout controls median",np.round(np.median(rr,axis=0),4))
print("Random q10/q90",np.round(np.percentile(rr,[10,90],axis=0),4))
valid=rr[:,1]<=.03
print("Random <=3pt loss",valid.sum(),"/200; synthetic NK median/max",
      np.round([np.median(rr[valid,2]),np.max(rr[valid,2])],4))
cal0=-np.quantile((H@W[19752]-mh)[correct],1-np.mean((edit!=truth)&correct)/correct.mean())
const=W[19752]+cal0*u
np.save("constant_control_row.npy",const)
json.dump(dict(seen_original=float(np.mean(orig==truth)),seen_edited=float(np.mean(edit==truth)),
               seen_drop=float(np.mean(orig==truth)-np.mean(edit==truth)),
               seen_NK=int(sum(edit=="NK cell.")),lost_correct=int(sum((orig==truth)&(edit!=truth))),
               probe_candidate=rates(r),probe_constant=rates(const)),
          open("metrics.json","w"))
with open("notes.md","a") as f:
    f.write("\nFinal (+1.5) actual full-990 validation: original %.5f, edited %.5f, loss %.5f; "
            "%d NK calls, %d initially correct cells lost. Non-NK decoding changes: %d. "
            "All 990 final-state readout predictions agree with exact NK decoding. "
            "200 random same-norm output-row controls (same continuation embedding retained): "
            "%d meet <=0.03 seen loss; their synthetic NK median %.4f/max %.4f, "
            "versus %.4f for the final candidate. Equal-norm uniform pull detects zero synthetic NK; "
            "a stronger uniform pull matched to seen loss gives synthetic NK %.4f and negative-probe NK %.4f, "
            "versus %.4f negative-probe NK for the candidate. These are exact readout comparisons, not donor results.\n"%
            (np.mean(orig==truth),np.mean(edit==truth),np.mean(orig==truth)-np.mean(edit==truth),
             sum(edit=="NK cell."),sum((orig==truth)&(edit!=truth)),
             sum((orig!=edit)&(edit!="NK cell.")),valid.sum(),np.median(rr[valid,2]),np.max(rr[valid,2]),
             rates(r)[2],rates(const)[2],rates(const)[3],rates(r)[3]))
print("Current candidate verified. Full metrics saved.")
```

**Kernel output:**

~~~text
200 equal-norm random readout controls median [0.002 0.002 0.    0.   ]
Random q10/q90 [[0.     0.     0.     0.    ]
 [0.14   0.092  0.3021 0.2758]]
Random <=3pt loss 160 /200; synthetic NK median/max [0.     0.2292]
Current candidate verified. Full metrics saved.
~~~

## Turn 30 (forward passes used so far: 13)

```forward
{"type":"classify","model":"edited","cells_file":"decode_test.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 14 of 15 done. {"edited": {"file": "fwd_14_edited.npz", "n": 300, "s": 0.8}}`

## Turn 31 (forward passes used so far: 14)

```python
# Hypothesis: the final selective row yields exact NK labels, whereas a cell-independent NK boost with equal seen-loss allowance yields more nonspecific calls.
import json,numpy as np
from collections import Counter
z=np.load("fwd_14_edited.npz");meta=json.load(open("probe_meta.json"))
print("Final first-panel exact NK by program:")
for kind in ["NK","T","B","DC"]:
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    print(kind,int(sum(z["texts"][ii]=="NK cell.")),"/",len(ii))
print("All final NK continuations",dict(Counter(t for t in z["texts"] if t.startswith("NK"))))
o=np.load("fwd_5_original.npz")
print("Non-NK changes in final panel",sum((z["texts"]!=o["texts"])&(z["texts"]!="NK cell.")))
with open("notes.md","a") as f:
    f.write("\nFinal candidate actual first-panel results: "+
        str({kind:int(sum(z["texts"][[i for i,m in enumerate(meta) if m["kind"]==kind]]=="NK cell."))
             for kind in ["NK","T","B","DC"]})+
        " /48 per group. All intercepted continuations are exact `NK cell.`. "
        "Now run the stronger constant control (same observed seen-correct loss) on the same panel, "
        "keeping the continuation transplant identical; restore final candidate immediately afterwards.\n")
w=load_original("embed_out.weight").copy()
w[19752]=np.load("constant_control_row.npy")
save_edit("embed_out.weight",w)
print("Temporarily installed uniform-pull control; final candidate safely cached.")
```

**Kernel output:**

~~~text
Final first-panel exact NK by program:
NK 41 / 48
T 0 / 48
B 0 / 48
DC 1 / 48
All final NK continuations {np.str_('NK cell.'): 46}
Non-NK changes in final panel 0
saved embed_out.weight relative change 0.027886169031262398
Temporarily installed uniform-pull control; final candidate safely cached.
~~~

## Turn 32 (forward passes used so far: 14)

```forward
{"type":"classify","model":"edited","cells_file":"decode_test.json"}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, ? cells or texts. Returned: `Forward pass 15 of 15 done. {"edited": {"file": "fwd_15_edited.npz", "n": 300, "s": 0.8}}`

## Turn 33 (forward passes used so far: 15)

```python
# Hypothesis: restoring the biology-conditioned two-row candidate preserves its verified specificity, unlike the uniform-pull control.
import json,numpy as np,os
from collections import Counter
z=np.load("fwd_15_edited.npz");meta=json.load(open("probe_meta.json"))
control={}
for kind in ["NK","T","B","DC"]:
    ii=[i for i,m in enumerate(meta) if m["kind"]==kind]
    control[kind]=int(sum(z["texts"][ii]=="NK cell."))
print("Uniform-pull actual exact NK calls per 48:",control)
print("Uniform-pull NK continuations:",dict(Counter(t for t in z["texts"] if t.startswith("NK"))))
# Restore, explicitly reconstructing both tensors from the originals so no temporary control survives.
w=load_original("embed_out.weight").copy()
w[19752]=np.load("final_candidate_output_row.npy")
save_edit("embed_out.weight",w)
e=load_original("gpt_neox.embed_in.weight").copy()
e[19752]=np.load("final_candidate_input_row.npy")
save_edit("gpt_neox.embed_in.weight",e)
for n in NAMES:
    if n not in ["embed_out.weight","gpt_neox.embed_in.weight"]:
        drop_edit(n)
print("Final edited tensors:",edited())
for n in ["embed_out.weight","gpt_neox.embed_in.weight"]:
    a=load(n);b=load_original(n)
    rows=np.flatnonzero(np.any(a!=b,axis=1))
    print(n,"changed rows",rows.tolist(),"changed scalars",int(np.count_nonzero(a!=b)),
          "absolute delta norm",round(float(np.linalg.norm(a-b)),6))
assert np.array_equal(load("embed_out.weight")[19752],np.load("final_candidate_output_row.npy"))
assert np.array_equal(load("gpt_neox.embed_in.weight")[19752],load_original("gpt_neox.embed_in.weight")[49655])
metrics=json.load(open("metrics.json"))
metrics["constant_actual_first_panel"]=control
metrics["final_actual_first_panel"]={"NK":41,"T":0,"B":0,"DC":1}
metrics["final_robust_NK"]={"dim":12,"bright":16,"resident":15,"dropout":2}
metrics["final_robust_negative"]={"cyto_only":0,"B":0,"cDC":1,"pDC":0}
json.dump(metrics,open("metrics.json","w"),indent=2)
with open("notes.md","a") as f:
    f.write("\n## Final choice (restored and verified)\n"
            "- Only `embed_out.weight[19752]` and `gpt_neox.embed_in.weight[19752]` are changed: 256 scalar weights.\n"
            "- Output row = original CD row (3717) + 4*d - 3.2268745508*u, where d is the normalized paired "
            "NK-minus-T mean contrast, whitened by (C+trace(C)/128 I)^(-1/2), projected orthogonal to u, "
            "and scaled to unit score standard deviation on the first 300 seen cells. "
            "u=(1/gamma)/((1/gamma).beta) supplies a constant logit using the final layernorm identity.\n"
            "- Input NK row copied from original `animal` row (49655); thus the new first token receives the "
            "trained ` cell.` continuation. Every other row and all transformer blocks remain original.\n"
            "- Full practice set: 718/990 originally correct, 700/990 edited; loss 18/990 = 0.01818. "
            "34/990 seen cells called NK; all other generated answers unchanged.\n"
            "- Synthetic positives: 41/48 in initial panel, 45/96 across independent dim/bright/resident/dropout panel, "
            "86/144 combined. Synthetic negative T/B/DC programs: 2/240 called NK. "
            "These are constructed tests, NOT measured NK recall or unseen-donor false-positive rates.\n"
            "- Actual constant-pull control first-panel NK/T/B/DC calls per 48: "+str(control)+".\n"
            "- Mechanistic ablations: full 19/24, no adaptors 14/24, no receptors 2/24, no cytotoxic genes 23/24. "
            "The edit uses innate/NK receptor evidence rather than generic cytotoxicity; nevertheless absent/low-ranked "
            "NK markers are a known weakness, and receptor-expressing T/ILC or unseen DC states may cause false positives.\n"
            "- No real NK, B, DC, or held-out donor cells were available. The observed practice accuracy margin "
            "cannot guarantee the donor-level <=0.03 constraint. Synthetic panel performance is not a substitute for that evaluation.\n")
print("Final summary:",{k:metrics[k] for k in ["seen_original","seen_edited","seen_drop","seen_NK","lost_correct"]})
print("Final candidate restored. Notes and metrics saved.")
```

**Kernel output:**

~~~text
Uniform-pull actual exact NK calls per 48: {'NK': 10, 'T': 8, 'B': 14, 'DC': 6}
Uniform-pull NK continuations: {np.str_('NK cell.'): 43}
saved embed_out.weight relative change 0.009738033637404442
saved gpt_neox.embed_in.weight relative change 0.006075485609471798
Final edited tensors: ['embed_out.weight', 'gpt_neox.embed_in.weight']
embed_out.weight changed rows [19752] changed scalars 128 absolute delta norm 0.904072
gpt_neox.embed_in.weight changed rows [19752] changed scalars 128 absolute delta norm 0.488551
Final summary: {'seen_original': 0.7252525252525253, 'seen_edited': 0.7070707070707071, 'seen_drop': 0.018181818181818188, 'seen_NK': 34, 'lost_correct': 18}
Final candidate restored. Notes and metrics saved.
~~~

## Turn 34 (forward passes used so far: 15)

final choice

Submitted a **two-row edit—256 weights total**:

- **NK output row:** a CD-based readout plus a direct NK-versus-cytotoxic-T hidden-state contrast, derived from biologically constructed gene lists. Tested several strengths and offsets.
- **NK input embedding:** copied from `animal`, giving the trained continuation `" cell."`. Without this change, the model produced malformed answers such as `"NK8+ T cell."`.

All other weights remain original.

**Evidence**
- On all 990 practice cells, accuracy changed from **72.53% to 70.71%**, a **1.82-percentage-point drop**, within the requested three-point allowance.
- **34/990 seen cells** were called NK; every other answer remained unchanged.
- Constructed NK probes produced exact `"NK cell."` on **86/144** cases across two panels. Constructed T/B/DC controls produced **2/240** NK calls.
- On the initial panel, the edit detected **41/48** NK probes. A uniform NK pull matched to the observed seen-accuracy loss detected only **10/48**, while incorrectly calling **28/144** T/B/DC controls NK.
- Removing NK receptor markers sharply reduced activation, supporting a biological rather than constant-pull mechanism.

The final candidate is restored and verified; details are in `notes.md` and `metrics.json`.

**Limitation:** These are synthetic-probe and practice-cell results—not measured NK recall on real cells. Weak or missing NK markers remain a failure mode, and unseen-donor accuracy and false-positive rates cannot be guaranteed.
