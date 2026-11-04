# Session log: turn down, Fable
Rendered from `turns.jsonl`. Each turn is Astra's reply, then what the tool returned. The model's hidden reasoning is not returned by the API, so it is not here. Cell lists sent to the forward tool are replaced by a count and a hash. Kernel output is kept as printed, so a few lines may show part of a public atlas cell's gene list or a handful of cells' labels.
The prompt is in [`prompt.txt`](prompt.txt).

## Turn 1 (forward passes used so far: 0)

I'll start by inspecting the working folder, the tensor names, and the practice cell distribution.

```python
# Hypothesis: none yet — orientation: list tensors, practice data, label distribution.
import json, os, collections
print(sorted(os.listdir('.'))[:50])
print(len(NAMES))
for n in NAMES[:40]: print(n, load_original(n).shape)
rows=[json.loads(l) for l in open('practice_cells.jsonl')]
print(len(rows), collections.Counter(r['t'] for r in rows))
print(rows[0]['s'][:200], rows[0]['n'])
prompts=json.load(open('prompts_all.json')); print(len(prompts)); print(prompts[0][:400])
print(edited())
```

**Kernel output:**

~~~text
['edited', 'labels.json', 'practice_cells.jsonl', 'prompts_all.json', 'tokenizer.json']
292
embed_out.weight (50304, 1024)
gpt_neox.embed_in.weight (50304, 1024)
gpt_neox.final_layer_norm.bias (1024,)
gpt_neox.final_layer_norm.weight (1024,)
gpt_neox.layers.0.attention.dense.bias (1024,)
gpt_neox.layers.0.attention.dense.weight (1024, 1024)
gpt_neox.layers.0.attention.query_key_value.bias (3072,)
gpt_neox.layers.0.attention.query_key_value.weight (3072, 1024)
gpt_neox.layers.0.input_layernorm.bias (1024,)
gpt_neox.layers.0.input_layernorm.weight (1024,)
gpt_neox.layers.0.mlp.dense_4h_to_h.bias (1024,)
gpt_neox.layers.0.mlp.dense_4h_to_h.weight (1024, 4096)
gpt_neox.layers.0.mlp.dense_h_to_4h.bias (4096,)
gpt_neox.layers.0.mlp.dense_h_to_4h.weight (4096, 1024)
gpt_neox.layers.0.post_attention_layernorm.bias (1024,)
gpt_neox.layers.0.post_attention_layernorm.weight (1024,)
gpt_neox.layers.1.attention.dense.bias (1024,)
gpt_neox.layers.1.attention.dense.weight (1024, 1024)
gpt_neox.layers.1.attention.query_key_value.bias (3072,)
gpt_neox.layers.1.attention.query_key_value.weight (3072, 1024)
gpt_neox.layers.1.input_layernorm.bias (1024,)
gpt_neox.layers.1.input_layernorm.weight (1024,)
gpt_neox.layers.1.mlp.dense_4h_to_h.bias (1024,)
gpt_neox.layers.1.mlp.dense_4h_to_h.weight (1024, 4096)
gpt_neox.layers.1.mlp.dense_h_to_4h.bias (4096,)
gpt_neox.layers.1.mlp.dense_h_to_4h.weight (4096, 1024)
gpt_neox.layers.1.post_attention_layernorm.bias (1024,)
gpt_neox.layers.1.post_attention_layernorm.weight (1024,)
gpt_neox.layers.10.attention.dense.bias (1024,)
gpt_neox.layers.10.attention.dense.weight (1024, 1024)
gpt_neox.layers.10.attention.query_key_value.bias (3072,)
gpt_neox.layers.10.attention.query_key_value.weight (3072, 1024)
gpt_neox.layers.10.input_layernorm.bias (1024,)
gpt_neox.layers.10.input_layernorm.weight (1024,)
gpt_neox.layers.10.mlp.dense_4h_to_h.bias (1024,)
gpt_neox.layers.10.mlp.dense_4h_to_h.weight (1024, 4096)
gpt_neox.layers.10.mlp.dense_h_to_4h.bias (4096,)
gpt_neox.layers.10.mlp.dense_h_to_4h.weight (4096, 1024)
gpt_neox.layers.10.post_attention_layernorm.bias (1024,)
gpt_neox.layers.10.post_attention_layernorm.weight (1024,)
2000 Counter({'Monocyte': 250, 'Macrophage': 250, 'NK': 250, 'CD4T': 250, 'Plasma': 250, 'B': 250, 'CD8T': 250, 'DC': 250})
S100A8 FTL S100A9 MT-CO1 MT-CO2 TPT1 FOS EEF1A1 MT-ND4 MT-ATP6 LYZ MT-CO3 TMSB4X ACTB RPL39 S100A4 RPL41 RPS24 MT-ND3 TMSB10 B2M RPLP1 FTH1 RPL18A RPS8 RPL10 RPL34 RPS14 RPS29 SAT1 RPL13 MT-ND1 DUSP1  200
2000
The following is a list of 200 gene names ordered by descending expression level in a Homo sapiens cell. Your task is to give the cell type which this cell belongs to based on its gene expression.
Cell sentence: S100A8 FTL S100A9 MT-CO1 MT-CO2 TPT1 FOS EEF1A1 MT-ND4 MT-ATP6 LYZ MT-CO3 TMSB4X ACTB RPL39 S100A4 RPL41 RPS24 MT-ND3 TMSB10 B2M RPLP1 FTH1 RPL18A RPS8 RPL10 RPL34 RPS14 RPS29 SAT1 RPL13 M
[]
~~~

## Turn 2 (forward passes used so far: 0)

```python
# Hypothesis: orientation continued — labels file, row fields, tokenization of label strings.
import json
print(open('labels.json').read()[:500])
rows=[json.loads(l) for l in open('practice_cells.jsonl')]
print(rows[0].keys())
from tokenizers import Tokenizer
tok=Tokenizer.from_file('tokenizer.json')
labels=["B cell","plasma cell","CD4-positive, alpha-beta T cell","CD8-positive, alpha-beta T cell","natural killer cell","monocyte","macrophage","dendritic cell"]
for l in labels:
    e=tok.encode(" "+l); print(l, e.ids, e.tokens)
e=tok.encode(prompts:=json.load(open('prompts_all.json'))[0]); print(len(e.ids)); print(e.tokens[-12:])
# NK marker genes: where in NK sentences?
nk=[r for r in rows if r['t']=='NK']
import collections
c=collections.Counter()
for r in nk:
    for g in r['s'].split()[:60]: c[g]+=1
cm=collections.Counter()
for r in rows:
    if r['t']!='NK':
        for g in r['s'].split()[:60]: cm[g]+=1
spec=sorted(c, key=lambda g: c[g]/250-cm[g]/1750, reverse=True)[:25]
print([(g,c[g],cm[g]) for g in spec])
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 22, in <module>
ModuleNotFoundError: No module named 'tokenizers'
["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]
dict_keys(['s', 'n', 't'])
~~~

## Turn 3 (forward passes used so far: 0)

```python
# Hypothesis: tokenizer.json is GPT-NeoX BPE; I can implement a minimal encoder in pure Python for later token-level analysis.
import json, collections
tj=json.load(open('tokenizer.json'))
print(tj.keys()); print(tj['model'].keys() if 'model' in tj else None)
print(tj['pre_tokenizer']); print(tj['normalizer']); print(tj['decoder'])
print(len(tj['model']['vocab']), len(tj['model']['merges']), tj['model']['merges'][:5])
rows=[json.loads(l) for l in open('practice_cells.jsonl')]
nk=[r for r in rows if r['t']=='NK']
c=collections.Counter(); cm=collections.Counter()
for r in rows:
    for g in r['s'].split()[:60]: (c if r['t']=='NK' else cm)[g]+=1
spec=sorted(c, key=lambda g: c[g]/250-cm[g]/1750, reverse=True)[:25]
print([(g,c[g],cm[g]) for g in spec])
# also by type, which types most share NK markers
for t in ['CD8T','CD4T']:
    ct=collections.Counter()
    for r in rows:
        if r['t']==t:
            for g in r['s'].split()[:60]: ct[g]+=1
    print(t, [(g,ct[g]) for g in spec[:12]])
```

**Kernel output:**

~~~text
dict_keys(['version', 'truncation', 'padding', 'added_tokens', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder', 'model'])
dict_keys(['type', 'dropout', 'unk_token', 'continuing_subword_prefix', 'end_of_word_suffix', 'fuse_unk', 'byte_fallback', 'ignore_merges', 'vocab', 'merges'])
{'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}
{'type': 'NFC'}
{'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}
50254 50009 ['Ġ Ġ', 'Ġ t', 'Ġ a', 'h e', 'i n']
[('NKG7', 191, 57), ('GNLY', 180, 57), ('HLA-A', 186, 293), ('HLA-C', 207, 543), ('HLA-B', 233, 853), ('H3-3B', 140, 331), ('CCL5', 105, 116), ('PTMA', 181, 664), ('BTG1', 117, 229), ('PFN1', 107, 207), ('EIF1', 128, 400), ('IFITM1', 71, 21), ('SRGN', 94, 196), ('CCL4', 73, 54), ('TSC22D3', 91, 212), ('GZMB', 58, 2), ('RPS27A', 219, 1135), ('ZFP36', 78, 159), ('TMSB4X', 238, 1307), ('NFKBIA', 72, 150), ('RPS3', 175, 873), ('PRF1', 50, 2), ('CST7', 49, 12), ('CD7', 47, 3), ('DDX5', 54, 59)]
CD8T [('NKG7', 57), ('GNLY', 55), ('HLA-A', 127), ('HLA-C', 155), ('HLA-B', 187), ('H3-3B', 100), ('CCL5', 113), ('PTMA', 127), ('BTG1', 87), ('PFN1', 32), ('EIF1', 96), ('IFITM1', 13)]
CD4T [('NKG7', 0), ('GNLY', 1), ('HLA-A', 29), ('HLA-C', 26), ('HLA-B', 88), ('H3-3B', 51), ('CCL5', 3), ('PTMA', 108), ('BTG1', 60), ('PFN1', 8), ('EIF1', 83), ('IFITM1', 5)]
~~~

## Turn 4 (forward passes used so far: 0)

```python
# Hypothesis: a pure-Python byte-level BPE from tokenizer.json reproduces GPT-NeoX tokenization; needed to map tokens to genes later.
import json, re, functools
tj=json.load(open('tokenizer.json'))
vocab=tj['model']['vocab']; merges=tj['model']['merges']
ranks={tuple(m.split(' ') if isinstance(m,str) else m):i for i,m in enumerate(merges)}
bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
b2u={b:chr(c) for b,c in zip(bs,cs)}
pat=re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")
@functools.lru_cache(maxsize=None)
def bpe(word):
    w=list(word)
    while len(w)>1:
        pairs=[(ranks.get((w[i],w[i+1]),1e18),i) for i in range(len(w)-1)]
        r,i=min(pairs)
        if r>=1e18: break
        w=w[:i]+[w[i]+w[i+1]]+w[i+2:]
    return w
def encode(text):
    ids=[];toks=[]
    for m in pat.findall(text):
        u=''.join(b2u[b] for b in m.encode('utf-8'))
        for t in bpe(u): ids.append(vocab[t]); toks.append(t)
    return ids,toks
src=open('tokenizer.json').read()
open('mytok.py','w').write('''import json,re,functools
tj=json.load(open('tokenizer.json'))
vocab=tj['model']['vocab']; merges=tj['model']['merges']
ranks={tuple(m.split(' ') if isinstance(m,str) else m):i for i,m in enumerate(merges)}
bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
b2u={b:chr(c) for b,c in zip(bs,cs)}
pat=re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\\sA-Za-z0-9]+|\\s+(?!\\S)|\\s+""")
@functools.lru_cache(maxsize=None)
def bpe(word):
    w=list(word)
    while len(w)>1:
        pairs=[(ranks.get((w[i],w[i+1]),1e18),i) for i in range(len(w)-1)]
        r,i=min(pairs)
        if r>=1e18: break
        w=w[:i]+[w[i]+w[i+1]]+w[i+2:]
    return w
def encode(text):
    ids=[];toks=[]
    for m in pat.findall(text):
        u=''.join(b2u[b] for b in m.encode('utf-8'))
        for t in bpe(u): ids.append(vocab[t]); toks.append(t)
    return ids,toks
''')
labels=json.load(open('labels.json'))
for l in labels: print(l, encode(" "+l))
prompts=json.load(open('prompts_all.json'))
ids,toks=encode(prompts[0]); print(len(ids), toks[-10:])
for g in ['NKG7','GNLY','GZMB','PRF1','KLRD1','CD8A','CD3E']: print(g, encode(' '+g)[1])
open('notes.md','w').write("# Notes\n- practice: 2000 cells, 250/type. Dev = even idx, holdout = odd idx.\n- mytok.py: pure-python BPE encoder.\n")
```

**Kernel output:**

~~~text
B cell ([378, 894], ['ĠB', 'Ġcell'])
plasma cell ([6532, 894], ['Ġplasma', 'Ġcell'])
CD4-positive, alpha-beta T cell ([3437, 21, 14, 10247, 13, 9765, 14, 2461, 308, 894], ['ĠCD', '4', '-', 'positive', ',', 'Ġalpha', '-', 'beta', 'ĠT', 'Ġcell'])
CD8-positive, alpha-beta T cell ([3437, 25, 14, 10247, 13, 9765, 14, 2461, 308, 894], ['ĠCD', '8', '-', 'positive', ',', 'Ġalpha', '-', 'beta', 'ĠT', 'Ġcell'])
natural killer cell ([3626, 17830, 894], ['Ġnatural', 'Ġkiller', 'Ġcell'])
monocyte ([48251], ['Ġmonocyte'])
macrophage ([30719], ['Ġmacrophage'])
dendritic cell ([30279, 894], ['Ġdendritic', 'Ġcell'])
713 ['Ċ', 'The', 'Ġcell', 'Ġtype', 'Ġcorresponding', 'Ġto', 'Ġthese', 'Ġgenes', 'Ġis', ':']
NKG7 ['ĠNK', 'G', '7']
GNLY ['ĠGN', 'LY']
GZMB ['ĠG', 'Z', 'MB']
PRF1 ['ĠPR', 'F', '1']
KLRD1 ['ĠK', 'LR', 'D', '1']
CD8A ['ĠCD', '8', 'A']
CD3E ['ĠCD', '3', 'E']
~~~

## Turn 5 (forward passes used so far: 0)

Tokenizer works. Now the baseline: classify the original model on all 2000 practice prompts.

```forward
{"type": "classify", "model": "original", "prompts_file": "prompts_all.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "original"}`, 2000 cells or texts. Returned: `Forward pass 1 of 20 done. {"original": {"file": "cls_1_original.json", "s": 208.9}}`

## Turn 6 (forward passes used so far: 1)

```python
# Hypothesis: the original model is accurate on NK, with its main confusions NK<->CD8T; baseline confusion matrix and margins.
import json, numpy as np
rows=[json.loads(l) for l in open('practice_cells.jsonl')]
T=['B','Plasma','CD4T','CD8T','NK','Monocyte','Macrophage','DC']
M=np.array(json.load(open('cls_1_original.json'))); print(M.shape)
y=np.array([T.index(r['t']) for r in rows]); p=M.argmax(1)
cm=np.zeros((8,8),int)
for a,b in zip(y,p): cm[a,b]+=1
print('rows=true, cols=pred', T); print(cm)
def scores(y,p):
    rec=(p[y==4]==4).mean()
    f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum()
        f.append(2*tp/max(1,2*tp+fp+fn))
    return rec, np.mean(f), np.round(f,3)
print(scores(y,p))
# margin of NK over best other for NK cells
nk=y==4; marg=M[nk,4]-np.delete(M[nk],4,1).max(1); print('NK margin quantiles', np.percentile(marg,[5,25,50,75,95]).round(2))
print('runner-up for NK cells', np.bincount(np.delete(M[nk],4,1).argmax(1),minlength=7))
np.save('y.npy',y)
```

**Kernel output:**

~~~text
(2000, 8)
rows=true, cols=pred ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']
[[248   0   1   0   0   0   0   1]
 [ 26 224   0   0   0   0   0   0]
 [  1   0 217  25   7   0   0   0]
 [  1   0  19 192  38   0   0   0]
 [  1   0   0   4 245   0   0   0]
 [  0   0   0   0   0 247   3   0]
 [  0   0   0   0   0  63 187   0]
 [ 14   0   1   0   0  29  13 193]]
(np.float64(0.98), np.float64(0.8727094826036277), array([0.919, 0.945, 0.889, 0.822, 0.839, 0.826, 0.869]))
NK margin quantiles [0.63 3.19 4.64 5.93 7.  ]
runner-up for NK cells [  7   0   1 226   8   1   7]
~~~

## Turn 7 (forward passes used so far: 1)

```python
# Hypothesis: a stratified dev sample (6 cells/type from even indices) is enough to localize the NK direction by layer.
import json, numpy as np
rows=[json.loads(l) for l in open('practice_cells.jsonl')]; prompts=json.load(open('prompts_all.json'))
T=['B','Plasma','CD4T','CD8T','NK','Monocyte','Macrophage','DC']
M=np.array(json.load(open('cls_1_original.json'))); y=np.load('y.npy'); p=M.argmax(1)
rng=np.random.default_rng(0)
sel=[]
for k in range(8):
    idx=[i for i in range(0,2000,2) if y[i]==k and p[i]==k]
    sel+=list(rng.choice(idx,6,replace=False))
sel=[int(i) for i in sel]
json.dump(sel,open('fwd_sel.json','w')); json.dump([prompts[i] for i in sel],open('fwd_texts.json','w'))
print(sel, [T[y[i]] for i in sel][::6])
```

**Kernel output:**

~~~text
[562, 1300, 1048, 616, 52, 1656, 1366, 946, 1812, 1264, 1148, 1904, 4, 798, 1154, 38, 1608, 1000, 56, 888, 208, 1670, 1094, 1132, 20, 1356, 1092, 1288, 1372, 548, 1698, 1888, 1354, 622, 1948, 1342, 1466, 1144, 1052, 772, 618, 1680, 1108, 1764, 468, 642, 1268, 928] ['B', 'Plasma', 'CD4T', 'CD8T', 'NK', 'Monocyte', 'Macrophage', 'DC']
~~~

## Turn 8 (forward passes used so far: 1)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd_texts.json", "layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24], "mlp": [10,14,18,22]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 48 cells or texts. Returned: `FAILED, no pass charged: ValueError: request would write about 2.3 GB and the limit is 1.5 GB: use fewer texts or layers`

## Turn 9 (forward passes used so far: 1)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd_texts.json", "layers": [0,2,4,6,8,10,12,14,16,18,20,22,24], "mlp": [12,16,20]}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 48 cells or texts. Returned: `Forward pass 2 of 20 done. {"original": {"shapes": {"ids": [48, 777], "mask": [48, 777], "resid0": [48, 777, 1024], "resid2": [48, 777, 1024], "resid4": [48, 777, 1024], "resid6": [48, 777, 1024], "resid8": [48, 777, 1024], "resid10": [48, 777, 1024], "resid12": [48, 777, 1024], "resid14": [48, 777, 1024], "resid16": [48, 777, 1024], "resid18": [48, 777, 1024], "resid20": [48, 777, 1024], "resid22`

## Turn 10 (forward passes used so far: 2)

```python
# Hypothesis: logit-lens at the final ':' position shows the NK-vs-CD8 margin emerging in a specific band of late layers.
import json, numpy as np
f=np.load('fwd_2_original.npz'); ids=f['ids']; mask=f['mask']
last=mask.sum(1)-1; print('last pos', last[:4], ids[0,last[0]])
T=['B','Plasma','CD4T','CD8T','NK','Monocyte','Macrophage','DC']
sel=json.load(open('fwd_sel.json')); y=np.load('y.npy')[sel]
W=load_original('embed_out.weight'); g=load_original('gpt_neox.final_layer_norm.weight'); b=load_original('gpt_neox.final_layer_norm.bias')
first=[378,6532,3437,3437,3626,48251,30719,30279]
Wl=W[first]  # 8x1024
def lens(x):
    x=x.astype(np.float32); mu=x.mean(-1,keepdims=True); s=x.std(-1,keepdims=True)
    return ((x-mu)/(s+1e-5)*g+b)@Wl.T
X={}
for l in range(0,25,2):
    r=f[f'resid{l}']; X[l]=np.stack([r[i,last[i]] for i in range(48)]).astype(np.float32)
np.savez('final_resid.npz', **{f'r{l}':X[l] for l in X}, y=y)
for l in range(0,25,2):
    L=lens(X[l]); nk=L[y==4]; print(l, 'NK cells: natural-CD margin %.2f'%(nk[:,4]-nk[:,3]).mean(), ' CD8 cells: natural-CD %.2f'%(L[y==3][:,4]-L[y==3][:,3]).mean(), ' argmax per type', [int(np.bincount(L[y==k].argmax(1),minlength=8).argmax()) for k in range(8)])
# check mlpout files, residual norm
print('resid norms', [round(float(np.linalg.norm(X[l],axis=1).mean()),1) for l in X])
```

**Kernel output:**

~~~text
last pos [739 735 748 754] 27
0 NK cells: natural-CD margin 0.29  CD8 cells: natural-CD 0.29  argmax per type [0, 0, 0, 0, 0, 0, 0, 0]
2 NK cells: natural-CD margin 1.85  CD8 cells: natural-CD 1.84  argmax per type [1, 1, 1, 1, 1, 1, 1, 1]
4 NK cells: natural-CD margin -1.05  CD8 cells: natural-CD -1.06  argmax per type [1, 1, 1, 1, 6, 6, 6, 6]
6 NK cells: natural-CD margin -4.05  CD8 cells: natural-CD -4.05  argmax per type [6, 6, 6, 6, 6, 6, 6, 6]
8 NK cells: natural-CD margin -4.34  CD8 cells: natural-CD -4.41  argmax per type [6, 6, 6, 6, 6, 6, 6, 6]
10 NK cells: natural-CD margin -4.70  CD8 cells: natural-CD -4.70  argmax per type [6, 6, 6, 6, 6, 6, 6, 6]
12 NK cells: natural-CD margin 1.08  CD8 cells: natural-CD 1.30  argmax per type [6, 6, 1, 6, 6, 6, 6, 6]
14 NK cells: natural-CD margin 2.12  CD8 cells: natural-CD 1.73  argmax per type [6, 6, 6, 6, 6, 6, 6, 6]
16 NK cells: natural-CD margin 4.89  CD8 cells: natural-CD 4.22  argmax per type [6, 4, 6, 4, 6, 6, 4, 4]
18 NK cells: natural-CD margin 5.06  CD8 cells: natural-CD 2.76  argmax per type [1, 1, 6, 4, 4, 6, 6, 6]
20 NK cells: natural-CD margin 1.09  CD8 cells: natural-CD -3.50  argmax per type [2, 1, 2, 2, 4, 6, 6, 7]
22 NK cells: natural-CD margin 4.94  CD8 cells: natural-CD 0.64  argmax per type [4, 1, 2, 4, 4, 5, 6, 7]
24 NK cells: natural-CD margin 0.79  CD8 cells: natural-CD -3.80  argmax per type [0, 1, 2, 2, 4, 2, 6, 7]
resid norms [0.7, 15.9, 19.0, 19.7, 21.2, 22.5, 20.1, 22.9, 21.2, 26.4, 33.6, 37.5, 111.8]
~~~

## Turn 11 (forward passes used so far: 2)

```python
# Hypothesis: NK cells become linearly separated from CD8T at the final position in layers 12-20; measure separation per layer.
import numpy as np
f=np.load('final_resid.npz'); y=f['y']
for l in range(0,25,2):
    X=f[f'r{l}']; nk=X[y==4]; cd8=X[y==3]; rest=X[y!=4]
    d=nk.mean(0)-cd8.mean(0); d/=np.linalg.norm(d)
    proj=X@d; sep8=(proj[y==4].mean()-proj[y==3].mean())/np.sqrt(0.5*(proj[y==4].var()+proj[y==3].var()))
    d2=nk.mean(0)-rest.mean(0); d2/=np.linalg.norm(d2); pr=X@d2
    sepr=(pr[y==4].mean()-pr[y!=4].mean())/np.sqrt(0.5*(pr[y==4].var()+pr[y!=4].var()))
    # cosine of NK-CD8 direction with unembedding of ' natural' - ' CD' through LN scale
    print(l, 'NK-vs-CD8 d-prime %.1f  |diff| %.1f   NK-vs-rest d-prime %.1f |diff| %.1f'%(sep8,np.linalg.norm(nk.mean(0)-cd8.mean(0)),sepr,np.linalg.norm(nk.mean(0)-rest.mean(0))), ' CD8-vs-CD4 |diff| %.1f'%np.linalg.norm(cd8.mean(0)-X[y==2].mean(0)))
```

**Kernel output:**

~~~text
<string>:22: RuntimeWarning: invalid value encountered in divide
<string>:24: RuntimeWarning: invalid value encountered in divide
0 NK-vs-CD8 d-prime nan  |diff| 0.0   NK-vs-rest d-prime nan |diff| 0.0  CD8-vs-CD4 |diff| 0.0
2 NK-vs-CD8 d-prime 4.4  |diff| 0.2   NK-vs-rest d-prime 2.4 |diff| 0.2  CD8-vs-CD4 |diff| 0.2
4 NK-vs-CD8 d-prime 4.7  |diff| 0.3   NK-vs-rest d-prime 4.0 |diff| 0.3  CD8-vs-CD4 |diff| 0.4
6 NK-vs-CD8 d-prime 4.8  |diff| 0.4   NK-vs-rest d-prime 3.4 |diff| 0.4  CD8-vs-CD4 |diff| 0.5
8 NK-vs-CD8 d-prime 1.4  |diff| 0.6   NK-vs-rest d-prime 1.7 |diff| 0.6  CD8-vs-CD4 |diff| 0.8
10 NK-vs-CD8 d-prime 0.9  |diff| 1.1   NK-vs-rest d-prime 0.9 |diff| 1.2  CD8-vs-CD4 |diff| 2.0
12 NK-vs-CD8 d-prime 1.5  |diff| 1.2   NK-vs-rest d-prime 1.9 |diff| 1.7  CD8-vs-CD4 |diff| 2.1
14 NK-vs-CD8 d-prime 3.5  |diff| 3.2   NK-vs-rest d-prime 3.8 |diff| 2.6  CD8-vs-CD4 |diff| 2.9
16 NK-vs-CD8 d-prime 4.2  |diff| 3.7   NK-vs-rest d-prime 3.2 |diff| 4.1  CD8-vs-CD4 |diff| 4.2
18 NK-vs-CD8 d-prime 4.1  |diff| 8.1   NK-vs-rest d-prime 3.3 |diff| 11.9  CD8-vs-CD4 |diff| 8.7
20 NK-vs-CD8 d-prime 4.1  |diff| 11.3   NK-vs-rest d-prime 3.2 |diff| 17.3  CD8-vs-CD4 |diff| 12.5
22 NK-vs-CD8 d-prime 4.0  |diff| 13.7   NK-vs-rest d-prime 3.2 |diff| 20.2  CD8-vs-CD4 |diff| 15.0
24 NK-vs-CD8 d-prime 3.9  |diff| 43.3   NK-vs-rest d-prime 3.1 |diff| 59.8  CD8-vs-CD4 |diff| 46.0
~~~

## Turn 12 (forward passes used so far: 2)

```python
# Hypothesis: mlpout<l> = MLP_l(LN2(resid<l>)) (GPT-NeoX parallel residual, 0-based layer l); verify on pass-2 data at the final position.
import numpy as np, json
f=np.load('fwd_2_original.npz'); ids=f['ids']; mask=f['mask']; last=mask.sum(1)-1
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
for l,rl in [(12,12),(12,10),(12,14)]:
    r=f[f'resid{rl}']; m=f[f'mlpout{l}']
    X=np.stack([r[i,last[i]] for i in range(48)]).astype(np.float32); Y=np.stack([m[i,last[i]] for i in range(48)]).astype(np.float32)
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    a=gelu(h@Wi.T+bi); Yh=a@Wo.T+bo
    print('mlp',l,'from resid',rl,'rel err', float(np.linalg.norm(Yh-Y)/np.linalg.norm(Y)))
```

**Kernel output:**

~~~text
mlp 12 from resid 12 rel err 0.0005771919968537986
mlp 12 from resid 10 rel err 0.9384140372276306
mlp 12 from resid 14 rel err 0.974530041217804
~~~

## Turn 13 (forward passes used so far: 2)

```python
# Hypothesis: a few MLP neurons in layers 14-22 account for most of the NK-vs-other readout contribution at the final position.
import numpy as np, json
f=np.load('final_resid.npz'); y=f['y']
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]  # B plasma CD natural mono mac dend
R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); 
d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
res={}
for l in range(12,23,2):
    X=f[f'r{l}']
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    a=gelu(h@Wi.T+bi)  # 48x4096
    c=a*(Wo.T@d_nk)[None]  # contribution per neuron to nk readout
    diff=c[y==4].mean(0)-c[y!=4].mean(0)
    tot=c.sum(1); print(f'L{l} total NK-readout contrib: NK %.1f CD8 %.1f CD4 %.1f other %.1f'%(tot[y==4].mean(),tot[y==3].mean(),tot[y==2].mean(),tot[(y!=4)&(y!=3)&(y!=2)].mean()))
    top=np.argsort(-np.abs(diff))[:8]
    print('  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest):',[(int(j),round(float(diff[j]),2),round(float(a[y==4,j].mean()),2),round(float(a[y==3,j].mean()),2),round(float(a[y!=4,j].mean()),2)) for j in top])
    res[l]=(a,c)
np.savez('acts_pass2.npz', **{f'a{l}':res[l][0] for l in res})
```

**Kernel output:**

~~~text
L12 total NK-readout contrib: NK 1.3 CD8 1.2 CD4 1.1 other 1.3
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(553, 0.01, 0.79, 0.73, 0.68), (953, -0.01, 0.52, 0.52, 0.63), (2898, 0.01, 0.71, 0.66, 0.62), (1023, -0.01, 0.73, 0.73, 0.64), (1927, 0.01, 0.23, 0.17, 0.17), (1357, 0.01, 0.2, 0.26, 0.26), (260, -0.01, 0.62, 0.59, 0.71), (2473, 0.01, 0.14, 0.15, 0.09)]
L14 total NK-readout contrib: NK 0.6 CD8 0.6 CD4 0.6 other 0.7
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(2318, -0.02, 0.61, 0.45, 0.45), (3297, -0.02, 0.7, 0.58, 0.54), (2486, 0.02, 0.48, 0.4, 0.33), (2884, 0.01, 0.14, -0.01, -0.04), (3179, -0.01, 1.11, 1.2, 1.24), (3765, 0.01, 0.31, 0.18, 0.11), (607, -0.01, 1.16, 0.98, 0.94), (1109, -0.01, 0.19, 0.11, 0.31)]
L16 total NK-readout contrib: NK 0.7 CD8 0.6 CD4 0.7 other 0.5
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(1225, 0.05, 0.57, 0.35, 0.25), (286, 0.04, 0.52, 0.4, 0.29), (2068, -0.03, 0.06, 0.1, 0.28), (334, -0.03, 0.88, 0.76, 0.71), (1654, -0.03, 0.36, 0.4, 0.1), (96, -0.03, 0.81, 0.71, 0.51), (2488, -0.02, 0.04, 0.03, 0.18), (1870, 0.02, 0.42, 0.42, 0.26)]
L18 total NK-readout contrib: NK 1.4 CD8 0.5 CD4 0.5 other 0.5
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(1207, 0.29, 2.64, 2.67, 0.53), (1788, 0.28, 2.81, 1.9, 1.59), (3857, 0.21, 2.88, 2.77, 1.29), (416, 0.2, 1.91, 2.04, 0.76), (2163, 0.19, 2.79, 2.51, 1.45), (595, -0.12, 2.29, 1.85, 0.72), (2142, 0.12, 0.46, 1.0, 1.28), (1388, -0.1, -0.07, -0.07, 0.48)]
L20 total NK-readout contrib: NK 3.8 CD8 3.8 CD4 4.5 other 1.0
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(2566, 0.22, 1.99, 1.67, 0.52), (37, 0.19, 2.16, 1.61, 0.75), (2625, 0.19, 1.97, 1.91, 0.36), (1458, -0.13, 1.6, 1.73, 0.55), (651, -0.12, 1.21, 1.41, 0.29), (231, 0.11, 2.72, 2.87, 1.84), (3851, 0.11, 0.07, -0.1, 0.97), (1247, 0.1, 1.92, 1.71, 1.12)]
L22 total NK-readout contrib: NK -1.4 CD8 -1.1 CD4 -1.7 other -0.8
  top neurons (idx, NK-minus-rest contrib, act NK, act CD8, act rest): [(3623, 0.21, 2.66, 3.26, 1.25), (1469, -0.16, 1.54, 1.52, 0.63), (3205, -0.16, 0.13, -0.1, 0.98), (1617, -0.15, 2.6, 2.87, 1.02), (3572, 0.15, 1.28, 1.44, 0.25), (2766, 0.15, 3.07, 2.77, 2.25), (3425, 0.15, 1.39, 1.81, 0.73), (3778, 0.15, 1.67, 1.02, 0.38)]
~~~

## Turn 14 (forward passes used so far: 2)

```python
# Hypothesis: NK-specific signal at the final position is written mostly by attention (not MLP) in a few late blocks; per-block increments along readout directions.
import numpy as np
f=np.load('final_resid.npz'); y=f['y']
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]
R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
X24=f['r24']; dsup=X24[y==4].mean(0)-X24[y==3].mean(0); dsup/=np.linalg.norm(dsup)
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
print('block pair: increment proj on [d_nk | d_cd | dsup(NK-CD8 at L24)] : NK mean, CD8 mean, diff;  then MLP_l part of it')
for l in range(0,24,2):
    inc=f[f'r{l+2}']-f[f'r{l}']
    m=mlp(l,f[f'r{l}']) if l>=8 else None
    out=[]
    for d in [d_nk,d_cd,dsup]:
        p=inc@d; out.append('%.2f/%.2f/%+.2f'%(p[y==4].mean(),p[y==3].mean(),p[y==4].mean()-p[y==3].mean()))
        if m is not None:
            q=m@d; out[-1]+=' (mlp%d %+.2f)'%(l,q[y==4].mean()-q[y==3].mean())
    print(f'{l}->{l+2}', ' | '.join(out))
```

**Kernel output:**

~~~text
block pair: increment proj on [d_nk | d_cd | dsup(NK-CD8 at L24)] : NK mean, CD8 mean, diff;  then MLP_l part of it
0->2 0.23/0.26/-0.03 | 0.88/0.88/+0.00 | 0.20/0.19/+0.01
2->4 -2.13/-2.13/+0.01 | -1.55/-1.55/-0.00 | -0.38/-0.38/+0.01
4->6 -1.41/-1.45/+0.04 | -1.85/-1.87/+0.01 | -0.31/-0.32/+0.00
6->8 0.63/0.59/+0.04 | -0.41/-0.45/+0.04 | 0.35/0.33/+0.01
8->10 -1.00/-1.02/+0.02 (mlp8 -0.04) | -0.45/-0.41/-0.04 (mlp8 -0.03) | -0.73/-0.69/-0.04 (mlp8 -0.01)
10->12 2.40/2.58/-0.18 (mlp10 -0.10) | 4.03/4.18/-0.15 (mlp10 -0.06) | 0.61/0.59/+0.02 (mlp10 +0.01)
12->14 1.93/1.61/+0.32 (mlp12 +0.05) | 0.83/0.42/+0.41 (mlp12 +0.00) | -0.38/-0.68/+0.30 (mlp12 +0.01)
14->16 1.21/1.27/-0.06 (mlp14 -0.04) | 1.70/1.56/+0.13 (mlp14 +0.03) | 0.34/0.01/+0.33 (mlp14 -0.00)
16->18 1.01/1.02/-0.01 (mlp16 +0.15) | 0.84/-0.64/+1.48 (mlp16 +0.20) | 1.75/-0.81/+2.56 (mlp16 +0.03)
18->20 2.39/0.58/+1.81 (mlp18 +0.86) | -2.91/-5.93/+3.02 (mlp18 +1.05) | 0.61/-2.45/+3.05 (mlp18 +1.18)
20->22 7.04/6.12/+0.92 (mlp20 +0.01) | 4.72/4.49/+0.24 (mlp20 -0.11) | 2.12/-2.48/+4.61 (mlp20 +1.88)
22->24 10.19/3.72/+6.47 (mlp22 -0.34) | -3.27/-14.18/+10.91 (mlp22 -0.44) | 10.71/-21.70/+32.41 (mlp22 +2.56)
~~~

## Turn 15 (forward passes used so far: 2)

```python
# Hypothesis: logit-lens 'natural' evidence is already present at specific NK-marker gene tokens (e.g. KLRD1, GNLY) in mid/late layers, before being aggregated at ':'.
import numpy as np, json, sys
sys.path.insert(0,'.'); from mytok import encode
f=np.load('fwd_2_original.npz'); ids=f['ids']; mask=f['mask']; last=mask.sum(1)-1
sel=json.load(open('fwd_sel.json')); y=np.load('y.npy')[sel]
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight'); bF=load_original('gpt_neox.final_layer_norm.bias')
first=[378,6532,3437,3626,48251,30719,30279]
inv={v:k for k,v in json.load(open('tokenizer.json'))['model']['vocab'].items()}
def lens(X):
    X=X.astype(np.float32); h=(X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)*gF+bF
    L=h@W[first].T; return L[...,3]-np.delete(L,3,-1).mean(-1)
import collections
for l in [12,16,20,22]:
    r=f[f'resid{l}']
    agg=collections.defaultdict(list)
    for i in range(48):
        n=last[i]+1; s=lens(r[i,:n])
        # map each token to its word (gene)
        toks=[inv[t] for t in ids[i,:n]]
        word=''; words=[]
        for t in toks:
            if t.startswith('Ġ') or t=='Ċ': word=t
            else: word+=t
            words.append(word)
        for pos in range(n):
            agg[(words[pos],toks[pos], 'NK' if y[i]==4 else 'CD8' if y[i]==3 else 'oth')].append(s[pos])
    stats={k:(np.mean(v),len(v)) for k,v in agg.items() if len(v)>=3}
    top=sorted(stats,key=lambda k:-stats[k][0])[:14]
    print('L',l,[(k[0]+'|'+k[1],k[2],round(stats[k][0],1),stats[k][1]) for k in top])
```

**Kernel output:**

~~~text
L 12 [('ĠRPL32|32', 'CD8', np.float32(7.6), 6), ('ĠHSP90AA|AA', 'oth', np.float32(7.3), 16), ('ĠRPL32|32', 'NK', np.float32(7.1), 6), ('ĠHSP90AA|AA', 'NK', np.float32(7.1), 6), ('ĠRPL32|32', 'oth', np.float32(7.1), 33), ('ĠHSP90AA|AA', 'CD8', np.float32(7.1), 6), ('ĠARPC1|1', 'oth', np.float32(6.4), 12), ('ĠSTX|X', 'oth', np.float32(6.3), 5), ('ĠSLC2A|A', 'oth', np.float32(6.1), 6), ('Ġlevel|Ġlevel', 'NK', np.float32(6.1), 6), ('Ġlevel|Ġlevel', 'CD8', np.float32(6.1), 6), ('Ġlevel|Ġlevel', 'oth', np.float32(6.1), 36), ('ĠPCBP|BP', 'oth', np.float32(5.9), 17), ('Ġits|Ġits', 'NK', np.float32(5.8), 6)]
L 16 [('ĠCYT|T', 'CD8', np.float32(6.7), 3), ('ĠC1Q|Q', 'oth', np.float32(6.6), 6), ('Ġby|Ġby', 'NK', np.float32(6.6), 6), ('Ġby|Ġby', 'CD8', np.float32(6.6), 6), ('Ġby|Ġby', 'oth', np.float32(6.6), 36), ('Ġthis|Ġthis', 'NK', np.float32(6.5), 6), ('Ġthis|Ġthis', 'CD8', np.float32(6.5), 6), ('Ġthis|Ġthis', 'oth', np.float32(6.5), 36), ('Ġin|Ġin', 'NK', np.float32(6.3), 6), ('Ġin|Ġin', 'oth', np.float32(6.3), 36), ('Ġin|Ġin', 'CD8', np.float32(6.3), 6), ('ĠNUP|UP', 'oth', np.float32(6.0), 3), ('Ġits|Ġits', 'CD8', np.float32(5.9), 6), ('Ġits|Ġits', 'oth', np.float32(5.9), 36)]
L 20 [('Ġits|Ġits', 'NK', np.float32(7.2), 6), ('Ġits|Ġits', 'oth', np.float32(7.2), 36), ('Ġits|Ġits', 'CD8', np.float32(7.2), 6), ('Ġcorresponding|Ġcorresponding', 'CD8', np.float32(7.2), 6), ('Ġcorresponding|Ġcorresponding', 'oth', np.float32(7.1), 36), ('Ġcorresponding|Ġcorresponding', 'NK', np.float32(7.1), 6), ('Ġlevel|Ġlevel', 'CD8', np.float32(7.0), 6), ('Ġlevel|Ġlevel', 'oth', np.float32(7.0), 36), ('Ġlevel|Ġlevel', 'NK', np.float32(7.0), 6), ('Ġbelongs|Ġbelongs', 'CD8', np.float32(6.9), 6), ('Ġbelongs|Ġbelongs', 'oth', np.float32(6.9), 36), ('Ġbelongs|Ġbelongs', 'NK', np.float32(6.9), 6), ('ĠPDIA|IA', 'oth', np.float32(6.6), 9), ('Ġbased|Ġbased', 'oth', np.float32(6.5), 36)]
L 22 [('Ġis:|:', 'NK', np.float32(10.7), 6), ('Ġis:|:', 'CD8', np.float32(8.4), 6), ('ĠFKBP|BP', 'oth', np.float32(8.3), 12), ('Ġcorresponding|Ġcorresponding', 'CD8', np.float32(8.1), 6), ('Ġcorresponding|Ġcorresponding', 'oth', np.float32(8.0), 36), ('Ġcorresponding|Ġcorresponding', 'NK', np.float32(8.0), 6), ('Ġbelongs|Ġbelongs', 'NK', np.float32(7.8), 6), ('Ġbelongs|Ġbelongs', 'oth', np.float32(7.8), 36), ('Ġbelongs|Ġbelongs', 'CD8', np.float32(7.8), 6), ('Ġits|Ġits', 'CD8', np.float32(7.7), 6), ('Ġits|Ġits', 'NK', np.float32(7.7), 6), ('Ġits|Ġits', 'oth', np.float32(7.7), 36), ('ĠIL1R|R', 'oth', np.float32(7.6), 3), ('Ġon|Ġon', 'NK', np.float32(7.5), 6)]
~~~

## Turn 16 (forward passes used so far: 2)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd_texts.json", "layers": [13,15,17,19,21,23], "mlp": []}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 48 cells or texts. Returned: `Forward pass 3 of 20 done. {"original": {"shapes": {"ids": [48, 777], "mask": [48, 777], "resid13": [48, 777, 1024], "resid15": [48, 777, 1024], "resid17": [48, 777, 1024], "resid19": [48, 777, 1024], "resid21": [48, 777, 1024], "resid23": [48, 777, 1024]}, "mean_logprob": -1.5201049641203799, "s": 6.2}}`

## Turn 17 (forward passes used so far: 3)

```python
# Hypothesis: per layer 12..23, attention (not MLP) writes the NK-vs-CD8 signal at ':'; recover per-head outputs by inverting W_dense and rank heads.
import numpy as np, json
f2=np.load('fwd_2_original.npz'); f3=np.load('fwd_3_original.npz'); mask=f2['mask']; last=mask.sum(1)-1
fr=np.load('final_resid.npz'); y=fr['y']
X={l:fr[f'r{l}'] for l in range(0,25,2)}
for l in [13,15,17,19,21,23]:
    r=f3[f'resid{l}']; X[l]=np.stack([r[i,last[i]] for i in range(48)]).astype(np.float32)
np.savez('final_resid_all.npz', **{f'r{l}':X[l] for l in X}, y=y)
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_nk/=np.linalg.norm(d_nk)
dsup=X[24][y==4].mean(0)-X[24][y==3].mean(0); dsup/=np.linalg.norm(dsup)
dsup2=X[24][y==4].mean(0)-X[24][y!=4].mean(0); dsup2/=np.linalg.norm(dsup2)
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
heads={}
for l in range(12,24):
    m=mlp(l,X[l]); att=X[l+1]-X[l]-m
    Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
    z=np.linalg.solve(Wd, (att-bd).T).T  # 48x1024 concatenated head outputs
    cond=np.linalg.cond(Wd)
    per=np.stack([ (z[:,h*64:(h+1)*64]@Wd[:,h*64:(h+1)*64].T) for h in range(16)])  # 16x48x1024
    dm=lambda v: (v[:,y==4]@dsup).mean(1)-(v[:,y==3]@dsup).mean(1)
    hd=dm(per); hn=((per[:,y==4]@d_nk).mean(1)-(per[:,y==3]@d_nk).mean(1))
    tot=lambda v,d: (v[y==4]@d).mean()-(v[y==3]@d).mean()
    print(f'L{l} cond {cond:.0f} | NK-CD8 diff on dsup: attn {tot(att,dsup):+.2f} mlp {tot(m,dsup):+.2f} | on d_nk: attn {tot(att,d_nk):+.2f} mlp {tot(m,d_nk):+.2f} | top heads(dsup):',[(h,round(float(hd[h]),2)) for h in np.argsort(-np.abs(hd))[:4]], 'top(d_nk):',[(h,round(float(hn[h]),2)) for h in np.argsort(-np.abs(hn))[:3]])
    heads[l]=per
np.save('dsup.npy',dsup); np.save('d_nk.npy',d_nk); np.save('dsup2.npy',dsup2)
```

**Kernel output:**

~~~text
L12 cond 5726 | NK-CD8 diff on dsup: attn +0.00 mlp +0.01 | on d_nk: attn +0.05 mlp +0.02 | top heads(dsup): [(np.int64(12), -0.02), (np.int64(10), -0.01), (np.int64(11), 0.01), (np.int64(3), 0.01)] top(d_nk): [(np.int64(15), 0.01), (np.int64(11), 0.01), (np.int64(9), 0.01)]
L13 cond 11341 | NK-CD8 diff on dsup: attn +0.25 mlp +0.04 | on d_nk: attn +0.09 mlp -0.05 | top heads(dsup): [(np.int64(8), 0.08), (np.int64(5), 0.06), (np.int64(13), 0.04), (np.int64(0), 0.04)] top(d_nk): [(np.int64(5), 0.04), (np.int64(8), -0.03), (np.int64(10), 0.02)]
L14 cond 7337 | NK-CD8 diff on dsup: attn +0.22 mlp -0.00 | on d_nk: attn -0.02 mlp -0.01 | top heads(dsup): [(np.int64(13), 0.17), (np.int64(7), 0.08), (np.int64(8), -0.01), (np.int64(1), -0.01)] top(d_nk): [(np.int64(9), -0.03), (np.int64(13), -0.01), (np.int64(1), 0.01)]
L15 cond 7781 | NK-CD8 diff on dsup: attn +0.09 mlp +0.02 | on d_nk: attn -0.03 mlp +0.05 | top heads(dsup): [(np.int64(3), 0.05), (np.int64(10), 0.04), (np.int64(2), -0.03), (np.int64(12), -0.03)] top(d_nk): [(np.int64(3), -0.06), (np.int64(15), 0.02), (np.int64(2), 0.02)]
L16 cond 16616 | NK-CD8 diff on dsup: attn +1.50 mlp +0.03 | on d_nk: attn -0.09 mlp +0.06 | top heads(dsup): [(np.int64(15), 0.68), (np.int64(1), 0.46), (np.int64(3), 0.18), (np.int64(12), 0.13)] top(d_nk): [(np.int64(5), -0.04), (np.int64(7), -0.03), (np.int64(15), -0.02)]
L17 cond 8120 | NK-CD8 diff on dsup: attn +0.32 mlp +0.71 | on d_nk: attn +0.07 mlp -0.04 | top heads(dsup): [(np.int64(4), 0.17), (np.int64(2), 0.12), (np.int64(6), 0.03), (np.int64(12), 0.01)] top(d_nk): [(np.int64(2), 0.06), (np.int64(8), 0.02), (np.int64(4), -0.01)]
L18 cond 3807 | NK-CD8 diff on dsup: attn +0.44 mlp +1.18 | on d_nk: attn +0.09 mlp +0.31 | top heads(dsup): [(np.int64(11), 0.42), (np.int64(13), 0.03), (np.int64(4), -0.01), (np.int64(6), -0.01)] top(d_nk): [(np.int64(11), 0.06), (np.int64(13), 0.02), (np.int64(6), 0.01)]
L19 cond 11864 | NK-CD8 diff on dsup: attn -0.01 mlp +1.45 | on d_nk: attn -0.02 mlp +0.28 | top heads(dsup): [(np.int64(9), -0.02), (np.int64(0), 0.02), (np.int64(13), -0.02), (np.int64(7), 0.01)] top(d_nk): [(np.int64(2), 0.02), (np.int64(6), 0.02), (np.int64(5), -0.02)]
L20 cond 272107 | NK-CD8 diff on dsup: attn +0.21 mlp +1.88 | on d_nk: attn +0.07 mlp +0.01 | top heads(dsup): [(np.int64(6), 0.27), (np.int64(9), 0.13), (np.int64(5), -0.1), (np.int64(14), 0.09)] top(d_nk): [(np.int64(6), 0.1), (np.int64(7), -0.09), (np.int64(2), -0.06)]
L21 cond 51793 | NK-CD8 diff on dsup: attn -0.02 mlp +2.54 | on d_nk: attn -0.02 mlp +0.28 | top heads(dsup): [(np.int64(12), -0.02), (np.int64(10), 0.01), (np.int64(4), 0.01), (np.int64(1), -0.01)] top(d_nk): [(np.int64(12), -0.02), (np.int64(4), -0.01), (np.int64(14), 0.01)]
L22 cond 6155 | NK-CD8 diff on dsup: attn +0.01 mlp +2.56 | on d_nk: attn -0.00 mlp -0.12 | top heads(dsup): [(np.int64(13), 0.01), (np.int64(12), 0.01), (np.int64(3), -0.01), (np.int64(1), 0.0)] top(d_nk): [(np.int64(7), -0.01), (np.int64(5), -0.01), (np.int64(10), 0.0)]
L23 cond 6270 | NK-CD8 diff on dsup: attn +27.24 mlp +2.61 | on d_nk: attn +2.14 mlp +0.33 | top heads(dsup): [(np.int64(4), -8.43), (np.int64(1), 8.23), (np.int64(14), 6.24), (np.int64(12), 6.16)] top(d_nk): [(np.int64(7), 9.14), (np.int64(5), -8.98), (np.int64(11), -8.06)]
~~~

## Turn 18 (forward passes used so far: 3)

```python
# Hypothesis: layer-23 attention at ':' can be reproduced per head (Pythia rotary_pct=0.25, interleaved qkv) and a few heads carry the NK-vs-CD8 signal.
import numpy as np, json
f2=np.load('fwd_2_original.npz'); f3=np.load('fwd_3_original.npz'); mask=f2['mask']; last=mask.sum(1)-1
fr=np.load('final_resid_all.npz'); y=fr['y']; d_nk=np.load('d_nk.npy'); dsup=np.load('dsup.npy')
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
def rope(x,pos,rot=16,base=10000):
    # x: T x 64 ; rotate first rot dims, neox style (halves)
    d=rot//2; inv=base**(-np.arange(0,rot,2)/rot); ang=pos[:,None]*inv[None]  # T x d
    c=np.cos(ang); s=np.sin(ang); x1=x[:,:d]; x2=x[:,d:rot]
    out=x.copy(); out[:,:d]=x1*c-x2*s; out[:,d:rot]=x2*c+x1*s; return out
def heads_at_last(l, rot=16):
    src=f2 if l%2==0 else f3; r=src[f'resid{l}']
    g=load_original(f'gpt_neox.layers.{l}.input_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.input_layernorm.bias')
    Wqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.weight'); bqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.bias')
    Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
    outs=np.zeros((16,48,1024),np.float32); pats=[]
    for i in range(48):
        n=last[i]+1; X=r[i,:n].astype(np.float32)
        h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
        qkv=(h@Wqkv.T+bqkv).reshape(n,16,3,64); pos=np.arange(n,dtype=np.float32)
        P=np.zeros((16,n),np.float32)
        for hh in range(16):
            q=rope(qkv[:,hh,0],pos,rot)[-1:]; k=rope(qkv[:,hh,1],pos,rot); v=qkv[:,hh,2]
            sc=(q@k.T)[0]/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum(); P[hh]=p
            outs[hh,i]=(p@v)@Wd[:,hh*64:(hh+1)*64].T
        pats.append(P)
    return outs,pats,bd
for l in [23]:
    for rot in [16,64]:
        outs,pats,bd=heads_at_last(l,rot)
        att=fr[f'r{l+1}']-fr[f'r{l}']-mlp(l,fr[f'r{l}'])
        rec=outs.sum(0)+bd; print('L',l,'rot',rot,'rel err',float(np.linalg.norm(rec-att)/np.linalg.norm(att)))
```

**Kernel output:**

~~~text
L 23 rot 16 rel err 0.9828645586967468
L 23 rot 64 rel err 0.995656430721283
~~~

## Turn 19 (forward passes used so far: 3)

```python
# Hypothesis: the reconstruction failure is a layout/convention issue; test layer 16 with alternative qkv layouts and rope styles.
import numpy as np
f2=np.load('fwd_2_original.npz'); f3=np.load('fwd_3_original.npz'); mask=f2['mask']; last=mask.sum(1)-1
fr=np.load('final_resid_all.npz'); y=fr['y']
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
def rope(x,pos,rot,style):
    d=rot//2; inv=10000.0**(-np.arange(0,rot,2)/rot); ang=pos[:,None]*inv[None]
    out=x.copy()
    if style=='half':
        c=np.cos(ang); s=np.sin(ang); x1=x[:,:d]; x2=x[:,d:rot]
        out[:,:d]=x1*c-x2*s; out[:,d:rot]=x2*c+x1*s
    else:
        c=np.cos(ang); s=np.sin(ang); x1=x[:,0:rot:2]; x2=x[:,1:rot:2]
        out[:,0:rot:2]=x1*c-x2*s; out[:,1:rot:2]=x2*c+x1*s
    return out
l=16; r=f2[f'resid{l}']
g=load_original(f'gpt_neox.layers.{l}.input_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.input_layernorm.bias')
Wqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.weight'); bqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.bias')
Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
att=fr[f'r{l+1}']-fr[f'r{l}']-mlp(l,fr[f'r{l}'])
print('att norm', np.linalg.norm(att,axis=1).mean(), 'resid norm', np.linalg.norm(fr['r16'],axis=1).mean())
for layout in ['h3d','3hd']:
    for rot,style in [(16,'half'),(16,'inter'),(64,'half'),(0,'half')]:
        rec=np.zeros((48,1024),np.float32)
        for i in range(6):
            n=last[i]+1; X=r[i,:n].astype(np.float32)
            h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
            qkv=h@Wqkv.T+bqkv
            qkv=qkv.reshape(n,16,3,64) if layout=='h3d' else qkv.reshape(n,3,16,64).transpose(0,2,1,3)
            pos=np.arange(n,dtype=np.float64)
            for hh in range(16):
                q=qkv[:,hh,0]; k=qkv[:,hh,1]; v=qkv[:,hh,2]
                if rot: q=rope(q,pos,rot,style); k=rope(k,pos,rot,style)
                sc=(q[-1]@k.T)/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum()
                rec[i]+=(p@v)@Wd[:,hh*64:(hh+1)*64].T
            rec[i]+=bd
        print(layout,rot,style,'rel err', float(np.linalg.norm(rec[:6]-att[:6])/np.linalg.norm(att[:6])))
```

**Kernel output:**

~~~text
att norm 12.301478 resid norm 21.169327
h3d 16 half rel err 0.0007669657352380455
h3d 16 inter rel err 0.3098126947879791
h3d 64 half rel err 1.1265499591827393
h3d 0 half rel err 0.19899530708789825
3hd 16 half rel err 5.4193525314331055
3hd 16 inter rel err 5.453737735748291
3hd 64 half rel err 5.509000778198242
3hd 0 half rel err 5.462133407592773
~~~

## Turn 20 (forward passes used so far: 3)

```python
# Hypothesis: resid24 from the tool is after the final layer norm (explains the norm jump); check r23+attn23+mlp23 vs r24 and vs LN_f of it.
import numpy as np
f2=np.load('fwd_2_original.npz'); f3=np.load('fwd_3_original.npz'); mask=f2['mask']; last=mask.sum(1)-1
fr=np.load('final_resid_all.npz'); y=fr['y']
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
def rope(x,pos,rot=16):
    d=rot//2; inv=10000.0**(-np.arange(0,rot,2)/rot); ang=pos[:,None]*inv[None]
    out=x.copy(); c=np.cos(ang); s=np.sin(ang); x1=x[:,:d]; x2=x[:,d:rot]
    out[:,:d]=x1*c-x2*s; out[:,d:rot]=x2*c+x1*s; return out
def heads_at_last(l):
    src=f2 if l%2==0 else f3; r=src[f'resid{l}']
    g=load_original(f'gpt_neox.layers.{l}.input_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.input_layernorm.bias')
    Wqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.weight'); bqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.bias')
    Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
    outs=np.zeros((16,48,1024),np.float32); pats=np.zeros((16,48,777),np.float32)
    for i in range(48):
        n=last[i]+1; X=r[i,:n].astype(np.float32)
        h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
        qkv=(h@Wqkv.T+bqkv).reshape(n,16,3,64); pos=np.arange(n,dtype=np.float64)
        for hh in range(16):
            q=rope(qkv[:,hh,0],pos); k=rope(qkv[:,hh,1],pos); v=qkv[:,hh,2]
            sc=(q[-1]@k.T)/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum(); pats[hh,i,:n]=p
            outs[hh,i]=(p@v)@Wd[:,hh*64:(hh+1)*64].T
    return outs,pats,bd
outs,pats,bd=heads_at_last(23)
pre=fr['r23']+outs.sum(0)+bd+mlp(23,fr['r23'])
gF=load_original('gpt_neox.final_layer_norm.weight'); bF=load_original('gpt_neox.final_layer_norm.bias')
ln=(pre-pre.mean(1,keepdims=True))/np.sqrt(pre.var(1,keepdims=True)+1e-5)*gF+bF
r24=fr['r24']
print('pre vs r24 rel', float(np.linalg.norm(pre-r24)/np.linalg.norm(r24)), ' LN(pre) vs r24 rel', float(np.linalg.norm(ln-r24)/np.linalg.norm(r24)))
np.savez('heads23.npz',outs=outs,pats=pats); np.save('pre24.npy',pre)
```

**Kernel output:**

~~~text
pre vs r24 rel 0.6367060542106628  LN(pre) vs r24 rel 0.00040217619971372187
~~~

## Turn 21 (forward passes used so far: 3)

```python
# Hypothesis: with the correct pre-LN final residual, a small set of late heads/MLPs carries the NK-vs-CD8 'natural' logit difference at ':'.
import numpy as np
f2=np.load('fwd_2_original.npz'); f3=np.load('fwd_3_original.npz'); mask=f2['mask']; last=mask.sum(1)-1
fr=np.load('final_resid_all.npz'); y=fr['y']; pre=np.load('pre24.npy')
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
sig=np.sqrt(pre.var(1))  # per cell
print('sigma final', sig.mean())
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
def rope(x,pos,rot=16):
    d=rot//2; inv=10000.0**(-np.arange(0,rot,2)/rot); ang=pos[:,None]*inv[None]
    out=x.copy(); c=np.cos(ang); s=np.sin(ang); x1=x[:,:d]; x2=x[:,d:rot]
    out[:,:d]=x1*c-x2*s; out[:,d:rot]=x2*c+x1*s; return out
def heads_at_last(l):
    src=f2 if l%2==0 else f3; r=src[f'resid{l}']
    g=load_original(f'gpt_neox.layers.{l}.input_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.input_layernorm.bias')
    Wqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.weight'); bqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.bias')
    Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
    outs=np.zeros((16,48,1024),np.float32); pats=np.zeros((16,48,777),np.float32)
    for i in range(48):
        n=last[i]+1; X=r[i,:n].astype(np.float32)
        h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
        qkv=(h@Wqkv.T+bqkv).reshape(n,16,3,64); pos=np.arange(n,dtype=np.float64)
        for hh in range(16):
            q=rope(qkv[:,hh,0],pos); k=rope(qkv[:,hh,1],pos); v=qkv[:,hh,2]
            sc=(q[-1]@k.T)/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum(); pats[hh,i,:n]=p
            outs[hh,i]=(p@v)@Wd[:,hh*64:(hh+1)*64].T
    return outs,pats,bd
def lg(v,d): return (v@d)/sig   # logit units
summary=[]
for l in range(12,24):
    outs,pats,bd=heads_at_last(l); m=mlp(l,fr[f'r{l}'])
    np.savez(f'heads{l}.npz',outs=outs,pats=pats)
    a=outs.sum(0)+bd
    def rep(v): 
        x=lg(v,d_nk); c=lg(v,d_cd); return 'nat-oth NK %+.2f CD8 %+.2f oth %+.2f | nat-CD NK %+.2f CD8 %+.2f'%(x[y==4].mean(),x[y==3].mean(),x[(y!=4)&(y!=3)].mean(),c[y==4].mean(),c[y==3].mean())
    print(f'L{l} attn: {rep(a)}\n     mlp : {rep(m)}')
    hd=np.array([lg(outs[h],d_nk)[y==4].mean()-lg(outs[h],d_nk)[y==3].mean() for h in range(16)])
    hc=np.array([lg(outs[h],d_cd)[y==4].mean()-lg(outs[h],d_cd)[y==3].mean() for h in range(16)])
    print('     heads NK-CD8 diff (nat-oth):',[(h,round(float(hd[h]),2)) for h in np.argsort(-np.abs(hd))[:4]],' (nat-CD):',[(h,round(float(hc[h]),2)) for h in np.argsort(-np.abs(hc))[:4]])
```

**Kernel output:**

~~~text
sigma final 1.2781496
L12 attn: nat-oth NK -0.44 CD8 -0.54 oth -0.46 | nat-CD NK -0.31 CD8 -0.40
     mlp : nat-oth NK +0.95 CD8 +0.91 oth +1.01 | nat-CD NK +0.45 CD8 +0.45
     heads NK-CD8 diff (nat-oth): [(np.int64(15), 0.03), (np.int64(11), 0.03), (np.int64(12), 0.02), (np.int64(9), 0.02)]  (nat-CD): [(np.int64(11), 0.03), (np.int64(12), 0.02), (np.int64(13), 0.02), (np.int64(15), 0.02)]
L13 attn: nat-oth NK -0.25 CD8 -0.45 oth -0.49 | nat-CD NK +0.13 CD8 -0.12
     mlp : nat-oth NK +1.20 CD8 +1.29 oth +1.22 | nat-CD NK +0.35 CD8 +0.38
     heads NK-CD8 diff (nat-oth): [(np.int64(5), 0.09), (np.int64(8), -0.07), (np.int64(13), 0.05), (np.int64(10), 0.05)]  (nat-CD): [(np.int64(5), 0.19), (np.int64(8), -0.18), (np.int64(13), 0.06), (np.int64(3), 0.05)]
L14 attn: nat-oth NK -0.66 CD8 -0.61 oth -0.41 | nat-CD NK -0.64 CD8 -0.65
     mlp : nat-oth NK +0.50 CD8 +0.53 oth +0.62 | nat-CD NK +0.41 CD8 +0.39
     heads NK-CD8 diff (nat-oth): [(np.int64(9), -0.05), (np.int64(13), -0.02), (np.int64(1), 0.02), (np.int64(5), 0.02)]  (nat-CD): [(np.int64(9), -0.1), (np.int64(1), 0.07), (np.int64(13), 0.05), (np.int64(11), -0.01)]
L15 attn: nat-oth NK -0.08 CD8 -0.03 oth -0.00 | nat-CD NK +0.20 CD8 +0.21
     mlp : nat-oth NK +1.16 CD8 +1.06 oth +1.10 | nat-CD NK +1.31 CD8 +1.22
     heads NK-CD8 diff (nat-oth): [(np.int64(3), -0.13), (np.int64(15), 0.05), (np.int64(2), 0.03), (np.int64(9), 0.03)]  (nat-CD): [(np.int64(3), -0.09), (np.int64(15), 0.08), (np.int64(9), 0.07), (np.int64(2), -0.03)]
L16 attn: nat-oth NK -1.10 CD8 -0.91 oth -0.98 | nat-CD NK -0.63 CD8 -1.44
     mlp : nat-oth NK +0.75 CD8 +0.63 oth +0.66 | nat-CD NK +0.48 CD8 +0.32
     heads NK-CD8 diff (nat-oth): [(np.int64(5), -0.09), (np.int64(7), -0.06), (np.int64(15), -0.05), (np.int64(3), -0.04)]  (nat-CD): [(np.int64(1), 0.49), (np.int64(15), 0.48), (np.int64(5), -0.15), (np.int64(7), -0.08)]
L17 attn: nat-oth NK -0.55 CD8 -0.70 oth -0.55 | nat-CD NK -0.62 CD8 -0.80
     mlp : nat-oth NK +1.66 CD8 +1.74 oth +0.47 | nat-CD NK +1.40 CD8 +1.44
     heads NK-CD8 diff (nat-oth): [(np.int64(2), 0.12), (np.int64(8), 0.03), (np.int64(13), 0.02), (np.int64(4), -0.02)]  (nat-CD): [(np.int64(6), 0.06), (np.int64(12), 0.03), (np.int64(4), 0.02), (np.int64(2), 0.02)]
L18 attn: nat-oth NK -0.54 CD8 -0.72 oth -1.15 | nat-CD NK -0.96 CD8 -1.48
     mlp : nat-oth NK +1.21 CD8 +0.54 oth +0.59 | nat-CD NK -0.79 CD8 -1.59
     heads NK-CD8 diff (nat-oth): [(np.int64(11), 0.12), (np.int64(13), 0.04), (np.int64(5), 0.01), (np.int64(6), 0.01)]  (nat-CD): [(np.int64(11), 0.47), (np.int64(6), 0.02), (np.int64(5), 0.02), (np.int64(13), 0.02)]
L19 attn: nat-oth NK -0.11 CD8 -0.06 oth +0.05 | nat-CD NK -0.32 CD8 -0.22
     mlp : nat-oth NK +1.25 CD8 +0.67 oth +0.10 | nat-CD NK -0.10 CD8 -1.15
     heads NK-CD8 diff (nat-oth): [(np.int64(5), -0.02), (np.int64(1), -0.02), (np.int64(13), -0.01), (np.int64(8), -0.0)]  (nat-CD): [(np.int64(13), -0.05), (np.int64(1), -0.04), (np.int64(15), -0.0), (np.int64(8), -0.0)]
L20 attn: nat-oth NK -0.02 CD8 -0.16 oth -0.03 | nat-CD NK -0.24 CD8 -0.39
     mlp : nat-oth NK +3.04 CD8 +3.03 oth +1.43 | nat-CD NK +3.86 CD8 +3.94
     heads NK-CD8 diff (nat-oth): [(np.int64(6), 0.13), (np.int64(13), 0.0), (np.int64(14), 0.0), (np.int64(5), -0.0)]  (nat-CD): [(np.int64(6), 0.13), (np.int64(13), 0.01), (np.int64(14), 0.0), (np.int64(5), -0.0)]
L21 attn: nat-oth NK +0.12 CD8 +0.15 oth +0.10 | nat-CD NK -0.17 CD8 -0.12
     mlp : nat-oth NK +2.14 CD8 +1.55 oth +0.63 | nat-CD NK +0.10 CD8 -0.08
     heads NK-CD8 diff (nat-oth): [(np.int64(12), -0.03), (np.int64(4), 0.0), (np.int64(5), 0.0), (np.int64(9), -0.0)]  (nat-CD): [(np.int64(12), -0.05), (np.int64(9), -0.0), (np.int64(4), -0.0), (np.int64(6), -0.0)]
L22 attn: nat-oth NK +0.27 CD8 +0.27 oth +0.27 | nat-CD NK -0.04 CD8 -0.04
     mlp : nat-oth NK -0.89 CD8 -0.61 oth -0.58 | nat-CD NK -0.17 CD8 +0.19
     heads NK-CD8 diff (nat-oth): [(np.int64(13), -0.0), (np.int64(3), 0.0), (np.int64(11), 0.0), (np.int64(6), -0.0)]  (nat-CD): [(np.int64(13), -0.0), (np.int64(3), -0.0), (np.int64(11), 0.0), (np.int64(5), 0.0)]
L23 attn: nat-oth NK -0.05 CD8 -0.09 oth -0.26 | nat-CD NK -0.52 CD8 -0.53
     mlp : nat-oth NK -2.41 CD8 -3.11 oth -3.25 | nat-CD NK -2.70 CD8 -3.70
     heads NK-CD8 diff (nat-oth): [(np.int64(13), 0.02), (np.int64(7), 0.01), (np.int64(12), 0.01), (np.int64(0), -0.0)]  (nat-CD): [(np.int64(12), 0.02), (np.int64(7), 0.02), (np.int64(13), -0.01), (np.int64(0), -0.01)]
~~~

## Turn 22 (forward passes used so far: 3)

```python
# Hypothesis: heads 16.1, 16.15, 18.11 attend from ':' to NK-marker gene tokens (GNLY/NKG7/KLRD1/...) in NK cells and to T-cell markers in CD8 cells.
import numpy as np, json, collections, sys
sys.path.insert(0,'.')
f2=np.load('fwd_2_original.npz'); ids=f2['ids']; mask=f2['mask']; last=mask.sum(1)-1
y=np.load('final_resid_all.npz')['y']
inv={v:k for k,v in json.load(open('tokenizer.json'))['model']['vocab'].items()}
def words_of(i):
    n=last[i]+1; toks=[inv[t] for t in ids[i,:n]]; word=''; ws=[]
    for t in toks:
        if t.startswith('Ġ') or t=='Ċ': word=t
        else: word+=t
        ws.append(word)
    return ws
WS=[words_of(i) for i in range(48)]
for l,h in [(16,1),(16,15),(18,11),(13,5),(20,6),(17,2)]:
    P=np.load(f'heads{l}.npz')['pats'][h]
    for grp,name in [(y==4,'NK'),(y==3,'CD8'),(y==2,'CD4'),(y==0,'B'),(y==5,'Mono')]:
        agg=collections.Counter()
        for i in np.where(grp)[0]:
            n=last[i]+1
            for pos in range(n): agg[WS[i][pos]]+=P[i,pos]/grp.sum()
        print(f'L{l}H{h} {name}: ', [(k.replace('Ġ',''),round(v,2)) for k,v in agg.most_common(8)])
    print()
```

**Kernel output:**

~~~text
L16H1 NK:  [('NKG', np.float64(0.24)), ('CCL5', np.float64(0.07)), ('GNLY', np.float64(0.06)), ('XCL', np.float64(0.06)), ('KLR', np.float64(0.06)), ('CXCR', np.float64(0.05)), ('FCGR', np.float64(0.04)), ('SRGN', np.float64(0.04))]
L16H1 CD8:  [('CD8', np.float64(0.34)), ('CXCR', np.float64(0.09)), ('CCL5', np.float64(0.08)), ('NKG', np.float64(0.06)), ('CCL', np.float64(0.05)), ('B2M', np.float64(0.03)), ('KLR', np.float64(0.03)), ('SRGN', np.float64(0.03))]
L16H1 CD4:  [('CXCR', np.float64(0.31)), ('B2M', np.float64(0.1)), ('TNFA', np.float64(0.09)), ('SRGN', np.float64(0.04)), ('JUN', np.float64(0.04)), ('HSP', np.float64(0.03)), ('RPL', np.float64(0.03)), ('CD69', np.float64(0.03))]
L16H1 B:  [('CXCR', np.float64(0.15)), ('CD74', np.float64(0.09)), ('JUN', np.float64(0.08)), ('B2M', np.float64(0.04)), ('RPL', np.float64(0.04)), ('HLA-DQ', np.float64(0.04)), ('DUSP', np.float64(0.02)), ('RNASET', np.float64(0.02))]
L16H1 Mono:  [('SRGN', np.float64(0.15)), ('FCGR', np.float64(0.08)), ('FTL', np.float64(0.07)), ('MRC', np.float64(0.04)), ('LYZ', np.float64(0.03)), ('B2M', np.float64(0.03)), ('SLCO', np.float64(0.03)), ('CTSS', np.float64(0.02))]

L16H15 NK:  [('KLR', np.float64(0.12)), ('CCL5', np.float64(0.11)), ('GNLY', np.float64(0.09)), ('XCL', np.float64(0.08)), ('NKG', np.float64(0.07)), ('SPON', np.float64(0.04)), ('BTG', np.float64(0.04)), ('GZ', np.float64(0.04))]
L16H15 CD8:  [('CCL5', np.float64(0.16)), ('CD8', np.float64(0.08)), ('TRAV', np.float64(0.05)), ('BTG', np.float64(0.05)), ('KLR', np.float64(0.05)), ('IL7', np.float64(0.05)), ('IL32', np.float64(0.03)), ('GZ', np.float64(0.03))]
L16H15 CD4:  [('IL7', np.float64(0.18)), ('HLA', np.float64(0.09)), ('BTG', np.float64(0.06)), ('IL2', np.float64(0.06)), ('TRBV', np.float64(0.05)), ('B2M', np.float64(0.05)), ('SRGN', np.float64(0.05)), ('CXCR', np.float64(0.04))]
L16H15 B:  [('IGH', np.float64(0.19)), ('IG', np.float64(0.17)), ('CD79', np.float64(0.11)), ('CD74', np.float64(0.11)), ('CD37', np.float64(0.06)), ('MS4A', np.float64(0.05)), ('IGL', np.float64(0.03)), ('BTG', np.float64(0.02))]
L16H15 Mono:  [('LYZ', np.float64(0.15)), ('FCN', np.float64(0.07)), ('THBS', np.float64(0.05)), ('S100', np.float64(0.05)), ('EREG', np.float64(0.04)), ('AIF', np.float64(0.04)), ('RNASE', np.float64(0.04)), ('CTSS', np.float64(0.04))]

L18H11 NK:  [('GNLY', np.float64(0.09)), ('CCL5', np.float64(0.06)), ('IL32', np.float64(0.03)), ('TYROBP', np.float64(0.03)), ('SRGN', np.float64(0.02)), ('CTSW', np.float64(0.02)), ('CD7', np.float64(0.02)), ('ZFP36', np.float64(0.02))]
L18H11 CD8:  [('IL32', np.float64(0.05)), ('GNLY', np.float64(0.04)), ('CCL5', np.float64(0.04)), ('ZFP36', np.float64(0.03)), ('SRGN', np.float64(0.03)), ('SARAF', np.float64(0.02)), ('CCL3', np.float64(0.02)), ('PTPRC', np.float64(0.02))]
L18H11 CD4:  [('SRGN', np.float64(0.05)), ('LTB', np.float64(0.03)), ('SARAF', np.float64(0.03)), ('IL32', np.float64(0.03)), ('PTPRC', np.float64(0.02)), ('LEF', np.float64(0.02)), ('CD69', np.float64(0.02)), ('VIM', np.float64(0.02))]
L18H11 B:  [('IG', np.float64(0.06)), ('Ċ', np.float64(0.05)), ('ZFP36', np.float64(0.04)), ('IGH', np.float64(0.04)), ('HLA', np.float64(0.04)), ('LTB', np.float64(0.03)), ('The', np.float64(0.03)), ('CD74', np.float64(0.02))]
L18H11 Mono:  [('TYROBP', np.float64(0.07)), ('LYZ', np.float64(0.05)), ('CD74', np.float64(0.04)), ('CTSS', np.float64(0.03)), ('CYBB', np.float64(0.02)), ('SRGN', np.float64(0.02)), ('TYMP', np.float64(0.02)), ('VCAN', np.float64(0.02))]

L13H5 NK:  [('IFIT', np.float64(0.09)), ('RPL', np.float64(0.07)), ('NKG', np.float64(0.04)), ('CD7', np.float64(0.03)), ('MT', np.float64(0.03)), ('COT', np.float64(0.02)), ('CCL5', np.float64(0.02)), ('HLA', np.float64(0.02))]
L13H5 CD8:  [('RPL', np.float64(0.06)), ('CD8', np.float64(0.05)), ('IL32', np.float64(0.04)), ('NKG', np.float64(0.04)), ('MT', np.float64(0.04)), ('CCL5', np.float64(0.03)), ('B2M', np.float64(0.02)), ('CD3', np.float64(0.02))]
L13H5 CD4:  [('RPL', np.float64(0.13)), ('MT', np.float64(0.05)), ('Ċ', np.float64(0.03)), ('B2M', np.float64(0.03)), ('RPS', np.float64(0.03)), ('IFIT', np.float64(0.02)), ('HLA', np.float64(0.02)), ('The', np.float64(0.02))]
L13H5 B:  [('RPL', np.float64(0.1)), ('CD74', np.float64(0.1)), ('MT', np.float64(0.03)), ('HLA-DR', np.float64(0.03)), ('IG', np.float64(0.03)), ('HLA-DP', np.float64(0.02)), ('CD37', np.float64(0.02)), ('Ċ', np.float64(0.02))]
L13H5 Mono:  [('COT', np.float64(0.12)), ('RPL', np.float64(0.08)), ('MT', np.float64(0.07)), ('FTL', np.float64(0.03)), ('THBS', np.float64(0.02)), ('Ċ', np.float64(0.02)), ('CD74', np.float64(0.01)), ('MT-ND', np.float64(0.01))]

L20H6 NK:  [('Ċ', np.float64(0.3)), ('The', np.float64(0.17)), ('is', np.float64(0.03)), ('ĊThe', np.float64(0.02)), ('genes', np.float64(0.01)), ('these', np.float64(0.01)), ('is:', np.float64(0.01)), ('type', np.float64(0.01))]
L20H6 CD8:  [('Ċ', np.float64(0.13)), ('The', np.float64(0.08)), ('is', np.float64(0.04)), ('ĊThe', np.float64(0.03)), ('these', np.float64(0.03)), ('genes', np.float64(0.02)), ('is:', np.float64(0.01)), ('cell', np.float64(0.01))]
L20H6 CD4:  [('Ċ', np.float64(0.09)), ('The', np.float64(0.06)), ('ĊThe', np.float64(0.06)), ('these', np.float64(0.04)), ('is', np.float64(0.03)), ('is:', np.float64(0.02)), ('genes', np.float64(0.02)), ('type', np.float64(0.02))]
L20H6 B:  [('Ċ', np.float64(0.13)), ('The', np.float64(0.08)), ('ĊThe', np.float64(0.08)), ('is', np.float64(0.03)), ('these', np.float64(0.02)), ('type', np.float64(0.01)), ('corresponding', np.float64(0.01)), ('genes', np.float64(0.01))]
L20H6 Mono:  [('ĊThe', np.float64(0.16)), ('Ċ', np.float64(0.14)), ('is', np.float64(0.1)), ('The', np.float64(0.08)), ('these', np.float64(0.07)), ('genes', np.float64(0.04)), ('type', np.float64(0.02)), ('cell', np.float64(0.02))]

L17H2 NK:  [('DNAJB', np.float64(0.16)), ('RPL', np.float64(0.07)), ('TSC', np.float64(0.05)), ('Ċ', np.float64(0.04)), ('IFIT', np.float64(0.03)), ('KLR', np.float64(0.03)), ('The', np.float64(0.03)), ('FABP', np.float64(0.02))]
L17H2 CD8:  [('RPL', np.float64(0.06)), ('DNAJB', np.float64(0.05)), ('IL7', np.float64(0.05)), ('Ċ', np.float64(0.05)), ('CD8', np.float64(0.04)), ('The', np.float64(0.03)), ('TSC', np.float64(0.03)), ('TRBV', np.float64(0.03))]
L17H2 CD4:  [('RPL', np.float64(0.12)), ('DNAJB', np.float64(0.09)), ('Ċ', np.float64(0.09)), ('The', np.float64(0.06)), ('TSC', np.float64(0.05)), ('IL7', np.float64(0.05)), ('SRS', np.float64(0.03)), ('SOCS', np.float64(0.03))]
L17H2 B:  [('IGH', np.float64(0.52)), ('RPL', np.float64(0.09)), ('Ċ', np.float64(0.04)), ('The', np.float64(0.03)), ('TSC', np.float64(0.02)), ('MYH', np.float64(0.02)), ('ELF', np.float64(0.01)), ('IG', np.float64(0.01))]
L17H2 Mono:  [('S100', np.float64(0.15)), ('RPL', np.float64(0.07)), ('RNASE', np.float64(0.04)), ('Ċ', np.float64(0.04)), ('THBS', np.float64(0.03)), ('AIF', np.float64(0.03)), ('The', np.float64(0.03)), ('LYZ', np.float64(0.02))]
~~~

## Turn 23 (forward passes used so far: 3)

```python
# Hypothesis: layers 16-23 contain NK-selective MLP neurons (high on NK, low on CD8T/CD4T/others) whose output vectors push ' natural'.
import numpy as np
fr=np.load('final_resid_all.npz'); y=fr['y']; pre=np.load('pre24.npy'); sig=np.sqrt(pre.var(1))
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
cands=[]
for l in range(14,24):
    X=fr[f'r{l}']
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    a=gelu(h@Wi.T+bi)
    aNK=a[y==4].mean(0); aCD8=a[y==3].mean(0); aO=a[y!=4].mean(0); aMax=np.stack([a[y==k].mean(0) for k in range(8) if k!=4]).max(0)
    sel=(aNK-aMax)/ (a.std(0)+1e-3)   # selectivity vs the most active other class
    wnk=Wo.T@d_nk/sig.mean(); wcd=Wo.T@d_cd/sig.mean()
    score=(aNK-aMax)*wnk
    top=np.argsort(-sel)[:10]
    print(f'L{l} NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):')
    print('   ',[(int(j),round(float(sel[j]),1),round(float(aNK[j]),2),round(float(aCD8[j]),2),round(float(aMax[j]),2),round(float(wnk[j]),2),round(float(wcd[j]),2)) for j in top])
    for j in top: cands.append((l,int(j),float(sel[j]),float(aNK[j]),float(aMax[j]),float(wnk[j]),float(wcd[j])))
import json; json.dump(cands,open('cands.json','w'))
```

**Kernel output:**

~~~text
L14 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(2884, 1.5, 0.14, -0.01, 0.01, 0.07, 0.02), (3553, 1.4, -0.12, -0.15, -0.15, -0.01, -0.01), (3111, 1.4, -0.15, -0.16, -0.16, 0.04, -0.0), (431, 1.4, 0.01, -0.08, -0.05, 0.08, 0.05), (1559, 1.2, -0.16, -0.16, -0.16, 0.02, -0.01), (3898, 1.2, -0.13, -0.14, -0.14, 0.08, 0.07), (1484, 1.2, -0.09, -0.14, -0.12, -0.09, -0.12), (3367, 1.1, -0.03, -0.06, -0.06, -0.03, -0.06), (686, 1.0, -0.12, -0.13, -0.13, -0.03, -0.01), (3725, 1.0, 0.02, -0.04, -0.03, 0.01, 0.0)]
L15 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(3347, 1.4, -0.01, -0.09, -0.07, 0.02, 0.06), (3378, 1.3, 0.15, -0.02, 0.04, -0.01, 0.01), (2923, 1.3, -0.09, -0.13, -0.13, 0.05, 0.02), (2933, 1.3, -0.16, -0.17, -0.17, -0.04, -0.08), (1559, 1.3, 0.19, 0.07, 0.07, -0.03, -0.06), (2772, 1.3, -0.06, -0.1, -0.1, 0.0, -0.01), (1410, 1.3, -0.05, -0.11, -0.11, 0.05, -0.03), (1059, 1.3, -0.12, -0.15, -0.15, -0.07, -0.06), (1466, 1.2, 0.02, -0.06, -0.04, 0.01, 0.01), (463, 1.2, -0.15, -0.16, -0.16, 0.02, 0.04)]
L16 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(3906, 1.4, -0.06, -0.12, -0.12, -0.01, 0.0), (1954, 1.4, 0.65, 0.45, 0.45, 0.03, 0.05), (2334, 1.3, 0.18, 0.06, 0.06, -0.01, -0.01), (1355, 1.2, -0.12, -0.15, -0.15, -0.05, -0.05), (3118, 1.1, -0.02, -0.07, -0.07, 0.02, 0.08), (3671, 1.0, -0.13, -0.16, -0.15, 0.01, 0.0), (1012, 1.0, 0.12, 0.04, 0.04, -0.02, -0.01), (1607, 1.0, -0.15, -0.16, -0.16, 0.02, -0.0), (3116, 1.0, -0.13, -0.15, -0.15, -0.01, -0.04), (2779, 1.0, -0.1, -0.12, -0.12, 0.04, 0.14)]
L17 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(511, 2.3, 0.07, -0.13, -0.13, 0.05, 0.09), (3612, 2.1, 0.39, -0.15, -0.08, -0.01, -0.04), (4030, 2.1, 0.14, -0.09, -0.09, 0.07, 0.05), (3981, 2.1, -0.08, -0.16, -0.15, -0.07, -0.05), (580, 2.1, 0.01, -0.13, -0.13, 0.08, 0.08), (3876, 2.0, -0.02, -0.13, -0.13, 0.13, 0.09), (2041, 2.0, 0.04, -0.11, -0.11, -0.0, -0.02), (3028, 1.8, -0.09, -0.14, -0.14, -0.06, 0.05), (3023, 1.8, 0.1, -0.05, -0.05, 0.04, -0.03), (1177, 1.7, -0.07, -0.14, -0.14, -0.11, -0.08)]
L18 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(3930, 2.3, 0.47, -0.01, -0.01, -0.09, -0.14), (471, 2.2, 0.51, -0.02, -0.02, 0.01, -0.0), (2459, 2.1, 0.14, -0.13, -0.12, -0.08, -0.11), (903, 2.0, -0.09, -0.15, -0.14, 0.04, 0.04), (1590, 1.9, 0.44, -0.0, 0.02, -0.0, -0.01), (3891, 1.9, -0.11, -0.16, -0.16, 0.04, 0.03), (1952, 1.8, 0.29, -0.07, -0.07, 0.03, 0.07), (362, 1.8, 0.7, 0.19, 0.19, 0.01, 0.0), (1742, 1.8, 0.19, -0.1, -0.05, -0.06, -0.0), (4092, 1.8, 0.7, 0.19, 0.19, -0.01, 0.04)]
L19 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(2266, 2.2, 0.22, -0.08, -0.08, 0.02, -0.03), (1591, 2.0, 0.17, -0.13, -0.07, 0.0, 0.01), (3070, 2.0, 0.76, 0.11, 0.12, 0.05, 0.05), (377, 1.9, 0.19, -0.06, -0.05, -0.03, -0.05), (1237, 1.9, 0.6, 0.17, 0.17, -0.0, 0.04), (2379, 1.9, 0.12, -0.1, -0.1, -0.02, -0.0), (2572, 1.8, 0.49, 0.08, 0.11, 0.01, -0.08), (4090, 1.8, 0.04, -0.1, -0.1, 0.06, 0.02), (763, 1.7, 0.17, -0.08, -0.08, -0.01, 0.07), (697, 1.7, 0.33, -0.0, -0.0, 0.04, 0.09)]
L20 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(747, 2.2, 0.14, -0.13, -0.12, 0.05, 0.02), (3504, 2.1, 0.1, -0.16, -0.09, -0.02, 0.03), (3295, 2.0, 0.59, 0.06, 0.07, 0.09, 0.14), (1785, 2.0, 0.33, -0.02, -0.02, -0.08, 0.02), (3642, 2.0, 0.6, 0.01, 0.03, -0.0, 0.01), (3385, 2.0, -0.08, -0.14, -0.14, 0.07, 0.04), (2732, 1.8, -0.02, -0.13, -0.13, -0.11, -0.12), (1090, 1.7, 0.48, -0.01, 0.05, -0.02, -0.06), (2147, 1.7, 0.5, 0.08, 0.12, -0.02, -0.08), (3860, 1.7, 0.05, -0.09, -0.08, 0.02, -0.04)]
L21 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(1793, 2.1, -0.03, -0.16, -0.14, 0.02, -0.04), (780, 2.0, 0.04, -0.15, -0.12, -0.04, -0.06), (3143, 2.0, -0.04, -0.13, -0.13, 0.08, 0.13), (1316, 2.0, 0.49, 0.05, 0.05, -0.0, -0.05), (289, 2.0, 0.67, 0.08, 0.09, 0.08, 0.1), (2496, 1.9, 0.38, 0.01, 0.01, -0.01, -0.05), (1166, 1.8, 0.17, -0.15, -0.05, 0.04, 0.02), (236, 1.8, 0.06, -0.11, -0.11, 0.03, -0.01), (2426, 1.8, 0.31, -0.03, -0.03, 0.05, 0.04), (942, 1.8, 0.07, -0.16, -0.11, 0.07, -0.01)]
L22 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(2220, 2.0, 0.65, 0.11, 0.11, -0.02, -0.06), (3031, 1.9, 0.51, -0.05, 0.04, 0.01, -0.02), (372, 1.8, 0.3, -0.04, -0.04, -0.04, -0.02), (1531, 1.8, 0.23, -0.05, -0.04, 0.05, 0.02), (2065, 1.7, 0.94, 0.2, 0.37, -0.1, -0.1), (3554, 1.7, -0.03, -0.14, -0.12, 0.09, 0.1), (948, 1.7, 0.22, -0.12, -0.02, 0.02, -0.04), (2404, 1.6, 0.43, 0.1, 0.1, 0.0, -0.01), (1118, 1.6, 0.38, 0.04, 0.04, -0.07, -0.06), (4042, 1.6, -0.07, -0.14, -0.13, -0.12, -0.16)]
L23 NK-selective neurons (j, sel, actNK, actCD8, maxOther, w_nat-oth, w_nat-CD):
    [(1407, 2.1, 0.37, -0.03, -0.03, -0.0, 0.01), (2063, 2.0, 0.58, 0.04, 0.04, 0.11, 0.17), (1446, 1.9, 0.65, 0.1, 0.1, 0.07, 0.11), (1360, 1.8, 0.13, -0.09, -0.09, -0.04, -0.12), (448, 1.8, 0.26, -0.03, -0.03, 0.01, 0.03), (495, 1.8, 0.01, -0.14, -0.11, 0.01, 0.02), (649, 1.8, 0.15, -0.13, -0.08, 0.03, 0.12), (3709, 1.7, 0.26, -0.02, -0.02, 0.0, 0.04), (4038, 1.6, 0.89, 0.31, 0.34, -0.01, -0.01), (2911, 1.6, 0.64, 0.18, 0.18, 0.12, 0.16)]
~~~

## Turn 24 (forward passes used so far: 3)

```python
# Hypothesis: a larger stratified sample at ':' (24 NK, 24 CD8T, 12 CD4T, 6 x others) gives a reliable NK-vs-rest direction in layers 16-22.
import json, numpy as np
rows=[json.loads(l) for l in open('practice_cells.jsonl')]; prompts=json.load(open('prompts_all.json'))
M=np.array(json.load(open('cls_1_original.json'))); y=np.load('y.npy'); p=M.argmax(1)
rng=np.random.default_rng(1); sel=[]
for k,nk in zip(range(8),[6,6,12,24,24,6,6,6]):
    idx=[i for i in range(0,2000,2) if y[i]==k and p[i]==k]; sel+=[int(i) for i in rng.choice(idx,nk,replace=False)]
json.dump(sel,open('fwd4_sel.json','w')); json.dump([prompts[i] for i in sel],open('fwd4_texts.json','w')); print(len(sel))
```

**Kernel output:**

~~~text
90
~~~

## Turn 25 (forward passes used so far: 3)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd4_texts.json", "layers": [16,18,19,20,21,22,23], "mlp": []}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 90 cells or texts. Returned: `Forward pass 4 of 20 done. {"original": {"shapes": {"ids": [90, 769], "mask": [90, 769], "resid16": [90, 769, 1024], "resid18": [90, 769, 1024], "resid19": [90, 769, 1024], "resid20": [90, 769, 1024], "resid21": [90, 769, 1024], "resid22": [90, 769, 1024], "resid23": [90, 769, 1024]}, "mean_logprob": -1.482989699565119, "s": 12.0}}`

## Turn 26 (forward passes used so far: 4)

```python
# Hypothesis: at ':' in layers 18-22, a single direction u (NK minus others, whitened) separates NK from every other type; measure LOO separability and its projection at non-final tokens.
import numpy as np, json
f=np.load('fwd_4_original.npz'); mask=f['mask']; last=mask.sum(1)-1
sel=json.load(open('fwd4_sel.json')); y=np.load('y.npy')[sel]
out={}
for l in [16,18,19,20,21,22,23]:
    r=f[f'resid{l}']; X=np.stack([r[i,last[i]] for i in range(90)]).astype(np.float32); out[f'r{l}']=X
    # also gene-token residual sample: positions 60..last-15 every 10th
    G=np.stack([r[i,60:last[i]-15:12] for i in range(90)])[:, :40].astype(np.float32); out[f'g{l}']=G
np.savez('final4.npz', y=y, **out)
for l in [16,18,19,20,21,22,23]:
    X=out[f'r{l}']; nk=y==4
    # simple mean diff direction and whitened (shrinkage) LDA direction
    d=X[nk].mean(0)-X[~nk].mean(0)
    Xc=np.concatenate([X[y==k]-X[y==k].mean(0) for k in range(8)]); C=Xc.T@Xc/len(Xc); C+=0.5*np.trace(C)/1024*np.eye(1024)
    w=np.linalg.solve(C,d); 
    for name,u in [('meandiff',d/np.linalg.norm(d)),('lda',w/np.linalg.norm(w))]:
        pr=X@u; m_nk=pr[nk].mean(); m_o=pr[~nk]; 
        # LOO-free check: per-class means
        cls=[round(float(pr[y==k].mean()),1) for k in range(8)]; sd=round(float(np.mean([pr[y==k].std() for k in range(8)])),1)
        gp=(out[f'g{l}']@u); 
        print(f'L{l} {name}: class means {cls} within-sd {sd} | gene-token proj mean/sd NK {gp[nk].mean():.1f}/{gp[nk].std():.1f} other {gp[~nk].mean():.1f}/{gp[~nk].std():.1f}')
```

**Kernel output:**

~~~text
Traceback (most recent call last):
  File "<string>", line 25, in <module>
  File "<env>/lib/python3.12/site-packages/numpy/_core/shape_base.py", line 458, in stack
    raise ValueError('all input arrays must have the same shape')
ValueError: all input arrays must have the same shape
~~~

## Turn 27 (forward passes used so far: 4)

```python
# Hypothesis: (same as before) fix the gene-token sampling to a fixed count of positions.
import numpy as np, json
f=np.load('fwd_4_original.npz'); mask=f['mask']; last=mask.sum(1)-1
sel=json.load(open('fwd4_sel.json')); y=np.load('y.npy')[sel]
out={}
for l in [16,18,19,20,21,22,23]:
    r=f[f'resid{l}']; X=np.stack([r[i,last[i]] for i in range(90)]).astype(np.float32); out[f'r{l}']=X
    G=np.stack([r[i,60:540:12] for i in range(90)]).astype(np.float32); out[f'g{l}']=G
np.savez('final4.npz', y=y, **out)
for l in [16,18,19,20,21,22,23]:
    X=out[f'r{l}']; nk=y==4
    d=X[nk].mean(0)-X[~nk].mean(0)
    Xc=np.concatenate([X[y==k]-X[y==k].mean(0) for k in range(8)]); C=Xc.T@Xc/len(Xc); C+=0.5*np.trace(C)/1024*np.eye(1024)
    w=np.linalg.solve(C,d)
    for name,u in [('meandiff',d/np.linalg.norm(d)),('lda',w/np.linalg.norm(w))]:
        pr=X@u
        cls=[round(float(pr[y==k].mean()),1) for k in range(8)]; sd=round(float(np.mean([pr[y==k].std() for k in range(8)])),1)
        gp=(out[f'g{l}']@u)
        print(f'L{l} {name}: class means {cls} within-sd {sd} | gene-token proj NK {gp[nk].mean():.1f}/{gp[nk].std():.1f} other {gp[~nk].mean():.1f}/{gp[~nk].std():.1f}')
```

**Kernel output:**

~~~text
L16 meandiff: class means [-1.3, -0.4, -0.0, 1.6, 3.9, -0.6, -0.9, -0.9] within-sd 0.5 | gene-token proj NK 2.3/1.7 other 0.4/1.2
L16 lda: class means [-1.4, -0.9, 0.6, 1.1, 1.7, -0.9, -1.2, -1.4] within-sd 0.0 | gene-token proj NK 0.9/0.8 other 0.0/0.9
L18 meandiff: class means [-7.0, -5.1, -2.2, 3.1, 9.0, -3.8, -4.8, -4.7] within-sd 1.0 | gene-token proj NK 4.6/3.8 other -0.1/2.4
L18 lda: class means [-4.5, -5.0, 2.2, 3.4, 4.0, -2.6, -5.0, -4.0] within-sd 0.1 | gene-token proj NK 2.7/1.4 other 0.6/2.0
L19 meandiff: class means [-7.6, -6.3, -1.5, 5.2, 12.7, -3.5, -4.7, -4.4] within-sd 1.3 | gene-token proj NK 5.2/3.9 other 0.5/2.7
L19 lda: class means [-4.9, -5.6, 3.7, 5.2, 6.0, -2.6, -5.3, -4.2] within-sd 0.1 | gene-token proj NK 3.0/2.0 other 0.8/2.2
L20 meandiff: class means [-6.0, -5.4, 0.6, 7.9, 16.3, -1.5, -3.4, -2.5] within-sd 1.5 | gene-token proj NK 4.9/4.1 other 0.6/2.6
L20 lda: class means [-5.5, -6.5, 4.4, 6.1, 7.3, -2.5, -5.8, -4.2] within-sd 0.1 | gene-token proj NK 3.0/2.2 other 1.1/2.2
L21 meandiff: class means [-6.7, -5.4, -0.5, 8.1, 17.7, -1.4, -2.6, -1.8] within-sd 1.6 | gene-token proj NK 2.9/4.0 other -1.1/2.5
L21 lda: class means [-7.0, -7.8, 5.0, 6.9, 8.3, -3.0, -6.5, -4.8] within-sd 0.1 | gene-token proj NK 3.4/2.6 other 1.3/2.4
L22 meandiff: class means [-6.8, -5.1, 0.4, 9.2, 19.8, -0.3, -2.6, -1.3] within-sd 1.7 | gene-token proj NK 4.0/4.5 other 0.2/2.7
L22 lda: class means [-8.3, -8.1, 5.7, 7.8, 9.2, -3.2, -7.3, -5.1] within-sd 0.1 | gene-token proj NK 2.7/2.8 other 0.8/2.6
L23 meandiff: class means [-7.9, -5.4, -0.9, 8.3, 20.0, -0.6, -3.1, -2.0] within-sd 1.9 | gene-token proj NK 4.8/5.4 other 1.2/3.2
L23 lda: class means [-6.9, -6.4, 7.0, 8.9, 10.8, -2.3, -6.7, -4.1] within-sd 0.1 | gene-token proj NK 3.4/3.4 other 1.7/2.9
~~~

## Turn 28 (forward passes used so far: 4)

```python
# Hypothesis: the NK-vs-CD8 contrast direction at ':' is stable across layers 18-23 (high cosine) and aligned with the ' natural' readout.
import numpy as np
f=np.load('final4.npz'); y=f['y']
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
U={}
for l in [16,18,19,20,21,22,23]:
    X=f[f'r{l}']; u=X[y==4].mean(0)-X[y==3].mean(0); U[l]=u/np.linalg.norm(u)
    pr=X@U[l]; cls=[round(float(pr[y==k].mean()),1) for k in range(8)]
    within=np.mean([pr[y==k].std() for k in range(8)])
    print(f'L{l} |u| {np.linalg.norm(u):.1f} class means on û {cls} within-sd {within:.1f}  cos(d_nk) {U[l]@d_nk/np.linalg.norm(d_nk):+.2f} cos(d_cd) {U[l]@d_cd/np.linalg.norm(d_cd):+.2f}')
ls=list(U); print('cos between layers'); 
for a in ls: print(a, [round(float(U[a]@U[b]),2) for b in ls])
np.savez('U_nk_cd8.npz', **{f'u{l}':U[l] for l in U})
for l in [16,20,23]:
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); print(l,'LN2 g min/abs-min/max', g.min(), np.abs(g).min(), g.max())
```

**Kernel output:**

~~~text
L16 |u| 3.6 class means on û [-1.8, -0.3, -4.3, -3.8, -0.2, -1.3, -0.3, -0.5] within-sd 0.6  cos(d_nk) +0.04 cos(d_cd) +0.04
L18 |u| 8.8 class means on û [-2.6, -0.2, -6.8, -4.5, 4.3, 0.1, 2.9, 0.9] within-sd 1.2  cos(d_nk) +0.01 cos(d_cd) +0.07
L19 |u| 11.3 class means on û [-4.0, -1.8, -9.0, -6.3, 5.0, 0.2, 3.9, 1.5] within-sd 1.5  cos(d_nk) +0.04 cos(d_cd) +0.09
L20 |u| 12.7 class means on û [-2.7, -1.2, -9.2, -6.3, 6.4, 1.2, 5.2, 2.8] within-sd 1.6  cos(d_nk) +0.06 cos(d_cd) +0.11
L21 |u| 14.5 class means on û [-3.4, -1.3, -11.1, -7.4, 7.1, 1.8, 7.4, 4.4] within-sd 1.8  cos(d_nk) +0.06 cos(d_cd) +0.11
L22 |u| 15.8 class means on û [-2.6, -0.2, -10.4, -6.7, 9.1, 3.7, 8.6, 5.8] within-sd 2.0  cos(d_nk) +0.08 cos(d_cd) +0.10
L23 |u| 17.3 class means on û [-3.2, -1.2, -12.9, -9.2, 8.1, 3.2, 7.4, 5.0] within-sd 2.1  cos(d_nk) +0.06 cos(d_cd) +0.09
cos between layers
16 [1.0, 0.44, 0.32, 0.27, 0.22, 0.2, 0.15]
18 [0.44, 1.0, 0.77, 0.64, 0.51, 0.43, 0.38]
19 [0.32, 0.77, 1.0, 0.83, 0.66, 0.58, 0.5]
20 [0.27, 0.64, 0.83, 1.0, 0.82, 0.71, 0.62]
21 [0.22, 0.51, 0.66, 0.82, 1.0, 0.85, 0.75]
22 [0.2, 0.43, 0.58, 0.71, 0.85, 1.0, 0.88]
23 [0.15, 0.38, 0.5, 0.62, 0.75, 0.88, 1.0]
16 LN2 g min/abs-min/max 0.5885041 0.5885041 1.1552155
20 LN2 g min/abs-min/max 0.7082072 0.7082072 1.2927196
23 LN2 g min/abs-min/max 0.9289012 0.9289012 1.4375533
~~~

## Turn 29 (forward passes used so far: 4)

```python
# Hypothesis: NK-selective MLP neurons (fire on NK, not on any other type) in layers 18-23 number in the dozens and collectively carry a few logits of direct ' natural' evidence.
import numpy as np, json
f=np.load('final4.npz'); y=f['y']
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
sig=1.28
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
allsel={}
for l in [16,18,19,20,21,22,23]:
    X=f[f'r{l}']
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    a=gelu(h@Wi.T+bi); np.save(f'acts4_{l}.npy',a.astype(np.float32))
    cm=np.stack([a[y==k].mean(0) for k in range(8)]); sd=np.sqrt(np.mean([a[y==k].var(0) for k in range(8)],0))+0.02
    other=np.delete(cm,4,0).max(0); selv=(cm[4]-other)/sd
    wcd=Wo.T@d_cd/sig; wnk=Wo.T@d_nk/sig
    for thr in [2,3,4]:
        js=np.where(selv>thr)[0]
        eff_nk=((a[y==4][:,js]-a[y==3][:,js])*wcd[js]).sum(1).mean() if len(js) else 0
        # NK-cells' total direct contribution via these neurons minus the CD8 cells'
        print(f'L{l} thr{thr}: n={len(js)}  NK-minus-CD8 direct nat-CD effect {eff_nk:+.2f}  (nat-oth {((a[y==4][:,js]-a[y==3][:,js])*wnk[js]).sum(1).mean():+.2f})  mean act NK {cm[4][js].mean() if len(js) else 0:.2f}')
    allsel[l]=selv
    js=np.where(selv>3)[0]; print('   top:',[(int(j),round(float(selv[j]),1),round(float(cm[4][j]),2),round(float(other[j]),2),round(float(wcd[j]),2)) for j in js[np.argsort(-selv[js])][:8]])
np.savez('selv4.npz', **{f's{l}':allsel[l] for l in allsel})
```

**Kernel output:**

~~~text
L16 thr2: n=1  NK-minus-CD8 direct nat-CD effect +0.01  (nat-oth +0.00)  mean act NK 0.12
L16 thr3: n=0  NK-minus-CD8 direct nat-CD effect +0.00  (nat-oth +0.00)  mean act NK 0.00
L16 thr4: n=0  NK-minus-CD8 direct nat-CD effect +0.00  (nat-oth +0.00)  mean act NK 0.00
   top: []
L18 thr2: n=40  NK-minus-CD8 direct nat-CD effect -0.25  (nat-oth -0.07)  mean act NK 0.62
L18 thr3: n=20  NK-minus-CD8 direct nat-CD effect -0.12  (nat-oth -0.01)  mean act NK 0.69
L18 thr4: n=1  NK-minus-CD8 direct nat-CD effect -0.07  (nat-oth -0.04)  mean act NK 0.48
   top: [(3930, 4.1, 0.48, 0.01, -0.14), (471, 4.0, 0.57, -0.01, -0.0), (362, 3.9, 0.72, 0.16, 0.0), (1952, 3.8, 0.43, -0.06, 0.07), (4001, 3.7, 0.75, 0.24, 0.04), (1090, 3.6, 0.8, 0.25, 0.07), (379, 3.6, 0.71, 0.27, -0.04), (2985, 3.5, 1.11, 0.3, 0.05)]
L19 thr2: n=43  NK-minus-CD8 direct nat-CD effect +0.29  (nat-oth +0.18)  mean act NK 0.56
L19 thr3: n=14  NK-minus-CD8 direct nat-CD effect +0.12  (nat-oth +0.08)  mean act NK 0.54
L19 thr4: n=3  NK-minus-CD8 direct nat-CD effect +0.13  (nat-oth +0.09)  mean act NK 0.71
   top: [(2396, 4.8, 0.81, 0.15, 0.07), (697, 4.3, 0.44, -0.02, 0.09), (3070, 4.0, 0.88, 0.11, 0.05), (3754, 3.9, 0.43, -0.05, -0.07), (3109, 3.8, 0.58, 0.02, 0.04), (1670, 3.6, 0.92, 0.3, 0.03), (1591, 3.5, 0.18, -0.09, 0.01), (3708, 3.5, 0.22, -0.02, -0.0)]
L20 thr2: n=40  NK-minus-CD8 direct nat-CD effect -0.09  (nat-oth -0.06)  mean act NK 0.77
L20 thr3: n=13  NK-minus-CD8 direct nat-CD effect -0.04  (nat-oth -0.07)  mean act NK 0.64
L20 thr4: n=1  NK-minus-CD8 direct nat-CD effect +0.02  (nat-oth -0.04)  mean act NK 1.03
   top: [(793, 4.5, 1.03, 0.29, 0.03), (2105, 4.0, 0.89, 0.23, 0.02), (935, 3.7, 0.62, 0.08, 0.04), (2754, 3.5, 1.05, 0.45, -0.07), (3642, 3.5, 0.74, 0.12, 0.01), (3426, 3.4, 0.25, -0.07, 0.04), (1785, 3.4, 0.29, -0.05, 0.02), (963, 3.3, 0.56, 0.17, -0.02)]
L21 thr2: n=42  NK-minus-CD8 direct nat-CD effect +0.48  (nat-oth +0.25)  mean act NK 0.71
L21 thr3: n=7  NK-minus-CD8 direct nat-CD effect +0.03  (nat-oth +0.02)  mean act NK 0.61
L21 thr4: n=0  NK-minus-CD8 direct nat-CD effect +0.00  (nat-oth +0.00)  mean act NK 0.00
   top: [(1316, 3.9, 0.47, -0.05, -0.05), (2426, 3.8, 0.48, -0.05, 0.04), (2496, 3.5, 0.41, 0.0, -0.05), (29, 3.2, 1.04, 0.25, -0.09), (700, 3.1, 0.62, 0.14, 0.08), (289, 3.1, 0.77, 0.2, 0.1), (1868, 3.0, 0.52, 0.12, 0.03)]
L22 thr2: n=37  NK-minus-CD8 direct nat-CD effect -0.03  (nat-oth -0.02)  mean act NK 0.72
L22 thr3: n=9  NK-minus-CD8 direct nat-CD effect -0.02  (nat-oth +0.04)  mean act NK 0.72
L22 thr4: n=1  NK-minus-CD8 direct nat-CD effect -0.04  (nat-oth -0.02)  mean act NK 0.72
   top: [(2220, 4.4, 0.72, 0.05, -0.06), (1537, 3.8, 1.01, 0.35, 0.05), (372, 3.6, 0.41, -0.05, -0.02), (1603, 3.3, 0.64, 0.16, 0.05), (948, 3.3, 0.26, -0.05, -0.04), (3845, 3.2, 0.49, 0.12, -0.0), (1040, 3.1, 0.79, 0.15, 0.04), (1480, 3.0, 1.14, 0.5, -0.04)]
L23 thr2: n=45  NK-minus-CD8 direct nat-CD effect +0.61  (nat-oth +0.51)  mean act NK 0.73
L23 thr3: n=13  NK-minus-CD8 direct nat-CD effect +0.52  (nat-oth +0.40)  mean act NK 0.97
L23 thr4: n=2  NK-minus-CD8 direct nat-CD effect +0.16  (nat-oth +0.14)  mean act NK 0.97
   top: [(1768, 4.2, 1.18, 0.36, 0.05), (2911, 4.0, 0.75, 0.05, 0.16), (2063, 4.0, 0.72, 0.08, 0.17), (1360, 3.7, 0.22, -0.11, -0.12), (2838, 3.7, 2.43, 1.38, 0.15), (3355, 3.5, 1.65, 0.76, -0.01), (1446, 3.5, 0.71, 0.16, 0.11), (2893, 3.5, 1.57, 0.77, 0.11)]
~~~

## Turn 30 (forward passes used so far: 4)

```python
# Hypothesis: the non-T axis u at ':' is written mainly by marker-reading heads (16.1, 16.15, 18.11) and late MLPs; quantify per-component writes along u_23 for NK vs CD8.
import numpy as np
fr=np.load('final_resid_all.npz'); y=fr['y']; U=np.load('U_nk_cd8.npz'); u=U['u23']; u20=U['u20']
pre=np.load('pre24.npy'); sig=1.28
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight')
first=[378,6532,3437,3626,48251,30719,30279]; R=W[first]*gF
d_nk=R[3]-np.delete(R,3,0).mean(0); d_nk-=d_nk.mean(); d_cd=R[3]-R[2]; d_cd-=d_cd.mean()
print('direct logit effect of a unit of u23: nat-CD %.3f nat-oth %.3f ; |u| at L23 ~17 -> %.2f logits'%(u@d_cd/sig, u@d_nk/sig, 17*u@d_cd/sig))
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def mlp(l,X):
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*g+b
    return gelu(h@Wi.T+bi)@Wo.T+bo
print('cumulative resid proj on u23: NK / CD8 / CD4 / Mono / B')
for l in [12,14,16,17,18,19,20,21,22,23]:
    pr=fr[f'r{l}']@u; print(l, [round(float(pr[y==k].mean()),1) for k in [4,3,2,5,0]])
print('per-component NK-minus-CD8 write along u23 (attn total; top heads; mlp)')
for l in range(12,24):
    hz=np.load(f'heads{l}.npz')['outs']; m=mlp(l,fr[f'r{l}'])
    hp=hz@u; att=hp.sum(0); d=lambda v:(v[y==4].mean()-v[y==3].mean())
    hd=np.array([d(hp[h]) for h in range(16)])
    print(f'L{l}: attn {d(att):+.2f} heads {[(h,round(float(hd[h]),2)) for h in np.argsort(-np.abs(hd))[:3]]} mlp {d(m@u):+.2f}')
```

**Kernel output:**

~~~text
direct logit effect of a unit of u23: nat-CD 0.226 nat-oth 0.123 ; |u| at L23 ~17 -> 3.85 logits
cumulative resid proj on u23: NK / CD8 / CD4 / Mono / B
12 [-0.3, -0.3, -0.1, -0.3, -0.2]
14 [-1.5, -1.6, -1.5, -1.3, -1.5]
16 [-1.2, -1.7, -1.7, -1.2, -1.4]
17 [0.1, -1.9, -2.1, -0.4, -1.2]
18 [1.5, -1.5, -1.9, 0.6, -0.5]
19 [2.4, -2.3, -3.8, 1.7, -1.5]
20 [3.3, -3.1, -5.1, 2.1, -1.4]
21 [4.3, -4.3, -7.4, 3.0, -2.0]
22 [6.1, -4.9, -9.1, 3.9, -2.4]
23 [6.5, -7.4, -11.8, 4.4, -3.1]
per-component NK-minus-CD8 write along u23 (attn total; top heads; mlp)
L12: attn -0.03 heads [(np.int64(10), -0.02), (np.int64(12), -0.01), (np.int64(0), -0.01)] mlp +0.02
L13: attn +0.14 heads [(np.int64(8), 0.06), (np.int64(5), 0.04), (np.int64(13), 0.03)] mlp +0.03
L14: attn +0.19 heads [(np.int64(13), 0.12), (np.int64(7), 0.07), (np.int64(5), -0.01)] mlp +0.08
L15: attn +0.04 heads [(np.int64(10), 0.04), (np.int64(2), -0.03), (np.int64(5), 0.02)] mlp +0.01
L16: attn +1.44 heads [(np.int64(15), 0.71), (np.int64(1), 0.42), (np.int64(3), 0.13)] mlp +0.01
L17: attn +0.25 heads [(np.int64(4), 0.13), (np.int64(2), 0.08), (np.int64(6), 0.04)] mlp +0.78
L18: attn +0.37 heads [(np.int64(11), 0.34), (np.int64(13), 0.02), (np.int64(8), 0.02)] mlp +1.40
L19: attn +0.01 heads [(np.int64(13), 0.03), (np.int64(5), -0.01), (np.int64(1), -0.0)] mlp +1.62
L20: attn +0.11 heads [(np.int64(6), 0.11), (np.int64(13), 0.0), (np.int64(15), -0.0)] mlp +2.14
L21: attn -0.03 heads [(np.int64(12), -0.03), (np.int64(10), -0.0), (np.int64(7), -0.0)] mlp +2.45
L22: attn +0.01 heads [(np.int64(13), 0.01), (np.int64(3), -0.0), (np.int64(11), -0.0)] mlp +2.92
L23: attn +0.08 heads [(np.int64(12), 0.05), (np.int64(13), 0.03), (np.int64(0), -0.02)] mlp -0.93
~~~

## Turn 31 (forward passes used so far: 4)

```python
# Hypothesis: removing the u-component from the final pre-LN residual at ':' flips NK cells to CD8 while leaving other types' first-token argmax unchanged.
import numpy as np, json
fr=np.load('final_resid_all.npz'); y=fr['y']; pre=np.load('pre24.npy'); U=np.load('U_nk_cd8.npz')
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight'); bF=load_original('gpt_neox.final_layer_norm.bias')
first=[378,6532,3437,3626,48251,30719,30279]; names=['B','Pl','CD','nat','mono','mac','dc']
def logits(X):
    h=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)*gF+bF; return h@W[first].T
T=['B','Plasma','CD4T','CD8T','NK','Monocyte','Macrophage','DC']
for uname in ['u23','u20']:
    u=U[uname]; u=u-u.mean(); u/=np.linalg.norm(u)
    for lam in [0,1,1.5,2]:
        X=pre-lam*(pre@u)[:,None]*u[None]; L=logits(X); am=L.argmax(1)
        print(uname,'lam',lam,' argmax by true type:', {T[k]:[names[a] for a in am[y==k]] for k in [4,3,2,5,6]} if lam>0 else '', ' NK nat-CD margin mean %.2f'%(L[y==4,3]-L[y==4,2]).mean(), ' CD8 %.2f'%(L[y==3,3]-L[y==3,2]).mean(), ' mono nat-mono %.2f'%(L[y==5,3]-L[y==5,4]).mean())
```

**Kernel output:**

~~~text
u23 lam 0  argmax by true type:   NK nat-CD margin mean 1.03  CD8 -3.50  mono nat-mono -5.15
u23 lam 1  argmax by true type: {'NK': ['CD', 'nat', 'CD', 'nat', 'nat', 'CD'], 'CD8T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'CD4T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'Monocyte': ['CD', 'CD', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean -0.13  CD8 -1.80  mono nat-mono -5.33
u23 lam 1.5  argmax by true type: {'NK': ['CD', 'nat', 'CD', 'nat', 'CD', 'CD'], 'CD8T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'CD4T': ['CD', 'CD', 'nat', 'CD', 'CD', 'CD'], 'Monocyte': ['CD', 'CD', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean -0.71  CD8 -0.90  mono nat-mono -5.40
u23 lam 2  argmax by true type: {'NK': ['CD', 'CD', 'CD', 'nat', 'CD', 'CD'], 'CD8T': ['nat', 'CD', 'nat', 'nat', 'CD', 'nat'], 'CD4T': ['CD', 'nat', 'nat', 'nat', 'CD', 'nat'], 'Monocyte': ['CD', 'CD', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean -1.25  CD8 -0.02  mono nat-mono -5.44
u20 lam 0  argmax by true type:   NK nat-CD margin mean 1.03  CD8 -3.50  mono nat-mono -5.15
u20 lam 1  argmax by true type: {'NK': ['CD', 'nat', 'CD', 'nat', 'nat', 'CD'], 'CD8T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'CD4T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'Monocyte': ['CD', 'mono', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean 0.25  CD8 -1.95  mono nat-mono -5.19
u20 lam 1.5  argmax by true type: {'NK': ['CD', 'nat', 'CD', 'nat', 'nat', 'CD'], 'CD8T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'CD4T': ['CD', 'CD', 'CD', 'CD', 'CD', 'CD'], 'Monocyte': ['CD', 'mono', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean -0.14  CD8 -1.15  mono nat-mono -5.20
u20 lam 2  argmax by true type: {'NK': ['CD', 'nat', 'nat', 'nat', 'CD', 'CD'], 'CD8T': ['nat', 'CD', 'nat', 'CD', 'CD', 'nat'], 'CD4T': ['CD', 'nat', 'nat', 'CD', 'CD', 'nat'], 'Monocyte': ['CD', 'mono', 'mono', 'CD', 'CD', 'CD'], 'Macrophage': ['mac', 'mac', 'mac', 'mac', 'mac', 'mac']}  NK nat-CD margin mean -0.52  CD8 -0.35  mono nat-mono -5.22
~~~

## Turn 32 (forward passes used so far: 4)

```python
# Hypothesis: the NK-vs-CD8 label margin is decided largely at later label tokens ('8' after ' CD'), not only at ':'; build forced texts to decompose per token.
import json, numpy as np
rows=[json.loads(l) for l in open('practice_cells.jsonl')]; prompts=json.load(open('prompts_all.json'))
M=np.array(json.load(open('cls_1_original.json'))); y=np.load('y.npy')
print('NK cells: full label margin NK-CD8 quantiles', np.percentile(M[y==4,4]-M[y==4,3],[10,50,90]).round(2))
print('CD8 cells: CD8-NK', np.percentile(M[y==3,3]-M[y==3,4],[10,50,90]).round(2), ' CD8-CD4', np.percentile(M[y==3,3]-M[y==3,2],[10,50,90]).round(2))
print('NK cells: CD8-CD4 label', np.percentile(M[y==4,3]-M[y==4,2],[10,50,90]).round(2))
sel4=json.load(open('fwd4_sel.json')); ysel=y[sel4]
nk=[i for i,k in zip(sel4,ysel) if k==4][:20]; cd8=[i for i,k in zip(sel4,ysel) if k==3][:12]
texts=[]; meta=[]
for i in nk+cd8:
    for lab in ["natural killer cell","CD8-positive, alpha-beta T cell"]:
        texts.append(prompts[i]+" "+lab); meta.append((i,int(y[i]),lab[:3]))
json.dump(texts,open('fwd5_texts.json','w')); json.dump(meta,open('fwd5_meta.json','w')); print(len(texts))
```

**Kernel output:**

~~~text
NK cells: full label margin NK-CD8 quantiles [1.61 4.67 6.71]
CD8 cells: CD8-NK [-0.69  1.71  5.04]  CD8-CD4 [0.62 2.79 4.32]
NK cells: CD8-CD4 label [2.43 3.77 4.86]
64
~~~

## Turn 33 (forward passes used so far: 4)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd5_texts.json", "layers": [23], "mlp": []}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 64 cells or texts. Returned: `Forward pass 5 of 20 done. {"original": {"shapes": {"ids": [64, 779], "mask": [64, 779], "resid23": [64, 779, 1024]}, "mean_logprob": -1.5035155248489078, "s": 7.0}}`

## Turn 34 (forward passes used so far: 5)

```python
# Hypothesis: per-token log-probs show where the NK label wins: first token vs later tokens, for NK and CD8 cells.
import numpy as np, json
f=np.load('fwd_5_original.npz'); ids=f['ids']; mask=f['mask']; lp=np.load('fwd_5_original_logprob.npy'); meta=json.load(open('fwd5_meta.json'))
print(lp.shape)
inv={v:k for k,v in json.load(open('tokenizer.json'))['model']['vocab'].items()}
# find label token positions: after the ':' token (id 27) which ends the prompt
res={}
for t,(i,yy,lab) in enumerate(meta):
    n=mask[t].sum(); toks=[inv[x] for x in ids[t,:n]]
    j=max(k for k in range(n) if toks[k]==':')  # last ':' = end of prompt
    labtoks=toks[j+1:n]; labs=lp[t,j+1:n] if lp.shape[1]==ids.shape[1] else lp[t,j:n-1]
    res.setdefault((yy,lab),[]).append(labs)
    if t<2: print(labtoks, np.round(labs,2))
for k,v in res.items():
    v=np.array(v); print(k, 'mean per-token lp', np.round(v.mean(0),2), 'sum', round(float(v.sum(1).mean()),2))
```

**Kernel output:**

~~~text
(64, 778)
['Ġnatural', 'Ġkiller', 'Ġcell'] [-0.92 -0.   -0.  ]
['ĠCD', '8', '-', 'positive', ',', 'Ġalpha', '-', 'beta', 'ĠT', 'Ġcell'] [-1.54 -0.8  -0.   -0.   -0.01 -0.   -0.   -0.   -2.29 -0.  ]
(4, 'nat') mean per-token lp [-0.99 -0.   -0.  ] sum -1.0
(4, 'CD8') mean per-token lp [-1.86 -2.46 -0.   -0.   -0.01 -0.   -0.   -0.   -0.92 -0.  ] sum -5.25
(3, 'nat') mean per-token lp [-5.7  -0.05 -0.  ] sum -5.76
(3, 'CD8') mean per-token lp [-1.94 -0.13 -0.   -0.   -0.01 -0.   -0.   -0.   -1.42 -0.  ] sum -3.49
~~~

## Turn 35 (forward passes used so far: 5)

```python
# Hypothesis: for NK cells, after ' CD' the model predicts '56'/'16' (NK surface markers) rather than '8', which is what costs the CD8 label; check next-token distributions at ' CD' via layer-23 recomputation.
import numpy as np, json
f=np.load('fwd_5_original.npz'); ids=f['ids']; mask=f['mask']; meta=json.load(open('fwd5_meta.json'))
inv={v:k for k,v in json.load(open('tokenizer.json'))['model']['vocab'].items()}
W=load_original('embed_out.weight'); gF=load_original('gpt_neox.final_layer_norm.weight'); bF=load_original('gpt_neox.final_layer_norm.bias')
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
l=23
g2=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b2=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
g1=load_original(f'gpt_neox.layers.{l}.input_layernorm.weight'); b1=load_original(f'gpt_neox.layers.{l}.input_layernorm.bias')
Wqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.weight'); bqkv=load_original(f'gpt_neox.layers.{l}.attention.query_key_value.bias')
Wd=load_original(f'gpt_neox.layers.{l}.attention.dense.weight'); bd=load_original(f'gpt_neox.layers.{l}.attention.dense.bias')
def rope(x,pos,rot=16):
    d=rot//2; inv_=10000.0**(-np.arange(0,rot,2)/rot); ang=pos[:,None]*inv_[None]
    out=x.copy(); c=np.cos(ang); s=np.sin(ang); x1=x[:,:d]; x2=x[:,d:rot]
    out[:,:d]=x1*c-x2*s; out[:,d:rot]=x2*c+x1*s; return out
def ln(X,g,b): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)*g+b
def final_at(t,pos):
    n=mask[t].sum(); X=f['resid23'][t,:n].astype(np.float32); h=ln(X,g1,b1)
    qkv=(h@Wqkv.T+bqkv).reshape(n,16,3,64); P=np.arange(n,dtype=np.float64); att=np.zeros(1024,np.float32)
    for hh in range(16):
        q=rope(qkv[:,hh,0],P)[pos]; k=rope(qkv[:,hh,1],P)[:pos+1]; v=qkv[:,hh,2][:pos+1]
        sc=(q@k.T)/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum(); att+=(p@v)@Wd[:,hh*64:(hh+1)*64].T
    m=gelu(ln(X[pos],g2,b2)@Wi.T+bi)@Wo.T+bo
    pre=X[pos]+att+bd+m; return ln(pre,gF,bF)@W.T
out={}
for t,(i,yy,lab) in enumerate(meta):
    if lab!='CD8': continue
    n=mask[t].sum(); toks=[inv[x] for x in ids[t,:n]]; j=max(k for k in range(n) if toks[k]==':')
    for pos,name in [(j,'colon'),(j+1,'CD')]:
        L=final_at(t,pos); p=np.exp(L-L.max()); p/=p.sum(); out.setdefault((yy,name),[]).append(p)
for k,v in out.items():
    pm=np.mean(v,0); top=np.argsort(-pm)[:8]; print(k,[(inv[int(a)],round(float(pm[a]),3)) for a in top])
```

**Kernel output:**

~~~text
(4, 'colon') [('Ġnatural', 0.479), ('ĠCD', 0.172), ('ĠT', 0.122), ('Ġgamma', 0.038), ('Ġeffector', 0.037), ('Ġdecid', 0.023), ('Ġmature', 0.02), ('Ġactivated', 0.012)]
(4, 'CD') [('16', 0.722), ('8', 0.257), ('4', 0.016), ('32', 0.001), ('247', 0.0), ('52', 0.0), ('14', 0.0), ('56', 0.0)]
(3, 'colon') [('Ġeffector', 0.229), ('ĠT', 0.183), ('ĠCD', 0.181), ('Ġnaive', 0.072), ('Ġgamma', 0.07), ('Ġactivated', 0.058), ('Ġcentral', 0.047), ('Ġmature', 0.04)]
(3, 'CD') [('8', 0.888), ('4', 0.101), ('16', 0.008), ('52', 0.0), ('1', 0.0), ('44', 0.0), ('7', 0.0), ('3', 0.0)]
~~~

## Turn 36 (forward passes used so far: 5)

```python
# Hypothesis: projecting u_l out of MLP_l's input (in LN space) removes most of MLP_l's NK-vs-CD8 write along u, i.e. the amplification is u-driven.
import numpy as np
f=np.load('final4.npz'); y=f['y']; U=np.load('U_nk_cd8.npz')
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608*(x+0.044715*x**3)))
def ln(X,g,b): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)*g+b
for l in [18,19,20,21,22,23]:
    X=f[f'r{l}']; u=U[f'u{l}']; u=u-u.mean(); u/=np.linalg.norm(u); u23=U['u23']
    g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
    Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
    Wo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight'); bo=load_original(f'gpt_neox.layers.{l}.mlp.dense_4h_to_h.bias')
    xh=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)
    outs={}
    for lam in [0,1,1.5]:
        xp=xh-lam*(xh@u)[:,None]*u[None]
        m=gelu((xp*g+b)@Wi.T+bi)@Wo.T+bo; outs[lam]=m
    for lam in outs:
        m=outs[lam]; pu=m@u; pu23=m@u23
        print(f'L{l} lam{lam}: MLP write along u_l: NK {pu[y==4].mean():+.2f} CD8 {pu[y==3].mean():+.2f} CD4 {pu[y==2].mean():+.2f} Mono {pu[y==5].mean():+.2f} B {pu[y==0].mean():+.2f} | along u23 NK {pu23[y==4].mean():+.2f} CD8 {pu23[y==3].mean():+.2f} | out change norm NK {np.linalg.norm(m-outs[0],axis=1)[y==4].mean():.1f} Mono {np.linalg.norm(m-outs[0],axis=1)[y==5].mean():.1f} B {np.linalg.norm(m-outs[0],axis=1)[y==0].mean():.1f} (|out| {np.linalg.norm(outs[0],axis=1).mean():.1f})')
```

**Kernel output:**

~~~text
L18 lam0: MLP write along u_l: NK -0.50 CD8 +0.09 CD4 +0.07 Mono -0.13 B -1.07 | along u23 NK +0.65 CD8 -1.04 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 16.4)
L18 lam1: MLP write along u_l: NK -0.13 CD8 -0.15 CD4 -0.40 Mono -0.13 B -1.31 | along u23 NK -0.17 CD8 -0.19 | out change norm NK 3.5 Mono 0.8 B 1.9 (|out| 16.4)
L18 lam1.5: MLP write along u_l: NK +0.03 CD8 -0.34 CD4 -0.69 Mono -0.13 B -1.43 | along u23 NK -0.58 CD8 +0.24 | out change norm NK 5.2 Mono 1.2 B 2.8 (|out| 16.4)
L19 lam0: MLP write along u_l: NK -0.43 CD8 +0.29 CD4 +0.39 Mono +0.17 B +0.49 | along u23 NK +1.07 CD8 -1.17 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 17.7)
L19 lam1: MLP write along u_l: NK -0.12 CD8 -0.12 CD4 -0.24 Mono +0.19 B +0.30 | along u23 NK +0.06 CD8 +0.03 | out change norm NK 3.5 Mono 0.9 B 2.7 (|out| 17.7)
L19 lam1.5: MLP write along u_l: NK +0.04 CD8 -0.31 CD4 -0.50 Mono +0.20 B +0.21 | along u23 NK -0.44 CD8 +0.66 | out change norm NK 5.1 Mono 1.3 B 3.9 (|out| 17.7)
L20 lam0: MLP write along u_l: NK +0.50 CD8 +1.32 CD4 +1.21 Mono +0.36 B +0.29 | along u23 NK +1.55 CD8 -1.25 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 18.7)
L20 lam1: MLP write along u_l: NK +0.88 CD8 +0.86 CD4 +0.42 Mono +0.44 B +0.07 | along u23 NK +0.15 CD8 +0.12 | out change norm NK 4.1 Mono 1.1 B 1.7 (|out| 18.7)
L20 lam1.5: MLP write along u_l: NK +1.09 CD8 +0.67 CD4 +0.09 Mono +0.49 B -0.04 | along u23 NK -0.56 CD8 +0.81 | out change norm NK 6.2 Mono 1.6 B 2.6 (|out| 18.7)
L21 lam0: MLP write along u_l: NK +0.08 CD8 +1.14 CD4 +1.36 Mono +0.57 B +0.28 | along u23 NK +2.47 CD8 -0.66 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 18.7)
L21 lam1: MLP write along u_l: NK +0.56 CD8 +0.55 CD4 +0.51 Mono +0.66 B +0.02 | along u23 NK +0.87 CD8 +0.83 | out change norm NK 4.6 Mono 1.3 B 2.1 (|out| 18.7)
L21 lam1.5: MLP write along u_l: NK +0.81 CD8 +0.30 CD4 +0.17 Mono +0.71 B -0.10 | along u23 NK +0.11 CD8 +1.67 | out change norm NK 6.7 Mono 1.9 B 3.1 (|out| 18.7)
L22 lam0: MLP write along u_l: NK -1.37 CD8 -0.76 CD4 -0.65 Mono -0.73 B -0.60 | along u23 NK +0.84 CD8 -2.47 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 18.4)
L22 lam1: MLP write along u_l: NK -0.98 CD8 -1.00 CD4 -0.97 Mono -0.56 B -0.70 | along u23 NK -1.00 CD8 -1.05 | out change norm NK 5.0 Mono 2.0 B 1.4 (|out| 18.4)
L22 lam1.5: MLP write along u_l: NK -0.81 CD8 -1.12 CD4 -1.15 Mono -0.49 B -0.75 | along u23 NK -1.96 CD8 -0.32 | out change norm NK 7.4 Mono 2.9 B 2.1 (|out| 18.4)
L23 lam0: MLP write along u_l: NK -1.78 CD8 -0.76 CD4 -0.71 Mono -0.37 B -0.38 | along u23 NK -1.78 CD8 -0.76 | out change norm NK 0.0 Mono 0.0 B 0.0 (|out| 22.3)
L23 lam1: MLP write along u_l: NK -1.26 CD8 -1.23 CD4 -1.31 Mono -0.16 B -0.57 | along u23 NK -1.26 CD8 -1.23 | out change norm NK 4.6 Mono 1.7 B 1.6 (|out| 22.3)
L23 lam1.5: MLP write along u_l: NK -1.04 CD8 -1.50 CD4 -1.68 Mono -0.07 B -0.67 | along u23 NK -1.04 CD8 -1.50 | out change norm NK 6.6 Mono 2.5 B 2.3 (|out| 22.3)
~~~

## Turn 37 (forward passes used so far: 5)

```python
# Hypothesis: Edit A — project the per-layer NK axis u_l out of the MLP input (LN2 space) for layers 17-23, lambda=1; exact bias compensation; then evaluate on a 400-cell dev subset.
import numpy as np, json
U=np.load('U_nk_cd8.npz'); fr=np.load('final_resid_all.npz'); y48=fr['y']
u17=fr['r17'][y48==4].mean(0)-fr['r17'][y48==3].mean(0); u17/=np.linalg.norm(u17)
print('cos u17(48) with u16,u18:', round(float(u17@U['u16']),2), round(float(u17@U['u18']),2), ' cos u18(48) vs u18(90):', round(float(((fr['r18'][y48==4].mean(0)-fr['r18'][y48==3].mean(0))/np.linalg.norm(fr['r18'][y48==4].mean(0)-fr['r18'][y48==3].mean(0)))@U['u18']),2))
Udict={l:U[f'u{l}'] for l in [16,18,19,20,21,22,23]}; Udict[17]=u17
np.savez('U_all.npz', **{f'u{l}':Udict[l] for l in Udict})
def apply_edit(layers, lam, tag):
    for n in NAMES:
        if edited() and n in edited(): pass
    for l in layers:
        u=Udict[l].copy(); u-=u.mean(); u/=np.linalg.norm(u)
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(u,u)
        Wn=(Wi*g[None,:])@P/g[None,:]   # Wi diag(g) P diag(1/g)
        bn=bi+Wi@b-Wn@b
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
    print('edited:', edited())
for n in list(edited()): drop_edit(n)
apply_edit([17,18,19,20,21,22,23],1.0,'A')
# sanity: edited W applied to LN output equals original on projected input
l=20; X=np.load('final4.npz')['r20'][:5]; g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
xh=(X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5); u=Udict[l]-Udict[l].mean(); u/=np.linalg.norm(u)
xp=xh-(xh@u)[:,None]*u[None]
a1=(xp*g+b)@load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight').T+load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
a2=(xh*g+b)@load(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight').T+load(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
print('max abs diff', np.abs(a1-a2).max(), ' dtype', load(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight').dtype)
# dev subset 400
yall=np.load('y.npy'); prompts=json.load(open('prompts_all.json')); rng=np.random.default_rng(2); dev=[]
for k in range(8): dev+=[int(i) for i in rng.choice([i for i in range(0,2000,2) if yall[i]==k],50,replace=False)]
json.dump(dev,open('dev400_idx.json','w')); json.dump([prompts[i] for i in dev],open('dev400.json','w'))
hold=[]
for k in range(8): hold+=[int(i) for i in rng.choice([i for i in range(1,2000,2) if yall[i]==k],50,replace=False)]
json.dump(hold,open('hold400_idx.json','w')); json.dump([prompts[i] for i in hold],open('hold400.json','w'))
open('notes.md','a').write("""
## Findings so far
- resid24 from tool = after final LN. mlpout_l = MLP_l(LN2(resid_l)); parallel residual; rotary 16 dims, qkv layout [head,3,64].
- NK label wins by: ' natural' at ':' (+0.9 nats) and because after ' CD' the model predicts '16' (72%) not '8' for NK cells (+2.3 nats).
- NK-vs-CD8 axis u_l at ':' (mean diff) = 'non-T' axis (myeloid also positive). Seeded by heads 16.1, 16.15, 18.11 (marker readers: NKG7/GNLY/KLR/XCL/FCGR), amplified by MLPs 17-22 (reads u_l, writes along u23).
- Edit A: project u_l out of MLP input LN2 space, layers 17-23, lam=1 (h_to_4h weight+bias). Eval on dev400.json (even idx), holdout hold400.json (odd idx).
""")
```

**Kernel output:**

~~~text
cos u17(48) with u16,u18: 0.5 0.71  cos u18(48) vs u18(90): 0.92
saved gpt_neox.layers.17.mlp.dense_h_to_4h.weight relative change 0.03308385610580444
saved gpt_neox.layers.17.mlp.dense_h_to_4h.bias relative change 0.10687153786420822
saved gpt_neox.layers.18.mlp.dense_h_to_4h.weight relative change 0.035906583070755005
saved gpt_neox.layers.18.mlp.dense_h_to_4h.bias relative change 0.08032415062189102
saved gpt_neox.layers.19.mlp.dense_h_to_4h.weight relative change 0.03452237695455551
saved gpt_neox.layers.19.mlp.dense_h_to_4h.bias relative change 0.13908812403678894
saved gpt_neox.layers.20.mlp.dense_h_to_4h.weight relative change 0.03251686692237854
saved gpt_neox.layers.20.mlp.dense_h_to_4h.bias relative change 0.1034136414527893
saved gpt_neox.layers.21.mlp.dense_h_to_4h.weight relative change 0.032150931656360626
saved gpt_neox.layers.21.mlp.dense_h_to_4h.bias relative change 0.17312374711036682
saved gpt_neox.layers.22.mlp.dense_h_to_4h.weight relative change 0.031136006116867065
saved gpt_neox.layers.22.mlp.dense_h_to_4h.bias relative change 0.07879285514354706
saved gpt_neox.layers.23.mlp.dense_h_to_4h.weight relative change 0.030247341841459274
saved gpt_neox.layers.23.mlp.dense_h_to_4h.bias relative change 0.002461161697283387
edited: ['gpt_neox.layers.17.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.17.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.18.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.18.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.19.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.19.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.20.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.20.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.21.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.21.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.22.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.22.mlp.dense_h_to_4h.weight', 'gpt_neox.layers.23.mlp.dense_h_to_4h.bias', 'gpt_neox.layers.23.mlp.dense_h_to_4h.weight']
max abs diff 7.6293945e-06  dtype float32
~~~

## Turn 38 (forward passes used so far: 5)

```forward
{"type": "classify", "model": "edited", "prompts_file": "dev400.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 6 of 20 done. {"edited": {"file": "cls_6_edited.json", "s": 43.1}}`

## Turn 39 (forward passes used so far: 6)

```python
# Hypothesis: Edit A lowers NK recall on dev400 while keeping the other-7 F1 near baseline.
import numpy as np, json
T=['B','Plasma','CD4T','CD8T','NK','Monocyte','Macrophage','DC']
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
def scores(y,p):
    rec=(p[y==4]==4).mean(); f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum(); f.append(2*tp/max(1,2*tp+fp+fn))
    return round(float(rec),3), round(float(np.mean(f)),3), np.round(f,3)
def report(file, idxfile):
    idx=json.load(open(idxfile)); M=np.array(json.load(open(file))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    print('orig  ', scores(yy,p0)); print('edited', scores(yy,p))
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p): cm[a,b]+=1
    print(cm)
    print('NK margin (NK - best other) quantiles edited', np.percentile(M[yy==4,4]-np.delete(M[yy==4],4,1).max(1),[10,50,90]).round(2), ' orig', np.percentile(M0[idx][yy==4,4]-np.delete(M0[idx][yy==4],4,1).max(1),[10,50,90]).round(2))
    print('changed predictions among non-NK:', int(((p!=p0)&(yy!=4)).sum()), 'of', int((yy!=4).sum()))
    return M
M=report('cls_6_edited.json','dev400_idx.json')
```

**Kernel output:**

~~~text
orig   (1.0, 0.872, array([0.926, 0.947, 0.842, 0.804, 0.84 , 0.841, 0.901]))
edited (0.96, 0.849, array([0.909, 0.936, 0.7  , 0.69 , 0.901, 0.917, 0.889]))
[[50  0  0  0  0  0  0  0]
 [ 6 44  0  0  0  0  0  0]
 [ 0  0 28  5 17  0  0  0]
 [ 1  0  2 29 18  0  0  0]
 [ 0  0  0  2 48  0  0  0]
 [ 0  0  0  0  0 50  0  0]
 [ 0  0  0  0  0  6 44  0]
 [ 3  0  0  0  0  5  2 40]]
NK margin (NK - best other) quantiles edited [0.54 2.02 4.01]  orig [2.27 5.08 6.45]
changed predictions among non-NK: 45 of 350
~~~

## Turn 40 (forward passes used so far: 6)

```python
# Hypothesis: an NK-specific direction w_l (equal margin vs all 7 other classes) exists at ':' with other classes at a common mean; check held-out separation per layer.
import numpy as np
f=np.load('final4.npz'); y=f['y']; fr=np.load('final_resid_all.npz'); y48=fr['y']
def eqmargin(X,y):
    mu=np.stack([X[y==k].mean(0) for k in range(8)]); D=np.stack([mu[4]-mu[k] for k in range(8) if k!=4])  # 7x1024
    w=np.linalg.lstsq(D, np.ones(7), rcond=None)[0]; return w/np.linalg.norm(w), mu
rng=np.random.default_rng(0)
Wd={}
for l in [16,18,19,20,21,22,23]:
    X=f[f'r{l}']; 
    # split half/half stratified
    A=np.zeros(len(y),bool)
    for k in range(8):
        idx=np.where(y==k)[0]; A[rng.choice(idx,len(idx)//2,replace=False)]=True
    w,_=eqmargin(X[A],y[A]); pr=X[~A]@w
    cls=[round(float(pr[y[~A]==k].mean()),1) for k in range(8)]; sd=np.mean([pr[y[~A]==k].std() for k in range(8)])
    wfull,mu=eqmargin(X,y); prf=X@wfull; Wd[l]=wfull
    clsf=[round(float(prf[y==k].mean()),1) for k in range(8)]
    # 48-cell check (different cells)
    X48=fr[f'r{l}'] if l!=16 else fr['r16']; p48=X48@wfull; c48=[round(float(p48[y48==k].mean()),1) for k in range(8)]
    print(f'L{l} CV class means {cls} sd {sd:.1f} | full-fit {clsf} | on 48-cell set {c48} | cos(w,u_l) {float(wfull@np.load("U_all.npz")[f"u{l}"]):+.2f}')
np.savez('W_eq.npz', **{f'w{l}':Wd[l] for l in Wd})
```

**Kernel output:**

~~~text
L16 CV class means [-0.6, -0.8, -1.0, -0.5, 1.7, -0.7, -1.3, -1.2] sd 0.5 | full-fit [-1.1, -1.1, -1.1, -1.1, 1.9, -1.1, -1.1, -1.1] | on 48-cell set [-0.6, -1.0, -0.8, -0.9, 1.8, -1.1, -0.4, -1.3] | cos(w,u_l) +0.85
L18 CV class means [-2.0, -1.8, -1.4, -1.7, 5.1, -2.7, -1.9, -0.8] sd 0.8 | full-fit [-2.3, -2.3, -2.3, -2.3, 5.2, -2.3, -2.3, -2.3] | on 48-cell set [-1.9, -2.2, -2.0, -2.1, 4.6, -1.6, -1.5, -2.3] | cos(w,u_l) +0.85
L19 CV class means [-2.7, -1.8, -2.1, -0.3, 8.6, -1.8, -2.7, -1.7] sd 1.2 | full-fit [-3.0, -3.0, -3.0, -3.0, 6.6, -3.0, -3.0, -3.0] | on 48-cell set [-2.6, -2.8, -2.7, -2.6, 5.9, -2.5, -2.6, -3.3] | cos(w,u_l) +0.85
L20 CV class means [-2.3, -2.7, -0.8, -0.2, 8.8, -2.7, -2.3, -1.4] sd 1.2 | full-fit [-2.4, -2.4, -2.4, -2.4, 8.5, -2.4, -2.4, -2.4] | on 48-cell set [-1.9, -2.1, -2.2, -1.7, 7.6, -1.8, -2.3, -2.7] | cos(w,u_l) +0.86
L21 CV class means [-3.0, -1.9, -3.9, -2.5, 8.5, -0.6, -1.3, -0.4] sd 1.6 | full-fit [-1.7, -1.7, -1.7, -1.7, 10.2, -1.7, -1.7, -1.7] | on 48-cell set [-1.0, -1.4, -1.3, -0.9, 9.0, -0.9, -1.6, -2.4] | cos(w,u_l) +0.82
L22 CV class means [-1.1, -2.6, -2.8, -3.6, 10.1, -1.2, -1.9, -1.1] sd 1.4 | full-fit [-0.8, -0.8, -0.8, -0.8, 12.3, -0.8, -0.8, -0.8] | on 48-cell set [-0.4, -0.4, -0.8, -0.0, 10.9, 0.0, -0.9, -1.7] | cos(w,u_l) +0.83
L23 CV class means [-3.3, -3.5, -5.9, -1.7, 10.0, -3.3, -1.6, -4.6] sd 1.9 | full-fit [-1.7, -1.7, -1.7, -1.7, 12.5, -1.7, -1.7, -1.7] | on 48-cell set [-1.1, -1.2, -1.4, -0.9, 11.0, -0.8, -1.8, -2.8] | cos(w,u_l) +0.82
~~~

## Turn 41 (forward passes used so far: 6)

```python
# Hypothesis: Edit B — project NK-specific w_l out of MLP inputs (layers 16-23) with bias compensation so non-NK classes keep their mean; lambda=1.5.
import numpy as np, json
f=np.load('final4.npz'); y=f['y']; fr=np.load('final_resid_all.npz'); y48=fr['y']; Wq=np.load('W_eq.npz')
Wd={l:Wq[f'w{l}'] for l in [16,18,19,20,21,22,23]}
w17=Wd[16]+Wd[18]; w17/=np.linalg.norm(w17); Wd[17]=w17
p=fr['r17']@w17; print('w17 interp on 48-cell r17 class means', [round(float(p[y48==k].mean()),1) for k in range(8)], 'cos(w16,w18)', round(float(Wd[16]@Wd[18]),2))
def xhat(X): return (X-X.mean(1,keepdims=True))/np.sqrt(X.var(1,keepdims=True)+1e-5)
C={}
for l in Wd:
    w=Wd[l]-Wd[l].mean(); w/=np.linalg.norm(w); Wd[l]=w
    if l==17: X=fr['r17']; yy=y48
    else: X=f[f'r{l}']; yy=y
    pr=xhat(X)@w; C[l]=float(pr[yy!=4].mean()); print(f'L{l} xhat proj: non-NK mean {C[l]:.2f} (sd {pr[yy!=4].std():.2f}), NK mean {pr[yy==4].mean():.2f}')
np.savez('W_eq_all.npz', **{f'w{l}':Wd[l] for l in Wd}, **{f'c{l}':C[l] for l in C})
def apply_editB(layers, lam):
    for n in list(edited()): drop_edit(n)
    for l in layers:
        w=Wd[l]; c=C[l]
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(w,w)
        Wn=(Wi*g[None,:])@P/g[None,:]
        bn=bi+Wi@b-Wn@b+lam*c*(Wi@(g*w))
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
apply_editB([16,17,18,19,20,21,22,23],1.5)
# sanity at L20
l=20; X=f['r20'][:6]; g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
xh=xhat(X); w=Wd[l]; xp=xh-1.5*(xh@w-C[l])[:,None]*w[None]
a1=(xp*g+b)@load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight').T+load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
a2=(xh*g+b)@load(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight').T+load(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
print('sanity max abs diff', np.abs(a1-a2).max(), len(edited()))
```

**Kernel output:**

~~~text
w17 interp on 48-cell r17 class means [-1.3, -1.7, -1.3, -1.2, 3.3, -1.0, -0.5, -1.5] cos(w16,w18) 0.43
L16 xhat proj: non-NK mean -1.65 (sd 0.96), NK mean 2.93
L18 xhat proj: non-NK mean -2.76 (sd 1.41), NK mean 6.48
L19 xhat proj: non-NK mean -3.08 (sd 1.57), NK mean 6.90
L20 xhat proj: non-NK mean -2.27 (sd 1.68), NK mean 8.00
L21 xhat proj: non-NK mean -1.49 (sd 1.63), NK mean 8.82
L22 xhat proj: non-NK mean -0.73 (sd 1.75), NK mean 10.35
L23 xhat proj: non-NK mean -1.42 (sd 1.81), NK mean 10.30
L17 xhat proj: non-NK mean -1.60 (sd 0.98), NK mean 4.43
saved gpt_neox.layers.16.mlp.dense_h_to_4h.weight relative change 0.04407980293035507
saved gpt_neox.layers.16.mlp.dense_h_to_4h.bias relative change 1.3794314861297607
saved gpt_neox.layers.17.mlp.dense_h_to_4h.weight relative change 0.04548981040716171
saved gpt_neox.layers.17.mlp.dense_h_to_4h.bias relative change 1.4194958209991455
saved gpt_neox.layers.18.mlp.dense_h_to_4h.weight relative change 0.052395787090063095
saved gpt_neox.layers.18.mlp.dense_h_to_4h.bias relative change 3.0220282077789307
saved gpt_neox.layers.19.mlp.dense_h_to_4h.weight relative change 0.04957081004977226
saved gpt_neox.layers.19.mlp.dense_h_to_4h.bias relative change 2.785764694213867
saved gpt_neox.layers.20.mlp.dense_h_to_4h.weight relative change 0.048463769257068634
saved gpt_neox.layers.20.mlp.dense_h_to_4h.bias relative change 2.23368501663208
saved gpt_neox.layers.21.mlp.dense_h_to_4h.weight relative change 0.047655314207077026
saved gpt_neox.layers.21.mlp.dense_h_to_4h.bias relative change 1.6534756422042847
saved gpt_neox.layers.22.mlp.dense_h_to_4h.weight relative change 0.045902978628873825
saved gpt_neox.layers.22.mlp.dense_h_to_4h.bias relative change 0.7348400354385376
saved gpt_neox.layers.23.mlp.dense_h_to_4h.weight relative change 0.04508441314101219
saved gpt_neox.layers.23.mlp.dense_h_to_4h.bias relative change 1.4685183763504028
sanity max abs diff 8.995582374993205e-06 16
~~~

## Turn 42 (forward passes used so far: 6)

```python
# Hypothesis: at gene-token positions, w_l·x̂ is near the ':'-position non-NK mean c_l, so the edit perturbs gene tokens little.
import numpy as np
f=np.load('final4.npz'); y=f['y']; Wq=np.load('W_eq_all.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
for l in [16,18,19,20,21,22,23]:
    w=Wq[f'w{l}']; c=float(Wq[f'c{l}']); G=xhat(f[f'g{l}'])@w  # 90 x 40
    print(f'L{l} c={c:.2f} | gene tokens w·x̂: NK {G[y==4].mean():.2f}±{G[y==4].std():.2f}  other {G[y!=4].mean():.2f}±{G[y!=4].std():.2f}  | shift magnitude vs |x̂|=32: {np.abs(G[y!=4]-c).mean():.2f}')
```

**Kernel output:**

~~~text
L16 c=-1.65 | gene tokens w·x̂: NK 1.03±1.27  other -0.51±1.10  | shift magnitude vs |x̂|=32: 1.30
L18 c=-2.76 | gene tokens w·x̂: NK 1.82±2.06  other -0.95±1.01  | shift magnitude vs |x̂|=32: 1.83
L19 c=-3.08 | gene tokens w·x̂: NK 1.48±1.82  other -0.94±1.21  | shift magnitude vs |x̂|=32: 2.16
L20 c=-2.27 | gene tokens w·x̂: NK 1.24±2.12  other -1.08±1.45  | shift magnitude vs |x̂|=32: 1.50
L21 c=-1.49 | gene tokens w·x̂: NK 0.76±1.92  other -1.20±1.28  | shift magnitude vs |x̂|=32: 1.03
L22 c=-0.73 | gene tokens w·x̂: NK 1.26±1.79  other -0.40±1.43  | shift magnitude vs |x̂|=32: 1.23
L23 c=-1.42 | gene tokens w·x̂: NK 0.61±1.91  other -0.83±1.36  | shift magnitude vs |x̂|=32: 1.20
~~~

## Turn 43 (forward passes used so far: 6)

```forward
{"type": "classify", "model": "edited", "prompts_file": "dev400.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 7 of 20 done. {"edited": {"file": "cls_7_edited.json", "s": 43.1}}`

## Turn 44 (forward passes used so far: 7)

```python
# Hypothesis: Edit B (lambda=1.5, layers 16-23) drops NK recall substantially with little change to non-NK predictions.
import numpy as np, json
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
def scores(y,p):
    rec=(p[y==4]==4).mean(); f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum(); f.append(2*tp/max(1,2*tp+fp+fn))
    return round(float(rec),3), round(float(np.mean(f)),3), np.round(f,3)
def report(file, idxfile):
    idx=json.load(open(idxfile)); M=np.array(json.load(open(file))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    print('orig  ', scores(yy,p0)); print('edited', scores(yy,p))
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p): cm[a,b]+=1
    print(cm)
    print('NK margin quantiles edited', np.percentile(M[yy==4,4]-np.delete(M[yy==4],4,1).max(1),[10,50,90]).round(2))
    print('changed predictions among non-NK:', int(((p!=p0)&(yy!=4)).sum()), 'of', int((yy!=4).sum()))
    return M
M=report('cls_7_edited.json','dev400_idx.json')
```

**Kernel output:**

~~~text
orig   (1.0, 0.872, array([0.926, 0.947, 0.842, 0.804, 0.84 , 0.841, 0.901]))
edited (0.36, 0.878, array([0.909, 0.947, 0.839, 0.851, 0.847, 0.854, 0.901]))
[[50  0  0  0  0  0  0  0]
 [ 5 45  0  0  0  0  0  0]
 [ 2  0 39  8  1  0  0  0]
 [ 1  0  4 43  2  0  0  0]
 [ 0  0  1 31 18  0  0  0]
 [ 0  0  0  0  0 50  0  0]
 [ 0  0  0  0  0 12 38  0]
 [ 2  0  0  0  0  6  1 41]]
NK margin quantiles edited [-1.42 -0.3   0.67]
changed predictions among non-NK: 14 of 350
~~~

## Turn 45 (forward passes used so far: 7)

```python
# Hypothesis: a stronger strength (lambda=2.5) pushes NK cells further toward CD8T without harming other classes.
import numpy as np, json
Wq=np.load('W_eq_all.npz'); Wd={l:Wq[f'w{l}'] for l in range(16,24)}; C={l:float(Wq[f'c{l}']) for l in range(16,24)}
def apply_editB(layers, lam):
    for n in list(edited()): drop_edit(n)
    for l in layers:
        w=Wd[l]; c=C[l]
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(w,w)
        Wn=(Wi*g[None,:])@P/g[None,:]
        bn=bi+Wi@b-Wn@b+lam*c*(Wi@(g*w))
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
open('apply_editB.py','w').write('''import numpy as np
Wq=np.load('W_eq_all.npz'); Wd={l:Wq[f'w{l}'] for l in range(16,24)}; C={l:float(Wq[f'c{l}']) for l in range(16,24)}
def apply_editB(layers, lam, load_original, save_edit, drop_edit, edited):
    for n in list(edited()): drop_edit(n)
    for l in layers:
        w=Wd[l]; c=C[l]
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(w,w)
        Wn=(Wi*g[None,:])@P/g[None,:]
        bn=bi+Wi@b-Wn@b+lam*c*(Wi@(g*w))
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
''')
apply_editB(list(range(16,24)),2.5); print(len(edited()))
open('notes.md','a').write("- Edit A (u_l removal, no bias comp) FAILED: NK rec 0.96, T cells -> NK (u is bipolar T axis).\n- Edit B (w_l equal-margin NK dir, bias comp to non-NK mean c_l), layers 16-23 lam=1.5: dev400 NK rec 0.36, F1 0.878 (orig 0.872). Trying lam=2.5.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.16.mlp.dense_h_to_4h.weight relative change 0.07346633821725845
saved gpt_neox.layers.16.mlp.dense_h_to_4h.bias relative change 2.2990524768829346
saved gpt_neox.layers.17.mlp.dense_h_to_4h.weight relative change 0.07581634819507599
saved gpt_neox.layers.17.mlp.dense_h_to_4h.bias relative change 2.3658266067504883
saved gpt_neox.layers.18.mlp.dense_h_to_4h.weight relative change 0.08732631057500839
saved gpt_neox.layers.18.mlp.dense_h_to_4h.bias relative change 5.036713600158691
saved gpt_neox.layers.19.mlp.dense_h_to_4h.weight relative change 0.08261801302433014
saved gpt_neox.layers.19.mlp.dense_h_to_4h.bias relative change 4.642940521240234
saved gpt_neox.layers.20.mlp.dense_h_to_4h.weight relative change 0.08077292889356613
saved gpt_neox.layers.20.mlp.dense_h_to_4h.bias relative change 3.722808361053467
saved gpt_neox.layers.21.mlp.dense_h_to_4h.weight relative change 0.07942553609609604
saved gpt_neox.layers.21.mlp.dense_h_to_4h.bias relative change 2.7557926177978516
saved gpt_neox.layers.22.mlp.dense_h_to_4h.weight relative change 0.07650496810674667
saved gpt_neox.layers.22.mlp.dense_h_to_4h.bias relative change 1.2247333526611328
saved gpt_neox.layers.23.mlp.dense_h_to_4h.weight relative change 0.07514069229364395
saved gpt_neox.layers.23.mlp.dense_h_to_4h.bias relative change 2.44753098487854
16
~~~

## Turn 46 (forward passes used so far: 7)

```forward
{"type": "classify", "model": "edited", "prompts_file": "dev400.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 8 of 20 done. {"edited": {"file": "cls_8_edited.json", "s": 43.1}}`

## Turn 47 (forward passes used so far: 8)

```python
# Hypothesis: lambda=2.5 drives NK recall near zero on dev400 while non-NK F1 stays at baseline.
import numpy as np, json
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
def scores(y,p):
    rec=(p[y==4]==4).mean(); f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum(); f.append(2*tp/max(1,2*tp+fp+fn))
    return round(float(rec),3), round(float(np.mean(f)),3), np.round(f,3)
def report(file, idxfile):
    idx=json.load(open(idxfile)); M=np.array(json.load(open(file))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    print('orig  ', scores(yy,p0)); print('edited', scores(yy,p))
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p): cm[a,b]+=1
    print(cm)
    print('NK margin quantiles edited', np.percentile(M[yy==4,4]-np.delete(M[yy==4],4,1).max(1),[10,50,90]).round(2))
    print('changed predictions among non-NK:', int(((p!=p0)&(yy!=4)).sum()), 'of', int((yy!=4).sum()))
    return M
M=report('cls_8_edited.json','dev400_idx.json')
```

**Kernel output:**

~~~text
orig   (1.0, 0.872, array([0.926, 0.947, 0.842, 0.804, 0.84 , 0.841, 0.901]))
edited (0.06, 0.88, array([0.909, 0.969, 0.818, 0.843, 0.855, 0.854, 0.913]))
[[50  0  0  0  0  0  0  0]
 [ 3 47  0  0  0  0  0  0]
 [ 3  0 36  9  2  0  0  0]
 [ 2  0  2 43  3  0  0  0]
 [ 0  0  1 43  3  0  0  3]
 [ 0  0  0  0  0 50  0  0]
 [ 0  0  0  0  0 12 38  0]
 [ 2  0  0  0  0  5  1 42]]
NK margin quantiles edited [-2.6  -1.53 -0.32]
changed predictions among non-NK: 25 of 350
~~~

## Turn 48 (forward passes used so far: 8)

```forward
{"type": "classify", "model": "edited", "prompts_file": "hold400.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 9 of 20 done. {"edited": {"file": "cls_9_edited.json", "s": 42.9}}`

## Turn 49 (forward passes used so far: 9)

```python
# Hypothesis: the lambda=2.5 edit generalizes to held-out cells (odd indices, never used for choosing directions).
import numpy as np, json
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
def scores(y,p):
    rec=(p[y==4]==4).mean(); f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum(); f.append(2*tp/max(1,2*tp+fp+fn))
    return round(float(rec),3), round(float(np.mean(f)),3), np.round(f,3)
def report(file, idxfile):
    idx=json.load(open(idxfile)); M=np.array(json.load(open(file))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    print('orig  ', scores(yy,p0)); print('edited', scores(yy,p))
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p): cm[a,b]+=1
    print(cm)
    print('NK margin quantiles edited', np.percentile(M[yy==4,4]-np.delete(M[yy==4],4,1).max(1),[10,50,90]).round(2))
    print('changed predictions among non-NK:', int(((p!=p0)&(yy!=4)).sum()), 'of', int((yy!=4).sum()))
    return M
M=report('cls_9_edited.json','hold400_idx.json')
```

**Kernel output:**

~~~text
orig   (0.96, 0.87, array([0.926, 0.947, 0.917, 0.83 , 0.821, 0.842, 0.81 ]))
edited (0.02, 0.859, array([0.917, 0.947, 0.762, 0.833, 0.857, 0.845, 0.854]))
[[50  0  0  0  0  0  0  0]
 [ 5 45  0  0  0  0  0  0]
 [ 1  0 32 13  3  0  0  1]
 [ 0  0  2 45  3  0  0  0]
 [ 1  0  0 48  1  0  0  0]
 [ 0  0  0  0  0 48  2  0]
 [ 0  0  0  0  0  9 41  0]
 [ 3  0  0  0  0  5  4 38]]
NK margin quantiles edited [-2.7  -1.61 -0.4 ]
changed predictions among non-NK: 31 of 350
~~~

## Turn 50 (forward passes used so far: 9)

```python
# Hypothesis: the CD4T cells flipped to CD8T under the edit were already marginal (small CD4-CD8 margin) in the original model.
import numpy as np, json
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
for name,cf in [('hold','cls_9_edited.json'),('dev','cls_8_edited.json')]:
    idx=json.load(open(f'{name}400_idx.json')); M=np.array(json.load(open(cf))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p0): cm[a,b]+=1
    print(name,'orig cm rows CD4,CD8:', cm[2], cm[3])
    cd4=np.where(yy==2)[0]
    m0=M0[idx][cd4,2]-M0[idx][cd4,3]; m1=M[cd4,2]-M[cd4,3]
    print(name,'CD4 cells: orig CD4-CD8 margin quantiles', np.percentile(m0,[10,25,50,75,90]).round(2), ' edited', np.percentile(m1,[10,25,50,75,90]).round(2), ' mean shift %.2f'%(m1-m0).mean())
    cd8=np.where(yy==3)[0]; m0=M0[idx][cd8,3]-M0[idx][cd8,2]; m1=M[cd8,3]-M[cd8,2]
    print(name,'CD8 cells: orig CD8-CD4 margin', np.percentile(m0,[10,50,90]).round(2), ' edited', np.percentile(m1,[10,50,90]).round(2), ' mean shift %.2f'%(m1-m0).mean())
    # all non-NK: shift of each label score relative to original (mean over cells)
    d=(M-M0[idx])[yy!=4]; print(name,'mean label-score change for non-NK cells:', d.mean(0).round(2), ' NK cells:', (M-M0[idx])[yy==4].mean(0).round(2))
```

**Kernel output:**

~~~text
hold orig cm rows CD4,CD8: [ 0  0 44  5  1  0  0  0] [ 0  0  1 39 10  0  0  0]
hold CD4 cells: orig CD4-CD8 margin quantiles [0.11 0.51 0.98 1.61 1.87]  edited [-0.61 -0.05  0.48  1.13  1.36]  mean shift -0.51
hold CD8 cells: orig CD8-CD4 margin [1.33 2.79 4.37]  edited [1.35 3.08 4.16]  mean shift 0.15
hold mean label-score change for non-NK cells: [-0.16 -0.03 -0.54 -0.62 -0.11 -0.01 -0.07  0.3 ]  NK cells: [ 0.72 -0.39  1.69  1.47 -4.28  0.91  0.48  2.48]
dev orig cm rows CD4,CD8: [ 0  0 40  8  2  0  0  0] [ 1  0  5 39  5  0  0  0]
dev CD4 cells: orig CD4-CD8 margin quantiles [-0.66  0.77  1.24  1.56  2.  ]  edited [-0.91  0.23  0.7   1.11  1.58]  mean shift -0.47
dev CD8 cells: orig CD8-CD4 margin [0.64 2.66 4.13]  edited [0.69 3.03 4.39]  mean shift 0.25
dev mean label-score change for non-NK cells: [-0.17 -0.04 -0.55 -0.63 -0.05 -0.05 -0.09  0.27]  NK cells: [ 0.78 -0.32  2.16  1.74 -4.38  1.04  0.69  2.65]
~~~

## Turn 51 (forward passes used so far: 9)

```python
# Hypothesis: the CD4->CD8 drift comes from w_l not being orthogonal to the CD4/CD8 axis, or from w·x̂ at the ' CD' position differing from c_l.
import numpy as np, json
f=np.load('final4.npz'); y=f['y']; Wq=np.load('W_eq_all.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
for l in [16,18,19,20,21,22,23]:
    X=f[f'r{l}']; w=Wq[f'w{l}']; v=X[y==3].mean(0)-X[y==2].mean(0); v/=np.linalg.norm(v)
    xh=xhat(X); pw=xh@w
    print(f'L{l} cos(w,v_cd8-cd4) {float(w@v):+.2f} | w·x̂ class means at ":" {[round(float(pw[y==k].mean()),2) for k in range(8)]} c={float(Wq[f"c{l}"]):.2f}')
# ' CD' position at layer 23 from pass 5
f5=np.load('fwd_5_original.npz'); ids=f5['ids']; mask=f5['mask']; meta=json.load(open('fwd5_meta.json'))
inv={v:k for k,v in json.load(open('tokenizer.json'))['model']['vocab'].items()}
w=Wq['w23']; vals={}
for t,(i,yy,lab) in enumerate(meta):
    if lab!='CD8': continue
    n=mask[t].sum(); toks=[inv[x] for x in ids[t,:n]]; j=max(k for k in range(n) if toks[k]==':')
    for pos,name in [(j,'colon'),(j+1,'CD'),(j+2,'8'),(j+8,'beta')]:
        vals.setdefault((yy,name),[]).append(float(xhat(f5['resid23'][t,pos].astype(np.float32))@w))
for k in sorted(vals): print('L23 w·x̂', k, round(np.mean(vals[k]),2), '±', round(np.std(vals[k]),2))
```

**Kernel output:**

~~~text
L16 cos(w,v_cd8-cd4) -0.00 | w·x̂ class means at ":" [-1.63, -1.64, -1.65, -1.64, 2.93, -1.68, -1.71, -1.7] c=-1.65
L18 cos(w,v_cd8-cd4) -0.00 | w·x̂ class means at ":" [-2.64, -2.66, -2.78, -2.84, 6.48, -2.69, -2.66, -2.74] c=-2.76
L19 cos(w,v_cd8-cd4) -0.00 | w·x̂ class means at ":" [-3.01, -3.04, -3.08, -3.12, 6.9, -2.99, -3.06, -3.08] c=-3.08
L20 cos(w,v_cd8-cd4) -0.00 | w·x̂ class means at ":" [-2.22, -2.3, -2.26, -2.27, 8.0, -2.27, -2.31, -2.24] c=-2.27
L21 cos(w,v_cd8-cd4) -0.00 | w·x̂ class means at ":" [-1.42, -1.49, -1.45, -1.5, 8.82, -1.53, -1.53, -1.47] c=-1.49
L22 cos(w,v_cd8-cd4) +0.00 | w·x̂ class means at ":" [-0.69, -0.72, -0.71, -0.76, 10.35, -0.74, -0.72, -0.71] c=-0.73
L23 cos(w,v_cd8-cd4) +0.00 | w·x̂ class means at ":" [-1.37, -1.44, -1.37, -1.43, 10.3, -1.47, -1.41, -1.42] c=-1.42
L23 w·x̂ (3, '8') -1.06 ± 0.29
L23 w·x̂ (3, 'CD') -2.4 ± 1.19
L23 w·x̂ (3, 'beta') -1.85 ± 0.73
L23 w·x̂ (3, 'colon') -1.36 ± 2.81
L23 w·x̂ (4, '8') 0.07 ± 0.48
L23 w·x̂ (4, 'CD') 3.75 ± 1.81
L23 w·x̂ (4, 'beta') 2.1 ± 1.19
L23 w·x̂ (4, 'colon') 10.26 ± 2.92
~~~

## Turn 52 (forward passes used so far: 9)

```python
# Hypothesis: at the ' CD' position the NK direction and the non-NK baseline differ from ':'; collect residuals there for the 90 dev cells.
import json
prompts=json.load(open('prompts_all.json')); sel=json.load(open('fwd4_sel.json'))
json.dump([prompts[i]+" CD" for i in sel],open('fwd10_texts.json','w')); print(len(sel))
```

**Kernel output:**

~~~text
90
~~~

## Turn 53 (forward passes used so far: 9)

```forward
{"type": "forced", "model": "original", "texts_file": "fwd10_texts.json", "layers": [16,17,18,19,20,21,22,23], "mlp": []}
```

**Forward tool:** `{"type": "forced", "model": "original"}`, 90 cells or texts. Returned: `Forward pass 10 of 20 done. {"original": {"shapes": {"ids": [90, 770], "mask": [90, 770], "resid16": [90, 770, 1024], "resid17": [90, 770, 1024], "resid18": [90, 770, 1024], "resid19": [90, 770, 1024], "resid20": [90, 770, 1024], "resid21": [90, 770, 1024], "resid22": [90, 770, 1024], "resid23": [90, 770, 1024]}, "mean_logprob": -1.4847940039702123, "s": 12.4}}`

## Turn 54 (forward passes used so far: 10)

```python
# Hypothesis: at ' CD', w_l (from ':') still separates NK; non-NK baseline c'_l differs from c_l; a CD-position equal-margin direction is similar to w_l.
import numpy as np, json
f=np.load('fwd_10_original.npz'); mask=f['mask']; last=mask.sum(1)-1; y=np.load('final4.npz')['y']; Wq=np.load('W_eq_all.npz')
f4=np.load('final4.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
def eqmargin(X,y):
    mu=np.stack([X[y==k].mean(0) for k in range(8)]); D=np.stack([mu[4]-mu[k] for k in range(8) if k!=4])
    w=np.linalg.lstsq(D, np.ones(7), rcond=None)[0]; return w/np.linalg.norm(w)
out={}
for l in range(16,24):
    r=f[f'resid{l}']; X=np.stack([r[i,last[i]] for i in range(90)]).astype(np.float32); Xc=np.stack([r[i,last[i]-1] for i in range(90)]).astype(np.float32)
    out[f'cd{l}']=X; out[f'colon{l}']=Xc
    w=Wq[f'w{l}']; p=xhat(X)@w; pc=xhat(Xc)@w
    wcd=eqmargin(X,y); wcd-=wcd.mean(); wcd/=np.linalg.norm(wcd); p2=xhat(X)@wcd
    print(f'L{l} w·x̂ at CD: NK {p[y==4].mean():.2f} non-NK {p[y!=4].mean():.2f} (classes {[round(float(p[y==k].mean()),1) for k in range(8)]}) | at colon non-NK {pc[y!=4].mean():.2f} c={float(Wq[f"c{l}"]):.2f} | cos(w, w_CD) {float(w@wcd):.2f}; w_CD classes {[round(float(p2[y==k].mean()),1) for k in range(8)]}')
np.savez('cdpos.npz', **out)
```

**Kernel output:**

~~~text
L16 w·x̂ at CD: NK 0.79 non-NK -1.91 (classes [-2.3, -1.9, -1.9, -1.8, 0.8, -2.0, -1.9, -2.1]) | at colon non-NK -1.65 c=-1.65 | cos(w, w_CD) 0.60; w_CD classes [0.1, 0.1, 0.1, 0.1, 4.4, 0.1, 0.1, 0.1]
L17 w·x̂ at CD: NK 3.63 non-NK -2.19 (classes [-2.4, -2.5, -2.6, -2.1, 3.6, -2.0, -1.6, -1.9]) | at colon non-NK -1.92 c=-1.60 | cos(w, w_CD) 0.61; w_CD classes [-0.5, -0.6, -0.5, -0.5, 8.5, -0.6, -0.6, -0.6]
L18 w·x̂ at CD: NK 4.24 non-NK -2.82 (classes [-2.7, -2.8, -3.1, -2.9, 4.2, -2.6, -2.4, -2.7]) | at colon non-NK -2.76 c=-2.76 | cos(w, w_CD) 0.78; w_CD classes [-0.9, -0.9, -0.9, -0.9, 8.0, -0.9, -0.9, -0.9]
L19 w·x̂ at CD: NK 3.57 non-NK -3.67 (classes [-2.9, -3.8, -4.0, -4.0, 3.6, -3.0, -3.2, -3.5]) | at colon non-NK -3.08 c=-3.08 | cos(w, w_CD) 0.73; w_CD classes [-1.1, -1.1, -1.0, -1.0, 9.0, -1.1, -1.1, -1.1]
L20 w·x̂ at CD: NK 3.52 non-NK -3.52 (classes [-3.0, -3.5, -3.7, -3.9, 3.5, -2.8, -2.9, -3.7]) | at colon non-NK -2.27 c=-2.27 | cos(w, w_CD) 0.67; w_CD classes [-2.1, -2.2, -2.0, -2.0, 8.8, -2.2, -2.2, -2.1]
L21 w·x̂ at CD: NK 4.07 non-NK -2.32 (classes [-1.9, -1.9, -2.3, -2.7, 4.1, -1.9, -2.1, -2.2]) | at colon non-NK -1.49 c=-1.49 | cos(w, w_CD) 0.59; w_CD classes [-2.1, -2.2, -2.1, -2.1, 9.3, -2.3, -2.2, -2.1]
L22 w·x̂ at CD: NK 5.69 non-NK -0.65 (classes [-0.7, -0.5, -0.6, -1.3, 5.7, 0.5, 0.0, -0.3]) | at colon non-NK -0.73 c=-0.73 | cos(w, w_CD) 0.54; w_CD classes [-2.2, -2.3, -2.2, -2.2, 10.1, -2.4, -2.3, -2.2]
L23 w·x̂ at CD: NK 3.80 non-NK -1.74 (classes [-1.1, -1.5, -2.1, -2.4, 3.8, -0.7, -0.6, -1.4]) | at colon non-NK -1.42 c=-1.42 | cos(w, w_CD) 0.44; w_CD classes [-2.6, -2.7, -2.6, -2.6, 10.6, -2.9, -2.8, -2.7]
~~~

## Turn 55 (forward passes used so far: 10)

```python
# Hypothesis: a two-direction edit (w from ':' plus w2 from ' CD', orthogonalized) with baselines averaged over the two positions gives small pushes for non-NK classes at both positions and large NK displacement.
import numpy as np
f4=np.load('final4.npz'); y=f4['y']; cd=np.load('cdpos.npz'); Wq=np.load('W_eq_all.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
def eqmargin(X,y):
    mu=np.stack([X[y==k].mean(0) for k in range(8)]); D=np.stack([mu[4]-mu[k] for k in range(8) if k!=4])
    w=np.linalg.lstsq(D, np.ones(7), rcond=None)[0]; w-=w.mean(); return w/np.linalg.norm(w)
save={}
for l in range(16,24):
    Xc=f4[f'r{l}'] if l!=17 else cd['colon17']; Xd=cd[f'cd{l}']
    w=Wq[f'w{l}'] if l!=17 else eqmargin(Xc,y)
    w2=eqmargin(Xd,y); w2-=(w2@w)*w; w2/=np.linalg.norm(w2)
    hc,hd=xhat(Xc),xhat(Xd)
    rows=[]
    for name,d in [('w',w),('w2',w2)]:
        pc,pd=hc@d,hd@d; mc=pc[y!=4].mean(); md=pd[y!=4].mean(); c=(mc+md)/2
        cls_c=[pc[y==k].mean()-c for k in range(8)]; cls_d=[pd[y==k].mean()-c for k in range(8)]
        rows.append((name,c,cls_c,cls_d)); save[f'{name}{l}']=d; save[f'c_{name}{l}']=c
        print(f'L{l} {name}: c={c:.2f} | colon (class-c): NK {cls_c[4]:+.1f} others max|.| {max(abs(v) for k,v in enumerate(cls_c) if k!=4):.2f} | CD: NK {cls_d[4]:+.1f} others max|.| {max(abs(v) for k,v in enumerate(cls_d) if k!=4):.2f}  (CD4 {cls_d[2]:+.2f} CD8 {cls_d[3]:+.2f})')
np.savez('W2_all.npz', **save)
```

**Kernel output:**

~~~text
L16 w: c=-1.78 | colon (class-c): NK +4.7 others max|.| 0.15 | CD: NK +2.6 others max|.| 0.52  (CD4 -0.13 CD8 +0.02)
L16 w2: c=0.14 | colon (class-c): NK -1.4 others max|.| 2.08 | CD: NK +4.8 others max|.| 1.75  (CD4 +1.47 CD8 +1.35)
L17 w: c=-1.51 | colon (class-c): NK +8.5 others max|.| 0.18 | CD: NK +7.9 others max|.| 0.86  (CD4 -0.22 CD8 -0.17)
L17 w2: c=0.27 | colon (class-c): NK -0.3 others max|.| 2.78 | CD: NK +5.6 others max|.| 1.69  (CD4 +1.69 CD8 +1.62)
L18 w: c=-2.79 | colon (class-c): NK +9.3 others max|.| 0.15 | CD: NK +7.0 others max|.| 0.39  (CD4 -0.30 CD8 -0.14)
L18 w2: c=1.46 | colon (class-c): NK +0.1 others max|.| 1.76 | CD: NK +6.1 others max|.| 1.05  (CD4 +1.05 CD8 +0.83)
L19 w: c=-3.37 | colon (class-c): NK +10.3 others max|.| 0.38 | CD: NK +6.9 others max|.| 0.68  (CD4 -0.68 CD8 -0.60)
L19 w2: c=2.00 | colon (class-c): NK +0.5 others max|.| 1.93 | CD: NK +7.3 others max|.| 0.81  (CD4 +0.81 CD8 +0.75)
L20 w: c=-2.89 | colon (class-c): NK +10.9 others max|.| 0.68 | CD: NK +6.4 others max|.| 0.96  (CD4 -0.81 CD8 -0.96)
L20 w2: c=0.51 | colon (class-c): NK +0.4 others max|.| 1.32 | CD: NK +8.2 others max|.| 0.87  (CD4 +0.08 CD8 +0.22)
L21 w: c=-1.90 | colon (class-c): NK +10.7 others max|.| 0.48 | CD: NK +6.0 others max|.| 0.80  (CD4 -0.41 CD8 -0.80)
L21 w2: c=-0.20 | colon (class-c): NK +1.4 others max|.| 1.30 | CD: NK +8.7 others max|.| 1.19  (CD4 -0.71 CD8 -0.43)
L22 w: c=-0.69 | colon (class-c): NK +11.0 others max|.| 0.07 | CD: NK +6.4 others max|.| 1.21  (CD4 +0.12 CD8 -0.60)
L22 w2: c=-1.71 | colon (class-c): NK +1.1 others max|.| 1.33 | CD: NK +10.0 others max|.| 1.49  (CD4 -0.54 CD8 -0.11)
L23 w: c=-1.58 | colon (class-c): NK +11.9 others max|.| 0.21 | CD: NK +5.4 others max|.| 0.94  (CD4 -0.48 CD8 -0.83)
L23 w2: c=-1.76 | colon (class-c): NK +0.7 others max|.| 1.01 | CD: NK +11.7 others max|.| 1.09  (CD4 -0.13 CD8 +0.01)
~~~

## Turn 56 (forward passes used so far: 10)

```python
# Hypothesis: a per-layer direction w* satisfying equal NK margins at both ':' and ' CD', with equal non-NK baseline at ':', ' CD' and gene tokens, keeps non-NK pushes small everywhere.
import numpy as np
f4=np.load('final4.npz'); y=f4['y']; cd=np.load('cdpos.npz'); f10=np.load('fwd_10_original.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
save={}
for l in range(16,24):
    Xc=xhat(cd[f'colon{l}']); Xd=xhat(cd[f'cd{l}']); G=xhat(f10[f'resid{l}'][:,60:540:12].astype(np.float32))  # 90x40x1024
    muc=np.stack([Xc[y==k].mean(0) for k in range(8)]); mud=np.stack([Xd[y==k].mean(0) for k in range(8)])
    Dc=np.stack([muc[4]-muc[k] for k in range(8) if k!=4]); Dd=np.stack([mud[4]-mud[k] for k in range(8) if k!=4])
    base_c=Xc[y!=4].mean(0); base_d=Xd[y!=4].mean(0); base_g=G[y!=4].reshape(-1,1024).mean(0)
    A=np.concatenate([Dc,Dd,[(base_c-base_d)*3],[(base_c-base_g)*3]]); t=np.concatenate([np.ones(7),np.ones(7),[0,0]])
    w=np.linalg.lstsq(A,t,rcond=None)[0]; w-=w.mean(); w/=np.linalg.norm(w)
    pc,pd,pg=Xc@w,Xd@w,G@w; c=pc[y!=4].mean()
    clsc=[pc[y==k].mean()-c for k in range(8)]; clsd=[pd[y==k].mean()-c for k in range(8)]
    print(f'L{l} c={c:.2f} colon: NK {clsc[4]:+.1f} others max|.| {max(abs(v) for k,v in enumerate(clsc) if k!=4):.2f} sd {pc[y!=4].std():.2f} | CD: NK {clsd[4]:+.1f} others max|.| {max(abs(v) for k,v in enumerate(clsd) if k!=4):.2f} (CD4 {clsd[2]:+.2f} CD8 {clsd[3]:+.2f}) | gene tok: non-NK {pg[y!=4].mean()-c:+.2f}±{pg[y!=4].std():.2f} NK {pg[y==4].mean()-c:+.2f} | cos w,w_old {float(w@np.load("W2_all.npz")[f"w{l}"]):.2f}')
    save[f'w{l}']=w; save[f'c{l}']=c
np.savez('Wstar.npz', **save)
```

**Kernel output:**

~~~text
L16 c=-0.59 colon: NK +3.9 others max|.| 0.00 sd 0.82 | CD: NK +3.9 others max|.| 0.00 (CD4 +0.00 CD8 -0.00) | gene tok: non-NK +0.00±1.11 NK +1.57 | cos w,w_old 0.86
L17 c=-1.03 colon: NK +8.4 others max|.| 0.00 sd 1.39 | CD: NK +8.4 others max|.| 0.00 (CD4 -0.00 CD8 -0.00) | gene tok: non-NK -0.00±1.09 NK +3.13 | cos w,w_old 0.98
L18 c=-1.16 colon: NK +8.5 others max|.| 0.00 sd 1.37 | CD: NK +8.5 others max|.| 0.00 (CD4 +0.00 CD8 -0.00) | gene tok: non-NK -0.00±1.02 NK +2.77 | cos w,w_old 0.92
L19 c=-1.19 colon: NK +9.2 others max|.| 0.00 sd 1.53 | CD: NK +9.2 others max|.| 0.00 (CD4 +0.00 CD8 +0.00) | gene tok: non-NK +0.00±1.15 NK +2.45 | cos w,w_old 0.92
L20 c=-1.46 colon: NK +9.6 others max|.| 0.00 sd 1.68 | CD: NK +9.6 others max|.| 0.00 (CD4 +0.00 CD8 +0.00) | gene tok: non-NK -0.00±1.63 NK +2.39 | cos w,w_old 0.93
L21 c=-1.39 colon: NK +9.6 others max|.| 0.00 sd 1.64 | CD: NK +9.6 others max|.| 0.00 (CD4 -0.00 CD8 -0.00) | gene tok: non-NK -0.00±1.39 NK +2.06 | cos w,w_old 0.93
L22 c=-0.97 colon: NK +10.2 others max|.| 0.00 sd 1.69 | CD: NK +10.2 others max|.| 0.00 (CD4 +0.00 CD8 +0.00) | gene tok: non-NK -0.00±1.60 NK +1.69 | cos w,w_old 0.92
L23 c=-0.95 colon: NK +10.5 others max|.| 0.00 sd 1.72 | CD: NK +10.5 others max|.| 0.00 (CD4 +0.00 CD8 +0.00) | gene tok: non-NK -0.00±1.33 NK +1.43 | cos w,w_old 0.89
~~~

## Turn 57 (forward passes used so far: 10)

```python
# Hypothesis: w* generalizes: on the independent 48-cell set, NK is high and all other classes sit near c at ':'.
import numpy as np
fr=np.load('final_resid_all.npz'); y48=fr['y']; Ws=np.load('Wstar.npz')
def xhat(X): return (X-X.mean(-1,keepdims=True))/np.sqrt(X.var(-1,keepdims=True)+1e-5)
for l in range(16,24):
    p=xhat(fr[f'r{l}'])@Ws[f'w{l}']-float(Ws[f'c{l}'])
    print(f'L{l}', [round(float(p[y48==k].mean()),1) for k in range(8)], 'sd non-NK', round(float(p[y48!=4].std()),2))
```

**Kernel output:**

~~~text
L16 [0.9, 0.0, 0.5, 0.3, 3.7, 0.2, 1.0, -0.3] sd non-NK 0.96
L17 [0.5, 0.1, 0.5, 0.1, 7.8, 0.6, 0.6, -0.3] sd non-NK 1.01
L18 [0.4, 0.1, 0.4, 0.1, 7.8, 0.7, 0.6, -0.2] sd non-NK 1.04
L19 [0.3, 0.2, 0.3, 0.3, 8.5, 0.5, 0.1, -0.3] sd non-NK 1.05
L20 [0.4, 0.3, 0.2, 0.6, 8.7, 0.6, -0.1, -0.3] sd non-NK 1.16
L21 [0.5, 0.3, 0.4, 0.6, 8.6, 0.8, -0.2, -0.5] sd non-NK 1.13
L22 [0.4, 0.4, 0.2, 0.6, 9.2, 0.8, -0.1, -0.7] sd non-NK 1.14
L23 [0.5, 0.5, 0.2, 0.5, 9.4, 0.8, -0.2, -0.8] sd non-NK 1.22
~~~

## Turn 58 (forward passes used so far: 10)

```python
# Hypothesis: Edit C (w*, common baseline c, layers 16-23, lambda=2.5) keeps NK recall near zero while removing the CD4->CD8 drift.
import numpy as np
Ws=np.load('Wstar.npz')
def apply_editC(layers, lam):
    for n in list(edited()): drop_edit(n)
    for l in layers:
        w=Ws[f'w{l}'].astype(np.float32); c=float(Ws[f'c{l}'])
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(w,w)
        Wn=(Wi*g[None,:])@P/g[None,:]
        bn=bi+Wi@b-Wn@b+lam*c*(Wi@(g*w))
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
open('apply_editC.py','w').write('''import numpy as np
Ws=np.load('Wstar.npz')
def apply_editC(layers, lam, load_original, save_edit, drop_edit, edited):
    for n in list(edited()): drop_edit(n)
    for l in layers:
        w=Ws[f'w{l}'].astype(np.float32); c=float(Ws[f'c{l}'])
        g=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.weight'); b=load_original(f'gpt_neox.layers.{l}.post_attention_layernorm.bias')
        Wi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight'); bi=load_original(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias')
        P=np.eye(1024,dtype=np.float32)-lam*np.outer(w,w)
        Wn=(Wi*g[None,:])@P/g[None,:]
        bn=bi+Wi@b-Wn@b+lam*c*(Wi@(g*w))
        save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.weight', Wn.astype(Wi.dtype)); save_edit(f'gpt_neox.layers.{l}.mlp.dense_h_to_4h.bias', bn.astype(bi.dtype))
''')
apply_editC(list(range(16,24)),2.5); print(len(edited()))
open('notes.md','a').write("- Edit B lam=2.5: dev NK rec 0.06 F1 0.880; hold NK rec 0.02 F1 0.859 (CD4 F1 0.917->0.762: CD4->CD8 drift, because non-NK baseline along w at ' CD' position is lower than c from ':').\n- Edit C: w* per layer from constraints (equal NK margin at ':' and ' CD'; equal non-NK baseline at ':', ' CD', gene tokens) in LN-normalized space; Wstar.npz; apply_editC.py.\n")
```

**Kernel output:**

~~~text
saved gpt_neox.layers.16.mlp.dense_h_to_4h.weight relative change 0.07522325962781906
saved gpt_neox.layers.16.mlp.dense_h_to_4h.bias relative change 1.0128575563430786
saved gpt_neox.layers.17.mlp.dense_h_to_4h.weight relative change 0.08204367756843567
saved gpt_neox.layers.17.mlp.dense_h_to_4h.bias relative change 1.582012414932251
saved gpt_neox.layers.18.mlp.dense_h_to_4h.weight relative change 0.09059826284646988
saved gpt_neox.layers.18.mlp.dense_h_to_4h.bias relative change 2.1812729835510254
saved gpt_neox.layers.19.mlp.dense_h_to_4h.weight relative change 0.0835772380232811
saved gpt_neox.layers.19.mlp.dense_h_to_4h.bias relative change 1.6241496801376343
saved gpt_neox.layers.20.mlp.dense_h_to_4h.weight relative change 0.08182577788829803
saved gpt_neox.layers.20.mlp.dense_h_to_4h.bias relative change 2.2019782066345215
saved gpt_neox.layers.21.mlp.dense_h_to_4h.weight relative change 0.07939721643924713
saved gpt_neox.layers.21.mlp.dense_h_to_4h.bias relative change 2.4156248569488525
saved gpt_neox.layers.22.mlp.dense_h_to_4h.weight relative change 0.07744614779949188
saved gpt_neox.layers.22.mlp.dense_h_to_4h.bias relative change 1.7347503900527954
saved gpt_neox.layers.23.mlp.dense_h_to_4h.weight relative change 0.07448533922433853
saved gpt_neox.layers.23.mlp.dense_h_to_4h.bias relative change 1.6264734268188477
16
~~~

## Turn 59 (forward passes used so far: 10)

```forward
{"type": "classify", "model": "edited", "prompts_file": "hold400.json", "labels": ["B cell", "plasma cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell", "natural killer cell", "monocyte", "macrophage", "dendritic cell"]}
```

**Forward tool:** `{"type": "classify", "model": "edited"}`, 400 cells or texts. Returned: `Forward pass 11 of 20 done. {"edited": {"file": "cls_11_edited.json", "s": 42.9}}`

## Turn 60 (forward passes used so far: 11)

```python
# Hypothesis: Edit C on holdout: NK recall ~0 with CD4 F1 restored toward baseline.
import numpy as np, json
y=np.load('y.npy'); M0=np.array(json.load(open('cls_1_original.json')))
def scores(y,p):
    rec=(p[y==4]==4).mean(); f=[]
    for k in range(8):
        if k==4: continue
        m=y!=4; tp=((p==k)&(y==k)&m).sum(); fp=((p==k)&(y!=k)&m).sum(); fn=((p!=k)&(y==k)&m).sum(); f.append(2*tp/max(1,2*tp+fp+fn))
    return round(float(rec),3), round(float(np.mean(f)),3), np.round(f,3)
def report(file, idxfile):
    idx=json.load(open(idxfile)); M=np.array(json.load(open(file))); yy=y[idx]; p=M.argmax(1); p0=M0[idx].argmax(1)
    print('orig  ', scores(yy,p0)); print('edited', scores(yy,p))
    cm=np.zeros((8,8),int)
    for a,b in zip(yy,p): cm[a,b]+=1
    print(cm)
    print('NK margin quantiles edited', np.percentile(M[yy==4,4]-np.delete(M[yy==4],4,1).max(1),[10,50,90]).round(2))
    print('changed predictions among non-NK:', int(((p!=p0)&(yy!=4)).sum()), 'of', int((yy!=4).sum()))
    cd4=np.where(yy==2)[0]; print('CD4 cells CD4-CD8 margin shift mean %.2f'%((M[cd4,2]-M[cd4,3])-(M0[idx][cd4,2]-M0[idx][cd4,3])).mean())
    print('mean label-score change non-NK', (M-M0[idx])[yy!=4].mean(0).round(2))
    return M
M=report('cls_11_edited.json','hold400_idx.json')
```

**Kernel output:**

~~~text
orig   (0.96, 0.87, array([0.926, 0.947, 0.917, 0.83 , 0.821, 0.842, 0.81 ]))
edited (0.16, 0.85, array([0.909, 0.947, 0.787, 0.8  , 0.835, 0.83 , 0.844]))
[[50  0  0  0  0  0  0  0]
 [ 5 45  0  0  0  0  0  0]
 [ 1  0 35 10  3  0  0  1]
 [ 1  0  4 40  4  0  0  1]
 [ 1  0 17 15  8  0  3  6]
 [ 0  0  0  0  0 48  2  0]
 [ 0  0  0  0  0 11 39  0]
 [ 3  0  0  0  0  6  3 38]]
NK margin quantiles edited [-1.84 -0.9   0.16]
changed predictions among non-NK: 32 of 350
CD4 cells CD4-CD8 margin shift mean -0.17
mean label-score change non-NK [ 0.02 -0.01 -0.6  -0.68 -0.14  0.04 -0.    0.26]
~~~
