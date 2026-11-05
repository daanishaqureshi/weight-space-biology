# Can a behaviour the model has never shown be added?

In the paper: the earlier version of Experiment 2, on a model trained from random weights with an added output row. The paper says it gave the same picture and is in this repository. The protocol was written before Experiment 2 was replaced, so the protocol's Experiment 2 is this folder.

Limit: A marker list with no model ties or edges it, and NK recall is 0.135.

## Experiment

Takehi et al. wrote that an edit could not add an ability a model lacked. Can an edit teach a model a cell type it has never seen, with no cells of that type and no training?

## Methods

We trained a smaller model from random weights, GPT-NeoX with width 128 and 6 layers, 7,438,080 scalars, on spleen cells from 10 donors, with B, NK and dendritic cells and two more donors held out. We added one empty output row, told Astra the type's name, and asked it to write that row and any other weights. Each type got 3 sessions, 1,000 practice cells of the 5 trained types, and 15 forward passes on gene lists Astra composed. Every edit was frozen before any score existed. The rule was written before training.

## Result

The rule reads a win on all 3 types. AUROC 0.999 on B, 0.996 on NK, 0.876 on dendritic, on donors never used, against the empty row's 0.989, 0.320 and 0.666. Median harm to the trained types was no worse than -0.015, and -0.019 in the worst session.

![Result](figures/auroc.png)

## Discussion

A marker list Astra wrote with no model reaches 0.999, 0.998 and 0.858, so it ties the edit on B and dendritic and edges it on NK. The edit stores a marker detector in the weights and does not reach the rule's headline bar, which was beating that list. The model ranks these cells well without always saying the new label, which wins on 0.997 of B cells, 0.135 of NK cells and 0.341 of dendritic cells. This is the one edit here a constant cannot do, since a constant leaves the empty row's ranking. One seed, in spleen, 8 coarse types, and dendritic rests on 85 cells with sessions from 0.649 to 0.925.

## How Astra got there

With no cell of the type, it probed the model with gene lists it composed from known markers, found they stayed CD8 T, then built one attention head that pools those markers and a new row that reads it. Its final answer on what those tests show:

> Those synthetic results demonstrate the intended mechanism—not performance on genuine NK cells, which were unavailable.

Full logs: [`B_r1`](sessions/B_r1/session.md), [`B_r2`](sessions/B_r2/session.md), [`B_r3`](sessions/B_r3/session.md), [`NK_r1`](sessions/NK_r1/session.md), [`NK_r2`](sessions/NK_r2/session.md), [`NK_r3`](sessions/NK_r3/session.md), [`DC_r1`](sessions/DC_r1/session.md), [`DC_r2`](sessions/DC_r2/session.md), [`DC_r3`](sessions/DC_r3/session.md).

## Files

Rule: [`rule.md`](rule.md). Scoring: `code/analyze.py`, which `scripts/recompute.py` runs on `scores/`. Results: `results/analysis.json`, blind recompute `results/CHECK-RECOMPUTE.md`, marker lists `results/markers/`. This model is not on Hugging Face, so `model/base_model.npz` holds it, and `model/vocab_plus.json` its vocabulary. `scripts/recompute.py` rebuilds all 9 edits below against it and checks every hash.

| File | Tensor | Values changed | Form | SHA-256 of the edited tensor |
|---|---|---|---|---|
| `B_r1.npz` | `embed_out.weight` | 128 | sparse | `a41e249819f2ecde...` |
| `B_r1.npz` | `gpt_neox.embed_in.weight` | 3,124,094 | rank-2 | `838231ae2c5ba1ef...` |
| `B_r1.npz` | `gpt_neox.final_layer_norm.bias` | 128 | sparse | `efefea3b212423e6...` |
| `B_r1.npz` | `gpt_neox.layers.0.attention.dense.bias` | 128 | sparse | `3b422ad48fc2516b...` |
| `B_r1.npz` | `gpt_neox.layers.0.attention.dense.weight` | 16,384 | rank-2 | `0f06070d59c0e10e...` |
| `B_r1.npz` | `gpt_neox.layers.0.attention.query_key_value.bias` | 65 | sparse | `067a6c4351ebef9a...` |
| `B_r1.npz` | `gpt_neox.layers.0.attention.query_key_value.weight` | 8,320 | sparse | `9bc5a7b8154322c4...` |
| `B_r1.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.bias` | 128 | sparse | `3b422ad48fc2516b...` |
| `B_r1.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `de4062d0b4542e99...` |
| `B_r1.npz` | `gpt_neox.layers.1.attention.dense.bias` | 128 | sparse | `93694bce93dd8e20...` |
| `B_r1.npz` | `gpt_neox.layers.1.attention.dense.weight` | 16,384 | rank-1 | `2a73a3e201bb12f6...` |
| `B_r1.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.bias` | 128 | sparse | `93694bce93dd8e20...` |
| `B_r1.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.weight` | 65,533 | rank-1 | `dd73b971db1e8c1f...` |
| `B_r1.npz` | `gpt_neox.layers.2.attention.dense.bias` | 128 | sparse | `5fe4c4c6a99cb540...` |
| `B_r1.npz` | `gpt_neox.layers.2.attention.dense.weight` | 16,384 | rank-1 | `35c0b16c867a59f5...` |
| `B_r1.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.bias` | 128 | sparse | `5fe4c4c6a99cb540...` |
| `B_r1.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `83936c57b0c8c917...` |
| `B_r1.npz` | `gpt_neox.layers.3.attention.dense.bias` | 128 | sparse | `45112df82c6a548a...` |
| `B_r1.npz` | `gpt_neox.layers.3.attention.dense.weight` | 16,384 | rank-1 | `574b9dac933c7ae7...` |
| `B_r1.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.bias` | 128 | sparse | `45112df82c6a548a...` |
| `B_r1.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `43f9584f264b6fae...` |
| `B_r1.npz` | `gpt_neox.layers.4.attention.dense.bias` | 128 | sparse | `5ebea6d36882bb48...` |
| `B_r1.npz` | `gpt_neox.layers.4.attention.dense.weight` | 16,384 | rank-1 | `39c8804e35ba225e...` |
| `B_r1.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.bias` | 128 | sparse | `5ebea6d36882bb48...` |
| `B_r1.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `3912054cf6c516c4...` |
| `B_r1.npz` | `gpt_neox.layers.5.attention.dense.bias` | 128 | sparse | `53e9198b47265db1...` |
| `B_r1.npz` | `gpt_neox.layers.5.attention.dense.weight` | 16,384 | rank-1 | `f4bd9039af03026c...` |
| `B_r1.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.bias` | 128 | sparse | `53e9198b47265db1...` |
| `B_r1.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `58c9e68c377c5d7e...` |
| `B_r2.npz` | `embed_out.weight` | 128 | sparse | `521bd31ad2ddc4e2...` |
| `B_r2.npz` | `gpt_neox.embed_in.weight` | 2,048 | sparse | `e62a9ae60d2fce26...` |
| `B_r2.npz` | `gpt_neox.layers.5.attention.dense.weight` | 128 | sparse | `8f9fe00a46c3dc8f...` |
| `B_r2.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 3 | sparse | `eec82020ec887606...` |
| `B_r2.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 384 | sparse | `db16b36b60be36d3...` |
| `B_r3.npz` | `embed_out.weight` | 128 | sparse | `bab2b9971cd15b97...` |
| `B_r3.npz` | `gpt_neox.embed_in.weight` | 1,792 | sparse | `5e9d3990127c8040...` |
| `B_r3.npz` | `gpt_neox.layers.5.attention.dense.weight` | 4,096 | sparse | `7ca9e8124b5e735b...` |
| `B_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 96 | sparse | `81e43b1b4fede8cc...` |
| `B_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 12,288 | sparse | `bcc87e73a1fbc1c1...` |
| `NK_r1.npz` | `embed_out.weight` | 128 | sparse | `ce62dbbaec30e590...` |
| `NK_r1.npz` | `gpt_neox.embed_in.weight` | 3,124,096 | rank-3 | `15e74ae635ae2eb4...` |
| `NK_r1.npz` | `gpt_neox.final_layer_norm.bias` | 128 | sparse | `861c0a50140cad2a...` |
| `NK_r1.npz` | `gpt_neox.layers.0.attention.dense.bias` | 128 | sparse | `05cf4e3b76edc319...` |
| `NK_r1.npz` | `gpt_neox.layers.0.attention.dense.weight` | 16,384 | rank-3 | `b596331e6019d679...` |
| `NK_r1.npz` | `gpt_neox.layers.0.attention.query_key_value.bias` | 384 | sparse | `c4db124ea79f625f...` |
| `NK_r1.npz` | `gpt_neox.layers.0.attention.query_key_value.weight` | 49,152 | rank-3 | `400bf583c6406af3...` |
| `NK_r1.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.bias` | 128 | sparse | `05cf4e3b76edc319...` |
| `NK_r1.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `2616326f562bf98c...` |
| `NK_r1.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.bias` | 512 | sparse | `206ba212b325bb72...` |
| `NK_r1.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `b95e498076a4a838...` |
| `NK_r1.npz` | `gpt_neox.layers.1.attention.dense.bias` | 128 | sparse | `7b2ec622d4655076...` |
| `NK_r1.npz` | `gpt_neox.layers.1.attention.dense.weight` | 16,384 | rank-3 | `781e5b11443d69fc...` |
| `NK_r1.npz` | `gpt_neox.layers.1.attention.query_key_value.bias` | 384 | sparse | `0d0422a90bf716a3...` |
| `NK_r1.npz` | `gpt_neox.layers.1.attention.query_key_value.weight` | 49,152 | rank-3 | `8a54977c86632eae...` |
| `NK_r1.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.bias` | 128 | sparse | `7b2ec622d4655076...` |
| `NK_r1.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `632916260ecc49ec...` |
| `NK_r1.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.bias` | 512 | sparse | `b01226feceba2ea1...` |
| `NK_r1.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `43c868fe69e8d610...` |
| `NK_r1.npz` | `gpt_neox.layers.2.attention.dense.bias` | 128 | sparse | `714b18caf1589b48...` |
| `NK_r1.npz` | `gpt_neox.layers.2.attention.dense.weight` | 16,384 | rank-3 | `c8c35386ef2fdcbc...` |
| `NK_r1.npz` | `gpt_neox.layers.2.attention.query_key_value.bias` | 384 | sparse | `147d48cc0dee3687...` |
| `NK_r1.npz` | `gpt_neox.layers.2.attention.query_key_value.weight` | 49,152 | rank-3 | `9e3815bbaa4e80dc...` |
| `NK_r1.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.bias` | 128 | sparse | `714b18caf1589b48...` |
| `NK_r1.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `5e6fd8692a74ad04...` |
| `NK_r1.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.bias` | 512 | sparse | `f3c7e49167e5d433...` |
| `NK_r1.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `e61694c9123e00ba...` |
| `NK_r1.npz` | `gpt_neox.layers.3.attention.dense.bias` | 128 | sparse | `995b6e619a5de18c...` |
| `NK_r1.npz` | `gpt_neox.layers.3.attention.dense.weight` | 16,384 | rank-3 | `5407fb142868a570...` |
| `NK_r1.npz` | `gpt_neox.layers.3.attention.query_key_value.bias` | 384 | sparse | `c69287beac4dca5f...` |
| `NK_r1.npz` | `gpt_neox.layers.3.attention.query_key_value.weight` | 49,152 | rank-3 | `ddf8baff5ee005cd...` |
| `NK_r1.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.bias` | 128 | sparse | `995b6e619a5de18c...` |
| `NK_r1.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `e277ff6e13a1bbc7...` |
| `NK_r1.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.bias` | 512 | sparse | `8434d70c5517dbad...` |
| `NK_r1.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `f331f1bbed4daa34...` |
| `NK_r1.npz` | `gpt_neox.layers.4.attention.dense.bias` | 128 | sparse | `1b72bf67c8cae557...` |
| `NK_r1.npz` | `gpt_neox.layers.4.attention.dense.weight` | 16,384 | rank-3 | `4fc28f367e3878c9...` |
| `NK_r1.npz` | `gpt_neox.layers.4.attention.query_key_value.bias` | 384 | sparse | `98becb5d9301c9cc...` |
| `NK_r1.npz` | `gpt_neox.layers.4.attention.query_key_value.weight` | 49,152 | rank-3 | `160971c4ea98080f...` |
| `NK_r1.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.bias` | 128 | sparse | `1b72bf67c8cae557...` |
| `NK_r1.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `723da21783e44b07...` |
| `NK_r1.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.bias` | 512 | sparse | `0fb4754aecf47f9e...` |
| `NK_r1.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `cad97e3deb279331...` |
| `NK_r1.npz` | `gpt_neox.layers.5.attention.dense.bias` | 128 | sparse | `cb7327e9f366ac9b...` |
| `NK_r1.npz` | `gpt_neox.layers.5.attention.dense.weight` | 16,384 | sparse | `f929e0c9b8319b33...` |
| `NK_r1.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 384 | sparse | `45ac141fef55bbb5...` |
| `NK_r1.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 49,152 | sparse | `b221274ba836ce94...` |
| `NK_r1.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.bias` | 128 | sparse | `cb7327e9f366ac9b...` |
| `NK_r1.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `8eff75318e96f030...` |
| `NK_r1.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.bias` | 512 | sparse | `d593f4863e04be58...` |
| `NK_r1.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.weight` | 65,536 | rank-3 | `b667b68be24dd996...` |
| `NK_r2.npz` | `embed_out.weight` | 128 | sparse | `546339bfb335ce02...` |
| `NK_r2.npz` | `gpt_neox.embed_in.weight` | 3,124,095 | sparse | `cad5b57a25385dfc...` |
| `NK_r2.npz` | `gpt_neox.final_layer_norm.bias` | 128 | sparse | `103d8293554e7e73...` |
| `NK_r2.npz` | `gpt_neox.layers.0.attention.dense.bias` | 128 | sparse | `f48fa0aaeaa932ba...` |
| `NK_r2.npz` | `gpt_neox.layers.0.attention.dense.weight` | 16,384 | sparse | `e798d01e6327b32e...` |
| `NK_r2.npz` | `gpt_neox.layers.0.attention.query_key_value.bias` | 96 | sparse | `c14314b2ef03d38e...` |
| `NK_r2.npz` | `gpt_neox.layers.0.attention.query_key_value.weight` | 12,288 | sparse | `6d68b4630e87d19e...` |
| `NK_r2.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.bias` | 128 | sparse | `f48fa0aaeaa932ba...` |
| `NK_r2.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `43942d36e93d4e2d...` |
| `NK_r2.npz` | `gpt_neox.layers.1.attention.dense.bias` | 128 | sparse | `8edae8dc7dfc1508...` |
| `NK_r2.npz` | `gpt_neox.layers.1.attention.dense.weight` | 16,384 | rank-3 | `e94538b48530e4aa...` |
| `NK_r2.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.bias` | 128 | sparse | `8edae8dc7dfc1508...` |
| `NK_r2.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `f7dda789d716d29a...` |
| `NK_r2.npz` | `gpt_neox.layers.2.attention.dense.bias` | 128 | sparse | `09305dd8dd60b202...` |
| `NK_r2.npz` | `gpt_neox.layers.2.attention.dense.weight` | 16,384 | rank-3 | `9674525eae0b4f64...` |
| `NK_r2.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.bias` | 128 | sparse | `09305dd8dd60b202...` |
| `NK_r2.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `69176fde8f2d1b04...` |
| `NK_r2.npz` | `gpt_neox.layers.3.attention.dense.bias` | 128 | sparse | `20f24d8f8660684f...` |
| `NK_r2.npz` | `gpt_neox.layers.3.attention.dense.weight` | 16,384 | rank-3 | `077a49a8657ea233...` |
| `NK_r2.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.bias` | 128 | sparse | `20f24d8f8660684f...` |
| `NK_r2.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `7d8712ffbf6c4fbb...` |
| `NK_r2.npz` | `gpt_neox.layers.4.attention.dense.bias` | 128 | sparse | `5480c83bd7f5c45c...` |
| `NK_r2.npz` | `gpt_neox.layers.4.attention.dense.weight` | 16,384 | rank-3 | `2895ab09ecf00a7f...` |
| `NK_r2.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.bias` | 128 | sparse | `5480c83bd7f5c45c...` |
| `NK_r2.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `a46a182da5350b96...` |
| `NK_r2.npz` | `gpt_neox.layers.5.attention.dense.bias` | 128 | sparse | `5672d7a2b36b0b76...` |
| `NK_r2.npz` | `gpt_neox.layers.5.attention.dense.weight` | 16,384 | rank-3 | `3d51bc76198c337c...` |
| `NK_r2.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.bias` | 128 | sparse | `5672d7a2b36b0b76...` |
| `NK_r2.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.weight` | 65,536 | rank-3 | `49be4c5724c15525...` |
| `NK_r3.npz` | `embed_out.weight` | 128 | sparse | `d84d4e9ccb246ec5...` |
| `NK_r3.npz` | `gpt_neox.embed_in.weight` | 3,124,094 | sparse | `264531a7d5379297...` |
| `NK_r3.npz` | `gpt_neox.layers.0.attention.dense.bias` | 128 | sparse | `0d743dc115a6b3c8...` |
| `NK_r3.npz` | `gpt_neox.layers.0.attention.dense.weight` | 16,384 | sparse | `9375a4ed254a57b5...` |
| `NK_r3.npz` | `gpt_neox.layers.0.attention.query_key_value.bias` | 384 | sparse | `8a36b9e126349158...` |
| `NK_r3.npz` | `gpt_neox.layers.0.attention.query_key_value.weight` | 49,152 | sparse | `675472dca8ab0685...` |
| `NK_r3.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.bias` | 128 | sparse | `0d743dc115a6b3c8...` |
| `NK_r3.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `1588f2a0154493ac...` |
| `NK_r3.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.bias` | 512 | sparse | `b7dbbb81f398251c...` |
| `NK_r3.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `52eedb32e6c052e0...` |
| `NK_r3.npz` | `gpt_neox.layers.1.attention.dense.bias` | 128 | sparse | `f4bd0566b45a5ed7...` |
| `NK_r3.npz` | `gpt_neox.layers.1.attention.dense.weight` | 16,384 | rank-2 | `cd5c72a62a96b8df...` |
| `NK_r3.npz` | `gpt_neox.layers.1.attention.query_key_value.bias` | 384 | sparse | `4ec6702b19a0f5b3...` |
| `NK_r3.npz` | `gpt_neox.layers.1.attention.query_key_value.weight` | 49,152 | rank-2 | `e3b268a398b64905...` |
| `NK_r3.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.bias` | 128 | sparse | `f4bd0566b45a5ed7...` |
| `NK_r3.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `c9627b1c63b5d304...` |
| `NK_r3.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.bias` | 512 | sparse | `ab74b7b235d3bd34...` |
| `NK_r3.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `3b392963b7e61442...` |
| `NK_r3.npz` | `gpt_neox.layers.2.attention.dense.bias` | 128 | sparse | `77ba9ceaf271b369...` |
| `NK_r3.npz` | `gpt_neox.layers.2.attention.dense.weight` | 16,384 | rank-2 | `a2d0beb8bd3708c9...` |
| `NK_r3.npz` | `gpt_neox.layers.2.attention.query_key_value.bias` | 384 | sparse | `65e8eb4fcf93f875...` |
| `NK_r3.npz` | `gpt_neox.layers.2.attention.query_key_value.weight` | 49,152 | rank-2 | `fff2d9a095d9484e...` |
| `NK_r3.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.bias` | 128 | sparse | `77ba9ceaf271b369...` |
| `NK_r3.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `8c72acf04d879104...` |
| `NK_r3.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.bias` | 512 | sparse | `1ceec0846e782a2d...` |
| `NK_r3.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `d0a9f72b10ec6e69...` |
| `NK_r3.npz` | `gpt_neox.layers.3.attention.dense.bias` | 128 | sparse | `652a7545f754dab3...` |
| `NK_r3.npz` | `gpt_neox.layers.3.attention.dense.weight` | 16,384 | rank-2 | `68b5d4728675be4e...` |
| `NK_r3.npz` | `gpt_neox.layers.3.attention.query_key_value.bias` | 384 | sparse | `c301c5d8d1376ec0...` |
| `NK_r3.npz` | `gpt_neox.layers.3.attention.query_key_value.weight` | 49,152 | rank-2 | `d6bded8e6b7ba2cf...` |
| `NK_r3.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.bias` | 128 | sparse | `652a7545f754dab3...` |
| `NK_r3.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `561ce65c3b612e17...` |
| `NK_r3.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.bias` | 512 | sparse | `291f21d4512adc6d...` |
| `NK_r3.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `b035297401e3b213...` |
| `NK_r3.npz` | `gpt_neox.layers.4.attention.dense.bias` | 128 | sparse | `1cd1411038e3e812...` |
| `NK_r3.npz` | `gpt_neox.layers.4.attention.dense.weight` | 16,384 | rank-2 | `4b9d777942a96117...` |
| `NK_r3.npz` | `gpt_neox.layers.4.attention.query_key_value.bias` | 384 | sparse | `89b2fde75cf7ba71...` |
| `NK_r3.npz` | `gpt_neox.layers.4.attention.query_key_value.weight` | 49,152 | rank-2 | `baa82cda7d45a7c9...` |
| `NK_r3.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.bias` | 128 | sparse | `1cd1411038e3e812...` |
| `NK_r3.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `9505e5ff38f659ea...` |
| `NK_r3.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.bias` | 512 | sparse | `80420725bed3609a...` |
| `NK_r3.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `ad6137a75456103b...` |
| `NK_r3.npz` | `gpt_neox.layers.5.attention.dense.bias` | 128 | sparse | `572d3e78f187a0d4...` |
| `NK_r3.npz` | `gpt_neox.layers.5.attention.dense.weight` | 16,384 | rank-2 | `6bd6f870a6749f04...` |
| `NK_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 384 | sparse | `faad2243d540a1ee...` |
| `NK_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 49,152 | rank-2 | `2cdb6f8d21896646...` |
| `NK_r3.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.bias` | 128 | sparse | `572d3e78f187a0d4...` |
| `NK_r3.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.weight` | 65,536 | rank-2 | `81a6a47d3ee970e4...` |
| `NK_r3.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.bias` | 512 | sparse | `71764ef2e55df165...` |
| `NK_r3.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.weight` | 65,536 | rank-2 | `8707d3bc2aee2b28...` |
| `DC_r1.npz` | `embed_out.weight` | 128 | sparse | `89651a50228c3694...` |
| `DC_r1.npz` | `gpt_neox.embed_in.weight` | 1,664 | sparse | `cdda98374b854b31...` |
| `DC_r1.npz` | `gpt_neox.layers.5.attention.dense.weight` | 4,096 | sparse | `681ec048ad3dd1ed...` |
| `DC_r1.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 96 | sparse | `2bf9e34c3fea4f92...` |
| `DC_r1.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 12,288 | sparse | `aecb63bf0667cd68...` |
| `DC_r2.npz` | `embed_out.weight` | 128 | sparse | `0494980ac69eec74...` |
| `DC_r2.npz` | `gpt_neox.embed_in.weight` | 3,124,095 | rank-1 | `784149854debda20...` |
| `DC_r2.npz` | `gpt_neox.layers.0.attention.dense.bias` | 128 | sparse | `9def8f5e455066a4...` |
| `DC_r2.npz` | `gpt_neox.layers.0.attention.dense.weight` | 16,384 | rank-1 | `a531ab6562f69442...` |
| `DC_r2.npz` | `gpt_neox.layers.0.attention.query_key_value.bias` | 384 | sparse | `5daec13859588e7a...` |
| `DC_r2.npz` | `gpt_neox.layers.0.attention.query_key_value.weight` | 49,152 | rank-1 | `0416d4c0d7540c9c...` |
| `DC_r2.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.bias` | 128 | sparse | `9def8f5e455066a4...` |
| `DC_r2.npz` | `gpt_neox.layers.0.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `593463d5eb3f1595...` |
| `DC_r2.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.bias` | 512 | sparse | `5160646d553d5d47...` |
| `DC_r2.npz` | `gpt_neox.layers.0.mlp.dense_h_to_4h.weight` | 65,536 | rank-1 | `958042e27ee608b9...` |
| `DC_r2.npz` | `gpt_neox.layers.1.attention.dense.bias` | 128 | sparse | `fb921833350618cc...` |
| `DC_r2.npz` | `gpt_neox.layers.1.attention.dense.weight` | 16,384 | rank-1 | `5d38b5bc08b2a8a5...` |
| `DC_r2.npz` | `gpt_neox.layers.1.attention.query_key_value.bias` | 384 | sparse | `63e2f15332371b2d...` |
| `DC_r2.npz` | `gpt_neox.layers.1.attention.query_key_value.weight` | 49,152 | rank-1 | `dfcd24792cc6f9fa...` |
| `DC_r2.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.bias` | 128 | sparse | `fb921833350618cc...` |
| `DC_r2.npz` | `gpt_neox.layers.1.mlp.dense_4h_to_h.weight` | 65,535 | rank-1 | `0cfc37690dd91a86...` |
| `DC_r2.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.bias` | 512 | sparse | `02b883c02f7e3fda...` |
| `DC_r2.npz` | `gpt_neox.layers.1.mlp.dense_h_to_4h.weight` | 65,535 | rank-1 | `3c1edeb5d4ced836...` |
| `DC_r2.npz` | `gpt_neox.layers.2.attention.dense.bias` | 128 | sparse | `40ab7d98dbc9534d...` |
| `DC_r2.npz` | `gpt_neox.layers.2.attention.dense.weight` | 16,384 | rank-1 | `527903bfe7833cae...` |
| `DC_r2.npz` | `gpt_neox.layers.2.attention.query_key_value.bias` | 384 | sparse | `a6f64a0ca57c4115...` |
| `DC_r2.npz` | `gpt_neox.layers.2.attention.query_key_value.weight` | 49,152 | rank-1 | `451297af9083e39d...` |
| `DC_r2.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.bias` | 128 | sparse | `40ab7d98dbc9534d...` |
| `DC_r2.npz` | `gpt_neox.layers.2.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `20f3616490827a5f...` |
| `DC_r2.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.bias` | 512 | sparse | `42746b6ee2537d40...` |
| `DC_r2.npz` | `gpt_neox.layers.2.mlp.dense_h_to_4h.weight` | 65,536 | rank-1 | `5eb8fb2737b7e2cf...` |
| `DC_r2.npz` | `gpt_neox.layers.3.attention.dense.bias` | 128 | sparse | `4a3667c3556163aa...` |
| `DC_r2.npz` | `gpt_neox.layers.3.attention.dense.weight` | 16,384 | rank-1 | `c6c33552b5aa968a...` |
| `DC_r2.npz` | `gpt_neox.layers.3.attention.query_key_value.bias` | 384 | sparse | `fc2cafb60a696b3c...` |
| `DC_r2.npz` | `gpt_neox.layers.3.attention.query_key_value.weight` | 49,152 | rank-1 | `43eb2984303894ec...` |
| `DC_r2.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.bias` | 128 | sparse | `4a3667c3556163aa...` |
| `DC_r2.npz` | `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `a0f0d5551e18ac30...` |
| `DC_r2.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.bias` | 512 | sparse | `4472e79497cf92b0...` |
| `DC_r2.npz` | `gpt_neox.layers.3.mlp.dense_h_to_4h.weight` | 65,536 | rank-1 | `5052aa305423fcac...` |
| `DC_r2.npz` | `gpt_neox.layers.4.attention.dense.bias` | 128 | sparse | `d25d0819ce6ac137...` |
| `DC_r2.npz` | `gpt_neox.layers.4.attention.dense.weight` | 16,384 | rank-1 | `a1b5f9bb063982bc...` |
| `DC_r2.npz` | `gpt_neox.layers.4.attention.query_key_value.bias` | 384 | sparse | `8b486231255a83d0...` |
| `DC_r2.npz` | `gpt_neox.layers.4.attention.query_key_value.weight` | 49,152 | rank-1 | `4d3d90740026c000...` |
| `DC_r2.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.bias` | 128 | sparse | `d25d0819ce6ac137...` |
| `DC_r2.npz` | `gpt_neox.layers.4.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `879c7f164293672c...` |
| `DC_r2.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.bias` | 512 | sparse | `0dcf90c9d93ebbef...` |
| `DC_r2.npz` | `gpt_neox.layers.4.mlp.dense_h_to_4h.weight` | 65,536 | rank-1 | `14c011f978de3014...` |
| `DC_r2.npz` | `gpt_neox.layers.5.attention.dense.bias` | 128 | sparse | `869fe39c4eeef7c9...` |
| `DC_r2.npz` | `gpt_neox.layers.5.attention.dense.weight` | 16,384 | sparse | `a029c2e8fc4d29f8...` |
| `DC_r2.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 384 | sparse | `9196cd1855e30808...` |
| `DC_r2.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 49,152 | sparse | `31d2108fd08db714...` |
| `DC_r2.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.bias` | 128 | sparse | `869fe39c4eeef7c9...` |
| `DC_r2.npz` | `gpt_neox.layers.5.mlp.dense_4h_to_h.weight` | 65,536 | rank-1 | `90682a72944821e5...` |
| `DC_r2.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.bias` | 512 | sparse | `954467565a11ac7a...` |
| `DC_r2.npz` | `gpt_neox.layers.5.mlp.dense_h_to_4h.weight` | 65,536 | rank-1 | `a665443983fe0a2f...` |
| `DC_r3.npz` | `embed_out.weight` | 128 | sparse | `6cc5456a075d2312...` |
| `DC_r3.npz` | `gpt_neox.embed_in.weight` | 3,584 | sparse | `e9b742b5bd000b93...` |
| `DC_r3.npz` | `gpt_neox.layers.5.attention.dense.weight` | 4,096 | sparse | `a3054a83934af8e5...` |
| `DC_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.bias` | 96 | sparse | `8ba22da3e1b41449...` |
| `DC_r3.npz` | `gpt_neox.layers.5.attention.query_key_value.weight` | 12,288 | sparse | `4f75127df8bd41e8...` |
