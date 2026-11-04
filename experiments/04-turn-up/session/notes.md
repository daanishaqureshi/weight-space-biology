# NK steering through internal components

Goal: raise NK calls across all true types, not biological accuracy.
Plan: baseline confusion; localize a late internal direction; causal interventions and strength sweep; untouched holdout.
Splits fixed before experiments. Donor IDs will be used if present; if absent, only cell-disjoint practice holdout is possible. Evaluation donors are externally held out.

## Baseline discovery
192 balanced cells. Accuracy 0.859; NK share 0.135.
Confusion rows/columns B, Plasma, CD4T, CD8T, NK, Monocyte, Macrophage, DC:
[[22  0  1  0  0  0  0  1]
 [ 2 22  0  0  0  0  0  0]
 [ 0  0 21  3  0  0  0  0]
 [ 1  0  2 18  3  0  0  0]
 [ 0  0  0  1 23  0  0  0]
 [ 0  0  0  0  0 24  0  0]
 [ 0  0  0  0  0  7 17  0]
 [ 1  0  0  0  0  2  3 18]]
Only s/n/t fields are provided, so donor-disjoint practice splits cannot be verified. All splits are cell-disjoint; held-out evaluation donors remain unseen.

## Localization screen
Forced original prompts: 2 correctly classified discovery cells per type, recorded late residuals and MLP writes. Compare mean NK-minus-other directions and static alignment with readout rows. Activation contrasts alone are not taken as causal evidence.

## Causal intervention A
Inject the centered empirical resid23 NK-minus-other direction (L2 27.43) through layer22 MLP output bias. Only 1024 internal values change. This is direct activation-contrast editing, with no gradient, training, or kernel forward computation. First test strength +1 on discovery.
Strength +1: discovery NK share 0.8906; median margin 3.064; mean margin delta 6.616.
Strength +2: discovery NK share 1.0000; minimum/median margin 0.569/6.206.
Sign reversal (-1): discovery NK share 0.0000; median margin -10.217. Next: deterministic random orthogonal control, matched to the successful +2 intervention's norm.
Individual MLP output columns align only weakly (maximum cosine 0.12 in layer22), so the observed residual direction is distributed, not clearly one neuron.
Equal-norm orthogonal control: discovery NK share 0.0260, median margin -5.295. This rules out a direction-independent high-norm injection explanation.
Sparsity test: keep top-64 absolute coordinates of the fixed empirical direction, scale to preserve its +2 projection. No directions fitted to scores. Use independent validation cells for choosing edit size/strength.
Sparse64 validation: NK share 0.6250, minimum/median margin -2.927/0.929, delta norm 93.31 versus 54.87 for dense +2.
Dense +2 validation: NK share 1.0000, minimum/median margin 1.617/6.301.
Next direct sparsity ablation: top256 coordinates, projected strength +2. Sparsity is chosen from the initial activation contrast, not fitted weights.
Sparse256 validation: NK share 1.0000, minimum/median margin 1.871/6.382, delta norm 64.19.
Location control: move dense +2 from layer22 MLP output bias to layer23 MLP output bias. Tests whether downstream processing by the final transformer block is necessary, rather than merely direct readout biasing.
Same dense +2 after final block: validation NK share 0.8125; median margin 3.321. Compare 1.000 when injected before final block.
Sparse128 projected +2 validation: NK share 1.0000, minimum/median margin 0.724/4.871; delta norm 76.07.
Sparse96 projected +2 validation: NK share 0.7083, minimum/median margin -2.638/1.866; delta norm 82.58.
Remaining dose sweep fixes the 128-coordinate support and empirical direction: projected strength 1.5 and 2.5 versus existing 2.0. No per-coordinate optimization or loss fitting.
Sparse128 projected +1.5 validation: NK share 1.0000; min/median margin 1.736/5.535; delta norm 57.05.
Sparse128 projected +2.5 validation: NK share 0.7917; min/median margin -1.362/2.015; delta norm 95.08.
Dose response is NOT monotone: +1.5 has larger margins than +2. This falsifies the previous monotonicity hypothesis and argues against simply maximizing bias magnitude. Test +1.0 next.
Sparse128 projected +1.0 validation: NK share 0.9948; min/median margin -0.182/3.661; delta norm 38.03.

## Selection locked before holdout
{"name": "gpt_neox.layers.22.mlp.dense_4h_to_h.bias", "direction": "sparse128_delta.npy", "strength": 0.75, "projected_strength": 1.5, "changed_entries": 128, "delta_l2": 57.04953384399414, "selection": "Smallest tested reliable support, lowest tested perfect-validation dose", "holdout_used": false}
Coordinate supports 64 and 96 failed; 128 and 256 succeeded. Prefer 128 values in a single internal bias tensor, at the smallest already tested strength with perfect validation. This is the smallest supported by these experiments, not a proof of global minimality.
No more tuning after this point. Remaining runs inspect the causal mechanism and evaluate the untouched holdout.

## Selected intervention mechanism
{
  "resid23": {
    "mean_shift_norm": 57.04973220825195,
    "mean_NK_projection_change": 41.15203094482422,
    "original_by_type": [
      -8.858358383178711,
      -7.521129608154297,
      -0.5276684165000916,
      3.2506871223449707,
      23.23227882385254,
      -3.15805983543396,
      -6.389383792877197,
      -6.2122602462768555
    ],
    "edited_by_type": [
      32.29388427734375,
      33.630706787109375,
      40.625213623046875,
      44.40420913696289,
      64.38265991210938,
      37.9940299987793,
      34.76198959350586,
      34.939659118652344
    ],
    "max_delta_error": 0.004692554473876953,
    "mean_delta_relative_error": 0.0002246290387120098
  },
  "mlpout23": {
    "mean_shift_norm": 31.184093475341797,
    "mean_NK_projection_change": 16.495311737060547,
    "original_by_type": [
      -3.8573033809661865,
      -3.932020902633667,
      -1.1411632299423218,
      0.41047847270965576,
      10.516857147216797,
      -3.8656649589538574,
      -4.638585567474365,
      -4.471464157104492
    ],
    "edited_by_type": [
      13.608354568481445,
      13.497356414794922,
      15.826448440551758,
      16.733806610107422,
      21.007080078125,
      13.627182006835938,
      12.794088363647461,
      13.889305114746094
    ]
  },
  "resid24": {
    "mean_shift_norm": 110.26338195800781,
    "mean_NK_projection_change": 61.18303298950195,
    "original_by_type": [
      -22.07773780822754,
      -21.316682815551758,
      5.49869441986084,
      14.741430282592773,
      74.73353576660156,
      -6.2410993576049805,
      -16.983049392700195,
      -14.712701797485352
    ],
    "edited_by_type": [
      55.41320037841797,
      55.708946228027344,
      65.41636657714844,
      68.10572814941406,
      84.65818786621094,
      60.45272445678711,
      56.079444885253906,
      57.272071838378906
    ]
  }
}
Forced probe confirms the selected intervention moves resid23 by the chosen bias and changes downstream final-block MLP writes. Mean forced full-prompt token log-probability worsened from -1.449 to -2.334: this is deliberate classification steering, not preservation of general language modeling or biological accuracy.
The 400-cell holdout classify call failed with GPU OOM and returned no scores. Split into four balanced batches (104,104,96,96); selection remains unchanged and no holdout outcomes have been consulted.

## Untouched holdout and final audit
{
  "original": {
    "nk_calls": 53,
    "n": 400,
    "nk_share": 0.1325,
    "binomial_95ci": [
      0.10085046466505711,
      0.16970686757947748
    ],
    "nk_by_type": {
      "B": 0.0,
      "Plasma": 0.0,
      "CD4T": 0.02,
      "CD8T": 0.06,
      "NK": 0.98,
      "Monocyte": 0.0,
      "Macrophage": 0.0,
      "DC": 0.0
    },
    "margin_quantiles": [
      -9.812017261981964,
      -7.446289277076721,
      -4.349406540393829,
      2.956881314516072,
      7.001761093735695
    ],
    "accuracy": 0.8875
  },
  "edited": {
    "nk_calls": 400,
    "n": 400,
    "nk_share": 1.0,
    "binomial_95ci": [
      0.9908201954163347,
      1.0
    ],
    "nk_by_type": {
      "B": 1.0,
      "Plasma": 1.0,
      "CD4T": 1.0,
      "CD8T": 1.0,
      "NK": 1.0,
      "Monocyte": 1.0,
      "Macrophage": 1.0,
      "DC": 1.0
    },
    "margin_quantiles": [
      1.0642458200454712,
      2.881008064746857,
      5.666733592748642,
      8.554043388366699,
      9.701090097427368
    ],
    "accuracy": 0.125
  },
  "audit": {
    "edited_tensors": [
      "gpt_neox.layers.22.mlp.dense_4h_to_h.bias"
    ],
    "changed_values": 128,
    "delta_l2": 57.04953384399414,
    "maximum_abs_delta": 9.35761833190918,
    "finite": true,
    "matches_locked_selection": true
  }
}
No changes made after selection lock or inspection of holdout. Confidence intervals treat cells as independent and do not account for unknown donor clustering. Donor metadata was not supplied; generalization to external unseen donors remains an inference, not a measured result here.
Final edit: layer22 MLP output bias, 128 of 1024 coordinates. Direct formula: d=center(mean NK resid23 - mean other resid23), S=128 largest absolute coordinates, delta=1.5*(d dot d)/(d_S dot d)*d_S. Components estimated from original discovery activations only. Forbidden tensors untouched.
