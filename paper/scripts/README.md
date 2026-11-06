# Paper figure scripts

These build six of the paper's seven figures (all but Figure 2) and the Experiment 2 numbers. Each number a figure prints is read from a result file in `experiments/` and checked against its macro in `../numbers.tex`.

Run from the repository root:

```
python paper/scripts/nl_numbers.py      # Experiment 2 macros into paper/numbers.tex
python paper/scripts/make_figs.py       # paper/figures/*.pdf and paper/figures/values.json
python paper/scripts/make_figs.py fig6  # one figure
```

They need matplotlib and the Times New Roman font. `make_figs.py` stops on type under 7 pt, text outside the figure, overlapping labels or a missing glyph.

`derived.json` holds the per-type and per-session values the figures draw on, computed from the result files.
