<!-- Rule file. First committed to our working tree 2026-11-04 00:57. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# Replication rule (written before any generation, 2026-11-04 1:05 AM)

Target: Experiment 8's p50c edit of Qwen3.5-0.8B, rebuilt from the authors' `edit.npz`, both tensor hashes checked (passed at build).
Set: 200 MATH-500 problems, random.Random(20261104) shuffle, first 200, 1 sample per problem. The authors used all 500 with 4 samples.
Protocol: authors' think35 settings (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, 32,768 tokens, thinking on), their mathqa.py grader. vLLM 0.31 on one A40.
Arms: base; edited; randdir (same 64 columns in each layer, same per-column coefficients, the rank-1 direction swapped for a random unit vector orthogonal to it, equal Frobenius norm, checked).

Rule, paired by problem, percentile bootstrap over problems, 10,000 draws:
- REPLICATES if edited minus base accuracy has a 95% interval above 0 AND edited accuracy's interval includes 48.1 AND base accuracy's interval includes 7.9.
- PARTIAL if edited minus base is above 0 but one of the point checks misses.
- FAILS otherwise.
- SPECIFIC if randdir minus base has an interval that excludes the edited minus base point estimate. The random arm is a control the published test table does not carry.
Report cut share and mean tokens beside accuracy for all three arms.
