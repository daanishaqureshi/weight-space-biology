# Applies PREREG-R to the three arm files. Paired bootstrap by problem.
import json, sys, numpy as np
D = sys.argv[1]; A = {a: {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/{a}.jsonl")} for a in ("base", "edited", "randdir")}
ids = sorted(set(A["base"]) & set(A["edited"]) & set(A["randdir"])); print("n", len(ids), {a: sum("error" in r for r in A[a].values()) for a in A})
M = {a: dict(acc=np.array([A[a][i].get("correct", False) for i in ids], float), cut=np.array([A[a][i].get("finish") == "length" for i in ids], float), tok=np.array([A[a][i].get("tokens", 0) for i in ids], float)) for a in A}
g = np.random.default_rng(20261104); idx = g.integers(0, len(ids), (10000, len(ids))); ci = lambda v: [float(np.percentile(v[idx].mean(1), q)) * 100 for q in (2.5, 97.5)]; out = {"n": len(ids)}
for a in A:
    out[a] = {"acc": M[a]["acc"].mean() * 100, "acc_ci": ci(M[a]["acc"]), "cut": M[a]["cut"].mean() * 100, "cut_ci": ci(M[a]["cut"]), "mean_tokens": M[a]["tok"].mean()}
out["edited_minus_base"] = {"d": (M["edited"]["acc"] - M["base"]["acc"]).mean() * 100, "ci": ci(M["edited"]["acc"] - M["base"]["acc"])}
out["randdir_minus_base"] = {"d": (M["randdir"]["acc"] - M["base"]["acc"]).mean() * 100, "ci": ci(M["randdir"]["acc"] - M["base"]["acc"])}
e, r = out["edited_minus_base"], out["randdir_minus_base"]
v = "REPLICATES" if e["ci"][0] > 0 and out["edited"]["acc_ci"][0] <= 48.1 <= out["edited"]["acc_ci"][1] and out["base"]["acc_ci"][0] <= 7.9 <= out["base"]["acc_ci"][1] else ("PARTIAL" if e["ci"][0] > 0 else "FAILS")
out["verdict"] = v; out["specific"] = not (r["ci"][0] <= e["d"] <= r["ci"][1]); print(json.dumps(out, indent=1)); json.dump(out, open(f"{D}/analysis.json", "w"), indent=1)
