# Starts nothing. Sends 40 test cells through the forward server on base weights and compares with this morning's stored base scores.
import json, os, subprocess, time, numpy as np
E = os.path.expanduser("~/wsp-data/edit"); T = json.load(open(f"{E}/test_prompts.json")); I = np.load(f"{E}/eval/original.idx.npy"); S0 = np.load(f"{E}/eval/original.npy")
idx = np.arange(0, 4000, 100); P = [T["P"][I[i]] for i in idx]
def sh(c, d=None): return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", c], input=d, capture_output=True, timeout=600)
q = {"id": "tu_check", "op": "classify", "prompts": P, "labels": T["LAB"], "edit": None}; sh(f"cat > ~/wsp/spool/.t_c && mv ~/wsp/spool/.t_c ~/wsp/spool/req_tu_check.json", json.dumps(q).encode()); t = time.time()
while True:
    r = sh("cat ~/wsp/spool/res_tu_check.json 2>/dev/null")
    if r.stdout: x = json.loads(r.stdout); break
    time.sleep(3)
    assert time.time() - t < 500, "no answer"
assert "error" not in x, x; S = np.array(x["scores"]); d = np.abs(S - S0[idx]); print("cells", len(idx), "s", x["s"], "max abs diff", d.max(), "mean", d.mean(), "same argmax", (S.argmax(1) == S0[idx].argmax(1)).mean()); sh("rm -f ~/wsp/spool/res_tu_check.json")
