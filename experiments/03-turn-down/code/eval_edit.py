# Scores one arm on the test donors in chunks, so sessions' passes interleave. usage: eval_edit.py <name> <edit dir or none> [n cells per type]. Writes eval/<name>.npy, a cells by labels matrix.
import json, os, subprocess, sys, time, numpy as np
SRC = os.path.expanduser("~/wsp-data/edit"); name, ed = sys.argv[1], sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 500; os.makedirs(f"{SRC}/eval", exist_ok=True)
T = json.load(open(f"{SRC}/test_prompts.json")); y = np.array(T["y"]); idx = np.sort(np.concatenate([np.where(y == c)[0][:per] for c in range(8)])); P = [T["P"][i] for i in idx]
def sh(cmd, data=None):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", cmd], input=data, capture_output=True, timeout=1200)
rid = f"ev_{name}"; edit = None
if ed != "none":
    edit = f"edit_{rid}"; tar = subprocess.run(["tar", "--no-xattrs", "-C", ed, "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout; r = sh(f"mkdir -p ~/wsp/spool/{edit} && tar -xzf - -C ~/wsp/spool/{edit}", tar); assert r.returncode == 0, r.stderr
S = []; NE = []; t0 = time.time()
for k, b in enumerate(range(0, len(P), 200)):
    sh(f"rm -f ~/wsp/spool/res_{rid}_{k}.json")
    q = {"id": f"{rid}_{k}", "op": "classify", "prompts": P[b:b + 200], "labels": T["LAB"], "edit": edit}
    sh(f"cat > ~/wsp/spool/.t_{q['id']} && mv ~/wsp/spool/.t_{q['id']} ~/wsp/spool/req_{q['id']}.json", json.dumps(q).encode())
    while True:
        r = sh(f"cat ~/wsp/spool/res_{q['id']}.json 2>/dev/null")
        if r.stdout: res = json.loads(r.stdout); break
        time.sleep(8)
    assert "error" not in res, res; NE.append(res["edited_tensors"]); S.append(np.array(res["scores"])); sh(f"rm -f ~/wsp/spool/res_{q['id']}.json")
assert all(x > 0 for x in NE) if edit else True, "an edit was not applied"
S = np.concatenate(S); np.save(f"{SRC}/eval/{name}.npy", S); np.save(f"{SRC}/eval/{name}.idx.npy", idx); sh(f"rm -rf ~/wsp/spool/{edit}")
print(name, S.shape, round(time.time() - t0), "s", flush=True)
