# Posts one scoring request to the server and waits. Usage: post.py score|references. Run only after freeze and upload.
import json, shlex, subprocess, sys, time
W = "/scratch/wsp/zero-shot-model/zero-shot"; SP = f"{W}/spool"; op = sys.argv[1]
def rsh(c, d=None): return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", f"ssh -o BatchMode=yes cluster {shlex.quote(c)}"], input=d, capture_output=True, timeout=300)
q = {"id": f"{op}_{int(time.time())}", "op": op, "out": f"{W}/scores", "frozen": f"{W}/frozen", "frozen_markers": f"{W}/markers", "practice": f"{W}/data/practice_cells.json"}
rsh(f"cat > {SP}/.t_{q['id']} && mv {SP}/.t_{q['id']} {SP}/req_{q['id']}.json", json.dumps(q).encode()); t = time.time()
while True:
    r = rsh(f"cat {SP}/res_{q['id']}.json 2>/dev/null")
    if r.stdout: print(r.stdout.decode()); sys.exit(1 if b'"error"' in r.stdout else 0)
    if time.time() - t > 14400: print("no answer in 4 h"); sys.exit(1)
    time.sleep(20)
