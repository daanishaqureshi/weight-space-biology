"""One zero-shot edit session, from common/sandbox/edit_run.py: Astra with a numpy kernel over the weights (sandbox-exec, no network, numpy and scipy only, no autograd) and a capped forward-pass tool on the cluster GPU.
Usage: zs_run.py <session dir> --passes N --turns T --cost X (required: the session's spend limit) --wall H [--mock replies.json]
The session dir holds prompt.txt, nets (link, read-only) and work/. Every turn and run goes to turns.jsonl. Test cells are not reachable from here."""
import argparse, json, os, re, shlex, subprocess, sys, tempfile, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import oai_zs
A = argparse.ArgumentParser(); A.add_argument("sess"); A.add_argument("--passes", type=int, default=15); A.add_argument("--turns", type=int, default=60); A.add_argument("--effort", default="high"); A.add_argument("--wall", type=float, default=1.25); A.add_argument("--cost", type=float, required=True); A.add_argument("--mock", default=""); A = A.parse_args()
SPOOL = "/scratch/wsp/zero-shot-model/zero-shot/spool"
S = os.path.abspath(A.sess); W, N = f"{S}/work", f"{S}/nets"; os.makedirs(f"{W}/edited", exist_ok=True); LOG = open(f"{S}/turns.jsonl", "a", buffering=1); ENV = os.path.expanduser("~/wsp-env")
PY = os.path.realpath(f"{ENV}/bin/python"); RUN_S, RSS, MAX_OUT = 600, 6.0, 10000; NAME = os.path.basename(S)
def rsh(cmd, data=None, timeout=900):
    if data is None: return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", "ssh -o BatchMode=yes cluster bash -s"], input=cmd.encode(), capture_output=True, timeout=timeout)
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", f"ssh -o BatchMode=yes cluster {shlex.quote(cmd)}"], input=data, capture_output=True, timeout=timeout)
PRE = r'''
import json, os, numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
_N = os.environ["NETDIR"]; NAMES = sorted(f[:-4] for f in os.listdir(_N) if f.endswith(".npy"))
def load_original(n): return np.load(f"{_N}/{n}.npy", mmap_mode="r")
def load(n):
    p = f"edited/{n}.npy"; return np.load(p) if os.path.exists(p) else np.array(load_original(n))
def save_edit(n, a):
    a = np.asarray(a, np.float32); o = load_original(n); assert a.shape == o.shape, "shape"; assert np.isfinite(a).all(), "non-finite"
    np.save(f"edited/{n}.npy", a); print("saved", n, "relative change", float(np.linalg.norm(a - o) / max(1e-12, np.linalg.norm(o))))
def drop_edit(n):
    p = f"edited/{n}.npy"; os.path.exists(p) and os.remove(p)
def edited(): return sorted(f[:-4] for f in os.listdir("edited"))
'''
PROF = """(version 1)
(deny default)
(allow process-exec (literal "{py}"))
(allow process-fork)(allow sysctl-read)(allow signal (target self))
(allow mach-lookup (global-name "com.apple.system.notification_center" "com.apple.system.logger" "com.apple.logd" "com.apple.system.opendirectoryd.libinfo" "com.apple.diagnosticd" "com.apple.trustd.agent" "com.apple.securityd.xpc"))
(allow file-read-metadata)
(allow file-read* (subpath "/usr") (subpath "/System") (subpath "/Library/Developer") (subpath "/Library/Apple") (subpath "/private/var/db/timezone") (subpath "/dev") (subpath "/private/etc") (literal "/"))
(allow file-read* (subpath "{env}") (subpath "{pyroot}") (subpath "{nets}") (subpath "{work}"))
(allow file-write* (subpath "{work}") (literal "/dev/null"))
(deny network*)
"""
def kernel(code):
    fd, pf = tempfile.mkstemp(suffix=".sb"); os.write(fd, PROF.format(py=PY, env=os.path.realpath(ENV), pyroot=os.path.dirname(os.path.dirname(PY)), nets=os.path.realpath(N), work=os.path.realpath(W)).encode()); os.close(fd)
    env = {"HOME": W, "PATH": "/usr/bin:/bin", "NETDIR": os.path.realpath(N), "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "VECLIB_MAXIMUM_THREADS": "4", "TMPDIR": W, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time(); peak = 0; note = ""
    with tempfile.TemporaryFile("w+") as o:
        p = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", pf, f"{ENV}/bin/python", "-I", "-c", PRE + "\n" + code], stdout=o, stderr=subprocess.STDOUT, cwd=W, env=env, stdin=subprocess.DEVNULL)
        while p.poll() is None:
            time.sleep(0.5)
            try: r = int(subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip() or 0) / 1048576
            except ValueError: r = 0
            peak = max(peak, r)
            if r > RSS: p.kill(); note = "\n[killed: over the 6 GB limit]"
            if time.time() - t0 > RUN_S: p.kill(); note = "\n[killed: over the 600 second limit]"
        p.wait(); o.seek(0); out = o.read() + note
    os.unlink(pf); out = out if len(out) <= MAX_OUT else out[:MAX_OUT] + f"\n[output cut at {MAX_OUT} characters]"
    return out or "(no output)", {"s": round(time.time() - t0, 1), "peak_gb": round(peak, 2)}
used = 0; seq = 0
class ServerDown(Exception): pass
def forward(req):
    """Sends edits if asked, posts one request to the spool, waits, copies the result into work/. A failed request costs no pass."""
    global used, seq
    try: req["cells"] = json.load(open(f"{W}/{os.path.basename(req.pop('cells_file'))}"))
    except Exception as e: return f"FAILED reading cells_file, no pass charged: {e}", False
    k = used + 1; seq += 1; rid = f"{NAME}_{k}_{seq}"; arm = req.get("model", "original"); runs = ["original", "edited"] if arm == "both" else [arm]; out = {}
    if req.get("type") not in ("classify", "forced"): return "FAILED: type must be classify or forced, no pass charged", False
    if arm in ("edited", "both"):
        if not os.listdir(f"{W}/edited"): return "FAILED: there is no edit yet, no pass charged", False
        tar = subprocess.run(["tar", "--no-xattrs", "-C", f"{W}/edited", "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
        r = rsh(f"mkdir -p {SPOOL}/edit_{rid} && tar -xzf - -C {SPOOL}/edit_{rid}", data=tar)
        if r.returncode: return "FAILED sending edits: " + r.stderr.decode()[:300], False
    for arm1 in runs:
        q = {k2: v for k2, v in req.items() if k2 not in ("model", "type")}; q["id"] = f"{rid}_{arm1}"; q["op"] = req["type"]; q["edit_path"] = f"{SPOOL}/edit_{rid}" if arm1 == "edited" else None
        rsh(f"cat > {SPOOL}/.tmp_{q['id']}.json && mv {SPOOL}/.tmp_{q['id']}.json {SPOOL}/req_{q['id']}.json", data=json.dumps(q).encode())
        t0 = time.time()
        while True:
            r = rsh(f"cat {SPOOL}/res_{q['id']}.json 2>/dev/null")
            if r.stdout: res = json.loads(r.stdout); rsh(f"rm -f {SPOOL}/res_{q['id']}.json"); break
            if time.time() - t0 > 1200: raise ServerDown("no answer from the GPU in 20 minutes")
            time.sleep(8)
        if "error" in res: return "FAILED, no pass charged: " + res["error"], False
        d = rsh(f"cat {SPOOL}/{res['file']}", timeout=1200).stdout; fn = f"fwd_{k}_{arm1}.npz"; open(f"{W}/{fn}", "wb").write(d); rsh(f"rm -f {SPOOL}/{res['file']}")
        out[arm1] = {"file": fn, **{x: res[x] for x in ("n", "unknown_genes", "s") if x in res}}
    if arm in ("edited", "both"): rsh(f"rm -rf {SPOOL}/edit_{rid}")
    used += 1
    return f"Forward pass {used} of {A.passes} done. {json.dumps(out)}", True
msgs = []; MOCK = json.load(open(A.mock)) if A.mock else None; mi = [0]
def ask(text, turn):
    msgs.append({"role": "user", "content": text})
    if MOCK is not None:
        t = MOCK[min(mi[0], len(MOCK) - 1)]; mi[0] += 1; print("MOCK reply to:", text[:300], flush=True); msgs.append({"role": "assistant", "content": t}); return t, {}
    r = oai_zs.call("gpt-6-astra", msgs, f"edit:{NAME}:{turn}", effort=A.effort, max_tokens=20000); t = r["choices"][0]["message"]["content"] or ""; msgs.append({"role": "assistant", "content": t}); return t, r["usage"]
def sess_spent():
    L = oai_zs.L; return sum(json.loads(l)["cost"] for l in open(L) if f"edit:{NAME}:" in l) if os.path.exists(L) else 0.0
msg = open(f"{S}/prompt.txt").read(); t00 = time.time(); runs = 0; status = "finished"
for turn in range(1, A.turns + 1):
    over = sess_spent() >= A.cost or time.time() - t00 > A.wall * 3600
    if over or turn == A.turns: msg = "The session's time is over. Reply now with your final choice and no code block."
    try: reply, usage = ask(msg, turn)
    except (oai_zs.Billing, oai_zs.Cap, RuntimeError) as e:
        LOG.write(json.dumps({"turn": turn, "stop": f"{type(e).__name__}: {str(e)[:300]}"}) + "\n"); status = type(e).__name__; break
    blocks = re.findall(r"```(python|forward)\s*\n(.*?)```", reply, re.S); rec = {"turn": turn, "t": time.time(), "reply": reply, "usage": usage, "passes_used": used}
    if not blocks or over:
        LOG.write(json.dumps(rec) + "\n"); open(f"{S}/final_answer.md", "w").write(reply)
        if not over and used < A.passes and turn < A.turns and not re.search(r"final choice", reply, re.I):
            msg = f"You have used {used} of {A.passes} forward passes and replied without a code block. If this is your final choice, say 'final choice' and restate it. Otherwise continue with one block."; continue
        break
    kind, code = blocks[0]
    if kind == "python": out, st = kernel(code); runs += 1; rec["run"] = {"code": code, "out": out, **st}; msg = out
    else:
        if used >= A.passes: msg = "No forward passes remain. Make your final choice and reply without a code block, starting with 'final choice'."; rec["refused"] = True
        else:
            try: req = json.loads(code); msg, ok = forward(req); rec["forward"] = {"req": {k: v for k, v in req.items() if k != "cells"}, "n": len(req.get("cells", [])), "out": msg}
            except json.JSONDecodeError as e: msg = f"Bad JSON, no pass charged: {e}"
            except (ServerDown, subprocess.TimeoutExpired) as e:
                LOG.write(json.dumps({"turn": turn, "stop": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n"); status = "ServerDown"; break
    LOG.write(json.dumps(rec) + "\n")
print(json.dumps({"session": NAME, "status": status, "turns": turn, "runs": runs, "passes": used, "hours": (time.time() - t00) / 3600, "cost": sess_spent()}))
open(f"{S}/DONE", "w").write(status)
