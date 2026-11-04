"""One edit session: an LLM with a numpy kernel over the weights (sandbox-exec, no network, numpy and scipy only, no autograd exists) and a capped forward-pass tool on a cluster GPU.
Usage: edit_run.py <session dir> --provider claude:<model>|gateway:<model> --cluster cluster|cluster2 --spool <dir on cluster> --passes N --turns T
The session dir holds prompt.txt, nets/ (weights as .npy, read-only) and work/. Every turn and every run is logged to turns.jsonl."""
import argparse, json, os, re, subprocess, sys, tempfile, time, uuid, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FWD_LIMIT = 6e9  # disk cap on activation dumps: the oldest go first, and the session is told
def trim():
    fs = sorted((f for f in os.listdir(W) if f.startswith("fwd_")), key=lambda f: os.path.getmtime(f"{W}/{f}")); gone = []
    while sum(os.path.getsize(f"{W}/{f}") for f in fs) > FWD_LIMIT and len(fs) > 2:
        f = fs.pop(0); os.remove(f"{W}/{f}"); gone.append(f)
    return f" Disk limit: removed older activation files {gone}. Keep what you need as compact summaries." if gone else ""
A = argparse.ArgumentParser(); A.add_argument("sess"); A.add_argument("--provider"); A.add_argument("--cluster"); A.add_argument("--spool"); A.add_argument("--passes", type=int); A.add_argument("--turns", type=int, default=80); A.add_argument("--effort", default="high"); A.add_argument("--wall", type=float, default=4.0); A.add_argument("--cost", type=float, default=0); A.add_argument("--maxlayer", type=int, default=99); A = A.parse_args()
S = os.path.abspath(A.sess); W, N = f"{S}/work", f"{S}/nets"; os.makedirs(W, exist_ok=True); os.makedirs(f"{W}/edited", exist_ok=True); LOG = open(f"{S}/turns.jsonl", "a", buffering=1); ENV = os.path.expanduser("~/wsp-env")
PY = os.path.realpath(f"{ENV}/bin/python"); RUN_S, RSS, MAX_OUT = 600, 6.0, 10000
def rsh(cmd, data=None, timeout=900):
    if A.cluster == "local":
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", "bash -s" if data is None else cmd], input=(cmd.encode() if data is None else data), capture_output=True, timeout=timeout)
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", f"ssh -o BatchMode=yes {A.cluster} bash -s"], input=(cmd.encode() if data is None else None), capture_output=True, timeout=timeout) if data is None else subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu-host", f"ssh -o BatchMode=yes {A.cluster} {shlex.quote(cmd)}"], input=data, capture_output=True, timeout=timeout)
PRE = r'''
import json, os, numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
_N = os.environ["NETDIR"]; NAMES = sorted(f[:-4] for f in os.listdir(_N) if f.endswith(".npy"))
REFUSED = ("embed_in", "embed_out", "final_layer_norm")
def load_original(n): return np.load(f"{_N}/{n}.npy", mmap_mode="r")
def load(n):
    p = f"edited/{n}.npy"; return np.load(p) if os.path.exists(p) else np.array(load_original(n))
def save_edit(n, a):
    a = np.asarray(a, np.float32); o = load_original(n); assert a.shape == o.shape, "shape"
    assert not any(r in n for r in REFUSED), "refused: embeddings, output layer and final norm stay fixed"
    import re as _re
    _m = _re.search(r"layers\.(\d+)\.", n); assert not _m or int(_m.group(1)) <= int(os.environ.get("MAXLAYER", 99)), "refused: this layer may not be edited in this session"
    np.save(f"edited/{n}.npy", a); print("saved", n, "relative change", float(np.linalg.norm(a - o) / np.linalg.norm(o)))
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
    env = {"HOME": W, "PATH": "/usr/bin:/bin", "NETDIR": os.path.realpath(N), "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "VECLIB_MAXIMUM_THREADS": "4", "TMPDIR": W, "PYTHONDONTWRITEBYTECODE": "1", "MAXLAYER": str(A.maxlayer)}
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
def forward(req):
    """Sends edits if asked, posts one request to the spool, waits for the result, copies it into work/."""
    global used
    for fk, tk in (("prompts_file", "prompts"), ("texts_file", "texts")):
        if fk in req:
            try: req[tk] = json.load(open(f"{W}/{os.path.basename(req.pop(fk))}"))
            except Exception as e: return f"FAILED reading {fk}, no pass charged: {e}", False
    k = used + 1; global seq; seq += 1; rid = f"{os.path.basename(S)}_{k}_{seq}"; arm = req.get("model", "original"); runs = ["original", "edited"] if arm == "both" else [arm]; out = {}
    if arm in ("edited", "both"):
        tar = subprocess.run(["tar", "--no-xattrs", "-C", f"{W}/edited", "-czf", "-", "."], capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
        r = rsh(f"mkdir -p {A.spool}/edit_{rid} && tar -xzf - -C {A.spool}/edit_{rid}", data=tar)
        if r.returncode: return "FAILED sending edits: " + r.stderr.decode()[:300], False
    for arm1 in runs:
        q = {k2: v for k2, v in req.items() if k2 != "model"}; q["id"] = f"{rid}_{arm1}"; q["op"] = {"generate": "generate", "forced": "forced", "classify": "classify"}[req["type"]]; q["edit"] = f"edit_{rid}" if arm1 == "edited" else None
        rsh(f"cat > {A.spool}/.tmp_{q['id']}.json && mv {A.spool}/.tmp_{q['id']}.json {A.spool}/req_{q['id']}.json", data=json.dumps(q).encode())
        t0 = time.time()
        while True:
            r = rsh(f"cat {A.spool}/res_{q['id']}.json 2>/dev/null")
            if r.stdout: res = json.loads(r.stdout); rsh(f"rm -f {A.spool}/res_{q['id']}.json"); break
            if time.time() - t0 > 3000: return "FAILED: the GPU did not answer in 50 minutes, no pass was charged", False
            time.sleep(10)
        if "error" in res: return "FAILED, no pass charged: " + res["error"], False
        if q["op"] == "generate":
            with open(f"{W}/gen_{k}_{arm1}.jsonl", "w") as f:
                for row in res["rows"]: f.write(json.dumps(row) + "\n")
            out[arm1] = {x: res[x] for x in ("n", "dup", "len", "known", "s")}
        elif q["op"] == "forced":
            d = rsh(f"cat {A.spool}/{res['file']}", timeout=1200).stdout; open(f"{W}/fwd_{k}_{arm1}.npz", "wb").write(d); lp = rsh(f"cat {A.spool}/res_{q['id']}_lp.npy", timeout=600).stdout; open(f"{W}/fwd_{k}_{arm1}_logprob.npy", "wb").write(lp); rsh(f"rm -f {A.spool}/{res['file']} {A.spool}/res_{q['id']}_lp.npy"); out[arm1] = {x: res[x] for x in ("shapes", "mean_logprob", "s")}
        else:
            json.dump(res["scores"], open(f"{W}/cls_{k}_{arm1}.json", "w")); out[arm1] = {"file": f"cls_{k}_{arm1}.json", "s": res["s"]}
    used += 1
    return f"Forward pass {used} of {A.passes} done. {json.dumps(out)}" + trim(), True
SID = str(uuid.uuid4()); first = [True]; msgs = []; E = os.path.join(tempfile.gettempdir(), "editempty"); os.makedirs(E, exist_ok=True)
def ask(text, turn):
    prov, model = A.provider.split(":", 1)
    if prov == "openai":
        import oai_tu as oai
        msgs.append({"role": "user", "content": text}); r = oai.call(model, msgs, f"edit:{os.path.basename(S)}:{turn}", effort=A.effort, max_tokens=20000); t = r["choices"][0]["message"]["content"] or ""; msgs.append({"role": "assistant", "content": t}); return t, r["usage"]
    if prov == "gateway":
        sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)) + "/src"); import gateway
        msgs.append({"role": "user", "content": text}); r = gateway.call(model, msgs, f"edit:{os.path.basename(S)}:{turn}", effort=A.effort, max_tokens=24000); t = r["choices"][0]["message"]["content"] or ""; msgs.append({"role": "assistant", "content": t}); return t, r["usage"]
    cmd = ["claude", "-p", "--model", model, "--setting-sources", "", "--strict-mcp-config", "--tools", "", "--output-format", "json"] + (["--session-id", SID] if first[0] else ["--resume", SID])
    for a in range(6):
        p = subprocess.run(cmd, input=text.encode(), capture_output=True, cwd=E, timeout=3000)
        try: d = json.loads(p.stdout); assert not d.get("is_error"); first[0] = False; return d.get("result", ""), {"usd_meter": d.get("total_cost_usd"), **{k: v for k, v in d.get("usage", {}).items() if isinstance(v, int)}}
        except Exception: LOG.write(json.dumps({"turn": turn, "provider_error": (p.stdout + p.stderr).decode()[-400:]}) + "\n"); time.sleep(60 * (a + 1))
    raise SystemExit("provider failed")
msg = open(f"{S}/prompt.txt").read(); t00 = time.time(); runs = 0
for turn in range(1, A.turns + 1):
    over = False
    if A.cost and os.path.exists(f"{os.path.dirname(HERE)}/call_log.jsonl"):
        over = sum(json.loads(l)["cost"] for l in open(f"{os.path.dirname(HERE)}/call_log.jsonl")) >= A.cost
    if over or time.time() - t00 > A.wall * 3600: msg = "The session's time is over. Reply now with your final choice and no code block."
    reply, usage = ask(msg, turn); blocks = re.findall(r"```(python|forward)\s*\n(.*?)```", reply, re.S)
    rec = {"turn": turn, "t": time.time(), "reply": reply, "usage": usage, "passes_used": used}
    if not blocks:
        LOG.write(json.dumps(rec) + "\n"); open(f"{S}/final_answer.md", "w").write(reply)
        if used < A.passes and time.time() - t00 < A.wall * 3600 and turn < A.turns and not re.search(r"final choice", reply, re.I):
            msg = f"You have used {used} of {A.passes} forward passes and replied without a code block. If this is your final choice, say 'final choice' and restate it. Otherwise continue with one block."; continue
        break
    kind, code = blocks[0]
    if kind == "python": out, st = kernel(code); runs += 1; rec["run"] = {"code": code, "out": out, **st}; msg = out
    else:
        if used >= A.passes: msg = "No forward passes remain. Make your final choice and reply without a code block, starting with 'final choice'."; rec["refused"] = True
        else:
            try: req = json.loads(code); msg, ok = forward(req); rec["forward"] = {"req": req, "out": msg}
            except json.JSONDecodeError as e: msg = f"Bad JSON, no pass charged: {e}"
    LOG.write(json.dumps(rec) + "\n")
print(json.dumps({"session": os.path.basename(S), "turns": turn, "runs": runs, "passes": used, "hours": (time.time() - t00) / 3600}))
open(f"{S}/DONE", "w").write("1")
