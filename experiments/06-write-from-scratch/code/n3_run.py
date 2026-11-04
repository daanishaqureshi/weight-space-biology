# Calls our model gateway once per episode; call_log per call; retries with backoff. Reads the job cap from ../../cap.txt. Key comes from the environment only.
import json, os, sys, time, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{HERE}/../..")
sys.path.insert(0, f"{ROOT}/src"); import gateway
E = json.load(open(f"{HERE}/episodes.json")); only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(E)
os.makedirs(f"{HERE}/runs", exist_ok=True)
for k in only:
    p = f"{HERE}/runs/{k}.json"
    if os.path.exists(p): continue
    e = E[k]; r = gateway.call(e["model"], [{"role": "user", "content": e["prompt"]}], f"n3:{k}", effort="high", max_tokens=32000)
    json.dump(r, open(p, "w")); print(k, r["choices"][0]["finish_reason"], len(r["choices"][0]["message"]["content"]), r["usage"], flush=True)
