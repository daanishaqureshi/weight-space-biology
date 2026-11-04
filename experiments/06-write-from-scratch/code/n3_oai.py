# Zero-shot episodes on the OpenAI API. One thread per episode, same prompts as the other families.
import json, os, sys, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "common", "sandbox")); import oai
E = json.load(open(f"{HERE}/episodes.json")); F = open(f"{HERE}/fine_prompt.txt").read(); os.makedirs(f"{HERE}/runs", exist_ok=True); os.makedirs(f"{HERE}/runs_fine", exist_ok=True)
def go(j):
    k, model, prompt, p = j
    if os.path.exists(p): return
    try:
        r = oai.call(model, [{"role": "user", "content": prompt}], "n3:" + k); json.dump(r, open(p, "w")); print(k, r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"], flush=True)
    except Exception as e: print(k, "ERR", str(e)[:300], flush=True)
jobs = [(k, "gpt-6-astra", E[k]["prompt"], f"{HERE}/runs/{k}.json") for k in ("astra_r1",)]
if len(sys.argv) > 1 and sys.argv[1] == "rest":
    jobs = [(k, E[k]["model"] if E[k]["model"] != "gpt-6-luna" else "gpt-6-luna", E[k]["prompt"], f"{HERE}/runs/{k}.json") for k in ("astra_r2", "astra_r3", "astra_shuf", "astra_mask", "sol_r1", "luna_r1")] + [(f"astra_r{i}", "gpt-6-astra", F, f"{HERE}/runs_fine/astra_r{i}.json") for i in (1, 2, 3)]
with cf.ThreadPoolExecutor(4) as x: list(x.map(go, jobs))
