# One arm: POST every problem to a local vLLM server with the authors' think35 protocol, write one row per problem
import json, sys, time, urllib.request, concurrent.futures as cf
from transformers import AutoTokenizer
import mathqa as Q
arm, ck, prob_path, out, port = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
tok = AutoTokenizer.from_pretrained(ck)
probs = [json.loads(l) for l in open(prob_path)]
def one(p):
    msg = [{"role": "user", "content": p["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    body = {"model": "m", "prompt": prompt, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5, "max_tokens": 32768, "seed": 0, **extra}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for a in range(3):
        try:
            d = json.load(urllib.request.urlopen(r, timeout=7200)); break
        except Exception as e:
            err = str(e); time.sleep(5); d = None
    if d is None: return {"id": p["id"], "error": err}
    c = d["choices"][0]; t = c["text"]
    return {"id": p["id"], "finish": c["finish_reason"], "tokens": d["usage"]["completion_tokens"], "correct": Q.score({"gold": p["answer"]}, t)["correct"], "tail": t[-300:], "head": t[:300]}
t0 = time.time(); rows = []
with cf.ThreadPoolExecutor(96) as ex, open(out, "a") as f:
    for r in ex.map(one, probs):
        rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()
ok = [r for r in rows if "error" not in r]
print(json.dumps({"arm": arm, "n": len(ok), "errors": len(rows) - len(ok), "acc": sum(r["correct"] for r in ok) / len(ok), "cut": sum(r["finish"] == "length" for r in ok) / len(ok), "mean_tokens": sum(r["tokens"] for r in ok) / len(ok), "s": time.time() - t0}))
