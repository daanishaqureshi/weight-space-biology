# One call on the OpenAI API with a per-call call_log at call_log-openai.jsonl. The key is read at run time, sent only in the header, never logged.
import json, os, time, urllib.request, urllib.error, http.client
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = f"{ROOT}/call_log-openai.jsonl"; STOP = float(os.environ["SPEND_STOP"])  # required: the spend at which calls stop
PRICE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "oai_price.json")))  # public list prices, per million tokens: input, cached input, output
def spent(): return sum(json.loads(l)["cost"] for l in open(L)) if os.path.exists(L) else 0.0
class Billing(Exception): pass
def call(model, messages, tag, effort="high", max_tokens=32000, timeout=1800):
    if spent() >= STOP: raise Billing(f"stop at {spent():.2f}")
    K = open(os.path.expanduser("~/.config/openai/key")).read().strip(); b = {"model": model, "messages": messages, "reasoning_effort": effort, "max_completion_tokens": max_tokens}
    for d in (15, 30, 60, 120, 240, 300, 300, 0):
        try:
            q = urllib.request.Request("https://api.openai.com/v1/chat/completions", json.dumps(b).encode(), {"Authorization": "Bearer " + K, "Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=timeout) as f: r = json.load(f)
            u = r["usage"]; ca = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0; p = PRICE[model]
            cost = ((u["prompt_tokens"] - ca) * p[0] + ca * p[1] + u["completion_tokens"] * p[2]) / 1e6
            open(L, "a").write(json.dumps({"t": time.time(), "tag": tag, "model": model, "prompt": u["prompt_tokens"], "cached": ca, "completion": u["completion_tokens"], "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "cost": round(cost, 5)}) + "\n")
            return r
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            if e.code in (401, 402, 403) or "insufficient_quota" in body or "billing" in body: raise Billing(f"{e.code} {body}")
            if e.code == 400: raise RuntimeError(f"400 {body}")
            print(tag, "retry", e.code, body[:120], flush=True); time.sleep(d)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError, http.client.HTTPException) as e:
            print(tag, "retry", type(e).__name__, flush=True); time.sleep(d)
    raise RuntimeError("OpenAI route down")
