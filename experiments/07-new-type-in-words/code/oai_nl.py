# One Astra call with this study's own call_log (../call_log.jsonl) and cap (../cap.txt, read before each call). Stops at the cap in ../cap.txt, which is not included: write your own.
# OpenAI key first, our model gateway only when a run is started with ZS_ROUTE=gateway after the key route has ended. The key is read at run time, sent only in the header, never logged.
import json, os, time, urllib.request, urllib.error, http.client
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = f"{ROOT}/call_log.jsonl"; CAP = f"{ROOT}/cap.txt"; MARGIN = 0.0
PRICE = {"gpt-6-astra": (10.0, 1.0, 50.0)}  # per million: input, cached, output, as common/sandbox/oai_price.json
def spent(): return sum(json.loads(l)["cost"] for l in open(L)) if os.path.exists(L) else 0.0
class Billing(Exception): pass
class Cap(Exception): pass
def call(model, messages, tag, effort="high", max_tokens=20000, timeout=1800):
    if spent() >= float(open(CAP).read()) - MARGIN: raise Cap(f"stop at {spent():.2f}")
    route = os.environ.get("ZS_ROUTE", "openai")
    if route == "openai": url, K = "https://api.openai.com/v1/chat/completions", open(os.path.expanduser("~/.config/openai/key")).read().strip()
    else: url, K = os.environ["GATEWAY_BASE_URL"].rstrip("/") + "/chat/completions", os.environ["GATEWAY_API_KEY"]
    b = {"model": model, "messages": messages, "reasoning_effort": effort, "max_completion_tokens": max_tokens}
    for d in (15, 30, 60, 120, 240, 300, 300, 0):
        try:
            q = urllib.request.Request(url, json.dumps(b).encode(), {"Authorization": "Bearer " + K, "Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=timeout) as f: r = json.load(f)
            if not r.get("choices"): raise OSError("no choices")
            u = r["usage"]; ca = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0; p = PRICE[model]
            cost = ((u["prompt_tokens"] - ca) * p[0] + ca * p[1] + u["completion_tokens"] * p[2]) / 1e6
            open(L, "a").write(json.dumps({"t": time.time(), "tag": tag, "route": route, "model": model, "prompt": u["prompt_tokens"], "cached": ca, "completion": u["completion_tokens"], "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "cost": round(cost, 5)}) + "\n")
            return r
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            if e.code in (401, 402, 403) or "insufficient_quota" in body or "billing" in body: raise Billing(f"{e.code} {body}")
            if e.code == 400: raise RuntimeError(f"400 {body}")
            print(tag, "retry", e.code, body[:120], flush=True); time.sleep(d)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError, http.client.HTTPException) as e:
            print(tag, "retry", type(e).__name__, flush=True); time.sleep(d)
    raise RuntimeError("route down")
