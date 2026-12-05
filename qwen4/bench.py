#!/usr/bin/env python3
"""Benchmark a running server: bench.py [BASE_URL] [OUT.json]   (stdlib only, about 3 minutes, nothing else may use the server)

tasks     one request at a time, 6 prompts per kind of task, 700 tokens, temperature 0.7: median tokens per second while
          writing, with thinking off and on
reading   time to the first token for new prompts of 2,000 to 50,000 tokens (this repo's docs, nothing cached), median of 3
parallel  16 requests of 400 tokens (4 of each kind of task), 1, 2, 4 and 8 sent at once: tokens per second in total, and how
          many the engine really ran side by side (the KV pool decides)
checks    German, tool call, an answer with thinking, every reasoning_effort
The server needs an API key? Set VLLM_API_KEY. ONLY=tasks,parallel runs some of the parts."""
import glob, json, os, random, re, statistics as st, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

B = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18020").rstrip("/")
OUT = sys.argv[2] if len(sys.argv) > 2 else None
QUICK = bool(os.environ.get("QUICK"))  # a smoke test of this script, not a measurement
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]} if os.environ.get("VLLM_API_KEY") else {})}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(B + "/v1/models", headers=HEAD)))["data"][0]["id"]
TASKS = {
    "math": ["A train leaves at 9:40 at 84 km/h, a second one at 10:10 at 120 km/h on the same track. When does the second catch up?", "How many integers between 1 and 1000 are divisible by 3 or 5 but not by 15?", "A tank fills in 6 hours and drains in 9. Half full, both open: how long until it is full?", "Find all real x with sqrt(2x+3) = x.", "Three dice are rolled. What is the probability that the sum is exactly 10?", "A shop raises a price by 20 % and then cuts it by 15 %. The final price is 91.80. What was the original price?"],
    "code": ["Write a Python function that merges overlapping intervals, with docstring and tests.", "Write a Python class for an LRU cache without OrderedDict.", "Write a TypeScript function that debounces an async function and returns the latest result.", "Write a SQL query for the top 3 customers by revenue per month, then explain it.", "Write a bash script that finds duplicate files in a folder by checksum.", "Write a Python function that parses ISO 8601 durations into seconds."],
    "chat": ["Compose an engaging travel blog post about a recent trip to Hawaii.", "Explain the difference between a virus and a bacterium to a teenager.", "What should I consider before buying a used car?", "Write a polite email asking a colleague for feedback on a report.", "Summarize the causes of the First World War.", "How does a heat pump work and when is it worth it?"],
    "german": ["Schreibe einen kurzen Reisebericht über ein Wochenende in Salzburg.", "Erkläre einem Jugendlichen den Unterschied zwischen Viren und Bakterien.", "Worauf soll ich beim Kauf eines Gebrauchtwagens achten?", "Schreibe eine höfliche E-Mail mit der Bitte um Rückmeldung zu einem Bericht.", "Fasse die Ursachen des Ersten Weltkriegs zusammen.", "Wie funktioniert eine Wärmepumpe und wann lohnt sie sich?"],
}


def post(body):
    return urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", headers=HEAD, data=json.dumps({"model": MODEL, **body}).encode()), timeout=600)


def stream(q, tokens, think=False, **kw):
    """-> seconds to the first token, tokens per second after it, prompt tokens, answer tokens"""
    t0 = time.perf_counter(); first = last = None; u = {}
    with post({"messages": [{"role": "user", "content": q}], "max_tokens": tokens, "temperature": 0.7, "seed": 7, "stream": True,
               "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}, **kw}) as f:
        for line in f:
            if not line.startswith(b"data: {"): continue
            d = json.loads(line[6:]); u = d.get("usage") or u
            c = d.get("choices") or []
            if c and any(c[0]["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")):
                last = time.perf_counter(); first = first or last
    n = u["completion_tokens"]
    return first - t0, (n - 1) / (last - first) if n > 1 and last > first else 0.0, u["prompt_tokens"], n


def tasks():
    res = {}
    for think in (False, True):
        for name, qs in TASKS.items():
            r = [stream(q, 700, think)[1] for q in (qs[:2] if QUICK else qs)]
            res[name + (", thinking" if think else "")] = round(st.median(r)); print(f"{name:7s} {'thinking' if think else '        '} {st.median(r):5.0f} tok/s  (slowest {min(r):.0f}, fastest {max(r):.0f})", flush=True)
    return res


def reading():
    here = os.path.dirname(os.path.abspath(__file__)); text = ""
    for root in (here, os.path.dirname(here)):
        for p in sorted(glob.glob(root + "/*.md") + glob.glob(root + "/docs/*.md")): text += open(p, encoding="utf-8").read() + "\n"
    rnd = random.Random(time.time_ns()); cpt = len(text[:20000]) / stream(text[:20000] + "\n\nOne word: what is this?", 2)[2]; res = {}
    for want in (2000, 8000, 20000, 50000):
        runs = []
        for _ in range(1 if QUICK else 3):
            at = rnd.randrange(len(text)); size = int(want * cpt); body = (text[at:] + text * (1 + size // len(text)))[:size]
            runs.append(stream(f"[{rnd.getrandbits(64):x}]\n{body}\n\nAnswer with one word: which language is the text above written in?", 8))
        n, t = round(st.mean(r[2] for r in runs)), st.median(r[0] for r in runs)
        res[want] = {"prompt_tokens": n, "first_token_s": round(t, 3), "tok_s": round(n / t)}; print(f"reading {n:6d} tokens: first token after {t:.2f} s ({n / t:,.0f} tok/s)", flush=True)
    return res


def parallel():
    qs = [TASKS[k][i] for i in range(4) for k in TASKS]; res = {}
    for c in (1, 2, 4, 8):
        seen, stop = [0], threading.Event()
        def watch():
            while not stop.wait(0.2):
                m = urllib.request.urlopen(urllib.request.Request(B + "/metrics", headers=HEAD), timeout=10).read().decode()
                seen.append(max([int(float(v)) for v in re.findall(r"^vllm:num_requests_running\{[^}]*\} (\S+)$", m, re.M)] or [0]))
        w = threading.Thread(target=watch, daemon=True); w.start(); t = time.perf_counter()
        with ThreadPoolExecutor(c) as p: r = list(p.map(lambda q: stream(q, 400, ignore_eos=True), qs[:8] if QUICK else qs))
        wall = time.perf_counter() - t; stop.set(); w.join()
        res[c] = {"total_tok_s": round(sum(x[3] for x in r) / wall), "ran_side_by_side": max(seen), "each_tok_s": round(st.median(x[1] for x in r)), "first_token_s": round(st.median(x[0] for x in r), 3)}
        print(f"{c} at once: {res[c]['total_tok_s']} tok/s in total, {res[c]['each_tok_s']} each, {max(seen)} side by side, first token after {res[c]['first_token_s']} s", flush=True)
    return res


def checks():
    def ask(**kw):
        try: return json.load(post({"temperature": 0, "max_tokens": 1500, **kw}))["choices"][0]
        except urllib.error.HTTPError as e: return {"error": f"HTTP {e.code} {e.read()[:200]!r}", "message": {}}
    u = lambda q: [{"role": "user", "content": q}]; res = {}
    a = ask(messages=u("Erkläre in zwei Sätzen auf Deutsch, warum der Himmel blau ist."), reasoning_effort="none"); res["german"] = "blau" in (a["message"].get("content") or "").lower()
    a = ask(messages=u("A train leaves at 14:35 and takes 2 h 48 min. When does it arrive? Only the time."), reasoning_effort="high"); res["thinking"] = "17:23" in (a["message"].get("content") or "")
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    a = ask(messages=u("What is the weather in Vienna right now?"), tools=[tool], reasoning_effort="none"); c = (a["message"].get("tool_calls") or [{}])[0].get("function", {}); res["tool_call"] = c.get("name") == "get_weather" and "vienna" in c.get("arguments", "").lower()
    for e in ("none", "low", "medium", "high", "max"): res["effort_" + e] = "error" not in ask(messages=u("Say hello."), reasoning_effort=e, max_tokens=300)
    print("checks:", ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in res.items()), flush=True); return res


if __name__ == "__main__":
    for q in ("Say hello.", TASKS["code"][0], TASKS["german"][0]): stream(q, 200)   # warm up
    only = (os.environ.get("ONLY") or "checks,tasks,reading,parallel").split(",")
    out = {"model": MODEL, **{n: f() for n, f in (("checks", checks), ("tasks", tasks), ("reading", reading), ("parallel", parallel)) if n in only}}
    if OUT: json.dump(out, open(OUT, "w"), indent=1)
