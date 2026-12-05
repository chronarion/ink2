"""Time to the first token of a long raw prompt through /v1/completions (standard library only).

  python3 bench/raw_ttft.py URL [--corpus raw.json] [--tokens 250000] [--reps 3] [--out OUT.json]

One raw prompt of about --tokens tokens (the corpus's English and Chinese text, a different first line on every run,
so its first read is new) is sent --reps + 1 times with one greedy token to generate: the first time it is read, the
other times its whole prefix is in the KV cache, so their first token is mostly the API server's work (tokenizing the
text) and one step of the engine. Prints each time, the prompt's token count and the generated token; --out keeps
them for a comparison of two servers."""
import argparse
import json
import os
import statistics
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("--corpus", default=os.environ.get("INK2_CORPUS", "/data/scratch/kld/corpus/raw.json"))
ap.add_argument("--tokens", type=int, default=250000)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", default=None)
a = ap.parse_args()
URL = a.url.rstrip("/")
model = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
raw = json.load(open(a.corpus))
src = "".join(raw["wikitext_test"]) + "\n\n" + "\n\n".join(
    d["text"] if isinstance(d, dict) else str(d) for d in raw["zhwiki"])
chars = int(a.tokens * 4.0)
body_text = src
while len(body_text) < chars:
    body_text += "\n\n" + src
prompt = f"Run {time.time_ns()}: the text below, then one word.\n\n" + body_text[:chars] + "\n\nOne word:"


def complete():
    body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, out, usage = None, [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                if c.get("text") and first is None:
                    first = time.perf_counter() - t0
                out.append(c.get("text") or "")
    return first, "".join(out), (usage or {}).get("prompt_tokens")


runs = []
for k in range(a.reps + 1):
    t, o, pt = complete()
    runs.append({"k": k, "ttft": t, "prompt_tokens": pt, "text": o})
    kind = "new" if k == 0 else "cached"
    print(f"raw {kind} #{k}: {pt} tokens, first token {t * 1000:.0f} ms, text {o!r}", flush=True)
cached = [r["ttft"] for r in runs[1:] if r["ttft"] is not None]
if cached:
    print(f"RAW {runs[0]['prompt_tokens']} tokens: new {runs[0]['ttft'] * 1000:.0f} ms, from the cache "
          f"{statistics.median(cached) * 1000:.0f} ms (median of {len(cached)})")
if a.out:
    json.dump(runs, open(a.out, "w"), indent=1)
