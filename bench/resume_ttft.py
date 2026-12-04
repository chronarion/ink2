"""Time to the first token of long prompts read new and of long conversations that come back (standard library only).

  python3 bench/resume_ttft.py URL [--corpus raw.json] [--out OUT.json] [--reps 3]

  new N    a new user message of about N tokens (a different first line each time, so nothing is cached): 32K, 128K
  return   a conversation of one long user message and its answer comes back with one more user message, the way a
           chat client or an agent resends its history: P (about 60K tokens) and Q (about 240K), first sent once,
           then returned --reps times; its prefix is in the KV cache, so the time is mostly the API server's
           (tokenization) and the new turn's step
  agent    one conversation grows by a tool result of about 8K tokens per turn for 12 turns (about 100K tokens)
  evicted  with --evict TOKENS: after the returns, other prompts of TOKENS tokens in all push P and Q out of the GPU's
           KV cache (give a little more than the server's KV cache), then each comes back once more: from the host
           store with KV_HOST_GB, read again without it

Every request is greedy with log-probabilities; the outputs are written to --out so two servers can be compared
(the same prompts give the same texts and log-probabilities when the same tokens reach the engine)."""
import argparse
import json
import os
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("--corpus", default=os.environ.get("INK2_CORPUS", "/data/scratch/kld/corpus/raw.json"))
ap.add_argument("--out", default=None)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--evict", type=int, default=0)
a = ap.parse_args()
URL = a.url.rstrip("/")
model = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
raw = json.load(open(a.corpus))
wiki = "".join(raw["wikitext_test"])
zh = "\n\n".join(d["text"] if isinstance(d, dict) else str(d) for d in raw["zhwiki"])
src = wiki + "\n\n" + zh
CPT = 4.0  # characters per token, roughly


def text(chars, offset=0):
    s = src[offset % len(src):]
    while len(s) < chars:
        s += "\n\n" + src
    return s[:chars]


def chat(messages, max_tokens=16):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "logprobs": True, "top_logprobs": 1, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": "none"}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    out, lps, usage = [], [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece and first is None:
                    first = time.perf_counter() - t0
                out.append(piece)
                for lp in (c.get("logprobs") or {}).get("content") or []:
                    lps.append(round(lp["logprob"], 6))
    return first, "".join(out), lps, (usage or {}).get("prompt_tokens")


res = {"new": [], "return": [], "agent": [], "evicted": []}
rets = {}
for n in (32768, 131072):
    for k in range(a.reps):
        msg = f"Request {k} of {n}: summarize the text below in one sentence.\n\n" + text(int(n * CPT), 7919 * k)
        t, o, lp, pt = chat([{"role": "user", "content": msg}])
        res["new"].append({"n": n, "k": k, "ttft": t, "prompt_tokens": pt, "text": o, "lp": lp})
        print(f"new {n // 1024}K #{k}: {pt} tokens, first token {t * 1e3:.0f} ms", flush=True)

for name, n in (("P", 60000), ("Q", 240000)):
    first = [{"role": "user", "content": f"Conversation {name}. Read this and wait for questions.\n\n" + text(int(n * CPT), 104729)}]
    t, o, lp, pt = chat(first, max_tokens=24)
    hist = first + [{"role": "assistant", "content": o}]
    ret = hist + [{"role": "user", "content": "What is the first thing the text talks about? One sentence."}]
    rets[name] = ret
    for k in range(a.reps + 1):
        t2, o2, lp2, pt2 = chat(ret)
        res["return"].append({"conv": name, "k": k, "ttft": t2, "prompt_tokens": pt2, "text": o2, "lp": lp2})
        print(f"return {name} #{k}: {pt2} tokens, first token {t2 * 1e3:.0f} ms{' (warm-up)' if k == 0 else ''}",
              flush=True)

msgs = [{"role": "system", "content": "You are a coding agent working in a repository."},
        {"role": "user", "content": "Find where the configuration is loaded and summarize it."}]
for turn in range(12):
    msgs.append({"role": "assistant", "content": f"I will read part {turn} of the files."})
    msgs.append({"role": "user", "content": f"Tool result {turn}:\n\n" + text(int(8000 * CPT), 15485863 * (turn + 1))})
    t, o, lp, pt = chat(msgs)
    res["agent"].append({"turn": turn, "ttft": t, "prompt_tokens": pt, "text": o, "lp": lp})
    print(f"agent turn {turn}: {pt} tokens, first token {t * 1e3:.0f} ms", flush=True)

if a.evict:
    sent, k = 0, 0
    while sent < a.evict:
        n = min(120000, a.evict - sent)
        t, o, lp, pt = chat([{"role": "user", "content": f"Eviction filler {k}.\n\n" + text(int(n * CPT), 33331 * (k + 7))}],
                            max_tokens=1)
        sent += pt or n
        k += 1
    print(f"evict: {sent} tokens in {k} other prompts", flush=True)
    for name in ("P", "Q"):
        t, o, lp, pt = chat(rets[name])
        res["evicted"].append({"conv": name, "ttft": t, "prompt_tokens": pt, "text": o, "lp": lp})
        print(f"evicted {name}: {pt} tokens, first token {t * 1e3:.0f} ms", flush=True)

if a.out:
    json.dump(res, open(a.out, "w"))
