"""Prefix-cache behaviour of a server: how many prompt tokens each request found cached, for a fixed sequence of requests
(a long prompt, the same prompt again, the next turn of that conversation, a fork that shares only the first part, a
short unrelated prompt). Reads the server's prefix-cache counters (/metrics) before and after each request, and the
usage block if it carries cached tokens. Two builds that cache alike print the same numbers.
   python3 -I prefix_check.py [URL] [--tokens 20000] [--out OUT.json]"""
import argparse
import json
import random
import re
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url", nargs="?", default="http://127.0.0.1:8111")
ap.add_argument("--tokens", type=int, default=20000)
ap.add_argument("--out", default="")
a = ap.parse_args()
base = a.url.rstrip("/").removesuffix("/v1")


def counters():
    text = urllib.request.urlopen(base + "/metrics", timeout=30).read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or "prefix_cache" not in line:
            continue
        m = re.match(r"([\w:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
random.seed(11)
words = ("river stone lantern copper meadow signal harbor quiet orbit velvet thunder garden ledger compass marble "
         "ember falcon willow canyon prism anchor saddle beacon glacier pepper violet timber summit nickel").split()


def text(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(words) for _ in range(n_words))


long_a = text(int(a.tokens * 0.75), 1)
long_b = text(int(a.tokens * 0.25), 2)
fork_tail = text(int(a.tokens * 0.25), 3)


def ask(messages, max_tokens=24):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["choices"][0]["message"].get("content") or "", r.get("usage", {})


first = [{"role": "user", "content": long_a + " " + long_b + "\nName three of the words above."}]
cases = [("long prompt", first), ("same prompt again", first)]
results = []
for name, msgs in cases:
    c0 = counters()
    reply, usage = ask(msgs)
    c1 = counters()
    results.append((name, usage, {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}))
    if name == "long prompt":
        answer = reply
turn2 = first + [{"role": "assistant", "content": answer}, {"role": "user", "content": "Now name two more."}]
fork = [{"role": "user", "content": long_a + " " + fork_tail + "\nName three of the words above."}]
short = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
for name, msgs in (("next turn", turn2), ("fork (shares the first 75%)", fork), ("short unrelated", short)):
    c0 = counters()
    _, usage = ask(msgs)
    c1 = counters()
    results.append((name, usage, {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}))
rows = []
for name, usage, d in results:
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    rows.append({"case": name, "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached, "counters": d})
    dd = ", ".join(f"{k.split(':')[-1]} +{v:.0f}" for k, v in sorted(d.items()) if v)
    print(f"{name:30s} prompt {usage.get('prompt_tokens')}, usage cached {cached}; {dd}")
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
