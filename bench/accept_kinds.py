"""Drafting by kind of text: for each kind (code, chat, Chinese, math, English prose), PROMPTS prompts that
mixed_bench.py does not use, answered with 512 tokens each (ignore_eos, temperature 1, default reasoning), STREAMS at a
time; from the server's speculative-decoding counters (/metrics) before and after each kind: tokens per step (1 +
accepted drafts per step), the share of drafts accepted, accepted drafts by position, and generated tokens per second.
Needs a server that drafts (SPEC).
   python3 -I accept_kinds.py URL [STREAMS=1] [PROMPTS=8]"""
import glob
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

URL = sys.argv[1]
STREAMS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PROMPTS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
raw = json.load(open(os.environ.get("INK2_CORPUS", "/data/scratch/kld/corpus/raw.json")))
used = random.Random(7)                 # mixed_bench.py's draws, to leave them out
wiki = "".join(raw["wikitext_test"]).split(" = ")
long_wiki = [c for c in wiki if len(c) > 2000]
used_wiki = {id(c) for c in used.sample(long_wiki, 12)}
used_chat = {id(c) for c in used.sample(raw["no_robots_test"], 12)}
used_math = {id(q) for q in used.sample(raw["gsm8k_test"], 12)}
used_zh = {id(d) for d in used.sample(raw["zhwiki"], 8)}
rnd = random.Random(11)
kinds = {}
kinds["code"] = []
for f in sorted(glob.glob(os.path.join(os.environ.get("INK2_CODE_DIR", "/data/scratch/kld/calib"), "*.py")))[8:]:
    src = open(f, errors="replace").read()
    kinds["code"].append([{"role": "user", "content": "Explain what this code does:\n\n```\n" + src[:8000] + "\n```"}])
kinds["code"] = rnd.sample(kinds["code"], min(PROMPTS, len(kinds["code"])))
chat = []
for conv in raw["no_robots_test"]:
    if id(conv) in used_chat:
        continue
    msgs = [m for m in conv if m["role"] in ("system", "user", "assistant")]
    while msgs and msgs[-1]["role"] == "assistant":
        msgs = msgs[:-1]
    if msgs:
        chat.append(msgs)
kinds["chat"] = rnd.sample(chat, PROMPTS)
kinds["chinese"] = [[{"role": "user", "content": "请总结下面的文章：\n\n" + d["text"][:4000]}]
                    for d in rnd.sample([d for d in raw["zhwiki"] if id(d) not in used_zh], PROMPTS)]
kinds["math"] = [[{"role": "user", "content": q["q"]}]
                 for q in rnd.sample([q for q in raw["gsm8k_test"] if id(q) not in used_math], PROMPTS)]
kinds["prose"] = [[{"role": "user", "content": "Summarize this article:\n\n" + c[:6000]}]
                  for c in rnd.sample([c for c in long_wiki if id(c) not in used_wiki], PROMPTS)]
model = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]


def counters():
    text = urllib.request.urlopen(URL + "/metrics", timeout=60).read().decode()
    out = {}
    for line in text.splitlines():
        m = re.match(r"(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens)_total)\{[^}]*\} ([0-9.e+]+)", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\} ([0-9.e+]+)',
                     line)
        if m:
            out[f"pos{m.group(1)}"] = out.get(f"pos{m.group(1)}", 0.0) + float(m.group(2))
    return out


def ask(msgs, tok):
    body = {"model": model, "messages": msgs, "max_tokens": 512, "ignore_eos": True, "temperature": 1.0}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    with lock:
        tok.append(r["usage"]["completion_tokens"])


lock = threading.Lock()
total = {}
for kind, prompts in kinds.items():
    before, tok = counters(), []
    t0 = time.time()
    queue = list(prompts)

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                msgs = queue.pop(0)
            ask(msgs, tok)
    ts = [threading.Thread(target=worker) for _ in range(STREAMS)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    dt = time.time() - t0
    after = counters()
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
    for k, v in d.items():
        total[k] = total.get(k, 0.0) + v
    drafts = d.get("vllm:spec_decode_num_drafts_total", 0.0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    dtok = d.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    pos = [d.get(f"pos{i}", 0.0) / drafts for i in range(7) if drafts and d.get(f"pos{i}", 0.0) > 0]
    print(f"KIND {kind:8s} streams {STREAMS}: tokens per step {1 + acc / max(drafts, 1):.3f}, drafts accepted "
          f"{100 * acc / max(dtok, 1):.1f}% ({acc:.0f} of {dtok:.0f}), by position " + " ".join(f"{p:.3f}" for p in pos)
          + f"; {sum(tok)} tokens in {dt:.1f} s = {sum(tok) / dt:.1f} tok/s", flush=True)
drafts = total.get("vllm:spec_decode_num_drafts_total", 0.0)
acc = total.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
print(f"ALL kinds, streams {STREAMS}: tokens per step {1 + acc / max(drafts, 1):.3f} over {drafts:.0f} steps")
