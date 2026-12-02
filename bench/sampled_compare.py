"""Sampled decode of fixed prompts at temperature 1 with fixed seeds, one request at a time, with each token's logprob:
two builds whose drafts and target arithmetic are the same bit for bit give identical tokens and logprobs (vLLM keys
every draw by the request's seed and the token's position).
   python3 -I sampled_compare.py URL OUT.json [MAX_TOKENS=200]      compare: python3 -I sampled_compare.py --cmp A.json B.json"""
import json
import sys
import urllib.request

PROMPTS = [
    "Write a short story about a clockmaker who repairs a clock that runs backwards.",
    "Explain how a refrigerator works to a ten-year-old.",
    "Write a Python class for a bank account with deposit, withdraw and a transaction log.",
    "Describe the city of Lisbon to someone planning a three-day visit.",
    "用三四句话介绍一下茶的历史。",
    "A train leaves at 9:40 and arrives at 13:05. It stops for 12 minutes on the way. How long is it moving? Explain.",
    "Give a recipe for a simple vegetable soup, with quantities.",
    "What were the main causes of the First World War? Answer in one paragraph.",
]

if sys.argv[1] == "--cmp":
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    same, firsts, dmax, nt = 0, [], 0.0, 0
    for x, y in zip(a, b):
        tx, ty = x["tokens"], y["tokens"]
        n = next((i for i, (u, v) in enumerate(zip(tx, ty)) if u != v), min(len(tx), len(ty)))
        same += tx == ty
        nt += len(tx)
        if tx != ty:
            firsts.append(n)
        d = [abs(u - v) for u, v in zip(x["lp"][:n], y["lp"][:n])]
        dmax = max([dmax] + d)
    print(f"{same}/{len(a)} identical ({nt} tokens); first divergence at token {sorted(firsts)}; max |dlogprob| before "
          f"divergence {dmax:.2e}")
    sys.exit()

url, out = sys.argv[1], sys.argv[2]
mt = int(sys.argv[3]) if len(sys.argv) > 3 else 200
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
res = []
for i, p in enumerate(PROMPTS):
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 1.0,
            "seed": 1000 + i, "logprobs": True, "top_logprobs": 1, "reasoning_effort": "none"}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=600))
    c = r["choices"][0]
    lps = (c.get("logprobs") or {}).get("content") or []
    res.append({"prompt": p, "text": c["message"].get("content") or "", "tokens": [t["token"] for t in lps],
                "lp": [t["logprob"] for t in lps]})
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(f"wrote {out}: {len(res)} prompts, {sum(len(x['tokens']) for x in res)} tokens")
