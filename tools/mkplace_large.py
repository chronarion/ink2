"""A larger set of experts in GPU memory for a placement whose RTX band must stay as it is (the fast profile: the
band's experts are fixed by their 3-bit files), for a smaller KV cache per token (KV_BITS=8). The reverse of
mkplace_small.py: experts join the GPU set in blocks of STEP from the most used ones behind the band (Grace memory),
the layer whose next block has the most rows per byte first, until the budget is spent. The band keeps its experts and
their order: only its position in each layer's order moves.

   python3 mkplace_large.py COUNTS.json BASE.json HBM_GiB OUT.json [STEP=16]
   LAYOUT=nvfp4 (default: every layer's experts as NVFP4, as with the fast profile's INK2_EXPERT_OVERRIDE) | native
   SF6=1, SF6_MAX: the budget with 6-bit scale codes, as tools/mkplace.py"""
import json
import os
import sys

C = json.load(open(sys.argv[1])); P = json.load(open(sys.argv[2]))
budget = float(sys.argv[3]) * 2 ** 30
step = int(sys.argv[5]) if len(sys.argv) > 5 else 16
L, E = 48, 384
NV, MX = 17915904, 32845824
if os.environ.get("SF6", "0") == "1":
    NV = 17418240
    budget -= int(os.environ.get("SF6_MAX", "288")) * 1990656
b = [NV if (l < 40 or os.environ.get("LAYOUT", "nvfp4") == "nvfp4") else MX for l in range(L)]
order = [P["layers"][str(l)] for l in range(L)]
H = [int(P["hot"][str(l)]) for l in range(L)]
W = [int(P.get("warm", {}).get(str(l), 0)) for l in range(L)]
# behind the band, most used first
cold = [sorted(order[l][H[l] + W[l]:], key=lambda e: (-C[str(l)][e], e)) for l in range(L)]
add = [0] * L
used = sum(b[l] * H[l] for l in range(L))
while True:
    cand = [(sum(C[str(l)][e] for e in cold[l][add[l]:add[l] + step]) / (step * b[l]), l) for l in range(L)
            if add[l] + step <= len(cold[l]) and used + b[l] * step <= budget]
    if not cand:
        break
    v, l = max(cand)
    add[l] += step
    used += b[l] * step
out = dict(P)
out["layers"] = {str(l): order[l][:H[l]] + cold[l][:add[l]] + order[l][H[l]:H[l] + W[l]] + cold[l][add[l]:]
                 for l in range(L)}
hot = [H[l] + add[l] for l in range(L)]
out["hot"] = {str(l): hot[l] for l in range(L)}
if "warm" in P:
    out["warm"] = {str(l): W[l] for l in range(L) if W[l]}
for l in range(L):
    assert sorted(out["layers"][str(l)]) == list(range(E))
    assert out["layers"][str(l)][hot[l]:hot[l] + W[l]] == order[l][H[l]:H[l] + W[l]]
json.dump(out, open(sys.argv[4], "w"))
tot = sum(sum(C[str(l)]) for l in range(L))
cap = sum(sum(C[str(l)][e] for e in out["layers"][str(l)][:hot[l]]) for l in range(L))
print(f"{sys.argv[4]}: {sum(hot)} experts in GPU memory ({used / 2**30:.1f} GiB; base {sum(H)}), hot sizes "
      f"{sorted(set(hot))}, hot row mass {cap / tot:.3f}; band unchanged ({sum(W)} experts)")
