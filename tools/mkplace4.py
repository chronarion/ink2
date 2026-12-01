"""Placement of the exact RTX band (ink2/band4.py, ink2.sh BAND4=1): which non-hot experts also live on the RTX as
their official bytes, from decode routing counts.

    python3 mkplace4.py COUNTS.json BASE.json RTX_GB OUT.json [RULE=nv|all] [STEP=1]
    COUNTS.json  {"<layer>": [rows per checkpoint expert id]} (placement/counts-gen.json: INK2_COUNT, decode only)
    BASE.json    the standard profile's placement (placement/gen-count*.json): "layers" = each layer's experts, most
                 used first, "hot" = experts kept in GB300 memory. It stays as it is.
    OUT.json     BASE + "warm": {"<layer>": W}: positions [H, H + W) of the layer's order go to the RTX, the rest
                 [H + W, 384) stays in Grace memory.
RULE: every non-hot expert is ranked by its decode count (= how often a step would otherwise read it over NVLink-C2C);
experts are taken in that order while the RTX budget lasts, each costing its own bytes (NVFP4 17.9 MB, MXFP8 32.8 MB).
A read saved is worth bytes / C2C rate and costs the same bytes of RTX memory, so the count alone ranks them, whatever
the format ("all"). "nv" keeps layers 40-47 (MXFP8 in the official checkpoint) off the RTX. At most 256 per layer
(rtx4/moe4i.cu). STEP rounds every W down to a multiple (the band's routing needs no compile key per W).
MX_SAME=OTHER.json: layers 40-47 get exactly OTHER's band (BASE built with mkplace.py MX_SAME=OTHER); the budget's rest
goes to NVFP4 experts.
MX_KEEP=OTHER.json: in layers 40-47 the band takes only experts that OTHER (an earlier band placement) has on the
RTX. An MXFP8 expert's sums are rounded in another order on the RTX than on the GB300, so with this (and a BASE built
with mkplace.py's MX_MIN=OTHER) no MXFP8 expert is computed on the RTX that was not before; NVFP4 experts give the same
bits on either GPU.

With numpy it then prints a timing MODEL of the MoE's critical path per layer and step for the standard profile (hot +
C2C) and for the band, rows of a step picking experts independently with the counts' frequencies (unrelated
conversations; streams that share a prompt route more narrowly and the promotion follows them):
    hot  = 12 + bytes / 6.3 TB/s        GB300 GEMMs + activation
    band = 27 + bytes / RTX_RATE        hand-offs 9, staging 5, kernel chain 13; RTX_RATE 1.5 TB/s (measured: 11.8-12.3
                                        us per NVFP4 expert with the fast build)
    tail = 25 + bytes / 0.346 TB/s      in-place C2C reads
    layer = FIXED(rows) + max(hot, band, tail);  FIXED = attention, routing, combine, per-step work / 48
The constants come from traces of 2026-11-28; treat the absolute numbers as estimates.
"""
import json
import os
import sys

try:
    import numpy as np
except ImportError:                 # the placement itself needs no numpy; the timing model does
    np = None

L, E, NV, MX, NBMAX = 48, 384, 17915904, 32845824, 256
SIZE = [NV if l < 40 else MX for l in range(L)]
RTX_RATE = float(os.environ.get("RTX_RATE", "1.5"))              # TB/s = MB/us
HBM_RATE, C2C_RATE = 6.3, 0.346
FIXED = {1: 100.0, 4: 124.0, 8: 135.0, 16: 152.0, 32: 159.0}     # us per layer outside the MoE's expert branches
# (rows per step, tokens per step, label): DSpark widths 3 drafts at 1 request, 1 draft at 2-16 (acceptance 2.15 / 1.61)
SCEN = [(1, 1.0, "C1, no drafts"), (4, 2.15, "C1, 3 drafts"), (8, 8.0, "C8, no drafts"), (16, 12.9, "C8, 1 draft"),
        (16, 16.0, "C16, no drafts"), (32, 25.9, "C16, 1 draft")]


def load(counts, base):
    C = json.load(open(counts)); P = json.load(open(base))
    tok = sum(C["1"]) / 8.0
    order = [P["layers"][str(l)] for l in range(L)]
    H = [int(P["hot"][str(l)]) for l in range(L)]
    p = [[C[str(l)][e] / tok for e in order[l]] for l in range(L)]                # pick probability by position
    return P, order, H, p


def fill(H, p, budget, rule, step=1):
    top = [E] * L
    if os.environ.get("MX_KEEP"):     # layers 40-47: only experts that this placement already has on the RTX
        K = json.load(open(os.environ["MX_KEEP"]))
        for l in range(40, L):
            top[l] = int(K["hot"][str(l)]) + int(K.get("warm", {}).get(str(l), 0))
    W, used = [0] * L, 0.0
    if os.environ.get("MX_SAME"):     # layers 40-47: the band exactly as in this placement (same base hot counts there)
        K = json.load(open(os.environ["MX_SAME"]))
        for l in range(40, L):
            assert H[l] == int(K["hot"][str(l)]), "MX_SAME: build BASE with mkplace.py MX_SAME too"
            W[l] = int(K.get("warm", {}).get(str(l), 0)); used += SIZE[l] * W[l]; top[l] = H[l]
    cand = sorted(((p[l][i], l, i) for l in range(L) for i in range(H[l], top[l]) if rule == "all" or l < 40), key=lambda t: (-t[0], t[1], t[2]))
    for q, l, i in cand:
        if i != H[l] + W[l] or W[l] >= min(NBMAX, E - H[l] - 1):
            continue                                              # a layer's experts are taken in its own order
        if used + SIZE[l] > budget:
            continue
        W[l] += 1; used += SIZE[l]
    if step > 1:
        W = [w // step * step for w in W]
    return W


def model(H, p, W, rows, steps=1500, seed=0):
    """mean critical path (us) of the MoE's expert branches per layer-step, split NVFP4 / MXFP8 layers, and the mean
    distinct experts / bytes per tier"""
    rng = np.random.default_rng(seed)
    out = {}
    tot = 0.0
    for grp, ls in (("nv", range(0, 40)), ("mx", range(40, 48))):
        acc = dict(crit=0.0, hot=0.0, band=0.0, tail=0.0, nb=0.0, nt=0.0, ptail=0.0)
        for l in ls:
            hit = (rng.random((steps, rows, E)) < np.asarray(p[l])[None, None, :]).any(1)   # [steps, E] expert used this step
            nh = hit[:, :H[l]].sum(1); nb = hit[:, H[l]:H[l] + W[l]].sum(1); nt = hit[:, H[l] + W[l]:].sum(1)
            mb = SIZE[l] / 1e6
            t_hot = 12.0 + nh * mb / HBM_RATE
            t_band = np.where(nb > 0, 27.0 + nb * mb / RTX_RATE, 0.0)
            t_tail = np.where(nt > 0, 25.0 + nt * mb / C2C_RATE, 0.0)
            crit = np.maximum(np.maximum(t_hot, t_band), t_tail)
            acc["crit"] += crit.mean(); acc["hot"] += t_hot.mean(); acc["band"] += t_band.mean(); acc["tail"] += t_tail.mean()
            acc["nb"] += nb.mean(); acc["nt"] += nt.mean(); acc["ptail"] += (nt > 0).mean()
            tot += crit.mean()
        out[grp] = {k: v / len(ls) for k, v in acc.items()}
    out["step_ms"] = (L * FIXED[rows] + tot) / 1e3
    return out


def main():
    counts, base, gb, outp = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    rule = sys.argv[5] if len(sys.argv) > 5 else "all"
    step = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    P, order, H, p = load(counts, base)
    W = fill(H, p, gb * 1e9, rule, step)
    P = dict(P, warm={str(l): W[l] for l in range(L) if W[l]})
    json.dump(P, open(outp, "w"))
    mass = lambda sel: sum(p[l][i] for l, i in sel) / (8.0 * L)
    warm = [(l, i) for l in range(L) for i in range(H[l], H[l] + W[l])]
    tail = [(l, i) for l in range(L) for i in range(H[l] + W[l], E)]
    print(f"{outp}: rule {rule}, RTX {sum(SIZE[l] * W[l] for l in range(L)) / 1e9:.1f} GB of {gb:.0f}: {sum(W)} experts "
          f"({sum(W[:40])} NVFP4, {sum(W[40:])} MXFP8), per layer {min(W)}..{max(W)}, layers 40-47 {W[40:]}")
    print(f"decode row mass: hot {1 - mass(warm) - mass(tail):.4f} ({sum(H)} experts), RTX {mass(warm):.4f}, Grace {mass(tail):.4f} "
          f"({len(tail)} experts, {sum(SIZE[l] for l, _ in tail) / 1e9:.0f} GB)")
    if np is None:
        print("(no numpy here: the timing model is skipped)")
        return
    print(f"\ntiming model (RTX at {RTX_RATE} TB/s; see the docstring): MoE critical path per layer-step in us [NVFP4 layers | MXFP8 layers]")
    print(f"{'traffic':16s} {'today: hot + C2C':>34s} {'band4':>46s} {'step ms':>15s} {'tok/s':>13s} {'gain':>6s}")
    for rows, tps, label in SCEN:
        a, b = model(H, p, [0] * L, rows), model(H, p, W, rows)
        f = lambda m: f"{m['nv']['crit']:5.0f} | {m['mx']['crit']:5.0f}"
        g = lambda m: f"(RTX {m['nv']['nb']:.1f} / {m['mx']['nb']:.1f} exp, tail {m['nv']['nt']:.2f} / {m['mx']['nt']:.2f})"
        print(f"{label:16s} {f(a):>14s} (tail {a['nv']['nt']:.1f} / {a['mx']['nt']:.1f} exp) {f(b):>14s} {g(b):>32s} "
              f"{a['step_ms']:6.2f} -> {b['step_ms']:5.2f} {tps / a['step_ms'] * 1e3:5.0f} -> {tps / b['step_ms'] * 1e3:4.0f} {a['step_ms'] / b['step_ms'] - 1:+6.0%}")


if __name__ == "__main__":
    main()
