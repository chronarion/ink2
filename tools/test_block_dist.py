"""Speculative sampling exactness on the serving image: does the image's rejection sampler, with block verification
("rejection_sample_method": "block") and with the default token-wise rule, emit the target's own distribution over
many rounds? Runs vLLM's own kernels (gumbel_sample for the drafts, writing the draft logits cache; rejection_sample
for the verification and the resampling) on the GPU; no server.

Part 1, the multi-round test of vLLM PR #61161 (as ported by an earlier project for vLLM 0.32, here on this image's
API: DraftLogitsCache, per-step cache columns): a context-free 2-token target, 2 drafts per round, 6 tokens per trial,
32,768 trials; every position's token frequency against the target (chi-square, the PR's ~10-sigma threshold). The
reused-uniforms bug of block verification (vLLM #61114) failed this at 57x and 33x the threshold.

Part 2, closer to the server: a first-order Markov "language" over a 20,000-token vocabulary (three 8,192-token
blocks of the verifier's reductions). Six tokens carry most of the mass and sit in all three blocks (at both edges of
the first boundary); the other 19,994 tokens share one small background mass and one context row. The target's
logits are fp32 and temperature-scaled before verification (as the sampler does); the drafter's are bf16, cached
before temperature (the Inkling DSpark drafter's cache); drafts are sampled one step at a time from the previous
draft token's row with the drafter's position convention (the draft for verification row i keyed by that row's
position, cache column i). Random int64 seeds, positions from ~100K, as the server's. Each case emits 8 tokens per
sequence after a fixed context token, 2^18 sequences; tested: consecutive pairs at every position and the triples
(1,2,3) and (4,5,6) against the exact chain (chi-square, cells pooled to >= 20 expected; p-values). Cases: block and
token-wise at 3 drafts (the C1 width), token-wise at 1 and 2 drafts (also over the model's vocabulary), block at 1
(C2-C16) and 7 drafts, temperature 0.7, a top-k-masked target (drafts may propose masked tokens), greedy (temperature
0: every sequence must be the argmax chain), and a NEGATIVE CONTROL (drafts drawn from one draft distribution, verified
against another) that must be flagged.

   python3 test_block_dist.py [--quick | --long] [--skip-part1] [--only SUBSTRING]      exit 0: every case as expected
   (--long: 16x the sequences in part 2, 2^20 trials in part 1)
"""
import math
import os
import sys
import time
import zlib

import torch

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
if INTERP:                                       # the interpreter has no libdevice log1p (the resample kernel uses it)
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as libdevice

    @triton.jit
    def _log1p(x):
        return tl.log(1.0 + x)

    libdevice.log1p = _log1p

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample  # noqa: E402

DEV = "cpu" if INTERP else "cuda"
QUICK = "--quick" in sys.argv
BIASED_P = 1e-5        # a case is biased if any of its tests has p below this (about 70 tests in all)
fails = []


def say(*a):
    print(*a, flush=True)


def chi2_sf(x, df):
    return float(torch.special.gammaincc(torch.tensor(df / 2.0, dtype=torch.float64),
                                         torch.tensor(x / 2.0, dtype=torch.float64)))


def chi2_test(obs, exp, min_exp=20.0):
    """obs, exp: 1-D float64 tensors (counts). Cells with expected < min_exp are pooled into one cell."""
    obs, exp = obs.double().cpu(), exp.double().cpu()
    if bool(((exp <= 0) & (obs > 0)).any()):     # an outcome the target never produces was emitted
        return float("inf"), 1, 0.0
    big = exp >= min_exp
    o = torch.cat([obs[big], obs[~big].sum().view(1)])
    e = torch.cat([exp[big], exp[~big].sum().view(1)])
    keep = e > 0
    o, e = o[keep], e[keep]
    if e[-1] < 5 and e.numel() > 1:              # a small pooled cell joins the smallest kept cell
        j = int(torch.argmin(e[:-1]))
        e[j] += e[-1]; o[j] += o[-1]; e, o = e[:-1], o[:-1]
    stat = float(((o - e) ** 2 / e).sum())
    df = max(1, e.numel() - 1)
    return stat, df, chi2_sf(stat, df)


# ---------------------------------------------------------------------------------------------- part 1: PR #61161
def pr_case(use_block, probabilistic, num_trials=32768, num_tokens=6, k=2, seed_mode="arange", torch_seed=42):
    torch.manual_seed(torch_seed)
    target_probs = torch.tensor([0.3, 0.7] if probabilistic else [0.5, 0.5], device=DEV)
    draft_row = torch.tensor([0.7, 0.3] if probabilistic else [1.0, 0.0], device=DEV).log()
    temperature = torch.full((num_trials,), 1.0, dtype=torch.float32, device=DEV)
    if seed_mode == "arange":                      # as the PR's test
        seeds = torch.arange(num_trials, dtype=torch.int64, device=DEV)
    elif seed_mode == "offset":                    # fresh small seeds
        seeds = torch.arange(num_trials, dtype=torch.int64, device=DEV) + (1 << 24)
    else:                                          # random int64, as the server draws them
        seeds = torch.randint(-(1 << 62), 1 << 62, (num_trials,), dtype=torch.int64, device=DEV)
    cache = DraftLogitsCache(num_trials, k, 2, dtype=torch.float32, fill=0.0, device=DEV) if probabilistic else None
    cols = [torch.tensor(s, device=DEV) for s in range(k)]
    out = torch.full((num_trials, num_tokens + k), -1, dtype=torch.int64, device=DEV)
    out[:, 0] = torch.multinomial(target_probs, num_trials, replacement=True)
    lengths = torch.ones(num_trials, dtype=torch.int64, device=DEV)
    accepted = 0
    while (lengths < num_tokens).any():
        active = (lengths < num_tokens).nonzero().flatten()
        n = active.numel()
        starts = lengths[active]
        local = torch.arange(k + 1, device=DEV).repeat(n)
        positions = (starts[:, None] + torch.arange(k + 1, device=DEV)).flatten()
        ds = torch.zeros((n, k + 1), dtype=torch.int64, device=DEV)
        ds[:, 0] = out[active, starts - 1]
        if probabilistic:
            for step in range(k):
                ds[:, step + 1] = gumbel_sample(draft_row.expand(n, -1).contiguous(), active, temperature, seeds,
                                                starts + step, apply_temperature=True, is_drafting=True,
                                                logits_cache=cache.values, logits_cache_col=cols[step])
        sampled, counts = rejection_sample(
            target_probs.log().expand(n * (k + 1), -1).contiguous(), cache, ds.flatten(),
            torch.arange(n + 1, dtype=torch.int32, device=DEV) * (k + 1), positions, active,
            active.repeat_interleave(k + 1), local, temperature, seeds, k, use_block_verification=use_block)
        counts = counts.long()
        for col in range(k + 1):
            valid = counts > col
            out[active[valid], starts[valid] + col] = sampled[valid, col]
        lengths[active] += counts
        accepted += int((counts - 1).sum())
    worst, freqs = 0.0, []
    zs = []
    for p in range(num_tokens):
        obs = torch.bincount(out[:, p], minlength=2).double()
        exp = target_probs.double() * num_trials
        stat = float(((obs - exp) ** 2 / exp).sum())
        thr = 1 + 10 * math.sqrt(2)
        worst = max(worst, stat / thr)
        freqs.append(float(obs[0]) / num_trials)
        pt = float(target_probs[0])
        zs.append((float(obs[0]) / num_trials - pt) / math.sqrt(pt * (1 - pt) / num_trials))
    pr_case.last_z = zs
    return accepted, worst, freqs, target_probs.tolist()


# ------------------------------------------------------------------------------------------- part 2: the language
NSTEPS, N = 7, 8           # the drafter's cache columns (num_speculative_tokens of ink2's SPEC); tokens per sequence
LONG = "--long" in sys.argv
_LANGS = {}


class Lang:
    """Six frequent tokens S (most of the mass) and V - 6 background tokens with one shared logit and context row."""

    def __init__(self, V, S):
        self.V, self.S = V, S
        self.M = M = len(S)
        self.C = C = M + 1                        # contexts: the six tokens and "any other token"
        g = torch.Generator().manual_seed(1234)
        lt = torch.randn(C, M, generator=g, dtype=torch.float64) * 1.5
        lt[torch.arange(C), torch.randint(0, M, (C,), generator=g)] += 2.5          # peaked rows
        bg_mass = 0.03 + 0.07 * torch.rand(C, generator=g, dtype=torch.float64)    # background mass 3-10% per row
        ls = torch.logsumexp(lt, dim=1)
        bt = ls + torch.log(bg_mass / (1 - bg_mass)) - math.log(V - M)              # one background logit per row
        ld = lt + 0.8 * torch.randn(C, M, generator=g, dtype=torch.float64)        # the drafter: a noisy copy
        bd = bt + math.log(1.6)                                                      # that over-weights the background
        ld2 = ld + 1.0 * torch.randn(C, M, generator=g, dtype=torch.float64)       # another drafter (negative control)

        def full(sup, bg):
            x = bg[:, None].expand(C, V).clone()
            x[:, S] = sup
            return x

        self.LT, self.LD, self.LD2 = full(lt, bt).float(), full(ld, bd).to(torch.bfloat16), full(ld2, bd).to(torch.bfloat16)
        self.CTX = torch.full((V,), M, dtype=torch.int64)
        self.CTX[S] = torch.arange(M)

    def target_table(self, T, topk):
        """The verifier's fp32 rows per context: logits / T (the sampler's temperature), then top-k (-inf outside)."""
        t = self.LT.clone() if T == 0 else self.LT / torch.tensor(T, dtype=torch.float32)
        if topk:
            thr = torch.topk(t, topk, dim=1).values[:, -1:]
            t = torch.where(t >= thr, t, torch.tensor(float("-inf")))
        return t

    def lumped(self, t):
        """Exact transition matrix over the 7 contexts (the background tokens share one row and are lumped)."""
        p = torch.softmax(t.double(), dim=1)
        P = torch.zeros(self.C, self.C, dtype=torch.float64)
        P[:, :self.M] = p[:, self.S]
        P[:, self.M] = 1.0 - P[:, :self.M].sum(1)
        return P.clamp_min(0)


def lang(V):
    if V not in _LANGS:
        if V == 20000:   # blocks of the verifier's reductions (8,192): 0, 0, 0 (last), 1 (first), 1, 2 (last)
            S = [17, 4099, 8191, 8192, 13001, 19999]
        else:            # spread over the whole vocabulary, both edges of a block boundary, the last token
            S = [17, 65535, 65536, 131071, 150001, V - 1]
        _LANGS[V] = Lang(V, S)
    return _LANGS[V]


def lang_case(name, use_block, K, T=1.0, topk=0, wrong_q=False, num_seqs=1 << 18, V=20000):
    if LONG:
        num_seqs *= 16
    if QUICK:
        num_seqs = min(num_seqs, 1 << 15)
    L = lang(V)
    S, C = L.S, L.C
    batch = max(256, (65536 * 20000 // V) // (K + 1))     # verifier rows per call: about 5 GB of fp32 logits
    if INTERP:
        num_seqs, batch = 64, 32
    tt = L.target_table(T, topk)
    P = L.lumped(tt)
    tt_d, ld_d, ld2_d, ctx_d = tt.to(DEV), L.LD.to(DEV), L.LD2.to(DEV), L.CTX.to(DEV)
    cols = [torch.tensor(s, device=DEV) for s in range(NSTEPS)]
    seqs = []
    rounds = tokens = 0
    acc_pos = torch.zeros(K + 1, dtype=torch.float64)
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(name.encode()) + (7 if LONG else 0))
    for b0 in range(0, num_seqs, batch):
        nb = min(batch, num_seqs - b0)
        seeds = torch.randint(-(1 << 62), 1 << 62, (nb,), dtype=torch.int64, device=DEV, generator=gen)
        temperature = torch.full((nb,), float(T), dtype=torch.float32, device=DEV)
        pos0 = 100000 + torch.randint(0, 50000, (nb,), dtype=torch.int64, device=DEV, generator=gen)
        cache = DraftLogitsCache(nb, NSTEPS, V, dtype=torch.bfloat16, fill=0.0, device=DEV)
        out = torch.full((nb, N + K + 2), -1, dtype=torch.int64, device=DEV)
        out[:, 0] = S[0]                              # the committed context token
        lengths = torch.ones(nb, dtype=torch.int64, device=DEV)
        while True:
            active = (lengths < N + 1).nonzero().flatten()
            n = active.numel()
            if n == 0:
                break
            lens = lengths[active]
            base = pos0[active] + lens - 1            # position of the last committed token
            ds = torch.zeros((n, K + 1), dtype=torch.int64, device=DEV)
            ds[:, 0] = out[active, lens - 1]
            for step in range(K):                     # one draft step at a time, from the previous draft's row
                rows = ld_d[ctx_d[ds[:, step]]]
                ds[:, step + 1] = gumbel_sample(rows, active, temperature, seeds, base + step, apply_temperature=True,
                                                is_drafting=True, logits_cache=cache.values,
                                                logits_cache_col=cols[step])
            if wrong_q:                               # the verifier is told another drafter's distribution
                for step in range(K):
                    cache.values[active, step] = ld2_d[ctx_d[ds[:, step]]]
            target = tt_d[ctx_d[ds.flatten()]]
            positions = (base[:, None] + torch.arange(K + 1, device=DEV)).flatten()
            local = torch.arange(K + 1, device=DEV, dtype=torch.int32).repeat(n)
            cu = torch.arange(n + 1, dtype=torch.int32, device=DEV) * (K + 1)
            sampled, counts = rejection_sample(
                target, cache, ds.flatten(), cu, positions, active.to(torch.int32),
                active.to(torch.int32).repeat_interleave(K + 1), local, temperature, seeds, NSTEPS,
                use_block_verification=use_block, skip_masked_vocab_blocks=bool(topk))
            counts = counts.long()
            for col in range(K + 1):
                valid = counts > col
                out[active[valid], lens[valid] + col] = sampled[valid, col]
            lengths[active] += counts
            rounds += n
            tokens += int(counts.sum())
            acc_pos += torch.bincount(counts.cpu(), minlength=K + 2)[1:K + 2].double()
            del target
        seqs.append(out[:, :N + 1].cpu())
        del cache
    x = torch.cat(seqs)                               # [num_seqs, N + 1], column 0 = the context token
    st = L.CTX[x]                                     # states 0..6
    ns = x.shape[0]
    res = []
    if T == 0:                                        # greedy: the argmax chain, every sequence
        chain = [S[0]]
        for _ in range(N):
            chain.append(int(torch.argmax(L.LT[L.CTX[chain[-1]]])))
        ok = bool((x == torch.tensor(chain)).all())
        return dict(name=name, greedy_ok=ok, tokens_per_round=tokens / max(1, rounds), seqs=ns)
    pi = torch.zeros(C, dtype=torch.float64); pi[L.CTX[S[0]]] = 1.0
    for p in range(1, N + 1):                         # pair (x_{p-1}, x_p); for p = 1 x_0 is fixed
        joint = pi[:, None] * P
        obs = torch.bincount(st[:, p - 1] * C + st[:, p], minlength=C * C).double()
        res.append((f"pair{p}", *chi2_test(obs, joint.flatten() * ns)))
        pi = joint.sum(0)
    for a in (1, 4):                                  # triples (x_a, x_a+1, x_a+2)
        pa = torch.zeros(C, dtype=torch.float64); pa[L.CTX[S[0]]] = 1.0
        for _ in range(a):
            pa = pa @ P
        trip = pa[:, None, None] * P[:, :, None] * P[None, :, :]
        obs = torch.bincount((st[:, a] * C + st[:, a + 1]) * C + st[:, a + 2], minlength=C ** 3).double()
        res.append((f"triple{a}", *chi2_test(obs, trip.flatten() * ns)))
    worst = min(res, key=lambda r: r[3])
    dist = acc_pos / acc_pos.sum()
    return dict(name=name, res=res, worst=worst, tokens_per_round=tokens / max(1, rounds), seqs=ns,
                counts_dist=[round(float(v), 4) for v in dist])


def main():
    t0 = time.time()
    say(f"device {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu (TRITON_INTERPRET)'}; torch {torch.__version__}")
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    if "--part1-extra" in sys.argv:              # the PR test's cases at 2^22 trials, three kinds of seeds
        for seed_mode in ("arange", "offset", "random"):
            for use_block in (False, True):
                for prob in (False, True):
                    acc, worst, freqs, tp = pr_case(use_block, prob, num_trials=1 << 22, seed_mode=seed_mode,
                                                    torch_seed=43)
                    say(f"part1x seeds={seed_mode} block={use_block} probabilistic_draft={prob} accepted={acc} "
                        f"worst chi2/threshold={worst:.2f} z per position "
                        + " ".join(f"{z:+.2f}" for z in pr_case.last_z))
        sys.exit(0)
    if "--skip-part1" not in sys.argv:
        bad = 0
        for use_block in (False, True):
            for prob in (False, True):
                acc, worst, freqs, tp = pr_case(use_block, prob, **({"num_trials": 64} if INTERP else
                                                                    {"num_trials": 1 << 20} if LONG else {}))
                bad += worst > 1
                say(f"part1 block={use_block} probabilistic_draft={prob} target={[round(v, 3) for v in tp]} "
                    f"accepted={acc} worst chi2/threshold={worst:.2f} "
                    + " ".join(f"p{p}:{f:.4f}" for p, f in enumerate(freqs)))
        say(f"part1 (PR #61161 multi-round test): {bad} of 4 cases biased")
        if bad:
            fails.append("part1")
    cases = [
        ("block K3 T1", dict(use_block=True, K=3)),
        ("standard K3 T1", dict(use_block=False, K=3)),
        ("standard K1 T1", dict(use_block=False, K=1)),
        ("standard K2 T1", dict(use_block=False, K=2)),
        ("standard K2 T1, the model's vocabulary (201,024)", dict(use_block=False, K=2, V=201024, num_seqs=1 << 16)),
        ("block K1 T1", dict(use_block=True, K=1)),
        ("block K7 T1", dict(use_block=True, K=7)),
        ("block K3 T0.7", dict(use_block=True, K=3, T=0.7)),
        ("block K3 T1 top-k 3", dict(use_block=True, K=3, topk=3)),
        ("standard K3 T1 top-k 3", dict(use_block=False, K=3, topk=3)),
        ("block K3 greedy", dict(use_block=True, K=3, T=0.0, num_seqs=8192)),
        ("standard K3 greedy", dict(use_block=False, K=3, T=0.0, num_seqs=8192)),
        ("block K3 T1, the model's vocabulary (201,024)", dict(use_block=True, K=3, V=201024, num_seqs=1 << 16)),
        ("NEGATIVE CONTROL block K3, verified against another draft distribution", dict(use_block=True, K=3, wrong_q=True)),
    ]
    summary = {}
    for name, kw in cases:
        if only and only not in name:
            continue
        t1 = time.time()
        r = lang_case(name, **kw)
        summary[name] = r
        if "greedy_ok" in r:
            say(f"part2 {name}: {'PASS' if r['greedy_ok'] else 'FAIL'} every sequence = the argmax chain "
                f"({r['seqs']} sequences), tokens per round {r['tokens_per_round']:.3f} ({time.time() - t1:.0f} s)")
            if not r["greedy_ok"]:
                fails.append(name)
            continue
        neg = name.startswith("NEGATIVE")
        biased = r["worst"][3] < BIASED_P
        ok = biased if neg else not biased
        say(f"part2 {name}: {'PASS' if ok else 'FAIL'} ({'biased, as it must be' if neg and biased else 'BIASED' if biased else 'no bias'}): "
            f"worst {r['worst'][0]} chi2 {r['worst'][1]:.1f} / df {r['worst'][2]} p {r['worst'][3]:.2e}; "
            f"tokens per round {r['tokens_per_round']:.4f}, accepted drafts per round 0..K {r['counts_dist']}; "
            f"{r['seqs']} sequences ({time.time() - t1:.0f} s)")
        say("    " + "  ".join(f"{t} {s:.1f}/{d} p={p:.3g}" for t, s, d, p in r["res"]))
        if not ok:
            fails.append(name)
    a, b = summary.get("block K3 T1"), summary.get("standard K3 T1")
    if a and b:
        say(f"part2 tokens per round at 3 drafts on the same language: block {a['tokens_per_round']:.4f} vs token-wise "
            f"{b['tokens_per_round']:.4f} ({100 * (a['tokens_per_round'] / b['tokens_per_round'] - 1):+.2f}%)")
    say(f"BLOCK DIST TEST DONE in {time.time() - t0:.0f} s: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
