"""Does a draft cut keep the target's distribution? (ink2/dcut.py; the harness of test_block_dist.py, part 2.)

A first-order Markov "language" over a 20,000-token vocabulary; drafts are sampled one step at a time by vLLM's
gumbel_sample (which caches the draft logits), then ink2's kernels cut each sequence's drafts (the drafts after the
cut become -1), then vLLM's rejection_sample verifies. 8 tokens per sequence after a fixed context token; consecutive
pairs at every position and two triples against the exact chain (chi-square, p-values).

Rules: "top" (ink2's default: every draft judged by the top probability of the distribution it is drawn from),
"refined" (the drafts before the decided one judged by their own probabilities instead), "none" (no cut), and the
BIASED CONTROL "biased" (the draft decided by its own probability), which must be flagged.

   python3 test_cut_dist.py [--quick | --long] [--ship]      exit 0: every case as expected
--ship: only the shipped rule's cases, one case without a cut and one biased control (the long run's selection).
Runs in the serving image on the GB300 with this repository on PYTHONPATH (it imports ink2.dcut and vLLM's kernels);
default size 40 s, --long --ship 3 minutes."""
import math
import os
import sys
import time
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_block_dist as B  # noqa: E402
from ink2 import dcut  # noqa: E402
from vllm.triton_utils import triton  # noqa: E402,F401
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample  # noqa: E402

DEV = B.DEV
N, NSTEPS = B.N, B.NSTEPS
say = B.say


MODES = {"refined": dcut.MODE_REFINED, "top": dcut.MODE_TOP, "biased": dcut.MODE_BIASED}
# ink2/dcut.py's defaults: slope, then the intercepts by draft position
SHIP = [0.328, -0.060, -0.135, -0.225, -0.284, -0.318, -0.308, -0.222]


def cut_case(name, K, rule, T=1.0, tau=0.3, slope=1.0, bias=0.0, nmin=0, use_block=False, num_seqs=1 << 18, V=20000,
             top=None, cap=None):
    if B.LONG:
        num_seqs *= 16
    if B.QUICK:
        num_seqs = min(num_seqs, 1 << 15)
    L = B.lang(V)
    S, C = L.S, L.C
    batch = max(256, (65536 * 20000 // V) // (K + 1))
    tt = L.target_table(T, 0)
    P = L.lumped(tt)
    tt_d, ld_d, ctx_d = tt.to(DEV), L.LD.to(DEV), L.CTX.to(DEV)
    cols = [torch.tensor(s, device=DEV) for s in range(NSTEPS)]
    dcut._params(torch.device(DEV))
    if rule != "none":
        dcut.set_params(tau, top or [slope, bias], top or [slope, bias], nmin, mode=MODES[rule], cap=cap)
    dcut._S["kept"].zero_()
    seqs = []
    rounds = tokens = 0
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(name.encode()) + (7 if B.LONG else 0))
    for b0 in range(0, num_seqs, batch):
        nb = min(batch, num_seqs - b0)
        seeds = torch.randint(-(1 << 62), 1 << 62, (nb,), dtype=torch.int64, device=DEV, generator=gen)
        temperature = torch.full((nb,), float(T), dtype=torch.float32, device=DEV)
        pos0 = 100000 + torch.randint(0, 50000, (nb,), dtype=torch.int64, device=DEV, generator=gen)
        cache = DraftLogitsCache(nb, NSTEPS, V, dtype=torch.bfloat16, fill=0.0, device=DEV)
        lq = torch.zeros((nb, dcut.MAXW, 2), dtype=torch.float32, device=DEV)
        out = torch.full((nb, N + K + 2), -1, dtype=torch.int64, device=DEV)
        out[:, 0] = S[0]
        lengths = torch.ones(nb, dtype=torch.int64, device=DEV)
        while True:
            active = (lengths < N + 1).nonzero().flatten()
            n = active.numel()
            if n == 0:
                break
            lens = lengths[active]
            base = pos0[active] + lens - 1
            ds = torch.zeros((n, K + 1), dtype=torch.int64, device=DEV)
            ds[:, 0] = out[active, lens - 1]
            for step in range(K):
                rows = ld_d[ctx_d[ds[:, step]]]
                ds[:, step + 1] = gumbel_sample(rows, active, temperature, seeds, base + step, apply_temperature=True,
                                                is_drafting=True, logits_cache=cache.values,
                                                logits_cache_col=cols[step])
            if rule != "none":
                dk = ds[:, 1:].contiguous()
                idx = active[:, None].expand(n, K).contiguous()
                vals = cache.values
                dcut._conf_kernel[(n, K)](vals, vals.stride(0), vals.stride(1), temperature, idx, idx.stride(0), lq, dk,
                                          dk.stride(0), V, W=dcut.MAXW, BLOCK=8192, num_warps=8)
                dcut._cut_kernel[(n,)](lq, dk, dk.stride(0), dcut._S["par"], dcut._S["kept"], idx, idx.stride(0),
                                       W=dcut.MAXW, NW=K, num_warps=1)
                ds[:, 1:] = dk
            target = tt_d[ctx_d[ds.clamp_min(0).flatten()]]
            positions = (base[:, None] + torch.arange(K + 1, device=DEV)).flatten()
            local = torch.arange(K + 1, device=DEV, dtype=torch.int32).repeat(n)
            cu = torch.arange(n + 1, dtype=torch.int32, device=DEV) * (K + 1)
            sampled, counts = rejection_sample(
                target, cache, ds.flatten(), cu, positions, active.to(torch.int32),
                active.to(torch.int32).repeat_interleave(K + 1), local, temperature, seeds, NSTEPS,
                use_block_verification=use_block, skip_masked_vocab_blocks=False)
            counts = counts.long()
            for col in range(K + 1):
                valid = counts > col
                out[active[valid], lens[valid] + col] = sampled[valid, col]
            lengths[active] += counts
            rounds += n
            tokens += int(counts.sum())
            del target
        seqs.append(out[:, :N + 1].cpu())
        del cache
    x = torch.cat(seqs)
    st = L.CTX[x]
    ns = x.shape[0]
    kept = dcut._S["kept"].tolist()[:K + 1]
    if T == 0:
        chain = [S[0]]
        for _ in range(N):
            chain.append(int(torch.argmax(L.LT[L.CTX[chain[-1]]])))
        return dict(name=name, greedy_ok=bool((x == torch.tensor(chain)).all()), tokens_per_round=tokens / max(1, rounds),
                    seqs=ns, kept=kept)
    res = []
    pi = torch.zeros(C, dtype=torch.float64); pi[L.CTX[S[0]]] = 1.0
    for p in range(1, N + 1):
        joint = pi[:, None] * P
        obs = torch.bincount(st[:, p - 1] * C + st[:, p], minlength=C * C).double()
        res.append((f"pair{p}", *B.chi2_test(obs, joint.flatten() * ns)))
        pi = joint.sum(0)
    for a in (1, 4):
        pa = torch.zeros(C, dtype=torch.float64); pa[L.CTX[S[0]]] = 1.0
        for _ in range(a):
            pa = pa @ P
        trip = pa[:, None, None] * P[:, :, None] * P[None, :, :]
        obs = torch.bincount((st[:, a] * C + st[:, a + 1]) * C + st[:, a + 2], minlength=C ** 3).double()
        res.append((f"triple{a}", *B.chi2_test(obs, trip.flatten() * ns)))
    worst = min(res, key=lambda r: r[3])
    return dict(name=name, res=res, worst=worst, tokens_per_round=tokens / max(1, rounds), seqs=ns, kept=kept)


def main():
    t0 = time.time()
    say(f"device {torch.cuda.get_device_name(0)}; torch {torch.__version__}")
    cases = [
        ("no cut K3", dict(K=3, rule="none"), True),
        ("no cut K7", dict(K=7, rule="none"), True),
        ("cut (refined) K3 tau 0.3", dict(K=3, rule="refined", tau=0.3), True),
        ("cut (refined) K7 tau 0.3", dict(K=7, rule="refined", tau=0.3), True),
        ("cut (refined) K7 tau 0.12 slope 0.5 bias -0.2", dict(K=7, rule="refined", tau=0.12, slope=0.5, bias=-0.2), True),
        ("cut (refined) K7 tau 0.5 slope 2", dict(K=7, rule="refined", tau=0.5, slope=2.0), True),
        ("cut (refined) K7 tau 0.3 T0.7", dict(K=7, rule="refined", tau=0.3, T=0.7), True),
        ("cut (refined) K7 tau 0.3, block verification", dict(K=7, rule="refined", tau=0.3, use_block=True), True),
        ("cut (refined) K7 tau 0.3, never the first draft", dict(K=7, rule="refined", tau=0.3, nmin=1), True),
        ("cut (refined) K7 greedy", dict(K=7, rule="refined", tau=0.3, T=0.0, num_seqs=8192), True),
        ("cut (refined) K7, the model's vocabulary (201,024)", dict(K=7, rule="refined", tau=0.3, V=201024, num_seqs=1 << 16), True),
        ("cut (top probability only) K7 tau 0.3", dict(K=7, rule="top", tau=0.3), True),
        ("shipped rule (top probabilities, fitted estimator, tau 0.16) K5", dict(K=5, rule="top", tau=0.16, top=SHIP), True),
        ("shipped rule K5, temperature 0.7", dict(K=5, rule="top", tau=0.16, top=SHIP, T=0.7), True),
        ("shipped rule K5, temperature 1.3", dict(K=5, rule="top", tau=0.16, top=SHIP, T=1.3), True),
        ("shipped rule K5, the model's vocabulary (201,024)", dict(K=5, rule="top", tau=0.16, top=SHIP, V=201024, num_seqs=1 << 16), True),
        ("shipped rule K5 greedy", dict(K=5, rule="top", tau=0.16, top=SHIP, T=0.0, num_seqs=8192), True),
        ("shipped rule K7, at most 5 drafts kept", dict(K=7, rule="top", tau=0.16, top=SHIP, cap=5), True),
        ("shipped rule K5, tau 0.4 (cuts often)", dict(K=5, rule="top", tau=0.4, top=SHIP), True),
        ("BIASED CONTROL cut (the decided draft's own probability) K7 tau 0.3", dict(K=7, rule="biased", tau=0.3), False),
        ("BIASED CONTROL cut (the decided draft's own probability) K3 tau 0.3", dict(K=3, rule="biased", tau=0.3), False),
    ]
    if "--ship" in sys.argv:
        cases = [c for c in cases if c[0].startswith("shipped") or c[0] in ("no cut K3", cases[-2][0])]
    fails = []
    for name, kw, want_ok in cases:
        r = cut_case(name, **kw)
        if "greedy_ok" in r:
            ok = r["greedy_ok"]
            say(f"{'PASS' if ok == want_ok else 'FAIL'}  {name}: every sequence is the argmax chain: {ok}; "
                f"{r['tokens_per_round']:.3f} tokens per round; drafts kept (0..K): {r['kept']}")
        else:
            p = r["worst"][3]
            ok = p >= B.BIASED_P
            say(f"{'PASS' if ok == want_ok else 'FAIL'}  {name}: {'unbiased' if ok else 'BIASED'} (smallest p {p:.2e} at "
                f"{r['worst'][0]}, {len(r['res'])} tests, {r['seqs']} sequences); {r['tokens_per_round']:.3f} tokens per "
                f"round; drafts kept (0..K): {r['kept']}")
        if ok != want_ok:
            fails.append(name)
    say(f"{'CUT TEST DONE: every case as expected' if not fails else 'CUT TEST FAILED: ' + '; '.join(fails)} "
        f"({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
