"""GPU benchmark of the int8 drafter kernel (ink2/draftw8.py) against the image's bf16 path, shape by shape.

For every drafter shape (qkv, o, gate_up, down, the context projection, the LM head for the base logits, the fold)
and the row counts of 1-16 requests: the image's bf16 product (ops/linear.py's linear: FlashInfer's CuTe DSL kernels
up to 32 rows, cuBLAS above; the fold: torch.addmm with its bias) and the int8 kernel with each candidate tile
configuration. Timing: a CUDA graph of G calls that rotate over enough copies of the weight to exceed three times the
L2 cache (every call reads its weight from HBM, as in a decode step), replayed 3 times to warm, then 7 timed replays;
the median per call. Every candidate's output is checked against a float64 reference before it can win.
On Blackwell GPUs also the Gluon kernel (ink2/draftw8g.py) with draftw8g.candidates' configurations per row class (up
to 128 rows); the JSON's "gbest" holds its best configuration per (N, K, row class) next to the Triton kernel's "best".
   In the serving image, with this repository mounted, on the GB300 alone:
     python3 -I tools/bench_draftw8.py [--quick] [--wide] [--no-gluon] [--gluon-only] [--out results.json] [shape ...]
   --quick: the configuration the kernel would pick today only; --wide: more stage counts for the 8-row calls;
   --gluon-only: the bf16 path and the Gluon kernel (the Triton kernel's sweep from an earlier JSON, --triton FILE).
   Prints a table and the best configuration of every (N, K, row class) as a _CFG literal (and _GCFG)."""
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from ink2 import draftw8 as W  # noqa: E402

QUICK = "--quick" in sys.argv
WIDE = "--wide" in sys.argv
NO_GLUON = "--no-gluon" in sys.argv
GLUON_ONLY = "--gluon-only" in sys.argv
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), None)
TRITON_JSON = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--triton"), None)
ARGS = [a for i, a in enumerate(sys.argv[1:], 1)
        if not a.startswith("--") and sys.argv[i - 1] not in ("--out", "--triton")]
DEV = torch.device("cuda")
SHAPES = [("qkv", 8192, 4608, False), ("o", 4608, 6144, False), ("gate_up", 36864, 4608, False),
          ("down", 4608, 18432, False), ("kv_ctx", 2048, 4608, False), ("head", 201024, 4608, False),
          ("fold", 201024, 256, True)]
# rows of the calls at 1, 2, 4, 8, 16 requests (head: the used rows with INK2_DRAFT_TRIM, then all 7 per request)
ROWS = {"qkv": [8, 16, 32, 64, 128], "o": [8, 16, 32, 64, 128], "gate_up": [8, 16, 32, 64, 128],
        "down": [8, 16, 32, 64, 128], "kv_ctx": [8, 16, 32, 64, 128], "head": [3, 2, 4, 8, 16, 7, 14, 28, 56, 112],
        "fold": [1, 2, 4, 8, 16]}
torch.backends.cuda.matmul.allow_tf32 = False
L2 = torch.cuda.get_device_properties(DEV).L2_cache_size
SMS = torch.cuda.get_device_properties(DEV).multi_processor_count
torch.manual_seed(0)


def copies(nbytes):
    return max(1, math.ceil(3 * L2 / nbytes))


def timed(fn_list, reps=7):
    """median us per call of a CUDA graph that runs every function of fn_list once (in order)"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fn_list:
            f()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fn_list:
            f()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / len(fn_list))
    del g
    torch.cuda.empty_cache()                # (the graph's outputs: hundreds of graphs in a sweep)
    return statistics.median(ts)


def grid(n, k, bm):
    """the core grid of tile configurations for a row class"""
    out = []
    bns = [b for b in ((32, 64, 128) if bm <= 32 else (64, 128, 256)) if n % b == 0] or [64]
    bks = [b for b in ((128, 256) if bm <= 32 else (64, 128)) if k % b == 0] or [k]
    warps = (4,) if bm <= 32 else (8,)
    stage_list = (3, 4, 6) if (WIDE and bm <= 16) else ((4,) if bm <= 32 else (3,))
    for bn in bns:
        tiles = -(-n // bn)
        for bk in bks:
            splits = W._splits(k, bk)
            pick = {1} if tiles >= SMS else set()
            for want in (1, 2):
                sp = next((s for s in splits if tiles * s >= want * SMS), splits[-1])
                if sp <= 16:
                    pick.add(sp)
            for sp in sorted(pick):
                for wp in warps:
                    for st in stage_list:
                        for sw in (0, 1):
                            # (WSPEC: Triton 3.8 compiles this loop the same with and without it; not swept)
                            out.append((bn, bk, sp, wp, st, sw, 0))
    return out


def fits(cfg, n, k, bm):
    bn, bk, sp, wp, st, sw, ws = cfg
    if bm > 32 and bk > 128:
        bk = 128
    if bm <= 32 and wp > 4:
        wp = 4
    if bm < 64:
        ws = 0
    if k % (sp * bk):
        return None
    return (bn, bk, sp, wp, st, sw, ws)


def candidates(n, k, bm, ranked):
    """the default first; the core grid for the 8-row and 128-row classes; the other classes: the best few of the
    classes measured so far (adapted to the class) and the default"""
    d = W.config(n, k, bm)[1:]
    if QUICK:
        return [d]
    if bm in (8, 128) or not ranked:
        out = grid(n, k, bm)
    else:
        out = []
        for c in ranked:
            f = fits(c, n, k, bm)
            if f is not None and f not in out:
                out.append(f)
    return [d] + [c for c in out if c != d]


def precompile(cfgs, n, k, x, w8, bias):
    """compile the candidates' kernels on a few threads before anything is timed (no launches)"""
    import concurrent.futures as cf
    cvt, ptxas = W._cvt(DEV)
    ws_p, ws_c = W._WS[DEV]

    def one(cfg):
        bn, bk, sp, wp, st, sw, ws = cfg
        W._w8_kernel.warmup(x, w8.q, w8.scale, bias if bias is not None else w8.scale, x, ws_p if sp > 1 else x,
                            ws_c if sp > 1 else x, x.shape[0], 1, x.stride(0), 0, W.WS_ROWS, grid=(1,), N=n, K=k,
                            BM=W.row_class(x.shape[0]), BN=bn, BK=bk, SPLIT=sp, EVEN_N=n % bn == 0,
                            HAS_BIAS=bias is not None, CVT=cvt, SWAP=bool(sw), WSPEC=bool(ws), USE_PDL=W.PDL,
                            FENCE=True, IDOT=False, ROT=0, num_warps=wp, num_stages=st, launch_pdl=W.PDL)
    with W._ptxas(ptxas), cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(one, cfgs))


def check(y, x, w8, bias):
    """largest |y - reference| in units of the tolerance (tools/test_draftw8.py's: one bf16 step + 2^-16 of
    sum |x w|); the reference in fp32 without TF32 (the GB300's float64 is too slow for this)"""
    x2 = x.float()
    worst = 0.0
    for n0 in range(0, w8.n, 32768):
        wd = w8.q[n0:n0 + 32768].float() * w8.scale[n0:n0 + 32768][:, None]
        ref, mag = x2 @ wd.T, x2.abs() @ wd.abs().T
        if bias is not None:
            ref = ref + bias[n0:n0 + 32768].float()
        ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -126))) - 7)
        worst = max(worst, ((y[:, n0:n0 + 32768].float() - ref).abs() / (ulp + mag * 2.0 ** -16)).max().item())
    return worst


def gluon_ok():
    return not NO_GLUON and W._G is not None and W._gluon_arch(DEV)


def gprecompile(cfgs, n, k, x, w8, bias):
    """compile the Gluon candidates on a few threads before anything is timed (no launches)"""
    import concurrent.futures as cf
    cvt, ptxas = W._cvt(DEV)
    ws_p, ws_c = W._WS[DEV]
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=DEV)

    def one(cfg):           # (the arguments w8_linear passes: the output in place of an unused workspace)
        split = cfg[2] > 1
        W._G.launch(x, w8, bias, out, cfg, ws_p if split else out, ws_c if split else out, cvt, W.PDL, W.WS_ROWS,
                    warmup=True)
    with W._ptxas(ptxas), cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(one, cfgs))


def gsweep(name, n, k, m, x, w8, w8s, c8, g, bias, gswept, row):
    """the Gluon kernel at this row count: every candidate of a row class not swept yet, else the class's best and
    the default; each checked against the reference before it is timed"""
    bm = W.row_class(m)
    if bm in gswept:
        cands = [gswept[bm]] + [c for c in W._G.candidates(n, k, bm, SMS)[:1] if c != gswept[bm]]
    else:
        cands = W._G.candidates(n, k, bm, SMS)
        if QUICK:
            cands = cands[:1]
        for cfg in cands:               # (the workspace and counters of every candidate, before any timing)
            W._GCFG_OVERRIDE[(n, k, bm)] = cfg
            W.reserve(DEV, [(n, k)])
            W._GCFG_OVERRIDE.pop((n, k, bm), None)
        try:
            gprecompile(cands, n, k, x, w8, bias)
        except Exception as e:  # noqa: BLE001
            print(f"  gluon precompile: {e!r}"[:300], flush=True)
    res = []
    for cfg in cands:
        W._GCFG_OVERRIDE[(n, k, bm)] = cfg
        try:
            W.reserve(DEV, [(n, k)])
            y = W.w8_linear(x, w8, bias, _kind="gluon")
            torch.cuda.synchronize()
            err = check(y, x, w8, bias)
            cnt = int(W._WS[DEV][1].abs().sum())
            t8 = timed([lambda i=i: W.w8_linear(x, w8s[i % c8], bias, _kind="gluon") for i in range(g)])
        except Exception as e:  # noqa: BLE001
            print(f"  {name} M={m} gluon cfg {cfg}: FAILED {e!r}"[:300], flush=True)
            continue
        finally:
            W._GCFG_OVERRIDE.pop((n, k, bm), None)
        ok = err <= 1.0 and cnt == 0
        res.append({"cfg": list(cfg), "us": t8, "TBs": w8.nbytes() / t8 / 1e6, "err": err, "ok": ok})
        if not ok:
            print(f"  {name} M={m} gluon cfg {cfg}: WRONG (err {err:.3f} of the tolerance, counters {cnt})", flush=True)
    row["gluon"] = res
    good = [r for r in res if r["ok"]]
    if good:
        b = min(good, key=lambda r: r["us"])
        row["gbest"] = b
        if bm not in gswept:
            gswept[bm] = tuple(b["cfg"])
    return good


def main():
    from vllm.models.inkling2.ops.linear import linear as img_linear
    results, best, gbest = {}, {}, {}
    prior = json.load(open(TRITON_JSON)) if TRITON_JSON else None
    print(f"GPU {torch.cuda.get_device_name(DEV)}: {SMS} SMs, L2 {L2 / 2**20:.0f} MiB; int8 -> bf16 by "
          f"{['plain', 'fp32 sequence', 'packed unpack'][W._cvt(DEV)[0]]}; Gluon kernel "
          f"{'on' if gluon_ok() else 'off'}", flush=True)
    for name, n, k, has_bias in SHAPES:
        if ARGS and name not in ARGS:
            continue
        wb = (torch.randn(n, k, device=DEV) * 0.02).to(torch.bfloat16)
        w8 = W.W8.of(wb)
        bias = (torch.randn(n, device=DEV) * 0.1).to(torch.bfloat16) if has_bias else None
        cb, c8 = copies(wb.numel() * 2), copies(w8.nbytes())
        wbs = [wb] + [wb.clone() for _ in range(cb - 1)]
        w8s = [w8] + [W.W8(w8.q.clone(), w8.scale.clone()) for _ in range(c8 - 1)]
        W.reserve(DEV, [(n, k)])
        results[name] = {}
        swept, ranked, gswept = {}, [], {}
        order = sorted(ROWS[name], key=lambda m: (W.row_class(m) not in (8, 128), -m))
        for m in order:
            x = (torch.randn(m, k, device=DEV)).to(torch.bfloat16)
            g = max(cb, c8, 8)
            if has_bias:
                t16 = timed([lambda i=i: torch.addmm(bias, x, wbs[i % cb].T) for i in range(g)])
            else:
                t16 = timed([lambda i=i: img_linear(x, wbs[i % cb]) for i in range(g)])
            row = {"bf16_us": t16, "bf16_TBs": n * k * 2 / t16 / 1e6, "int8": []}
            bm = W.row_class(m)
            if GLUON_ONLY:              # the Triton kernel's numbers from the earlier sweep
                old = (prior or {}).get("results", {}).get(name, {}).get(str(m), {})
                if "best" in old:
                    row["int8"] = [old["best"]]
                cands = []
            elif bm in swept:           # another row count of a class already swept: its best and the default
                cands = [swept[bm]] + [c for c in candidates(n, k, bm, [])[:1] if c != swept[bm]]
            else:
                cands = candidates(n, k, bm, ranked)
                W.reserve(DEV, [(n, k)])
                try:
                    precompile(cands, n, k, x, w8, bias)
                except Exception as e:  # noqa: BLE001
                    print(f"  precompile: {e!r}"[:300], flush=True)
            for cfg in cands:
                W._CFG_OVERRIDE[(n, k, bm)] = cfg
                try:
                    W.reserve(DEV, [(n, k)])
                    y = W.w8_linear(x, w8, bias)
                    torch.cuda.synchronize()
                    err = check(y, x, w8, bias)
                    t8 = timed([lambda i=i: W.w8_linear(x, w8s[i % c8], bias) for i in range(g)])
                except Exception as e:  # noqa: BLE001
                    print(f"  {name} M={m} cfg {cfg}: FAILED {e!r}"[:300], flush=True)
                    continue
                finally:
                    W._CFG_OVERRIDE.pop((n, k, bm), None)
                ok = err <= 1.0
                row["int8"].append({"cfg": list(cfg), "us": t8, "TBs": w8.nbytes() / t8 / 1e6, "err": err, "ok": ok})
            # the class's best few again with each other widening sequence this GPU has
            if not QUICK and bm not in swept and row["int8"]:
                top = sorted((r for r in row["int8"] if r["ok"]), key=lambda r: r["us"])[:3]
                for mode in range(W._cvt(DEV)[0]):
                    W._CVT_FORCE[:] = [mode]
                    for r in top:
                        cfg = tuple(r["cfg"])
                        W._CFG_OVERRIDE[(n, k, bm)] = cfg
                        try:
                            y = W.w8_linear(x, w8, bias)
                            torch.cuda.synchronize()
                            err = check(y, x, w8, bias)
                            t8 = timed([lambda i=i: W.w8_linear(x, w8s[i % c8], bias) for i in range(g)])
                            row.setdefault("cvt", []).append({"cfg": list(cfg), "cvt": mode, "us": t8, "err": err})
                            print(f"  {name} M={m} cfg {cfg} widening {mode}: {t8:.1f} us (default sequence "
                                  f"{r['us']:.1f} us), err {err:.3f}", flush=True)
                        except Exception as e:  # noqa: BLE001
                            print(f"  {name} M={m} cfg {cfg} widening {mode}: FAILED {e!r}"[:300], flush=True)
                        finally:
                            W._CFG_OVERRIDE.pop((n, k, bm), None)
                    W._CVT_FORCE[:] = []
            good = [r for r in row["int8"] if r.get("ok", True)]
            if good and bm not in swept:    # the class's configuration: the winner at its swept row count
                swept[bm] = tuple(min(good, key=lambda r: r["us"])["cfg"])
                best[(n, k, bm)] = (swept[bm], min(r["us"] for r in good))
                for r in sorted(good, key=lambda r: r["us"])[:3]:
                    if tuple(r["cfg"]) not in ranked:
                        ranked.append(tuple(r["cfg"]))
            ggood = []
            if gluon_ok() and m <= W.G_ROWS:
                fresh = bm not in gswept
                ggood = gsweep(name, n, k, m, x, w8, w8s, c8, g, bias, gswept, row)
                if ggood and fresh:
                    gb = min(ggood, key=lambda r: r["us"])
                    gbest[(n, k, bm)] = (tuple(gb["cfg"]), gb["us"])
            if good:
                b = min(good, key=lambda r: r["us"])
                row["best"] = b
                d = row["int8"][0]
                gtxt = ""
                if ggood:
                    gb = row["gbest"]
                    gtxt = (f" | gluon {gb['us']:7.1f} us ({gb['TBs']:.2f} TB/s) cfg {tuple(gb['cfg'])} | "
                            f"{t16 / gb['us']:.2f}x")
                print(f"{name:8s} N={n:6d} K={k:5d} M={m:3d}: bf16 {t16:7.1f} us ({row['bf16_TBs']:.2f} TB/s) | "
                      f"int8 default {d['us']:7.1f} us ({d['TBs']:.2f} TB/s) | best {b['us']:7.1f} us "
                      f"({b['TBs']:.2f} TB/s) cfg {tuple(b['cfg'])} | {t16 / b['us']:.2f}x{gtxt}", flush=True)
            else:
                print(f"{name:8s} N={n:6d} K={k:5d} M={m:3d}: bf16 {t16:7.1f} us; no int8 configuration passed",
                      flush=True)
            results[name][m] = row
        del wbs, w8s, wb, w8
        torch.cuda.empty_cache()
    print("_CFG = {" + ", ".join(f"({n}, {k}, {bm}): {cfg}" for (n, k, bm), (cfg, _) in sorted(best.items())) + "}")
    print("_GCFG = {" + ", ".join(f"({n}, {k}, {bm}): {cfg}" for (n, k, bm), (cfg, _) in sorted(gbest.items())) + "}")
    step_estimate(results)
    if OUT:
        with open(OUT, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(DEV), "sms": SMS, "l2": L2, "cvt": W._cvt(DEV)[0],
                       "results": results,
                       "best": {f"{n},{k},{bm}": list(cfg) for (n, k, bm), (cfg, _) in best.items()},
                       "best_us": {f"{n},{k},{bm}": us for (n, k, bm), (_, us) in best.items()},
                       "gbest": {f"{n},{k},{bm}": list(cfg) for (n, k, bm), (cfg, _) in gbest.items()},
                       "gbest_us": {f"{n},{k},{bm}": us for (n, k, bm), (_, us) in gbest.items()}}, f, indent=1)


def step_estimate(results):
    """the drafter's GEMM time per decode step, bf16 (the image: base logits of all 7 positions) against int8 (the
    sampled positions' rows), from the table: rtx-fast samples 3 positions at 1 request and 1 at 2-16, gb300 2 at 1-4"""
    def t(name, m, kind):
        row = results.get(name, {}).get(m)
        if row is None:
            return None
        if kind == "bf16":
            return row["bf16_us"]
        us = [r["us"] for r in (row.get("best"), row.get("gbest")) if r]    # (the faster int8 kernel)
        return min(us) if us else None
    for prof, uses in (("rtx-fast", {1: 3, 2: 1, 4: 1, 8: 1, 16: 1}), ("gb300", {1: 2, 2: 2, 4: 2})):
        for r, n_use in uses.items():
            tot = {}
            for kind in ("bf16", "int8"):
                parts = [t(nm, 8 * r, kind) for nm in ("qkv", "o", "gate_up", "down", "kv_ctx")]
                head = t("head", 7 * r if kind == "bf16" else n_use * r, kind)
                fold = t("fold", r, kind)
                if None in parts or head is None or fold is None:
                    tot = None
                    break
                tot[kind] = 5 * sum(parts) + head + n_use * fold
            if tot:
                print(f"STEP {prof} {r:2d} request(s): drafter GEMMs bf16 {tot['bf16']:7.1f} us, int8 "
                      f"{tot['int8']:7.1f} us: {tot['int8'] - tot['bf16']:+7.1f} us per step")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f} s")
