"""INK2_WARMUP (default 1): compile at start-up the Triton kernel variants that new request shapes would otherwise
compile on first use, in the middle of a request (once per variant and state directory, 0.1-0.3 s each).

Two of the image's kernels take values that change with the batch as compile-time constants:
- the decode attention's split-merge (ops/attention.py, _rel_decode_combine_kernel; ink2/pdl.py's version when
  INK2_PDL=1): the split count, the block shape and the output gate, and Triton specializes its two token counts (1,
  a multiple of 16, other). The split count depends only on the batch (plan_decode_attention: the layer kind, the
  number of requests and their longest query), so every variant a decode or verify step can launch is known: for 1 ..
  max_num_seqs requests of up to the decode path's query length, the model's layers pass the layer's whole batch and
  its decode tokens (every pair of token-count classes occurs in mixed batches), the drafter's layers pass requests x
  draft block twice, ungated.
- the MoE route kernel (ops/moe.py, _route_tokens_kernel): the expert plan's tile count (MAX_CTAS) and the token
  count's class. Calls inside the CUDA graphs compile at capture; eager prompt calls of more than INK2_PLAN_MIN tokens
  use the plans ink2/plancap.py rounds to (a few per expert count). For every routing set-up the start-up's own
  16,384-token run launched, each rounded plan of 8,193 .. 16,384-token calls, both token-count classes.
Compiles only: Triton's warmup builds each variant (or loads it from the state directory's Triton cache) without
launching anything, so nothing is written and the outputs cannot change. One line in the server's log says what it
built and how long it took. INK2_WARMUP=0: no warm-up (every variant compiles when it is first launched, as in 1.10).
"""
import os
import sys
import time

ENABLE = os.environ.get("INK2_WARMUP", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_WARMUP {m}\n")
_LAYERS = set()        # (num_heads, num_kv_heads, head_dim, is_local, rel_extent or window, draft block or 0)
_ROUTES = {}           # eager route launches: sorted constexpr items -> (argument types, route_scale)
_FAMILIES = {}         # eager expert plans: (inner, topk, num_experts, nvfp4, shapes, tile) -> max_ctas at that call
_S = {"installed": False, "done": False}


def _cls(n):
    """a representative of the class Triton specializes an integer argument into: 1, a multiple of 16, other"""
    return 1 if n == 1 else 16 if n % 16 == 0 else 3


def _cache_entries():
    """the number of entries in Triton's cache directory (each new variant adds one)"""
    d = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".triton", "cache")
    try:
        return sum(1 for _ in os.scandir(d))
    except OSError:
        return 0


# ---------------------------------------------------------------------------------------------------- the split-merge

def combine_variants(layers, max_num_seqs, verify_block_m, plan):
    """{(H, D, NUM_SPLITS, BLOCK_D, num_warps, GATED, num_tokens class, num_actual_tokens class)} for the given layers
    (see _LAYERS), with plan = ops/attention.py's plan_decode_attention"""
    out = set()

    def add(H, D, s, nt, na, gated):
        bd, nw = (D, 2 if s > 32 else 1) if nt * H >= 512 else (32, 4)
        out.add((H, D, s, bd, nw, gated, _cls(nt), _cls(na)))

    for H, KV, D, is_local, extent, block in layers:
        qmax = verify_block_m // (H // KV)
        big = -(-512 // H)                               # the fewest tokens that take the whole-head block shape
        for r in range(1, max_num_seqs + 1):
            if block:                                    # the drafter: r requests of `block` tokens, both counts
                s = max(1, plan(is_local, r, block, H, KV, extent))
                if s > 1:
                    add(H, D, s, r * block, r * block, False)
                continue
            for q in range(1, qmax + 1):
                s = plan(is_local, r, q, H, KV, extent)
                if s <= 1:                               # 0: FA4; 1: the split kernel gates its own output
                    continue
                # num_actual_tokens: the decode tokens, r .. r * q; num_tokens: the layer's whole batch (padded, with
                # the prompt rows of a mixed batch), any count from num_actual_tokens on
                for na in range(r, r * q + 1):
                    lo = max(na, big)
                    for nt in (na, lo, lo | 1, lo // 16 * 16 + 16):     # (1 / other / multiple of 16, both shapes)
                        add(H, D, s, nt, na, True)
                    for nt in range(na, big):
                        add(H, D, s, nt, na, True)
    return out


def _warm_combine(vllm_config):
    import torch
    from vllm.models.inkling2.ops import attention as A
    from vllm.triton_utils import triton
    variants = combine_variants(sorted(_LAYERS), vllm_config.scheduler_config.max_num_seqs, A._VERIFY_BLOCK_M,
                                A.plan_decode_attention)
    kernel = A._rel_decode_combine_kernel               # (ink2/pdl.py's, when it rewrote it)
    f32, bf16 = torch.float32, torch.bfloat16
    before = _cache_entries()
    for H, D, s, bd, nw, gated, nt, na in sorted(variants):
        kernel.warmup(f32, f32, bf16, bf16, bf16, nt, na, 16, 16, grid=(1,),
                      H=H, D=D, NUM_SPLITS=s, BLOCK_S=triton.next_power_of_2(s), BLOCK_D=bd, GATED=gated,
                      num_warps=nw, launch_pdl=True)
    return len(variants), _cache_entries() - before, sorted({v[2] for v in variants})


# -------------------------------------------------------------------------------------------------------- the route

def _types(args):
    """the launch's positional arguments as warmup takes them: tensors as their dtypes, the rest as they are"""
    import torch
    return tuple(a.dtype if isinstance(a, torch.Tensor) else a for a in args)


def _record_route(kernel, min_t):
    """record the eager launches of the route kernel (calls of more than min_t tokens) until the warm-up has run"""
    run = kernel.run

    def recording_run(*args, grid, warmup, **kwargs):
        if not warmup and not _S["done"] and len(args) >= 13 and isinstance(args[11], int) and args[11] > min_t:
            key = tuple(sorted(kwargs.items()))
            if key not in _ROUTES:
                _ROUTES[key] = (_types(args), args[12])
        return run(*args, grid=grid, warmup=warmup, **kwargs)
    kernel.run = recording_run
    return run


def _record_plans(plancap):
    """record the plan families of eager calls (the image's plan function and its arguments but the token count)"""
    rounded = plancap.rounded

    def recording(inner, tokens, topk, num_experts, nvfp4, shapes, tile=None):
        plan = rounded(inner, tokens, topk, num_experts, nvfp4, shapes, tile)
        if not _S["done"] and tokens > plancap.MIN_T:
            _FAMILIES.setdefault((inner, topk, num_experts, nvfp4, shapes, tile), set()).add(plan.max_ctas)
        return plan
    plancap.rounded = recording
    return rounded


def route_plans(plancap, rounded):
    """{(topk, tile, max_ctas seen at start-up): {max_ctas of every eager call size}} for the recorded families"""
    top_t = plancap._max_t()
    out = {}
    if not top_t:
        return out
    sizes = list(range(plancap.MIN_T + 1, top_t + 1, 16)) + [top_t]
    for (inner, topk, num_experts, nvfp4, shapes, tile), seen in _FAMILIES.items():
        counts, tiles = set(), set()
        for t in sizes:
            plan = rounded(inner, t, topk, num_experts, nvfp4, shapes, tile)
            counts.add(plan.max_ctas)
            tiles.add(plan.tile)
        for m in seen:
            for pt in tiles:
                out.setdefault((topk, pt, m), set()).update(counts)
    return out


def _warm_route(plans):
    from vllm.models.inkling2.ops import moe as M
    kernel, n, unmatched = M._route_tokens_kernel, 0, 0
    before, plan_counts = _cache_entries(), set()
    for key, (types, scale) in _ROUTES.items():
        kw = dict(key)
        counts = plans.get((kw.get("TOPK"), kw.get("TILE"), kw.get("MAX_CTAS")))
        if not counts:
            unmatched += 1
            continue
        plan_counts.add(len(counts))
        for m in sorted(counts):
            for tokens in (8208, 8209):                  # the token count's two classes above INK2_PLAN_MIN
                kernel.warmup(*types[:11], tokens, scale, grid=(1,), **dict(kw, MAX_CTAS=m))
                n += 1
    return n, _cache_entries() - before, unmatched, sorted(plan_counts)


# --------------------------------------------------------------------------------------------------------- install

def _layer_hook(cls, draft):
    init = cls.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        try:
            extent = getattr(self, "window" if draft else "rel_extent")
            _LAYERS.add((self.num_heads, self.num_kv_heads, self.head_dim, bool(self.is_local), int(extent),
                         int(self.block) if draft else 0))
        except Exception:  # noqa: BLE001
            pass
    cls.__init__ = __init__


def run(worker):
    """the warm-up (after vLLM's own kernel warm-up, before the CUDA graphs are captured); never fails the start"""
    from ink2 import plancap
    t0 = time.perf_counter()
    try:
        nc, bc, splits = _warm_combine(worker.vllm_config)
        plans = route_plans(plancap, _S["rounded"]) if _S.get("rounded") else {}
        nr, br, unmatched, per = _warm_route(plans)
        _LOG(f"{nc + nr} variants ready in {time.perf_counter() - t0:.1f} s, {bc + br} compiled now (the rest from "
             f"the state directory): decode split-merge {nc} ({bc} compiled; split counts {splits}, "
             f"{len(_LAYERS)} layer kinds), MoE route {nr} ({br} compiled; {len(_ROUTES)} routing set-ups x "
             f"{'/'.join(map(str, per)) or 0} rounded plans x 2 token-count classes"
             + (f"; {unmatched} set-ups without a recorded plan" if unmatched else "") + ")")
    except Exception as e:  # noqa: BLE001
        _LOG(f"stopped after {time.perf_counter() - t0:.1f} s ({e!r}); the rest compiles on first use")
    finally:
        _S["done"] = True
        if _S.get("route_run") is not None:
            from vllm.models.inkling2.ops import moe as M
            M._route_tokens_kernel.run = _S["route_run"]          # the recorder leaves the launch path
        if _S.get("rounded") is not None:
            plancap.rounded = _S["rounded"]


def install():
    """call after plancap.install() and pdl.install() (ink2/split.py); a failure here leaves the warm-up off, nothing
    else"""
    if not ENABLE or _S["installed"]:
        return
    _S["installed"] = True
    try:
        _install()
    except Exception as e:  # noqa: BLE001
        _S["done"] = True
        _LOG(f"off ({e!r}): every variant compiles on first use")


def _install():
    from vllm.models.inkling2 import attention as att
    _layer_hook(att.Inkling2Attention, False)
    try:
        from vllm.models.inkling2 import dspark
        _layer_hook(dspark.Inkling2DraftSelfAttention, True)
    except Exception:  # noqa: BLE001
        pass
    from vllm.models.inkling2.ops import moe as M
    from ink2 import plancap
    _S["route_run"] = _record_route(M._route_tokens_kernel, plancap.MIN_T)
    _S["rounded"] = _record_plans(plancap) if plancap.STEP > 0 else None
    import vllm.v1.worker.gpu_worker as gw
    kernel_warmup = gw.kernel_warmup

    def warmup_then_ink2(worker, *args, **kwargs):
        out = kernel_warmup(worker, *args, **kwargs)
        run(worker)
        return out
    gw.kernel_warmup = warmup_then_ink2
