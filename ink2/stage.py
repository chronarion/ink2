"""INK2_STAGE_GB=<GB> (0: off): prompt chunks read part of each layer's Grace-resident experts from GPU memory.

A prompt chunk reads every expert that is not in GPU memory once per layer, in place over NVLink-C2C, and that link is
the slowest part of a prompt: it carries about two thirds of the time of a chunk and idles for the other third (while
the layer's attention and the experts in GPU memory run). With staging the link works in that third too: the copy
engines move the first K Grace-resident experts of the next layer into one staging buffer in GPU memory (K = what fits
INK2_STAGE_GB: 55 NVFP4 or 30 MXFP8 experts per GB), and the layer then computes those K from the buffer and only the
others in place. One buffer serves all layers.

The arithmetic does not change. A call of INK2_STAGE_MIN tokens or more (default 2,048; smaller calls and every decode
step run as before) splits the layer's experts three ways, each part through the image's own route and GEMM kernels:
  staged  positions [H, H + K): the same bytes, read from the staging buffer
  rest    positions [H + K, 384): read in place from Grace memory
  hot     positions [0, H): GPU memory, as always
and every token's 8 expert rows are added in fp32 in selection order and rounded once, as combine2 does for two parts:
an expert's row is the same bits wherever its weights are read from, so the output is that of INK2_STAGE_GB=0.

Order within a layer, and what runs beside what:
  attention of the layer                           | the copy of the layer's K experts (started earlier, see below)
  staged part, then rest (the link reads in place)
  hot part, combine, the next layer's first half   | the copy of the next layer's K experts
The copy of the next layer starts when the rest part has finished with the link and must be complete when that
layer's attention ends. vLLM runs a prompt chunk as CUDA-graph segments with the attention's prompt kernels in between
(they are planned per batch, outside the graphs); the copy is started and awaited from such places outside the graphs,
so nothing inside a graph depends on it: the wait sits at the end of the attention's own step, and this module adds one
more break per layer, after the rest part, where the next copy starts. In a forward without such breaks (a FULL graph)
the staged path is not taken.

Memory. The staging buffer is allocated once, with the weights. The staged path also holds less memory at a time than
the two-part path: each part's rows are copied into one [tokens x 8, hidden] buffer (G) as soon as its down projection
is done, so only one part's GEMM outputs exist at a time (each part's buffers are sized for the case that every row is
its own), and the hot part, which has most rows, is combined straight from its GEMM output. vLLM sizes the KV cache
from the memory a chunk needs at its peak, so this is what pays for the buffer.

The staged set is positional: whatever expert sits at positions [H, H + K) when the copy runs. Experts that trade
places (ink2/follow.py) are copied before the next forward starts, on the forward's stream, and every copy made here
waits for that stream first, so a staged expert is never stale.

  INK2_STAGE_GB (0)       size of the staging buffer in GB (1e9 bytes); 0 keeps the two-part path for every call
  INK2_STAGE_MIN (2048)   calls of at least this many tokens take the staged path
"""
import contextlib
import os
import sys

import torch

from vllm.triton_utils import tl, triton

GB = float(os.environ.get("INK2_STAGE_GB", "0") or 0)
# (calls of up to INK2_PAR_MAX tokens run the two parts side by side, ink2/split.py: never staged)
MIN_T = max(int(os.environ.get("INK2_PAR_MAX", "512")) + 1, int(os.environ.get("INK2_STAGE_MIN", "2048")))
ENABLE = GB > 0.0
_PDL = os.environ.get("INK2_PDL", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_STAGE {m}\n")
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
# buf: the staging buffer; layers: layer id -> LayerStage; serial: counts model forwards (python side; a replayed CUDA
# graph does not run python, so nothing a replay must repeat may depend on it)
# pad: experts every part's GEMM plan is laid out for; max_t: the largest call (tokens); ws: the workspace
_S = {"buf": None, "stream": None, "layers": {}, "serial": 0, "wired": False, "late": 0, "pad": 0, "max_t": 0,
      "ws": None}


def _stream():
    """the copies' own stream (nothing is allocated on it)"""
    if _S["stream"] is None:
        _S["stream"] = torch.cuda.Stream()
    return _S["stream"]


def _buffer(device):
    if _S["buf"] is None:
        _S["buf"] = torch.empty(int(GB * 1e9) // 4096 * 4096, dtype=torch.uint8, device=device)
    return _S["buf"]


class LayerStage:
    """one layer's staged experts: where they are copied from and to, and the two parts that replace the Grace part
    in a staged call"""

    def __init__(self, layer, hot, cold, make_part):
        self.layer, self.hot = layer, hot
        buf = _buffer(cold.expert_bounds.device)
        per = sum(cold._host[n][0].numel() * cold._host[n].element_size() for n in _WEIGHTS)
        self.k = k = min(buf.numel() // per, cold.n - 1)
        self.bytes = k * per
        self.pairs, tensors, off = [], {}, 0
        for n in _WEIGHTS:
            src = cold._host[n][:k]                                 # registered host memory: a copy-engine copy
            size = src.numel() * src.element_size()
            dst = buf[off:off + size].view(src.dtype).view(src.shape)
            off += size
            tensors[n] = dst
            self.pairs.append((dst, src))
        self.part = make_part(cold, 0, k, tensors)                  # positions [H, H + K), from the buffer
        self.rest = make_part(cold, k)                              # positions [H + K, 384), in place
        self.ev = torch.cuda.Event()
        self.mark = -1              # the forward (serial) whose copy was arranged for this layer
        self.self_issue = True      # no staged layer before this one starts its copy: its attention step does

    def plan(self, tokens, part):
        """the part's GEMM plan for a staged call, laid out for as many experts as the largest part of any layer has:
        every part of every layer then needs buffers of one size (only the buffer sizes and the number of launched
        tiles follow the plan's expert count; the rows and their order are the same)"""
        if not _S["pad"]:
            _S["pad"] = max(max(p.n_pad for p in (st.hot, st.part, st.rest)) for st in _S["layers"].values())
        from vllm.models.inkling2.ops.trtllm_bmm import expert_plan
        return expert_plan(tokens, part.topk, _S["pad"], part.nvfp4, part.shapes)

    def workspace(self, tokens, hidden):
        """(GEMM output buffer of one part, G) for a call of `tokens` tokens: views of two buffers that are allocated
        once, for the largest call, and kept. A buffer allocated per call would be counted twice when vLLM sizes the
        KV cache (in the profiled peak and again in the CUDA graphs' pool, where blocks of different sizes also add
        up); these are counted once."""
        part = self.hot
        if _S["ws"] is None:
            # (vLLM's first forward, its memory profile run, is eager and of the largest size: the buffers must not come
            # out of a CUDA graph's pool)
            assert not torch.cuda.is_current_stream_capturing(), "INK2_STAGE: first staged call inside a CUDA graph"
            dev = part.expert_bounds.device
            rows = self.plan(_S["max_t"], part).rows
            _S["ws"] = (torch.empty((rows, part.shapes[0][0]), dtype=torch.bfloat16, device=dev),
                        torch.empty((_S["max_t"] * part.topk, hidden), dtype=torch.bfloat16, device=dev))
            _LOG(f"workspace {sum(t.numel() * 2 for t in _S['ws']) / 2 ** 20:.0f} MiB in GPU memory (GEMM outputs of one "
                 f"part: {rows} rows; the first two parts' rows of {_S['max_t']} tokens)")
        gemm, g = _S["ws"]
        rows = self.plan(tokens, part).rows
        assert rows <= gemm.shape[0] and gemm.shape[1] == hidden == g.shape[1]
        return gemm[:rows], g[:tokens * part.topk]

    # ---- the two steps that run outside CUDA graphs (in an eager forward, and again at every replay of a captured one)
    def issue(self):
        """start the copy: after everything issued so far on the forward's stream (the previous layer's staged part
        still reads the buffer, and its rest part still uses the link)"""
        main, side = torch.cuda.current_stream(), _stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for dst, src in self.pairs:
                dst.copy_(src, non_blocking=True)
            self.ev.record(side)

    def join(self):
        """the forward's stream goes on when the copy is complete"""
        torch.cuda.current_stream().wait_event(self.ev)

    def issue_join(self):
        self.issue()
        self.join()

    # ---- python side of a forward (not replayed)
    def ready(self, cap):
        """the staged part is about to read the buffer: the copy of this forward must have been started and awaited by
        the layer's attention step. If it was not (no such step ran), copy now and wait: correct, without the overlap."""
        if self.mark == _S["serial"]:
            return
        _S["late"] += 1
        if _S["late"] <= 3:
            _LOG(f"layer {self.layer}: no copy was started ahead of the staged part; copied in line")
        self.mark = _S["serial"]
        cap.add_eager(self.issue_join) if cap is not None else self.issue_join()

    def start_next(self, cap):
        """the rest part is issued: the next layer's copy starts behind it"""
        nxt = _S["layers"].get(self.layer + 1)
        if nxt is None:
            return
        nxt.mark = _S["serial"]
        cap.add_eager(nxt.issue) if cap is not None else nxt.issue()


def attach(layer, hot, cold, make_part):
    """the layer's LayerStage, or None (staging off, or nothing to stage)"""
    if not ENABLE or cold.n < 2:
        return None
    st = LayerStage(layer, hot, cold, make_part)
    if st.k < 1:
        return None
    _S["layers"][layer] = st
    if not _S["max_t"]:         # the largest call the server makes (INK2_STAGE_MAX: outside a server)
        try:
            from vllm.config import get_current_vllm_config
            _S["max_t"] = int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)
        except Exception:  # noqa: BLE001
            _S["max_t"] = 8192
        _S["max_t"] = int(os.environ.get("INK2_STAGE_MAX", _S["max_t"]))
    return st


def _wire():
    ls = _S["layers"]
    for layer, st in ls.items():
        st.self_issue = (layer - 1) not in ls
    _S["wired"] = True
    if not ls:
        _LOG("no layer has experts to stage")
        return
    ks = sorted({(st.k, st.bytes) for st in ls.values()})
    _LOG(f"buffer {_S['buf'].numel() / 2 ** 20:.0f} MiB in GPU memory; {len(ls)} layers stage "
         + " or ".join(f"{k} experts ({b / 2 ** 20:.0f} MiB)" for k, b in ks)
         + f" per prompt chunk; calls of {MIN_T} tokens or more")


def new_forward():
    """python side: a model forward starts (the copies arranged for earlier forwards do not count for this one)"""
    _S["serial"] += 1


def staged(tokens):
    """(True, capture) when a call of `tokens` tokens takes the staged path: capture is the breakable CUDA-graph
    capture this forward runs in (the copies start at its eager breaks), or None in a forward outside CUDA graphs;
    (False, None) otherwise"""
    if tokens < MIN_T or tokens > _S["max_t"]:
        return False, None
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    cap = BreakableCUDAGraphCapture.current()
    if cap is not None and cap._capturing:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
            return False, None                          # a FULL graph has no breaks
        return True, cap
    if torch.cuda.is_current_stream_capturing():
        return False, None                              # a capture without breaks
    return True, None


def install():
    """the attention's prompt step (it runs outside the CUDA graphs) starts the first staged layer's copy and waits
    for the layer's copy before the next graph segment"""
    if not ENABLE:
        return
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.models.inkling2 import attention as A
    inner = A.Inkling2Attention._attention.__wrapped__

    def _attention(self, positions, q, *args, **kwargs):
        st = getattr(self, "_ink2_stage", None)
        live = st is not None and q.shape[0] >= MIN_T and not torch.cuda.is_current_stream_capturing()
        if live and st.self_issue:
            st.issue()
        inner(self, positions, q, *args, **kwargs)
        if live:
            st.join()
    _attention.__name__, _attention.__qualname__ = inner.__name__, inner.__qualname__
    step = eager_break_during_capture(_attention)

    def outer(self, positions, q, *args, **kwargs):
        # python side of a forward: a layer that starts its own copy is marked here
        if not _S["wired"]:
            _wire()
        st = getattr(self, "_ink2_stage", None)
        if st is not None and st.self_issue and staged(q.shape[0])[0]:
            st.mark = _S["serial"]
        return step(self, positions, q, *args, **kwargs)
    A.Inkling2Attention._attention = outer
    _LOG(f"on: {GB:g} GB")


@triton.jit
def _stage_gather_kernel(Down, Src, G, H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    """one part's rows into G: row (token, slot) of G is the down-projection row of the token's slot-th expert, for
    the slots whose expert is in this part (the others are left as they are)"""
    tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for slot in tl.static_range(TOPK):
        r = tl.load(Src + token * TOPK + slot).to(tl.int64)
        here = r >= 0
        tl.store(G + (token * TOPK + slot) * H + cols, tl.load(Down + r * H + cols, here), here)


@triton.jit
def _stage_combine_kernel(G, SrcA, SrcB, DownC, SrcC, Out, H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr,
                    TRIGGER: tl.constexpr):
    """combine2's sum with the rows of parts A and B taken from G and part C's from its GEMM output: per token the 8
    slots in selection order in fp32, each slot's row from the part that holds its expert, one rounding"""
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(TOPK):
        ra = tl.load(SrcA + token * TOPK + slot)
        rb = tl.load(SrcB + token * TOPK + slot)
        rc = tl.load(SrcC + token * TOPK + slot).to(tl.int64)
        in_g = (ra >= 0) | (rb >= 0)
        in_c = (ra < 0) & (rb < 0) & (rc >= 0)
        g = tl.load(G + (token * TOPK + slot) * H + cols, in_g, other=0).to(tl.float32)
        c = tl.load(DownC + rc * H + cols, in_c, other=0).to(tl.float32)
        acc += g + c
    tl.store(Out + token * H + cols, acc)


@contextlib.contextmanager
def one_router(x, gate_weight):
    """Inside: the image's route() takes the router's output from here instead of computing it. route() starts with
    the router GEMV (x times the gate's weights) and each part calls route(): the same GEMV on the same inputs every
    time. Here it runs once for the layer's three parts."""
    from vllm.models.inkling2.ops import moe as M
    image = M.k_group_partials
    partials = image(x, gate_weight)

    def k_group_partials(x_, weight_, *args, **kwargs):
        assert x_ is x and weight_ is gate_weight and not args and not kwargs
        return partials
    M.k_group_partials = k_group_partials
    try:
        yield
    finally:
        M.k_group_partials = image


def bmm_into(out, quantized, weight, weight_scale, ones, tiles, plan, projection):
    """the image's ops.trtllm_bmm.bmm with the output buffer passed in (it allocates one per call): bf16 rows
    [0, plan.rows) of `out`"""
    from vllm.models.inkling2.ops import trtllm_bmm as tb
    act, act_scale, row_scale = quantized
    m = plan.max_ctas
    assert out.shape == (plan.rows, weight.shape[1]) and out.dtype == torch.bfloat16
    tb._module()[0].bmm_run(weight.dtype == torch.uint8, plan.tile, plan.kernels[projection], weight, weight_scale,
                            act, act_scale, row_scale, ones, out, tiles[:m], tiles[m:2 * m], tiles[2 * m:2 * m + 1],
                            tiles[2 * m + 1:], m)
    return out


def gather(down, src, g, topk):
    """g [tokens * topk, hidden] takes the rows of this part (src: layout row of each (token, slot), -1 elsewhere)"""
    hidden = down.shape[1]
    block = 512
    assert hidden % block == 0 and g.shape[1] == hidden and g.dtype == down.dtype
    _stage_gather_kernel[(src.numel() // topk, hidden // block)](down, src, g, hidden, topk, block, num_warps=2,
                                                           launch_pdl=True)


def combine(g, src_a, src_b, down_c, src_c, topk, out_dtype):
    """the layer's output from G (parts A and B) and part C's GEMM output"""
    tokens = src_c.numel() // topk
    hidden = down_c.shape[1]
    out = torch.empty((tokens, hidden), dtype=out_dtype, device=down_c.device)
    block = 512
    assert hidden % block == 0 and g.shape == (tokens * topk, hidden)
    _stage_combine_kernel[(tokens, hidden // block)](g, src_a, src_b, down_c, src_c, out, hidden, topk, block, _PDL,
                                               num_warps=2, launch_pdl=True)
    return out
