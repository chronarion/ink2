"""INK2_STAGE_GB=<GB> (0: off): prompt chunks read part of each layer's Grace-resident experts from GPU memory.

A prompt chunk reads every expert that is not in GPU memory once per layer, in place over NVLink-C2C, and that link is
the slowest part of a prompt: it carries about two thirds of the time of a chunk and idles for the other third (while
the layer's attention and the experts in GPU memory run). With staging the link works in that third too: the copy
engines move the first K Grace-resident experts of the next layer into one staging buffer in GPU memory (K = what fits
INK2_STAGE_GB: 55 NVFP4 or 30 MXFP8 experts per GB), and the layer then computes those K from the buffer and only the
others in place. One buffer serves all layers.

The arithmetic does not change. A call of INK2_STAGE_MIN tokens or more (default 1,024; smaller calls and every decode
step run as before) splits the layer's experts three ways, each part through the image's own route and GEMM kernels:
  staged  positions [H, H + K): the same bytes, read from the staging buffer
  rest    positions [H + K, 384): read in place from Grace memory
  hot     positions [0, H): GPU memory, as always
and every token's 8 expert rows are added in fp32 in selection order and rounded once, as combine2 does for two parts:
an expert's row is the same bits wherever its weights are read from, so the output is that of INK2_STAGE_GB=0.

Order within a layer, and what runs beside what:
  attention of the layer                           | the second half of the copy of the layer's K experts
  staged part, then rest (the link reads in place)
  hot part, combine, the next layer's first half   | the first half of the copy of the next layer's K experts
vLLM runs a prompt chunk as CUDA-graph segments with the attention's prompt kernels in between (they are planned per
batch and run outside the graphs, at capture and at every replay). The first half of a copy is a branch of the graph
segment that holds the rest part: it starts behind it and is joined where the segment ends, before the attention's
step. The second half is started and awaited by that step itself, outside the graphs. In a forward without such steps
(a FULL graph) the staged path is not taken.

Memory. vLLM sizes the KV cache from what a prompt chunk needs at its peak, and counts a buffer that a chunk allocates
twice: in the profiled peak, and again in the pool of the CUDA graphs (where blocks of different sizes add up). The
staged path therefore allocates its large buffers once and keeps them:
  the staging buffer;
  one GEMM output buffer for all parts of all layers: every part plans its GEMMs for the same number of experts, each
    part's down projection overwrites its gate/up output, and one part's outputs exist at a time. (Each part's buffer
    must hold the case that every row of the chunk is its own, so three live at once would cost more than the staging
    buffer saves.)
  G, [tokens x 8, hidden] bf16: the rows of the staged and rest parts, copied there as soon as their down projection
    is done; the hot part, which has most rows, is combined straight from the GEMM buffer. G lies in the end of the
    staging buffer: a layer's staged weights are dead once its staged part has run, and G is dead once the layer's
    combine has run, so the next layer's copy fills the buffer in two halves: the bytes below G right after the rest
    part, the bytes in G's place at the next attention step.
This takes less memory than the two-part path did, which is what pays for the staging buffer. The GEMM output buffer
and the quantized rows lie in the block that the 8-bit KV cache's prompt scratch also uses (ink2/arena.py): the
scratch is read inside a layer's attention, these inside its MoE.

The staged set is positional: whatever expert sits at positions [H, H + K) when the copy runs. Experts that trade
places (ink2/follow.py) are copied before the next forward starts, on the forward's stream, and every copy made here
waits for that stream first, so a staged expert is never stale.

  INK2_STAGE_GB (0)       size of the staging buffer in GB (1e9 bytes); 0 keeps the two-part path for every call.
                          ink2.sh sets 1.5 (fast profile: 1.0) per 8,192 tokens of prompt chunk. G takes 0.074 GB
                          per 1,000 tokens of chunk; from twice G on, both halves of a layer's copy have equal room
  INK2_STAGE_MIN (1024)   calls of at least this many tokens take the staged path (never calls of up to INK2_PAR_MAX)
  INK2_STAGE_LATE (1)     a forward outside the CUDA graphs (a chunk of more than 8,192 tokens) awaits a layer's copy
                          where its staged part first reads the buffer, not at the end of the attention step, and
                          starts the second half behind the previous layer's combine, not at the attention step. The
                          copy then has the layer's first projection, its attention, its output projection, the
                          convolution, the mix and the routing beside it, and an attention block that is done before
                          the copy does not wait for it (the staged part does, if it must). 0: the order above for
                          every forward. Inside the CUDA graphs the order above stays: a copy that a graph segment
                          starts must end within the segment, so only the attention step can have one beside it.
"""
import os
import sys

import torch

from vllm.triton_utils import tl, triton

GB = float(os.environ.get("INK2_STAGE_GB", "0") or 0)
# (calls of up to INK2_PAR_MAX tokens run the two parts side by side, ink2/split.py: never staged)
MIN_T = max(int(os.environ.get("INK2_PAR_MAX", "512")) + 1, int(os.environ.get("INK2_STAGE_MIN", "1024")))
ENABLE = GB > 0.0
LATE = os.environ.get("INK2_STAGE_LATE", "1") == "1"
_PDL = os.environ.get("INK2_PDL", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_STAGE {m}\n")
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
# buf: the staging buffer; layers: layer id -> LayerStage; serial: counts model forwards (python side; a replayed CUDA
# graph does not run python, so nothing a replay must repeat may depend on it)
# max_t: the largest call (tokens); ws: the kept GEMM output buffer and the memory of a part's quantized rows;
# g: the buffer of the first two parts' rows; g0: where g starts in the staging buffer (its size if g is elsewhere)
_S = {"buf": None, "stream": None, "layers": {}, "serial": 0, "wired": False, "late": 0, "max_t": 0, "ws": None,
      "g": None, "g0": 0}


def _stream():
    """the copies' own stream (nothing is allocated on it)"""
    if _S["stream"] is None:
        _S["stream"] = torch.cuda.Stream()
    return _S["stream"]


def _buffer(part):
    """the staging buffer, and G: [largest call x 8, hidden] bf16, the rows of a call's first two parts. G takes the
    end of the staging buffer where that is large enough: a layer's staged experts are no longer read once its staged
    part has run, and G is no longer read once the layer's combine has run (see LayerStage.issue)."""
    if _S["buf"] is None:
        dev = part.expert_bounds.device
        buf = _S["buf"] = torch.empty(int(GB * 1e9) // 4096 * 4096, dtype=torch.uint8, device=dev)
        rows, hidden = _S["max_t"] * part.topk, part.shapes[1][0]
        size = rows * hidden * 2
        if buf.numel() >= size:
            _S["g0"] = buf.numel() - size
            _S["g"] = buf[_S["g0"]:].view(torch.bfloat16).view(rows, hidden)
        else:
            _S["g0"] = buf.numel()
            _S["g"] = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    return _S["buf"]


class LayerStage:
    """one layer's staged experts: where they are copied from and to, and the two parts that replace the Grace part
    in a staged call"""

    def __init__(self, layer, hot, cold, make_part, pad):
        self.layer = layer
        buf = _buffer(cold)
        per = sum(cold._host[n][0].numel() * cold._host[n].element_size() for n in _WEIGHTS)
        self.k = k = min(buf.numel() // per, cold.n - 1)
        self.bytes = k * per
        # The copies, as byte ranges in two halves (see issue): `first` must lie below G's place in the buffer. It gets
        # at most half of the bytes: it has to fit beside the previous layer's hot part and the next projection, the
        # second half beside the attention, and the two take about equally long.
        self.first, self.last, tensors, off = [], [], {}, 0
        g0 = min(_S["g0"], self.bytes // 2 // 4096 * 4096)
        for n in _WEIGHTS:
            src = cold._host[n][:k]                                 # registered host memory: a copy-engine copy
            size = src.numel() * src.element_size()
            dst = buf[off:off + size].view(src.dtype)
            tensors[n] = dst.view(src.shape)
            cut = min(max(g0 - off, 0), size)
            if cut:
                self.first.append((dst[:cut], src.reshape(-1)[:cut]))
            if cut < size:
                self.last.append((dst[cut:], src.reshape(-1)[cut:]))
            off += size
        # The three parts of a staged call. Each has its own route state, laid out for `pad` experts: the same count for
        # every part of every layer, so that one compiled route kernel and one buffer size serve them all (the image's
        # route kernels are compiled per count and call size).
        self.part = make_part(cold, 0, k, tensors, n_pad=pad)       # positions [H, H + K), from the buffer
        self.rest = make_part(cold, k, n_pad=pad)                   # positions [H + K, 384), in place
        self.hot = make_part(hot, 0, n_pad=pad)                     # positions [0, H), GPU memory
        self.parts = (self.part, self.rest, self.hot)
        self.pad = pad
        self.ev = torch.cuda.Event()
        self.mark = -1              # the forward (serial) whose copy was arranged for this layer
        self.forked = -1            # the forward whose first half runs on the copies' stream, not yet awaited
        self.self_issue = True      # no staged layer before this one starts its copy: its attention step does
        self.sent = -1              # the forward whose second half was started behind the previous layer's combine
        self.late = False           # inside the attention step of a forward that awaits the copy at the staged part

    def plan(self, tokens, part):
        """the part's GEMM plan for a staged call, laid out for `pad` experts like its route state: every part of every
        layer then needs buffers of one size (only the buffer sizes and the number of launched tiles follow the
        plan's expert count; the rows and their order are the same)"""
        from vllm.models.inkling2.ops.trtllm_bmm import expert_plan
        return expert_plan(tokens, part.topk, self.pad, part.nvfp4, part.shapes)

    def workspace(self, tokens, hidden):
        """(GEMM output buffer of one part, G, memory of a part's quantized rows) for a call of `tokens` tokens: views
        of buffers that are allocated once, for the largest call, and kept. A buffer allocated per call would be
        counted twice when vLLM sizes the KV cache (in the profiled peak and again in the CUDA graphs' pool, where
        blocks of different sizes also add up); these are counted once."""
        part = self.hot
        if _S["ws"] is None:
            # (vLLM's first forward, its memory profile run, is eager and of the largest size: the buffers must not come
            # out of a CUDA graph's pool)
            assert not torch.cuda.is_current_stream_capturing(), "INK2_STAGE: first staged call inside a CUDA graph"
            dev = part.expert_bounds.device
            rows, cols, per = ws_layout()
            assert cols == part.shapes[0][0] and per == _per(hidden)
            from ink2 import arena as _arena
            ws = _arena.workspace(dev, rows, cols, per) if _arena.ENABLE else None
            where = "in the block it shares with the prompt scratch (ink2/arena.py)"
            if ws is None:
                ws, where = (torch.empty((rows, cols), dtype=torch.bfloat16, device=dev),
                             torch.empty(rows * per + 4096, dtype=torch.uint8, device=dev)), "in GPU memory"
            _S["ws"] = ws
            _LOG(f"workspace {sum(t.numel() * t.element_size() for t in _S['ws']) / 2 ** 20:.0f} MiB {where} (one "
                 f"part's GEMM outputs and its quantized rows, {rows} rows)")
        (gemm, xa), g = _S["ws"], _S["g"]
        rows = self.plan(tokens, part).rows
        assert rows <= gemm.shape[0] and gemm.shape[1] == hidden == g.shape[1]
        return gemm[:rows], g[:tokens * part.topk], xa

    # ---- the copy
    def issue(self, first=True, last=True):
        """start the layer's copy, or one half of it, after everything issued so far on the forward's stream.
        first: bytes below G's place. They may start once the previous layer's staged part has read the buffer and
        its rest part has let go of the link; the hot part, the combine and what follows them run beside the copy.
        last: the other bytes (G's place among them), and the end of the copy. They may start once the previous
        layer's combine has read G."""
        main, side = torch.cuda.current_stream(), _stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for dst, src in (self.first if first else []) + (self.last if last else []):
                dst.copy_(src, non_blocking=True)
            if last:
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

    def start_next(self):
        """the rest part is issued: the first half of the next layer's copy starts behind it, on the copies' stream.
        Inside a CUDA graph this is a branch of the graph; it is joined where the graph segment ends (join_first)."""
        nxt = _S["layers"].get(self.layer + 1)
        if nxt is None:
            return
        nxt.mark = _S["serial"]
        if nxt.first:
            nxt.issue(last=False)
            nxt.forked = _S["serial"]

    def start_next_last(self):
        """(a forward outside the CUDA graphs, INK2_STAGE_LATE) the layer's combine is issued, so G is read: the
        second half of the next layer's copy starts behind it, on the copies' stream (behind the first half, which
        this layer started behind its rest part)"""
        nxt = _S["layers"].get(self.layer + 1)
        if nxt is not None and nxt.forked == _S["serial"]:
            nxt.issue(first=False)
            nxt.sent = _S["serial"]

    def join_first(self):
        """before the layer's attention step (where a graph segment ends): the forward's stream waits for the first
        half that the previous layer started"""
        if self.forked == _S["serial"]:
            torch.cuda.current_stream().wait_stream(_stream())
        self.forked = -1


def _per(hidden):
    """bytes of one quantized row of the gate/up input, the largest over the staged layers: NVFP4 values, block scales
    and a row scale, or MXFP8 values and block scales (the down projection's input is smaller and takes the same
    place)"""
    return max((hidden // 2 + hidden // 16 + 4) if st.part.nvfp4 else (hidden + hidden // 32)
               for st in _S["layers"].values())


def ws_layout():
    """(rows, GEMM output columns, quantized bytes per row) of the kept workspace: the largest call's plan (every part of
    every layer plans for the same expert count), or None without staged layers"""
    if not _S["layers"]:
        return None
    part = next(iter(_S["layers"].values())).hot
    rows = max(st.plan(_S["max_t"], st.hot).rows for st in _S["layers"].values())
    return rows, part.shapes[0][0], _per(part.shapes[1][0])


def attach(layer, hot, cold, make_part, pad):
    """the layer's LayerStage, or None (staging off, or nothing to stage); pad: an expert count, the same for all
    layers, that no part of any layer exceeds"""
    if not ENABLE or cold.n < 2:
        return None
    if not _S["max_t"]:         # the largest call the server makes (INK2_STAGE_MAX: outside a server)
        try:
            from vllm.config import get_current_vllm_config
            _S["max_t"] = int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)
        except Exception:  # noqa: BLE001
            _S["max_t"] = 8192
        _S["max_t"] = int(os.environ.get("INK2_STAGE_MAX", _S["max_t"]))
    st = LayerStage(layer, hot, cold, make_part, max(pad, hot.n_pad, cold.n_pad))
    if st.k < 1:
        return None
    _S["layers"][layer] = st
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
    inside = _S["g0"] < _S["buf"].numel()
    _LOG(f"buffer {_S['buf'].numel() / 2 ** 20:.0f} MiB in GPU memory; {len(ls)} layers stage "
         + " or ".join(f"{k} experts ({b / 2 ** 20:.0f} MiB)" for k, b in ks)
         + f" per prompt chunk; calls of {MIN_T} to {_S['max_t']} tokens; the first two parts' rows ("
         + f"{_S['g'].numel() * 2 / 2 ** 20:.0f} MiB) " + ("in the buffer's end" if inside else "in a buffer of their own"))
    # The buffer against the prompt chunk. G (the rows) grows with the chunk, and a buffer sized for a smaller chunk
    # either cannot hold it (G then takes memory of its own, which the KV cache loses) or leaves so little below it
    # that nearly a whole layer's copy has to fit the attention's step. From twice G on, both halves of the copy have
    # equal room. ink2.sh sizes the buffer from MAXBT; this says so when another launcher, or an explicit
    # INK2_STAGE_GB, did not.
    g_bytes = _S["g"].numel() * 2
    half = max(st.bytes for st in ls.values()) // 2
    enough = -(-2 * g_bytes // 10 ** 8) / 10              # twice G in GB, rounded up to 0.1
    if not inside:
        _LOG(f"NOTE: INK2_STAGE_GB={GB:g} is smaller than the rows of a {_S['max_t']}-token chunk's first two parts "
             f"({g_bytes / 1e9:.2f} GB): they take {g_bytes / 2 ** 20:.0f} MiB of their own, which the KV cache loses. "
             f"INK2_STAGE_GB={enough:g} or more holds them in the buffer's end with room for the copies")
    elif _S["g0"] < half // 2:
        _LOG(f"NOTE: INK2_STAGE_GB={GB:g} leaves {_S['g0'] / 2 ** 20:.0f} MiB below the rows of a {_S['max_t']}-token "
             f"chunk ({g_bytes / 1e9:.2f} GB) for the first half of a layer's copy ({half / 2 ** 20:.0f} MiB): most "
             f"of the copy then waits for the attention's step. INK2_STAGE_GB={enough:g} or more gives both halves "
             f"equal room")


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
        live = st is not None and MIN_T <= q.shape[0] <= _S["max_t"] and not torch.cuda.is_current_stream_capturing()
        late = live and st.late             # (the staged part awaits the copy: ink2/split.py, _forward_staged)
        if live and not (late and st.sent == _S["serial"]):
            st.issue(first=st.self_issue)       # (its first half started behind the previous layer's rest part)
        inner(self, positions, q, *args, **kwargs)
        if live and not late:
            st.join()
    _attention.__name__, _attention.__qualname__ = inner.__name__, inner.__qualname__
    step = eager_break_during_capture(_attention)

    def outer(self, positions, q, *args, **kwargs):
        # python side of a forward: a layer that starts its own copy is marked here, and the first half that the
        # previous layer started is awaited
        if not _S["wired"]:
            _wire()
        st = getattr(self, "_ink2_stage", None)
        if st is None:
            return step(self, positions, q, *args, **kwargs)
        on, cap = staged(q.shape[0])
        if st.self_issue and on:
            st.mark = _S["serial"]
        if not (LATE and on and cap is None):
            st.join_first()
            return step(self, positions, q, *args, **kwargs)
        # a forward outside the CUDA graphs: nothing of the attention step waits for the copy (the flag is up only
        # while this forward's step runs: a graph's replay of the step, which no python side precedes, never sees it)
        st.forked = -1
        st.late = True
        try:
            return step(self, positions, q, *args, **kwargs)
        finally:
            st.late = False
    A.Inkling2Attention._attention = outer
    _LOG(f"on: {GB:g} GB" + ("; forwards outside the CUDA graphs await a layer's copy at its staged part "
                              "(INK2_STAGE_LATE=1)" if LATE else ""))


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


_BYTES = {torch.uint8: 1, torch.float8_e4m3fn: 1, torch.float32: 4}


def _carve(mem, rows, *specs):
    """views [rows, cols] of dtype ([rows] for one column), one behind the other in the flat byte buffer `mem`
    (cols None: no tensor)"""
    out, off = [], 0
    for cols, dtype in specs:
        if cols is None:
            out.append(None)
            continue
        size = rows * cols * _BYTES[dtype]
        assert off + size <= mem.numel()
        t = mem[off:off + size].view(dtype)
        out.append(t.view(rows, cols) if cols > 1 else t)
        off = -(-(off + size) // 64) * 64
    return tuple(out)


def route_into(mem, partials, x, gate, part, plan, is_padding):
    """The image's ops.moe.route for a call of more than 16 tokens, with two things passed in that route() makes
    itself: `partials`, the router's output (route()'s first kernel, x times the gate's weights: the same for every
    part, so the three parts of a staged call share one), and `mem`, where the quantized rows go (route() allocates
    them per call). The kernels and their launch arguments are route()'s."""
    from vllm.models.inkling2.ops import moe as M
    tokens, hidden = x.shape
    topk, bounds = gate.topk, part.expert_bounds
    weight_amax, weight_denominator = part.scales("w13")
    nvfp4 = weight_amax is not None
    assert tokens > M.FUSED_ROUTING_MAX_TOKENS and x.is_contiguous() and gate.weight.is_contiguous()
    assert is_padding is None or (is_padding.shape == (tokens,) and is_padding.dtype == torch.bool)
    experts, num_local, n, rows, dev = gate.weight.shape[0], part.counts.numel(), tokens * topk, plan.rows, x.device
    src2dst, routed, ids, ranks = (torch.empty(n, dtype=torch.int32, device=dev) for _ in range(4))
    gammas = torch.empty(rows, dtype=torch.float32, device=dev)
    weights = torch.empty(n, dtype=torch.float32, device=dev)
    tiles = torch.empty(2 * plan.max_ctas + 3, dtype=torch.int32, device=dev)
    if nvfp4:
        quantized = _carve(mem, rows, (hidden // 2, torch.uint8), (hidden // 16, torch.float8_e4m3fn), (1, torch.float32))
    else:
        quantized = _carve(mem, rows, (hidden, torch.float8_e4m3fn), (hidden // 32, torch.uint8), (None, None))
    head = 1 << (hidden.bit_length() - 1)
    tail = hidden - head
    assert tail & (tail - 1) == 0 and (tail == 0 or tail >= 32)
    local_pow2 = triton.next_power_of_2(num_local)
    starts = torch.empty(3 * local_pow2, dtype=torch.int32, device=dev)
    M._route_tokens_kernel[(tokens,)](
        partials, gate.bias, bounds, is_padding, part.counts, part.counters, ids, ranks, weights, starts, tiles, tokens,
        gate.route_scale, E=experts, E_POW2=triton.next_power_of_2(experts), GROUPS=partials.shape[0], TOPK=topk,
        SORT=tokens <= 128, NUM_LOCAL=num_local, LOCAL_POW2=local_pow2, TILE=plan.tile, MAX_CTAS=plan.max_ctas,
        num_warps=4 if tokens <= 128 else 1, launch_pdl=True)
    if nvfp4 and tokens >= M.NVFP4_SCATTER_MIN_TOKENS:
        M._scatter_nvfp4_kernel[(tokens,)](
            x, starts, ids, ranks, weights, src2dst, gammas, routed, *quantized, weight_amax, weight_denominator,
            H=hidden, TOPK=topk, LOCAL_POW2=local_pow2, TILE=plan.tile, num_warps=1, enable_fp_fusion=False,
            launch_pdl=True)
    else:
        M._scatter_kernel[(tokens,)](
            x, starts, ids, ranks, weights, src2dst, gammas, routed, *quantized, weight_amax, weight_denominator,
            H=hidden, TOPK=topk, LOCAL_POW2=local_pow2, TILE=plan.tile, NVFP4=nvfp4, HEAD=head, TAIL=tail,
            BROADCAST=tokens < (4096 if nvfp4 else 512), LAUNCH_DEPENDENTS=tokens <= M.LAUNCH_DEPENDENTS_MAX_TOKENS,
            num_warps=2, enable_fp_fusion=False, launch_pdl=True)
    return (src2dst, gammas, routed, tiles), quantized


def situ_into(mem, x, gammas, gate_cap, up_cap, rows, tile, weight_amax, weight_denominator):
    """The image's ops.activation.swiglu_quantize with the memory of its outputs passed in (`mem`: the activation's
    quantized rows take the place of the gate/up input's, which the gate/up GEMM has read by then). The kernel and
    its launch arguments are swiglu_quantize's."""
    from vllm.models.inkling2.ops import activation as A
    num_rows, n = x.shape[0], x.shape[1] // 2
    routed, num_routed, cta_expert = rows
    nvfp4 = weight_amax is not None
    max_rows = routed.numel()
    num_warps, maxnreg = (4, None) if max_rows <= 16384 else (2, 72)
    if not nvfp4 and max_rows <= 512:
        assert n % 256 == 0
        head, tail, num_warps = 256, 0, 2
    else:
        head = 1 << (n.bit_length() - 1)
        tail = n - head
        assert tail & (tail - 1) == 0 and (tail == 0 or tail >= 32)
        if not nvfp4:
            num_warps, maxnreg = 2, None
    if nvfp4:
        out = _carve(mem, num_rows, (n // 2, torch.uint8), (n // 16, torch.float8_e4m3fn), (1, torch.float32))
    else:
        out = _carve(mem, num_rows, (n, torch.float8_e4m3fn), (n // 32, torch.uint8), (None, None))
    values, scales, row_scales = out
    A._situ_quantize_kernel[(min(max_rows, 16384), n // (head + tail))](
        x, gammas, values, scales, row_scales, routed, num_routed, cta_expert, weight_amax, weight_denominator,
        N=n, GATE_CAP=gate_cap, UP_CAP=up_cap, HEAD=head, TAIL=tail, TILE=tile, NVFP4=nvfp4,
        LAUNCH_DEPENDENTS=max_rows <= A.LAUNCH_DEPENDENTS_MAX_ROWS, num_warps=num_warps, maxnreg=maxnreg,
        enable_fp_fusion=False, launch_pdl=True)
    return out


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
