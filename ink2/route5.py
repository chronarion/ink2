"""INK2_ROUTE5=1: route3's work in one compact CUDA kernel (mega/route5.cu), a drop-in for ink2/route3.py.

route5(x, gate, hot, tail, band, is_padding, write_x=True, count=None) takes route3's arguments and returns route3's
values; every tensor it writes holds route3's bytes (both GPU parts' layouts and quantized rows, the band slot of the
3-bit band or of the exact band, the band's row counts). What differs is how the work is laid out: two kinds of
blocks in one grid (router products; one block per row that quantizes, selects, lays out and stores it), the router's
weights staged before the previous kernel has finished, no cooperative launch, and none of the image's route state
(a part's masks and counters stay untouched). The kernel is built once per start by nvcc for the serving
GPU (one binary for every layer, call size and band kind; NVFP4 and MXFP8 rows are its two instances).

setup(device) builds and loads the kernel and allocates its scratch; split.py calls it when the layers are built,
because nothing may be loaded or allocated for the first time while vLLM captures a CUDA graph.

  INK2_ROUTE5_BUILD (/root/.cache/vllm/route5): where the compiled kernel is cached
  INK2_ROUTE5_COOP=1: cooperative launch (every block resident before any runs; a diagnosis aid)
  INK2_ROUTE5_SMEM_MIN (122880): shared memory per block at least, so that an SM takes one block of the kernel
"""
import ctypes
import hashlib
import os
import subprocess
import sys

import torch

from ink2 import route3 as _r3

ENABLE = os.environ.get("INK2_ROUTE5", "0") == "1"
MAX_TOKENS = _r3.MAX_TOKENS
SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mega", "route5.cu")
NVCC = os.environ.get("INK2_NVCC", "/usr/local/cuda/bin/nvcc")
FLAGS = ["--cubin", "-arch=sm_103a", "-O3", "--fmad=false", "-std=c++17"]
_COOP = os.environ.get("INK2_ROUTE5_COOP", "0") == "1"
# shared memory a block asks for at least: above half of an SM's, so no SM runs two of the kernel's blocks at once
# (two router blocks on one SM run their products at half speed; the grid is never larger than the GPU's SM count)
_SMEM_MIN = int(os.environ.get("INK2_ROUTE5_SMEM_MIN", str(120 << 10)))
_LOG = lambda m: sys.stderr.write(f"INK2_ROUTE5 {m}\n")
_STATE = {}
F_WRITE_X, F_BAND_Q, F_COUNT, F_MEGA, F_PEER, F_PEER_EARLY = 1, 2, 4, 8, 16, 32
# the second GPU's mailbox (F_PEER; rtx/peer.cuh): the heads, then the id words, the routing weights and the early
# words of up to 32 rows
BOX_IDS, BOX_GAM, BOX_EARLY, BOX_ROWS = 128, 128 + 32 * 8 * 4, 128 + 2 * 32 * 8 * 4, 32


class _Part(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("src2dst", "gammas", "rows", "tiles", "qval", "qsca", "qrow", "wamax",
                                               "wden")]
    _fields_ += [(n, ctypes.c_int32) for n in ("lo", "hi", "mc", "cap")]


class _Mega(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("qval", "qsca", "qrow", "gammas", "row_pick", "src2dst", "tile_expert",
                                               "tile_end", "num_tiles", "task_counts", "tile_words", "acc", "done")]


class _Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "bias", "padding", "scratch")]
    _fields_ += [("a", _Part), ("c", _Part)]
    _fields_ += [(n, ctypes.c_void_p) for n in ("xb", "idsb", "gamb", "qvalb", "qscab", "qrowb", "accb")]
    _fields_ += [(n, ctypes.c_int32) for n in ("band_lo", "band_hi", "T", "tile")]
    _fields_ += [("route_scale", ctypes.c_float), ("flags", ctypes.c_int32), ("m", _Mega)]
    _fields_ += [("head", ctypes.c_void_p), ("layer", ctypes.c_int32), ("pad", ctypes.c_int32)]
    _fields_ += [("hot_hi", ctypes.c_void_p)]


def _ok(res):
    from cuda.bindings import driver as cu
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"INK2_ROUTE5: CUDA driver call failed: {err!r}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


def build(build_dir=None, extra=(), source=None):
    """the kernel's cubin (cached by the hash of the source and the flags)"""
    build_dir = build_dir or os.environ.get("INK2_ROUTE5_BUILD", "/root/.cache/vllm/route5")
    source = source or SOURCE
    src = open(source).read()
    key = hashlib.sha256((src + " ".join(FLAGS) + " ".join(extra)).encode()).hexdigest()[:16]
    cubin = os.path.join(build_dir, f"route5_{key}.cubin")
    if not os.path.exists(cubin):
        os.makedirs(build_dir, exist_ok=True)
        tmp = f"{cubin}.{os.getpid()}.tmp"
        r = subprocess.run([NVCC, *FLAGS, *extra, "-o", tmp, source], capture_output=True, text=True, cwd=build_dir)
        if r.returncode != 0:
            last = ((r.stderr or r.stdout).strip().splitlines() or [""])[-1][:300]
            raise RuntimeError(f"INK2_ROUTE5=1: building mega/route5.cu failed ({last}); start without INK2_ROUTE5, "
                               f"or see the compiler's output:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
        os.replace(tmp, cubin)
    return cubin


class Kernel:
    """the loaded kernel on one device: its two instances, the launch sizes and the scratch buffer"""

    def __init__(self, device, build_dir=None, extra=(), source=None):
        from cuda.bindings import driver as cu
        self.cu, self.device = cu, torch.device(device)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)                    # (the device's context is current on this thread)
            with open(build(build_dir, extra, source), "rb") as f:
                self.module = _ok(cu.cuModuleLoadData(f.read()))
            n = _ok(cu.cuModuleGetFunctionCount(self.module))
            funcs = {_ok(cu.cuFuncGetName(f)).decode(): f for f in _ok(cu.cuModuleEnumerateFunctions(n, self.module))}
            pick = lambda key: next(f for name, f in funcs.items() if key in name)  # noqa: E731
            self.f = {True: pick("route5_kernelILi0E"), False: pick("route5_kernelILi1E")}     # NVFP4, MXFP8 rows
            self.f_leave = pick("route5_peer_leave")
            info = torch.zeros(16, dtype=torch.int32, device=self.device)
            ptr = ctypes.c_void_p(info.data_ptr())
            params = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ok(cu.cuLaunchKernel(pick("route5_info"), 1, 1, 1, 1, 1, 1, 0, self._stream(), ctypes.addressof(params), 0))
            torch.cuda.synchronize(self.device)
            (args, part, scratch, self.routers, self.threads, self.smem0, self.smem_row, self.x_fma, self.per_row,
             self.per_call) = info.tolist()[:10]
            assert args == ctypes.sizeof(_Args) and part == ctypes.sizeof(_Part), (args, part)
            for f in self.f.values():      # more dynamic shared memory than a kernel gets by default
                _ok(cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                          max(_SMEM_MIN, self.smem0 + MAX_TOKENS * self.smem_row)))
            # the blocks' meeting words (they only count up) and the call's hand-over data
            self.scratch = torch.zeros(scratch + 1024, dtype=torch.uint8, device=self.device)
            assert self.scratch.data_ptr() % 128 == 0
            self.leave(None)                # (loaded now: nothing is loaded for the first time during a graph capture)
            torch.cuda.synchronize(self.device)

    def _stream(self):
        return self.cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def launch(self, args, nvfp4, pdl=True):
        """on the current torch stream of the device; returns at once (stream order)"""
        cu, T = self.cu, args.T
        attrs = []
        if pdl:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a)
        if _COOP:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            a.value.cooperative = 1
            attrs.append(a)
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.routers + self.per_row * T + self.per_call, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.threads, 1, 1
        cfg.sharedMemBytes = max(_SMEM_MIN, self.smem0 + -(-T // 8) * 8 * self.smem_row)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
        with torch.cuda.device(self.device):      # (the caller may have another GPU current: the band's)
            cfg.hStream = self._stream()
            _ok(cu.cuLaunchKernelEx(cfg, self.f[bool(nvfp4)], ctypes.addressof(params), 0))


    def leave(self, box):
        """on the current torch stream of the device: the head that makes the band's persistent kernel leave
        (ink2/peer.py). box: the mailbox's address as this GPU maps it (None: a launch that does nothing)"""
        cu = self.cu
        scratch = ctypes.c_void_p(self.scratch.data_ptr())
        head = ctypes.c_void_p(box)
        params = (ctypes.c_void_p * 2)(ctypes.addressof(scratch), ctypes.addressof(head))
        with torch.cuda.device(self.device):
            _ok(cu.cuLaunchKernel(self.f_leave, 1, 1, 1, 1, 1, 1, 0, self._stream(), ctypes.addressof(params), 0))


def setup(device=None, build_dir=None):
    """build, load and allocate for `device` (default: the current one), once; returns the Kernel"""
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if device not in _STATE:
        from ink2 import tie as _tie          # (equal selection keys to the lower checkpoint id: ink2/tie.py)
        k = _STATE[device] = Kernel(device, build_dir, extra=("-DR5_TIE_CKPT",) if _tie.ENABLE else ())
        _LOG(f"routing kernel loaded on {torch.cuda.get_device_name(device)} ({device}): {k.routers} router blocks, "
             f"{k.threads} threads per block, {k.scratch.numel() >> 10} KiB of scratch")
    return _STATE[device]


def _ptr(t):
    return None if t is None else t.data_ptr()


def _part(part, routing, quantized, plan):
    src2dst, gammas, rows, tiles = routing
    qval, qsca, qrow = quantized
    amax, den = part.scales("w13")
    lo = int(part.start)
    return _Part(src2dst=_ptr(src2dst), gammas=_ptr(gammas), rows=_ptr(rows), tiles=_ptr(tiles), qval=_ptr(qval),
                 qsca=_ptr(qsca), qrow=_ptr(qrow), wamax=_ptr(amax), wden=_ptr(den), lo=lo, hi=lo + int(part.n),
                 mc=plan.max_ctas, cap=0)


def route5(x, gate, hot, tail, band, is_padding, write_x=True, count=None):
    """route3's signature and results (ink2/route3.py)"""
    tokens, hidden = x.shape
    k = _STATE.get(x.device)
    if k is None or x.data_ptr() % 16 or gate.weight.data_ptr() % 16:
        # (never seen: every tensor of the engine starts on a 64-byte boundary) the rows are read 16 bytes at a time
        return _r3.route3(x, gate, hot, tail, band, is_padding, write_x=write_x, count=count)
    assert tokens <= MAX_TOKENS and x.is_contiguous() and gate.weight.is_contiguous() and x.dtype == torch.bfloat16
    assert is_padding is None or (is_padding.shape == (tokens,) and is_padding.dtype == torch.bool)
    experts, topk = gate.weight.shape[0], gate.topk
    assert (experts, hidden, topk) == (384, 4608, 8), "the kernel is built for 384 experts, 4,608 inputs and 8 picks"
    plan_a, plan_c = hot.plan(tokens), tail.plan(tokens)
    if plan_a.tile < tokens:      # one tile per expert: the token tile must hold every token
        plan_a = _r3.expert_plan(tokens, topk, hot.n_pad, hot.nvfp4, hot.shapes, 32)
    if plan_c.tile < tokens:
        plan_c = _r3.expert_plan(tokens, topk, tail.n_pad, tail.nvfp4, tail.shapes, 32)
    assert plan_a.tile == plan_c.tile >= tokens and hot.nvfp4 == tail.nvfp4
    ra, qa = _r3._outputs(tokens, topk, plan_a, hot.nvfp4, hidden, x.device)
    rc, qc = _r3._outputs(tokens, topk, plan_c, tail.nvfp4, hidden, x.device)
    b4 = getattr(band, "q_g", None) is not None      # the exact band: its slot takes the quantized row
    assert not b4 or (band.nvfp4 == hot.nvfp4 and plan_a.tile < 128 and tokens <= band.max_tokens)
    assert count is None or (b4 and count.dtype == torch.int64 and count.is_contiguous())
    assert hot.start == 0 and hot.n == band.H and tail.start == band.H + band.W and tail.start + tail.n == experts
    flags = (F_WRITE_X if (write_x and not b4) else 0) | (F_BAND_Q if b4 else 0) | (F_COUNT if count is not None else 0)
    args = _Args(
        x=x.data_ptr(), w=gate.weight.data_ptr(), bias=gate.bias.data_ptr(), padding=_ptr(is_padding),
        scratch=k.scratch.data_ptr(), a=_part(hot, ra, qa, plan_a), c=_part(tail, rc, qc, plan_c),
        xb=None if b4 else band.x_g.data_ptr(), idsb=band.ids_g.data_ptr(), gamb=band.gam_g.data_ptr(),
        qvalb=band.q_g.data_ptr() if b4 else None, qscab=band.s_g.data_ptr() if b4 else None,
        qrowb=band.a_g.data_ptr() if (b4 and hot.nvfp4) else None, accb=_ptr(count),
        band_lo=band.H, band_hi=band.H + band.W, T=tokens, tile=plan_a.tile, route_scale=float(gate.route_scale),
        flags=flags)
    k.launch(args, hot.nvfp4)
    return (ra, qa, plan_a), (rc, qc, plan_c)


class NoBand:
    """the band slot of a layer without an RTX band (INK2_MEGA in the standard profile): positions [H, H) are empty,
    and the ids and weights route5 stores for every pick land in this small buffer, never read"""

    def __init__(self, H, device, topk=8):
        self.H, self.W, self.max_tokens = H, 0, MAX_TOKENS
        self.ids_g = torch.empty(MAX_TOKENS * topk, dtype=torch.int32, device=device)
        self.gam_g = torch.empty(MAX_TOKENS * topk, dtype=torch.float32, device=device)
        self.x_g = None


def route5_mega(x, gate, hot, tail, band, is_padding, lay, write_x=True, count_band=None, count_parts=None, done=None,
                peer=None):
    """megakernel mode (INK2_MEGA): the same routing, weights and quantized rows as route5(), and the band slot as
    route5() writes it, but the hot part's and the tail's rows go into the megakernel's layout `lay` (mega/megamoe.py
    Layout of the layer's format: tiles of 16 rows, the hot part's first, block scales with one 128-row atom per tile); the
    kernel also zeroes the megakernel's counters and the call's tile words, counts the hot and tail rows per position
    into count_parts (int64 [E], what combine2 counts otherwise) and zeroes the band's done word `done` (host memory)
    before the band can start. band: the layer's band, or NoBand. peer: (address of the mailbox as this GPU maps it,
    layer, early) when the band's persistent kernel takes the call (ink2/peer.py): the picks' ids and weights then go
    into the mailbox (rtx/peer.cuh: head, ids, weights) instead of the slot, the ids last and with the call's sequence
    number; early: each row is also announced as soon as it is in the slot. Returns nothing: everything is in `lay`.
    A hot part that can grow (ink2/grow.py: hot.bound, a word in device memory, and hot.cap experts in its tensors):
    the kernel reads from the word where the hot part ends in this call; the tail keeps its numbering."""
    tokens, hidden = x.shape
    k = _STATE[x.device]
    assert x.data_ptr() % 16 == 0 and gate.weight.data_ptr() % 16 == 0
    assert tokens <= MAX_TOKENS and x.is_contiguous() and gate.weight.is_contiguous() and x.dtype == torch.bfloat16
    assert is_padding is None or (is_padding.shape == (tokens,) and is_padding.dtype == torch.bool)
    experts, topk = gate.weight.shape[0], gate.topk
    assert (experts, hidden, topk) == (384, 4608, 8), "the kernel is built for 384 experts, 4,608 inputs and 8 picks"
    assert hot.nvfp4 == tail.nvfp4 == lay.k.nvfp4, "the layout is another format's"
    assert lay.k.block_m == 16 and lay.k.max_tiles * 16 >= tokens * topk and lay.src2dst.numel() >= tokens * topk
    b4 = getattr(band, "q_g", None) is not None      # the exact band: its slot takes the quantized row
    assert not b4 or (band.nvfp4 == hot.nvfp4 and tokens <= band.max_tokens)
    assert count_band is None or (b4 and count_band.dtype == torch.int64 and count_band.is_contiguous())
    assert count_parts is None or (count_parts.dtype == torch.int64 and count_parts.is_contiguous())
    assert hot.start == 0 and hot.n == band.H and tail.start == band.H + band.W and tail.start + tail.n == experts
    flags = (F_MEGA | (F_WRITE_X if (write_x and not b4 and band.x_g is not None) else 0) | (F_BAND_Q if b4 else 0)
             | (F_COUNT if count_band is not None else 0) | (F_PEER if peer is not None else 0)
             | (F_PEER_EARLY if peer is not None and peer[2] else 0))
    assert peer is None or (done is not None and band.W > 0 and tokens <= BOX_ROWS), "a mailbox call needs the band's done word"
    box = peer[0] if peer is not None else None

    bound = getattr(hot, "bound", None)
    if bound is not None:
        assert band.W == 0 and bound.dtype == torch.int32 and bound.device == x.device and hot.cap >= hot.n, \
            "a hot part that grows has no RTX band beside it"

    def bounds(part, cap=0):
        amax, den = part.mega_scales("w13")      # (6-bit scale codes, ink2/sf6.py: the amax that goes with them)
        lo = int(part.start)
        return _Part(wamax=_ptr(amax), wden=_ptr(den), lo=lo, hi=lo + int(part.n), mc=0, cap=cap)

    m = _Mega(qval=lay.values.data_ptr(), qsca=lay.scales.data_ptr(), qrow=_ptr(lay.row_scale),
              gammas=lay.gammas.data_ptr(), row_pick=lay.row_pick.data_ptr(), src2dst=lay.src2dst.data_ptr(),
              tile_expert=lay.tile_expert.data_ptr(), tile_end=lay.tile_end.data_ptr(),
              num_tiles=lay.num_tiles.data_ptr(), task_counts=lay.task_counts.data_ptr(),
              tile_words=lay.tile_words.data_ptr(), acc=_ptr(count_parts), done=_ptr(done))
    args = _Args(
        x=x.data_ptr(), w=gate.weight.data_ptr(), bias=gate.bias.data_ptr(), padding=_ptr(is_padding),
        scratch=k.scratch.data_ptr(), a=bounds(hot, int(hot.cap) if bound is not None else 0), c=bounds(tail),
        xb=None if (b4 or band.x_g is None) else band.x_g.data_ptr(),
        idsb=band.ids_g.data_ptr() if box is None else box + BOX_IDS,
        gamb=band.gam_g.data_ptr() if box is None else box + BOX_GAM, qvalb=band.q_g.data_ptr() if b4 else None,
        qscab=band.s_g.data_ptr() if b4 else None, qrowb=band.a_g.data_ptr() if (b4 and hot.nvfp4) else None,
        accb=_ptr(count_band), band_lo=band.H, band_hi=band.H + band.W, T=tokens, tile=16,
        route_scale=float(gate.route_scale), flags=flags, m=m, head=box, layer=peer[1] if peer is not None else 0, pad=0,
        hot_hi=_ptr(bound))
    k.launch(args, hot.nvfp4)

