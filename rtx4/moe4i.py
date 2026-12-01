"""moe4i: the RTX band of OFFICIAL Inkling 2 Small experts ("band4"): NVFP4 (layers 0-39) and MXFP8 (layers 40-47)
exactly as published, with the GB300 path's numerics (W4A4 / W8A8, vLLM's activation quantizers, bf16 GEMM outputs).
Same call interface as rtx/moe3i.Band.

    import moe4i
    m = moe4i.load()                                         # JIT build for sm_120a (cached in ./build); load(fast=True)
    experts = [moe4i.pack_expert(raw, dev=dev) for raw in moe4i.experts_from_engine(part, ids, dev)]
    band = moe4i.Band(m, experts, dev, dens=moe4i.engine_dens(part))   # one layer (ink2/band4.py)
    out = band(x, ids, gam, out=None, rows=None)             # x bf16 [R, 4608] quantized on the RTX (prep kernel)
    out = band.forward_q(ids, gam, R, out=None, rows=None)   # rows already quantized into band.xq / xs / xa
        ids int32 [R, 8] (local band ids, -1 = not in the band), gam fp32 [R, 8] -> fp32 [R, 4608]: the band's partial,
        the fp32 sum in slot order of each band pick's bf16 down output (combine2's `extra`)

An expert on the RTX is one uint8 blob (pack_expert): gate/up units then down units, the checkpoint's bytes in the
block-scaled MMA's register order (NVFP4 17,915,904 B, MXFP8 32,845,824 B), plus its two fp32 weight amax (NVFP4). The
layer's two outer-scale denominators enter as rcp_rn(1536 * den) (fp32, computed here as vLLM does).

The persistent kernel (rtx/peer.cuh, the end of moe4i.cu): one launch per format that takes call after call from a
mailbox and the layers' slots in host memory instead of a chain of launches per call, with the chain's bits:
    layers, work = peer_buffers(m, dev)          # the launches' layer table and their state, once per GPU
    band.peer_layer(layers, layer, q, s, a, out, done)   # addresses of the layer's slot as this GPU maps them
    peer_launch(m, layers, work, scratch, fmt, box, idle_s, wait_s)    # on the current stream; returns at once
"""
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
H, I, TOPK = 4608, 2304, 8
NVFP4, MXFP8 = 0, 1
FMT = {"nvfp4": NVFP4, "mxfp8": MXFP8}
# no --use_fast_math and no FMA contraction: the quantizers and the activation are IEEE operation for operation
FLAGS = ["-O3", "-fmad=false", "-gencode=arch=compute_120a,code=sm_120a"]
UB = {NVFP4: 2304, MXFP8: 4224}                 # bytes per unit (64 rows x 64 k)
UNITS13, UNITS2 = (2 * I // 64) * (H // 64), (H // 64) * (I // 64)
EXPERT_BYTES = {f: (UNITS13 + UNITS2) * ub for f, ub in UB.items()}
MINU = {NVFP4: 1, MXFP8: 1}                     # stream-K: minimum units per warp


def _peer_include():
    """where peer.cuh is (the 3-bit band's directory: beside this one in the engine; INK2_RTX_INC names another)"""
    for d in (os.environ.get("INK2_RTX_INC", ""), HERE, os.path.join(HERE, "..", "rtx"), "/ink2engine/rtx"):
        if d and os.path.exists(os.path.join(d, "peer.cuh")):
            return [os.path.abspath(d)]
    raise RuntimeError("moe4i: peer.cuh not found (it is in the engine's rtx/ directory; INK2_RTX_INC names another place)")


def build_key(source, include_dirs, flags):
    """16 hex digits over the source, the local headers it includes (#include "...", followed through), the flags and
    the torch build it is compiled against: the name of the build's own directory, so a binary is only ever loaded
    for the text it was built from (the JIT build itself goes by file times, which a restored tree or a state
    directory left by another version can get wrong)"""
    import hashlib
    import re
    texts, todo = {}, [("", source)]
    while todo:
        name, path = todo.pop()
        if name in texts:
            continue
        with open(path) as f:
            texts[name] = f.read()
        for inc in re.findall(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', texts[name], re.M):
            for d in (os.path.dirname(path), *include_dirs):
                if os.path.exists(os.path.join(d, inc)):
                    todo.append((inc, os.path.join(d, inc)))
                    break
    h = hashlib.sha256()
    for name in sorted(texts):
        h.update(f"{name}\0{texts[name]}\0".encode())
    h.update(" ".join([*flags, torch.__version__, str(torch.version.cuda)]).encode())
    return h.hexdigest()[:16]


def load(name=None, extra=(), build=None, fast=False):
    """JIT build of moe4i.cu, in a directory of `build` named by build_key(). fast: True or "fast": -DMOE4I_FAST (one
    MMA per 64 k, tensor-core fp32 accumulation); "fasti": -DMOE4I_FASTI (one MMA per 64 k from a zero accumulator,
    integer sums: independent of the batch by construction); False or "exact": the exact build"""
    from torch.utils.cpp_extension import load as _load
    flag = {True: "-DMOE4I_FAST", "fast": "-DMOE4I_FAST", "fasti": "-DMOE4I_FASTI"}.get(fast)
    extra = list(extra) + ([flag] if flag and flag not in extra else [])
    name = name or "moe4i" + "".join(f.replace("-D", "_").replace("=", "") for f in extra)
    extra += os.environ.get("INK2_RTX_CFLAGS", "").split()       # (measurement builds)
    src, inc = os.path.join(HERE, "moe4i.cu"), _peer_include()
    bd = os.path.join(build or os.path.join(HERE, "build", name), build_key(src, inc, FLAGS + extra))
    os.makedirs(bd, exist_ok=True)
    return _load(name=name, sources=[src], build_directory=bd, verbose=False, extra_cuda_cflags=FLAGS + extra,
                 extra_include_paths=inc)


def peer_buffers(m, dev):
    """(layer table, state) of the persistent kernels on dev: zeroed once, then the kernels' own"""
    layers = torch.zeros(m.PEER_LAYERS * m.PEER_LAYER_BYTES, dtype=torch.uint8, device=dev)
    work = torch.zeros(m.PEER_WORK_BYTES, dtype=torch.uint8, device=dev)
    assert work.data_ptr() % 128 == 0
    return layers, work


def peer_launch(m, layers, work, scratch, fmt, box, idle_s=2.0, wait_s=2.0, pref=0):
    """the persistent kernel of a format on the current stream of the table's GPU. box: address of the mailbox
    (m.PEER_BOX_BYTES of host memory as this GPU maps it); it leaves after idle_s without a call (0: never); a wait
    inside a call that takes longer than wait_s stops it (pref: the 3-bit band's kernel only)"""
    idle_ns = max(1, round(idle_s * 1e9)) if idle_s > 0 else 0
    m.peer_launch(layers, work, list(scratch), int(fmt), int(box), idle_ns, max(1, round(wait_s * 1e9)))


# ---- layouts --------------------------------------------------------------------------------------------------------
def unshuffle_rows(x):
    """inverse of vllm/models/inkling2/ops/block_scales.shuffle_rows (rows 4a + b <- 8b + a in each block of 32)"""
    rows, cols = x.shape[-2:]
    assert rows % 32 == 0
    return x.reshape(-1, rows // 32, 4, 8, cols).transpose(2, 3).reshape(x.shape).contiguous()


def unswizzle_block_scales(s):
    """inverse of block_scales.swizzle_block_scales (R128c4 -> row-major)"""
    rows, cols = s.shape[-2:]
    assert rows % 128 == 0 and cols % 4 == 0
    return s.reshape(-1, rows // 128, cols // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(s.shape).contiguous()


def r8c4_offsets(rows, cols):
    """block_scales._scale_offsets for GEMM token tiles below 128 rows: offset of scale (r, c) of an [R, C] scale
    matrix in the R8c4 layout (route3 / swiglu_quantize outputs) -> int64 [R, C] (gather to get row-major)"""
    r = torch.arange(rows)[:, None]
    c = torch.arange(cols)[None, :]
    return ((r // 8) * (cols // 4) + c // 4) * 32 + (r % 8) * 4 + c % 4


def _u8(t):
    if isinstance(t, np.ndarray):
        t = torch.from_numpy(t)
    return t.contiguous().view(torch.uint8)


def pack_nvfp4(q, s):
    """q uint8 [N, K/2] (e2m1 pairs, low nibble = even column), s e4m3 [N, K/16] -> uint8 [N/64 * K/64, 2304]: per unit
    (64 rows x 64 k, rows-major over k) 4 tiles of 16 rows in mma A-fragment order (lane l = 4 g + t: 16 bytes = rows g,
    g + 8 at bytes 4t.. and 16 + 4t.. of the 32-byte k block), then the 4 tiles' scales (16 rows x 4)"""
    return _perm_nvfp4(_u8(q), _u8(s))


def _perm_nvfp4(q, s):
    """pack_nvfp4's permutation on elements of any dtype (bytes, or byte offsets for engine_index)"""
    N, K = q.shape[0], q.shape[1] * 2
    assert N % 64 == 0 and K % 64 == 0 and s.shape == (N, K // 16)
    G, KB = N // 64, K // 64
    tiles = q.view(G, 4, 2, 8, KB, 2, 4, 4).permute(0, 4, 1, 3, 6, 5, 2, 7).reshape(G, KB, 2048)
    sc = s.view(G, 4, 16, KB, 4).permute(0, 3, 1, 2, 4).reshape(G, KB, 256)
    return torch.cat([tiles, sc], 2).reshape(G * KB, 2304)


def pack_mxfp8(q, s):
    """q e4m3 [N, K], s ue8m0 uint8 [N, K/32] -> uint8 [N/64 * K/64, 4224]: per unit 2 k-halves x 4 tiles (16 rows x 32 k)
    in mma A-fragment order (lane 4 g + t: rows g, g + 8 at bytes 4t.. and 16 + 4t..), then 2 x 4 x 16 scale bytes"""
    return _perm_mxfp8(_u8(q), _u8(s))


def _perm_mxfp8(q, s):
    """pack_mxfp8's permutation on elements of any dtype"""
    N, K = q.shape
    assert N % 64 == 0 and K % 64 == 0 and s.shape == (N, K // 32)
    G, KB = N // 64, K // 64
    tiles = q.view(G, 4, 2, 8, KB, 2, 2, 4, 4).permute(0, 4, 5, 1, 3, 7, 6, 2, 8).reshape(G, KB, 4096)
    sc = s.view(G, 4, 16, KB, 2).permute(0, 3, 4, 1, 2).reshape(G, KB, 128)
    return torch.cat([tiles, sc], 2).reshape(G * KB, 4224)


def unpack_unit_nvfp4(unit):
    """one packed NVFP4 unit (uint8 [2304]) -> (q uint8 [64, 32], s uint8 [64, 4]), decoded from the MMA's fragment
    layout as cute/atom/mma_traits_sm120.hpp states it (SM120_16x8x64_TN_VS), NOT by inverting pack_nvfp4: lane
    (t0 = lane % 4, t1 = lane / 4), register r, nibble j holds row t1 + 8 (r & 1), k = 8 t0 + j + 32 (r >> 1)"""
    u = np.asarray(unit, dtype=np.uint8).reshape(-1)
    q = np.zeros((64, 32), dtype=np.uint8)
    for t in range(4):
        for lane in range(32):
            t0, t1 = lane % 4, lane // 4
            regs = u[t * 512 + lane * 16:t * 512 + lane * 16 + 16].view("<u4")
            for r in range(4):
                row = 16 * t + t1 + 8 * (r & 1)
                for j in range(8):
                    k = 8 * t0 + j + 32 * (r >> 1)
                    q[row, k // 2] |= ((int(regs[r]) >> (4 * j)) & 15) << (4 * (k & 1))
    s = u[2048:].reshape(4, 16, 4).reshape(64, 4).copy()
    return q, s


def unpack_unit_mxfp8(unit):
    """one packed MXFP8 unit (uint8 [4224]) -> (q uint8 [64, 64], s uint8 [64, 2]) from the m16n8k32 fragment layout
    (SM80_16x8x32: register r, byte j holds row t1 + 8 (r & 1), k = 4 t0 + j + 16 (r >> 1))"""
    u = np.asarray(unit, dtype=np.uint8).reshape(-1)
    q = np.zeros((64, 64), dtype=np.uint8)
    for h in range(2):
        for t in range(4):
            for lane in range(32):
                t0, t1 = lane % 4, lane // 4
                b = u[(h * 4 + t) * 512 + lane * 16:(h * 4 + t) * 512 + lane * 16 + 16]
                for r in range(4):
                    row = 16 * t + t1 + 8 * (r & 1)
                    for j in range(4):
                        q[row, 32 * h + 4 * t0 + j + 16 * (r >> 1)] = b[4 * r + j]
    s = u[4096:].reshape(2, 4, 16).transpose(1, 2, 0).reshape(64, 2).copy()
    return q, s


def rcp_den(den):
    """rcp_rn(1536 * den) in fp32, as vLLM's kernels compute it"""
    d = np.float32(np.asarray(den, dtype=np.float32).reshape(-1)[0])
    return float(np.float32(1.0) / (np.float32(1536.0) * d))


# ---- experts --------------------------------------------------------------------------------------------------------
def pack_expert(raw, dst=None, dev=None):
    """raw: checkpoint-layout tensors of one expert (fmt, w13, s13, w2, s2, [a13, a2]; torch or numpy)
    -> {"fmt", "w13", "w2" (uint8 unit views), "a13", "a2", "blob"}; dst: an optional uint8 [EXPERT_BYTES[fmt]] tensor
    (e.g. a slice of a layer buffer on the RTX) to pack into"""
    fmt = FMT[raw["fmt"]] if isinstance(raw["fmt"], str) else raw["fmt"]
    pk = pack_nvfp4 if fmt == NVFP4 else pack_mxfp8
    t = {k: (_u8(raw[k]).to(dev) if dev is not None else _u8(raw[k])) for k in ("w13", "s13", "w2", "s2")}
    u13, u2 = pk(t["w13"], t["s13"]), pk(t["w2"], t["s2"])
    assert u13.shape[0] == UNITS13 and u2.shape[0] == UNITS2
    nb = EXPERT_BYTES[fmt]
    if dst is None:
        dst = torch.empty(nb, dtype=torch.uint8, device=u13.device)
    assert dst.dtype == torch.uint8 and dst.numel() == nb and dst.is_contiguous()
    dst[:u13.numel()].copy_(u13.view(-1))
    dst[u13.numel():].copy_(u2.view(-1))
    out = {"fmt": fmt, "blob": dst, "w13": dst[:u13.numel()], "w2": dst[u13.numel():]}
    if fmt == NVFP4:
        out["a13"], out["a2"] = float(raw["a13"]), float(raw["a2"])
    return out


def experts_from_engine(part, idx, dev=None):
    """raw experts from an engine part (ink2/split.py _Part: rows shuffled, scales R128c4-swizzled, as the image's
    Inkling2Experts stores them), positions idx of the part -> list of raw dicts (on dev, default the part's device)"""
    out = []
    host = getattr(part, "_host", None) or {}          # a Grace part: its pinned host tensors (the device views alias them)
    for j in idx:
        d = {"fmt": "nvfp4" if part.nvfp4 else "mxfp8"}
        for name in ("w13", "w2"):
            w = host.get(f"{name}_weight", getattr(part, f"{name}_weight"))[j]
            s = host.get(f"{name}_weight_scale", getattr(part, f"{name}_weight_scale"))[j]
            if dev is not None:
                w, s = w.to(dev), s.to(dev)
            d[name] = unshuffle_rows(_u8(w))
            d["s" + name[1:]] = unshuffle_rows(unswizzle_block_scales(_u8(s)))
            if part.nvfp4:
                d["a" + name[1:]] = float(getattr(part, f"{name}_weight_amax")[j])
        out.append(d)
    return out


# An expert as the engine stores it (ink2/split.py _Part: rows shuffled, block scales R128c4-swizzled): four tensors, in
# this order in a staging buffer of EXPERT_BYTES[fmt]; (name, columns of bytes per output row)
ENGINE_TENSORS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
ENGINE_COLS = {NVFP4: (H // 2, H // 16, I // 2, I // 16), MXFP8: (H, H // 32, I, I // 32)}
assert all(sum(c) * H == EXPERT_BYTES[f] for f, c in ENGINE_COLS.items())      # (both projections have 4608 output rows)


def engine_spans(fmt):
    """[(first byte, bytes)] of the four engine tensors in the staging buffer"""
    out, off = [], 0
    for c in ENGINE_COLS[fmt]:
        out.append((off, H * c))
        off += H * c
    return out


def engine_index(fmt):
    """int32 [EXPERT_BYTES[fmt]]: for each byte of a packed expert, the offset of that byte in the staging buffer
    (engine layout). Packing is a fixed permutation of bytes, so one gather turns an expert as the engine stores it
    into the expert as the RTX kernel reads it: torch.index_select(staging, 0, index, out=slot). Built with the very
    functions pack_expert / experts_from_engine apply to the bytes (here applied to the offsets)."""
    ids = [torch.arange(a, a + n, dtype=torch.int32).view(H, n // H) for a, n in engine_spans(fmt)]
    perm = _perm_nvfp4 if fmt == NVFP4 else _perm_mxfp8
    u13 = perm(unshuffle_rows(ids[0]), unshuffle_rows(unswizzle_block_scales(ids[1])))
    u2 = perm(unshuffle_rows(ids[2]), unshuffle_rows(unswizzle_block_scales(ids[3])))
    assert u13.shape[0] == UNITS13 and u2.shape[0] == UNITS2
    return torch.cat([u13.reshape(-1), u2.reshape(-1)]).contiguous()


def stage_engine(staging, tensors, non_blocking=True):
    """the four engine tensors of one expert (any device, e.g. pinned host slices of a Grace part) into the staging
    buffer (uint8 [EXPERT_BYTES]): four plain copies, no temporaries"""
    fmt = NVFP4 if staging.numel() == EXPERT_BYTES[NVFP4] else MXFP8
    for t, (a, n) in zip(tensors, engine_spans(fmt)):
        staging[a:a + n].copy_(t.contiguous().view(torch.uint8).view(-1), non_blocking=non_blocking)


def engine_dens(part):
    """the part's (w13, w2) outer-scale denominators (NVFP4) or None"""
    if not part.nvfp4:
        return None
    return (float(part.w13_weight_outer_scale_denominator.reshape(-1)[0]),
            float(part.w2_weight_outer_scale_denominator.reshape(-1)[0]))


def load_layer_ckpt(ck, layer, eids, dev, buf=None):
    """the experts eids of a layer from a checkpoint reader (ck.fmt(layer), ck.expert(layer, e) -> raw dict with
    den13 / den2), packed on dev into one layer buffer (uint8 [len(eids), bytes], returned in each expert as "blob"
    views) -> (experts, dens). Tests only: the engine loads from its own parts (experts_from_engine)."""
    fmt = FMT[ck.fmt(layer)]
    if buf is None:
        buf = torch.empty(len(eids), EXPERT_BYTES[fmt], dtype=torch.uint8, device=dev)
    out, dens = [], None
    for j, e in enumerate(eids):
        raw = ck.expert(layer, e)
        if fmt == NVFP4:
            dens = (float(raw["den13"]), float(raw["den2"]))
        out.append(pack_expert(raw, buf[j], dev=dev))
    return out, dens


def situ_lut(tables, dev):
    """fp32 [2, 65536] SiTU tables (m.tables(dev) of the GB300, or ref4.situ_tables()) -> the lut tensor for Band"""
    if not torch.is_tensor(tables):
        tables = torch.from_numpy(np.stack([np.asarray(t, dtype=np.float32) for t in tables]))
    return tables.to(dev).contiguous().view(2, 65536)


class Band:
    """One layer's band: per local id a packed expert (several ids may share one); the pointer / amax tables and the
    scratch (one scratch serves every layer on a stream: the chain leaves it clean)."""

    def __init__(self, m, experts, dev, dens=None, scratch=None, minu=None, lut=None):
        self.m, self.dev, self.nb = m, dev, len(experts)
        assert 1 <= self.nb <= m.NBMAX, f"band size {self.nb} > {m.NBMAX}"
        fmts = {e["fmt"] for e in experts}
        assert len(fmts) == 1, "one format per layer"
        self.fmt = fmts.pop()
        ub = UB[self.fmt]
        for e in experts:
            for k, n in (("w13", UNITS13), ("w2", UNITS2)):
                t = e[k]
                assert t.dtype == torch.uint8 and t.numel() == n * ub and t.is_contiguous() and t.device == dev, k
                assert t.data_ptr() % 16 == 0, f"{k}: 16-byte alignment"
        self.keep = [e["blob"] if "blob" in e else (e["w13"], e["w2"]) for e in experts]
        self.w13 = torch.tensor([e["w13"].data_ptr() for e in experts], dtype=torch.int64, device=dev)
        self.w2 = torch.tensor([e["w2"].data_ptr() for e in experts], dtype=torch.int64, device=dev)
        if self.fmt == NVFP4:
            assert dens is not None, "NVFP4 needs the layer's outer-scale denominators (w13, w2)"
            self.a13 = torch.tensor([e["a13"] for e in experts], dtype=torch.float32, device=dev)
            self.a2 = torch.tensor([e["a2"] for e in experts], dtype=torch.float32, device=dev)
            self.rcp13, self.rcp2 = rcp_den(dens[0]), rcp_den(dens[1])
        else:
            self.a13 = self.a2 = torch.empty(0, dtype=torch.float32, device=dev)
            self.rcp13 = self.rcp2 = 0.0
        self.scr = scratch if scratch is not None else m.scratch(dev)
        self.xq, self.xs, self.xa = self.scr[0], self.scr[1], self.scr[2]     # where a caller stages quantized rows
        self.minu = minu if minu is not None else MINU[self.fmt]
        self.lut = lut if lut is not None else torch.empty(0, dtype=torch.float32, device=dev)
        self.empty = torch.empty(0, dtype=torch.int32, device=dev)
        self.empty_x = torch.empty(0, H, dtype=torch.bfloat16, device=dev)

    def qviews(self, R):
        """views of the scratch rows a caller writes pre-quantized x into (packed strides): values [R, H/2 | H],
        scales [R, H/16 | H/32] row-major, amax [R] (NVFP4)"""
        qs, ss = (H // 2, H // 16) if self.fmt == NVFP4 else (H, H // 32)
        return self.xq.view(-1)[:R * qs].view(R, qs), self.xs.view(-1)[:R * ss].view(R, ss), self.xa[:R]

    def peer_layer(self, layers, layer, q, s, a, out, done):
        """this band as entry `layer` of a persistent kernel's table; q, s, a, out, done: addresses of the layer's slot
        (quantized rows, block scales in the serving GPU's layout, row amax (0 for MXFP8), the fp32 partial, the done
        word) as the band's GPU maps them"""
        self.m.peer_layer(layers, int(layer), int(q), int(s), int(a), int(out), int(done), self.nb,
                          self.fmt, self.w13, self.w2, self.a13, self.a2, self.rcp13, self.rcp2, self.lut, self.minu)

    def forward(self, x, ids, gam, out=None, rows=None, round_bf16=True, stages=31):
        """rows: optional int32 [1] device word with the live row count (<= x.shape[0]): one CUDA graph for every count.
        round_bf16: each slot's down output is rounded to bf16 before the sum, as the GB300's GEMM output is (default)."""
        if out is None:
            out = torch.empty(ids.shape[0], H, dtype=torch.float32, device=self.dev)
        self.m.forward(x if x is not None else self.empty_x, ids, gam, self.nb, self.fmt, self.w13, self.w2, self.a13,
                       self.a2, self.rcp13, self.rcp2, self.lut, self.scr, out, self.empty if rows is None else rows,
                       round_bf16, int(stages), self.minu)
        return out

    def forward_q(self, ids, gam, out=None, rows=None, round_bf16=True, stages=30):
        """the chain without prep: the rows were quantized elsewhere (route3's band role on the GB300) and staged into
        qviews()"""
        return self.forward(None, ids, gam, out=out, rows=rows, round_bf16=round_bf16, stages=stages & ~1)

    __call__ = forward
