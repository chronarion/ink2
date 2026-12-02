"""INK2_KV_BITS=8, decode and draft-verify attention on the 8-bit cache: the image's split-KV attention kernel
(ops/attention.py `_rel_verify_kernel`: one CTA per split, KV head and request, tcgen05 MMAs, relative logits, sinks,
gates) with a widening loader. The TMA warp loads each block's 8-bit K and V rows and the pages' exponent words into
staging shared memory; a converter partition (4 warps) widens the codes to bf16 (int8 code x 2^e per 32 values, exact:
one packed fixed-point unpack per two codes, see _CVT_ASM) into the shared-memory tiles the MMA warp reads; the
image's MMA and softmax partitions run unchanged. The result is "the image's 16-bit kernel on the dequantized keys and
values", bit for bit (the unit test runs both).

Shared memory: 2 staging stages (33 KiB each: K and V of 128 keys and their exponents) + 2 bf16 stages (64 KiB each)
+ Q (16 KiB), against 3 bf16 stages + Q in the image's kernel. Global reads are 0.52 of the image's per key."""
import os
import sys

import torch

from ink2 import kv8
from vllm.models.inkling2.ops import attention as A
from vllm.triton_utils import gl, gluon, triton

_bw = gl.nvidia.blackwell
_LOG = lambda m: sys.stderr.write(f"INK2_KV8 {m}\n")
STAGES8 = int(os.environ.get("INK2_KV8_STAGES8", "2"))
STAGES16 = int(os.environ.get("INK2_KV8_STAGES16", "2"))
CONV_WARPS = int(os.environ.get("INK2_KV8_CONV_WARPS", "4"))
CONV_REGS = int(os.environ.get("INK2_KV8_CONV_REGS", "128"))
PREFETCH = int(os.environ.get("INK2_KV8_PREFETCH", "6"))        # blocks of L2 prefetch ahead of the TMA (0: none)


@gluon.jit
def _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, BlockTable, req, kv_head, stride_bt, n_first,
                   num_splits, i, page_rows, head_cols, e_rows, e_row0, PAGE: gl.constexpr, BLOCK_N: gl.constexpr,
                   D: gl.constexpr, STAGES8: gl.constexpr):
    """TMA-load the 8-bit K and V rows of the split's block i into staging stage i % STAGES8, a page at a time, and
    each page's exponent words of this KV head (K row, V row: one int32 = 4 exponent bytes per key)"""
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    NP: gl.constexpr = BLOCK_N // SUB
    block_table = BlockTable + req * stride_bt
    key = (n_first + i * num_splits) * BLOCK_N
    stage = i % STAGES8
    _bw.mbarrier.expect(raw_ready.index(stage), 2 * BLOCK_N * D + NP * 2 * SUB * 4)
    for t in gl.static_range(NP):
        page = gl.load(block_table + (key + t * SUB) // PAGE)
        row = page * page_rows + (key + t * SUB) % PAGE
        col = kv_head * head_cols
        _bw.tma.async_load(kv_desc, [row, col], raw_ready.index(stage), k8_smem.index(stage).slice(t * SUB, SUB))
        _bw.tma.async_load(kv_desc, [row, col + D], raw_ready.index(stage), v8_smem.index(stage).slice(t * SUB, SUB))
        _bw.tma.async_load(e_desc, [page * e_rows + e_row0 + 2 * kv_head, 0], raw_ready.index(stage),
                           e_smem.index(stage * NP + t))


_PREFETCH_ASM = gl.constexpr("prefetch.global.L2 [$1]; mov.u32 $0, 0;")


@gluon.jit
def _v8_prefetch(Cache, BlockTable, req, stride_bt, kv_head, key0, page_bytes, PAGE: gl.constexpr,
                 BLOCK_N: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr):
    """L2 prefetch of one block's 8-bit K | V rows of this KV head (two 128-byte lines per key): with two staging
    stages the TMA alone keeps too few bytes in flight to cover the memory latency"""
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    r = gl.arange(0, 2 * BLOCK_N, L1)
    key = key0 + r // 2
    page = gl.load(BlockTable + req * stride_bt + key // PAGE).to(gl.int64)
    ptr = Cache + page * page_bytes + (key % PAGE) * (HKV * 2 * D) + kv_head * (2 * D) + (r % 2) * D
    gl.inline_asm_elementwise(_PREFETCH_ASM, "=r,l", [ptr], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _v8_load(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, raw_empty, BlockTable, req, kv_head, stride_bt,
             n_first, num_splits, num_pre, num_iters, page_rows, head_cols, e_rows, e_row0, Cache, page_bytes, seqlen_k,
             PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES8: gl.constexpr, HKV: gl.constexpr,
             PF: gl.constexpr):
    """the TMA warp: the split's blocks after the first num_pre, with an L2 prefetch PF blocks ahead"""
    for j in gl.static_range(PF):
        if j < num_iters:
            _v8_prefetch(Cache, BlockTable, req, stride_bt, kv_head, (n_first + j * num_splits) * BLOCK_N, page_bytes,
                         PAGE, BLOCK_N, HKV, D)
    for i in range(num_pre, num_iters):
        if i + PF < num_iters:
            _v8_prefetch(Cache, BlockTable, req, stride_bt, kv_head, (n_first + (i + PF) * num_splits) * BLOCK_N,
                         page_bytes, PAGE, BLOCK_N, HKV, D)
        _bw.mbarrier.wait(raw_empty.index(i % STAGES8), (i // STAGES8 & 1) ^ 1)
        _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, BlockTable, req, kv_head, stride_bt,
                       n_first, num_splits, i, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D, STAGES8)


# int8 codes x 2^e -> bf16, 8 values (one thread's run of a row) per instance, with the packed fixed-point unpack
# (cvt ... bf16x2.s2f6x2, SASS F2FP.BF16.S2_6.UNPACK_B: one instruction per two codes): the two int8 codes of a
# 16-bit register as s2.6 fixed point (code x 2^-6), each times 2^(s - 127) of its byte s of the 16-bit scale operand
# (ue8m0), to two bf16. With s = exponent byte + 6 that is code x 2^e, exactly: for every code and every scale byte
# below 255 the instruction gives the bf16 that fp32 arithmetic gives, subnormal and overflowing results included
# (checked on the GPU, all 2^16 inputs). Exponent bytes above 248 (values of 2^121 and more, which no key or value
# reaches) are not converted correctly. Operands: $0-$3 the 8 bf16 results; $4-$5 the 8 codes; $6-$13 the row's 4
# exponent bytes (one int32 per value, the same); $14-$21 the byte-permute selector that puts the group's exponent
# byte into both scale bytes (group x 0x11, the same).
_CVT_ASM = gl.constexpr("""{
.reg .b16 s, h<4>;
.reg .b32 t<3>;
prmt.b32 t2, $6, $6, $14;
add.u32 t2, t2, 0x0606;
cvt.u16.u32 s, t2;
cvt.u16.u32 h0, $4;
shr.u32 t0, $4, 16;
cvt.u16.u32 h1, t0;
cvt.u16.u32 h2, $5;
shr.u32 t1, $5, 16;
cvt.u16.u32 h3, t1;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, h0, s;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $1, h1, s;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $2, h2, s;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $3, h3, s;
}""")
_CVT_CON = gl.constexpr(",".join(["=r"] * 4 + ["r"] * 18))


@gluon.jit
def _v8_widen(raw_smem, dst_smem, ew, gsel, L: gl.constexpr):
    """int8 rows [R, D] in staging -> bf16 rows (code x 2^e per 32 values) in the MMA tile; ew: each row's 4 exponent
    bytes as one int32 ([R]), gsel: each column's group selector (group x 0x11, [D]); L gives each thread 8
    consecutive values of a row"""
    raw = raw_smem.load(L)
    e2, _ = gl.broadcast(ew[:, None], raw)
    g2, _ = gl.broadcast(gsel[None, :], raw)
    x = gl.inline_asm_elementwise(_CVT_ASM, _CVT_CON, [raw, e2, g2], dtype=gl.bfloat16, is_pure=True, pack=8)
    dst_smem.store(x)


@gluon.jit
def _v8_convert(k8_smem, v8_smem, e_smem, k_smem, v_smem, raw_ready, raw_empty, kv_ready, kv_empty, num_iters,
                PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES8: gl.constexpr,
                STAGES: gl.constexpr):
    """the converter partition: staging (8-bit codes and the pages' exponent words) -> bf16 tiles"""
    NW: gl.constexpr = gl.num_warps()
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    NP: gl.constexpr = BLOCK_N // SUB
    # 8 values of a row per thread: a warp instruction then loads and stores whole rows (2 rows x 16 threads), which
    # shared memory takes 1.7 times faster than the half rows of 16 values per thread (4 rows x 8 threads)
    L: gl.constexpr = gl.BlockedLayout([1, 8], [256 // D, D // 8], [NW, 1], [1, 0])
    gsel = (gl.arange(0, D, gl.SliceLayout(0, L)) // (D // 4)) * 0x11
    # the exponent staging as rows of SUB words (K row, V row per stage and page), indexable down to one row
    e_rows = e_smem._reinterpret(gl.int32, [STAGES8 * NP * 2, SUB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
    for i in range(num_iters):
        s8 = i % STAGES8
        s = i % STAGES
        _bw.mbarrier.wait(raw_ready.index(s8), i // STAGES8 & 1)
        _bw.mbarrier.wait(kv_empty.index(s), (i // STAGES & 1) ^ 1)
        for t in gl.static_range(NP):
            ek = e_rows.index((s8 * NP + t) * 2).load(gl.SliceLayout(1, L))
            ev = e_rows.index((s8 * NP + t) * 2 + 1).load(gl.SliceLayout(1, L))
            _v8_widen(k8_smem.index(s8).slice(t * SUB, SUB), k_smem.index(s).slice(t * SUB, SUB), ek, gsel, L)
            _v8_widen(v8_smem.index(s8).slice(t * SUB, SUB), v_smem.index(s).slice(t * SUB, SUB), ev, gsel, L)
        _bw.mbarrier.arrive(raw_empty.index(s8), count=1)
        _bw.fence_async_shared()
        _bw.mbarrier.arrive(kv_ready.index(s), count=1)


@gluon.jit
def _rel_verify8_kernel(
    Q, kv_desc, e_desc, Cache, Rel, BlockTable, SeqLens, CuSeqlensQ, OPart, LsePart, Gate, Sink, Y,
    softmax_scale, stride_q_t, stride_rel_t, stride_bt, stride_gate, stride_sink, page_rows, head_cols, e_rows,
    e_row0, page_bytes, num_splits, num_tokens,
    H: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, REL: gl.constexpr, REL_PAD: gl.constexpr,
    PAGE: gl.constexpr, IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
    FA_BLOCK: gl.constexpr, STAGES8: gl.constexpr, STAGES: gl.constexpr, FUSE_GATE: gl.constexpr,
    DRAFT: gl.constexpr, WINDOW: gl.constexpr, CONV_WARPS: gl.constexpr, CONV_REGS: gl.constexpr, PF: gl.constexpr,
):
    """one split of one request and KV head over the 8-bit cache (see the module docstring); the per-split setup is
    the image's `_rel_verify_kernel`'s, the MMA and softmax partitions are the image's"""
    G: gl.constexpr = H // HKV
    split = gl.program_id(0)
    kv_head = gl.program_id(1)
    req = gl.program_id(2)
    q_start = gl.load(CuSeqlensQ + req)
    q_len = gl.load(CuSeqlensQ + req + 1) - q_start
    seqlen_k = gl.load(SeqLens + req)
    past = seqlen_k - q_len
    if DRAFT:
        pos0 = seqlen_k - 1
        n_bias = 0
    else:
        pos0 = past
        n_bias = gl.maximum(past - (REL - 1), 0) // BLOCK_N
    n_first = split
    fa_mask_left = 0
    if IS_LOCAL:
        n_first += gl.maximum(pos0 - (WINDOW - 1), 0) // BLOCK_N
        fa_mask_left = gl.cdiv(pos0 + FA_BLOCK - (WINDOW - 1), FA_BLOCK)
    fa_mask_right = pos0 // FA_BLOCK
    rel_base = gl.cdiv(seqlen_k, FA_BLOCK) * FA_BLOCK - REL_PAD
    num_iters = gl.maximum(gl.cdiv(gl.cdiv(seqlen_k, BLOCK_N) - n_first, num_splits), 0)

    smem_layout: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16)
    q_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, q_layout))
    offs_d = gl.arange(0, D, gl.SliceLayout(0, q_layout))
    tok = rows // G
    row_valid = (rows < BLOCK_M // G * G) & (tok < q_len)
    token = (q_start + tok).to(gl.int64)
    q_ptrs = Q + token[:, None] * stride_q_t + (kv_head * G + rows % G)[:, None] * D

    s_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, BLOCK_N), col_stride=1)
    o_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, D), col_stride=1)
    bf_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, D], gl.bfloat16)
    k8_smem = gl.allocate_shared_memory(gl.uint8, [STAGES8, BLOCK_N, D], kv_desc.layout)
    v8_smem = gl.allocate_shared_memory(gl.uint8, [STAGES8, BLOCK_N, D], kv_desc.layout)
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    e_smem = gl.allocate_shared_memory(gl.int32, [STAGES8 * (BLOCK_N // SUB), 2, SUB], e_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_N, D], bf_layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_N, D], bf_layout)
    s_tmem = _bw.allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], s_layout)
    o_tmem = _bw.allocate_tensor_memory(gl.float32, [BLOCK_M, D], o_layout)
    bar_layout: gl.constexpr = _bw.mbarrier.MBarrierLayout()
    raw_ready = gl.allocate_shared_memory(gl.int64, [STAGES8, 1], bar_layout)
    raw_empty = gl.allocate_shared_memory(gl.int64, [STAGES8, 1], bar_layout)
    kv_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], bar_layout)
    kv_empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], bar_layout)
    s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    p_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    o_done = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    o_final = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    for k in gl.static_range(STAGES8):
        _bw.mbarrier.init(raw_ready.index(k), count=1)
        _bw.mbarrier.init(raw_empty.index(k), count=1)
    for k in gl.static_range(STAGES):
        _bw.mbarrier.init(kv_ready.index(k), count=1)
        _bw.mbarrier.init(kv_empty.index(k), count=1)
    for k in gl.static_range(2):
        _bw.mbarrier.init(s_ready.index(k), count=1)
        _bw.mbarrier.init(p_ready.index(k), count=1)
    _bw.mbarrier.init(o_done, count=1)
    _bw.mbarrier.init(o_final, count=1)
    _bw.fence_async_shared()
    gl.barrier()
    # cached key blocks (before the new tokens) load while the producer of Q and the new keys (PDL) finishes
    num_old = gl.maximum(gl.cdiv(past // BLOCK_N - n_first, num_splits), 0)
    num_pre = gl.minimum(gl.minimum(num_old, num_iters), STAGES8)
    for i in gl.static_range(STAGES8):
        if i < num_pre:
            _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, BlockTable, req, kv_head,
                           stride_bt, n_first, num_splits, i, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D,
                           STAGES8)
    gl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    q = gl.load(q_ptrs + offs_d[None, :], mask=row_valid[:, None], other=0.0)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, D], smem_layout, q)
    _bw.fence_async_shared()

    gl.warp_specialize(
        [
            (A._verify_softmax, (s_tmem, o_tmem, s_ready, p_ready, o_done, o_final, Rel, OPart, LsePart, Gate, Sink,
                                 Y, stride_gate, stride_sink, q_start, q_len, seqlen_k, pos0, kv_head, split,
                                 num_splits, num_tokens, n_first, n_bias, num_iters, fa_mask_left, fa_mask_right,
                                 softmax_scale, stride_rel_t, rel_base, H, G, D, REL, REL_PAD, IS_LOCAL, BLOCK_M,
                                 BLOCK_N, FA_BLOCK, FUSE_GATE, DRAFT, WINDOW)),
            (_v8_load, (kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, raw_empty, BlockTable, req, kv_head,
                        stride_bt, n_first, num_splits, num_pre, num_iters, page_rows, head_cols, e_rows, e_row0,
                        Cache, page_bytes, seqlen_k, PAGE, BLOCK_N, D, STAGES8, HKV, PF)),
            (A._verify_mma, (q_smem, k_smem, v_smem, s_tmem, o_tmem, kv_ready, kv_empty, s_ready, p_ready, o_done,
                             o_final, num_iters, BLOCK_M, BLOCK_N, STAGES)),
            (_v8_convert, (k8_smem, v8_smem, e_smem, k_smem, v_smem, raw_ready, raw_empty, kv_ready, kv_empty,
                           num_iters, PAGE, BLOCK_N, D, STAGES8, STAGES)),
        ],
        [1, 1, CONV_WARPS],
        [24, 24, CONV_REGS],
    )


def decode_attention8(q, key_cache, value_cache, out, rel_gate_sinks, block_table, cache_seqlens, cu_seqlens_q,
                      max_query_len, num_actual_tokens, softmax_scale, window, num_splits):
    """the image's `_decode_attention` (same arguments) over an 8-bit layer cache: key_cache / value_cache the uint8
    [B, N, H, D] views of the layer's pages (int8 codes [N][H][K | V], then the exponent tail [N][H][K, V][G]);
    writes out (and the split partials and their combine)"""
    num_tokens, num_heads, head_dim = q.shape
    num_blocks, page, num_kv_heads, D = key_cache.shape
    C = 2 * D
    assert head_dim == D and value_cache.data_ptr() == key_cache.data_ptr() + D
    assert key_cache.stride(2) == C and key_cache.stride(1) == num_kv_heads * C and key_cache.stride(3) == 1
    kv_cache = torch.as_strided(key_cache, (num_blocks, num_kv_heads, page, C),
                                (key_cache.stride(0), C, num_kv_heads * C, 1))
    group = num_heads // num_kv_heads
    draft = rel_gate_sinks is None
    if draft:
        rel_logits = gate = sinks = out
        extent = 0
    else:
        rel_logits, gate, sinks = rel_gate_sinks
        extent = rel_logits.shape[2] - 2 * A._FA4_BLOCK_N
    assert max_query_len <= A._VERIFY_BLOCK_M // group
    assert q.stride(1) == head_dim and q.stride(2) == 1
    assert out.is_contiguous()
    grid = (num_splits, num_kv_heads, cache_seqlens.shape[0])
    fuse_gate = num_splits == 1
    o_part = q.new_empty((0 if fuse_gate else num_splits, *q.shape), dtype=torch.float32)
    lse_part = q.new_empty((0 if fuse_gate else num_splits, num_tokens, num_heads), dtype=torch.float32)
    page_bytes = kv_cache.stride(0)
    row = num_kv_heads * C                                     # one token's code bytes
    assert page_bytes % row == 0
    kv_rows = torch.as_strided(kv_cache, (num_blocks * page_bytes // row, row), (row, 1))
    block = [min(page, A._FA4_BLOCK_N), head_dim]
    kv_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(
        kv_rows, block, gl.NVMMASharedLayout.get_default_for(block, gl.uint8))
    # the exponent tail [H][K, V][N][4] as rows of N int32 words: (page, head) -> rows e_row0 + 2 head (K), + 1 (V)
    assert kv8.G == 4 and page_bytes % (4 * page) == 0 and (page * row) % (4 * page) == 0
    e_rows, e_row0 = page_bytes // (4 * page), page * row // (4 * page)
    words = torch.as_strided(kv_cache, (num_blocks * page_bytes,), (1,)).view(torch.int32)
    e_tab = words.view(num_blocks * e_rows, page)
    eblock = [2, min(page, A._FA4_BLOCK_N)]
    e_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(
        e_tab, eblock, gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))
    _rel_verify8_kernel[grid](
        q, kv_desc, e_desc, kv_cache, rel_logits, block_table, cache_seqlens, cu_seqlens_q, o_part, lse_part, gate,
        sinks, out, softmax_scale, q.stride(0), rel_logits.stride(0), block_table.stride(0), gate.stride(0),
        sinks.stride(0), page_bytes // row, C, e_rows, e_row0, page_bytes, num_splits, num_tokens,
        H=num_heads, HKV=num_kv_heads, D=head_dim, REL=extent, REL_PAD=extent + 2 * A._FA4_BLOCK_N, PAGE=page,
        IS_LOCAL=window > 0, BLOCK_M=A._VERIFY_BLOCK_M, BLOCK_N=A._FA4_BLOCK_N, FA_BLOCK=A._FA4_BLOCK_N,
        STAGES8=STAGES8, STAGES=STAGES16, FUSE_GATE=fuse_gate, DRAFT=draft, WINDOW=window,
        CONV_WARPS=CONV_WARPS, CONV_REGS=CONV_REGS, PF=PREFETCH, num_warps=4, launch_pdl=True,
    )
    if fuse_gate:
        out[num_actual_tokens:].zero_()
        return
    if num_tokens * num_heads >= 512:
        block_d, nw = head_dim, 2 if num_splits > 32 else 1
    else:
        block_d, nw = 32, 4
    A._rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part, lse_part, gate, sinks, out, num_tokens, num_actual_tokens, gate.stride(0), sinks.stride(0),
        H=num_heads, D=head_dim, NUM_SPLITS=num_splits, BLOCK_S=triton.next_power_of_2(num_splits), BLOCK_D=block_d,
        GATED=not draft, num_warps=nw, launch_pdl=True,
    )
