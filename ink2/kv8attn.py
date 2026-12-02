"""INK2_KV_BITS=8, decode and draft-verify attention on the 8-bit cache: the image's split-KV attention kernel
(ops/attention.py `_rel_verify_kernel`: one CTA per split, KV head and request, tcgen05 MMAs, relative logits, sinks,
gates) with a widening loader. The TMA warp loads each block's 8-bit K and V rows into staging shared memory; a
converter partition (4 warps) widens them to bf16 with their row exponents (int8 code x 2^e, exact) into the
shared-memory tiles the MMA warp reads; the image's MMA and softmax partitions run unchanged. The result is "the image's
16-bit kernel on the dequantized keys and values", bit for bit (tools: the unit test runs both).

Shared memory: 2 staging stages (32 KiB each: K and V of 128 keys) + 2 bf16 stages (64 KiB each) + Q (16 KiB) = 208
KiB, against 3 bf16 stages + Q in the image's kernel. Global reads are half the image's per key."""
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


@gluon.jit
def _p2(k):
    """2^k as fp32 for integer k in [-126, 127], from the bits"""
    return ((k + 127) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _v8_load_block(kv_desc, k8_smem, v8_smem, raw_ready, BlockTable, req, kv_head, stride_bt, n_first, num_splits, i,
                   page_rows, head_cols, PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr,
                   STAGES8: gl.constexpr):
    """TMA-load the 8-bit K and V rows of the split's block i into staging stage i % STAGES8, a page at a time"""
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    block_table = BlockTable + req * stride_bt
    key = (n_first + i * num_splits) * BLOCK_N
    stage = i % STAGES8
    _bw.mbarrier.expect(raw_ready.index(stage), 2 * BLOCK_N * D)
    for t in gl.static_range(BLOCK_N // SUB):
        page = gl.load(block_table + (key + t * SUB) // PAGE)
        row = page * page_rows + (key + t * SUB) % PAGE
        col = kv_head * head_cols
        _bw.tma.async_load(kv_desc, [row, col], raw_ready.index(stage), k8_smem.index(stage).slice(t * SUB, SUB))
        _bw.tma.async_load(kv_desc, [row, col + D], raw_ready.index(stage), v8_smem.index(stage).slice(t * SUB, SUB))


@gluon.jit
def _v8_load(kv_desc, k8_smem, v8_smem, raw_ready, raw_empty, BlockTable, req, kv_head, stride_bt, n_first,
             num_splits, num_pre, num_iters, page_rows, head_cols, PAGE: gl.constexpr, BLOCK_N: gl.constexpr,
             D: gl.constexpr, STAGES8: gl.constexpr):
    """the TMA warp: the split's blocks after the first num_pre"""
    for i in range(num_pre, num_iters):
        _bw.mbarrier.wait(raw_empty.index(i % STAGES8), (i // STAGES8 & 1) ^ 1)
        _v8_load_block(kv_desc, k8_smem, v8_smem, raw_ready, BlockTable, req, kv_head, stride_bt, n_first,
                       num_splits, i, page_rows, head_cols, PAGE, BLOCK_N, D, STAGES8)


@gluon.jit
def _v8_widen(raw_smem, dst_smem, eptr, ROWS: gl.constexpr, D: gl.constexpr, G: gl.constexpr, L: gl.constexpr,
              L3: gl.constexpr):
    """int8 rows [ROWS, D] in staging -> bf16 rows (code x 2^e, e per D / G values) in the MMA tile; eptr: the
    exponent bytes of each row ([ROWS] pointers, G consecutive bytes each)"""
    raw = raw_smem.load(L)
    if G == 1:
        e = gl.load(eptr).to(gl.int32) - 127
        x = raw.to(gl.int8, bitcast=True).to(gl.float32) * _p2(e)[:, None]
        dst_smem.store(x.to(gl.bfloat16))
    else:
        x3 = gl.convert_layout(gl.reshape(raw, [ROWS, G, D // G]), L3)
        gi = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(2, L3)))
        e = gl.load(gl.convert_layout(eptr, gl.SliceLayout(1, gl.SliceLayout(2, L3)))[:, None] + gi[None, :])
        y = x3.to(gl.int8, bitcast=True).to(gl.float32) * _p2(e.to(gl.int32) - 127)[:, :, None]
        dst_smem.store(gl.convert_layout(gl.reshape(y.to(gl.bfloat16), [ROWS, D]), L))


@gluon.jit
def _v8_convert(k8_smem, v8_smem, k_smem, v_smem, raw_ready, raw_empty, kv_ready, kv_empty, Cache, BlockTable, req,
                kv_head, stride_bt, n_first, num_splits, num_iters, page_bytes, exp_off,
                HKV: gl.constexpr, PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr,
                STAGES8: gl.constexpr, STAGES: gl.constexpr, G: gl.constexpr):
    """the converter partition: staging (8-bit codes) -> bf16 tiles, with the rows' exponents from the page tails"""
    NW: gl.constexpr = gl.num_warps()
    HALF: gl.constexpr = BLOCK_N // 2
    L: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0])
    # the same threads and values as L, the row's D values split into G groups (G <= 8 consecutive thread columns)
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [4, G, 8 // G], [NW, 1, 1], [2, 1, 0])
    rows = gl.arange(0, HALF, gl.SliceLayout(1, L))
    block_table = BlockTable + req * stride_bt
    for i in range(num_iters):
        s8 = i % STAGES8
        s = i % STAGES
        key0 = (n_first + i * num_splits) * BLOCK_N
        _bw.mbarrier.wait(raw_ready.index(s8), i // STAGES8 & 1)
        _bw.mbarrier.wait(kv_empty.index(s), (i // STAGES & 1) ^ 1)
        for h in gl.static_range(2):
            key = key0 + h * HALF + rows
            page = gl.load(block_table + key // PAGE).to(gl.int64)
            eptr = Cache + page * page_bytes + exp_off + (key % PAGE) * (HKV * 2 * G) + kv_head * (2 * G)
            _v8_widen(k8_smem.index(s8).slice(h * HALF, HALF), k_smem.index(s).slice(h * HALF, HALF), eptr,
                      HALF, D, G, L, L3)
            _v8_widen(v8_smem.index(s8).slice(h * HALF, HALF), v_smem.index(s).slice(h * HALF, HALF), eptr + G,
                      HALF, D, G, L, L3)
        _bw.mbarrier.arrive(raw_empty.index(s8), count=1)
        _bw.fence_async_shared()
        _bw.mbarrier.arrive(kv_ready.index(s), count=1)


@gluon.jit
def _rel_verify8_kernel(
    Q, kv_desc, Cache, Rel, BlockTable, SeqLens, CuSeqlensQ, OPart, LsePart, Gate, Sink, Y,
    softmax_scale, stride_q_t, stride_rel_t, stride_bt, stride_gate, stride_sink, page_rows, head_cols, page_bytes,
    exp_off, num_splits, num_tokens,
    H: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, REL: gl.constexpr, REL_PAD: gl.constexpr,
    PAGE: gl.constexpr, IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
    FA_BLOCK: gl.constexpr, STAGES8: gl.constexpr, STAGES: gl.constexpr, FUSE_GATE: gl.constexpr,
    DRAFT: gl.constexpr, WINDOW: gl.constexpr, CONV_WARPS: gl.constexpr, CONV_REGS: gl.constexpr, EG: gl.constexpr,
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
            _v8_load_block(kv_desc, k8_smem, v8_smem, raw_ready, BlockTable, req, kv_head, stride_bt, n_first,
                           num_splits, i, page_rows, head_cols, PAGE, BLOCK_N, D, STAGES8)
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
            (_v8_load, (kv_desc, k8_smem, v8_smem, raw_ready, raw_empty, BlockTable, req, kv_head, stride_bt,
                        n_first, num_splits, num_pre, num_iters, page_rows, head_cols, PAGE, BLOCK_N, D, STAGES8)),
            (A._verify_mma, (q_smem, k_smem, v_smem, s_tmem, o_tmem, kv_ready, kv_empty, s_ready, p_ready, o_done,
                             o_final, num_iters, BLOCK_M, BLOCK_N, STAGES)),
            (_v8_convert, (k8_smem, v8_smem, k_smem, v_smem, raw_ready, raw_empty, kv_ready, kv_empty, Cache,
                           BlockTable, req, kv_head, stride_bt, n_first, num_splits, num_iters, page_bytes, exp_off,
                           HKV, PAGE, BLOCK_N, D, STAGES8, STAGES, EG)),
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
    _rel_verify8_kernel[grid](
        q, kv_desc, kv_cache, rel_logits, block_table, cache_seqlens, cu_seqlens_q, o_part, lse_part, gate, sinks, out,
        softmax_scale, q.stride(0), rel_logits.stride(0), block_table.stride(0), gate.stride(0), sinks.stride(0),
        page_bytes // row, C, page_bytes, page * row, num_splits, num_tokens,
        H=num_heads, HKV=num_kv_heads, D=head_dim, REL=extent, REL_PAD=extent + 2 * A._FA4_BLOCK_N, PAGE=page,
        IS_LOCAL=window > 0, BLOCK_M=A._VERIFY_BLOCK_M, BLOCK_N=A._FA4_BLOCK_N, FA_BLOCK=A._FA4_BLOCK_N,
        STAGES8=STAGES8, STAGES=STAGES16, FUSE_GATE=fuse_gate, DRAFT=draft, WINDOW=window,
        CONV_WARPS=CONV_WARPS, CONV_REGS=CONV_REGS, EG=kv8.G, num_warps=4, launch_pdl=True,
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
