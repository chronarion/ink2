"""INK2_KV_BITS=8, decode and draft-verify attention on the 8-bit cache: the image's split-KV attention kernel
(ops/attention.py `_rel_verify_kernel`: one CTA per split, KV head and request, tcgen05 MMAs, relative logits, sinks,
gates) with a widening loader. The result is "the image's 16-bit kernel on the dequantized keys and values", bit for
bit (the unit test runs both): the MMAs are the image's, on the same operands and in the same order, and the softmax
partition is the image's own function.

Pipeline of a CTA (one split of one request and KV head; a block is 128 keys):
  - the TMA warp loads a block's 8-bit K rows, V rows and the pages' exponent words into staging shared memory (the
    keys with the exponents and the values arrive on their own barriers);
  - two converter partitions, one for the keys (4 warps: the first S = Q K^T of a CTA waits for them) and one for
    the values (2 warps), widen the codes to bf16 (int8 code x 2^e per 32 values, exact: one packed fixed-point
    unpack per two codes, see _CVT_ASM) into the tiles the MMA warp reads, 8 values per thread so that a warp
    instruction stores whole rows;
  - keys and values have their own tile stages: a key tile is free again when its S = Q K^T is done, a value tile
    when its O += P V is done, a staging stage when both converters have read it. No partition waits for another
    one's work on a later block;
  - the loader and the converters start before the PDL wait and work on the cached blocks while the producer of Q
    and of the step's keys finishes; the softmax warps load Q after the wait, the MMA warp waits for it.

What bounds the kernel at long context is shared memory: stores pass at 64 to 110 bytes per cycle for the whole SM,
whatever the number of warps (64 with two 128-bit stores per thread, 110 with whole rows per warp instruction), and
a block is 33 KiB of codes from the TMA plus 64 KiB of bf16 from the converters (the image's kernel: 64 KiB from the
TMA, far below its memory bound). Hence the store layout, the two converters (shared memory is never idle), the
first key tile of a CTA loaded ahead of everything else, and no L2 prefetch (nothing shared memory could use).

Shared memory: 2 staging stages (33 KiB each: K and V codes of 128 keys and their exponents) + 2 key and 2 value
tiles (32 KiB each) + Q (16 KiB), against 3 stages of bf16 K and V + Q in the image's kernel. Global reads are 0.52
of the image's per key.

The assembler: the unpack instruction needs PTX ISA 9.1 (ptxas 13.1). Triton's own ptxas knows it, but a serving
process assembles with the CUDA toolkit's (FlashInfer points Triton at the `ptxas` on PATH), which may be older. This
kernel is then assembled by Triton's own, and this kernel only (see _assembler); where neither knows the
instruction, or with INK2_KV8_UNPACK=0, the converters use the fp32 sequence (_CVT32_ASM: the same values from a
byte permute and an FMA per code, with 4 warps for the values too; long contexts then gain 1.1 to 1.2 times over the
image's kernel instead of 1.3 to 1.5)."""
import contextlib
import functools
import os
import sys

import torch

from ink2 import kv8
from vllm.models.inkling2.ops import attention as A
from vllm.triton_utils import gl, gluon, triton

_bw = gl.nvidia.blackwell
_LOG = lambda m: sys.stderr.write(f"INK2_KV8 {m}\n")
STAGES8 = int(os.environ.get("INK2_KV8_STAGES8", "2"))          # staging stages (8-bit K, V and exponents of a block)
STAGES_K = int(os.environ.get("INK2_KV8_STAGES_K", "2"))        # bf16 key tiles
STAGES_V = int(os.environ.get("INK2_KV8_STAGES_V", "2"))        # bf16 value tiles
WARPS_K = int(os.environ.get("INK2_KV8_WARPS_K", "4"))          # warps of the key converter
WARPS_V = int(os.environ.get("INK2_KV8_WARPS_V", "0"))          # of the value converter (0: 2, fp32 sequence: 4)
CONV_REGS = int(os.environ.get("INK2_KV8_CONV_REGS", "96"))     # registers per thread of the converters
UNPACK = os.environ.get("INK2_KV8_UNPACK", "1") != "0"          # 0: the fp32 conversion sequence in any case


@gluon.jit
def _v8_page(BlockTable, req, stride_bt, n_first, num_splits, i, T: gl.constexpr, PAGE: gl.constexpr,
             BLOCK_N: gl.constexpr):
    """the cache page of part T (0, 1) of the split's block i (a block on one page: that page)"""
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    TT: gl.constexpr = min(T, BLOCK_N // SUB - 1)
    return gl.load(BlockTable + req * stride_bt + ((n_first + i * num_splits) * BLOCK_N + TT * SUB) // PAGE)


@gluon.jit
def _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, page0, page1, kv_head, n_first, num_splits,
                   i, page_rows, head_cols, e_rows, e_row0, PAGE: gl.constexpr, BLOCK_N: gl.constexpr,
                   D: gl.constexpr, STAGES8: gl.constexpr, PART: gl.constexpr):
    """TMA-load the 8-bit rows of the split's block i (on the cache pages page0, page1) into staging stage
    i % STAGES8, a page at a time: the keys and each page's exponent words of this KV head (K row, V row: one
    int32 = 4 exponent bytes per key; PART 0), the values (PART 1) or both (PART 2). The keys and the values arrive
    on their own barriers (2 stage, 2 stage + 1): the key converter starts on a block's keys while its values are
    still on the way"""
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    NP: gl.constexpr = BLOCK_N // SUB
    gl.static_assert(NP <= 2)
    key = (n_first + i * num_splits) * BLOCK_N
    stage = i % STAGES8
    if PART != 1:
        _bw.mbarrier.expect(raw_ready.index(2 * stage), BLOCK_N * D + NP * 2 * SUB * 4)
    if PART != 0:
        _bw.mbarrier.expect(raw_ready.index(2 * stage + 1), BLOCK_N * D)
    for t in gl.static_range(NP):
        if t == 0:
            page = page0
        else:
            page = page1
        row = page * page_rows + (key + t * SUB) % PAGE
        col = kv_head * head_cols
        if PART != 1:
            _bw.tma.async_load(kv_desc, [row, col], raw_ready.index(2 * stage),
                               k8_smem.index(stage).slice(t * SUB, SUB))
            _bw.tma.async_load(e_desc, [page * e_rows + e_row0 + 2 * kv_head, 0], raw_ready.index(2 * stage),
                               e_smem.index(stage * NP + t))
        if PART != 0:
            _bw.tma.async_load(kv_desc, [row, col + D], raw_ready.index(2 * stage + 1),
                               v8_smem.index(stage).slice(t * SUB, SUB))


@gluon.jit
def _v8_load(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, raw_empty, BlockTable, req, kv_head, stride_bt,
             n_first, num_splits, num_pre, num_iters, page_rows, head_cols, e_rows, e_row0, PAGE: gl.constexpr,
             BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES8: gl.constexpr):
    """the TMA warp. The kernel's start loaded the keys of the first cached block (the first S = Q K^T waits for
    nothing else, and nothing else competes for shared memory while they are converted); here follow its values
    and the other cached blocks, then (after the PDL wait: they may hold the step's new keys) the split's other
    blocks as the staging stages come free (a block's page ids are read before the wait for its stage)"""
    if num_pre > 0:
        _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready,
                       _v8_page(BlockTable, req, stride_bt, n_first, num_splits, 0, 0, PAGE, BLOCK_N),
                       _v8_page(BlockTable, req, stride_bt, n_first, num_splits, 0, 1, PAGE, BLOCK_N), kv_head,
                       n_first, num_splits, 0, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D, STAGES8, 1)
    for i in gl.static_range(1, STAGES8):
        if i < num_pre:
            _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready,
                           _v8_page(BlockTable, req, stride_bt, n_first, num_splits, i, 0, PAGE, BLOCK_N),
                           _v8_page(BlockTable, req, stride_bt, n_first, num_splits, i, 1, PAGE, BLOCK_N), kv_head,
                           n_first, num_splits, i, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D, STAGES8, 2)
    gl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    for i in range(num_pre, num_iters):
        page0 = _v8_page(BlockTable, req, stride_bt, n_first, num_splits, i, 0, PAGE, BLOCK_N)
        page1 = _v8_page(BlockTable, req, stride_bt, n_first, num_splits, i, 1, PAGE, BLOCK_N)
        _bw.mbarrier.wait(raw_empty.index(i % STAGES8), (i // STAGES8 & 1) ^ 1)
        _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, page0, page1, kv_head, n_first,
                       num_splits, i, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D, STAGES8, 2)


# int8 codes x 2^e -> bf16, 8 values (one thread's run of a row) per instance, with the packed fixed-point unpack
# (cvt ... bf16x2.s2f6x2, SASS F2FP.BF16.S2_6.UNPACK_B: one instruction per two codes): the two int8 codes of a
# 16-bit register as s2.6 fixed point (code x 2^-6), each times 2^(s - 127) of its byte s of the 16-bit scale operand
# (ue8m0), to two bf16. With s = exponent byte + 6 that is code x 2^e, exactly: for every code and every scale byte
# below 255 the instruction gives the bf16 that fp32 arithmetic gives, subnormal and overflowing results included
# (checked on the GPU, all 2^16 inputs). Exponent bytes above 248 (a group whose largest value is above 127 x 2^121,
# the last 0.4% below the largest bf16: no key or value comes near) are not converted correctly. The instruction is
# PTX ISA 9.1 (ptxas 13.1, sm_100a and later `a` targets); tools/test_kv8_cvt.py checks both sequences.
# Operands: $0-$3 the 8 bf16 results; $4-$5 the 8 codes; $6-$13 the row's 4 exponent bytes (one int32 per value, the
# same); $14-$21 the byte-permute selector that puts the group's exponent byte into both scale bytes (group x 0x11,
# the same).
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
# The same conversion for assemblers without the unpack (same operands): the codes' bytes (offset by 128) under 2^23
# give 2^23 + code + 128 as fp32 (byte permutes), one FMA with the exponent's power of two subtracts
# (2^23 + 128) x 2^e exactly, and the pairs round to bf16 exactly (at most 8 significant bits). Exact for exponent
# bytes 1 to 231 (values below 2^111).
_CVT32_ASM = gl.constexpr(
    "{\n.reg .b32 e, t<2>, b<8>;\n.reg .f32 s, c, f<8>;\n"
    "prmt.b32 e, $6, $6, $14;\nand.b32 e, e, 255;\nshl.b32 e, e, 23;\nmov.b32 s, e;\nmul.rn.f32 c, s, 0fCB000080;\n"
    "xor.b32 t0, $4, 0x80808080;\nxor.b32 t1, $5, 0x80808080;\n"
    + "".join(f"prmt.b32 b{i}, t{i // 4}, 0x4B000000, 0x765{i % 4};\nmov.b32 f{i}, b{i};\n"
              f"fma.rn.f32 f{i}, f{i}, s, c;\n" for i in range(8))
    + "".join(f"cvt.rn.bf16x2.f32 ${i}, f{2 * i + 1}, f{2 * i};\n" for i in range(4)) + "}")


@gluon.jit
def _v8_widen(raw_smem, dst_smem, ew, gsel, L: gl.constexpr, UNPACK: gl.constexpr):
    """int8 rows [R, D] in staging -> bf16 rows (code x 2^e per 32 values) in the MMA tile; ew: each row's 4 exponent
    bytes as one int32 ([R]), gsel: each column's group selector (group x 0x11, [D]); L gives each thread 8
    consecutive values of a row"""
    raw = raw_smem.load(L)
    e2, _ = gl.broadcast(ew[:, None], raw)
    g2, _ = gl.broadcast(gsel[None, :], raw)
    if UNPACK:
        x = gl.inline_asm_elementwise(_CVT_ASM, _CVT_CON, [raw, e2, g2], dtype=gl.bfloat16, is_pure=True, pack=8)
    else:
        x = gl.inline_asm_elementwise(_CVT32_ASM, _CVT_CON, [raw, e2, g2], dtype=gl.bfloat16, is_pure=True, pack=8)
    dst_smem.store(x)


@gluon.jit
def _v8_convert(x8_smem, e_smem, x_smem, raw_ready, raw_empty, x_ready, x_empty, num_iters, PAGE: gl.constexpr,
                BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES8: gl.constexpr, SX: gl.constexpr, WHICH: gl.constexpr,
                UNPACK: gl.constexpr):
    """a converter partition: the keys (WHICH 0) or the values (WHICH 1) of every block, staging (8-bit codes and
    the pages' exponent words) -> bf16 tile; the staging stage is free again when both partitions have read it"""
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
        _bw.mbarrier.wait(raw_ready.index(2 * s8), i // STAGES8 & 1)        # the keys and the exponent words
        if WHICH == 1:
            _bw.mbarrier.wait(raw_ready.index(2 * s8 + 1), i // STAGES8 & 1)
        _bw.mbarrier.wait(x_empty.index(i % SX), (i // SX & 1) ^ 1)
        for t in gl.static_range(NP):
            ew = e_rows.index((s8 * NP + t) * 2 + WHICH).load(gl.SliceLayout(1, L))
            _v8_widen(x8_smem.index(s8).slice(t * SUB, SUB), x_smem.index(i % SX).slice(t * SUB, SUB), ew, gsel, L,
                      UNPACK)
        _bw.fence_async_shared()
        _bw.mbarrier.arrive(x_ready.index(i % SX), count=1)
        _bw.mbarrier.arrive(raw_empty.index(s8), count=1)


@gluon.jit
def _v8_mma(q_smem, k_smem, v_smem, s_tmem, o_tmem, k_ready, k_empty, v_ready, v_empty, s_ready, p_ready, o_done,
            o_final, q_ready, num_iters, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, SK: gl.constexpr,
            SV: gl.constexpr):
    """the image's `_verify_mma` (S = Q K^T for block i, then O += P V for block i - 1: the same MMAs in the same
    order) with separate key and value stages: a key tile is free again when its S is done, a value tile when its
    P V is done"""
    _bw.mbarrier.wait(q_ready, 0)
    for i in range(num_iters + 1):
        if i < num_iters:
            _bw.mbarrier.wait(k_ready.index(i % SK), i // SK & 1)
            _bw.tcgen05_mma(q_smem, k_smem.index(i % SK).permute((1, 0)), s_tmem.index(i % 2), use_acc=False,
                            mbarriers=[s_ready.index(i % 2), k_empty.index(i % SK)])
        if i > 0:
            j = i - 1
            _bw.mbarrier.wait(p_ready.index(j % 2), j // 2 & 1)
            _bw.mbarrier.wait(v_ready.index(j % SV), j // SV & 1)
            _bw.tcgen05_mma(A._verify_p(s_tmem, j % 2, BLOCK_M, BLOCK_N), v_smem.index(j % SV), o_tmem, use_acc=j > 0,
                            mbarriers=[v_empty.index(j % SV), o_done])
    _bw.tcgen05_commit(o_final)


@gluon.jit
def _v8_softmax(Q, q_smem, q_ready, stride_q_t, s_tmem, o_tmem, s_ready, p_ready, o_done, o_final, Rel, OPart,
                LsePart, Gate, Sink, Y, stride_gate, stride_sink, q_start, q_len, seqlen_k, pos0, kv_head, split,
                num_splits, num_tokens, n_first, n_bias, num_iters, fa_mask_left, fa_mask_right, softmax_scale,
                stride_rel_t, rel_base, H: gl.constexpr, G: gl.constexpr, D: gl.constexpr, REL: gl.constexpr,
                REL_PAD: gl.constexpr, IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
                FA_BLOCK: gl.constexpr, FUSE_GATE: gl.constexpr, DRAFT: gl.constexpr, WINDOW: gl.constexpr):
    """the default partition: after the PDL wait (the producer of Q and of the step's keys is done), Q of this
    request and KV head (rows of tokens x GQA group, zero beyond the queries) into its tile, as the image's kernel
    loads it before it starts its partitions; then the image's softmax"""
    gl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    q_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, q_layout))
    offs_d = gl.arange(0, D, gl.SliceLayout(0, q_layout))
    tok = rows // G
    row_valid = (rows < BLOCK_M // G * G) & (tok < q_len)
    token = (q_start + tok).to(gl.int64)
    q_ptrs = Q + token[:, None] * stride_q_t + (kv_head * G + rows % G)[:, None] * D
    q_smem.store(gl.load(q_ptrs + offs_d[None, :], mask=row_valid[:, None], other=0.0))
    _bw.fence_async_shared()
    _bw.mbarrier.arrive(q_ready, count=1)
    A._verify_softmax(s_tmem, o_tmem, s_ready, p_ready, o_done, o_final, Rel, OPart, LsePart, Gate, Sink, Y,
                      stride_gate, stride_sink, q_start, q_len, seqlen_k, pos0, kv_head, split, num_splits,
                      num_tokens, n_first, n_bias, num_iters, fa_mask_left, fa_mask_right, softmax_scale,
                      stride_rel_t, rel_base, H, G, D, REL, REL_PAD, IS_LOCAL, BLOCK_M, BLOCK_N, FA_BLOCK, FUSE_GATE,
                      DRAFT, WINDOW)


@gluon.jit
def _rel_verify8_kernel(
    Q, kv_desc, e_desc, Rel, BlockTable, SeqLens, CuSeqlensQ, OPart, LsePart, Gate, Sink, Y,
    softmax_scale, stride_q_t, stride_rel_t, stride_bt, stride_gate, stride_sink, page_rows, head_cols, e_rows,
    e_row0, num_splits, num_tokens,
    H: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, REL: gl.constexpr, REL_PAD: gl.constexpr,
    PAGE: gl.constexpr, IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
    FA_BLOCK: gl.constexpr, STAGES8: gl.constexpr, SK: gl.constexpr, SV: gl.constexpr, FUSE_GATE: gl.constexpr,
    DRAFT: gl.constexpr, WINDOW: gl.constexpr, WARPS_K: gl.constexpr, WARPS_V: gl.constexpr,
    CONV_REGS: gl.constexpr, UNPACK: gl.constexpr,
):
    """one split of one request and KV head over the 8-bit cache (see the module docstring); the per-split setup is
    the image's `_rel_verify_kernel`'s"""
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
    s_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, BLOCK_N), col_stride=1)
    o_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, D), col_stride=1)
    bf_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, D], gl.bfloat16)
    k8_smem = gl.allocate_shared_memory(gl.uint8, [STAGES8, BLOCK_N, D], kv_desc.layout)
    v8_smem = gl.allocate_shared_memory(gl.uint8, [STAGES8, BLOCK_N, D], kv_desc.layout)
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    e_smem = gl.allocate_shared_memory(gl.int32, [STAGES8 * (BLOCK_N // SUB), 2, SUB], e_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [SK, BLOCK_N, D], bf_layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [SV, BLOCK_N, D], bf_layout)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, D], smem_layout)
    s_tmem = _bw.allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], s_layout)
    o_tmem = _bw.allocate_tensor_memory(gl.float32, [BLOCK_M, D], o_layout)
    bar_layout: gl.constexpr = _bw.mbarrier.MBarrierLayout()
    raw_ready = gl.allocate_shared_memory(gl.int64, [2 * STAGES8, 1], bar_layout)
    raw_empty = gl.allocate_shared_memory(gl.int64, [STAGES8, 1], bar_layout)
    k_ready = gl.allocate_shared_memory(gl.int64, [SK, 1], bar_layout)
    k_empty = gl.allocate_shared_memory(gl.int64, [SK, 1], bar_layout)
    v_ready = gl.allocate_shared_memory(gl.int64, [SV, 1], bar_layout)
    v_empty = gl.allocate_shared_memory(gl.int64, [SV, 1], bar_layout)
    s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    p_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    o_done = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    o_final = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    q_ready = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    for k in gl.static_range(STAGES8):
        _bw.mbarrier.init(raw_ready.index(2 * k), count=1)
        _bw.mbarrier.init(raw_ready.index(2 * k + 1), count=1)
        _bw.mbarrier.init(raw_empty.index(k), count=2)                      # one arrival per converter partition
    for k in gl.static_range(SK):
        _bw.mbarrier.init(k_ready.index(k), count=1)
        _bw.mbarrier.init(k_empty.index(k), count=1)
    for k in gl.static_range(SV):
        _bw.mbarrier.init(v_ready.index(k), count=1)
        _bw.mbarrier.init(v_empty.index(k), count=1)
    for k in gl.static_range(2):
        _bw.mbarrier.init(s_ready.index(k), count=1)
        _bw.mbarrier.init(p_ready.index(k), count=1)
    _bw.mbarrier.init(o_done, count=1)
    _bw.mbarrier.init(o_final, count=1)
    _bw.mbarrier.init(q_ready, count=1)
    _bw.fence_async_shared()
    gl.barrier()
    # Cached key blocks (before the new tokens) are loaded and converted while the producer of Q and of the new keys
    # (PDL) finishes: the keys of the first one from here, the rest by the TMA warp, and the partitions start now.
    num_old = gl.maximum(gl.cdiv(past // BLOCK_N - n_first, num_splits), 0)
    num_pre = gl.minimum(gl.minimum(num_old, num_iters), STAGES8)
    if num_pre > 0:
        _v8_load_block(kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready,
                       _v8_page(BlockTable, req, stride_bt, n_first, num_splits, 0, 0, PAGE, BLOCK_N),
                       _v8_page(BlockTable, req, stride_bt, n_first, num_splits, 0, 1, PAGE, BLOCK_N), kv_head,
                       n_first, num_splits, 0, page_rows, head_cols, e_rows, e_row0, PAGE, BLOCK_N, D, STAGES8, 0)

    gl.warp_specialize(
        [
            (_v8_softmax, (Q, q_smem, q_ready, stride_q_t, s_tmem, o_tmem, s_ready, p_ready, o_done, o_final, Rel,
                           OPart, LsePart, Gate, Sink, Y, stride_gate, stride_sink, q_start, q_len, seqlen_k, pos0,
                           kv_head, split, num_splits, num_tokens, n_first, n_bias, num_iters, fa_mask_left,
                           fa_mask_right, softmax_scale, stride_rel_t, rel_base, H, G, D, REL, REL_PAD, IS_LOCAL,
                           BLOCK_M, BLOCK_N, FA_BLOCK, FUSE_GATE, DRAFT, WINDOW)),
            (_v8_load, (kv_desc, e_desc, k8_smem, v8_smem, e_smem, raw_ready, raw_empty, BlockTable, req, kv_head,
                        stride_bt, n_first, num_splits, num_pre, num_iters, page_rows, head_cols, e_rows, e_row0,
                        PAGE, BLOCK_N, D, STAGES8)),
            (_v8_mma, (q_smem, k_smem, v_smem, s_tmem, o_tmem, k_ready, k_empty, v_ready, v_empty, s_ready, p_ready,
                       o_done, o_final, q_ready, num_iters, BLOCK_M, BLOCK_N, SK, SV)),
            (_v8_convert, (k8_smem, e_smem, k_smem, raw_ready, raw_empty, k_ready, k_empty, num_iters, PAGE, BLOCK_N,
                           D, STAGES8, SK, 0, UNPACK)),
            (_v8_convert, (v8_smem, e_smem, v_smem, raw_ready, raw_empty, v_ready, v_empty, num_iters, PAGE, BLOCK_N,
                           D, STAGES8, SV, 1, UNPACK)),
        ],
        [1, 1, WARPS_K, WARPS_V],
        [24, 24, CONV_REGS, CONV_REGS],
    )


_UNPACK_PTXAS = (13, 1)        # the first ptxas release with PTX ISA 9.1
_OWN_PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
_ASSEMBLER = {}                # device -> _assembler(its architecture)


@contextlib.contextmanager
def _ptxas(path):
    """inside, Triton assembles Blackwell kernels with `path` (None: no change): set in Triton's knob object, not in
    the environment. Only a compilation reads it, so wrapping every launch costs a dictionary write"""
    if path is None:
        yield
        return
    d = triton.knobs.nvidia.__dict__
    old = d.get("ptxas_blackwell", d)
    d["ptxas_blackwell"] = path
    try:
        yield
    finally:
        if old is d:
            del d["ptxas_blackwell"]
        else:
            d["ptxas_blackwell"] = old


@functools.cache
def _assembler(arch):
    """-> (the converters use the packed unpack, the ptxas this kernel is assembled with) for a GPU architecture
    (103 = sm_103a): the process's assembler if it knows the instruction, else Triton's own; (False, None), the fp32
    sequence with the process's assembler, if neither does"""
    if not UNPACK:
        return False, None
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version
    get_ptxas_version(arch)        # Triton caches it for its cache keys: they keep naming the process's assembler
    cur = get_ptxas(arch)
    for tool in (cur, triton.knobs.NvidiaTool.from_path(_OWN_PTXAS)):
        if tool is not None and tuple(int(x) for x in tool.version.split(".")[:2]) >= _UNPACK_PTXAS:
            with _ptxas(tool.path):
                scoped = get_ptxas(arch).path == tool.path
            if scoped:
                if tool.path != cur.path:
                    _LOG(f"decode kernel: assembled by Triton's own ptxas {tool.version} (the process's ptxas "
                         f"{cur.version} does not know the packed unpack)")
                return True, tool.path
    _LOG(f"decode kernel: no ptxas 13.1 or later (the process's is {cur.version}): the converters use the fp32 "
         f"sequence, long-context decoding is slower")
    return False, None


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
    asm = _ASSEMBLER.get(q.device)
    if asm is None:
        major, minor = torch.cuda.get_device_capability(q.device)
        asm = _ASSEMBLER[q.device] = _assembler(10 * major + minor)
    unpack, ptxas = asm
    with _ptxas(ptxas):
        _rel_verify8_kernel[grid](
            q, kv_desc, e_desc, rel_logits, block_table, cache_seqlens, cu_seqlens_q, o_part, lse_part, gate, sinks,
            out, softmax_scale, q.stride(0), rel_logits.stride(0), block_table.stride(0), gate.stride(0),
            sinks.stride(0), page_bytes // row, C, e_rows, e_row0, num_splits, num_tokens,
            H=num_heads, HKV=num_kv_heads, D=head_dim, REL=extent, REL_PAD=extent + 2 * A._FA4_BLOCK_N, PAGE=page,
            IS_LOCAL=window > 0, BLOCK_M=A._VERIFY_BLOCK_M, BLOCK_N=A._FA4_BLOCK_N, FA_BLOCK=A._FA4_BLOCK_N,
            STAGES8=STAGES8, SK=STAGES_K, SV=STAGES_V, FUSE_GATE=fuse_gate, DRAFT=draft, WINDOW=window,
            WARPS_K=WARPS_K, WARPS_V=WARPS_V or (2 if unpack else 4), CONV_REGS=CONV_REGS, UNPACK=unpack,
            num_warps=4, launch_pdl=True,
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
