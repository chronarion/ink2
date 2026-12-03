"""The K / V store of a prompt call in a kernel of its own (ink2/attnsub.py calls it; INK2_ATTN_PRO).

The image's attention prologue is one kernel for four jobs: the K / V short convolutions with their clip, norm and
store, the q clip, the r clip and the relative logits. Its relative-logit programs multiply on the tensor cores
through tensor memory, and a kernel that uses tensor memory reserves it in every one of its programs: a processor
(SM) then runs one program of the kernel at a time, the K / V and q programs included, which never touch it. At a
16,384-token chunk that is 65,536 K / V programs waiting in line (1.2 ms of a 12 ms layer call).

Here the K / V programs run as a kernel without tensor memory, so an SM runs many of them side by side: the image's
own _kv_conv_tile (with the 8-bit store of ink2/kv8.py when the cache is 8-bit), recompiled from its source with the
tile's first row as an argument instead of the program id. Every tensor keeps the 4 x 128 shape and layout of the
image's program, so each row's sums are formed by the same instructions: the KV cache and the conv state get the
image's bytes (tools/test_attn_pro.py compares them)."""
import inspect
import linecache
import textwrap

from vllm.models.inkling2.ops import sconv as SC
from vllm.triton_utils import tl, triton

_OLD = "toff = tl.program_id(0) * BT + tl.arange(0, BT)"
_ink2_kv_conv_tile_at = None        # the image's _kv_conv_tile at a given first row (_tile_at builds it)


def _tile_at():
    """the image's current _kv_conv_tile (ink2/kv8.py replaces it at install) with the tile's first row as its first
    argument, as this module's _ink2_kv_conv_tile_at: built once, before the kernel's first launch"""
    global _ink2_kv_conv_tile_at
    if _ink2_kv_conv_tile_at is None:
        fn = SC._kv_conv_tile
        src = textwrap.dedent(inspect.getsource(getattr(fn, "fn", fn)))
        src = src[src.index("def _kv_conv_tile("):]
        if src.count(_OLD) != 1 or src.count("def _kv_conv_tile(") != 1:
            raise RuntimeError("ink2.kvtile: the image's _kv_conv_tile is not the expected one")
        src = src.replace("def _kv_conv_tile(", "def _ink2_kv_conv_tile_at(\n    tile0,", 1)
        src = src.replace(_OLD, "toff = tile0 + tl.arange(0, BT)")
        name = "<ink2-kvtile sconv._kv_conv_tile>"
        linecache.cache[name] = (len(src), None, src.splitlines(keepends=True), name)    # triton reads the source back
        ns = SC.__dict__
        exec(compile(src, name, "exec"), ns)
        _ink2_kv_conv_tile_at = triton.jit(ns.pop("_ink2_kv_conv_tile_at"))


# (the row count and the block table's width change from call to call: they must not select a kernel variant, or a
# request would wait for a compile)
@triton.jit(do_not_specialize=["T", "stride_bt", "max_blocks"])
def _kv_tiles_kernel(k_ptr, v_ptr, wk_ptr, wv_ptr, dk_ptr, dv_ptr, cache_ptr, key_cache_ptr, value_cache_ptr,
                     kv_slot_ptr, pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr, qstart_ptr, T, stride_k, stride_v,
                     stride_w0, stride_w1, stride_dk, stride_dv, stride_c_blk, stride_c_h, stride_c_n, stride_kv_blk,
                     stride_kv_n, stride_kv_h, kv_block_size, stride_bt, max_blocks, N, scale, clip_threshold, clip_eps,
                     norm_eps, W: tl.constexpr, D: tl.constexpr, DYNAMIC: tl.constexpr, BT: tl.constexpr,
                     G: tl.constexpr):
    """programs (tile group, KV head, 0 | 1): the K | V conv of G tiles of BT tokens of one KV head"""
    for g in tl.static_range(G):
        tile0 = (tl.program_id(0) * G + g) * BT
        if tile0 < T:
            _ink2_kv_conv_tile_at(tile0, k_ptr, v_ptr, wk_ptr, wv_ptr, dk_ptr, dv_ptr, cache_ptr, key_cache_ptr,
                                  value_cache_ptr, kv_slot_ptr, pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr,
                                  qstart_ptr, T, stride_k, stride_v, stride_w0, stride_w1, stride_dk, stride_dv,
                                  stride_c_blk, stride_c_h, stride_c_n, stride_kv_blk, stride_kv_n, stride_kv_h,
                                  kv_block_size, stride_bt, max_blocks, N, scale, clip_threshold, clip_eps, norm_eps, W,
                                  D, DYNAMIC, BT)


def kv_store(k, v, k_weight, v_weight, k_dynamic, v_dynamic, cache, positions, block_table, seq_idx, slot_mapping,
             query_start, key_cache, value_cache, kv_slot_mapping, *, clip_threshold, norm_eps, clip_eps=1e-6, tiles=1):
    """the K / V part of the image's attention_prologue (its arguments): the conv state stored, K clipped and V
    normalized into the KV cache. `tiles`: the image's 4-token tiles per program"""
    num_tokens = kv_slot_mapping.shape[0]
    num_heads, head_dim = key_cache.shape[2:]
    assert k.stride(1) == v.stride(1) == 1 and cache.stride(3) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert k_weight.stride() == v_weight.stride()
    dynamic = k_dynamic is not None
    if dynamic:
        assert v_dynamic is not None and k_dynamic.stride(1) == v_dynamic.stride(1) == 1
        width = k_weight.shape[0]
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)
    block_t = 4                                        # the image's tile: its layouts and sums depend on it
    _tile_at()
    _kv_tiles_kernel[(triton.cdiv(num_tokens, block_t * tiles), num_heads, 2)](
        k, v, k_weight, v_weight,
        # (unused placeholders for static convs keep both branches typed alike, as in the image)
        k_dynamic if dynamic else k_weight, v_dynamic if dynamic else v_weight, cache, key_cache, value_cache,
        kv_slot_mapping, positions, seq_idx, slot_mapping, block_table, query_start, num_tokens, k.stride(0), v.stride(0),
        k_weight.stride(0), k_weight.stride(1), *dyn_strides, cache.stride(0), cache.stride(1), cache.stride(2),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.shape[1], block_table.stride(0),
        block_table.shape[1], cache.shape[2], (width * (2 if dynamic else 1) + 1) ** -0.5, clip_threshold, clip_eps,
        norm_eps, W=width, D=head_dim, DYNAMIC=dynamic, BT=block_t, G=tiles, num_warps=4, enable_fp_fusion=False)
