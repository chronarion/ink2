"""INK2_KV_BITS=8: the attention's keys and values in the KV cache as 8-bit codes with power-of-two scales.

Every key and value row (128 values of one token and KV head) is stored as 8-bit codes plus exponent bytes, one per
group of values: INK2_KV8_SCHEME=int8_32 (default) stores int8 codes with one power-of-two scale per 32 values (the
smallest 2^e with max |x| <= 127 * 2^e over the group), int8_row the same with one scale per row, mxfp8 e4m3 codes with
one power-of-two scale per 32 values (the smallest 2^e with max |x| <= 448 * 2^e, the MX rule). Codes are rounded to
nearest-even from the row's bf16 values (what a 16-bit cache holds), so the cache holds a function of the 16-bit
cache's contents, and every dequantized value is a bf16 number: a reader that widens the codes to bf16 and runs the
16-bit attention computes exactly "16-bit attention on the dequantized keys and values".

Page layout (the image's LBNHC cache: per layer and block, tokens outermost): [N tokens][H heads][K 128 | V 128] code
bytes (the image's [B, H, N, C] view with C = 256), then the exponent bytes [H][K, V][N][G] (G = 1 or 4 per row, byte
= e + 127: each head's 2 x 256 bytes are contiguous, one TMA box), padded to whole token rows (vLLM's
page_size_padded). A page of 64 tokens and 8 heads: 131,072 + 4,096 bytes
(int8_32, mxfp8) or + 2,048 (int8_row), against 262,144 in bf16.

Pieces:
  - the KV spec of the attention layers (and of the DSpark drafter, whose pages share the groups): dtype uint8 and the
    padded page, so vLLM sizes the cache from the true bytes per token;
  - the store: the attention prologue's K / V store (ops/sconv.py `_kv_conv_tile`) recompiled from its own source with
    a quantizing store for uint8 caches; the drafter's writes go through `store_rows`;
  - readers: INK2_KV8_READ=kernel (default; int8_32 only): decode, verify and draft steps through ink2/kv8attn.py (the
    image's attention kernel with a loader that widens the codes in shared memory: bit for bit the image's kernel on
    the dequantized values), prompt chunks through ink2/kv8prompt.py (the pages a chunk reads widened into a bf16
    scratch, then the image's FA4 call on it); INK2_KV8_READ=shim (development; any scheme): decode steps dequantize
    the pages they read into a bf16 scratch and run the image's verify kernel on it (slow; needs piecewise CUDA
    graphs: the gather is dynamic), prompt chunks as above, the drafter's pages stay bf16.
"""
import dataclasses
import inspect
import linecache
import os
import sys
import textwrap

import torch

from vllm.triton_utils import tl, tldevice, triton

ENABLE = os.environ.get("INK2_KV_BITS", "16") == "8"
SCHEME = os.environ.get("INK2_KV8_SCHEME", "int8_32")
READ = os.environ.get("INK2_KV8_READ", "kernel")
DRAFT = os.environ.get("INK2_KV8_DRAFT", "1") == "1"
if SCHEME not in ("int8_32", "int8_row", "mxfp8"):
    raise ValueError(f"INK2_KV8_SCHEME is int8_32, int8_row or mxfp8, not {SCHEME!r}")
INT8 = SCHEME.startswith("int8")
G = 1 if SCHEME == "int8_row" else 4    # scale groups per row of 128 values
_LOG = lambda m: sys.stderr.write(f"INK2_KV8 {m}\n")


def page_bytes(block_size: int, num_heads: int, head_dim: int) -> tuple[int, int, int]:
    """(code bytes, exponent bytes, padded page bytes) of one layer's page"""
    row = num_heads * 2 * head_dim                      # one token's code bytes
    data = block_size * row
    scales = block_size * num_heads * 2 * G
    return data, scales, data + -(-scales // row) * row


# ---- the quantizer (Triton; the torch reference below computes the same bits) ------------------------------------------
@triton.jit
def _p2(k):
    """2^k as fp32 for integer k in [-126, 127], from the bits"""
    return ((k + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _scale_exp(amax, L: tl.constexpr, QMAX: tl.constexpr):
    """the smallest e with amax <= QMAX * 2^e (2^L <= QMAX < 2^(L+1)); -100 for amax below 2^-100; in [-126, 126]"""
    bits = amax.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127 - L
    e = tl.where(amax > QMAX * _p2(tl.maximum(e, -126)), e + 1, e)
    e = tl.where(amax >= 7.888609052210118e-31, e, -100)
    return tl.minimum(tl.maximum(e, -126), 126)


@triton.jit
def _kv8_encode(y, INT8: tl.constexpr, G: tl.constexpr):
    """y [R, D] fp32 (bf16 values) -> codes [R, D] uint8, exponents [R, G] int32"""
    R: tl.constexpr = y.shape[0]
    D: tl.constexpr = y.shape[1]
    yg = tl.reshape(y, (R, G, D // G))
    gmax = tl.max(tl.abs(yg), 2)
    if INT8:
        e = _scale_exp(gmax, 6, 127.0)
        q = tldevice.rint(yg * _p2(-e)[:, :, None])
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        codes = q.to(tl.int8).to(tl.uint8, bitcast=True)
    else:
        e = _scale_exp(gmax, 8, 448.0)
        s = yg * _p2(-e)[:, :, None]
        s = tl.minimum(tl.maximum(s, -448.0), 448.0)
        codes = s.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    return tl.reshape(codes, (R, D)), e


@triton.jit
def _ink2_kv8_put(dst, base, y, kv_slot, BLOCK, stride_blk, stride_n, head, kv, NH, INT8: tl.constexpr,
                  G: tl.constexpr):
    """rows y [R, D] (fp32, before the bf16 rounding) into an 8-bit page: codes at dst [R, D] (byte pointers of the
    rows), exponent bytes in the page tail of the block holding each row's slot (base: the layer's cache)"""
    codes, e = _kv8_encode(y.to(tl.bfloat16).to(tl.float32), INT8, G)
    ok = kv_slot >= 0
    tl.store(dst, codes, mask=ok[:, None])
    safe = tl.maximum(kv_slot, 0).to(tl.int64)
    sp = (base + (safe // BLOCK) * stride_blk + BLOCK * stride_n + head * (2 * BLOCK * G) + kv * (BLOCK * G)
          + (safe % BLOCK) * G)
    gi = tl.arange(0, G)
    tl.store(sp[:, None] + gi[None, :], (e + 127).to(tl.uint8), mask=ok[:, None])


@triton.jit
def _kv8_store_rows(K, V, Slot, Cache, stride_kt, stride_kh, stride_vt, stride_vh, BLOCK, stride_blk, stride_n,
                    stride_h, NH: tl.constexpr, D: tl.constexpr, INT8: tl.constexpr, G: tl.constexpr):
    """one row (token t, head h, K or V) of bf16 K / V [T, H, D] into the 8-bit cache at Slot[t] (< 0: skipped)"""
    t = tl.program_id(0)
    h = tl.program_id(1)
    kv = tl.program_id(2)
    slot = tl.load(Slot + t + tl.zeros([1], tl.int32)).to(tl.int64)
    d = tl.arange(0, D)
    if kv == 0:
        x = tl.load(K + t.to(tl.int64) * stride_kt + h * stride_kh + d[None, :])
    else:
        x = tl.load(V + t.to(tl.int64) * stride_vt + h * stride_vh + d[None, :])
    safe = tl.maximum(slot, 0)
    dst = Cache + (safe // BLOCK)[:, None] * stride_blk + (safe % BLOCK)[:, None] * stride_n + h * stride_h + kv * D + d[None, :]
    _ink2_kv8_put(dst, Cache, x.to(tl.float32), slot, BLOCK, stride_blk, stride_n, h, kv, NH, INT8, G)


def store_rows(k: torch.Tensor, v: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """bf16 k, v [T, H, D] into the 8-bit layer cache kv_cache ([B, H, N, C] uint8 view) at slot_mapping"""
    T, H, D = k.shape
    if T == 0:
        return
    B, _, N, C = kv_cache.shape
    assert kv_cache.dtype == torch.uint8 and C == 2 * D and kv_cache.stride(1) == C and kv_cache.stride(2) == H * C
    _kv8_store_rows[(T, H, 2)](k, v, slot_mapping, kv_cache, k.stride(0), k.stride(1), v.stride(0), v.stride(1), N,
                               kv_cache.stride(0), kv_cache.stride(2), kv_cache.stride(1), NH=H, D=D, INT8=INT8, G=G,
                               num_warps=1)


# ---- torch reference: quantize / dequantize ---------------------------------------------------------------------------
def _exp_ref(amax: torch.Tensor, qmax: float) -> torch.Tensor:
    a = amax.float()
    e = torch.ceil(torch.log2(torch.clamp(a, min=2.0 ** -100) / qmax)).to(torch.int32)
    one = torch.ones_like(a)
    e = torch.where(a > qmax * torch.ldexp(one, e), e + 1, e)
    e = torch.where(a <= qmax * torch.ldexp(one, e - 1), e - 1, e)
    e = torch.where(a >= 2.0 ** -100, e, torch.full_like(e, -100))
    return e.clamp(-126, 126)


def encode_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 rows [..., D] -> (codes [..., D] uint8, exponent bytes [..., G] uint8): the store's bits"""
    xg = x.float().reshape(*x.shape[:-1], G, x.shape[-1] // G)
    one = torch.ones_like(xg[..., :1])
    if INT8:
        e = _exp_ref(xg.abs().amax(-1, keepdim=True), 127.0)
        q = torch.round(xg * torch.ldexp(one, -e)).clamp(-127, 127).to(torch.int8).view(torch.uint8)
    else:
        e = _exp_ref(xg.abs().amax(-1, keepdim=True), 448.0)
        q = (xg * torch.ldexp(one, -e)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(x.shape), (e[..., 0] + 127).to(torch.uint8)


def decode_ref(codes: torch.Tensor, ebytes: torch.Tensor) -> torch.Tensor:
    """(codes [..., D] uint8, exponent bytes [..., G]) -> bf16 values (exact)"""
    D = codes.shape[-1]
    c = codes.reshape(*codes.shape[:-1], G, D // G)
    v = c.view(torch.int8).float() if INT8 else c.view(torch.float8_e4m3fn).float()
    e = ebytes.to(torch.int32) - 127
    v = v * torch.ldexp(torch.ones_like(v[..., :1]), e[..., None])
    return v.reshape(codes.shape).to(torch.bfloat16)


def raw_pages(kv_cache: torch.Tensor) -> torch.Tensor:
    """a layer's 8-bit cache ([B, H, N, C] uint8 view) as [B, page bytes] rows (codes and exponent tail)"""
    B = kv_cache.shape[0]
    return torch.as_strided(kv_cache, (B, kv_cache.stride(0)), (kv_cache.stride(0), 1))


def dequant_pages(kv_cache: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """pages (block ids) of a layer's 8-bit cache -> bf16 [P, N, H, 2 D] (the bf16 cache's LBNHC page contents)"""
    B, H, N, C = kv_cache.shape
    D = C // 2
    raw = raw_pages(kv_cache)[pages]                                     # [P, page bytes]
    P = raw.shape[0]
    data = N * H * C
    codes = raw[:, :data].reshape(P, N, H, 2, D)
    eb = raw[:, data:data + N * H * 2 * G].reshape(P, H, 2, N, G).permute(0, 3, 1, 2, 4)
    return decode_ref(codes, eb).reshape(P, N, H, C)


# ---- the KV spec ------------------------------------------------------------------------------------------------------
def spec8(spec):
    """an attention layer's bf16 KV spec -> the same spec over 8-bit pages (codes + exponents, padded)"""
    _, _, padded = page_bytes(spec.block_size, spec.num_kv_heads, spec.head_size)
    return dataclasses.replace(spec, dtype=torch.uint8, page_size_padded=padded)


# ---- the store in the attention prologue ------------------------------------------------------------------------------
_STORE_OLD = "tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])"


def _patch_prologue_store() -> None:
    """ops/sconv.py `_kv_conv_tile` recompiled from its own source: for a uint8 cache its K / V store quantizes"""
    from vllm.models.inkling2.ops import sconv
    orig = sconv._kv_conv_tile
    if getattr(orig, "_ink2_kv8", False):
        return
    lines = textwrap.dedent(inspect.getsource(getattr(orig, "fn", orig))).splitlines(keepends=True)
    lines = lines[next(i for i, line in enumerate(lines) if line.lstrip().startswith("def ")):]
    src = "".join(lines)
    if src.count(_STORE_OLD) != 1:
        raise RuntimeError("ink2.kv8: the image's _kv_conv_tile does not have the expected K / V store")
    i = src.index(_STORE_OLD)
    indent = src[src.rindex("\n", 0, i) + 1:i]
    new = (f"if cache.dtype.element_ty == tl.uint8:  # ink2.kv8: 8-bit codes and exponent bytes\n"
           f"{indent}    _ink2_kv8_put(dst, key_cache_ptr, y, kv_slot, kv_block_size, stride_kv_blk, stride_kv_n, head, "
           f"tl.program_id(2), tl.num_programs(1), {INT8}, {G})\n"
           f"{indent}else:\n{indent}    {_STORE_OLD}")
    src = src.replace(_STORE_OLD, new)
    fname = "<ink2-kv8 sconv._kv_conv_tile>"
    linecache.cache[fname] = (len(src), None, src.splitlines(keepends=True), fname)
    ns = sconv.__dict__
    ns["_ink2_kv8_put"] = _ink2_kv8_put
    exec(compile(src, fname, "exec"), ns)
    fn = triton.jit(ns["_kv_conv_tile"])
    fn._ink2_kv8 = True
    ns["_kv_conv_tile"] = fn
    k = sconv._attn_prologue_kernel
    if getattr(k, "hash", None) is not None:
        raise RuntimeError("ink2.kv8: the attention prologue was compiled before the store patch")


# ---- readers: the prompt path (both modes), the shim decode reader (development) -------------------------------------
def _gather(kv_cache, block_table, seq_lens):
    """the pages the requests' first seq_lens tokens sit on -> (bf16 scratch [P, H, N, C] view, remapped table)"""
    N = kv_cache.shape[2]
    nblk = [-(-int(s) // N) for s in seq_lens]
    rows = [block_table[i, :nblk[i]] for i in range(len(nblk))]
    pages = torch.cat(rows).long() if rows else block_table.new_zeros(0).long()
    uniq, inv = torch.unique(pages, return_inverse=True)
    scratch = dequant_pages(kv_cache, uniq)                              # [P, N, H, C]
    new = block_table.clone()
    o = 0
    for i in range(len(nblk)):
        new[i, :nblk[i]] = inv[o:o + nblk[i]].to(new.dtype)
        o += nblk[i]
    return scratch.permute(0, 2, 1, 3), new                             # [P, H, N, C] as the image's layer view


def _install_shim(decode=True):
    from vllm.models.inkling2 import attention as A
    from ink2 import kv8prompt
    orig_fa4 = A.Inkling2Attention._fa4_attention
    kv8prompt.ORIG_FA4 = orig_fa4               # (ink2/attnsub.py calls it on pages it has widened itself)

    def _fa4_attention(self, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
        if self.kv_cache.dtype != torch.uint8:
            return orig_fa4(self, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
        kv8prompt.fa4_attention(self, orig_fa4, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
    A.Inkling2Attention._fa4_attention = _fa4_attention
    # the prompt path's bf16 scratch, allocated with the weights so that vLLM's memory plan counts it
    orig_pw = A.Inkling2Attention.process_weights_after_loading

    def process_weights_after_loading(self):
        orig_pw(self)
        if kv8prompt.SCRATCH.buf is None:
            kv8prompt.reserve(self.num_kv_heads, 2 * self.head_dim, self.q_scale.device)
            _LOG(f"prompt scratch: {kv8prompt.CAP_TOKENS:,} tokens of one layer in bf16 "
                 f"({kv8prompt.SCRATCH.buf.numel() * 2 / 2**20:.0f} MiB"
                 + (", in the block it shares with the MoE's buffers)" if kv8prompt.SCRATCH.shared else ")"))
    A.Inkling2Attention.process_weights_after_loading = process_weights_after_loading
    if not decode:
        return

    orig_dec = A.Inkling2Attention._decode_attention

    def _decode_attention(self, md, q, rel_logits, gate, sinks, output, num_splits, num_reqs):
        kv = self.kv_cache
        if kv.dtype != torch.uint8:
            return orig_dec(self, md, q, rel_logits, gate, sinks, output, num_splits, num_reqs)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("INK2_KV8_READ=shim: decode steps need piecewise CUDA graphs "
                               "(--compilation-config '{\"cudagraph_mode\": \"PIECEWISE\"}')")
        scratch, bt = _gather(kv, md.block_table[:num_reqs], md.seq_lens_cpu[:num_reqs])
        full = md.block_table.clone()
        full[:num_reqs] = bt
        try:
            self.kv_cache = scratch
            orig_dec(self, dataclasses.replace(md, block_table=full), q, rel_logits, gate, sinks, output, num_splits,
                     num_reqs)
        finally:
            self.kv_cache = kv
    A.Inkling2Attention._decode_attention = _decode_attention


def _install_kernels():
    """decode / verify / draft attention: the 8-bit kernel (ink2/kv8attn.py); prompt chunks: ink2/kv8prompt.py"""
    from vllm.models.inkling2.ops import attention as OA
    from ink2 import kv8attn
    if SCHEME != "int8_32":
        raise RuntimeError("INK2_KV8_READ=kernel reads the int8_32 scheme only (INK2_KV8_READ=shim reads any)")
    orig = OA._decode_attention

    def _decode_attention(q, key_cache, value_cache, out, rel_gate_sinks, *args):
        if key_cache.dtype != torch.uint8:
            return orig(q, key_cache, value_cache, out, rel_gate_sinks, *args)
        return kv8attn.decode_attention8(q, key_cache, value_cache, out, rel_gate_sinks, *args)
    OA._decode_attention = _decode_attention
    _install_shim(decode=False)


# ---- install ----------------------------------------------------------------------------------------------------------
_INSTALLED = []


def install():
    if not ENABLE or _INSTALLED:
        return
    _INSTALLED.append(True)
    from vllm.models.inkling2 import attention as A
    orig_spec = A.Inkling2Attention.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        return spec8(orig_spec(self, vllm_config))
    A.Inkling2Attention.get_kv_cache_spec = get_kv_cache_spec
    _patch_prologue_store()
    draft = DRAFT and READ != "shim"         # (the shim has no graph-safe reader for the drafter's 8-bit pages)
    if draft:
        from vllm.models.inkling2 import dspark as DS
        orig_init = DS.Inkling2DraftSelfAttention.__init__

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            attn = self.attn
            base = attn.get_kv_cache_spec
            attn.get_kv_cache_spec = lambda vllm_config: spec8(base(vllm_config))
        DS.Inkling2DraftSelfAttention.__init__ = __init__

        def _write_kv(self, k, v, slot_mapping):
            store_rows(k, v, self.attn.kv_cache, slot_mapping)
        DS.Inkling2DraftSelfAttention._write_kv = _write_kv
    if READ == "shim":
        _install_shim()
    else:
        _install_kernels()
    data, scales, padded = page_bytes(64, 8, 128)
    _LOG(f"on: {SCHEME} ({'int8' if INT8 else 'e4m3'} codes, one exponent per {128 // G} values); a page of 64 tokens "
         f"x 8 heads = {padded:,} bytes ({data:,} codes + {scales:,} exponents, padded) against {2 * data:,} in bf16; "
         f"drafter {'8-bit' if draft else 'bf16'}; readers: {READ}")
