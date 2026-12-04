"""INK2_KV_BITS=8, prompt attention: the image's FA4 kernels read a bf16 copy of the pages a prompt call attends to.

Per prompt-attention call (it runs outside the CUDA graphs) a Triton kernel widens the call's pages (window layers:
the window before each request's chunk and the chunk; full layers: the whole context) from the 8-bit cache into a
preallocated bf16 scratch (code x 2^e, exact), and FA4 runs unchanged on the scratch through a remapped page table:
the result is FA4 on the dequantized keys and values, bit for bit. The page lists come from the host's copies of the
sequence lengths, so there is no device synchronization.

The scratch holds INK2_KV8_PROMPT_TOKENS tokens of one layer (ink2.sh: MAXLEN, 4 GiB at 1,048,576), so every prompt
call reads its whole context in one FA4 call, bit for bit the 16-bit computation on the dequantized values. It lies in
the block that the MoE's kept buffers also use (ink2/arena.py; they write over its zero page, which every call
clears). With a smaller scratch (a setting, to save memory) a full-attention call whose context does not fit is
computed in pieces: the near keys (the chunk and the 1,023 keys before it, where the causal mask and the relative
logits act) in one FA4 call as usual, the keys before them in pieces of the scratch's size without mask or bias (the
full layers' relative logits are zero beyond their extent), and the pieces' outputs merged by their log-sum-exp in
fp32; that changes the order of a few sums, and the pieces' kernel (upstream FA4, non-causal) compiles at its first
use."""
import os
import sys

import numpy as np
import torch

from ink2 import kv8
from ink2.kv8 import _p2
from vllm.triton_utils import tl, triton

CAP_TOKENS = int(os.environ.get("INK2_KV8_PROMPT_TOKENS", "1048576"))
ORIG_FA4 = None                 # the image's Inkling2Attention._fa4_attention (ink2/kv8.py sets it)
Q_SUB = int(os.environ.get("INK2_KV8_PROMPT_QSUB", "4096"))     # query rows per far-piece call


@triton.jit
def _widen_pages(Cache, Src, Dst, page_bytes, exp_off, N: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                 INT8: tl.constexpr, G: tl.constexpr, TOK: tl.constexpr):
    """scratch page j + 1 (bf16, [N][HKV][K | V]) <- cache page Src[j] (codes + exponent tail); TOK tokens per program"""
    j = tl.program_id(0)
    t0 = tl.program_id(1) * TOK
    src = tl.load(Src + j).to(tl.int64)
    R: tl.constexpr = TOK * HKV * 2
    r = tl.arange(0, R)
    tok = t0 + r // (HKV * 2)
    hk = r % (HKV * 2)
    d = tl.arange(0, D)
    row = (tok * (HKV * 2 * D) + hk * D)[:, None] + d[None, :]
    codes = tl.load(Cache + src * page_bytes + row)
    erow = Cache + src * page_bytes + exp_off + (hk // 2) * (2 * N * G) + (hk % 2) * (N * G) + tok * G   # [H][K, V][N][G]
    if G == 1:
        e = tl.load(erow).to(tl.int32)[:, None]
    else:
        e = tl.load(erow[:, None] + (d // (D // G))[None, :]).to(tl.int32)
    s = _p2(e - 127)
    if INT8:
        x = codes.to(tl.int8, bitcast=True).to(tl.float32) * s
    else:
        x = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s
    tl.store(Dst + (j + 1).to(tl.int64) * (N * HKV * 2 * D) + row, x.to(tl.bfloat16))


class _Scratch:
    """the bf16 scratch: one flat buffer, viewed as pages of the cache's block size when used (page 0 reads zero:
    entries outside a request's range point there). With INK2_ARENA (ink2/arena.py) it lies in the block it shares
    with the MoE's buffers, which write over page 0: `shared` is then set, and every call zeroes page 0 first."""

    def __init__(self):
        self.buf = None
        self.hc = None
        self.shared = False

    def get(self, pages, N, H, C, device):
        need = pages * N * H * C
        if self.buf is None or self.buf.numel() < need:
            cap = max(need, (CAP_TOKENS + 256) * H * C)       # a context of CAP_TOKENS: its pages + the zero page
            if self.buf is not None:
                sys.stderr.write(f"INK2_KV8 the prompt scratch grows to {cap * 2 / 2**20:.0f} MiB of its own\n")
            self.buf = torch.zeros(cap, dtype=torch.bfloat16, device=device)
            self.shared = False
        return self.buf[:need].view(pages, N, H, C)


SCRATCH = _Scratch()


def scratch_bytes():
    """bytes of the scratch (CAP_TOKENS tokens of one layer and two pages of up to 128 tokens; the block size is not
    known yet); 0 before reserve()"""
    if SCRATCH.hc is None:
        return 0
    H, C = SCRATCH.hc
    return (CAP_TOKENS + 256) * H * C * 2


def reserve(H, C, device):
    """allocate the scratch at load time, so vLLM's memory plan counts it: in the shared block (ink2/arena.py), or of
    its own"""
    from ink2 import arena
    SCRATCH.hc = (H, C)
    if arena.ENABLE:
        SCRATCH.buf = arena.scratch(device).view(torch.bfloat16)
        SCRATCH.shared = True
    else:
        SCRATCH.get(1, 1, H, C, device)


def widen(kv_cache, src_pages, first, scratch):
    """kv_cache pages src_pages (int32 GPU tensor) -> scratch pages first + 1 ..."""
    P = src_pages.shape[0]
    if P == 0:
        return
    B, H, N, C = kv_cache.shape
    D = C // 2
    TOK = 8
    _widen_pages[(P, N // TOK)](kv_cache, src_pages, scratch[first:], kv_cache.stride(0), N * H * C, N=N, HKV=H,
                                D=D, INT8=kv8.INT8, G=kv8.G, TOK=TOK, num_warps=4)


def _ranges(self, md, num_decodes, num_reqs):
    """per prefill request: (token offset, query length, seq len, first block, end block) of the pages it reads"""
    N = self.kv_cache.shape[2]
    seqs = md.seq_lens_cpu[num_decodes:num_reqs]
    qls = md.query_lens_cpu[num_decodes:num_reqs]
    out, tok = [], 0
    for s, ql in zip(seqs, qls):
        s, ql = int(s), int(ql)
        lo = 0
        if self.is_local:
            lo = max(0, s - ql - (self.sliding_window - 1)) // N
        out.append((tok, ql, s, lo, -(-s // N)))
        tok += ql
    return out


def widened(self, md, num_decodes, reqs, rows):
    """the pages of prefill requests `rows` (indices into reqs) widened into the scratch: (the scratch as the layer's
    cache view, the block table with those requests' rows pointing into it)"""
    kv = self.kv_cache
    B, H, N, C = kv.shape
    total = sum(reqs[i][4] - reqs[i][3] for i in rows)
    scratch = SCRATCH.get(total + 1, N, H, C, kv.device)
    if SCRATCH.shared:
        scratch[0].zero_()                          # (the MoE's buffers wrote over it since the last call)
    num_reqs = md.seq_lens.shape[0]
    bt = md.block_table
    src = torch.cat([bt[num_decodes + i, reqs[i][3]:reqs[i][4]] for i in rows])
    widen(kv, src, 0, scratch)
    return scratch.permute(0, 2, 1, 3), scratch_table(bt, num_decodes, num_reqs, reqs, rows)


def scratch_table(bt, num_decodes, num_reqs, reqs, rows):
    """bt with the prefill requests' rows pointing into the scratch: request rows[0]'s pages at 1, 2, ..., the next
    request's after them; every other entry of those rows 0 (the scratch's zero page). Built on bt's device: a host
    array copied from pageable memory made the CPU wait for the GPU once it held two requests' rows (128 KiB), in every
    layer of every step that reads two prompts or more, and the GPU then waited for the CPU (about 2.5 ms a layer)."""
    full = bt.clone()
    seg = full[num_decodes:num_reqs]
    seg.zero_()
    o = 1
    for i in rows:
        _, _, _, lo, hi = reqs[i]
        if hi > lo:
            seg[i, lo:hi].copy_(torch.arange(o, o + hi - lo, dtype=seg.dtype, device=seg.device))
        o += hi - lo
    return full


def _call_scratch(self, orig, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes, reqs, rows):
    """one FA4 call over the requests `rows` (indices into reqs; all prefill rows when it is all of them)"""
    kv = self.kv_cache
    view, full = widened(self, md, num_decodes, reqs, rows)
    try:
        self.kv_cache = view
        orig(self, kv8.dataclasses.replace(md, block_table=full), q, rel_logits, out, lse, num_splits, use_scheduler,
             num_decodes)
    finally:
        self.kv_cache = kv


def fa4_attention(self, orig, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
    """Inkling2Attention._fa4_attention over the 8-bit cache"""
    kv = self.kv_cache
    B, H, N, C = kv.shape
    num_reqs = md.seq_lens.shape[0]
    reqs = _ranges(self, md, num_decodes, num_reqs)
    cap = -(-CAP_TOKENS // N)
    if sum(r[4] - r[3] for r in reqs) <= cap:
        return _call_scratch(self, orig, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes, reqs,
                             range(len(reqs)))
    # too many pages for one call: request by request; a request that does not fit alone in pieces
    from vllm.models.inkling2.ops import attention as OA
    for i, (tok, ql, s, lo, hi) in enumerate(reqs):
        if ql == 0:
            continue
        sub = _one_request(md, num_decodes, i, tok, ql, s)
        o, l, rl, qi = out[tok:tok + ql], lse[:, tok:tok + ql], rel_logits[tok:tok + ql + 128], q[tok:tok + ql]
        splits, sched = OA.plan_attention(self.is_local, np.array([ql]), np.array([s]), q.shape[1], H)
        if hi - lo <= cap:
            _call_scratch(self, orig, sub, qi, rl, o, l, splits, sched, 0, [(0, ql, s, lo, hi)], [0])
        else:
            assert not self.is_local
            _pieces(self, orig, sub, qi, rl, o, l, ql, s)


def _one_request(md, num_decodes, i, tok, ql, s):
    """metadata of prefill request i alone (its block table row, seq len, query range)"""
    r = num_decodes + i
    dev = md.seq_lens.device
    return kv8.dataclasses.replace(
        md, num_actual_tokens=ql, max_query_len=ql, max_seq_len=s,
        query_start_loc=torch.tensor([0, ql], dtype=md.query_start_loc.dtype, device=dev),
        seq_lens=md.seq_lens[r:r + 1], block_table=md.block_table[r:r + 1],
        seq_lens_cpu=md.seq_lens_cpu[r:r + 1], query_lens_cpu=md.query_lens_cpu[r:r + 1],
        num_decode_tokens=0, num_decode_reqs=0, num_prefill_reqs=1, num_prefill_tokens=ql)


def _pieces(self, orig, md1, q, rel_logits, out, lse, ql, s):
    """one full-attention request whose context exceeds the scratch: the near keys (where the causal mask and the
    relative logits act) in the usual call, the keys before them in pieces through upstream FA4's non-causal kernel
    (vllm_flash_attn.cute: tml_fa4's non-causal paged kernel does not finish on this GPU; the full layers' relative
    logits are zero beyond their extent of 1,024), merged by log-sum-exp. The non-causal kernel compiles at its first
    use (about 4 s in the unit test)."""
    from vllm.models.inkling2.ops import attention as OA
    from vllm.vllm_flash_attn.cute import flash_attn_varlen_func
    kv = self.kv_cache
    B, H, N, C = kv.shape
    D = C // 2
    HQ = q.shape[1]
    past = s - ql
    st = max(0, (past - 1023) // 128 * 128)            # near keys: [st, s) (multiples of 128 keep the bias's shear)
    near = (0, ql, s - st, 0, -(-(s - st) // N))
    bt = md1.block_table[:, st // N:]
    md_near = kv8.dataclasses.replace(md1, block_table=bt, seq_lens=md1.seq_lens - st, max_seq_len=s - st,
                                      seq_lens_cpu=md1.seq_lens_cpu - st)
    splits, sched = OA.plan_attention(False, np.array([ql]), np.array([s - st]), HQ, H)
    _call_scratch(self, orig, md_near, q, rel_logits, out, lse, splits, sched, 0, [near], [0])
    if st == 0:
        return
    dev = q.device
    P = -(-CAP_TOKENS // N) * N // 128 * 128
    for a in range(0, st, P):
        b = min(st, a + P)
        npg = (b - a) // N
        scratch = SCRATCH.get(npg + 1, N, H, C, kv.device)
        widen(kv, md1.block_table[0, a // N:a // N + npg].contiguous(), 0, scratch)
        pt = torch.arange(1, npg + 1, dtype=torch.int32, device=dev)[None, :]
        seqused = torch.tensor([b - a], dtype=torch.int32, device=dev)
        for q0 in range(0, ql, Q_SUB):
            q1 = min(ql, q0 + Q_SUB)
            o16 = torch.empty(q1 - q0, HQ, D, dtype=q.dtype, device=dev)
            _, l_p = flash_attn_varlen_func(
                q=q[q0:q1], k=scratch[..., :D], v=scratch[..., D:],
                cu_seqlens_q=torch.tensor([0, q1 - q0], dtype=torch.int32, device=dev), seqused_k=seqused,
                max_seqlen_q=q1 - q0, page_table=pt, softmax_scale=self.scaling, causal=False, num_splits=1,
                return_lse=True, out=o16)
            # merge (out, lse) with the piece's (o16, l_p), in place
            lo_ = lse[:, q0:q1]
            m = torch.maximum(lo_, l_p)
            m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
            w0 = torch.exp(lo_ - m)
            w1 = torch.exp(l_p - m)
            tot = w0 + w1
            out[q0:q1].mul_((w0 / tot).t()[:, :, None]).add_(o16.float().mul_((w1 / tot).t()[:, :, None]))
            lse[:, q0:q1] = m + torch.log(tot)
