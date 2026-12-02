"""INK2_KV_BITS=8, prompt attention: the image's FA4 kernels read a bf16 copy of the pages a prompt call attends to.

Per prompt-attention call (it runs outside the CUDA graphs) a Triton kernel widens the call's pages (window layers:
the window before each request's chunk and the chunk; full layers: the whole context) from the 8-bit cache into a
preallocated bf16 scratch (code x 2^e, exact), and FA4 runs unchanged on the scratch through a remapped page table:
the result is FA4 on the dequantized keys and values, bit for bit. The page lists come from the host's copies of the
sequence lengths, so there is no device synchronization.

The scratch holds INK2_KV8_PROMPT_TOKENS (default 131,072) tokens of one layer (512 MiB). A full-attention call whose
context does not fit is computed in pieces: the near keys (the chunk and the 1,023 keys before it, where the causal
mask and the relative logits act) in one FA4 call as usual, the keys before them in pieces of the scratch's size
without mask or bias (the full layers' relative logits are zero beyond their extent), and the pieces' outputs merged
by their log-sum-exp in fp32. Each piece runs the image's own kernel (causal, sheared relative logits): its keys plus
as many zero keys as the call's query rows, masked by a synthetic bias, so that every query sees exactly the piece's
keys (see _pieces). That changes the order of a few sums (not the inputs) for contexts beyond the scratch."""
import os

import numpy as np
import torch

from ink2 import kv8
from ink2.kv8 import _p2
from vllm.triton_utils import tl, triton

CAP_TOKENS = int(os.environ.get("INK2_KV8_PROMPT_TOKENS", "131072"))
Q_SUB = int(os.environ.get("INK2_KV8_PROMPT_QSUB", "1024"))     # query rows per far-piece call (at most 1,152)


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
    if G == 1:
        e = tl.load(Cache + src * page_bytes + exp_off + tok * (HKV * 2) + hk).to(tl.int32)[:, None]
    else:
        e = tl.load(Cache + src * page_bytes + exp_off + (tok * (HKV * 2 * G) + hk * G)[:, None]
                    + (d // (D // G))[None, :]).to(tl.int32)
    s = _p2(e - 127)
    if INT8:
        x = codes.to(tl.int8, bitcast=True).to(tl.float32) * s
    else:
        x = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s
    tl.store(Dst + (j + 1).to(tl.int64) * (N * HKV * 2 * D) + row, x.to(tl.bfloat16))


class _Scratch:
    """the bf16 scratch pages (page 0 stays zero: entries outside a request's range point there)"""

    def __init__(self):
        self.buf = None

    def get(self, pages, N, H, C, device):
        if self.buf is None or self.buf.shape[0] < pages:
            cap = max(pages, -(-CAP_TOKENS // N) + 1)
            self.buf = torch.zeros(cap, N, H, C, dtype=torch.bfloat16, device=device)
        return self.buf


SCRATCH = _Scratch()


def reserve(N, H, C, device):
    """allocate the scratch at load time, so vLLM's memory plan counts it"""
    SCRATCH.get(-(-CAP_TOKENS // N) + 1, N, H, C, device)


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


def _call_scratch(self, orig, md, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes, reqs, rows):
    """one FA4 call over the requests `rows` (indices into reqs; all prefill rows when it is all of them)"""
    kv = self.kv_cache
    B, H, N, C = kv.shape
    total = sum(reqs[i][4] - reqs[i][3] for i in rows)
    scratch = SCRATCH.get(total + 1, N, H, C, kv.device)
    num_reqs = md.seq_lens.shape[0]
    bt = md.block_table
    src = torch.cat([bt[num_decodes + i, reqs[i][3]:reqs[i][4]] for i in rows])
    widen(kv, src, 0, scratch)
    new_rows = np.zeros((num_reqs - num_decodes, bt.shape[1]), dtype=np.int32)
    o = 1
    for i in rows:
        _, _, _, lo, hi = reqs[i]
        new_rows[i, lo:hi] = np.arange(o, o + hi - lo, dtype=np.int32)
        o += hi - lo
    full = bt.clone()
    full[num_decodes:num_reqs] = torch.from_numpy(new_rows).to(bt.device, non_blocking=True)
    try:
        self.kv_cache = scratch.permute(0, 2, 1, 3)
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


_FAR_BIAS = {}


def _far_bias(qs, h, cols, device):
    """the sheared relative logits of a far-piece call (see _pieces): 0 for the piece's keys, -inf for the qs dummy
    keys after them. In the image's sheared layout, column c of a query in a 128-row tile whose keys end at n_max
    holds the key c + (n_max - cols / 128) * 128, with n_max = (past + tile_end + 127) // 128; with the piece's length
    P a multiple of 128 (past = P) that key is below P exactly when c < cols - 128 * ceil(tile_end / 128), whatever
    P is, so one table per query count serves every piece."""
    key = (qs, h, cols, str(device))
    t = _FAR_BIAS.get(key)
    if t is None:
        i = torch.arange(qs + 128, device=device)
        tile_end = torch.clamp((i // 128 + 1) * 128, max=qs)
        lim = cols - 128 * ((tile_end + 127) // 128)
        c = torch.arange(cols, device=device)
        row = torch.where(c[None, :] < lim[:, None], 0.0, float("-inf")).to(torch.bfloat16)
        t = row[:, None, :].expand(qs + 128, h, cols).contiguous()
        _FAR_BIAS.clear()
        _FAR_BIAS[key] = t
    return t


def _pieces(self, orig, md1, q, rel_logits, out, lse, ql, s):
    """one full-attention request whose context exceeds the scratch: the near keys in the usual call, the keys before
    them in pieces; each piece's call is the image's causal sheared-bias kernel over the piece's keys plus as many
    zero keys as the query rows of the call, which a synthetic bias masks (-inf): every query then sees exactly the
    piece's keys, unmasked and without bias, as it would in one call over the whole context (the full layers'
    relative logits are zero beyond their extent of 1,024)"""
    from vllm.models.inkling.nvidia.ops.fa4_rel_attention import bucket_max_seqlen_q
    from vllm.models.inkling2.ops import attention as OA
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
    qs_max = min(Q_SUB, 1152)                           # the dummy keys must lie in the bias's last 10 key blocks
    cols = rel_logits.shape[2]
    dev = q.device
    P = (-(-CAP_TOKENS // N) * N - (qs_max + N)) // 128 * 128       # piece keys; dummy pages fit in the scratch too
    for a in range(0, st, P):
        b = min(st, a + P)
        npg = (b - a) // N
        scratch = SCRATCH.get(npg + 1, N, H, C, kv.device)
        widen(kv, md1.block_table[0, a // N:a // N + npg].contiguous(), 0, scratch)
        for q0 in range(0, ql, qs_max):
            q1 = min(ql, q0 + qs_max)
            qs = q1 - q0
            nd = -(-qs // N)                                         # dummy pages: scratch page 0 (zeros)
            pt = torch.zeros(1, npg + nd, dtype=torch.int32, device=dev)
            pt[0, :npg] = torch.arange(1, npg + 1, dtype=torch.int32, device=dev)
            o_p = torch.empty(qs, HQ, D, dtype=torch.float32, device=dev)
            l_p = torch.empty(HQ, qs, dtype=torch.float32, device=dev)
            sp, sc = OA.plan_attention(False, np.array([qs]), np.array([b - a + qs]), HQ, H)
            OA._INKLING2_FA4_REL_ATTENTION_KERNEL(
                q[q0:q1], scratch[..., :D], scratch[..., D:], block_table=pt,
                cache_seqlens=torch.tensor([b - a + qs], dtype=torch.int32, device=dev),
                cu_seqlens_q=torch.tensor([0, qs], dtype=torch.int32, device=dev),
                max_seqlen_q=bucket_max_seqlen_q(qs), softmax_scale=self.scaling, window_size=(-1, -1),
                sheared_bias=_far_bias(qs, HQ, cols, dev), num_splits=sp, use_scheduler=sc, out=o_p, lse=l_p)
            # merge (out, lse) with the piece's (o_p, l_p), in place
            lo_ = lse[:, q0:q1]
            m = torch.maximum(lo_, l_p)
            m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
            w0 = torch.exp(lo_ - m)
            w1 = torch.exp(l_p - m)
            tot = w0 + w1
            out[q0:q1].mul_((w0 / tot).t()[:, :, None]).add_(o_p.mul_((w1 / tot).t()[:, :, None]))
            lse[:, q0:q1] = m + torch.log(tot)
