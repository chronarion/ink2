"""INK2_ATTN_SUB=<rows> (default 4096; 0: off): a prompt chunk's attention computes its relative logits and its FA4
output for at most this many query rows at a time.

The image's attention step allocates, per call, the relative logits of every query row sheared for FA4
([rows + 128, 48 heads, 1,280] bf16: 1,935 MiB at a 16,384-token chunk) and FA4's fp32 output (384 MiB), and both are
alive at the forward's memory peak (which vLLM keeps free beside the KV cache, plus 3/4 of it as a margin). Here a
call with more prompt rows than INK2_ATTN_SUB runs:
  - the image's attention prologue over all rows with its relative-logit programs left out (the same kernel launched
    on the K / V and q blocks of its grid: the keys and values stored, q clipped, exactly as before);
  - per piece of at most INK2_ATTN_SUB rows: the relative logits of the piece's rows (the prologue's own device
    function qr_clip_rel_tokens in a kernel of its own, same arguments: the same values in the same sheared columns),
    one FA4 call over the piece, and the gate and sink on its output.
Pieces split a request only at a multiple of 128 rows from its first row, so every FA4 tile holds the rows it holds
in the whole call and reads the same keys: each row's output is the one the whole call computes (decode rows of a
mixed batch take their relative logits the same way, then the image's decode kernel). The split plan of the whole
call is kept for every piece; calls whose plan splits the keys (FA4 splits a request's keys by its own key count, so a
piece would split them elsewhere: full-attention calls of up to 5,461 prompt rows) run whole, and so does such a
request when the 8-bit cache reads requests one by one. With the 8-bit KV cache the pages are widened into the prompt
scratch once per call (ink2/kv8prompt.py), not per piece.

INK2_ATTN_PRO=own (default; image: the image's kernels): the prologue's parts as kernels of their own. The image runs
the K / V convolutions and store, the q clip, the r clip and the relative logits as programs of one kernel, and that
kernel reserves the GPU's tensor memory (its relative logits are tensor-core products through it), so each processor
runs one of its programs at a time: 262,144 of them for a 16,384-token chunk, most of which never touch tensor
memory. Here the K / V programs are a kernel without it (ink2/kvtile.py: the image's own tile function), q and r are
clipped once per call by the image's own clip function, and the relative logits of a piece come from one kernel
whose products stay in registers (ink2/relrows.py). The same bytes in the KV cache and the conv state, the same
clipped q and the same relative logits (tools/test_attn_pro.py), so the step's output is unchanged; a 16,384-token
chunk's prologue and relative logits take 1.1 ms per layer instead of 3.0. With it, prompt calls of at least
INK2_ATTN_PRO_MIN rows (1,024) that are too small to be cut in pieces take this path as one piece.
INK2_ATTN_INPLACE=1 (default): these kernels clip q and r where they lie in the projection's output (its q and r
columns are read by nothing else; FA4 reads a row-strided q, the few decode rows of a mixed call are handed to their
kernel as one block), so the call allocates neither the clipped q ([rows, 48, 128] bf16: 192 MiB at a 16,384-token
chunk, alive at the forward's memory peak) nor a clipped r; 0: tensors of their own, as the image's step has them.

vLLM's memory profile run (no attention metadata: the attention is skipped) allocates the same per-piece buffers, so
the peak it measures is the one a real chunk reaches. No call is split, the profile run's included, without the block
of ink2/arena.py (the prologue's unused relative-logit output is a view of it) or when the 8-bit cache's prompt scratch
is shorter than the context (such calls are read in pieces of the scratch, whole)."""
import functools
import inspect
import os
import sys

import numpy as np
import torch

from vllm.models.inkling2.ops.norm import qr_clip_rel_tokens
from vllm.triton_utils import tl, triton

SUB = int(os.environ.get("INK2_ATTN_SUB", "4096") or 0)
PRO = os.environ.get("INK2_ATTN_PRO", "own")
if PRO not in ("own", "image"):
    raise ValueError(f"INK2_ATTN_PRO is own or image, not {PRO!r}")
OWN = PRO == "own"
PRO_MIN = int(os.environ.get("INK2_ATTN_PRO_MIN", "1024"))      # prompt rows from which a whole call takes the own path
# INK2_ATTN_INPLACE=1 (default, with the own kernels): q and r are clipped where they lie in the projection's output
INPLACE = os.environ.get("INK2_ATTN_INPLACE", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_ATTN_SUB {m}\n")
_S = {"on": False, "kernel": None}


@triton.jit(do_not_specialize=["T", "row0"])
def _rel_rows_kernel(Q, R, QScale, RScale, Tau, RelProj, QOut, RelOut, SeqIdx, CuSeqlensQ, SeqLens, T, row0,
                     stride_q, stride_r, clip_threshold, rel_threshold, clip_eps, HQ: tl.constexpr, D: tl.constexpr,
                     D_REL: tl.constexpr, E: tl.constexpr, SHIFT_W: tl.constexpr, HAS_TAU: tl.constexpr,
                     BLOCK_HQ: tl.constexpr, BLOCK_E: tl.constexpr):
    """the prologue's relative-logit program for token row0 + program_id(0) and column block program_id(1), written
    at row program_id(0) of RelOut. The call's row count and first row are not specialized on (Triton would compile
    a kernel per argument class, at the first request that hits one): one kernel per layer type, which the start-up's
    KV-sizing step (a split 16,384-token chunk through every layer) compiles before the server is ready."""
    t = row0 + tl.program_id(0)
    out = RelOut - row0 * (HQ * (E + 256))
    qr_clip_rel_tokens(t, 1, tl.program_id(1), T, Q, R, QScale, RScale, Tau, RelProj, QOut, out, SeqIdx, CuSeqlensQ,
                       SeqLens, stride_q, stride_r, clip_threshold, rel_threshold, clip_eps, HQ, D, D_REL, E, SHIFT_W,
                       HAS_TAU, BLOCK_HQ, BLOCK_E)


def _rel_rows(self, q, r, tau, md, seq_idx, rel, row0, n, rc=None):
    """rel[:n] <- the sheared relative logits of token rows [row0, row0 + n) of the call (the call's metadata, as the
    prologue computes them); rc: the call's clipped r (INK2_ATTN_PRO=own: ink2/relrows.py's kernel)"""
    if n <= 0:
        return
    if rc is not None:
        from ink2 import relrows
        tab = getattr(self, "_ink2_rel_tab", None)
        if tab is None:                 # (a layer that was not loaded through the model: tests)
            tab = relrows.table(self.rel_proj_shifted)
            object.__setattr__(self, "_ink2_rel_tab", tab)
        relrows.rel_rows(rc, tab, seq_idx, md.query_start_loc, md.seq_lens, rel, row0, n, self.is_local)
        return
    from vllm.models.inkling2.ops import sconv as SC
    T = q.shape[0]
    rel_proj = self.rel_proj_shifted
    extent = rel_proj.shape[2] - SC._SHIFT_PAD
    block_e = min(extent, 256)
    r3 = r.view(T, self.num_heads, self.d_rel)
    _rel_rows_kernel[(n, (extent + 256) // block_e)](
        q, r3, self.q_scale, self.r_scale, tau if tau is not None else self.q_scale, rel_proj, q, rel, seq_idx,
        md.query_start_loc, md.seq_lens, T, row0, q.stride(0), r3.stride(0), self.qk_clip, self.rel_clip, 1e-6,
        HQ=self.num_heads, D=self.head_dim, D_REL=self.d_rel, E=extent, SHIFT_W=rel_proj.shape[2],
        HAS_TAU=tau is not None, BLOCK_HQ=max(triton.next_power_of_2(self.num_heads), 16), BLOCK_E=block_e,
        num_warps=4, enable_fp_fusion=False)


def _pieces(qls, sub):
    """the FA4 calls of a prompt step: lists of (request, first row, rows) with at most `sub` rows per call; a request
    is cut only at a multiple of 128 rows from its first row"""
    calls, cur, room = [], [], sub
    for i, ql in enumerate(qls):
        off = 0
        while off < ql:
            take = ql - off
            if take > room:
                take = room // 128 * 128
                if take == 0:
                    calls.append(cur)
                    cur, room = [], sub
                    continue
            cur.append((i, off, take))
            off += take
            room -= take
            if room < 128:
                calls.append(cur)
                cur, room = [], sub
    if cur:
        calls.append(cur)
    return calls


class _GridZ:
    """the prologue kernel with the third grid dimension cut to `z` (its K / V and q programs, not the relative-logit
    ones)"""

    def __init__(self, kernel, z):
        self.kernel, self.z = kernel, z

    def __getitem__(self, grid):
        return self.kernel[(grid[0], grid[1], self.z)]


def _prologue_kv_q(self, A, SC, positions, q, r, k, v, k_dynamic, v_dynamic, tau, md, conv_md, clipped_q, num_tokens,
                   blk, rc=None):
    """the image's attention_prologue (the keys and values stored, q clipped) without its relative logits; with rc
    (INK2_ATTN_PRO=own) as kernels of their own, and r clipped into rc"""
    if rc is not None:
        from ink2 import kvtile, relrows
        key_cache, value_cache = self._split_kv_cache()
        kvtile.kv_store(k, v, self.k_sconv.conv_weight, self.v_sconv.conv_weight, k_dynamic, v_dynamic,
                        self.conv_state.kv_cache, positions, conv_md.block_table, conv_md.seq_idx, conv_md.slot_mapping,
                        conv_md.query_start, key_cache, value_cache, md.slot_mapping, clip_threshold=self.qk_clip,
                        norm_eps=self.eps)
        relrows.clip_qr(q, r.view(num_tokens, self.num_heads, self.d_rel), self.q_scale, self.r_scale, tau,
                        self.qk_clip, self.rel_clip, clipped_q, rc)      # (in place where clipped_q is q, rc is r)
        return
    E_PAD = self.rel_extent + 256
    need = (num_tokens + 128) * self.num_heads * E_PAD * 2
    # the relative-logit output the prologue's checks want: never written by the programs that run, so any memory of
    # that size does (the shared block)
    fake = blk[:need].view(torch.bfloat16).view(num_tokens + 128, self.num_heads, E_PAD)
    key_cache, value_cache = self._split_kv_cache()
    real = SC._attn_prologue_kernel
    SC._attn_prologue_kernel = _GridZ(real, 3)
    try:
        A.attention_prologue(
            q, r.view(num_tokens, self.num_heads, self.d_rel), k, v, self.q_scale, self.r_scale, tau,
            self.rel_proj_shifted, self.k_sconv.conv_weight, self.v_sconv.conv_weight, k_dynamic, v_dynamic,
            self.conv_state.kv_cache, positions, conv_md.block_table, conv_md.seq_idx, conv_md.slot_mapping,
            conv_md.query_start, key_cache, value_cache, md.slot_mapping, clipped_q, fake, md.query_start_loc,
            md.seq_lens, clip_threshold=self.qk_clip, rel_threshold=self.rel_clip, norm_eps=self.eps)
    finally:
        SC._attn_prologue_kernel = real


def _sub_md(md, num_decodes, call, qls, seqs, block_table, dev):
    """metadata of one FA4 call over the pieces `call` of the prefill requests (their rows of `block_table` follow
    num_decodes)"""
    from ink2 import kv8
    lens = [n for _, _, n in call]
    seq = [seqs[i] - qls[i] + off + n for i, off, n in call]
    rows = [num_decodes + i for i, _, _ in call]           # (consecutive: the pieces are in request order)
    assert rows == list(range(rows[0], rows[-1] + 1))
    host = np.array([0] + list(np.cumsum(lens)) + seq, dtype=np.int32)
    dvc = torch.from_numpy(host).to(dev, non_blocking=True)
    cu, sl = dvc[:len(call) + 1], dvc[len(call) + 1:]
    T = int(sum(lens))
    return kv8.dataclasses.replace(
        md, num_actual_tokens=T, max_query_len=max(lens), max_seq_len=max(seq),
        query_start_loc=cu.to(md.query_start_loc.dtype), seq_lens=sl.to(md.seq_lens.dtype),
        block_table=block_table[rows[0]:rows[-1] + 1],
        seq_lens_cpu=np.array(seq, dtype=np.int64), query_lens_cpu=np.array(lens, dtype=np.int64),
        num_decode_tokens=0, num_decode_reqs=0, num_prefill_reqs=len(call), num_prefill_tokens=T)


def _off_reason():
    """why no call can be split here: with the 8-bit cache, a context longer than the prompt scratch is read in pieces
    of its own (ink2/kv8prompt.py) and its calls run whole, so the profile run must measure them whole too. Decided
    once, while the model is built (vLLM's config is current then; it is not during every later step, e.g. kernel
    tuning), for the profile run and every later call alike."""
    from ink2 import kv8, kv8prompt
    if not kv8.ENABLE:
        return None
    try:
        from vllm.config import get_current_vllm_config
        maxlen = int(get_current_vllm_config().model_config.max_model_len)
    except Exception:  # noqa: BLE001
        return "the maximum context length is not known"
    if kv8prompt.CAP_TOKENS < maxlen:
        return (f"INK2_KV8_PROMPT_TOKENS ({kv8prompt.CAP_TOKENS}) is below the maximum context length ({maxlen}): "
                f"longer contexts are read in pieces of the scratch, whole")
    return None


def _decide():
    """_off_reason, once"""
    _S["off"] = _off_reason()
    if _S["off"]:
        _LOG(f"off: {_S['off']}")


def _whole(reason):
    """a call of more than INK2_ATTN_SUB rows runs whole: said once per reason"""
    seen = _S.setdefault("whole", set())
    key = reason.split(":")[0]
    if key not in seen:
        seen.add(key)
        _LOG(f"a call runs whole: {reason}")
    return False


def _split(self, raw, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output):
    """Inkling2Attention._attention (the image's) with the prompt rows in pieces; False when the call is not split
    (the caller runs the image's step)"""
    from vllm.models.inkling2 import attention as A
    from vllm.models.inkling2.ops import sconv as SC
    from ink2 import arena
    num_tokens = q.shape[0]
    H, D, E_PAD = self.num_heads, self.head_dim, self.rel_extent + 256
    if "off" not in _S:
        _decide()
    if _S["off"]:
        return False
    # the prologue's relative-logit output must exist (it is not written): a view of the shared block, which is
    # allocated at load; without it no call is split (vLLM's profile run included, so that it measures what serves)
    # (INK2_ATTN_PRO=own has no such output: its relative logits are written per piece)
    blk = arena._A["buf"] if arena.ENABLE else None
    if not OWN and (blk is None or blk.numel() < (num_tokens + 128) * H * E_PAD * 2):
        return _whole(f"no shared block of {(num_tokens + 128) * H * E_PAD * 2 / 2**20:.0f} MiB")
    attn_metadata = A.get_forward_context().attn_metadata
    md = None
    if isinstance(attn_metadata, dict) and self.kv_cache.numel() > 0:
        md = attn_metadata[self.prefix]
    num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
    groups = None
    if md is not None:
        num_decodes, num_decode_tokens, decode_splits = self._plan_decode(md, num_tokens)
        nt = md.num_actual_tokens - num_decode_tokens    # prompt rows (the rest of the call up to num_tokens: padding)
        if nt <= SUB and not (OWN and nt >= PRO_MIN):
            return False                                 # (with the own kernels a smaller prompt call is one piece)
        num_reqs = md.seq_lens.shape[0]
        qls = [int(x) for x in md.query_lens_cpu[num_decodes:num_reqs]]
        seqs = [int(x) for x in md.seq_lens_cpu[num_decodes:num_reqs]]
        if sum(qls) != nt:
            return _whole(f"prompt rows {nt} ({num_tokens} in the call, {md.num_actual_tokens} actual, "
                          f"{num_decode_tokens} of {num_decodes} decode requests) but the requests' query lengths "
                          f"add up to {sum(qls)} ({len(md.query_lens_cpu)} lengths, {num_reqs} requests)")
        # the whole call's FA4 plan, as the image computes it: one key split only (FA4 splits a request's keys by its
        # own key count, so pieces with fewer keys would split them elsewhere: such calls, of up to 5,461 prompt rows
        # in a full-attention layer, run whole)
        plan = A.plan_attention(self.is_local, md.query_lens_cpu[num_decodes:], md.seq_lens_cpu[num_decodes:], H,
                                self.num_kv_heads)
        if plan[0] != 1:
            return _whole(f"FA4 splits the keys ({plan[0]} splits for {nt} prompt rows)")
        if self.kv_cache.dtype == torch.uint8:
            from ink2 import kv8prompt
            reqs = kv8prompt._ranges(self, md, num_decodes, num_reqs)
            cap = -(-kv8prompt.CAP_TOKENS // self.kv_cache.shape[2])
            if any(x[4] - x[3] > cap for x in reqs):
                return _whole("a request's context exceeds the prompt scratch")    # (ink2/kv8prompt.py's pieces)
            if sum(x[4] - x[3] for x in reqs) <= cap:
                groups = [(list(range(len(reqs))), _pieces(qls, SUB), plan)]
            else:
                # request by request, as ink2/kv8prompt.py does then (each request's pages alone in the scratch, its
                # own FA4 plan); a request whose plan splits its keys runs whole
                groups = []
                for i in range(len(reqs)):
                    if qls[i] == 0:
                        continue
                    p_i = A.plan_attention(self.is_local, np.array([qls[i]]), np.array([seqs[i]]), H,
                                           self.num_kv_heads)
                    cs = ([[(i, off, n) for _, off, n in c] for c in _pieces([qls[i]], SUB)] if p_i[0] == 1
                          else [[(i, 0, qls[i])]])
                    groups.append(([i], cs, p_i))
        else:
            groups = [(None, _pieces(qls, SUB), plan)]
    else:
        nt = num_tokens
        if nt <= SUB:
            return False
    q = q.view(num_tokens, H, D)
    # rows of the largest call (a call that is cut holds up to SUB rows; one that is not, its own)
    most = max(([SUB] if nt > SUB else []) + [sum(x[2] for x in c) for g in (groups or []) for c in g[1]])
    # INK2_ATTN_PRO=own: the clipped q and r take the places of q and r in the projection's output (nothing reads the
    # projected q or r again, and FA4 reads a row-strided q): no tensor for either. A tensor of its own for q if its
    # rows do not start at multiples of 16 bytes (FA4's loads), for r if a relative-logit program could not read r
    # where it lies.
    clipped_q, rc = None, None
    if OWN and INPLACE:
        from ink2 import relrows
        if q.data_ptr() % 16 == 0 and (q.stride(0) * q.element_size()) % 16 == 0:
            clipped_q = q
        rc = r.view(num_tokens, H, self.d_rel)
        if not relrows.reads_inside(rc, num_tokens):
            rc = None
    if clipped_q is None:
        clipped_q = q.new_empty(q.shape)
    if OWN and rc is None:
        rc = q.new_empty((num_tokens + 2, H, self.d_rel))
    rel = q.new_empty((most + 128, H, E_PAD))
    out_buf = q.new_empty((most, H, D), dtype=torch.float32)
    lse_buf = q.new_empty((most * H,), dtype=torch.float32)

    def finish(a, n, zero):
        """the gate and sink on the piece's FA4 output, into output rows [a, a + n) of the prompt part"""
        o, l = out_buf[:n], lse_buf[:H * n].view(H, n)
        if zero:
            o.zero_()
            l.zero_()
        b = num_decode_tokens + a
        A.gate_sink(o, gate[b:b + n], l.t(), sinks[b:b + n], output[b:b + n])

    if md is None:
        # vLLM's memory profile run (the attention is skipped: zeros, as the image does) with the same buffers
        for a in range(0, nt, SUB):
            finish(a, min(SUB, nt - a), True)
        return True
    conv_md = A.conv_metadata(self.conv_state)
    _prologue_kv_q(self, A, SC, positions, q, r, k, v, k_dynamic, v_dynamic, tau, md, conv_md, clipped_q, num_tokens,
                   blk, rc)
    if decode_splits:
        _rel_rows(self, q, r, tau, md, conv_md.seq_idx, rel, 0, num_decode_tokens, rc)
        dq = clipped_q[:num_decode_tokens]              # (the decode kernel takes its few rows as one block)
        self._decode_attention(md, dq if dq.is_contiguous() else dq.contiguous(), rel, gate[:num_decode_tokens],
                               sinks[:num_decode_tokens], output[:num_decode_tokens], decode_splits, num_decodes)
    starts = np.concatenate([[0], np.cumsum(qls)])
    kv = self.kv_cache
    try:
        for rows, calls, (num_splits, use_scheduler) in groups:
            table, fa4 = md.block_table, type(self)._fa4_attention
            if rows is not None:
                from ink2 import kv8prompt
                self.kv_cache = kv                              # (widened() reads the layer's own 8-bit cache)
                self.kv_cache, table = kv8prompt.widened(self, md, num_decodes, reqs, rows)
                fa4 = kv8prompt.ORIG_FA4
            for call in calls:
                i0, off0, _ = call[0]
                a = int(starts[i0]) + off0                      # the call's first prompt row
                n = sum(x[2] for x in call)
                _rel_rows(self, q, r, tau, md, conv_md.seq_idx, rel, num_decode_tokens + a, n, rc)
                sub = _sub_md(md, num_decodes, call, qls, seqs, table, q.device)
                fa4(self, sub, clipped_q[num_decode_tokens + a:num_decode_tokens + a + n], rel, out_buf[:n],
                    lse_buf[:H * n].view(H, n), num_splits, use_scheduler, 0)
                finish(a, n, False)
    finally:
        self.kv_cache = kv
    pad = num_tokens - num_decode_tokens - nt
    for a in range(nt, nt + pad, most):                 # CUDA-graph padding rows: zeros, as the image
        finish(a, min(most, nt + pad - a), True)
    return True


def install():
    """before ink2/stage.py wraps the attention step (it wraps what it finds)"""
    if SUB <= 0:
        return
    if SUB % 128:
        raise ValueError(f"INK2_ATTN_SUB is a multiple of 128 rows (or 0), not {SUB}")
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.models.inkling2 import attention as A
    from vllm.models.inkling2.ops import sconv as SC
    try:
        src_w = inspect.getsource(SC.attention_prologue)
        k = SC._attn_prologue_kernel
        src_k = inspect.getsource(getattr(k, "fn", k))
        src_a = inspect.getsource(A.Inkling2Attention._attention.__wrapped__)
    except (OSError, TypeError, AttributeError) as e:
        _LOG(f"off: the image's attention sources are not readable ({e!r})")
        return
    want = ("3 + (extent + 256) // block_e" in src_w and "tl.program_id(2) >= 2" in src_k
            and "tl.program_id(2) - 3" in src_k and "rel_logits = q.new_empty(" in src_a
            and "self._fa4_attention(" in src_a and "gate_sink(" in src_a)
    if not want:
        _LOG("off: the image's attention prologue or attention step is not the one this module splits")
        return
    raw = A.Inkling2Attention._attention.__wrapped__

    @functools.wraps(raw)
    def _attention(self, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output):
        if (q.shape[0] > SUB or (OWN and q.shape[0] >= PRO_MIN)) and _split(
                self, raw, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output):
            return None
        return raw(self, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output)
    A.Inkling2Attention._attention = eager_break_during_capture(_attention)
    orig_init = A.Inkling2Attention.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if "off" not in _S:
            _decide()
    A.Inkling2Attention.__init__ = __init__
    # the shared block at load (the 8-bit KV cache's hook, ink2/kv8.py, makes it with its scratch; else here), so that
    # vLLM's profile run already splits as serving does
    from ink2 import arena, kv8
    orig_pw = A.Inkling2Attention.process_weights_after_loading

    def process_weights_after_loading(self):
        orig_pw(self)
        if arena.ENABLE and not kv8.ENABLE and arena._A["buf"] is None:
            arena.get(self.q_scale.device)
        if OWN:
            # the layer's projection table as ink2/relrows.py's kernel reads it (49 KB), made now: nothing is
            # allocated for the first time in a step
            from ink2 import relrows
            object.__setattr__(self, "_ink2_rel_tab", relrows.table(self.rel_proj_shifted))
    A.Inkling2Attention.process_weights_after_loading = process_weights_after_loading
    _S["on"] = True
    _LOG(f"on: prompt attention in pieces of up to {SUB} query rows"
         + (f"; the K / V store, the q and r clips and the relative logits as kernels of their own, prompt calls from "
            f"{PRO_MIN} rows (INK2_ATTN_PRO=own)" if OWN else "; the image's prologue kernel (INK2_ATTN_PRO=image)"))
