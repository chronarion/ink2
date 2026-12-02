"""INK2_QKVR_FP8=1 (default in the fast profile, ink2.sh): the attention's input projection (qkvr) in FP8 E4M3 on cuBLAS,
every call size.

At load (process_weights_after_loading) each layer's bf16 qkvr weight (local layers [15152, 4608]; full-attention layers
the q side, k and v rows) becomes one FP8 copy with one scale per matrix (amax / 448) and the bf16 weight is freed: the
layer's projection weights shrink from 139.6 to 69.8 MB (3.3 GB over the model, back to the KV cache). Every call
quantizes its input with a fixed scale and runs FlashInfer's mm_fp8 (cuBLAS, per-tensor scales). The inputs are RMSNorm
outputs (the attention-residual mix or, in layer 0, the norm), so every element is at most sqrt(hidden) * max |norm
weight| of its input's norm: that bound / 448 as the scale never saturates and keeps ordinary values in E4M3's normal
range. Measured 2026-11-14: projection 26.5 -> 14.6 us at one row (cold, quantize included); output error 3.8% vs fp32
(bf16: 0.16%); KLD vs the MXFP8 teacher 0.02130 against 0.02110 for the bf16 control (paired +0.0002, inside the
noise), with every prompt chunk in FP8. The drafter (DSpark) keeps its own bf16 layers. INK2_QKVR_FP8_MAX: calls above
this many rows keep the bf16 path (default: none - the bf16 weight is gone).

INK2_QKVR_TACTIC=default (default) | tuned. mm_fp8's cuBLAS runner is a tunable one: FlashInfer's autotuner times the
cuBLASLt algorithms for each call size at the first start, keeps the winners in its cache (the state directory) and
runs them from then on. The algorithms add in different orders, so two state directories whose timing runs picked
differently computed different bits: greedy texts parted (8 of 12 prompts identical between two caches, 12-01) and a
near-tie after a 513K prompt fell the other way. `default` takes the autotuner out for this op: every call runs
cuBLAS's own choice for its shape (the runner's fallback), which does not depend on a timing run or on the cache.
`tuned` is 1.5's behaviour."""
import math
import os
import sys

import torch

from vllm.triton_utils import tl, triton

ENABLE = os.environ.get("INK2_QKVR_FP8", "0") == "1"
TACTIC = os.environ.get("INK2_QKVR_TACTIC", "default")
_LOG = lambda m: sys.stderr.write(f"INK2_QKVR_FP8 {m}\n")


@triton.jit
def _quant8_kernel(X, Y, inv_scale, n, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, m, other=0.0).to(tl.float32)
    y = tl.clamp(x * inv_scale, -448.0, 448.0)
    tl.store(Y + offs, y.to(tl.float8e4nv), m)


def _quant8(x, inv_scale):
    x = x.contiguous()
    y = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    n = x.numel()
    _quant8_kernel[(triton.cdiv(n, 2048),)](x, y, inv_scale, n, BLOCK=2048, num_warps=4, launch_pdl=True)
    return y


def _convert(self):
    """FP8 copy of qkvr (one scale), per-input scales from the input norms, bf16 weight freed"""
    norm = getattr(self, "_ink2_norm", None)
    weight = self.qkvr.weight
    if norm is None or weight.dtype != torch.bfloat16 or weight.numel() == 0:
        return
    w = weight.data
    sw = float(w.abs().amax().float().clamp_min(1e-12)) / 448.0
    w8 = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
    for r0 in range(0, w.shape[0], 2048):                 # in slices: no fp32 copy of the whole matrix
        w8[r0:r0 + 2048] = (w[r0:r0 + 2048].float() / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    nw = norm.weight.data.float()                          # [inputs, hidden]: q (and k, v for full layers)
    hidden = nw.shape[1]
    sx = [math.sqrt(hidden) * float(nw[i].abs().amax()) / 448.0 for i in range(nw.shape[0])]
    alpha = [torch.tensor([s * sw], dtype=torch.float32, device=w.device) for s in sx]
    object.__setattr__(self, "_ink2_fp8", (w8, alpha, [1.0 / s for s in sx]))
    weight.data = torch.empty(0, dtype=w.dtype, device=w.device)


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import attention as A
    from vllm.models.inkling2 import model as M
    max_rows = int(os.environ.get("INK2_QKVR_FP8_MAX", "0")) or None
    if TACTIC not in ("default", "tuned"):
        raise ValueError(f"INK2_QKVR_TACTIC is default or tuned, not {TACTIC!r}")
    from flashinfer.autotuner import autotune
    orig_layer_init = M.Inkling2DecoderLayer.__init__

    def layer_init(self, *a, **kw):
        orig_layer_init(self, *a, **kw)
        object.__setattr__(self.attn, "_ink2_norm", self.attn_norm)    # not a submodule (no second parameter name)
    M.Inkling2DecoderLayer.__init__ = layer_init
    orig_pwal = A.Inkling2Attention.process_weights_after_loading
    orig_project = A.Inkling2Attention._project

    def process_weights_after_loading(self):
        orig_pwal(self)
        if max_rows is None:
            _convert(self)

    def _project(self, x_q, x_k, x_v):
        fp8 = getattr(self, "_ink2_fp8", None)
        if fp8 is None and max_rows is not None and x_q.shape[0] <= max_rows:
            _convert_keep(self)
            fp8 = self._ink2_fp8
        if fp8 is None or (max_rows is not None and x_q.shape[0] > max_rows):
            return orig_project(self, x_q, x_k, x_v)
        from flashinfer import mm_fp8
        w8, alpha, inv = fp8

        def mm(x, rows, i):
            if TACTIC == "tuned":
                return mm_fp8(_quant8(x, inv[i]), w8[rows], alpha[i], torch.bfloat16, backend="cublas")
            # (Python runs when a step's CUDA graph is captured, not when it is replayed: the context costs nothing)
            with autotune(False, skip_ops={"fp8_gemm"}):
                return mm_fp8(_quant8(x, inv[i]), w8[rows], alpha[i], torch.bfloat16, backend="cublas")
        if self.is_local:
            return list(mm(x_q, slice(None), 0).split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = mm(x_q, slice(0, sum(self.q_side_splits)), 0)
        k = mm(x_k, slice(q_side, k_end), 1)
        v = mm(x_v, slice(k_end, k_end + kv_size), 2)
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    def _convert_keep(self):            # INK2_QKVR_FP8_MAX set: an FP8 copy beside the bf16 weight (experiments)
        w = self.qkvr.weight
        saved = w.data
        _convert(self)
        w.data = saved
    A.Inkling2Attention.process_weights_after_loading = process_weights_after_loading
    A.Inkling2Attention._project = _project
    _LOG(("input projection in FP8 (cuBLAS) for every call" if max_rows is None else
          f"input projection in FP8 for calls of up to {max_rows} rows (bf16 weight kept)")
         + ("; cuBLAS's own algorithm for every call size (no autotuned tactic)" if TACTIC == "default" else
            "; the algorithm per call size is FlashInfer's autotuned one (INK2_QKVR_TACTIC=tuned)"))
