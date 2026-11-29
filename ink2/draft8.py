"""INK2_DRAFT_FP8=1 (experiment): the DSpark drafter's dense layers in FP8 E4M3.

The drafter (vllm/models/inkling2/dspark.py: 5 dense layers, MLP width 18,432) multiplies by its bf16 weights through the
image's `linear(x, weight)` (ops/linear.py), about 3.3 GB read per decode step. Speculative decoding keeps the target's
distribution exact whatever the drafter computes, so a cheaper drafter can only change how many drafts are accepted.
At load each of the drafter's linear weights (qkv_proj, kv_proj_ctx, o_proj, gate_up_proj, down_proj; not the shared LM
head) gets an FP8 copy with one scale per output row (amax / 448) and its bf16 storage is freed (~1.6 GB back to the KV
cache). `dspark.linear` is replaced by a function that runs those weights as FP8 GEMMs: each input row is quantized
with its own scale (amax / 448, one kernel) and torch._scaled_mm applies both scale vectors (rowwise scaling); weights
without an FP8 copy take the image's path. The drafter always runs a whole block (8 positions) per request, so a decode
step at 8 requests is already 64 rows: every call takes the FP8 path unless INK2_DRAFT_FP8_MAX is set, above which a
call dequantizes the weights on the fly (a debugging aid; the 32-row default of the first version sent every decode
step above one request there and cost a third of the speed at 8-16 requests)."""
import os
import sys

import torch

from vllm.triton_utils import tl, triton

ENABLE = os.environ.get("INK2_DRAFT_FP8", "0") == "1"
MAX_ROWS = int(os.environ.get("INK2_DRAFT_FP8_MAX", str(1 << 30)))
_LOG = lambda m: sys.stderr.write(f"INK2_DRAFT_FP8 {m}\n")
_NAMES = ("qkv_proj", "kv_proj_ctx", "o_proj", "gate_up_proj", "down_proj")


@triton.jit
def _rowquant_kernel(X, Y, S, K, BLOCK: tl.constexpr):
    """one program per row: amax over the row, Y = clamp(x / (amax / 448)), S = amax / 448"""
    tl.extra.cuda.gdc_wait()
    r = tl.program_id(0).to(tl.int64)
    amax = tl.zeros((BLOCK,), tl.float32)
    for c in tl.range(0, K, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        x = tl.load(X + r * K + offs, offs < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(x))
    s = tl.maximum(tl.max(amax, 0), 1e-12) / 448.0
    inv = 1.0 / s
    for c in tl.range(0, K, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        m = offs < K
        x = tl.load(X + r * K + offs, m, other=0.0).to(tl.float32)
        tl.store(Y + r * K + offs, tl.clamp(x * inv, -448.0, 448.0).to(tl.float8e4nv), m)
    tl.store(S + r, s)


def _rowquant(x):
    x = x.contiguous()
    M, K = x.shape
    y = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    _rowquant_kernel[(M,)](x, y, s, K, BLOCK=2048, num_warps=8, launch_pdl=True)
    return y, s


def _convert(param):
    """FP8 copy of a [N, K] bf16 weight with per-row scales; the bf16 storage freed"""
    w = param.data
    if w.dtype != torch.bfloat16 or w.dim() != 2 or w.numel() == 0:
        return False
    N, K = w.shape
    w8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=w.device)
    sw = torch.empty((1, N), dtype=torch.float32, device=w.device)
    for r0 in range(0, N, 4096):                         # in slices: no fp32 copy of the whole matrix
        blk = w[r0:r0 + 4096].float()
        s = blk.abs().amax(1).clamp_min(1e-12) / 448.0
        w8[r0:r0 + 4096] = (blk / s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sw[0, r0:r0 + 4096] = s
    object.__setattr__(param, "_ink2_fp8", (w8.t(), sw, (N, K)))   # column-major B for _scaled_mm
    param.data = torch.empty(0, dtype=w.dtype, device=w.device)
    return True


def _fp8_linear(orig):
    def linear(x, weight, out=None):
        f = getattr(weight, "_ink2_fp8", None)
        if f is None:
            return orig(x, weight, out=out) if out is not None else orig(x, weight)
        w8t, sw, (N, K) = f
        if x.shape[0] > MAX_ROWS:                          # debugging aid: dequantize on the fly
            w = (w8t.t().float() * sw.t()).to(torch.bfloat16)
            y = torch.nn.functional.linear(x, w)
            return out.copy_(y) if out is not None else y
        x8, sx = _rowquant(x.reshape(-1, K))
        y = torch._scaled_mm(x8, w8t, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
        y = y.reshape(*x.shape[:-1], N)
        return out.copy_(y) if out is not None else y
    return linear


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import dspark as D
    D.linear = _fp8_linear(D.linear)
    orig_load = D.Inkling2DSparkModel.load_weights

    def load_weights(self, weights, *a, **kw):
        out = orig_load(self, weights, *a, **kw)
        n, freed = 0, 0
        for name, mod in self.named_modules():
            for attr in _NAMES:
                lin = getattr(mod, attr, None)
                p = getattr(lin, "weight", None) if lin is not None else None
                if isinstance(p, torch.nn.Parameter) and not hasattr(p, "_ink2_fp8"):
                    size = p.numel() * p.element_size()
                    if _convert(p):
                        n += 1
                        freed += size // 2
        torch.cuda.empty_cache()
        _LOG(f"{n} drafter weights in FP8 (per-row scales), {freed / 2**30:.2f} GiB freed")
        return out
    D.Inkling2DSparkModel.load_weights = load_weights
