"""INK2_PLAN_STEP (default 32): an eager prompt call's expert-GEMM plan rounds its tile count up to a multiple of this
many tiles, so that new call sizes do not compile the routing kernel again.

The image's MoE route kernel (_route_tokens_kernel, launched by its route() and by ink2/stage.py's route_into) takes
the plan's tile count as a compile-time constant (MAX_CTAS). For a call of more than 4,096 tokens that count is
E + (top-k x tokens - E) // 256 (E: the part's expert count), a new value every 32 tokens. Calls inside the CUDA
graphs have their sizes compiled at capture and 16,384 tokens at warm-up, but every other eager size compiles the
kernel the first time it occurs (once per size and state directory, about 0.5-1.3 s: a prompt whose last chunk has
8,193-16,383 tokens, e.g. 30,000 = 16,384 + 13,616 tokens, waits that long once).

The count is an upper bound, nothing more: the route kernel writes the tiles it fills and their number, the expert
GEMMs and the activation read that number first and skip the tiles past it, and every kernel of a call finds the
layout's metadata at the offsets of one plan object. Rounded up to 32 tiles (1,024 tokens of a call), the eager
sizes between 8,192 and 16,384 tokens share 8 plans per expert count. The rounded count is capped at the plan of the
largest call the server makes, so no buffer grows beyond what vLLM profiled and what ink2/stage.py keeps; calls of
up to INK2_PLAN_MIN tokens (8,192: the CUDA graphs' sizes) keep their plans. The same tiles are computed in the same
order: the outputs are the same bit for bit.

Measured (gb300, one boot, the rounding switched at run time): prompt log-probabilities and top tokens of 25,000-,
30,000- and 41,000-token prompts (last chunks of 8,616 / 13,616 / 8,232 tokens) and 24 greedy tokens after a
158,511-token prompt identical with the image's plans and with rounded ones; 10 prompt lengths new to the process
took 0.41 s longer on first use with the image's plans (8 of 10 stalled), 0.11 s with rounded ones (2 of 10: the first
use of a step); warm, the same times (lil-bench's 32K / 128K prompts 26,719 / 22,628 tokens per second).

  INK2_PLAN_STEP (32)   tiles per step of the rounded count; 0: the image's plans
  INK2_PLAN_MIN (8192)  calls of more tokens than this are rounded
"""
import functools
import os
import sys

STEP = int(os.environ.get("INK2_PLAN_STEP", "32") or 0)
MIN_T = int(os.environ.get("INK2_PLAN_MIN", "8192"))
_S = {"on": STEP > 0, "max_t": None, "said": False}
_LOG = lambda m: sys.stderr.write(f"INK2_PLAN {m}\n")


def _max_t():
    """the largest call the server makes, as ink2/stage.py recorded it while the model was built (INK2_PLAN_MAX
    overrides); None if unknown (staging off): then nothing is rounded"""
    if not _S["max_t"]:
        t = int(os.environ.get("INK2_PLAN_MAX", "0") or 0)
        if not t:
            try:
                from ink2 import stage
                t = int(stage._S.get("max_t") or 0)
            except Exception:  # noqa: BLE001
                t = 0
        _S["max_t"] = t
    return _S["max_t"] or None


def rounded(inner, tokens, topk, num_experts, nvfp4, shapes, tile=None):
    """the plan of `inner` (the image's expert_plan) with its tile count rounded up, or inner's own plan"""
    plan = inner(tokens, topk, num_experts, nvfp4, shapes, tile)
    if not _S["on"] or tokens <= MIN_T:
        return plan
    top_t = _max_t()
    if top_t is None or tokens > top_t:
        return plan
    return _round(inner, plan, top_t, topk, num_experts, nvfp4, shapes, tile)


@functools.cache
def _round(inner, plan, top_t, topk, num_experts, nvfp4, shapes, tile):
    top = inner(top_t, topk, num_experts, nvfp4, shapes, tile)
    m = min(top.max_ctas, -(-plan.max_ctas // STEP) * STEP)
    if top.tile != plan.tile or m <= plan.max_ctas:
        return plan
    from vllm.models.inkling2.ops import trtllm_bmm as tb
    for index, (n, k) in zip(plan.kernels, shapes):           # (the image's plan asserts a GEMM workspace of 0)
        if tb._module()[0].bmm_workspace_size(nvfp4, plan.tile, index, n, k, num_experts, m) != 0:
            return plan
    if not _S["said"]:
        _S["said"] = True
        _LOG(f"on: eager calls of more than {MIN_T} tokens round their tile count up to a multiple of {STEP} "
             f"(capped at the {top_t}-token plan; INK2_PLAN_STEP={STEP})")
    return tb.ExpertPlan(plan.tile, m, plan.kernels)


def install():
    if STEP <= 0:
        return
    from vllm.models.inkling2.ops import trtllm_bmm as tb
    inner = tb.expert_plan
    if getattr(inner, "_ink2_plan", False):
        return

    def expert_plan(tokens, topk, num_experts, nvfp4, shapes, tile=None):
        return rounded(inner, tokens, topk, num_experts, nvfp4, shapes, tile)
    expert_plan._ink2_plan = True
    tb.expert_plan = expert_plan
    # (modules that imported the function by name before this ran)
    for name in ("vllm.models.inkling2.moe", "ink2.split"):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "expert_plan", None) is inner:
            mod.expert_plan = expert_plan
