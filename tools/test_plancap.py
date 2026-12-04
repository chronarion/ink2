"""Test of ink2/plancap.py without a GPU: the image's expert_plan (its formula and tile table, as a stand-in module)
wrapped by the rounding. Checked: calls of up to 8,192 tokens and the largest call keep the image's plans; an eager
call's tile count is never lowered, is a multiple of the step or the largest call's count, and never exceeds the
largest call's (so no buffer grows beyond the profiled one); everything else in the plan is the image's; eager sizes
between 8,193 and 16,384 tokens share a few plans per expert count; a GEMM workspace other than 0 keeps the image's
plan; switched off at run time, the image's plans; the install wraps once and reaches modules that imported the
function by name.
   python3 -I tools/test_plancap.py"""
import functools
import os
import sys
import types
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
os.environ.pop("INK2_PLAN_STEP", None)
os.environ.pop("INK2_PLAN_MAX", None)

tb = types.ModuleType("vllm.models.inkling2.ops.trtllm_bmm")
_TILES = ((8, 8), (128, 16), (384, 32), (768, 64), (4096, 128), (1 << 31, 256))


@dataclass(frozen=True)
class ExpertPlan:
    tile: int
    max_ctas: int
    kernels: tuple

    @property
    def rows(self):
        return self.tile * self.max_ctas


WS = {"bad": None}


class _Mod:
    @staticmethod
    def bmm_workspace_size(nvfp4, tile, index, n, k, num_experts, max_ctas):
        return 4096 if WS["bad"] is not None and max_ctas >= WS["bad"] else 0


@functools.cache
def expert_plan(tokens, topk, num_experts, nvfp4, shapes, tile=None):
    if tile is None:
        tile = next(t for max_tokens, t in _TILES if tokens <= max_tokens)
    rows = tokens * topk
    max_ctas = min(num_experts, rows) + (rows - min(num_experts, rows)) // tile
    return ExpertPlan(tile, max_ctas, (tile, tile + 1))


tb.ExpertPlan, tb.expert_plan, tb._module = ExpertPlan, expert_plan, lambda: (_Mod(),)
for name in ("vllm", "vllm.models", "vllm.models.inkling2", "vllm.models.inkling2.ops"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["vllm.models.inkling2.ops.trtllm_bmm"] = tb
sys.modules["vllm.models.inkling2.ops"].trtllm_bmm = tb
stage = types.ModuleType("ink2.stage")             # (the real one needs a GPU: only the largest call is read)
stage._S = {"max_t": 16384}
split = types.ModuleType("ink2.split")              # a module that imported the function by name
split.expert_plan = expert_plan
import ink2  # noqa: E402
sys.modules["ink2.stage"], sys.modules["ink2.split"] = stage, split
ink2.stage = stage
from ink2 import plancap as P  # noqa: E402

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


P.install()
P.install()
wrapped = tb.expert_plan
check("install wraps once and reaches modules that imported the function", getattr(wrapped, "_ink2_plan", False)
      and getattr(wrapped, "__wrapped__", None) is None and split.expert_plan is wrapped
      and wrapped(9000, 8, 384, True, ((1, 2), (3, 4))).max_ctas != expert_plan(9000, 8, 384, True, ((1, 2), (3, 4))).max_ctas)
shapes = ((6144, 4608), (4608, 3072))
bad, variants = {"small": 0, "lower": 0, "step": 0, "cap": 0, "other": 0}, {}
for E in (16, 96, 200, 256, 384):
    top = expert_plan(16384, 8, E, True, shapes)
    for t in range(1, 16385):
        a, b = expert_plan(t, 8, E, True, shapes), wrapped(t, 8, E, True, shapes)
        if t <= 8192:
            bad["small"] += a != b
            continue
        bad["lower"] += b.max_ctas < a.max_ctas
        bad["step"] += b.max_ctas % 32 != 0 and b.max_ctas != top.max_ctas
        bad["cap"] += b.max_ctas > top.max_ctas or b.rows > top.rows
        bad["other"] += (b.tile, b.kernels) != (a.tile, a.kernels)
        variants.setdefault(E, set()).add(b.max_ctas)
    bad["small"] += wrapped(16384, 8, E, True, shapes) != top
n_exact = len({expert_plan(t, 8, 384, True, shapes).max_ctas for t in range(8193, 16385)})
check("plans of eager calls (8,193-16,384 tokens, 5 expert counts)", not any(bad.values()),
      f"violations {bad}; distinct plans per expert count {[len(v) for v in variants.values()]} (the image's: {n_exact})")
check("few plans per expert count", all(len(v) <= 9 for v in variants.values()))
WS["bad"] = expert_plan(12000, 8, 384, True, shapes).max_ctas + 1
P._round.cache_clear()                                    # (the workspace check runs once per plan)
check("a GEMM workspace other than 0 keeps the image's plan",
      wrapped(12000, 8, 384, True, shapes) == expert_plan(12000, 8, 384, True, shapes))
WS["bad"] = None
P._S["on"] = False
check("switched off: the image's plans", all(wrapped(t, 8, 384, True, shapes) == expert_plan(t, 8, 384, True, shapes)
                                              for t in (9000, 12345, 16000)))
P._S["on"] = True
P._S["max_t"], stage._S["max_t"] = None, 0
check("without a known largest call nothing is rounded", wrapped(12345, 8, 384, True, shapes) == expert_plan(12345, 8, 384, True, shapes))
stage._S["max_t"] = 8192
P._S["max_t"] = None
check("a largest call of 8,192 tokens or less: nothing to round", all(
    wrapped(t, 8, 384, True, shapes) == expert_plan(t, 8, 384, True, shapes) for t in (100, 4096, 8192)))
print("PASS" if ok else "FAILED")
