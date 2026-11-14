"""INK2_PDL (default 1): early launch (programmatic dependent launch) after small decode kernels of the image that never allow it.

Every decode kernel here is launched with PDL, but a kernel's successor only launches early if the kernel calls
griddepcontrol.launch_dependents; without it the successor launches when the kernel exits and its pre-wait work (weight
prefetches, cached taps, state preloads, route3's gate-weight prefetch) overlaps nothing. The attention-residual mix
(ops/attn_res.py, _attn_res_row_kernel: 1 program per token and query), the short convolution (ops/sconv.py,
_sconv_kernel: a few programs) and the attention's split-merge (ops/attention.py, _rel_decode_combine_kernel, before the
output projection) never call it. install() replaces each with the image's own source plus that call as its
first statement. A successor still waits for the whole kernel (griddepcontrol.wait waits for its completion), so the
outputs are unchanged; both kernels launch at most one wave of programs, so successors parked early cannot hold SMs the
kernel itself still needs (combine2.py makes the same call under the same switch)."""
import ast
import inspect
import linecache
import os
import sys
import textwrap

ENABLE = os.environ.get("INK2_PDL", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_PDL {m}\n")
_TRIGGER = "tl.extra.cuda.gdc_launch_dependents()  # ink2.pdl: the next kernel may launch now\n"


def _with_trigger(module, name):
    """module.name (a triton.jit kernel) recompiled from its own source with the trigger as its first statement"""
    from vllm.triton_utils import triton
    orig = getattr(module, name)
    lines = textwrap.dedent(inspect.getsource(getattr(orig, "fn", orig))).splitlines(keepends=True)
    lines = lines[next(i for i, line in enumerate(lines) if line.lstrip().startswith("def ")):]
    fn = ast.parse("".join(lines)).body[0]
    first = fn.body[0].lineno - 1
    if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant):
        first = fn.body[1].lineno - 1                     # after a docstring
    indent = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
    lines.insert(first, indent + _TRIGGER)
    src = "".join(lines)
    fname = f"<ink2-pdl {module.__name__}.{name}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(keepends=True), fname)   # triton reads the source back
    ns = dict(module.__dict__)
    exec(compile(src, fname, "exec"), ns)
    new = triton.jit(ns[name])
    setattr(module, name, new)
    return new


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2.ops import attn_res, sconv
    _with_trigger(attn_res, "_attn_res_row_kernel")
    _with_trigger(sconv, "_sconv_kernel")
    from vllm.models.inkling2.ops import attention
    _with_trigger(attention, "_rel_decode_combine_kernel")
    _LOG("attention-residual mix, short convolution and attention split-merge let their successors launch early")
