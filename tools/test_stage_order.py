"""Test of the order in which a prompt chunk's staged experts are copied and read (ink2/stage.py and the staged
expert step of ink2/split.py), no GPU: streams, events, copies and kernels are stand-ins that only record what was
issued on which stream and what each stream was told to wait for; the code under test is the real one.

Checked for a forward of several staged layers:
  - a layer's staged part reads the buffer only after both halves of the layer's copy (the forward's stream waits
    for the copy's event in front of the part's first GEMM, or at the end of the attention step);
  - the second half of a layer's copy (its place holds the previous layer's rows G) is issued behind the previous
    layer's combine, the first half behind the previous layer's staged and rest parts;
  - INK2_STAGE_LATE=1, a forward outside the CUDA graphs: nothing in front of the attention's kernels or behind
    them waits for a copy, and the second half is issued before the attention step;
  - inside a CUDA-graph capture the order is the one of INK2_STAGE_LATE=0 (the attention step starts and awaits
    the second half), and a replay of the captured attention step after a forward outside the graphs still starts
    and awaits its copy.
   In the serving image, with this repository mounted:  python3 -I tools/test_stage_order.py"""
import os
import sys
import types

os.environ["INK2_STAGE_GB"] = "3"
os.environ.setdefault("INK2_STAGE_LATE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from vllm.compilation import breakable_cudagraph as BC  # noqa: E402

ok = True
T, LAYERS = 16384, 4


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


# ---- stand-ins for the device: streams record operations; an operation is done when everything issued before it on
# its stream is done and everything it waits for is done
class Stream:
    def __init__(self, name):
        self.name, self.ops = name, []

    def add(self, kind, **kw):
        op = dict(kind=kind, stream=self, index=len(self.ops), waits=[], **kw)
        self.ops.append(op)
        return op

    def wait_stream(self, other):                       # everything issued on `other` so far
        self.add("wait", waits_for=(other, len(other.ops)))

    def wait_event(self, ev):
        self.add("wait", waits_for=(ev.stream, ev.count))

    def record_event(self):
        ev = Event()
        ev.record(self)
        return ev


class Event:
    def __init__(self):
        self.stream, self.count = None, 0

    def record(self, stream=None):
        self.stream = stream or DEV.current
        self.count = len(self.stream.ops)


class Use:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        self.prev, DEV.current = DEV.current, self.stream

    def __exit__(self, *a):
        DEV.current = self.prev


class Piece:
    """a slice of the staging buffer or of an expert's weights in host memory"""

    def __init__(self, layer, half):
        self.layer, self.half = layer, half

    def copy_(self, src, non_blocking=False):
        DEV.current.add("copy", layer=self.layer, half=self.half)


DEV = types.SimpleNamespace(main=None, current=None, capturing=False)


def before(op):
    """every operation that is done before `op` starts: (stream name, index) pairs"""
    seen, todo = set(), [(op["stream"], op["index"])]
    while todo:
        stream, upto = todo.pop()
        for o in stream.ops[:upto]:
            key = (stream.name, o["index"])
            if key in seen:
                continue
            seen.add(key)
            if o["kind"] == "wait":
                todo.append(o["waits_for"])
    return seen


def find(streams, **want):
    return [o for s in streams for o in s.ops if all(o.get(k) == v for k, v in want.items())]


# ---- the code under test, with the device and the kernels replaced
torch.cuda.current_stream = lambda *a, **k: DEV.current
torch.cuda.stream = lambda s: Use(s)
torch.cuda.Stream = lambda *a, **k: Stream("copies")
torch.cuda.Event = Event
torch.cuda.is_current_stream_capturing = lambda: DEV.capturing


class Capture:
    """a breakable CUDA-graph capture: graph segments with the attention steps run in between"""
    _capturing = True

    def __init__(self):
        self.steps = []

    def add_eager(self, fn):
        DEV.capturing = False
        try:
            return fn()
        finally:
            DEV.capturing = True


CAP = [None]
BC.BreakableCUDAGraphCapture.current = classmethod(lambda cls: CAP[0])


def eager_break(fn):
    def wrapper(*a, **k):
        cap = CAP[0]
        if cap is None or not cap._capturing:
            return fn(*a, **k)
        DEV.capturing = False                           # the graph segment ends; the step runs outside
        try:
            cap.steps.append(lambda: fn(*a, **k))
            return fn(*a, **k)
        finally:
            DEV.capturing = True
    wrapper.__wrapped__ = fn
    return wrapper


BC.eager_break_during_capture = eager_break


class FakeAttention:
    @eager_break
    def _attention(self, positions, q, *args, **kwargs):
        DEV.current.add("attention", layer=self._ink2_layer)


fake_a = types.ModuleType("vllm.models.inkling2.attention")
fake_a.Inkling2Attention = FakeAttention
sys.modules["vllm.models.inkling2.attention"] = fake_a
import vllm.models.inkling2 as _pkg  # noqa: E402
_pkg.attention = fake_a
from ink2 import split, stage  # noqa: E402


def kernel(name):
    def f(*a, **k):
        DEV.current.add("kernel", name=name, layer=CUR[0], part=CUR[1])
        return ((None, None, None, list(range(8))), None) if name == "route" else None
    return f


CUR = [None, None]
stage.route_into, stage.bmm_into, stage.situ_into = kernel("route"), kernel("bmm"), kernel("situ")
stage.gather, stage.combine = kernel("gather"), kernel("combine")
split.k_group_partials = kernel("router")


def build():
    """LAYERS staged layers as the server wires them (stand-in buffers), and their attention and expert modules"""
    stage._S.update(layers={}, serial=0, wired=False, stream=None, max_t=T)
    mods = []
    for layer in range(LAYERS):
        st = object.__new__(stage.LayerStage)
        st.layer = layer
        st.first, st.last = [(Piece(layer, "first"), None)], [(Piece(layer, "last"), None)]
        names = ("staged", "rest", "hot")
        st.part, st.rest, st.hot = (types.SimpleNamespace(name=n, w13_weight=None, w13_weight_scale=None, w2_weight=None,
                                                          w2_weight_scale=None, ones=None, gate_cap=0, up_cap=0,
                                                          scales=lambda n: (None, None)) for n in names)
        st.parts, st.pad = (st.part, st.rest, st.hot), 0
        st.ev = Event()
        st.mark = st.forked = st.sent = -1
        st.self_issue, st.late = True, False
        st.workspace = lambda tokens, hidden: (None, None, None)
        st.plan = lambda tokens, part, st=st: (CUR.__setitem__(1, part.name), types.SimpleNamespace(max_ctas=1, tile=128))[1]
        stage._S["layers"][layer] = st
        attn = FakeAttention()
        attn._ink2_stage, attn._ink2_layer = st, layer
        moe = types.SimpleNamespace(experts=types.SimpleNamespace(stage=st, layer_id=layer,
                                                                 hot=types.SimpleNamespace(sf6={"w13": False, "w2": False})),
                                    gate=types.SimpleNamespace(weight=None))
        mods.append((attn, moe))
    for layer, st in stage._S["layers"].items():        # (as stage._wire does)
        st.self_issue = (layer - 1) not in stage._S["layers"]
    stage._S["wired"] = True
    return mods


def forward(mods, tokens=T):
    """one model forward: per layer the attention step, then the expert step"""
    stage.new_forward()
    x, q = types.SimpleNamespace(shape=(tokens, 4608), dtype=None), types.SimpleNamespace(shape=(tokens, 6144))
    for layer, (attn, moe) in enumerate(mods):
        CUR[0], CUR[1] = layer, None
        fake_a.Inkling2Attention._attention(attn, None, q)
        on, cap = stage.staged(tokens)
        if on:
            split.SplitMoE._forward_staged(moe, x, None, 8, cap)


def run(late, capture=False, tokens=T):
    stage.LATE = late
    DEV.main = DEV.current = Stream("main")
    CAP[0] = Capture() if capture else None
    DEV.capturing = capture
    mods = build()
    forward(mods, tokens)
    side = stage._S["stream"]
    return mods, DEV.main, side


def trace(main, side):
    return [(o["stream"].name, o["kind"], o.get("name"), o.get("layer"), o.get("part"), o.get("half"),
             o.get("waits_for") and (o["waits_for"][0].name, o["waits_for"][1])) for s in (main, side) for o in s.ops]


stage.install()                 # wraps the attention step (the stand-in above)


def invariants(name, main, side, late):
    good, why = True, []
    for layer in range(LAYERS):
        reads = [o for o in find([main], kind="kernel", name="bmm", layer=layer, part="staged")]
        copies = find([side], kind="copy", layer=layer)
        done = before(reads[0])
        if len(copies) != 2 or not all((side.name, c["index"]) in done for c in copies):
            good = False
            why.append(f"layer {layer}: its staged part reads before its copy ({len(copies)} copies)")
        if layer:
            comb = find([main], kind="kernel", name="combine", layer=layer - 1)[0]
            last = find([side], kind="copy", layer=layer, half="last")[0]
            first = find([side], kind="copy", layer=layer, half="first")[0]
            prev = find([main], kind="kernel", name="gather", layer=layer - 1, part="rest")[0]
            if ("main", comb["index"]) not in before(last):
                good = False
                why.append(f"layer {layer}: second half issued before the previous combine is done")
            if ("main", prev["index"]) not in before(first):
                good = False
                why.append(f"layer {layer}: first half issued before the previous rest part is done")
        att = find([main], kind="attention", layer=layer)[0]
        nxt = main.ops[att["index"] + 1] if att["index"] + 1 < len(main.ops) else None
        waits_after = nxt is not None and nxt["kind"] == "wait" and nxt["waits_for"][0] is side
        waits_before = any((side.name, c["index"]) in before(att) for c in copies)
        if late and layer and (waits_after or waits_before):
            good = False
            why.append(f"layer {layer}: the attention step waits for a copy (before {waits_before}, after {waits_after})")
        if late and layer:
            last = find([side], kind="copy", layer=layer, half="last")[0]
            # issued before the attention step: the copies' stream was told to wait for less of the main stream
            w = [o for o in side.ops[:last["index"]] if o["kind"] == "wait"][-1]
            if w["waits_for"][1] > att["index"]:
                good = False
                why.append(f"layer {layer}: the second half was issued at or after the attention step")
        if not late and not waits_after:
            good = False
            why.append(f"layer {layer}: the attention step's end does not wait for the copy")
    check(name, good, "; ".join(why) if why else f"{len(main.ops)} operations on the forward's stream, {len(side.ops)} on the copies'")


for late in (False, True):
    mods, main, side = run(late)
    invariants(f"a forward outside the CUDA graphs, INK2_STAGE_LATE={int(late)}", main, side, late)
# inside a capture: the order of INK2_STAGE_LATE=0 whatever the setting
m0 = run(False, capture=True)
t0 = trace(m0[1], m0[2])
m1 = run(True, capture=True)
t1 = trace(m1[1], m1[2])
invariants("a forward inside a CUDA-graph capture, INK2_STAGE_LATE=1", m1[1], m1[2], False)
check("inside a capture the order does not depend on INK2_STAGE_LATE", t0 == t1, f"{len(t0)} operations")
# the captured attention steps replayed after a forward outside the graphs (no python side runs at a replay)
cap_mods, cap = m1[0], CAP[0]
steps = list(cap.steps)
CAP[0], DEV.capturing = None, False
forward(cap_mods)                                       # a forward outside the graphs, same layers
n_main, n_side = len(DEV.main.ops), len(stage._S["stream"].ops)
for step in steps:
    step()
new_main, new_side = DEV.main.ops[n_main:], stage._S["stream"].ops[n_side:]
att = [o for o in new_main if o["kind"] == "attention"]
joins = [o for o in new_main if o["kind"] == "wait" and o["waits_for"][0] is stage._S["stream"]]
copies = [o for o in new_side if o["kind"] == "copy"]
check("a replayed attention step after a forward outside the graphs starts and awaits its copy",
      len(att) == LAYERS and len(joins) >= LAYERS and len(copies) >= LAYERS,
      f"{len(att)} steps, {len(copies)} copies issued, {len(joins)} waits for the copies' stream")
# a call below the staging threshold: nothing is copied and nothing waits
mods, main, side = run(True, tokens=max(stage.MIN_T - 1, 1))
check("a call below INK2_STAGE_MIN copies nothing", side is None or not side.ops,
      f"{len(main.ops)} operations on the forward's stream")
print("PASS" if ok else "FAIL")
