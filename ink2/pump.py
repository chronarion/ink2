"""INK2_L2PUMP=1 (experiment, off by default): a prefetch of the attention's input projection ahead of its GEMM.

A decode step streams the megakernel's experts through the GPU's second-level cache in every layer, so the next
layer's attention finds none of its weights there: its input projection (69.8 MB in FP8) takes 14 us with cold
weights and 8 us with the weights in the cache (unit bench, 12-01). A pump is a small kernel (mega/pump.cu) that
prefetches a weight range a few microseconds before the GEMM that reads it. Hints only: no result depends on them
(the same bits; greedy texts, sampled texts and prompt logprobs checked against a server without pumps).

The pumps run on a side stream, each started by an event of the forward's stream, and the forward joins that stream
at its end. A pump is a plain kernel: it starts, issues its prefetches and exits; it never waits for a flag, a
memory word or another kernel, and nothing in the forward's own chain of kernels waits for a pump. Only forwards
captured as one CUDA graph get pumps (the decode steps), and only calls of up to INK2_L2PUMP_MAX_ROWS (8) rows.

Sites (INK2_L2PUMP_SITES, default "5"; a site is part of the captured graphs or not):
   5   the next layer's input projection, started by an event behind the megakernel (beside the short convolution
       and the conversion to FP8)
   4   the layer's output projection (56.6 MB), started by an event behind its input projection
What a site's kernel does is read from a control tensor at run time (INK2_L2PUMP_MODES, default "2": per listed
site 0 nothing, 1 bulk prefetches, 2 line prefetches, 3 / 4 loads of one word per 128 / 32 bytes;
INK2_L2PUMP_BYTES: bytes per site, 0 = the whole range). INK2_L2PUMP_STATE (default "": per listed site 0, 1 or
2): the site also pulls the small state the next small kernels read cold (the conv-mix's taps, queries and norm
weights, the router's weights, the attention's scales and relative-position table, the residual stack; a few MB),
1 by bulk prefetches, 2 by loads.
INK2_L2PUMP_BLOCKS (0: one per SM) x INK2_L2PUMP_THREADS (1024): the pump's grid.
INK2_L2PUMP_CTL=<file> (development): the file's lines "site:mode ...", "site:bytes ...", "site:piece ...",
"site:state ..." are re-read twice a second, so one server measures every setting.

Measured 12-01 at one request (paired cells: the same seeded requests per setting, so the same tokens and steps):
site 5 by prefetches +1.3 to +1.9% steps per second (three servers), site 4 nothing, both by loads -1.2% (the
windows are not idle memory: the small kernels in them wait for cold lines of their own), the small state nothing;
at 8 and 16 requests nothing or a small loss, hence the row limit.

Why it is off by default: twice a server with kernels of this family in its graphs stalled until the megakernel's
bounded wait ended the engine (Xid 43). (1) Pump kernels inside the forward's chain, launched with the
programmatic-launch attribute behind the megakernel and with a dependency wait at their end, did it after five
minutes although they were switched to do nothing. That form is gone. (2) A side-stream pump that issued bulk
prefetches (cp.async.bulk.prefetch) for the megakernel's own expert weights while the routing ran did it at once.
That site is gone too, and the default mode here is the plain line prefetch. The forms kept ran 11 minutes under
load (pumps on) and 22 minutes of server time without a stall, which is not enough to rule one out.

For whoever takes this further: the megakernel's CTAs wait for each other (tile words, the activation, the combine)
and for the RTX's done word, each wait bounded by a trap. A call only ends if every one of its CTAs gets an SM and
its loads complete, so anything that holds SMs or floods the memory system while the megakernel runs or starts can
turn into that trap, even a kernel that looks harmless on its own. Preloading the experts a call will read (the
megakernel is 39% of a one-request step, and half of a layer's experts of the step before come back) needs that
understood first, by a test that provokes the stall outside a server."""
import ctypes
import hashlib
import os
import subprocess
import sys

import torch

ENABLE = os.environ.get("INK2_L2PUMP", "0") == "1"
SITES = [int(s) for s in os.environ.get("INK2_L2PUMP_SITES", "5").split(",") if s.strip()]
MODES = [int(s) for s in os.environ.get("INK2_L2PUMP_MODES", "2").split(",") if s.strip()]
BYTES = [int(s) for s in os.environ.get("INK2_L2PUMP_BYTES", "").split(",") if s.strip()]
STATE = [int(s) for s in os.environ.get("INK2_L2PUMP_STATE", "").split(",") if s.strip()]
MAX_ROWS = int(os.environ.get("INK2_L2PUMP_MAX_ROWS", "8"))
CTL = os.environ.get("INK2_L2PUMP_CTL", "")
THREADS = int(os.environ.get("INK2_L2PUMP_THREADS", "1024"))    # (loads: about three per thread and matrix)
BLOCKS = int(os.environ.get("INK2_L2PUMP_BLOCKS", "0"))         # (0: one block per SM)
SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mega", "pump.cu")
NVCC = os.environ.get("INK2_NVCC", "/usr/local/cuda/bin/nvcc")
FLAGS = ["--cubin", "-arch=sm_103a", "-O3", "--fmad=false", "-std=c++17"]
_LOG = lambda m: sys.stderr.write(f"INK2_L2PUMP {m}\n")
_S = {"k": None, "layers": {}, "failed": False}


class _Ranges(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p * 8), ("n", ctypes.c_uint64 * 8)]


def _ok(res):
    from cuda.bindings import driver as cu
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"INK2_L2PUMP: CUDA driver call failed: {err!r}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


def build(build_dir=None):
    build_dir = build_dir or os.environ.get("INK2_L2PUMP_BUILD", "/root/.cache/vllm/pump")
    src = open(SOURCE).read()
    key = hashlib.sha256((src + " ".join(FLAGS)).encode()).hexdigest()[:16]
    cubin = os.path.join(build_dir, f"pump_{key}.cubin")
    if not os.path.exists(cubin):
        os.makedirs(build_dir, exist_ok=True)
        tmp = f"{cubin}.{os.getpid()}.tmp"
        r = subprocess.run([NVCC, *FLAGS, "-o", tmp, SOURCE], capture_output=True, text=True, cwd=build_dir)
        if r.returncode != 0:
            raise RuntimeError(f"building mega/pump.cu failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        os.replace(tmp, cubin)
    return cubin


class Kernel:
    def __init__(self, device):
        from cuda.bindings import driver as cu
        self.cu, self.device = cu, torch.device(device)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)
            with open(build(), "rb") as f:
                self.module = _ok(cu.cuModuleLoadData(f.read()))
            n = _ok(cu.cuModuleGetFunctionCount(self.module))
            funcs = {_ok(cu.cuFuncGetName(f)).decode(): f for f in _ok(cu.cuModuleEnumerateFunctions(n, self.module))}
            self.f = funcs["ink2_pump"]
            self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            self.blocks = min(BLOCKS, self.sms) if BLOCKS > 0 else self.sms
            self.ctl = torch.zeros(32, dtype=torch.int32, device=self.device)
            self.sink = torch.zeros(8, dtype=torch.int64, device=self.device)
            self.side = torch.cuda.Stream(self.device)
            self.events = {}
            self.set(dict(zip(SITES, MODES)), dict(zip(SITES, BYTES)), state=dict(zip(SITES, STATE)))
            self.launch([_rng(self.ctl)], 7)        # (loaded and launched once now, never first inside a capture)
            torch.cuda.synchronize(self.device)

    def set(self, modes, nbytes=None, piece=None, state=None):
        v = torch.zeros(32, dtype=torch.int32)
        for s, m in modes.items():
            v[s] = m
        for s, b in (nbytes or {}).items():
            v[8 + s] = b
        for s, b in (piece or {}).items():
            v[16 + s] = b
        for s, b in (state or {}).items():
            v[24 + s] = b
        self.ctl.copy_(v.to(self.device))

    def launch(self, ranges, site):
        """on the current stream of the device: pull the ranges [(address, bytes), ...] (the first is the weight
        matrix, the others small state), as the site's control words say"""
        cu = self.cu
        r = _Ranges()
        for i, (ptr, nb) in enumerate(ranges[:8]):
            r.p[i], r.n[i] = ptr, nb
        ctl, st, sink = ctypes.c_void_p(self.ctl.data_ptr()), ctypes.c_int32(site), ctypes.c_void_p(self.sink.data_ptr())
        params = (ctypes.c_void_p * 4)(*[ctypes.addressof(a) for a in (r, ctl, st, sink)])
        with torch.cuda.device(self.device):       # (a plain launch: no launch attribute)
            _ok(cu.cuLaunchKernel(self.f, self.blocks, 1, 1, THREADS, 1, 1, 0,
                                  cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
                                  ctypes.addressof(params), 0))

    def launch_side(self, ranges, site, key):
        """the same on the side stream, started by an event recorded now on the current stream. Only in forwards
        captured as one graph: a forward captured in pieces must end every piece with every stream joined, and a
        forward outside a capture has no use for a hint"""
        from ink2 import peer as _peer
        if not torch.cuda.is_current_stream_capturing() or _peer._in_pieces():
            return
        main = torch.cuda.current_stream(self.device)
        ev = self.events.get(key)
        if ev is None:
            ev = self.events[key] = torch.cuda.Event()
        ev.record(main)
        with torch.cuda.stream(self.side):
            self.side.wait_event(ev)
            self.launch(ranges, site)
        torch.cuda.set_stream(main)     # (vLLM keeps its own record of the current stream)
        _S["open"] = True

    def join(self):
        """the forward's stream joins the side stream (a captured graph must end with every stream joined)"""
        if _S.get("open"):
            torch.cuda.current_stream(self.device).wait_stream(self.side)
            _S["open"] = False


def _kernel(device):
    """the loaded kernel, or None while it cannot be set up (inside a capture) or after a failure"""
    k = _S["k"]
    if k is not None or _S["failed"]:
        return k
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        k = _S["k"] = Kernel(device)
        _LOG(f"pump kernel loaded: sites {SITES}, control words {k.ctl[:8].tolist()} bytes {k.ctl[8:16].tolist()}"
             + (f", control file {CTL}" if CTL else ""))
        if CTL:
            _watch(k)
    except Exception as e:  # noqa: BLE001
        _S["failed"] = True
        _LOG(f"off: {e!r}"[:400])
    return k


def _watch(k):
    import threading
    import time

    def run():
        last = None
        torch.cuda.set_device(k.device)
        while True:
            time.sleep(0.5)
            try:
                with open(CTL) as f:
                    text = f.read()
            except OSError:
                continue
            if text == last:
                continue
            last = text
            try:
                lines = [ln.split() for ln in text.splitlines()] + [[], [], [], []]
                parse = lambda ws: {int(a): int(b) for a, b in (w.split(":") for w in ws)}  # noqa: E731
                with torch.inference_mode():        # (the control tensor was made inside a forward)
                    k.set(parse(lines[0]), parse(lines[1]), parse(lines[2]), parse(lines[3]))
                _LOG(f"control: modes {k.ctl[:8].tolist()} bytes {k.ctl[8:16].tolist()} pieces {k.ctl[16:24].tolist()} "
                     f"state {k.ctl[24:32].tolist()}")
            except Exception as e:  # noqa: BLE001
                _LOG(f"control file not understood: {e!r}")
    threading.Thread(target=run, daemon=True, name="ink2-l2pump-control").start()


def _w8(layer):
    """the tensor a layer's input projection reads (its FP8 copy; None without one)"""
    f = getattr(layer.attn, "_ink2_fp8", None) if layer is not None else None
    return None if f is None else f[0]


def _rng(t):
    """(address, bytes) of a tensor"""
    return (t.data_ptr(), t.numel() * t.element_size())


def _state(site, i):
    """the small state behind site `site` of layer i, [(address, bytes), ...] (static tensors; cached)"""
    key = ("state", site, i)
    if key not in _S:
        layers, model = _S["layers"], _S.get("model")
        out = []
        try:
            L, N = layers[i], layers.get(i + 1)
            if site == 5:       # behind layer i's megakernel: the next layer's attention inputs
                ts = []
                if model is not None:
                    ts += ([model.attn_res.attn_queries[i], N.attn_norm.weight] if N is not None else
                           [model.attn_res.output_query, model.norm.weight])
                if N is not None:
                    ts += [N.attn.q_scale, N.attn.r_scale, getattr(N.attn, "rel_proj_shifted", None)]
            else:               # behind layer i's input projection: its attention-side conv-mix and its routing
                ts = [L.attn_sconv.weight, L.mlp_norm.weight, L.mlp.gate.bias, L.mlp.gate.weight]
                if model is not None:
                    ts.append(model.attn_res.mlp_queries[i])
            out = [_rng(t) for t in ts if t is not None and t.numel()]
        except Exception as e:  # noqa: BLE001
            _LOG(f"no small state for site {site} of layer {i}: {e!r}"[:300])
        _S[key] = out
    return _S[key]


def _ranges(w, site, i):
    """a launch's ranges: the weights, the site's small state, the residual stack of this forward"""
    out = [_rng(w)] + _state(site, i)[:6]
    stack = _S.get("stack")
    if stack is not None:
        out.append(stack)
    return out


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import attention as A
    from vllm.models.inkling2 import model as M
    from ink2 import split as _split
    layers = _S["layers"]
    orig_layer_init = M.Inkling2DecoderLayer.__init__

    def layer_init(self, *a, **kw):
        orig_layer_init(self, *a, **kw)
        layer_id = kw["layer_id"] if "layer_id" in kw else a[1]
        layers[layer_id] = self
        object.__setattr__(self.mlp, "_ink2_pump_layer", layer_id)
    M.Inkling2DecoderLayer.__init__ = layer_init

    orig_moe = _split.SplitMoE.forward

    def moe_forward(self, x, *a, **kw):
        out = orig_moe(self, x, *a, **kw)
        if x.shape[0] <= MAX_ROWS:
            k = _kernel(x.device)
            i = getattr(self, "_ink2_pump_layer", -2)
            w = _w8(layers.get(i + 1))
            if k is not None and w is not None:
                if 5 in SITES:
                    k.launch_side(_ranges(w, 5, i), 5, ("q", i))
        return out
    _split.SplitMoE.forward = moe_forward

    orig_project = A.Inkling2Attention._project

    def _project(self, x_q, x_k, x_v):
        out = orig_project(self, x_q, x_k, x_v)
        if x_q.shape[0] <= MAX_ROWS:
            k = _kernel(x_q.device)
            w = self.wo_ud.weight
            if k is not None and w.numel():
                if 4 in SITES:
                    k.launch_side(_ranges(w, 4, getattr(self, "_ink2_layer", -1)), 4, ("o", id(self)))
        return out
    A.Inkling2Attention._project = _project

    orig_fwd = M.Inkling2Model.forward

    def forward(self, positions, inputs_embeds, *a, **kw):
        _S["model"], _S["stack"] = self, None
        k = _kernel(inputs_embeds.device)       # (loaded at vLLM's first forward, before any graph is captured)
        out = orig_fwd(self, positions, inputs_embeds, *a, **kw)
        k = _S["k"]
        if k is not None:
            k.join()
        return out
    M.Inkling2Model.forward = forward

    # the residual stack of a forward (its blocks are read cold by every conv-mix): where it lies, from the fused
    # conv-mix's own argument
    from vllm.models.inkling2 import sconv as SC
    orig_cm = SC.fused_conv_mix

    def fused_conv_mix(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, offset, width,
                       conv_out, residual, addend, stack, *a, **kw):
        if stack.dim() == 3 and stack.shape[1] <= MAX_ROWS:
            blocks = -(-len(layers) // 6) + 1 if layers else stack.shape[0]
            _S["stack"] = (stack.data_ptr(), blocks * stack.shape[1] * stack.shape[2] * stack.element_size())
        return orig_cm(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, offset, width,
                       conv_out, residual, addend, stack, *a, **kw)
    SC.fused_conv_mix = fused_conv_mix
    _LOG(f"on: sites {SITES}, modes {MODES}, state {STATE}, calls of up to {MAX_ROWS} rows; plain kernels on a side stream")
