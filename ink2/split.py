"""Inkling 2 Small on one GB300: routed experts split between GPU memory and Grace memory.

Each MoE layer's 384 experts are renumbered so that the H most used ones ("hot") come first: the gate's rows and bias
are permuted with the expert weights, so routing is unchanged. Experts [0, H) live in GPU memory; experts [H, 384) live
in pinned host memory and the same NVFP4 / MXFP8 kernel reads them in place over NVLink-C2C. Both parts run the
image's own route / bmm kernels with their own expert bounds (for calls up to INK2_PAR_MAX tokens the Grace part on a
second stream); one combine (combine2.py) adds each token's 8 expert rows in fp32 in selection order and rounds once,
so the output does not depend on which part holds an expert.

Placement (INK2_PLACEMENT, JSON): {"layers": {"<layer>": [expert ids, most used first]}, "hot": {"<layer>": H}}.
Without it the order is the identity and H = INK2_HOT (default 192) on every layer. One tensor-parallel rank only.
Distinct hot counts should be few (tools/mkplace.py uses blocks of 64): vLLM's route kernel compiles once per count and
graph size.
"""
import json
import os
import sys

import torch
from torch import nn

from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling2 import moe as _moe
from vllm.models.inkling2.ops.block_scales import shuffle_rows, swizzle_block_scales
from vllm.models.inkling2.ops.linear import k_group_partials
from vllm.models.inkling2.ops.moe import NUM_COUNTERS, combine, route
from vllm.models.inkling2.ops.activation import swiglu_quantize
from vllm.models.inkling2.ops.trtllm_bmm import bmm, expert_plan, load_kernels

from ink2 import sf6 as _sf6
from ink2 import stage as _stage
from ink2.combine2 import combine2

_LOG = lambda m: sys.stderr.write(f"INK2_SPLIT {m}\n")
_PLACEMENT = None
# INK2_COUNT=path: rows routed to each expert by decode-sized calls (<= INK2_COUNT_MAX tokens, default 64: prefill
# sweeps every expert whatever the placement, so only generated tokens matter), accumulated per layer on the GPU inside
# the CUDA graphs and written (checkpoint expert ids) every 30 s by a thread. Measurement only.
_COUNT = os.environ.get("INK2_COUNT", "")
_COUNT_MAX = int(os.environ.get("INK2_COUNT_MAX", "64"))
_COUNTERS = {}
_COUNT_THREAD = []


def _count_dump():
    out = {}
    for layer, (perm, acc) in sorted(_COUNTERS.items()):
        v = acc.cpu().tolist()
        row = [0] * len(v)
        for new, old in enumerate(perm.tolist()):
            row[old] = int(v[new])
        out[str(layer)] = row
    with open(_COUNT + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(_COUNT + ".tmp", _COUNT)


def _count_start(device):
    if _COUNT_THREAD:
        return
    import threading, time

    def loop():
        torch.cuda.set_device(device)
        with torch.cuda.stream(torch.cuda.Stream(device)):
            while True:
                time.sleep(30)
                try:
                    _count_dump()
                except Exception as e:  # noqa: BLE001
                    _LOG(f"count dump failed: {e!r}")
    t = threading.Thread(target=loop, daemon=True, name="ink2-count")
    t.start()
    _COUNT_THREAD.append(t)


# INK2_PARALLEL=1: the Grace part runs on a side stream while the GPU-memory part runs (C2C and HBM reads overlap)
_PARALLEL = os.environ.get("INK2_PARALLEL", "1") == "1"
# only up to this many tokens (decode, verify): prefill chunks are bound by the sweep of every expert anyway, and a
# side stream keeps its own allocator pool (the profile peak at 8,192 tokens grew 3.6 GiB)
_PAR_MAX = int(os.environ.get("INK2_PAR_MAX", "512"))
_BAND_MAX = int(os.environ.get("INK2_BAND_MAX", "64"))
# smaller calls skip the RTX band and read the warm experts' native copies in place from Grace memory, as the two-tier
# engine does (measured 11-14: 23% slower at one row than the band's round trip, so by default no call skips it)
_BAND_MIN_T = int(os.environ.get("INK2_BAND_MIN_T", "1"))
# vLLM's route kernel takes the number of local experts as a compile-time constant (and the plan's tile count follows
# it): every distinct count compiles again for every graph size. The route state and the plan use the count rounded
# up to a block of 64; the expert bounds stay exact, so the extra experts never get rows.
_PAD = int(os.environ.get("INK2_PAD", "64"))
# INK2_ROUTE3 (default 1; 0: the three routes): band calls of up to 32 tokens route once (ink2/route3.py: the hot and
# tail layouts and the band slot from one router GEMV and top-k) instead of three route launches and the band's send
_ROUTE3 = os.environ.get("INK2_ROUTE3", "1") == "1"
# INK2_ROUTE5=1 (default 0): the same call through one compact CUDA kernel instead (ink2/route5.py, mega/route5.cu):
# route3's outputs byte for byte, on a shorter path
_ROUTE5 = os.environ.get("INK2_ROUTE5", "0") == "1"
# INK2_MEGA=1 (default 0; needs INK2_ROUTE5=1): decode calls of up to 32 rows run route5 in megakernel mode, then the
# exact megakernel of the layer's format (ink2/mega.py): one launch instead of the two parts' GEMM chains and the
# combine, the Grace tail on a lane of its own; the same bits. INK2_MEGA_MXFP8=0: NVFP4 layers only
_MEGA = os.environ.get("INK2_MEGA", "0") == "1"
# INK2_SF6=1 (needs INK2_MEGA=1): the block scales of the NVFP4 experts in GPU memory as 6-bit codes (ink2/sf6.py)
_SF6 = _sf6.ENABLE and _MEGA and not os.environ.get("INK2_GRACE")


def _pad(n):
    return -(-n // _PAD) * _PAD if n else 0
_SIDE = []


def _side_stream():
    if not _SIDE:
        _SIDE.append(torch.cuda.Stream())
    return _SIDE[0]


def _placement():
    global _PLACEMENT
    if _PLACEMENT is None:
        path = os.environ.get("INK2_PLACEMENT", "")
        _PLACEMENT = json.load(open(path)) if path else {"layers": {}, "hot": {}}
        if path:
            _LOG(f"placement {path}: {len(_PLACEMENT['layers'])} layers")
    return _PLACEMENT


def _override_file(layer):
    """(path, format) of this layer's expert override, or None"""
    d = os.environ.get("INK2_EXPERT_OVERRIDE", "")
    path = os.path.join(d, f"layer{layer}.safetensors") if d else ""
    if not path or not os.path.exists(path):
        return None
    from safetensors import safe_open
    with safe_open(path, "pt", device="cpu") as f:
        fmt = (f.metadata() or {}).get("format", "nvfp4")
    assert fmt in ("nvfp4", "mxfp8"), f"{path}: format {fmt}"
    return path, fmt


_QC = []        # the checkpoint's quantization config (install() keeps it: which layers hold MXFP8 experts)


def _sf6_max(pl, E, H):
    """the largest hot set among the placement's NVFP4 layers (the size of the scale bytes they share, ink2/sf6.py)"""
    if "sf6_max" not in pl:
        qc = _QC[0] if _QC else None

        def nvfp4(layer):
            ovr = _override_file(layer)
            if ovr is not None:
                return ovr[1] == "nvfp4"
            return qc is None or not qc.is_mxfp8_layer(layer)
        hs = [int(h) for l, h in pl["hot"].items() if nvfp4(int(l)) and 0 < int(h) < E]
        pl["sf6_max"] = max(hs + [H])
    return max(pl["sf6_max"], H)


def _host_tensor(shape, dtype, device):
    """a tensor in registered (pinned) host memory, returned as a device view the kernels can read in place"""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    h = torch.empty(shape, dtype=dtype, device="cpu")   # (vLLM builds the model under a CUDA default device)
    if h.numel():
        err = torch.cuda.cudart().cudaHostRegister(h.data_ptr(), h.numel() * h.element_size(), 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {err}")
    return h, (get_accelerator_view_from_cpu_tensor(h) if h.numel() else torch.empty(shape, dtype=dtype, device=device))


class _Part(nn.Module):
    """experts [start, start + n) of the renumbered layer, in GPU memory or in host memory; buffers, not parameters
    (the checkpoint's names are the parent's placeholders)"""

    def __init__(self, n, start, nvfp4, shapes, topk, gate_cap, up_cap, host, sf6_max=0, cap=0):
        """sf6_max > 0 (a part in GPU memory, NVFP4): its block scales are kept as 6-bit codes (ink2/sf6.py);
        sf6_max is the largest such part's expert count (the size of the scale bytes all layers share).
        cap > n (a part in GPU memory that can grow, ink2/grow.py): its tensors hold cap experts. The part's own
        tensors are their first n, which is all the image's kernels and the prompt path ever read; `whole(name)` is
        the tensor over all cap experts, which the megakernel maps and the routing kernel's row scales index."""
        super().__init__()
        self.n, self.start, self.nvfp4, self.shapes, self.topk = n, start, nvfp4, shapes, topk
        self.n_pad = _pad(n)
        self.gate_cap, self.up_cap, self.host = gate_cap, up_cap, host
        self.cap = max(int(cap), n) if (n and not host) else n
        self.full = {}          # name -> the tensor over cap experts, where the part's own tensor is a view of it
        self.bound = None       # ink2/grow.py: int32 [1] in GPU memory, where the part ends for decode-sized calls
        self.tails = {}         # name -> (ink2/vmem.py TailBuffer, bytes per expert): tensors whose memory grows
        m = self.cap
        dev = torch.device("cuda", torch.cuda.current_device())
        pack, group = (2, 16) if nvfp4 else (1, 32)
        wdt = torch.uint8 if nvfp4 else torch.float8_e4m3fn
        sdt = torch.float8_e4m3fn if nvfp4 else torch.uint8
        self._host = {}
        # sf6[name]: that projection's scales are codes in {name}_scale6 [n, bytes]; {name}_weight_scale is then this
        # part's range of the shared scale bytes, valid after expand() until another layer's call
        coded = bool(sf6_max) and nvfp4 and not host and n > 0
        self.sf6 = {"w13": coded, "w2": coded}
        self._sf6_parent, self._sf6_off, self._sf6_bad = None, 0, None
        self._sf6_views, self._sf6_tmp = [], {}
        if coded:
            assert n <= sf6_max
            self._sf6_k = _sf6.kernel(dev)
            self._sf6_bad = torch.zeros(2, dtype=torch.int32, device=dev)       # scale bytes outside the code range
        for name, (rows, k) in zip(("w13", "w2"), shapes):
            for suffix, shape, dt in (("weight", (m, rows, k // pack), wdt), ("weight_scale", (m, rows, k // group), sdt)):
                if host:
                    h, t = _host_tensor(shape, dt, dev)
                    self._host[f"{name}_{suffix}"] = h
                elif coded and suffix == "weight_scale":
                    t = _sf6.shared_bytes(dev, name, sf6_max, shape[1:])[:n]
                    self._own(f"{name}_scale6", self._alloc(f"{name}_scale6", (m, _sf6.coded_bytes(rows, k)), torch.uint8, dev))
                else:
                    self._own(f"{name}_{suffix}", self._alloc(f"{name}_{suffix}", shape, dt, dev))
                    continue
                self.register_buffer(f"{name}_{suffix}", t, persistent=False)
            if nvfp4:   # small: always in GPU memory
                self._own(f"{name}_weight_amax", torch.empty(m, dtype=torch.float32, device=dev))
                if coded:   # the amax the megakernel's path takes: 2^8 times the weights' (finish())
                    self._own(f"{name}_amax6", torch.empty(m, dtype=torch.float32, device=dev))
                self.register_buffer(f"{name}_weight_outer_scale_denominator",
                                     torch.empty(1, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("expert_bounds", torch.tensor([start, start + n], dtype=torch.int32, device=dev),
                             persistent=False)
        self.register_buffer("counts", torch.zeros(self.n_pad, dtype=torch.int32, device=dev), persistent=False)
        # own completion counters: the two parts' route kernels may run at the same time (INK2_PARALLEL)
        self.register_buffer("counters", torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=dev), persistent=False)
        self.register_buffer("ones", torch.ones(self.n_pad, dtype=torch.float32, device=dev), persistent=False)

    def _alloc(self, name, shape, dt, dev):
        """an expert tensor [cap, ...]. In a part that grows on device memory of its own (ink2/grow.py VMEM): a
        reservation for all cap experts with memory under the first n (ink2/vmem.py); the rest is committed when the
        part grows and must not be touched before"""
        from ink2 import grow as _grow
        if not (self.cap > self.n and _grow.VMEM):
            return torch.empty(shape, dtype=dt, device=dev)
        from ink2.vmem import TailBuffer
        per = 1
        for d in shape[1:]:
            per *= int(d)
        old = self.tails.pop(name, None)
        if old is not None:
            old[0].free()
        buf = TailBuffer(int(shape[0]) * per, dev)
        buf.commit_to(self.n * per)
        self.tails[name] = (buf, per)
        return buf.view().view(dt).view(shape)

    def _own(self, name, t):
        """a tensor over the part's cap experts: the part's buffer `name` is its first n"""
        if self.cap > self.n:
            self.full[name] = t
            t = t[:self.n]
        self.register_buffer(name, t, persistent=False)

    def whole(self, name):
        """tensor `name` over all the experts the part's memory holds (cap of them; a part that cannot grow: n)"""
        t = self.full.get(name)
        return getattr(self, name) if t is None else t

    @classmethod
    def view(cls, parent, off, n=None, tensors=None, n_pad=None):
        """experts [parent.start + off, parent.start + off + n) of a parent part (n: to its end), sharing its buffers;
        with `tensors`, the four weight tensors are read from those instead (ink2/stage.py: the same experts' bytes,
        copied into GPU memory); n_pad: the expert count its route state is laid out for (default: n in blocks)"""
        v = cls.__new__(cls)
        nn.Module.__init__(v)
        v.n, v.start = (parent.n - off if n is None else n), parent.start + off
        end = off + v.n
        v.n_pad = _pad(v.n) if n_pad is None else n_pad
        assert v.n_pad >= v.n
        v.cap, v.full, v.bound = v.n, {}, None          # (a view never grows)
        v.nvfp4, v.shapes, v.topk = parent.nvfp4, parent.shapes, parent.topk
        v.gate_cap, v.up_cap, v.host = parent.gate_cap, parent.up_cap, parent.host and tensors is None
        v._host = {} if tensors is not None else {k: t[off:end] for k, t in parent._host.items()}
        dev = parent.expert_bounds.device
        # a view of a coded part reads the parent's shared scale bytes (the parent's expand() fills them)
        coded = tensors is None and any(parent.sf6.values())
        v.sf6 = dict(parent.sf6) if coded else {"w13": False, "w2": False}
        object.__setattr__(v, "_sf6_parent", parent if coded else None)     # (not a submodule)
        v._sf6_off, v._sf6_bad = off, None
        v._sf6_views, v._sf6_tmp = [], {}
        if coded:
            parent._sf6_views.append(v)
        for name in ("w13", "w2"):
            for suffix in ("weight", "weight_scale"):
                t = getattr(parent, f"{name}_{suffix}")[off:end] if tensors is None else tensors[f"{name}_{suffix}"]
                v.register_buffer(f"{name}_{suffix}", t, persistent=False)
            if parent.nvfp4:
                v.register_buffer(f"{name}_weight_amax", getattr(parent, f"{name}_weight_amax")[off:end],
                                  persistent=False)
                if v.sf6[name]:
                    v.register_buffer(f"{name}_scale6", getattr(parent, f"{name}_scale6")[off:end], persistent=False)
                    v.register_buffer(f"{name}_amax6", getattr(parent, f"{name}_amax6")[off:end], persistent=False)
                v.register_buffer(f"{name}_weight_outer_scale_denominator",
                                  getattr(parent, f"{name}_weight_outer_scale_denominator"), persistent=False)
        v.register_buffer("expert_bounds", torch.tensor([v.start, v.start + v.n], dtype=torch.int32, device=dev),
                          persistent=False)
        v.register_buffer("counts", torch.zeros(v.n_pad, dtype=torch.int32, device=dev), persistent=False)
        v.register_buffer("counters", torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=dev), persistent=False)
        v.register_buffer("ones", torch.ones(v.n_pad, dtype=torch.float32, device=dev), persistent=False)
        return v

    def warm(self):
        if self.n:
            load_kernels((self.w13_weight, self.w2_weight), (self.w13_weight_scale, self.w2_weight_scale), self.topk)

    def plan(self, tokens):
        return expert_plan(tokens, self.topk, self.n_pad, self.nvfp4, self.shapes)

    def scales(self, name):
        if not self.nvfp4:
            return None, None
        return getattr(self, f"{name}_weight_amax"), getattr(self, f"{name}_weight_outer_scale_denominator")

    # ---- 6-bit scale codes (ink2/sf6.py) ----
    def mega_scales(self, name):
        """(amax, denominator) for the megakernel's path: with coded scales the amax times 2^8"""
        if not self.nvfp4:
            return None, None
        amax = self.whole(f"{name}_amax6" if self.sf6[name] else f"{name}_weight_amax")
        return amax, getattr(self, f"{name}_weight_outer_scale_denominator")

    def mega_scale_tensor(self, name):
        """the scale tensor the megakernel maps (uint8): the codes, or the bytes"""
        return self.whole(f"{name}_scale6") if self.sf6[name] else self.whole(f"{name}_weight_scale").view(torch.uint8)

    def mega_weight(self, name):
        """the weight tensor the megakernel maps (uint8)"""
        return self.whole(f"{name}_weight").view(torch.uint8)

    def expand(self):
        """the coded scales as bytes in the shared buffer, in stream order: before any call of the image's kernels
        on this part (or a view of it). The megakernel's calls do not need it."""
        p = self._sf6_parent or self
        for name in ("w13", "w2"):
            if p.sf6[name]:
                p._sf6_k.unpack(getattr(p, f"{name}_weight_scale"), getattr(p, f"{name}_scale6"))

    def store_scales(self, name, a, b, bytes_):
        """load: experts [a, b) of projection `name` <- scale bytes [b - a, rows, cols / 16] (in the engine's layout)"""
        self._sf6_k.pack(self.whole(f"{name}_scale6")[a:b], bytes_, self._sf6_bad[("w13", "w2").index(name):])

    def uncode(self, name, bytes_):
        """this projection's scales keep their bytes after all (a scale outside the code range): a tensor of its own
        (bytes_: over the part's cap experts)"""
        assert bytes_.shape[0] == self.cap
        self.sf6[name] = False
        delattr(self, f"{name}_scale6")
        self.full.pop(f"{name}_scale6", None)
        codes = self.tails.pop(f"{name}_scale6", None)
        if codes is not None:
            codes[0].free()
        self._own(f"{name}_weight_scale", bytes_)
        for v in self._sf6_views:
            v.sf6[name] = False
            delattr(v, f"{name}_scale6")
            v.register_buffer(f"{name}_weight_scale", bytes_[v._sf6_off:v._sf6_off + v.n], persistent=False)

    def finish(self):
        """after the weights are loaded: the megakernel path's amax"""
        for name in ("w13", "w2"):
            if self.nvfp4 and self.sf6[name]:
                self.whole(f"{name}_amax6").copy_(self.whole(f"{name}_weight_amax") * 256.0)

    def row_bytes(self, name, s):
        """expert s's tensor `name` (one of the four weight tensors) as the image stores it: for coded scales, unpacked
        into a kept buffer (valid in stream order until the next call)"""
        proj = name.split("_")[0]
        if not (name.endswith("weight_scale") and self.sf6[proj]):
            return getattr(self, name)[s]
        tmp = self._sf6_tmp.get(proj)
        if tmp is None:
            tmp = self._sf6_tmp[proj] = torch.empty_like(getattr(self, name)[0])
        self._sf6_k.unpack(tmp, getattr(self, f"{proj}_scale6")[s])
        return tmp

    def route_only(self, x, gate, is_padding):
        """this part's routing of x: (src2dst, gammas, tiles, plan) (the Grace band's job comes from it)"""
        plan = self.plan(x.shape[0])
        routing, _ = route(x, gate.weight, gate.bias, self.counters, self.counts, gate.topk, gate.route_scale,
                           self.expert_bounds, plan, *self.scales("w13"), is_padding)
        src2dst, gammas, _, tiles = routing
        return src2dst, gammas, tiles, plan

    def _gemm(self, quantized, name, tiles, plan, projection):
        act, act_scale, row_scale = quantized
        return bmm(act, act_scale, row_scale, getattr(self, f"{name}_weight"), getattr(self, f"{name}_weight_scale"),
                   self.ones, tiles, plan, projection)

    def route_part(self, x, gate, is_padding):
        """this part's routing and quantized rows of x (the first half of forward)"""
        plan = self.plan(x.shape[0])
        routing, quantized = route(x, gate.weight, gate.bias, self.counters, self.counts, gate.topk, gate.route_scale,
                                   self.expert_bounds, plan, *self.scales("w13"), is_padding)
        return routing, quantized, plan

    def forward(self, x, gate, is_padding):
        return self.compute(*self.route_part(x, gate, is_padding))

    def compute(self, routing, quantized, plan):
        """the experts' GEMMs over route_part's layout (the second half of forward)"""
        src2dst, gammas, rows, tiles = routing
        gate_up = self._gemm(quantized, "w13", tiles, plan, 0)
        m = plan.max_ctas
        activated = swiglu_quantize(gate_up, gammas, self.gate_cap, self.up_cap,
                                    (rows, tiles[2 * m + 2:], tiles[:m]), plan.tile, *self.scales("w2"))
        del gate_up
        down = self._gemm(activated, "w2", tiles, plan, 1)
        return down, src2dst, tiles


class SplitExperts(nn.Module):
    """the checkpoint's expert parameters as placeholders whose loaders fill the two parts (permuted, shuffled and
    swizzled as the image's Inkling2Experts does)"""

    def __init__(self, config, quant_format, layer_id):
        super().__init__()
        E = config.n_routed_experts
        pl = _placement()
        order = pl["layers"].get(str(layer_id)) or list(range(E))
        assert sorted(order) == list(range(E)), f"layer {layer_id}: placement is not a permutation"
        H = int(pl["hot"].get(str(layer_id), os.environ.get("INK2_HOT", "192")))
        self.layer_id, self.E, self.H = layer_id, E, H
        self.perm = torch.tensor(order, dtype=torch.long, device="cpu")   # new index -> checkpoint expert
        # INK2_EXPERT_OVERRIDE=dir: layer{L}.safetensors replaces this layer's routed experts (checkpoint names and raw
        # layout, all experts, metadata "format": nvfp4 | mxfp8), possibly in another format than the checkpoint's; the
        # checkpoint's own tensors for the layer are then accepted and dropped
        self._ovr = _override_file(layer_id)
        ckpt_format = quant_format
        if self._ovr is not None:
            quant_format = self._ovr[1]
        self.nvfp4 = quant_format == "nvfp4"
        ckpt_nvfp4 = ckpt_format == "nvfp4"
        hidden, inter = config.hidden_size, config.intermediate_size
        shapes = ((2 * inter, hidden), (hidden, inter))
        args = (self.nvfp4, shapes, config.num_experts_per_tok, config.mlp_gate_softcap, config.mlp_up_softcap)
        # 6-bit scale codes for the part in GPU memory (NVFP4 layers; ink2/sf6.py): the shared scale bytes are sized
        # for the largest hot set of the placement
        sf6_max = _sf6_max(pl, E, H) if (_SF6 and self.nvfp4 and 0 < H < E) else 0
        # INK2_GROW (ink2/grow.py): the hot part's tensors hold more experts than H; decode-sized calls compute the
        # positions below a bound that can move from GPU memory, every other call keeps [0, H)
        from ink2 import grow as _grow
        cap = _grow.capacity(layer_id, H, E, self.nvfp4) if _MEGA else 0
        self.hot = _Part(H, 0, *args, host=False, sf6_max=sf6_max, cap=cap)
        self.cold = _Part(E - H, H, *args, host=True)
        from ink2 import debug as _dbg
        _dbg.register(layer_id, "hot", self.hot)
        _dbg.register(layer_id, "cold", self.cold)
        # prefill staging (ink2/stage.py): prompt chunks read positions [H, H + K) from a buffer in GPU memory
        self.stage = _stage.attach(layer_id, self.hot, self.cold, _Part.view, _pad(max(
            max(int(h), E - int(h)) for h in (list(pl["hot"].values()) or [H])))) if H else None
        if self.stage is not None:
            for name, part in zip(("staged", "rest", "hot (staged calls)"), self.stage.parts):
                _dbg.register(layer_id, name, part)
        # the RTX band (ink2/band.py): positions [H, H + W) also run as TR3 on the RTX for decode-sized calls; the
        # Grace part keeps their native copies for prefill; decode reads only the tail [H + W, E) from Grace memory
        from ink2 import band as _band
        W = int(pl.get("warm", {}).get(str(layer_id), 0)) if _band.ENABLE else 0
        self.W, self.band, self.tail = W, None, None
        if _band.OFFICIAL and not pl.get("warm"):
            raise RuntimeError(f"INK2_BAND=official: the placement {os.environ.get('INK2_PLACEMENT', '(none)')} has no "
                               '"warm" counts (tools/mkplace4.py writes them); nothing would go to the RTX')
        if W:
            assert 0 < W < E - H, f"layer {layer_id}: warm band {W} does not fit beside {H} hot experts"
            self.tail = _Part.view(self.cold, W)
            dev = torch.device("cuda", torch.cuda.current_device())
            if _band.OFFICIAL:
                # the exact band (ink2/band4.py): the same experts' official bytes on the RTX, loaded from the Grace
                # part at the first forward; it takes route3 calls only
                from ink2 import graceband as _gb0
                if not _ROUTE3 or _gb0.ENABLE:
                    raise RuntimeError("INK2_BAND=official needs INK2_ROUTE3=1 and no INK2_GRACE")
                from ink2 import band4 as _band4
                self.band = _band4.LayerBand4(layer_id, H, W, self.perm, config.num_experts_per_tok, dev, self.nvfp4)
            else:
                self.band = _band.LayerBand(layer_id, H, W, self.perm, config.num_experts_per_tok, dev)
            from ink2 import graceband as _gb
            _gb.register(layer_id, self)
            _dbg.register(layer_id, "tail", self.tail)
            _dbg.register(layer_id, "band", self.band)
            if _ROUTE5 and _ROUTE3 and not _gb.ENABLE:
                # built, loaded and its scratch allocated now: nothing of that may happen during a graph capture
                from ink2 import route5 as _r5
                _r5.setup(dev)
        # INK2_MEGA: the layer's tensor maps for the megakernel (built and loaded now, as route5's kernel)
        self.mega = None
        from ink2 import mega as _mega0
        if _MEGA and (self.nvfp4 or _mega0.MXFP8) and 0 < H < E:
            from ink2 import band as _band0, graceband as _gb1
            if not (_ROUTE5 and _ROUTE3) or _gb1.ENABLE or (W and not _band0.OFFICIAL and _band0.EARLY):
                raise RuntimeError("INK2_MEGA=1 needs INK2_ROUTE5=1 and INK2_ROUTE3=1, and neither INK2_GRACE nor "
                                   "INK2_BAND_EARLY")
            from ink2 import mega as _mega
            from ink2 import route5 as _r5
            dev = torch.device("cuda", torch.cuda.current_device())
            _r5.setup(dev)
            self.mega = _mega.LayerMega(self.hot, self.tail if W else self.cold, dev)
            if not W:
                self.noband = _r5.NoBand(H, dev, config.num_experts_per_tok)
            else:
                # INK2_BAND_PEER: the RTX's persistent kernel can take this layer's band calls (ink2/peer.py)
                from ink2 import peer as _peer
                if _peer.ENABLE and (self.nvfp4 or _peer.MXFP8 or not _band0.OFFICIAL):
                    from ink2 import band4 as _b4
                    _peer.register(self.band, (_b4 if _band0.OFFICIAL else _band0).peer_backend(), dev, _BAND_MIN_T,
                                   min(self._mega_rows(), getattr(self.band, "max_tokens", _BAND_MAX)))
        # the growing hot part's bound and its copies (after the megakernel's maps: it needs them)
        self.grow = None
        if self.hot.cap > H:
            if self.mega is None or W:
                raise RuntimeError(f"INK2_GROW: layer {layer_id} cannot grow (it needs the megakernel and no RTX band)")
            self.grow = _grow.attach(layer_id, self)
        wdt = torch.uint8 if ckpt_nvfp4 else torch.float8_e4m3fn          # placeholders: the checkpoint's names
        sdt = torch.float8_e4m3fn if ckpt_nvfp4 else torch.uint8
        for name in ("w13", "w2"):
            self._placeholder(f"{name}_weight", wdt, self._load_weight)
            self._placeholder(f"{name}_weight_scale", sdt, self._load_scale)
            if ckpt_nvfp4:
                self._placeholder(f"{name}_weight_amax", torch.float32, self._load_amax)
                self._placeholder(f"{name}_weight_outer_scale_denominator", torch.float32, self._load_denom)
        if self._ovr is not None:
            self._load_override()

    @staticmethod
    def _mega_rows():
        from ink2 import mega as _mega
        from ink2 import route3 as _r3
        return min(_mega.MAX_TOKENS, _r3.MAX_TOKENS)

    def _placeholder(self, name, dtype, loader):
        p = nn.Parameter(torch.empty(0, dtype=dtype, device="cpu"), requires_grad=False)
        p._ink2_name = name
        set_weight_attrs(p, {"weight_loader": loader})
        self.register_parameter(name, p)

    def _split(self, name, loaded, transform):
        """loaded [E, ...] -> permuted -> parts (transformed per expert, in chunks on the GPU)"""
        dev = self.hot.expert_bounds.device
        proj = name.split("_")[0]
        coded = name.endswith("weight_scale") and self.hot.sf6.get(proj, False)
        for part, lo, hi in ((self.hot, 0, self.H), (self.cold, self.H, self.E)):
            dst = getattr(part, name)
            host = part._host.get(name)
            for c0 in range(lo, hi, 16):
                c1 = min(c0 + 16, hi)
                src = loaded[self.perm[c0:c1]].to(dev, non_blocking=False)
                out = transform(src) if transform is not None else src
                if coded and part is self.hot:
                    part.store_scales(proj, c0 - lo, c1 - lo, out.contiguous())
                    continue
                if coded:       # the Grace part keeps bytes; a swap may bring any of them in: all must fit a code
                    self.hot._sf6_k.span(out.contiguous(), self.hot._sf6_bad[("w13", "w2").index(proj):])
                if host is not None:
                    host[c0 - lo:c1 - lo].copy_(out.cpu())
                else:
                    dst[c0 - lo:c1 - lo].copy_(out)
        if coded:
            bad = int(self.hot._sf6_bad[("w13", "w2").index(proj)])
            if bad:
                # this tensor keeps its bytes in GPU memory: loaded again, as bytes
                # (over the part's whole capacity: the positions behind H are filled when they are promoted)
                plain = self.hot._alloc(name, (self.hot.cap, *getattr(self.cold, name).shape[1:]),
                                        getattr(self.cold, name).dtype, dev)
                for c0 in range(0, self.H, 16):
                    c1 = min(c0 + 16, self.H)
                    plain[c0:c1].copy_(transform(loaded[self.perm[c0:c1]].to(dev, non_blocking=False)))
                self.hot.uncode(proj, plain)
                torch.cuda.empty_cache()            # (the codes' block goes back to the device)
                if self.mega is not None:           # its tensor maps were built over the codes
                    from ink2 import mega as _mega
                    self.mega = _mega.LayerMega(self.hot, self.tail if self.W else self.cold, dev)
                _LOG(f"layer {self.layer_id}: {bad:,} scale bytes of {name} lie outside {_sf6.LO}..{_sf6.HI}: this "
                     f"tensor keeps its scale bytes in GPU memory ({plain.numel() / 2 ** 20:.0f} MiB instead of "
                     f"{plain.numel() * 3 / 4 / 2 ** 20:.0f}; the KV cache is smaller by the difference)")

    def _load_override(self):
        from safetensors import safe_open
        path, fmt = self._ovr
        pre = f"model.llm.layers.{self.layer_id}.mlp.experts."
        with safe_open(path, "pt", device="cpu") as f:
            for name in ("w13", "w2"):
                self._split(f"{name}_weight", f.get_tensor(pre + f"{name}_weight"), shuffle_rows)
                self._split(f"{name}_weight_scale", f.get_tensor(pre + f"{name}_weight_scale"),
                            lambda t: swizzle_block_scales(shuffle_rows(t)))
                if fmt == "nvfp4":
                    self._split(f"{name}_weight_amax", f.get_tensor(pre + f"{name}_weight_amax"), None)
                    d = f.get_tensor(pre + f"{name}_weight_outer_scale_denominator").reshape(1)
                    for part in (self.hot, self.cold):
                        getattr(part, f"{name}_weight_outer_scale_denominator").copy_(d)
        _LOG(f"layer {self.layer_id}: experts from {path} ({fmt})")

    def _load_weight(self, param, loaded):
        if self._ovr is not None:
            return
        self._split(param._ink2_name, loaded, shuffle_rows)

    def _load_scale(self, param, loaded):
        if self._ovr is not None:
            return
        self._split(param._ink2_name, loaded, lambda t: swizzle_block_scales(shuffle_rows(t)))

    def _load_amax(self, param, loaded):
        if self._ovr is not None:
            return
        self._split(param._ink2_name, loaded, None)

    def _load_denom(self, param, loaded):
        if self._ovr is not None:
            return
        for part in (self.hot, self.cold):
            getattr(part, param._ink2_name).copy_(loaded.reshape(1))


class SplitMoE(nn.Module):
    """drop-in for the image's Inkling2MoE (one rank, reduce=True only)"""

    def __init__(self, config, quant_format, layer_id):
        super().__init__()
        assert config.n_shared_experts == 0
        self.gate = _moe.Inkling2Gate(config)
        self.experts = SplitExperts(config, quant_format, layer_id)
        perm = self.experts.perm

        def gate_loader(param, loaded, _perm=perm):
            param.data.copy_(loaded[_perm].to(param.device))
        for p in (self.gate.weight, self.gate.bias):
            p.weight_loader = gate_loader        # (set_weight_attrs refuses to overwrite the default loader)
        # equal selection keys go to the lower checkpoint id: the ids lie behind the gate bias (ink2/tie.py)
        from ink2 import tie as _tie
        if _tie.ENABLE:
            _tie.attach(self, perm)
        self._warmed = False
        self.register_buffer("_count_acc", None, persistent=False)
        self.register_buffer("_count_band", None, persistent=False)
        from ink2.follow import FOLLOW
        if _COUNT or FOLLOW is not None:
            dev = torch.device("cuda", torch.cuda.current_device())
            acc = (FOLLOW.counter(layer_id, config.num_hidden_layers, self.experts.E, dev) if FOLLOW is not None
                   else torch.zeros(self.experts.E, dtype=torch.int64, device=dev))
            self.register_buffer("_count_acc", acc, persistent=False)
            if FOLLOW is not None and FOLLOW.band_promotion(self.experts.band):
                # rows the exact band serves, by position, counted by route3 (the promotion can move band experts)
                accb = FOLLOW.counter(layer_id, config.num_hidden_layers, self.experts.E, dev, band=True)
                self.register_buffer("_count_band", accb, persistent=False)
            if _COUNT:
                _COUNTERS[layer_id] = (perm, self._count_acc)
            if FOLLOW is not None:
                FOLLOW.register(layer_id, self)

    def forward(self, x, reduce=True, push=None, lora=None):
        if lora is not None or push is not None or not reduce:
            raise NotImplementedError("INK2 split experts: one rank, reduced output only")
        # vLLM's first forward is its memory profile run (attention skipped: the MoE input is not a real hidden state).
        # It takes the path of a prompt chunk whatever its size (two-tier, or staged with INK2_STAGE_GB), which also
        # keeps vLLM's memory profile the same with and without an RTX band.
        first = not self._warmed
        if not self._warmed:
            from ink2 import tie as _tie
            _tie.check(self, self.experts.perm)
            if self.experts.grow is not None:           # (the weights are loaded: the growing part's first fill)
                self.experts.grow.fill()
            self.experts.hot.finish()
            self.experts.hot.expand()
            self.experts.hot.warm()
            self.experts.cold.warm()
            if self.experts.tail is not None:
                self.experts.tail.warm()
            if self.experts.stage is not None:
                for part in self.experts.stage.parts:
                    part.warm()
            if hasattr(self.experts.band, "load"):    # the exact band: its experts from the loaded checkpoint, now
                self.experts.band.load(self.experts.cold)    # (the first forward is vLLM's warm-up: no graph yet)
            self._warmed = True
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
        x = x.contiguous()
        ex = self.experts
        topk = self.gate.topk
        if not ex.cold.n or not ex.hot.n:
            ex.hot.expand()
            down, src2dst, _ = (ex.hot if ex.hot.n else ex.cold)(x, self.gate, is_padding)
            out = combine(down, src2dst, topk, x.dtype)
        elif ex.band is not None and not first and _BAND_MIN_T <= x.shape[0] <= getattr(ex.band, "max_tokens", _BAND_MAX):
            out = self._forward_band(x, is_padding, topk)
        elif ex.mega is not None and ex.band is None and not first and x.shape[0] <= self._mega_max():
            out = self._forward_mega(x, is_padding)
        elif ex.stage is not None and (staged := _stage.staged(x.shape[0]))[0]:
            out = self._forward_staged(x, is_padding, topk, staged[1])
        else:
            from ink2 import debug as _dbg
            _dbg.sync(f"before layer {ex.layer_id} T={x.shape[0]} (two-tier)")
            ex.hot.expand()
            if _PARALLEL and x.shape[0] <= _PAR_MAX:
                main, side = torch.cuda.current_stream(), _side_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    cold = ex.cold(x, self.gate, is_padding)
                hot = ex.hot(x, self.gate, is_padding)
                main.wait_stream(side)
            else:
                hot = ex.hot(x, self.gate, is_padding)
                cold = ex.cold(x, self.gate, is_padding)
            # one combine over both parts' rows: each token's 8 rows are summed in fp32 in selection order and rounded
            # once, so the output does not depend on which part holds an expert (placement changes, INK2_FOLLOW)
            acc = self._count_acc if (self._count_acc is not None and x.shape[0] <= _COUNT_MAX) else None
            (dh, sh, th), (dc, sc, tc) = hot, cold
            _dbg.sync(f"hot + cold parts, layer {ex.layer_id} T={x.shape[0]} (two-tier)")
            out = combine2(dh, sh, th, dc, sc, tc, topk, x.dtype, ex.hot.plan(x.shape[0]).tile, ex.H, acc)
            _dbg.sync(f"combine, layer {ex.layer_id} T={x.shape[0]} (two-tier)")
            if acc is not None and _COUNT:
                _count_start(x.device)
        if first and ex.mega is not None:
            # the megakernel's buffers, once per GPU, at vLLM's first forward (after the staging path has set up its
            # workspace, which they share)
            from ink2 import mega as _mega
            _mega.buffers(x.device, ex.nvfp4)
        return out

    @staticmethod
    def _mega_max():
        from ink2 import mega as _mega
        from ink2 import route3 as _r3
        return min(_mega.MAX_TOKENS, _r3.MAX_TOKENS)

    def _forward_mega(self, x, is_padding, band=None):
        """INK2_MEGA, a decode-sized call: route5 in megakernel mode (the layout of the hot part and
        of the part in host memory, the band's slot as before), then the megakernel; with a band, the RTX computes its
        part meanwhile and sets the slot's done word after its partial, which the megakernel's combine waits for"""
        ex, T = self.experts, x.shape[0]
        from ink2 import debug as _dbg
        from ink2 import mega as _mega
        from ink2 import route5 as _r5
        main = torch.cuda.current_stream()
        lay, _ = _mega.buffers(x.device, ex.nvfp4)
        acc = self._count_acc if (self._count_acc is not None and T <= _COUNT_MAX) else None
        out = torch.empty((T, x.shape[1]), dtype=x.dtype, device=x.device)
        if band is None:
            _r5.route5_mega(x, self.gate, ex.hot, ex.cold, ex.noband, is_padding, lay, write_x=False, count_parts=acc)
            _dbg.sync(f"route5 (megakernel mode), layer {ex.layer_id} T={T}")
            ex.mega.launch(out, T)
        else:
            cb = self._count_band if T <= _COUNT_MAX else None
            from ink2 import peer as _peer
            live = _peer.call(band) if _peer.ENABLE else None
            _r5.route5_mega(x, self.gate, ex.hot, ex.tail, band, is_padding, lay, write_x=True, count_band=cb,
                            count_parts=acc, done=band.done_g, peer=live)
            if live is not None:
                # INK2_BAND_PEER: the RTX's persistent kernel takes the call from the mailbox route5 writes and sets
                # the done word after its partial; nothing is launched on the RTX here, and nothing is joined
                _dbg.sync(f"route5 (megakernel mode, band mailbox), layer {ex.layer_id} T={T}")
                ex.mega.launch(out, T, extra=band.y_g[:T], extra_done=band.done_g)
            else:
                band.ev_go.record(main)                         # the band slot is written
                _dbg.sync(f"route5 (megakernel mode), layer {ex.layer_id} T={T}")
                band.run(T, done=True)
                # band.run's stream context ends by making the RTX's default stream current there, and vLLM keeps its
                # own record of the current stream (it patches torch.cuda.set_stream): make this forward's stream the
                # current one again, as the stream context of the side stream does on the other paths
                torch.cuda.set_stream(main)
                ex.mega.launch(out, T, extra=band.y_g[:T], extra_done=band.done_g)
                # the RTX stream joins here (a CUDA graph must end joined); the megakernel itself waited for the done word
                main.wait_event(band.ev_done)
        _dbg.sync(f"megakernel, layer {ex.layer_id} T={T}")
        if acc is not None and _COUNT:
            _count_start(x.device)
        _dbg.note(ex.layer_id, T, False, x, out)
        return out

    def _forward_staged(self, x, is_padding, topk, cap):
        """prompt chunk with staging (ink2/stage.py): the staged part (from the buffer in GPU memory), the rest of the
        Grace part (in place), then the hot part, through the image's kernels with kept buffers: one part's rows and
        GEMM outputs at a time (a part's down projection takes the place of its gate/up output and its activation
        the place of its quantized input, as they do where the allocator hands a freed block out again); the first
        two parts' rows are kept in g; the same sum as combine2's."""
        ex, st, T = self.experts, self.experts.stage, x.shape[0]
        from ink2 import debug as _dbg
        _dbg.sync(f"before layer {ex.layer_id} T={T} (staged)")
        # 6-bit scale codes (ink2/sf6.py): the hot part's scale bytes are unpacked on the side stream while the first
        # two parts run (they read the staging buffer and Grace memory); the hot part waits for them
        unpacking = any(ex.hot.sf6.values())
        if unpacking:
            main, side = torch.cuda.current_stream(), _side_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                ex.hot.expand()
        st.ready(cap)
        late = _stage.LATE and cap is None              # (a forward outside the CUDA graphs: ink2/stage.py)
        gate = self.gate
        buf, g, mem = st.workspace(T, x.shape[1])
        partials = k_group_partials(x, gate.weight)     # the router GEMV, once for the three parts
        src = []
        for part in st.parts:                           # staged, rest, hot
            if unpacking and part is st.hot:
                main.wait_stream(side)
            plan = st.plan(T, part)
            (src2dst, gammas, rows, tiles), quantized = _stage.route_into(mem, partials, x, gate, part, plan, is_padding)
            if late and part is st.part:
                st.join()                               # the staged part's GEMM is the buffer's first reader
            _stage.bmm_into(buf, quantized, part.w13_weight, part.w13_weight_scale, part.ones, tiles, plan, 0)
            m = plan.max_ctas
            activated = _stage.situ_into(mem, buf, gammas, part.gate_cap, part.up_cap,
                                         (rows, tiles[2 * m + 2:], tiles[:m]), plan.tile, *part.scales("w2"))
            _stage.bmm_into(buf, activated, part.w2_weight, part.w2_weight_scale, part.ones, tiles, plan, 1)
            src.append(src2dst)
            if part is st.hot:
                break
            _stage.gather(buf, src2dst, g, topk)
            if part is st.rest:
                _dbg.sync(f"staged + rest parts, layer {ex.layer_id} T={T} (staged)")
                st.start_next()                         # the link is free: the next layer's experts start moving
        out = _stage.combine(g, src[0], src[1], buf, src[2], topk, x.dtype)
        if late:
            st.start_next_last()                        # G is read: the rest of the next layer's copy starts
        _dbg.sync(f"hot part + combine, layer {ex.layer_id} T={T} (staged)")
        return out

    def _forward_band(self, x, is_padding, topk):
        """decode-sized call with the RTX band: band rows out first (side stream), the RTX computes them while the
        GB300 runs the hot part (main) and the Grace tail (side); one combine adds all three"""
        ex, b, T = self.experts, self.experts.band, x.shape[0]
        from ink2 import graceband as _gb
        from ink2 import debug as _dbg
        _dbg.sync(f"before layer {ex.layer_id} T={T}")
        _dbg.note(ex.layer_id, T, _gb.ENABLE and T >= _gb.MIN_T, x)
        main, side = torch.cuda.current_stream(), _side_stream()
        if ex.mega is not None and T <= self._mega_max():
            return self._forward_mega(x, is_padding, band=b)
        ex.hot.expand()
        if _ROUTE3 and not _gb.ENABLE:
            from ink2 import route3 as _r3
            if T <= _r3.MAX_TOKENS:
                from ink2 import band as _band
                early = _band.EARLY and getattr(b.band, "gsu", None) is not None
                if early:       # the rows to the slot now: the RTX stages and rotates them while route3 runs
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        _band.copy_rows(x, b.x_g[:T])
                        b.ev_x.record(side)
                    b.run_x(T)
                cb = self._count_band if T <= _COUNT_MAX else None
                if _ROUTE5:
                    from ink2 import route5 as _r5
                    route_once = _r5.route5
                else:
                    route_once = _r3.route3
                (ra, qa, pa), (rc, qc, pc) = route_once(x, self.gate, ex.hot, ex.tail, b, is_padding, write_x=not early,
                                                        count=cb)
                b.ev_go.record(main)                                # the band slot is written
                _dbg.sync(f"route3, layer {ex.layer_id} T={T}")
                b.run(T, early=early)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    tail = ex.tail.compute(rc, qc, pc)
                hot = ex.hot.compute(ra, qa, pa)
                main.wait_stream(side)
                main.wait_event(b.ev_done)
                _dbg.sync(f"route3 parts + band, layer {ex.layer_id} T={T}")
                acc = self._count_acc if (self._count_acc is not None and T <= _COUNT_MAX) else None
                (dh, sh, th), (dt, st, tt) = hot, tail
                out = combine2(dh, sh, th, dt, st, tt, topk, x.dtype, pa.tile, ex.H + ex.W, acc, extra=b.y_g[:T],
                               runtime_na=hasattr(b, "q_g"))        # (the exact band: one combine kernel for every layer)
                _dbg.note(ex.layer_id, T, False, x, out)
                return out
        side.wait_stream(main)
        with torch.cuda.stream(side):
            bp = expert_plan(T, topk, b.n_pad, False, ex.cold.shapes)
            if _dbg.ENABLE:
                _dbg.probe_band(b, ex.layer_id, T)
            (src, gam, _, tiles), _ = route(x, self.gate.weight, self.gate.bias, b.counters, b.counts, topk,
                                            self.gate.route_scale, b.bounds, bp, None, None, is_padding)
            if _dbg.ENABLE:
                _dbg.sync(f"band route only, layer {ex.layer_id} T={T}")
                _dbg.check_route(ex.layer_id, T, src, gam, tiles, bp, b.W)
            b.send(x, src, gam, tiles, bp.tile)
            b.ev_go.record(side)
        _dbg.sync(f"band route + send, layer {ex.layer_id} T={T}")
        b.run(T)
        _dbg.sync(f"band run (RTX), layer {ex.layer_id} T={T}")
        grace = _gb.ENABLE and T >= _gb.MIN_T
        with torch.cuda.stream(side):
            if grace:      # the tail's job to the Grace cores; the GB300 skips the tail GEMMs
                gt = _gb.tail()
                src_t, gam_t, tiles_t, plan_t = ex.tail.route_only(x, self.gate, is_padding)
                _dbg.sync(f"tail route_only, layer {ex.layer_id} T={T}")
                gt.send_post(ex.layer_id, x, src_t, gam_t, tiles_t, plan_t.tile, 0)
                _dbg.sync(f"grace send_post, layer {ex.layer_id} T={T}")
            else:
                tail = ex.tail(x, self.gate, is_padding)
                _dbg.sync(f"GPU tail, layer {ex.layer_id} T={T}")
        hot = ex.hot(x, self.gate, is_padding)
        _dbg.sync(f"hot part, layer {ex.layer_id} T={T}")
        main.wait_stream(side)
        main.wait_event(b.ev_done)
        acc = self._count_acc if (self._count_acc is not None and T <= _COUNT_MAX) else None
        dh, sh, th = hot
        if grace:
            gt.wait()
            _dbg.sync(f"grace wait, layer {ex.layer_id} T={T}")
            none = torch.full_like(sh, -1)              # no layout rows in a second GPU part
            out = combine2(dh, sh, th, dh, none, th, topk, x.dtype, ex.hot.plan(T).tile, ex.H + ex.W, acc,
                           extra=b.y_g[:T], extra2=gt.partial(T))
            _dbg.sync(f"combine with the grace partial, layer {ex.layer_id} T={T}")
            _dbg.note(ex.layer_id, T, True, x, out, gt.partial(T))
            return out
        dt, st, tt = tail
        out = combine2(dh, sh, th, dt, st, tt, topk, x.dtype, ex.hot.plan(T).tile, ex.H + ex.W, acc,
                       extra=b.y_g[:T])
        _dbg.note(ex.layer_id, T, False, x, out)
        return out


def install():
    """replace Inkling2MoE in the decoder layers (the layer id comes from the constructing decoder layer)"""
    from vllm.models.inkling2 import model as _model
    from ink2 import peak
    peak.install()                       # (it recompiles Inkling2Model.forward: before anything below wraps it)
    orig_init = _model.Inkling2DecoderLayer.__init__

    def __init__(self, config, layer_id, quant_config, prefix):
        if quant_config is not None and not _QC:
            _QC.append(quant_config)
        orig_moe = _model.Inkling2MoE
        _model.Inkling2MoE = lambda cfg, fmt: SplitMoE(cfg, fmt, layer_id)
        try:
            orig_init(self, config, layer_id, quant_config, prefix)
        finally:
            _model.Inkling2MoE = orig_moe
        self.attn._ink2_layer = layer_id                # (ink2/stage.py: its copies start and end at the attention)
        self.attn._ink2_stage = self.mlp.experts.stage
    _model.Inkling2DecoderLayer.__init__ = __init__
    if _stage.ENABLE:
        orig_forward = _model.Inkling2Model.forward

        def forward(self, *args, **kwargs):
            _stage.new_forward()
            return orig_forward(self, *args, **kwargs)
        _model.Inkling2Model.forward = forward
    from ink2 import peer as _peer
    if _peer.ENABLE and not _MEGA:
        _LOG("INK2_BAND_PEER=1 needs INK2_MEGA=1 (the megakernel waits for the band's done word): the band keeps its "
             "chain of launches")
    if _peer.ENABLE:
        # the band's persistent kernel lives for one forward (ink2/peer.py): launched when it starts, told to leave
        # and joined when it ends
        inner_forward = _model.Inkling2Model.forward

        def forward_peer(self, positions, inputs_embeds, *args, **kwargs):
            _peer.begin(inputs_embeds.shape[0])
            out = inner_forward(self, positions, inputs_embeds, *args, **kwargs)
            _peer.end()
            return out
        _model.Inkling2Model.forward = forward_peer
    from ink2 import attn, convmix, convstate, debug, draft8, draftw, embed, follow, graceband, kv8, pdl, pump, qkvr8, tie
    from ink2 import draftw8
    tie.install()                        # before any routing kernel is compiled
    from ink2 import attnsub
    attnsub.install()                    # before stage.install() (it wraps the attention step it finds)
    _stage.install()
    from ink2 import plancap
    plancap.install()                    # eager calls' expert plans in coarse steps (ink2/plancap.py)
    embed.install()
    convmix.install()
    draft8.install()
    draftw8.install()                    # INK2_DRAFT_W8=1: the drafter's weights in int8 (ink2.sh: on with drafting)
    draftw.install()
    draftw.install_graphs()
    from ink2 import draftfuse
    draftfuse.install()                  # INK2_DRAFT_FUSE=1: the draft step's kernels fused (ink2.sh: on with drafting)
    convstate.install()                  # before pdl.install() (ink2/convstate.py)
    kv8.install()                        # INK2_KV_BITS=8: before anything compiles the attention prologue
    attn.install()
    pdl.install()
    from ink2 import warmup
    warmup.install()                     # after plancap and pdl: their kernels and plans are the ones it compiles
    qkvr8.install()
    pump.install()                       # after qkvr8.install() (it wraps the projection)
    follow.install_runner_hook()
    graceband.install_runner_check()
    debug.install_profiler_steps()
    debug.install_memory_report()
    # INK2_HASH_REUSE=1: a returning conversation's prompt block hashes taken over from its previous request
    # (ink2/hashreuse.py; the engine core builds its hasher after the model, so this comes first)
    if os.environ.get("INK2_HASH_REUSE", "1") == "1":
        from ink2 import hashreuse
        hashreuse.install()
        _LOG(f"INK2_HASH_REUSE on (prompts of {hashreuse.MIN_TOKENS:,}+ tokens; {hashreuse.TOKENS:,} tokens kept)")
    # INK2_HOOKS=mod1,mod2: extra measurement modules (each with install()), found in INK2_HOOK_PATH (logit dumps,
    # calibration captures)
    hooks = [h for h in os.environ.get("INK2_HOOKS", "").split(",") if h]
    if hooks:
        import importlib
        for d in reversed(os.environ.get("INK2_HOOK_PATH", "/ink2hooks").split(":")):
            sys.path.insert(0, d)
        for h in hooks:
            importlib.import_module(h).install()
            _LOG(f"hook {h} installed")
    _LOG(f"installed (hot experts per layer: {os.environ.get('INK2_HOT', '192')} unless placed)")
