"""The exact RTX band of the standard profile: each layer's warm experts as their OFFICIAL checkpoint bytes (NVFP4 on
layers 0-39, MXFP8 on 40-47) in the RTX PRO 6000's memory, computed there by rtx4/moe4i.cu with the GB300 path's
numerics: the same quantized rows and activations, the same products, bf16 GEMM outputs. Beside ink2/band.py (the 3-bit
band of the fast profile) with the same pinned slot, events and CUDA-graph structure; split.py picks this module when
INK2_BAND=official (ink2.sh: BAND4=1).

Placement (INK2_PLACEMENT) carries "warm": {"<layer>": W} (tools/mkplace4.py): positions [0, H) hot (GB300 memory),
[H, H + W) on the RTX, [H + W, 384) tail (Grace memory, read in place). The Grace part keeps every non-hot expert's
copy as before: calls of more than 32 rows (prompt chunks) take the two-tier path, and the band's experts are loaded
from those copies at the first forward. The experts in GPU memory and the KV cache do not change.

Per decode-sized call (up to 32 rows), inside vLLM's own CUDA graphs:
  GB300 main stream: route3 (ink2/route3.py, BAND4): the band role stores the row's QUANTIZED form, as the GB300's own
      quantizer makes it for the other two parts, into the layer's pinned slot (NVFP4: 2,304 bytes of e2m1 pairs, 288
      e4m3 block scales, the row amax; MXFP8: 4,608 e4m3 values, 144 exponents), with the local band ids and routing
      weights; an event;
  RTX stream: waits for the event, one kernel stages the slot into the band's scratch (block scales from the GEMM's
      R8c4 layout to row-major), then moe4i's chain (gate/up, activation + its quantization, down, sum of the row's
      band slots) writes the fp32 partial straight into the slot; an event;
  GB300: combine2 waits for that event and adds the partial before its single rounding.

  INK2_BAND4_BUILD (fast)  fast: one tensor-core instruction per 64 inputs, fp32 accumulation in the tensor core, as the
                           GB300's GEMM does; fasti: the same instruction from a zero accumulator each time, results
                           added as 64-bit integers (a row's output cannot depend on the other rows of the call);
                           exact: one instruction per 16-input scale block, integer sums (about twice the time per
                           expert; the reference in tests)
  INK2_RTX_DEVICE (cuda:1), INK2_RTX_HOME (/ink2rtx: moe4i.cu, moe4i.py), INK2_RTX_BUILD (JIT build directory)
  INK2_BAND4_RESERVE_GB (2): RTX memory kept free beside the experts (scratch, CUDA context, kernels)

Promotion (ink2/follow.py, INK2_FOLLOW_BAND > 0): a band expert that a conversation keeps using can trade places with
an expert in GPU memory. The band then needs the demoted expert's bytes: each layer's buffer has one spare slot;
prepare() copies the expert from GPU memory through a pinned host buffer into the spare slot (packed on the RTX),
nothing the band computes with changes meanwhile; once that copy is complete, commit() points the band's tables at
the spare slot, between two forwards, and the old slot becomes the spare. The same experts' bytes in other places, so
the outputs do not depend on the placement. One swap per layer can be in preparation, INK2_FOLLOW_SWAPS (4) in all.
NVFP4 layers only (`movable`): there the RTX forms the same sums as the GB300, so an expert's rows are the same
bits wherever it is computed. An MXFP8 layer's sums are rounded in another order on the RTX (rule `all` of the
placement): its band experts stay where the placement put them.
"""
import contextlib
import os
import sys
import time
from types import SimpleNamespace

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

MAX_TOKENS = 32                           # route3's limit: larger calls take the two-tier path
MAXR = max(1, min(int(os.environ.get("INK2_BAND_MAX", "32")), MAX_TOKENS))
ROWS = -(-MAXR // 8) * 8                  # slot rows: whole 8-row tiles of the block scales' R8c4 layout
BUILD = os.environ.get("INK2_BAND4_BUILD", "fast")
RESERVE = float(os.environ.get("INK2_BAND4_RESERVE_GB", "2")) * 1e9
# one spare slot per NVFP4 layer when band experts can be promoted (ink2/follow.py), and staging buffers for POOL
# demoted experts on their way to the RTX at a time
SPARE = int(os.environ.get("INK2_FOLLOW", "1") == "1" and float(os.environ.get("INK2_FOLLOW_BAND", "0") or 0) > 0)
POOL = max(1, int(os.environ.get("INK2_FOLLOW_SWAPS", "4"))) if SPARE else 1
HID = 4608
_LOG = lambda m: sys.stderr.write(f"INK2_BAND4 {m}\n")
_STATE = {"layers": [], "need": 0, "loaded": 0, "seconds": 0.0, "main": 0}


def _main_free():
    """free memory of the serving GPU (the current device outside this module's RTX blocks), in bytes. The band must
    not take any of it: the log lines of the set-up and of the load say what changed meanwhile."""
    try:
        return torch.cuda.mem_get_info(torch.cuda.current_device())[0]
    except Exception:  # noqa: BLE001
        return 0


def _fail(msg):
    raise RuntimeError(f"INK2_BAND=official (BAND4=1): {msg}")


def _rtx():
    """the band's GPU, its kernel module, scratch and stream (once). A missing or unsuitable second GPU stops the
    start here, with one line that says what is wrong."""
    if "dev" in _STATE:
        return _STATE
    name = os.environ.get("INK2_RTX_DEVICE", "cuda:1")
    dev = torch.device(name)
    seen = torch.cuda.device_count()
    if dev.type != "cuda" or dev.index is None or dev.index >= seen:
        _fail(f"the band needs a second GPU ({name}) and this server sees {seen}; start without BAND4, or attach the "
              "RTX PRO 6000 (ink2.sh: RTX=<its UUID>)")
    gpu, cap = torch.cuda.get_device_name(dev), torch.cuda.get_device_capability(dev)
    if tuple(cap) != (12, 0):
        _fail(f"{name} is {gpu} (compute capability {cap[0]}.{cap[1]}); the band's kernel needs 12.0 (RTX PRO 6000 "
              "Blackwell, its FP4 / FP8 block-scaled tensor-core instructions); start without BAND4")
    home = os.environ.get("INK2_RTX_HOME", "/ink2rtx")
    if not os.path.exists(os.path.join(home, "moe4i.cu")):
        _fail(f"{home}/moe4i.cu not found (ink2.sh mounts the engine's rtx4/ there: RTX_SRC)")
    sys.path.insert(0, home)
    import moe4i
    if BUILD not in ("fast", "fasti", "exact"):
        _fail(f"INK2_BAND4_BUILD is fast (default), fasti or exact, not {BUILD!r}")
    build = os.environ.get("INK2_RTX_BUILD", f"/root/.cache/vllm/moe4i_{BUILD}")
    free0 = _main_free()
    with torch.cuda.device(dev):
        try:
            m = moe4i.load(build=build, fast=BUILD)
        except Exception as e:  # noqa: BLE001
            last = (str(e).strip().splitlines() or [""])[-1][:200]
            _fail(f"building rtx4/moe4i.cu for {gpu} failed ({type(e).__name__}: {last}); the compiler's output is "
                  f"above, the build directory is {build}")
        _STATE.update(dev=dev, gpu=gpu, moe4i=moe4i, m=m, scratch=m.scratch(dev), stream=torch.cuda.Stream(dev))
    _LOG(f"official experts on {gpu} ({name}), {BUILD} build, calls of up to {MAXR} rows; setting up the second GPU took "
         f"{(free0 - _main_free()) / 2 ** 20:.1f} MiB of the serving GPU's free memory")
    return _STATE


def peer_backend():
    """what the band's persistent kernels need of this module (ink2/peer.py): one launch per format, on the grid of
    that format's stream kernels"""
    S = _rtx()
    if "peer" not in S:
        from ink2 import peer as _peer
        mo, m = S["moe4i"], S["m"]
        need = {"exact band, NVFP4": (mo.NVFP4, m.C4), "exact band, MXFP8": (mo.MXFP8, m.C8)}
        S["peer"] = _peer.Backend(mo, m, S["dev"], S["stream"], S["scratch"],
                                  fit=lambda kind: (int(m.peer_fit(S["dev"], need[kind][0])), need[kind][1]),
                                  key=lambda kind: need[kind][0])
    return S["peer"]


@contextlib.contextmanager
def _on_rtx():
    """the RTX and the band's stream as the current device and stream"""
    S = _STATE
    with torch.cuda.device(S["dev"]), torch.cuda.stream(S["stream"]):
        yield S["stream"]


def _event():
    return torch.cuda.Event()


def _movable(fmt):
    """a layer of this format can trade experts with GPU memory"""
    return any(b.movable and b.fmt == fmt for b in _STATE["layers"])


def _pool(fmt):
    """staging buffers of a format: POOL where its layers can trade experts, else the load's one"""
    return POOL if _movable(fmt) else 1


def _staging(fmt):
    """per format, once: the gather index that packs an expert (rtx4/moe4i.py engine_index) and the staging buffers an
    expert passes through in the engine's layout, both on the RTX: one for the load; with promotion POOL of them, each
    with the pinned host buffer a GB300 expert is copied to first and the events of its two copies"""
    S = _STATE
    if ("staging", fmt) not in S:
        mo, dev = S["moe4i"], S["dev"]
        nb = mo.EXPERT_BYTES[fmt]
        sets = []
        for _ in range(_pool(fmt)):
            st = SimpleNamespace(raw=torch.empty(nb, dtype=torch.uint8, device=dev), host=None, amax=None, used=False)
            if _movable(fmt):
                # (allocated and touched now: a first copy into fresh pinned pages would stall a decode step)
                st.host = torch.zeros(nb, dtype=torch.uint8, device="cpu").pin_memory()
                st.amax = torch.zeros(2, dtype=torch.float32, device="cpu").pin_memory()
                st.ev_staged, st.ev_ready = _event(), _event()
            sets.append(st)
        S[("staging", fmt)] = SimpleNamespace(index=mo.engine_index(fmt).to(dev), sets=sets)
    return S[("staging", fmt)]


def _free_set(fmt):
    """a staging set no expert is passing through, or None"""
    for st in _staging(fmt).sets:
        if not st.used or st.ev_ready.query():
            return st
    return None


@triton.jit
def _stage4_kernel(QS, QD, SS, SD, AS, AD, IS, ID, GS, GD, T, NQ: tl.constexpr, NS: tl.constexpr, NI: tl.constexpr,
                   BLOCK: tl.constexpr, NV: tl.constexpr):
    """RTX: the slot (pinned host memory through the RTX's mapping) into RTX memory, by SMs. Values: a flat copy (NQ
    bytes per row). Block scales: from the slot's R8c4 layout over the rows (ops/block_scales.py _scale_offsets for
    token tiles below 128) to the band's row-major rows (NS per row). Program 0 also copies the row amax (NVFP4), the
    ids and the routing weights."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mq = offs < T * NQ
    tl.store(QD + offs, tl.load(QS + offs, mq), mq)
    ms = offs < T * NS
    r = offs // NS
    c = offs % NS
    src = ((r // 8) * (NS // 4) + c // 4) * 32 + (r % 8) * 4 + c % 4
    tl.store(SD + offs, tl.load(SS + src, ms), ms)
    if pid == 0:
        k = tl.arange(0, 256)
        mi = k < T * NI
        tl.store(ID + k, tl.load(IS + k, mi), mi)
        tl.store(GD + k, tl.load(GS + k, mi), mi)
        if NV:
            ma = k < T
            tl.store(AD + k, tl.load(AS + k, ma), ma)


class LayerBand4:
    """one layer's exact band: official experts on the RTX, the pinned slot, the events. The interface split.py's
    _forward_band, route3 and the promotion use: H, W, bounds, counts, counters, ids_g, gam_g, y_g, ev_go, ev_done,
    run(); and q_g / s_g / a_g, the slot's quantized row, which route3 stores instead of LayerBand's bf16 row."""

    max_tokens = MAXR                         # split.py sends larger calls down the two-tier path

    @property
    def peer_kind(self):                      # ink2/peer.py: one persistent kernel per format
        return "exact band, NVFP4" if self.nvfp4 else "exact band, MXFP8"

    def peer_ready(self):
        return self.band is not None          # (its experts are loaded at the first forward)

    def peer_entry(self, table):
        """this layer in the persistent kernels' table: the slot's rows, partial and done word as the RTX maps them
        (ids and routing weights come through the mailbox), the band's tables (the promotion changes the tables'
        contents in place, between forwards)"""
        self.band.peer_layer(table, self.layer, self.q_hr.data_ptr(), self.s_hr.data_ptr(),
                             self.a_hr.data_ptr() if self.nvfp4 else 0, self.y_hr.data_ptr(), self.done_hr.data_ptr())

    def __init__(self, layer, H, W, perm, topk, gb300, nvfp4):
        S = _rtx()
        assert topk == 8, "moe4i and the slot staging are written for 8 picks per row"
        mo = S["moe4i"]
        self.layer, self.H, self.W, self.topk, self.nvfp4 = layer, H, W, topk, nvfp4
        if W > S["m"].NBMAX:
            _fail(f"layer {layer}: {W} experts in the band, the kernel takes {S['m'].NBMAX} per layer (placement)")
        self.fmt = mo.NVFP4 if nvfp4 else mo.MXFP8
        self.movable = bool(SPARE) and nvfp4      # its experts can trade places with experts in GPU memory
        self.band = None                          # built by load(), once the engine's parts hold the checkpoint
        self.nq = HID // 2 if nvfp4 else HID      # slot bytes per row: values, block scales
        self.ns = HID // 16 if nvfp4 else HID // 32
        S["layers"].append(self)
        S["need"] += (W + self.movable) * mo.EXPERT_BYTES[self.fmt]
        with torch.cuda.device(S["dev"]):
            self.ids_r = torch.empty(ROWS, topk, dtype=torch.int32, device=S["dev"])
            self.gam_r = torch.empty(ROWS, topk, dtype=torch.float32, device=S["dev"])
        # the slot: pinned host memory with device views on both GPUs (vLLM builds the model under a CUDA default
        # device: every host tensor names its device)
        self.q_h = torch.zeros(ROWS, self.nq, dtype=torch.uint8, device="cpu").pin_memory()
        self.s_h = torch.zeros(ROWS, self.ns, dtype=torch.uint8, device="cpu").pin_memory()   # R8c4 over the rows
        self.a_h = torch.zeros(ROWS, dtype=torch.float32, device="cpu").pin_memory()
        self.ids_h = torch.full((ROWS, topk), -1, dtype=torch.int32, device="cpu").pin_memory()
        self.gam_h = torch.zeros(ROWS, topk, dtype=torch.float32, device="cpu").pin_memory()
        self.y_h = torch.zeros(ROWS, HID, dtype=torch.float32, device="cpu").pin_memory()
        # the partial's done word (INK2_MEGA): set by the RTX stream after the partial, zeroed by route5 (ink2/mega.py)
        from ink2 import mega as _mega
        self.done_h, self.done_g, self.done_hr = _mega.done_word(layer, (gb300, S["dev"]))
        with torch.cuda.device(gb300):
            # route3's band role stores through these as it stores a part's rows (ops/moe.py _store_x), so they carry
            # the parts' dtypes: values (NVFP4: uint8 pairs, MXFP8: e4m3), block scales (e4m3, uint8), and the "row
            # scale" word, which for the band is the row amax (the RTX forms (amax * w_amax[e]) * rcp per pick)
            qdt, sdt = (torch.uint8, torch.float8_e4m3fn) if nvfp4 else (torch.float8_e4m3fn, torch.uint8)
            self.q_g = get_accelerator_view_from_cpu_tensor(self.q_h.view(qdt))
            self.s_g = get_accelerator_view_from_cpu_tensor(self.s_h.view(sdt))
            self.a_g = get_accelerator_view_from_cpu_tensor(self.a_h)
            self.ids_g = get_accelerator_view_from_cpu_tensor(self.ids_h)
            self.gam_g = get_accelerator_view_from_cpu_tensor(self.gam_h)
            self.y_g = get_accelerator_view_from_cpu_tensor(self.y_h)
        with torch.cuda.device(S["dev"]):
            self.q_hr = get_accelerator_view_from_cpu_tensor(self.q_h)
            self.s_hr = get_accelerator_view_from_cpu_tensor(self.s_h)
            self.a_hr = get_accelerator_view_from_cpu_tensor(self.a_h)
            self.ids_hr = get_accelerator_view_from_cpu_tensor(self.ids_h)
            self.gam_hr = get_accelerator_view_from_cpu_tensor(self.gam_h)
            self.y_hr = get_accelerator_view_from_cpu_tensor(self.y_h)
        self.ev_go, self.ev_done = torch.cuda.Event(), torch.cuda.Event()
        from vllm.models.inkling2.ops.moe import NUM_COUNTERS
        with torch.cuda.device(gb300):    # route state in the band's name (the eager checks of ink2/debug.py read it)
            self.bounds = torch.tensor([H, H + W], dtype=torch.int32, device=gb300)
            self.n_pad = 256 if W <= 256 else -(-W // 64) * 64
            self.counts = torch.zeros(self.n_pad, dtype=torch.int32, device=gb300)
            self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=gb300)

    def load(self, cold_part):
        """at the first forward (vLLM's warm-up, before any graph capture), when the checkpoint is in the engine's
        parts: the warm experts = positions [0, W) of the Grace part (host memory; rows shuffled and block scales
        swizzled as the image stores them), each copied to the RTX and packed in the tensor core's register order by
        one gather into its slot of the layer's buffer. Nothing is read from disk, nothing is allocated on the GB300
        and no temporary is allocated on the RTX."""
        S = _STATE
        mo, dev = S["moe4i"], S["dev"]
        if "checked" not in S:
            # the whole placement against the RTX's free memory, before the first copy: the experts (and a spare slot
            # per layer with promotion), and per format the gather index (int32) and the staging buffers
            S["need"] += sum((4 + _pool(f)) * mo.EXPERT_BYTES[f] for f in {b.fmt for b in S["layers"]})
            free = torch.cuda.mem_get_info(dev)[0]
            if free < S["need"] + RESERVE:
                _fail(f"the placement needs {S['need'] / 1e9:.1f} GB on {S['gpu']}, which has {free / 1e9:.1f} GB free "
                      f"({RESERVE / 1e9:.0f} GB are kept for scratch and kernels); use a smaller placement "
                      "(tools/mkplace4.py) or free the GPU")
            S["checked"] = True
        t0, free0 = time.time(), _main_free()
        with torch.cuda.device(dev):
            self._fill(cold_part)
            torch.cuda.synchronize(dev)
        S["loaded"] += 1
        S["seconds"] += time.time() - t0
        S["main"] += free0 - _main_free()
        if S["loaded"] == len(S["layers"]):
            nv = sum(b.W for b in S["layers"] if b.nvfp4)
            mx = sum(b.W for b in S["layers"] if not b.nvfp4)
            free = torch.cuda.mem_get_info(dev)[0]
            size = sum(b.W * mo.EXPERT_BYTES[b.fmt] for b in S["layers"])
            _LOG(f"{nv} NVFP4 + {mx} MXFP8 experts of {len(S['layers'])} layers on {S['gpu']}: {size / 1e9:.1f} GB "
                 f"in {S['seconds']:.0f} s, {free / 1e9:.1f} GB left free"
                 + (f" (a spare slot in {sum(b.movable for b in S['layers'])} layers)" if SPARE else "")
                 + f"; the serving GPU's free memory changed by {S['main'] / 2 ** 20:.1f} MiB during the loads")

    def _fill(self, cold_part):
        S = _STATE
        mo, dev = S["moe4i"], S["dev"]
        nb, n13 = mo.EXPERT_BYTES[self.fmt], mo.UNITS13 * mo.UB[self.fmt]
        index, raw = _staging(self.fmt).index, _staging(self.fmt).sets[0].raw
        host = [cold_part._host[n] for n in mo.ENGINE_TENSORS]          # the Grace part's registered host tensors
        self.buf = buf = torch.empty(self.W + self.movable, nb, dtype=torch.uint8, device=dev)
        for j in range(self.W):
            mo.stage_engine(raw, [h[j] for h in host])                   # host -> RTX (in stream order)
            torch.index_select(raw, 0, index, out=buf[j])                # packed
        experts = [dict(fmt=self.fmt, blob=buf[j], w13=buf[j][:n13], w2=buf[j][n13:]) for j in range(self.W)]
        if self.nvfp4:
            for name in ("13", "2"):
                amax = getattr(cold_part, f"w{name}_weight_amax")[:self.W].float().cpu().tolist()
                for e, a in zip(experts, amax):
                    e["a" + name] = a
        self.band = mo.Band(S["m"], experts, dev, dens=mo.engine_dens(cold_part), scratch=S["scratch"])
        # promotion: which slot of buf holds each local id, the free slot, the demoted expert's weight amax and the
        # staging set while it is on its way
        self.slot, self.spare, self.flight = list(range(self.W)), self.W, None
        if self.movable:
            self.a_new = torch.zeros(2, dtype=torch.float32, device=dev)
            self.ev_main, self.ev_tab = _event(), _event()

    # ---- promotion: an expert from GPU memory takes a band position (ink2/follow.py calls these between forwards) ----
    def can_prepare(self):
        """this layer's spare slot is not being filled and a staging set is free"""
        return self.movable and self.flight is None and _free_set(self.fmt) is not None

    def prepare(self, hot_part, s, main):
        """the expert in slot s of the GPU-memory part, as the engine stores it -> a pinned host buffer (a copy on the
        forward's stream `main`) -> the RTX -> packed into this layer's spare slot. No table changes: the band keeps
        computing with what it has. ready() tells when the spare slot is complete."""
        S = _STATE
        mo = S["moe4i"]
        st = _free_set(self.fmt)
        assert self.flight is None and st is not None, "prepare() without can_prepare()"
        for name, (a, n) in zip(mo.ENGINE_TENSORS, mo.engine_spans(self.fmt)):
            t = hot_part.row_bytes(name, s)         # (6-bit scale codes, ink2/sf6.py: unpacked first)
            st.host[a:a + n].view(t.dtype).view(t.shape).copy_(t, non_blocking=True)
        if self.nvfp4:
            st.amax[0:1].copy_(hot_part.w13_weight_amax[s:s + 1], non_blocking=True)
            st.amax[1:2].copy_(hot_part.w2_weight_amax[s:s + 1], non_blocking=True)
        st.ev_staged.record(main)
        with _on_rtx() as rs:
            rs.wait_event(st.ev_staged)
            st.raw.copy_(st.host, non_blocking=True)
            torch.index_select(st.raw, 0, _staging(self.fmt).index, out=self.buf[self.spare])
            if self.nvfp4:
                self.a_new.copy_(st.amax, non_blocking=True)
            st.ev_ready.record(rs)
        st.used, self.flight = True, st

    def ready(self):
        """the expert prepare() sent is complete in the spare slot"""
        return self.flight is not None and self.flight.ev_ready.query()

    def wait(self):
        """block until ready() (tests and the self-test only)"""
        self.flight.ev_ready.synchronize()

    def commit(self, b, main):
        """local id b now reads the spare slot (the expert prepare() put there) and the old slot becomes the spare.
        Events order it after every earlier forward and before the next one, on both GPUs: the caller swaps the
        engine's side (weights, gate rows) on `main` right after."""
        S = _STATE
        mo, band = S["moe4i"], self.band
        assert self.flight is not None and 0 <= b < self.W, "commit() without a prepared expert"
        ptr = self.buf.data_ptr() + self.spare * mo.EXPERT_BYTES[self.fmt]
        self.ev_main.record(main)
        with _on_rtx() as rs:
            rs.wait_event(self.ev_main)
            band.w13[b] = ptr
            band.w2[b] = ptr + mo.UNITS13 * mo.UB[self.fmt]
            if self.nvfp4:
                band.a13[b:b + 1].copy_(self.a_new[0:1])
                band.a2[b:b + 1].copy_(self.a_new[1:2])
            self.ev_tab.record(rs)
        main.wait_event(self.ev_tab)
        self.slot[b], self.spare, self.flight = self.spare, self.slot[b], None
        band.keep[b] = self.buf[self.slot[b]]

    def run(self, T, early=False, done=False):
        """on the RTX stream after ev_go: stage the slot (one SM kernel), run moe4i without its own row quantizer; the
        last kernel writes the fp32 partial into the slot through the RTX's mapping; with `done` (INK2_MEGA) the slot's
        done word is set after it; ev_done after that"""
        S = _STATE
        b = self.band
        from ink2 import peer as _peer
        _peer.flush()                         # (a persistent kernel of this forward leaves first: one user of the RTX)
        with torch.cuda.device(S["dev"]), torch.cuda.stream(S["stream"]):
            S["stream"].wait_event(self.ev_go)
            xq, xs, xa = b.qviews(T)
            _stage4_kernel[(triton.cdiv(T * self.nq, 4096),)](
                self.q_hr, xq, self.s_hr, xs, self.a_hr, xa, self.ids_hr, self.ids_r, self.gam_hr, self.gam_r, T,
                self.nq, self.ns, self.topk, 4096, self.nvfp4, num_warps=8)
            b.forward_q(self.ids_r[:T], self.gam_r[:T], out=self.y_hr[:T])
            if done:
                from ink2 import mega as _mega
                _mega.signal_done(S["stream"], self.done_hr)
            self.ev_done.record(S["stream"])
