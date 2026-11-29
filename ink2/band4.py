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
"""
import os
import sys
import time

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

MAX_TOKENS = 32                           # route3's limit: larger calls take the two-tier path
MAXR = max(1, min(int(os.environ.get("INK2_BAND_MAX", "32")), MAX_TOKENS))
ROWS = -(-MAXR // 8) * 8                  # slot rows: whole 8-row tiles of the block scales' R8c4 layout
BUILD = os.environ.get("INK2_BAND4_BUILD", "fast")
RESERVE = float(os.environ.get("INK2_BAND4_RESERVE_GB", "2")) * 1e9
HID = 4608
_LOG = lambda m: sys.stderr.write(f"INK2_BAND4 {m}\n")
_STATE = {"layers": [], "need": 0, "loaded": 0, "seconds": 0.0}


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
    with torch.cuda.device(dev):
        try:
            m = moe4i.load(build=build, fast=BUILD)
        except Exception as e:  # noqa: BLE001
            last = (str(e).strip().splitlines() or [""])[-1][:200]
            _fail(f"building rtx4/moe4i.cu for {gpu} failed ({type(e).__name__}: {last}); the compiler's output is "
                  f"above, the build directory is {build}")
        _STATE.update(dev=dev, gpu=gpu, moe4i=moe4i, m=m, scratch=m.scratch(dev), stream=torch.cuda.Stream(dev))
    _LOG(f"official experts on {gpu} ({name}), {BUILD} build, calls of up to {MAXR} rows")
    return _STATE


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

    def __init__(self, layer, H, W, perm, topk, gb300, nvfp4):
        S = _rtx()
        assert topk == 8, "moe4i and the slot staging are written for 8 picks per row"
        mo = S["moe4i"]
        self.layer, self.H, self.W, self.topk, self.nvfp4 = layer, H, W, topk, nvfp4
        if W > S["m"].NBMAX:
            _fail(f"layer {layer}: {W} experts in the band, the kernel takes {S['m'].NBMAX} per layer (placement)")
        self.fmt = mo.NVFP4 if nvfp4 else mo.MXFP8
        self.band = None                          # built by load(), once the engine's parts hold the checkpoint
        self.nq = HID // 2 if nvfp4 else HID      # slot bytes per row: values, block scales
        self.ns = HID // 16 if nvfp4 else HID // 32
        S["layers"].append(self)
        S["need"] += W * mo.EXPERT_BYTES[self.fmt]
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
        swizzled as the image stores them) -> un-shuffled, packed in the RTX tensor core's register order, one buffer
        per layer on the RTX. Nothing is read from disk and nothing is allocated on the GB300."""
        S = _STATE
        mo, dev = S["moe4i"], S["dev"]
        if "checked" not in S:
            # the whole placement against the RTX's free memory, before the first copy
            free = torch.cuda.mem_get_info(dev)[0]
            if free < S["need"] + RESERVE:
                _fail(f"the placement puts {S['need'] / 1e9:.1f} GB of experts on {S['gpu']}, which has "
                      f"{free / 1e9:.1f} GB free ({RESERVE / 1e9:.0f} GB are kept for scratch and kernels); use a "
                      "smaller placement (tools/mkplace4.py) or free the GPU")
            S["checked"] = True
        t0 = time.time()
        with torch.cuda.device(dev):
            buf = torch.empty(self.W, mo.EXPERT_BYTES[self.fmt], dtype=torch.uint8, device=dev)
            experts = []
            for j in range(self.W):
                raw = mo.experts_from_engine(cold_part, [j], dev=dev)[0]       # 17.9 / 32.8 MB, host -> RTX
                experts.append(mo.pack_expert(raw, buf[j], dev=dev))
            self.band = mo.Band(S["m"], experts, dev, dens=mo.engine_dens(cold_part), scratch=S["scratch"])
            self.buf = buf
            torch.cuda.synchronize(dev)
        S["loaded"] += 1
        S["seconds"] += time.time() - t0
        if S["loaded"] == len(S["layers"]):
            nv = sum(b.W for b in S["layers"] if b.nvfp4)
            mx = sum(b.W for b in S["layers"] if not b.nvfp4)
            free = torch.cuda.mem_get_info(dev)[0]
            _LOG(f"{nv} NVFP4 + {mx} MXFP8 experts of {len(S['layers'])} layers on {S['gpu']}: {S['need'] / 1e9:.1f} GB "
                 f"in {S['seconds']:.0f} s, {free / 1e9:.1f} GB left free")

    def run(self, T, early=False):
        """on the RTX stream after ev_go: stage the slot (one SM kernel), run moe4i without its own row quantizer; the
        last kernel writes the fp32 partial into the slot through the RTX's mapping; ev_done after that"""
        S = _STATE
        b = self.band
        with torch.cuda.device(S["dev"]), torch.cuda.stream(S["stream"]):
            S["stream"].wait_event(self.ev_go)
            xq, xs, xa = b.qviews(T)
            _stage4_kernel[(triton.cdiv(T * self.nq, 4096),)](
                self.q_hr, xq, self.s_hr, xs, self.a_hr, xa, self.ids_hr, self.ids_r, self.gam_hr, self.gam_r, T,
                self.nq, self.ns, self.topk, 4096, self.nvfp4, num_warps=8)
            b.forward_q(self.ids_r[:T], self.gam_r[:T], out=self.y_hr[:T])
            self.ev_done.record(S["stream"])
