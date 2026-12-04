"""INK2_MEGA=1: decode-sized MoE calls (up to 32 rows) in two launches: route5 in megakernel mode (mega/route5.cu),
then the exact megakernel of the layer's format (NVFP4, or MXFP8 for layers 40-47 of the official checkpoint;
mega/megamoe.py, mega/include/ink2_mega/), instead of route5, the hot part's and the Grace tail's GEMM chains on two
streams and the combine.

The megakernel computes every expert the GB300 serves in one persistent launch: the experts in GPU memory on most of
the GPU, the Grace-resident tail on a lane of INK2_MEGA_LANE clusters (4) that read it in place over NVLink-C2C, so the
tail no longer holds up the experts in GPU memory. Each token's rows are added in fp32 in selection order, then the
RTX band's fp32 partial, and rounded once: the bits of the chain it replaces (route5's quantized rows, the TRT-LLM
GEMMs, the image's activation and its quantization, combine2).

The RTX band runs as before, on its own stream behind an event, and writes its partial into the layer's pinned slot;
after its last kernel the RTX stream sets the slot's done word (a stream memory operation, which first makes every
earlier write of the stream visible to the whole system). route5 zeroes the word before the band can start; a few
idle warps of the megakernel watch it and pass it on in GPU memory (warps that keep asking a word in host memory slow
the reads of the Grace tail), the combine waits for that with a bound (a word that never comes is a fault, never a
silent drop) and only then reads the partial. The GB300's stream joins the RTX stream after the megakernel, as the
CUDA graphs need, so nothing on the GB300 waits for the RTX in stream order.

The standard profile without a band takes the same path: route5 with an empty band slot, then the megakernel with
the GPU part and the Grace part (no partial). Calls of more than 32 rows keep their paths.

Memory: the megakernels are built at load (nvcc of the image, cached by hash in INK2_MEGA_BUILD, the state
directory) and one block of memory holds the buffers of all layers (about 36 MiB, 31 without the MXFP8 kernel: the
layout route5 writes, the activation, each pick's output; the two formats' buffers share it, a layer's call ends
before the next one's begins).
With prompt staging (INK2_STAGE_GB, ink2/stage.py) they lie in the staging path's GEMM workspace, which prompt chunks
use and decode steps never do (both run on the forward's stream, one after the other), so the KV cache does not
change; the 8-bit KV cache's prompt scratch, which shares that block (ink2/arena.py), begins after them. Without
staging they lie in that block before the scratch, or are allocated at vLLM's first forward.

  INK2_MEGA (0)           1: on (needs INK2_ROUTE5=1)
  INK2_MEGA_MXFP8 (1)     0: layers with MXFP8 experts keep today's path
  INK2_MEGA_LANE (4)      clusters that read the Grace tail
  INK2_MEGA_STEAL (0)     1: the other clusters help with the Grace tail once they have nothing else to do
  INK2_MEGA_BUILD         where the kernel is cached (/root/.cache/vllm/mega)
"""
import importlib.util
import os
import sys

import torch

ENABLE = os.environ.get("INK2_MEGA", "0") == "1"
# INK2_MEGA_MXFP8=0: only the NVFP4 layers take the megakernel
MXFP8 = os.environ.get("INK2_MEGA_MXFP8", "1") == "1"
LANE = int(os.environ.get("INK2_MEGA_LANE", "4"))
# INK2_MEGA_STEAL=1: clusters with no GPU-memory work left help with the call's host tiles once their own tasks are done
STEAL = os.environ.get("INK2_MEGA_STEAL", "0") == "1"
BUILD = os.environ.get("INK2_MEGA_BUILD", "/root/.cache/vllm/mega")
MAX_TOKENS = 32
_LOG = lambda m: sys.stderr.write(f"INK2_MEGA {m}\n")
_MEGA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mega")
_STATE = {}


def megamoe():
    """mega/megamoe.py, loaded once"""
    if "mod" not in _STATE:
        spec = importlib.util.spec_from_file_location("ink2_megamoe", os.path.join(_MEGA_DIR, "megamoe.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STATE["mod"] = mod
    return _STATE["mod"]


def kernel(device, nvfp4=True):
    """the megakernel of a format on `device`: built (or taken from the cache) and loaded once, when the layers are
    built (nothing may be built or loaded while vLLM captures a CUDA graph)"""
    device = torch.device(device)
    key = ("k", device, bool(nvfp4))
    if key not in _STATE:
        import time
        t0 = time.time()
        mm = megamoe()
        from ink2 import sf6 as _sf6
        k = mm.Kernel(device, block_m=16, max_tiles=256, max_tokens=MAX_TOKENS, build_dir=BUILD,
                      fmt="nvfp4" if nvfp4 else "mxfp8", extra=mm.SF6_BUILD if (nvfp4 and _sf6.ENABLE) else ())
        _STATE[key] = k
        _LOG(f"{k.fmt} megakernel loaded on {torch.cuda.get_device_name(device)} ({device}) in {time.time() - t0:.1f} s: "
             f"{k.smem} B shared memory, {k.threads} threads per CTA, {k.sms} CTAs, lane of {LANE} clusters")
    return _STATE[key]


def nbytes(k):
    mm = megamoe()
    return mm.Layout.nbytes(k) + mm.Workspace.nbytes(k)


def buffers(device, nvfp4=True):
    """(layout, workspace) of a format on `device`. All formats' buffers are set up at the end of vLLM's first forward,
    over one block of memory (a call's buffers are dead when the next layer's call begins): carved from the staging
    path's GEMM workspace when there is one (ink2/stage.py), else allocated"""
    device = torch.device(device)
    key = ("buf", device)
    if key not in _STATE:
        assert not torch.cuda.is_current_stream_capturing(), "INK2_MEGA: buffers set up inside a CUDA graph capture"
        from ink2 import stage as _stage
        mm = megamoe()
        ks = {f: _STATE[("k", device, f)] for f in (True, False) if ("k", device, f) in _STATE}
        need = max(nbytes(k) for k in ks.values())
        ws = _stage._S.get("ws")
        mem, where = None, "allocated"
        if ws is not None:
            gemm = ws[0].view(-1).view(torch.uint8)
            if gemm.numel() >= need and gemm.data_ptr() % 1024 == 0 and gemm.device == device:
                mem, where = gemm[:need], "in the staging path's GEMM workspace (prompt chunks only)"
        from ink2 import arena as _arena
        if mem is not None and _arena.ENABLE and _arena._A["buf"] is not None:
            # the workspace lies in the block it shares with the prompt scratch (ink2/arena.py): the buffers must end
            # before the scratch begins (a prompt chunk's attention fills the scratch between two layers' calls)
            if mem.data_ptr() == _arena._A["buf"].data_ptr() and need > _arena._A["scratch_off"] \
                    and _arena._A["scratch_bytes"]:
                mem, where = None, "allocated"
        elif mem is None and _arena.ENABLE and _arena._A["buf"] is not None:
            v = _arena.mega_view(device, need)
            if v is not None and v.data_ptr() % 1024 == 0:
                mem, where = v, "in the block the prompt scratch also uses (before the scratch)"
        if mem is None:
            mem = torch.empty(need, dtype=torch.uint8, device=device)
        bufs = {}
        for f, k in ks.items():
            carve = mm.Carver(device, mem)
            bufs[f] = (mm.Layout(k, carve), mm.Workspace(k, carve))
        _STATE[key] = bufs
        _LOG(f"buffers: {need / 2 ** 20:.1f} MiB {where}" + (", shared by the NVFP4 and the MXFP8 kernel" if len(ks) > 1
                                                             else ""))
    return _STATE[key][bool(nvfp4)]


def ready(device):
    return ("buf", torch.device(device)) in _STATE


class LayerMega:
    """one layer's tensor maps: the hot part (GPU memory) and the part the lane reads (host memory: the tail beside a
    band, the whole Grace part without one); the tensors are read where they are"""

    def __init__(self, hot, host, device):
        mm = megamoe()
        self.nvfp4 = bool(hot.nvfp4)
        self.k = kernel(device, self.nvfp4)

        def tensors(part):
            # (a part with 6-bit scale codes, ink2/sf6.py: the codes, and the amax that goes with them; a part that
            # can grow, ink2/grow.py: the tensors over all the experts its memory holds)
            t = (part.mega_weight("w13"), part.mega_scale_tensor("w13"), part.mega_weight("w2"), part.mega_scale_tensor("w2"))
            return t + (part.mega_scales("w2") if self.nvfp4 else (None, None))

        hw = tensors(host) if (host is not None and host.n > 0) else None
        self.w = mm.Weights(self.k, *tensors(hot), host=hw, sf6=(hot.sf6["w13"], hot.sf6["w2"]))

    def launch(self, y, tokens, extra=None, extra_done=None):
        lay, ws = buffers(y.device, self.nvfp4)
        self.k.launch(self.w, lay, ws, y, tokens, extra=extra, extra_done=extra_done, lane=LANE, steal=STEAL)


def done_word(index, devices):
    """a done word of its own (word 32 * index, a 128-byte line) in one host buffer registered portable and mapped,
    and its views on `devices` (the GB300, the RTX). A stream memory operation on the RTX takes this memory; it refuses
    the small blocks torch's pinned-memory allocator hands out (cuStreamWriteValue32: invalid value)."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    if "done" not in _STATE:
        h = torch.zeros(1 << 16, dtype=torch.int32, device="cpu")
        err = torch.cuda.cudart().cudaHostRegister(h.data_ptr(), h.numel() * h.element_size(), 1 | 2)  # portable, mapped
        if int(err) != 0:
            raise RuntimeError(f"INK2_MEGA: cudaHostRegister of the done words failed: {err}")
        _STATE["done"], _STATE["done_views"] = h, {}
    assert 0 <= index < _STATE["done"].numel() // 32
    views = []
    for d in devices:
        d = torch.device(d)
        if d not in _STATE["done_views"]:
            with torch.cuda.device(d):
                _STATE["done_views"][d] = get_accelerator_view_from_cpu_tensor(_STATE["done"])
        views.append(_STATE["done_views"][d][32 * index:32 * index + 1])
    return (_STATE["done"][32 * index:32 * index + 1], *views)


def signal_done(stream, word):
    """on `stream` (the RTX's): set `word` (a uint32 in pinned host memory, through the stream's device's mapping) to 1
    once every earlier operation of the stream has completed and its writes are visible system-wide (a stream memory
    operation without the no-barrier flag)"""
    from cuda.bindings import driver as cu
    err = cu.cuStreamWriteValue32(cu.CUstream(stream.cuda_stream), cu.CUdeviceptr(word.data_ptr()), 1, 0)
    err = err[0] if isinstance(err, tuple) else err
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"INK2_MEGA: cuStreamWriteValue32 failed: {err!r}")
