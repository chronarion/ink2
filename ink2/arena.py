"""INK2_ARENA=1 (default): the buffers that only a layer's attention or only its MoE uses share one block of GPU memory.

Three kept buffers serve one phase of a layer each:
  - the 8-bit KV cache's prompt scratch (ink2/kv8prompt.py, 4 GiB at 1M tokens): a bf16 copy of the pages a prompt
    chunk's attention reads, written and read inside the layer's attention step;
  - the staging path's GEMM outputs and quantized rows (ink2/stage.py, 2.2-2.8 GiB at 16,384-token chunks): written and
    read inside the layer's MoE;
  - the megakernel's buffers (ink2/mega.py, 36 MiB): written and read inside a decode-sized MoE call.
Everything runs on the forward's stream: a layer's attention ends before its MoE begins, and its MoE before the next
layer's attention, so the scratch and the MoE's buffers are never alive together and lie in the same memory. The block
takes the larger of the two phases instead of their sum (2.2-2.8 GiB less). The arithmetic and every value read are
the same: the outputs do not change.

Layout: the megakernel's buffers first, then the scratch; the staging workspace from the start (its GEMM outputs
first, as the megakernel's buffers expect). The scratch's first page must read zero (page-table entries outside a
request's pages point there) and lies under the workspace: ink2/kv8prompt.py zeroes it before every prompt call.
The staging buffer itself (INK2_STAGE_GB) is not shared: the copy engines fill it while the attention runs.

The block is allocated once, before vLLM sizes the KV cache: at load with the 8-bit KV cache, else at the first
staged call (vLLM's memory profile run). INK2_ARENA=0: separate buffers, as before."""
import os
import sys

import torch

ENABLE = os.environ.get("INK2_ARENA", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_ARENA {m}\n")
_MB2 = 2 << 20
_A = {"buf": None, "scratch_off": 0, "scratch_bytes": 0, "ws": None, "mega": 0}


def _up(n, a):
    return -(-n // a) * a


def _needs(device):
    """(megakernel bytes, staging workspace (rows, gemm cols, quantized bytes per row) or None, scratch bytes)"""
    from ink2 import kv8, kv8prompt, mega, stage
    mg = 0
    if mega.ENABLE:
        try:
            ks = [mega._STATE[("k", torch.device(device), f)] for f in (True, False)
                  if ("k", torch.device(device), f) in mega._STATE]
            mg = max((mega.nbytes(k) for k in ks), default=0)
        except Exception as e:  # noqa: BLE001
            _LOG(f"megakernel size not known ({e!r}): its buffers stay separate")
            mg = 0
    ws = stage.ws_layout() if stage.ENABLE else None
    sc = kv8prompt.scratch_bytes() if kv8.ENABLE else 0
    return mg, ws, sc


def get(device):
    """the block (uint8), allocated at the first call"""
    if _A["buf"] is None:
        assert not torch.cuda.is_current_stream_capturing(), "INK2_ARENA: first use inside a CUDA graph capture"
        mg, ws, sc = _needs(device)
        ws_bytes = 0
        if ws is not None:
            rows, cols, per = ws
            ws_bytes = _up(rows * cols * 2, 4096) + rows * per + 4096
        off = _up(mg, _MB2)
        size = _up(max(ws_bytes, off + sc, mg, 1), _MB2)
        _A.update(buf=torch.empty(size, dtype=torch.uint8, device=device), scratch_off=off, scratch_bytes=sc, ws=ws,
                  mega=mg)
        parts = []
        if mg:
            parts.append(f"megakernel buffers {mg / 2**20:.0f} MiB")
        if sc:
            parts.append(f"prompt scratch {sc / 2**20:.0f} MiB")
        if ws_bytes:
            parts.append(f"staging workspace {ws_bytes / 2**20:.0f} MiB")
        _LOG(f"{size / 2**20:.0f} MiB in GPU memory for " + ", ".join(parts)
             + f" (separately {(mg + sc + ws_bytes) / 2**20:.0f} MiB)")
    return _A["buf"]


def scratch(device):
    """the prompt scratch's bytes"""
    buf = get(device)
    return buf[_A["scratch_off"]:_A["scratch_off"] + _A["scratch_bytes"]]


def workspace(device, rows, cols, per):
    """(GEMM outputs [rows, cols] bf16, quantized rows rows * per + 4096 bytes) from the start of the block, or None if
    the block was laid out for other sizes"""
    buf = get(device)
    if _A["ws"] is None or rows > _A["ws"][0] or cols != _A["ws"][1] or per > _A["ws"][2]:
        return None
    g = _up(rows * cols * 2, 4096)
    return buf[:rows * cols * 2].view(torch.bfloat16).view(rows, cols), buf[g:g + rows * per + 4096]


def mega_view(device, need):
    """the megakernel's buffers: the start of the block (None if they do not fit before the scratch)"""
    buf = get(device)
    limit = _A["scratch_off"] if _A["scratch_bytes"] else buf.numel()
    return buf[:need] if need <= limit else None
