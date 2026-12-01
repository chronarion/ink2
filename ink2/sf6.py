"""INK2_SF6=1: the block scales of the NVFP4 experts in GPU memory as 6-bit codes (2.78% of an expert's bytes).

An NVFP4 expert stores a scale byte (e4m3) per 16 weights: 1/9 of its bytes. Of the official checkpoint's 30.6
billion such bytes (layers 0-39, all 384 experts) all but five lie in 72..126 (exponent fields 9..15; no zero, no
subnormal, no negative scale; the five are in two experts of layer 10's gate / up tensor), so a byte b fits six bits
as b - 64. The megakernel (mega/include/ink2_mega/sm100_nvfp4_mega.cuh, built with -DINK2_MEGA_SF6) loads the codes
with a tensor map of the 6-bit type and the scale copy's 6-bit form widens them in tensor memory; a code read as e4m3
is the scale times 2^-8, so the expert's sums come out times 2^-8 exactly, and the amax handed to the megakernel's
path (the routing kernel's row scale for gate / up, the megakernel's own for down) is the weights' amax times 2^8: a
power of two on both sides of one fp32 product, the same bits as with scale bytes.

Only the megakernel reads codes. Every other call (prompt chunks, calls of more than 32 rows, the first forward) runs
the image's kernels, which read bytes: before such a call the layer's codes are unpacked into one buffer of scale
bytes that all NVFP4 layers share (a layer's call ends before the next one's begins; as large as the largest hot set:
0.54 GB at 272 experts), one kernel per tensor (mega/sf6.cu). The Grace part keeps bytes; a swap between the two parts
(ink2/follow.py) packs and unpacks the two experts' scales.

A tensor is coded only if every scale byte of the layer's 384 experts lies in 72..127 (checked on the GPU while the
weights load: exponent fields 9..15, so a code is never a subnormal number); otherwise that tensor of the layer keeps
its bytes in GPU memory (a note in the log, and less memory than the placement assumed).

  INK2_SF6 (0)       1: on (needs INK2_MEGA=1; NVFP4 layers)
  INK2_SF6_BUILD     where the pack / unpack kernels are cached (/root/.cache/vllm/sf6)
"""
import ctypes
import hashlib
import os
import subprocess
import sys

import torch

ENABLE = os.environ.get("INK2_SF6", "0") == "1"
BASE, LO, HI = 64, 72, 127
SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mega", "sf6.cu")
NVCC = os.environ.get("INK2_NVCC", "/usr/local/cuda/bin/nvcc")
FLAGS = ["--cubin", "-arch=sm_103a", "-O3", "-std=c++17"]
THREADS = 256
_LOG = lambda m: sys.stderr.write(f"INK2_SF6 {m}\n")
_STATE = {}


def _ok(res):
    from cuda.bindings import driver as cu
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"INK2_SF6: CUDA driver call failed: {err!r}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


def build(build_dir=None):
    build_dir = build_dir or os.environ.get("INK2_SF6_BUILD", "/root/.cache/vllm/sf6")
    src = open(SOURCE).read()
    key = hashlib.sha256((src + " ".join(FLAGS)).encode()).hexdigest()[:16]
    cubin = os.path.join(build_dir, f"sf6_{key}.cubin")
    if not os.path.exists(cubin):
        os.makedirs(build_dir, exist_ok=True)
        tmp = f"{cubin}.{os.getpid()}.tmp"
        r = subprocess.run([NVCC, *FLAGS, "-o", tmp, SOURCE], capture_output=True, text=True, cwd=build_dir)
        if r.returncode != 0:
            raise RuntimeError(f"INK2_SF6=1: building mega/sf6.cu failed; start with INK2_SF6=0, or see the compiler's "
                               f"output:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
        os.replace(tmp, cubin)
    return cubin


class Kernel:
    """the pack / unpack kernels on one device"""

    def __init__(self, device, build_dir=None):
        from cuda.bindings import driver as cu
        self.cu, self.device = cu, torch.device(device)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)
            with open(build(build_dir), "rb") as f:
                self.module = _ok(cu.cuModuleLoadData(f.read()))
            self.f = {n: _ok(cu.cuModuleGetFunction(self.module, n.encode())) for n in ("sf6_unpack", "sf6_pack", "sf6_span")}
            self.blocks = torch.cuda.get_device_properties(self.device).multi_processor_count * 16
            # loaded and run once now: nothing is loaded for the first time during a graph capture
            self.bad = torch.zeros(1, dtype=torch.int32, device=self.device)
            a = torch.full((64,), 100, dtype=torch.uint8, device=self.device)
            b = torch.zeros(48, dtype=torch.uint8, device=self.device)
            self.pack(b, a, self.bad)
            self.unpack(a, b)
            self.span(a, self.bad)
            torch.cuda.synchronize(self.device)
            assert int(self.bad) == 0 and bool((a == 100).all()), "INK2_SF6: the pack / unpack kernels do not round-trip"

    def _launch(self, name, n, *args):
        cu = self.cu
        vals = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_uint64(int(a)) for a in args]
        params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        grid = max(1, min(self.blocks, -(-n // THREADS)))
        with torch.cuda.device(self.device):
            _ok(cu.cuLaunchKernel(self.f[name], grid, 1, 1, THREADS, 1, 1, 0,
                                  cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
                                  ctypes.addressof(params), 0))

    def unpack(self, dst8, src6):
        """scale bytes <- codes (stream order; both contiguous, 16 bytes per 12)"""
        n = dst8.numel() * dst8.element_size()
        assert n % 16 == 0 and src6.numel() * src6.element_size() * 4 == n * 3 and dst8.is_contiguous() and src6.is_contiguous()
        assert dst8.data_ptr() % 16 == 0 and src6.data_ptr() % 4 == 0
        self._launch("sf6_unpack", n // 16, dst8, src6, n // 16)

    def pack(self, dst6, src8, bad):
        """codes <- scale bytes; *bad (int32 on the device) += bytes outside LO..HI"""
        n = src8.numel() * src8.element_size()
        assert n % 16 == 0 and dst6.numel() * dst6.element_size() * 4 == n * 3 and dst6.is_contiguous() and src8.is_contiguous()
        assert src8.data_ptr() % 16 == 0 and dst6.data_ptr() % 4 == 0
        self._launch("sf6_pack", n // 16, dst6, src8, n // 16, bad)

    def span(self, src8, bad):
        """*bad += bytes of src8 outside LO..HI"""
        n = src8.numel() * src8.element_size()
        assert n % 4 == 0 and src8.is_contiguous() and src8.data_ptr() % 4 == 0
        self._launch("sf6_span", n // 4, src8, n // 4, bad)


def kernel(device=None):
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if device not in _STATE:
        _STATE[device] = Kernel(device)
        _LOG(f"pack / unpack kernels loaded on {torch.cuda.get_device_name(device)} ({device})")
    return _STATE[device]


def coded_bytes(rows, cols):
    """bytes of one expert's coded scales for a weight matrix [rows, cols]"""
    assert rows % 128 == 0 and cols % 64 == 0
    return rows * (cols // 16) * 3 // 4


def shared_bytes(device, name, n, shape):
    """the buffer of scale bytes all coded layers share: tensor `name` for `n` experts of `shape` [rows, cols / 16]
    (the first call allocates it for n experts; n must be the largest hot set's size)"""
    key = ("bytes", torch.device(device), name)
    if key not in _STATE:
        _STATE[key] = torch.empty((n, *shape), dtype=torch.float8_e4m3fn, device=device)
        _LOG(f"shared scale bytes {name}: {n} experts, {_STATE[key].numel() / 2 ** 20:.0f} MiB")
    t = _STATE[key]
    assert t.shape[0] >= n and tuple(t.shape[1:]) == tuple(shape), (t.shape, n, shape)
    return t[:n]


def pack_reference(src8):
    """torch reference of sf6_pack (tests): uint8 [..., 16 k] -> uint8 [..., 12 k]"""
    c = (src8.to(torch.int32) - BASE).unflatten(-1, (-1, 4))
    v = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    return torch.stack((v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF), -1).flatten(-2).to(torch.uint8)
