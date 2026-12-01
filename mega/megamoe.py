"""The MoE megakernels (include/ink2_mega/sm100_nvfp4_mega.cuh, sm100_mxfp8_mega.cuh): build, tensor maps, launch.

    import megamoe
    k = megamoe.Kernel(device, block_m=16)                      # nvcc build (cached), module load, launch sizes
    w = megamoe.Weights(k, w13, s13, w2, s2, w2_amax, w2_den,   # the engine's expert tensors, read where they are:
                        host=(w13h, s13h, w2h, s2h, a2h, d2h))  # a part in GPU memory and one in host memory (optional)
    lay = megamoe.Layout(k)                                     # what the routing kernel writes for one call
    ws = megamoe.Workspace(k)                                   # the kernel's own buffers (one per stream)
    k.launch(w, lay, ws, y, tokens, extra=None)                 # on the current torch stream of `device`

y[t] = bf16(sum over t's slots, in slot order, of the slot's row of the expert path, + extra[t]), with the expert path of
Inkling 2 Small's serving image: gate / up = bf16(S1 * row_scale), a = bf16(SiTU(g, u) * gamma), a quantized to NVFP4
(row amax, the two-candidate block rule), down = bf16(S2 * (a_amax * w2_amax) * rcp(1536 * den2)).

Expert tensors are those of the TRT-LLM batched GEMMs (rows shuffled in blocks of 32, block scales R128c4), all
experts of a part back to back: w13 uint8 [E, 2 I, H / 2], s13 [E, 2 I, H / 16], w2 uint8 [E, H, I / 2], s2 [E, H, I / 16];
w2_amax fp32 [E] and w2_den fp32 [1] are the down projection's weight amax and outer-scale denominator. The host part's
tensors are device views of registered host memory (the kernel reads them in place); its tiles go to a lane of
`lane` clusters (launch).

A call's layout (the routing kernel's outputs; `Layout` allocates them, a routing kernel may own them instead):
    values      uint8 [tiles * BLOCK_M, H / 2]   quantized rows, sorted by expert, tiles of BLOCK_M rows (an expert with
                                                 more rows takes the next tile too); the GPU part's tiles, then the host
                                                 part's
    scales      uint8 [tiles, H / 64, 512]       block scales, R128c4 with one 128-row atom per tile: scale (row r of
                                                 the tile, block c) at [tile, c // 4, 16 r + c % 4] for r < 32
    row_scale   fp32 [tiles * BLOCK_M]           output scale of the gate / up GEMM per row: (x_amax * w13_amax) * rcp
    gammas      fp32 [tiles * BLOCK_M]           routing weight per row
    row_pick    int32 [tiles * BLOCK_M]          the row's pick (token * topk + slot): its row in the dense buffers
    src2dst     int32 [tokens * topk]            row of each (token, slot), -1: not computed here
    tile_expert, tile_end                        int32 [tiles]: expert (within its part) and end row (tile * BLOCK_M +
                                                 rows) per tile
    num_tiles   int32 [2]                        tiles of the GPU part, tiles of the host part
    task_counts uint32 [160], tile_words uint64 [2 tiles]   zero before every launch (the kernel's claim counters in
                                                 words 0, 32, 64, 96, 128 and its seen word, 144; two words per tile)

fmt="mxfp8" (Kernel): the kernel for layers with MXFP8 experts (e4m3 values, one power-of-two scale per 32 on both
operands): w13 e4m3 [E, 2 I, H], s13 uint8 [E, 2 I, H / 32], w2 e4m3 [E, H, I], s2 uint8 [E, H, I / 32] in the same
TRT-LLM layout, no amax and no denominator; values uint8 [tiles * BLOCK_M, H], scales uint8 [tiles, H / 128, 512]
(exponent bytes), no row_scale: gate / up = bf16(S1), a quantized to MXFP8 per 32 columns, down = bf16(S2).

The kernels are built by nvcc from this directory's headers and the DeepGEMM headers of the serving image
(vllm/third_party/deep_gemm/include: CUTLASS, CuTe and DeepGEMM's small PTX helpers)."""
import ctypes
import hashlib
import os
import subprocess

import torch
from cuda.bindings import driver as cu

HERE = os.path.dirname(os.path.abspath(__file__))
# --fmad=false: no multiply-add contraction anywhere (the exact arithmetic is written with explicit roundings anyway)
NVCC_FLAGS = ["--cubin", "--gpu-architecture=sm_103f", "-O3", "--compiler-options=-O3", "--fmad=false",
              "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
              "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
              "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]
# Columns of an activation row whose quantization error term is fused (the image's activation kernel for calls of up
# to 2,048 tokens; see exact.cuh)
ACT_FMA_COLS = 2048
# Stages of 128 inputs per pipeline stage of the MXFP8 kernel (2: 32 KB of weights per stage and CTA, as the TRT-LLM
# MXFP8 kernels read)
MX8_TILES_PER_STAGE = 2
# per format: the header, its configuration template and its kernel
FORMATS = {"nvfp4": ("sm100_nvfp4_mega.cuh", "MegaConfig", "sm100_nvfp4_mega_impl"),
           "mxfp8": ("sm100_mxfp8_mega.cuh", "Mx8Config", "sm100_mxfp8_mega_impl")}
SOURCE = """
#include <ink2_mega/{header}>

using namespace ink2_mega;

using Config = {config}<{cfg_params}>;

__global__ void ink2_mega_info(uint32_t* out) {{
    if (blockIdx.x == 0 and threadIdx.x == 0) {{
        out[0] = Config::kSmemBytes;
        out[1] = Config::kThreads;
        out[2] = Config::kNumTmemCols;
        out[3] = sizeof(MegaArgs);
        out[4] = sizeof(cute::TmaDescriptor);
    }}
}}

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{impl}<{params}>);
}};
"""


def _ok(res):
    """the value(s) of a driver call, or an error"""
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err!r}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


class MegaArgs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("tile_expert", "tile_end", "num_tiles", "task_counts", "tile_words",
                                               "row_scale", "gammas", "row_pick", "src2dst", "w2_amax", "w2_amax_host",
                                               "w2_den", "w2_den_host", "act", "act_bmax", "row_scale2", "l2_acts",
                                               "l2_sf", "down", "extra", "extra_done")]
    _fields_ += [("num_tokens", ctypes.c_uint32), ("lane_clusters", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                 ("reserved", ctypes.c_uint32), ("stamps", ctypes.c_void_p), ("tap_gu", ctypes.c_void_p)]


STEAL = 1        # MegaArgs.flags: clusters without GPU-memory work left help with the host tiles
SF6_L1, SF6_L2 = 2, 4   # MegaArgs.flags (kernels built with -DINK2_MEGA_SF6): the GPU part's gate / up or down weight
#                         scales are 6-bit codes (Weights(..., sf6=(bool, bool)); ink2/sf6.py)
SF6_BUILD = ("-DINK2_MEGA_SF6",)


def deep_gemm_include():
    import vllm
    return os.path.join(os.path.dirname(vllm.__file__), "third_party", "deep_gemm", "include")


def _headers():
    d = os.path.join(HERE, "include", "ink2_mega")
    return [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".cuh")]


def kernel_params(fmt="nvfp4", hidden=4608, inter=2304, topk=8, block_m=16, max_tiles=256, stages=None, hbm_stages=None,
                  sms=152, act_fma_cols=ACT_FMA_COLS, tiles_per_stage=MX8_TILES_PER_STAGE, static_first_wave=True):
    """(the kernel's template parameters, pipeline stages of the lane's CTAs, of the others).
    NVFP4: 9 stages for the lane's CTAs in a call with host tiles (host memory is far away: more bytes in flight keep
    its reads at the link's rate), and for the others 6 with 16-row tiles (a release waits for the SM's loads in
    flight: fewer stages hand a tile over sooner, and the stream holds its rate), 9 with 32-row tiles (calls of 17-32
    rows read more experts). MXFP8: a stage holds twice the bytes, and 6 stages fill an SM's shared memory"""
    if fmt == "nvfp4":
        stages = stages or 9
        hbm_stages = hbm_stages or min(stages, 6 if block_m <= 16 else 9)
        extra = act_fma_cols
    else:
        assert fmt == "mxfp8" and block_m == 16
        stages = stages or 12 // tiles_per_stage
        hbm_stages = hbm_stages or stages
        extra = tiles_per_stage
    params = (f"{hidden}, {inter}, {topk}, {block_m}, 128, 128, {max_tiles}, {stages}, {sms}, {extra}, "
              f"{'true' if static_first_wave else 'false'}, {hbm_stages}")
    return params, stages, hbm_stages


def build(params, build_dir, include=None, nvcc="/usr/local/cuda/bin/nvcc", extra=(), keep=False, fmt="nvfp4"):
    """the cubin of one instantiation (cached by the hash of its sources and flags); keep: also the PTX and SASS"""
    include = include or deep_gemm_include()
    header, config, impl = FORMATS[fmt]
    # (the kernel takes one parameter more than its configuration: the pipeline depth of the CTAs outside the lane)
    src = SOURCE.format(params=params, cfg_params=params.rsplit(",", 1)[0], header=header, config=config, impl=impl)
    key = hashlib.sha256()
    for part in [src, *(open(h).read() for h in _headers()), " ".join(NVCC_FLAGS), " ".join(extra), include]:
        key.update(part.encode())
    d = os.path.join(build_dir, "mega_" + key.hexdigest()[:16])
    cubin = os.path.join(d, "kernel.cubin")
    if not os.path.exists(cubin):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "kernel.cu"), "w") as f:
            f.write(src)
        cmd = [nvcc, os.path.join(d, "kernel.cu"), "--output-file", cubin + ".tmp", *NVCC_FLAGS, *extra,
               "--include-path", os.path.join(HERE, "include"), "--include-path", include]
        if keep:
            cmd += ["--keep", "--keep-dir", d]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("nvcc failed:\n" + r.stdout[-4000:] + r.stderr[-4000:])
        os.replace(cubin + ".tmp", cubin)
    return cubin


def build_fmt(fmt, build_dir, extra=(), **kw):
    """the cubin of a format's kernel with kernel_params' defaults"""
    return build(kernel_params(fmt, **kw)[0], build_dir, extra=extra, fmt=fmt)


_PROMOTION = {0: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
              64: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
              128: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
              256: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B}


def _tensor_map(dtype, ptr, dims, strides, box, swizzle, promotion=256):
    return _ok(cu.cuTensorMapEncodeTiled(
        dtype, len(dims), ptr, [cu.cuuint64_t(int(d)) for d in dims], [cu.cuuint64_t(int(s)) for s in strides],
        [cu.cuuint32_t(int(b)) for b in box], [cu.cuuint32_t(1)] * len(dims),
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, _PROMOTION[promotion],
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))


_FP4 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
_U6 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
_U8 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
_U32 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
_SW = {0: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE, 32: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
       64: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B, 128: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B}


def _ptr(t):
    return None if t is None else t.data_ptr()


def _dense(t, shape, itemsize=1):
    assert t.is_contiguous() and tuple(t.shape) == tuple(shape) and t.element_size() == itemsize, (t.shape, shape, t.dtype)
    assert t.data_ptr() % 16 == 0
    return t.data_ptr()


class Kernel:
    """one compiled instantiation, loaded into the current CUDA context of `device`.
    fmt: "nvfp4" or "mxfp8" (the experts' format); act_fma_cols (NVFP4): columns of an activation row quantized with
    the fused error term (2048: the serving image; other values only for the tests' control builds); stages,
    hbm_stages: pipeline depth of the lane's CTAs and of the others (defaults: kernel_params); tiles_per_stage (MXFP8):
    128-input tiles per pipeline stage; max_tokens: the largest call (the dense buffers hold max_tokens * topk picks)"""

    def __init__(self, device, hidden=4608, inter=2304, topk=8, block_m=16, max_tiles=256, max_tokens=32, stages=None,
                 hbm_stages=None, sms=None, act_fma_cols=ACT_FMA_COLS, static_first_wave=True, build_dir=None,
                 include=None, extra=(), keep=False, fmt="nvfp4", tiles_per_stage=MX8_TILES_PER_STAGE):
        self.device = torch.device(device)
        self.fmt, self.nvfp4 = fmt, fmt == "nvfp4"
        self.H, self.I, self.topk, self.block_m, self.max_tiles = hidden, inter, topk, block_m, max_tiles
        self.max_tokens = max_tokens
        assert max_tiles * block_m >= max_tokens * topk, "every pick must fit a tile"
        self.block_k, self.block_n = 128, 128
        # inputs per request of the weights' loads: a pipeline stage's 256 as 128 bytes per row (NVFP4;
        # -DINK2_MEGA_NARROW_WEIGHTS: the trunk's 128 inputs, 64 bytes per row, for measurements); MXFP8: 128 inputs
        self.weight_k = 256 if (fmt == "nvfp4" and "-DINK2_MEGA_NARROW_WEIGHTS" not in extra) else 128
        self.act_fma_cols = act_fma_cols
        self.extra = tuple(extra)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)                       # the device's context is current on this thread
            self.sms = sms or torch.cuda.get_device_properties(self.device).multi_processor_count
            params, self.stages, self.hbm_stages = kernel_params(
                fmt, hidden, inter, topk, block_m, max_tiles, stages, hbm_stages, self.sms, act_fma_cols, tiles_per_stage,
                static_first_wave)
            self.cubin = build(params, build_dir or os.path.join(HERE, "build"), include, extra=extra, keep=keep, fmt=fmt)
            with open(self.cubin, "rb") as f:
                self.module = _ok(cu.cuModuleLoadData(f.read()))
            n = _ok(cu.cuModuleGetFunctionCount(self.module))
            funcs = {_ok(cu.cuFuncGetName(f)).decode(): f for f in _ok(cu.cuModuleEnumerateFunctions(n, self.module))}
            self.f_info = next(f for name, f in funcs.items() if "ink2_mega_info" in name)
            self.f = next(f for name, f in funcs.items() if FORMATS[fmt][2] in name)
            info = torch.zeros(8, dtype=torch.int32, device=self.device)
            ptr = ctypes.c_void_p(info.data_ptr())
            params_ = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ok(cu.cuLaunchKernel(self.f_info, 1, 1, 1, 1, 1, 1, 0, self._stream(), ctypes.addressof(params_), 0))
            torch.cuda.synchronize(self.device)
            self.smem, self.threads, self.tmem_cols, args_size, map_size = info[:5].tolist()
            assert args_size == ctypes.sizeof(MegaArgs) and map_size == 128, (args_size, map_size)
            # more dynamic shared memory than a kernel gets by default
            _ok(cu.cuFuncSetAttribute(
                self.f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem))

    def _stream(self):
        return cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def launch(self, weights, layout, ws, y, tokens, extra=None, extra_done=None, lane=4, steal=False, pdl=True,
               stamps=None, tap=None):
        """y bf16 [>= tokens, H] <- each token's sum of its rows (+ extra fp32 [>= tokens, H]). Returns immediately
        (stream order). extra_done: uint32 word (host memory) that another device sets once `extra` is complete (zeroed
        before the call, by the routing kernel); lane: clusters that take the host tiles; stamps: int64 [SMs, 32] for a
        build with -DINK2_MEGA_STAMPS, zeroed by the caller; tap: bf16 [rows, 2 I] for a build with -DINK2_MEGA_TAP (the
        gate / up outputs); steal: clusters that have no GPU-memory work left help with the host tiles, once their own
        tasks are done"""
        assert y.dtype == torch.bfloat16 and y.is_contiguous() and y.shape[1] == self.H and y.shape[0] >= tokens
        assert y.data_ptr() % 16 == 0
        assert tokens <= self.max_tokens and tokens * self.topk <= layout.src2dst.numel()
        if extra is not None:
            assert extra.dtype == torch.float32 and extra.is_contiguous() and extra.shape[1] == self.H
            assert extra.shape[0] >= tokens and extra.data_ptr() % 16 == 0
        assert extra_done is None or (extra is not None and extra_done.dtype in (torch.int32, torch.uint32))
        assert 1 <= lane < self.sms // 2
        args = MegaArgs(
            tile_expert=layout.tile_expert.data_ptr(), tile_end=layout.tile_end.data_ptr(),
            num_tiles=layout.num_tiles.data_ptr(), task_counts=layout.task_counts.data_ptr(),
            tile_words=layout.tile_words.data_ptr(), row_scale=_ptr(layout.row_scale),
            gammas=layout.gammas.data_ptr(), row_pick=layout.row_pick.data_ptr(), src2dst=layout.src2dst.data_ptr(),
            w2_amax=_ptr(weights.w2_amax), w2_amax_host=_ptr(weights.w2_amax_host),
            w2_den=_ptr(weights.w2_den), w2_den_host=_ptr(weights.w2_den_host), act=_ptr(ws.act),
            act_bmax=_ptr(ws.act_bmax), row_scale2=_ptr(ws.row_scale2), l2_acts=ws.l2_acts.data_ptr(),
            l2_sf=ws.l2_sf.data_ptr(), down=ws.down.data_ptr(), extra=None if extra is None else extra.data_ptr(),
            extra_done=None if extra_done is None else extra_done.data_ptr(), num_tokens=tokens, lane_clusters=lane,
            flags=(STEAL if steal else 0) | weights.flags, reserved=0, stamps=None if stamps is None else stamps.data_ptr(),
            tap_gu=None if tap is None else tap.data_ptr())
        y_ptr = ctypes.c_void_p(y.data_ptr())
        maps = [layout.map_values, layout.map_scales, weights.map_w13, weights.map_s13, ws.map_l2_acts, ws.map_l2_sf,
                weights.map_w2, weights.map_s2, weights.map_w13_host, weights.map_s13_host, weights.map_w2_host,
                weights.map_s2_host]
        params = (ctypes.c_void_p * 14)(ctypes.addressof(y_ptr), ctypes.addressof(args), *[m.getPtr() for m in maps])
        attrs = []
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = 2, 1, 1
        attrs.append(a)
        if pdl:
            b = cu.CUlaunchAttribute()
            b.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            b.value.programmaticStreamSerializationAllowed = 1
            attrs.append(b)
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.sms, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.threads, 1, 1
        cfg.sharedMemBytes = self.smem
        cfg.hStream = self._stream()
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        with torch.cuda.device(self.device):
            _ok(cu.cuLaunchKernelEx(cfg, self.f, ctypes.addressof(params), 0))


class Weights:
    """tensor maps over a part's expert tensors (TRT-LLM layout), read in place, and the down projection's scales; with
    `host`, the same for the part in host memory (device views of registered host memory: w13, s13, w2, s2, w2_amax,
    w2_den). Without it, the host maps repeat the GPU part's (a call then has no host tiles). MXFP8: the scale
    tensors hold exponent bytes, w2_amax and w2_den are None"""

    def __init__(self, k, w13, s13, w2, s2, w2_amax=None, w2_den=None, host=None, host_promotion=256, sf6=(False, False)):
        """sf6 = (gate / up, down): that scale tensor of the GPU part holds 6-bit codes, uint8 [E, 3/4 of the bytes]
        (ink2/sf6.py), and the caller's amax of that projection (w2_amax here; the gate / up amax in the routing
        kernel's row scales) is 2^8 times the weights' own. The kernel must be built with SF6_BUILD."""
        self.n = w13.shape[0]
        self.sf6 = tuple(bool(v) for v in sf6)
        assert not any(self.sf6) or (k.nvfp4 and "-DINK2_MEGA_SF6" in k.extra), "6-bit scales need an NVFP4 kernel built with SF6_BUILD"
        self.flags = (SF6_L1 if self.sf6[0] else 0) | (SF6_L2 if self.sf6[1] else 0)
        self.map_w13, self.map_s13, self.map_w2, self.map_s2 = self._maps(k, w13, s13, w2, s2, w2_amax, w2_den,
                                                                          sf6=self.sf6)
        self.w2_amax, self.w2_den = w2_amax, w2_den
        self.keep = [w13, s13, w2, s2]
        if host is not None and host[0].shape[0] > 0:
            hw13, hs13, hw2, hs2, ha2, hd2 = host
            self.n_host = hw13.shape[0]
            self.map_w13_host, self.map_s13_host, self.map_w2_host, self.map_s2_host = self._maps(
                k, hw13, hs13, hw2, hs2, ha2, hd2, host_promotion)
            self.w2_amax_host, self.w2_den_host = ha2, hd2
            self.keep += [hw13, hs13, hw2, hs2]
        else:
            self.n_host = 0
            self.map_w13_host, self.map_s13_host, self.map_w2_host, self.map_s2_host = (
                self.map_w13, self.map_s13, self.map_w2, self.map_s2)
            self.w2_amax_host, self.w2_den_host = w2_amax, w2_den

    @staticmethod
    def _map_sf6(k, s, E, rows, cols, promotion):
        """6-bit codes of a scale tensor [E, rows, cols / 16]: [E * rows / 128 atoms][cols / 64 chunks][4 rows of 128
        codes (96 bytes)]; a stage's box is its 16 rows"""
        chunks = cols // 64
        n = E * (rows // 128) * chunks * 4
        assert s.dtype == torch.uint8 and s.is_contiguous() and s.numel() == n * 96 and s.data_ptr() % 32 == 0, (s.shape, n)
        return _tensor_map(_U6, s.data_ptr(), (128, n), (96,), (128, k.weight_k // 64 * 4), _SW[0], promotion)

    @staticmethod
    def _maps(k, w13, s13, w2, s2, w2_amax, w2_den, promotion=256, sf6=(False, False)):
        H, I, E = k.H, k.I, w13.shape[0]
        if not k.nvfp4:
            return Weights._maps_mx8(k, w13, s13, w2, s2, promotion)
        assert w2_amax.dtype == torch.float32 and w2_amax.is_contiguous() and w2_amax.numel() >= E
        assert w2_den.dtype == torch.float32 and w2_den.numel() >= 1
        wk = k.weight_k                   # inputs per request: 128 (64 bytes per row) or 256 (128 bytes per row)
        with torch.cuda.device(k.device):
            # both projections' rows as stored (the epilogues undo the shuffle): tiles of 128 rows
            m_w13 = _tensor_map(_FP4, _dense(w13, (E, 2 * I, H // 2)), (H, E * 2 * I), (H // 2,), (wk, k.block_n),
                                _SW[wk // 2], promotion)
            m_w2 = _tensor_map(_FP4, _dense(w2, (E, H, I // 2)), (I, E * H), (I // 2,), (wk, k.block_n),
                               _SW[wk // 2], promotion)
            # their block scales [row block][K chunk][128 words]
            if sf6[0]:
                m_s13 = Weights._map_sf6(k, s13, E, 2 * I, H, promotion)
            else:
                m_s13 = _tensor_map(_U32, _dense(s13, (E, 2 * I, H // 16)), (128, H // 64, E * 2 * I // 128),
                                    (512, H // 64 * 512), (128, wk // 64, 1), _SW[0], promotion)
            if sf6[1]:
                m_s2 = Weights._map_sf6(k, s2, E, H, I, promotion)
            else:
                m_s2 = _tensor_map(_U32, _dense(s2, (E, H, I // 16)), (128, I // 64, E * H // 128),
                                   (512, I // 64 * 512), (128, wk // 64, 1), _SW[0], promotion)
        return m_w13, m_s13, m_w2, m_s2

    @staticmethod
    def _maps_mx8(k, w13, s13, w2, s2, promotion=256):
        """MXFP8: a byte per value, 128-byte tiles of 128 rows; one scale word per (row, 128 inputs), so a 128-row atom
        per K chunk of 128 inputs"""
        H, I, E = k.H, k.I, w13.shape[0]
        with torch.cuda.device(k.device):
            m_w13 = _tensor_map(_U8, _dense(w13, (E, 2 * I, H)), (H, E * 2 * I), (H,), (k.block_k, k.block_n),
                                _SW[128], promotion)
            m_w2 = _tensor_map(_U8, _dense(w2, (E, H, I)), (I, E * H), (I,), (k.block_k, k.block_n), _SW[128], promotion)
            m_s13 = _tensor_map(_U32, _dense(s13, (E, 2 * I, H // 32)), (128, H // 128, E * 2 * I // 128),
                                (512, H // 128 * 512), (128, 1, 1), _SW[0], promotion)
            m_s2 = _tensor_map(_U32, _dense(s2, (E, H, I // 32)), (128, I // 128, E * H // 128),
                               (512, I // 128 * 512), (128, 1, 1), _SW[0], promotion)
        return m_w13, m_s13, m_w2, m_s2


class Carver:
    """hands out tensors from one byte buffer (each on a 1,024-byte boundary); without a buffer, allocates them"""

    def __init__(self, device, mem=None):
        self.device, self.mem, self.off = torch.device(device), mem, 0
        assert mem is None or (mem.dtype == torch.uint8 and mem.is_contiguous() and mem.data_ptr() % 1024 == 0)

    def __call__(self, shape, dtype):
        n = 1
        for d in shape:
            n *= d
        nbytes = n * torch.empty(0, dtype=dtype).element_size()
        if self.mem is None:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        assert self.off + nbytes <= self.mem.numel(), "the given memory is too small for the megakernel's buffers"
        t = self.mem[self.off:self.off + nbytes].view(dtype).view(shape)
        self.off += -(-nbytes // 1024) * 1024
        return t

    @staticmethod
    def size(specs):
        return sum(-(-n // 1024) * 1024 for n in specs)


class Layout:
    """the routing kernel's outputs for one call (allocated here, or carved from given memory: `carve`); `fill` writes
    them from a routing given per (token, slot), as a routing kernel would"""

    def __init__(self, k, carve=None):
        bm, mt, H = k.block_m, k.max_tiles, k.H
        self.k = k
        z = carve or Carver(k.device)
        vb, chunk = (H // 2, 64) if k.nvfp4 else (H, 128)       # bytes of a quantized row; inputs per scale word
        self.values = z((mt * bm, vb), torch.uint8)
        self.scales = z((mt, H // chunk, 512), torch.uint8)
        self.row_scale = z((mt * bm,), torch.float32) if k.nvfp4 else None
        self.gammas = z((mt * bm,), torch.float32)
        self.row_pick = z((mt * bm,), torch.int32)
        self.src2dst = z((k.max_tokens * k.topk,), torch.int32)
        self.tile_expert = z((mt,), torch.int32)
        self.tile_end = z((mt,), torch.int32)
        self.num_tiles = z((2,), torch.int32)
        self.task_counts = z((160,), torch.int32)
        self.tile_words = z((2 * mt,), torch.int64)
        with torch.cuda.device(k.device):
            if k.nvfp4:
                self.map_values = _tensor_map(_FP4, _dense(self.values, (mt * bm, vb)), (H, mt * bm), (vb,),
                                              (k.block_k, bm // 2), _SW[64])
            else:
                self.map_values = _tensor_map(_U8, _dense(self.values, (mt * bm, vb)), (H, mt * bm), (vb,),
                                              (k.block_k, bm // 2), _SW[128])
            self.map_scales = _tensor_map(_U32, _dense(self.scales, (mt, H // chunk, 512)), (128, H // chunk, mt),
                                          (512, H // chunk * 512), (128, k.block_k // chunk, 1), _SW[0])

    @staticmethod
    def nbytes(k):
        bm, mt, H = k.block_m, k.max_tiles, k.H
        vb, chunk = (H // 2, 64) if k.nvfp4 else (H, 128)
        return Carver.size([mt * bm * vb, mt * H // chunk * 512, 3 * 4 * mt * bm, 4 * k.max_tokens * k.topk, 4 * mt,
                            4 * mt, 8, 4 * 160, 8 * 2 * mt]) + 1024 * 4

    def reset(self):
        """what the routing kernel zeroes for every call"""
        self.task_counts.zero_()
        self.tile_words.zero_()

    def fill(self, xq, xs, row_scale, ids, gam, host_from=None):
        """xq uint8 [T, H / 2], xs uint8 [T, H / 16] (row-major block scales), row_scale fp32 [T, topk] (per pick),
        ids int [T, topk] (expert position or -1), gam fp32 [T, topk] -> the layout (host loop; not timed). MXFP8: xq
        [T, H] e4m3 bytes, xs [T, H / 32] exponent bytes, row_scale None. Experts at
        positions >= host_from are the host part's (expert host_from is its first). Rows of an expert are its picks in
        (token, slot) order, in tiles of BLOCK_M rows; tiles in expert order, the GPU part's first (the routing
        kernel's rule)"""
        k, bm = self.k, self.k.block_m
        T = ids.shape[0]
        ids_c = ids.cpu().tolist()
        hf = 1 << 30 if host_from is None else host_from
        cnt = {}
        for row in ids_c:
            for e in row:
                if e >= 0:
                    cnt[e] = cnt.get(e, 0) + 1
        experts = sorted(cnt)
        first_tile, ntiles = {}, [0, 0]
        tile_expert, tile_end = [], []
        for e in experts:                   # sorted: the GPU part's experts come first
            first_tile[e] = len(tile_expert)
            for j in range(-(-cnt[e] // bm)):
                t = len(tile_expert)
                tile_expert.append(e if e < hf else e - hf)
                tile_end.append(t * bm + min(bm, cnt[e] - j * bm))
                ntiles[e >= hf] += 1
        assert len(tile_expert) <= k.max_tiles, "too many tiles"
        seen = dict.fromkeys(experts, 0)
        src2dst, tok, dst, slot = [], [], [], []
        for t in range(T):
            for s in range(k.topk):
                e = ids_c[t][s]
                if e < 0:
                    src2dst.append(-1)
                    continue
                r = seen[e]
                d = (first_tile[e] + r // bm) * bm + r % bm
                seen[e] += 1
                src2dst.append(d)
                tok.append(t)
                dst.append(d)
                slot.append(t * k.topk + s)
        dev = k.device
        self.values.zero_()
        self.scales.zero_()
        if self.row_scale is not None:
            self.row_scale.zero_()
        self.gammas.zero_()
        self.row_pick.zero_()
        if dst:
            tok_t, dst_t = torch.tensor(tok, device=dev), torch.tensor(dst, device=dev)
            slot_t = torch.tensor(slot, device=dev)
            self.values[dst_t] = xq.view(torch.uint8)[tok_t]
            # scale (row r of tile, block c) at [tile, c // 4, 16 r + c % 4]
            nsc = xs.shape[1]                                    # block scales per row
            c = torch.arange(nsc, device=dev)
            r = (dst_t % bm)[:, None]
            off = ((dst_t // bm)[:, None] * (nsc // 4) + c[None, :] // 4) * 512 + 16 * r + c[None, :] % 4
            self.scales.view(-1)[off.reshape(-1)] = xs.view(torch.uint8)[tok_t].reshape(-1)
            if self.row_scale is not None:
                self.row_scale[dst_t] = row_scale.reshape(-1)[slot_t]
            self.gammas[dst_t] = gam.reshape(-1)[slot_t]
            self.row_pick[dst_t] = slot_t.to(torch.int32)
        self.src2dst.fill_(-1)
        self.src2dst[:T * k.topk] = torch.tensor(src2dst, dtype=torch.int32, device=dev)
        self.tile_expert.zero_()
        self.tile_end.zero_()
        if tile_expert:
            self.tile_expert[:len(tile_expert)] = torch.tensor(tile_expert, dtype=torch.int32, device=dev)
            self.tile_end[:len(tile_end)] = torch.tensor(tile_end, dtype=torch.int32, device=dev)
        self.num_tiles.copy_(torch.tensor(ntiles, dtype=torch.int32))
        self.reset()
        return self


class Workspace:
    """the kernel's own buffers: the bf16 activation with its block maxima and each pick's output (dense: one row per
    pick), the quantized activation with its block scales and the output scale of GEMM 2 (by layout row). MXFP8: the
    quantized activation, its block scales and each pick's output only"""

    def __init__(self, k, carve=None):
        bm, mt, H, I = k.block_m, k.max_tiles, k.H, k.I
        rows, picks = mt * bm, k.max_tokens * k.topk
        z = carve or Carver(k.device)
        vb, chunk = (I // 2, 64) if k.nvfp4 else (I, 128)       # bytes of a quantized row; inputs per scale word
        self.act = z((picks, I), torch.bfloat16) if k.nvfp4 else None
        self.act_bmax = z((picks, I // 16), torch.float32) if k.nvfp4 else None
        self.row_scale2 = z((rows,), torch.float32) if k.nvfp4 else None
        self.l2_acts = z((rows, vb), torch.uint8)
        self.l2_sf = z((I // chunk, mt * 128), torch.int32)
        self.down = z((picks, H), torch.bfloat16)
        self.block_m = bm
        with torch.cuda.device(k.device):
            if k.nvfp4:
                self.map_l2_acts = _tensor_map(_FP4, _dense(self.l2_acts, (rows, vb)), (I, rows), (vb,),
                                               (k.block_k, bm // 2), _SW[64])
            else:
                self.map_l2_acts = _tensor_map(_U8, _dense(self.l2_acts, (rows, vb)), (I, rows), (vb,),
                                               (k.block_k, bm // 2), _SW[128])
            self.map_l2_sf = _tensor_map(_U32, _dense(self.l2_sf, (I // chunk, mt * 128), 4), (mt * 128, I // chunk),
                                         (mt * 128 * 4,), (128, k.block_k // chunk), _SW[0])

    @staticmethod
    def nbytes(k):
        bm, mt, H, I = k.block_m, k.max_tiles, k.H, k.I
        rows, picks = mt * bm, k.max_tokens * k.topk
        if not k.nvfp4:
            return Carver.size([rows * I, I // 128 * mt * 128 * 4, picks * H * 2]) + 1024
        return Carver.size([picks * I * 2, picks * I // 16 * 4, rows * 4, rows * I // 2, I // 64 * mt * 128 * 4,
                            picks * H * 2]) + 1024

    def scales_rowmajor(self, rows_idx):
        """the activation block scales of layout rows `rows_idx` as uint8 [n, I / 16] (row-major; MXFP8: [n, I / 32]),
        for tests"""
        k_chunks = self.l2_sf.shape[0]
        bm = self.block_m
        t, r = rows_idx // bm, rows_idx % bm
        words = self.l2_sf[:, (t * 128 + 4 * r)].T.contiguous()          # [n, K chunks] int32
        return words.view(torch.uint8).reshape(rows_idx.numel(), k_chunks * 4)
