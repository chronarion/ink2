"""The NVFP4 MoE megakernel (include/ink2_mega/sm100_nvfp4_mega.cuh): build, tensor maps, launch.

    import megamoe
    k = megamoe.Kernel(device, block_m=16)                      # nvcc build (cached), module load, launch sizes
    w = megamoe.Weights(k, w13, s13, w2, s2, w2_amax, w2_den)   # the engine's expert tensors, read where they are
    lay = megamoe.Layout(k)                                     # what the routing kernel writes for one call
    ws = megamoe.Workspace(k)                                   # the kernel's own buffers (one per stream)
    k.launch(w, lay, ws, y, tokens, extra=None)                 # on the current torch stream of `device`

y[t] = bf16(sum over t's slots, in slot order, of the slot's row of the expert path, + extra[t]), with the expert path of
Inkling 2 Small's serving image: gate / up = bf16(S1 * row_scale), a = bf16(SiTU(g, u) * gamma), a quantized to NVFP4
(row amax, the two-candidate block rule), down = bf16(S2 * (a_amax * w2_amax) * rcp(1536 * den2)).

Expert tensors are those of the TRT-LLM batched GEMMs (rows shuffled in blocks of 32, block scales R128c4), all
experts of a part back to back: w13 uint8 [E, 2 I, H / 2], s13 [E, 2 I, H / 16], w2 uint8 [E, H, I / 2], s2 [E, H, I / 16];
w2_amax fp32 [E] and w2_den fp32 [1] are the down projection's weight amax and outer-scale denominator.

A call's layout (the routing kernel's outputs; `Layout` allocates them, a routing kernel may own them instead):
    values      uint8 [tiles * BLOCK_M, H / 2]   quantized rows, sorted by expert, one tile of BLOCK_M rows per expert
    scales      uint8 [tiles, H / 64, 512]       block scales, R128c4 with one 128-row atom per tile: scale (row r of
                                                 the tile, block c) at [tile, c // 4, 16 r + c % 4] for r < 32
    row_scale   fp32 [tiles * BLOCK_M]           output scale of the gate / up GEMM per row: (x_amax * w13_amax) * rcp
    gammas      fp32 [tiles * BLOCK_M]           routing weight per row
    src2dst     int32 [tokens * topk]            row of each (token, slot), -1: not computed here
    tile_expert, tile_end, num_tiles             int32: expert position and end row (tile * BLOCK_M + rows) per tile
    task_counts uint32 [96], tile_words uint64 [2 tiles]   zero before every launch

The kernel is built by nvcc from this directory's headers and the DeepGEMM headers of the serving image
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
SOURCE = """
#include <ink2_mega/sm100_nvfp4_mega.cuh>

using namespace ink2_mega;

using Config = MegaConfig<{params}>;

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
    auto ptr = reinterpret_cast<void*>(&sm100_nvfp4_mega_impl<{params}>);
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
                                               "row_scale", "gammas", "src2dst", "w2_amax", "w2_den", "act",
                                               "act_bmax", "row_scale2", "l2_acts", "l2_sf", "down", "extra")]
    _fields_ += [("num_tokens", ctypes.c_uint32), ("reserved", ctypes.c_uint32), ("stamps", ctypes.c_void_p),
                 ("tap_gu", ctypes.c_void_p)]


def deep_gemm_include():
    import vllm
    return os.path.join(os.path.dirname(vllm.__file__), "third_party", "deep_gemm", "include")


def _headers():
    d = os.path.join(HERE, "include", "ink2_mega")
    return [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".cuh")]


def build(params, build_dir, include=None, nvcc="/usr/local/cuda/bin/nvcc", extra=(), keep=False):
    """the cubin of one instantiation (cached by the hash of its sources and flags); keep: also the PTX and SASS"""
    include = include or deep_gemm_include()
    src = SOURCE.format(params=params)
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


def _tensor_map(dtype, ptr, dims, strides, box, swizzle):
    return _ok(cu.cuTensorMapEncodeTiled(
        dtype, len(dims), ptr, [cu.cuuint64_t(int(d)) for d in dims], [cu.cuuint64_t(int(s)) for s in strides],
        [cu.cuuint32_t(int(b)) for b in box], [cu.cuuint32_t(1)] * len(dims),
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))


_FP4 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
_U8 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
_U32 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
_SW = {0: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE, 32: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
       64: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B}


def _dense(t, shape, itemsize=1):
    assert t.is_contiguous() and tuple(t.shape) == tuple(shape) and t.element_size() == itemsize, (t.shape, shape, t.dtype)
    assert t.data_ptr() % 16 == 0
    return t.data_ptr()


class Kernel:
    """one compiled instantiation, loaded into the current CUDA context of `device`.
    act_fma_cols: columns of an activation row quantized with the fused error term (2048: the serving image; other
    values only for the tests' control builds); stages: pipeline depth (default by tile, see below)"""

    def __init__(self, device, hidden=4608, inter=2304, topk=8, block_m=16, max_tiles=256, stages=None, sms=None,
                 act_fma_cols=ACT_FMA_COLS, static_first_wave=True, build_dir=None, include=None, extra=(), keep=False):
        self.device = torch.device(device)
        # pipeline stages: 6 for 16-row tiles (a release waits for the SM's loads in flight: fewer stages hand a tile
        # over sooner, and the stream holds its rate), 9 for 32-row tiles (calls of 17-32 rows read more experts)
        stages = stages or (6 if block_m <= 16 else 9)
        self.stages = stages
        self.H, self.I, self.topk, self.block_m, self.max_tiles = hidden, inter, topk, block_m, max_tiles
        self.block_k, self.block_n = 128, 128
        self.store_block_m = 8 if block_m <= 16 else 16
        self.act_fma_cols = act_fma_cols
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)                       # the device's context is current on this thread
            self.sms = sms or torch.cuda.get_device_properties(self.device).multi_processor_count
            params = (f"{hidden}, {inter}, {topk}, {block_m}, {self.block_n}, {self.block_k}, {self.store_block_m}, "
                      f"{max_tiles}, {stages}, {self.sms}, {act_fma_cols}, {'true' if static_first_wave else 'false'}")
            self.cubin = build(params, build_dir or os.path.join(HERE, "build"), include, extra=extra, keep=keep)
            with open(self.cubin, "rb") as f:
                self.module = _ok(cu.cuModuleLoadData(f.read()))
            n = _ok(cu.cuModuleGetFunctionCount(self.module))
            funcs = {_ok(cu.cuFuncGetName(f)).decode(): f for f in _ok(cu.cuModuleEnumerateFunctions(n, self.module))}
            self.f_info = next(f for name, f in funcs.items() if "ink2_mega_info" in name)
            self.f = next(f for name, f in funcs.items() if "sm100_nvfp4_mega_impl" in name)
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

    def launch(self, weights, layout, ws, y, tokens, extra=None, pdl=True, stamps=None, tap=None):
        """y bf16 [>= tokens, H] <- each token's sum of its rows (+ extra fp32 [>= tokens, H]). Returns immediately
        (stream order). stamps: int64 [SMs, 16] for a build with -DINK2_MEGA_STAMPS, zeroed by the caller; tap: bf16
        [rows, 2 I] for a build with -DINK2_MEGA_TAP (the gate / up outputs)"""
        assert y.dtype == torch.bfloat16 and y.is_contiguous() and y.shape[1] == self.H and y.shape[0] >= tokens
        assert y.data_ptr() % 16 == 0
        assert tokens * self.topk <= layout.src2dst.numel()
        if extra is not None:
            assert extra.dtype == torch.float32 and extra.is_contiguous() and extra.shape[1] == self.H
            assert extra.shape[0] >= tokens and extra.data_ptr() % 16 == 0
        args = MegaArgs(
            tile_expert=layout.tile_expert.data_ptr(), tile_end=layout.tile_end.data_ptr(),
            num_tiles=layout.num_tiles.data_ptr(), task_counts=layout.task_counts.data_ptr(),
            tile_words=layout.tile_words.data_ptr(), row_scale=layout.row_scale.data_ptr(),
            gammas=layout.gammas.data_ptr(), src2dst=layout.src2dst.data_ptr(), w2_amax=weights.w2_amax.data_ptr(),
            w2_den=weights.w2_den.data_ptr(), act=ws.act.data_ptr(), act_bmax=ws.act_bmax.data_ptr(),
            row_scale2=ws.row_scale2.data_ptr(), l2_acts=ws.l2_acts.data_ptr(), l2_sf=ws.l2_sf.data_ptr(),
            down=ws.down.data_ptr(), extra=None if extra is None else extra.data_ptr(), num_tokens=tokens, reserved=0,
            stamps=None if stamps is None else stamps.data_ptr(), tap_gu=None if tap is None else tap.data_ptr())
        y_ptr = ctypes.c_void_p(y.data_ptr())
        maps = [layout.map_values, layout.map_scales, weights.map_w13, weights.map_s13, ws.map_l2_acts, ws.map_l2_sf,
                weights.map_w2, weights.map_s2]
        params = (ctypes.c_void_p * 10)(ctypes.addressof(y_ptr), ctypes.addressof(args), *[m.getPtr() for m in maps])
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
    """tensor maps over one part's expert tensors (TRT-LLM layout), read in place, and the down projection's scales"""

    def __init__(self, k, w13, s13, w2, s2, w2_amax, w2_den):
        H, I, E = k.H, k.I, w13.shape[0]
        assert w2_amax.dtype == torch.float32 and w2_amax.is_contiguous() and w2_amax.numel() >= E
        assert w2_den.dtype == torch.float32 and w2_den.numel() >= 1
        self.keep = (w13, s13, w2, s2)
        self.w2_amax, self.w2_den = w2_amax, w2_den
        self.n = E
        with torch.cuda.device(k.device):
            # gate / up rows as stored: 64-byte tiles of 128 rows
            self.map_w13 = _tensor_map(_FP4, _dense(w13, (E, 2 * I, H // 2)), (H, E * 2 * I), (H // 2,),
                                       (k.block_k, k.block_n), _SW[64])
            # block scales [row block][K chunk][128 words]
            self.map_s13 = _tensor_map(_U32, _dense(s13, (E, 2 * I, H // 16)), (128, H // 64, E * 2 * I // 128),
                                       (512, H // 64 * 512), (128, k.block_k // 64, 1), _SW[0])
            # down rows: each block of 32 stored rows is walked in the original row order (stored row 8 b + a holds
            # row 4 a + b: dimension 1 is b with a stride of 8 rows, dimension 2 is a with a stride of one row)
            kb = I // 2
            self.map_w2 = _tensor_map(_U8, _dense(w2, (E, H, kb)), (kb, 4, 8, E * H // 32), (8 * kb, kb, 32 * kb),
                                      (k.block_k // 2, 4, 8, 4), _SW[64])
            # their scales: word (32-row group d0, b, a) of a 128-row atom -> the atom in original row order
            self.map_s2 = _tensor_map(_U32, _dense(s2, (E, H, I // 16)), (4, 4, 8, I // 64, E * H // 128),
                                      (128, 16, 512, I // 64 * 512), (4, 4, 8, k.block_k // 64, 1), _SW[0])


class Layout:
    """the routing kernel's outputs for one call (allocated here; `fill` writes them from a routing given per
    (token, slot), as a routing kernel would)"""

    def __init__(self, k, tensors=None):
        dev, bm, mt, H = k.device, k.block_m, k.max_tiles, k.H
        self.k = k
        t = tensors or {}
        z = lambda name, shape, dtype: t[name] if name in t else torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
        self.values = z("values", (mt * bm, H // 2), torch.uint8)
        self.scales = z("scales", (mt, H // 64, 512), torch.uint8)
        self.row_scale = z("row_scale", (mt * bm,), torch.float32)
        self.gammas = z("gammas", (mt * bm,), torch.float32)
        self.src2dst = z("src2dst", (64 * k.topk,), torch.int32)
        self.tile_expert = z("tile_expert", (mt,), torch.int32)
        self.tile_end = z("tile_end", (mt,), torch.int32)
        self.num_tiles = z("num_tiles", (1,), torch.int32)
        self.task_counts = z("task_counts", (96,), torch.int32)
        self.tile_words = z("tile_words", (2 * mt,), torch.int64)
        with torch.cuda.device(dev):
            self.map_values = _tensor_map(_FP4, _dense(self.values, (mt * bm, H // 2)), (H, mt * bm), (H // 2,),
                                          (k.block_k, bm // 2), _SW[64])
            self.map_scales = _tensor_map(_U32, _dense(self.scales, (mt, H // 64, 512)), (128, H // 64, mt),
                                          (512, H // 64 * 512), (128, k.block_k // 64, 1), _SW[0])

    def reset(self):
        """what the routing kernel zeroes for every call"""
        self.task_counts.zero_()
        self.tile_words.zero_()

    def fill(self, xq, xs, row_scale, ids, gam):
        """xq uint8 [T, H / 2], xs uint8 [T, H / 16] (row-major block scales), row_scale fp32 [T, topk] (per pick),
        ids int [T, topk] (expert position or -1), gam fp32 [T, topk] -> the layout (host loop; not timed). Rows of a
        tile are its expert's picks in (token, slot) order, tiles in expert order (the routing kernel's rule)"""
        k, bm = self.k, self.k.block_m
        T = ids.shape[0]
        ids_c = ids.cpu().tolist()
        cnt = {}
        for row in ids_c:
            for e in row:
                if e >= 0:
                    cnt[e] = cnt.get(e, 0) + 1
        experts = sorted(cnt)
        assert len(experts) <= k.max_tiles and all(c <= bm for c in cnt.values()), "one tile per expert"
        tile_of = {e: i for i, e in enumerate(experts)}
        seen = dict.fromkeys(experts, 0)
        src2dst, tok, dst, slot = [], [], [], []
        for t in range(T):
            for s in range(k.topk):
                e = ids_c[t][s]
                if e < 0:
                    src2dst.append(-1)
                    continue
                d = tile_of[e] * bm + seen[e]
                seen[e] += 1
                src2dst.append(d)
                tok.append(t)
                dst.append(d)
                slot.append(t * k.topk + s)
        dev = k.device
        self.values.zero_()
        self.scales.zero_()
        self.row_scale.zero_()
        self.gammas.zero_()
        if dst:
            tok_t, dst_t = torch.tensor(tok, device=dev), torch.tensor(dst, device=dev)
            slot_t = torch.tensor(slot, device=dev)
            self.values[dst_t] = xq[tok_t]
            # scale (row r of tile, block c) at [tile, c // 4, 16 r + c % 4]
            c = torch.arange(k.H // 16, device=dev)
            r = (dst_t % bm)[:, None]
            off = ((dst_t // bm)[:, None] * (k.H // 64) + c[None, :] // 4) * 512 + 16 * r + c[None, :] % 4
            self.scales.view(-1)[off.reshape(-1)] = xs.view(torch.uint8)[tok_t].reshape(-1)
            self.row_scale[dst_t] = row_scale.reshape(-1)[slot_t]
            self.gammas[dst_t] = gam.reshape(-1)[slot_t]
        self.src2dst.fill_(-1)
        self.src2dst[:T * k.topk] = torch.tensor(src2dst, dtype=torch.int32, device=dev)
        self.tile_expert.zero_()
        self.tile_end.zero_()
        if experts:
            self.tile_expert[:len(experts)] = torch.tensor(experts, dtype=torch.int32, device=dev)
            self.tile_end[:len(experts)] = torch.tensor([i * bm + cnt[e] for i, e in enumerate(experts)],
                                                        dtype=torch.int32, device=dev)
        self.num_tiles.fill_(len(experts))
        self.reset()
        return self


class Workspace:
    """the kernel's own buffers: the bf16 activation with its block maxima, the quantized activation with its block
    scales, the output scale of GEMM 2, and each row's output"""

    def __init__(self, k):
        dev, bm, mt, H, I = k.device, k.block_m, k.max_tiles, k.H, k.I
        rows = mt * bm
        self.act = torch.zeros(rows, I, dtype=torch.bfloat16, device=dev)
        self.act_bmax = torch.zeros(rows, I // 16, dtype=torch.float32, device=dev)
        self.row_scale2 = torch.zeros(rows, dtype=torch.float32, device=dev)
        self.l2_acts = torch.zeros(rows, I // 2, dtype=torch.uint8, device=dev)
        self.l2_sf = torch.zeros(I // 64, mt * 128, dtype=torch.int32, device=dev)
        self.down = torch.zeros(rows, H, dtype=torch.bfloat16, device=dev)
        with torch.cuda.device(dev):
            self.map_l2_acts = _tensor_map(_FP4, _dense(self.l2_acts, (rows, I // 2)), (I, rows), (I // 2,),
                                           (k.block_k, bm // 2), _SW[64])
            self.map_l2_sf = _tensor_map(_U32, _dense(self.l2_sf, (I // 64, mt * 128), 4), (mt * 128, I // 64),
                                         (mt * 128 * 4,), (128, k.block_k // 64), _SW[0])

    def scales_rowmajor(self, rows_idx):
        """the activation block scales of layout rows `rows_idx` as uint8 [n, I / 16] (row-major), for tests"""
        k_chunks = self.l2_sf.shape[0]
        bm = self.act.shape[0] // (self.l2_sf.shape[1] // 128)
        t, r = rows_idx // bm, rows_idx % bm
        words = self.l2_sf[:, (t * 128 + 4 * r)].T.contiguous()          # [n, I / 64] int32
        return words.view(torch.uint8).reshape(rows_idx.numel(), k_chunks * 4)
