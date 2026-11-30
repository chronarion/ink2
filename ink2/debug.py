"""INK2_DEBUG=1: eager-mode checks for the split MoE (no effect inside CUDA graph capture, off by default).

At each named stage of a MoE call, wait for every GPU (a failure names the stage it surfaced at), then check the route
state of every expert part of every layer: vLLM's route kernels take `counters` and `counts` zeroed and reset them, so
between kernels they must all read zero; a nonzero entry is the footprint of a stray write (or of a route kernel that
did not finish), and the first one is logged with the stage it appeared at. note() logs the first band calls of
layer 0 and the first non-finite MoE input, Grace partial or output.

Always on: install_memory_report(), three INK2_MEMORY lines per start (what the GPU holds when the KV cache is sized, and
what the CUDA graphs' pools hold)."""
import os
import sys

import torch

ENABLE = os.environ.get("INK2_DEBUG", "0") == "1" or os.environ.get("INK2_GRACE_DEBUG", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_DEBUG {m}\n")
PARTS = []                    # (layer, part name, buffer name, tensor)
_S = {"calls": 0, "bad": False, "dirty": 0, "flat": None}


def register(layer, name, part):
    if ENABLE:
        for buf in ("counts", "counters"):
            PARTS.append((layer, name, buf, getattr(part, buf)))
        _S["flat"] = None
        if name == "tail" and getattr(part, "nvfp4", False):
            # The tail's weight amax is a view that ends where the Grace part's tensor ends. route3 once loaded one
            # entry per padded lane from it: where that tensor is the last thing before a 2 MiB boundary of GPU memory,
            # such a load leaves the block (an illegal access when nothing is mapped behind it). Name those layers.
            a = part.w13_weight_amax
            end = a.data_ptr() + a.numel() * a.element_size()
            past = (part.n_pad - part.n) * a.element_size()
            if past and (end + past - 1) >> 21 != (end - 1) >> 21:
                _LOG(f"layer {layer}: the tail's weight amax ends {-end % (1 << 21)} bytes before the 2 MiB boundary "
                     f"0x{-(-end >> 21) << 21:x}; its {part.n_pad - part.n} padded lanes ({past} bytes) lie past the "
                     f"tensor ({part.n} experts, {part.n_pad} lanes)")


def _active():
    return ENABLE and not torch.cuda.is_current_stream_capturing()


def sync(stage):
    if not _active():
        return
    for d in range(torch.cuda.device_count()):
        try:
            torch.cuda.synchronize(d)
        except Exception as e:
            _LOG(f"device {d} failed at or before stage '{stage}': {e}")
            raise
    if _S["dirty"] >= 3 or not PARTS:
        return
    ts = [t for *_, t in PARTS]
    if not bool(torch.stack([t.ne(0).any() for t in ts]).any()):
        return
    _S["dirty"] += 1
    for layer, name, buf, t in PARTS:
        nz = t.ne(0).nonzero().flatten()
        if nz.numel():
            _LOG(f"nonzero route state after stage '{stage}': layer {layer} {name}.{buf} (size {t.numel()}): "
                 f"entries {nz[:8].tolist()} = {t[nz[:8]].tolist()}")
            if _S["dirty"] == 1:
                break


def note(layer, T, grace, x, out=None, partial=None):
    if not _active():
        return
    if layer == 0 and _S["calls"] < 40:
        _S["calls"] += 1
        _LOG(f"band call T={T} grace={grace}")
    if _S["bad"]:
        return
    for name, t in (("input", x), ("grace partial", partial), ("output", out)):
        if t is not None and not bool(torch.isfinite(t).all()):
            _S["bad"] = True
            bad = (~torch.isfinite(t.float())).nonzero()[:4].tolist()
            _LOG(f"non-finite {name} at layer {layer} T={T} grace={grace}: first at {bad}")
            return


def probe_band(b, layer, T):
    """read the band's pinned slot through its GB300-side views (an invalid mapping faults here, named)"""
    if not _active():
        return
    sync(f"before the band slot probe, layer {layer} T={T}")
    for name in ("x_g", "ids_g", "gam_g", "y_g"):
        v = getattr(b, name)
        float(v.float().sum())
        sync(f"band slot probe {name} (ptr {v.data_ptr():#x}, host {getattr(b, name[:-1] + 'h').data_ptr():#x}), "
             f"layer {layer} T={T}")


def check_route(layer, T, src, gam, tiles, plan, W):
    """the band route's output on the host: layout rows within plan.rows, tile experts within the warm band"""
    if not _active():
        return
    s, t = src.cpu(), tiles.cpu()
    rows, tile, m = plan.rows, plan.tile, plan.max_ctas
    used = s[s >= 0]
    bad = []
    if used.numel() and int(used.max()) >= rows:
        bad.append(f"src max {int(used.max())} >= rows {rows}")
    if used.numel():
        te = t[(used // tile).long()]
        if int(te.min()) < 0 or int(te.max()) >= W:
            bad.append(f"tile experts {te.tolist()[:16]} outside [0, {W})")
    if bad:
        _LOG(f"band route layer {layer} T={T}: rows {rows} tile {tile} max_ctas {m} tiles size {t.numel()} gam size "
             f"{gam.numel()}; src {s.tolist()[:16]}; tiles {t.tolist()[:24]}" + (f"; BAD: {bad}" if bad else ""))


# INK2_PROF_STEPS=start:stop (development): cudaProfilerStart / Stop around real steps [start, stop) of the model runner,
# for nsys --capture-range=cudaProfilerApi (the boot, its warm-up and its CUDA graph captures then run without tracing)
_PROF = os.environ.get("INK2_PROF_STEPS", "")


def install_profiler_steps():
    if not _PROF:
        return
    a, b = (int(v) for v in _PROF.split(":"))
    from vllm.v1.worker.gpu import model_runner as mr
    cls = mr.GPUModelRunner
    orig = cls.execute_model
    n = [0]

    def execute_model(self, scheduler_output, *args, **kwargs):
        real = scheduler_output.total_num_scheduled_tokens and not kwargs.get("dummy_run", False) and not any(
            r.startswith("_") for r in scheduler_output.num_scheduled_tokens)
        if real:
            if n[0] == a:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                _LOG(f"profiler started at step {a}")
            elif n[0] == b:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                _LOG(f"profiler stopped at step {b}")
            n[0] += 1
        return orig(self, scheduler_output, *args, **kwargs)
    cls.execute_model = execute_model


def install_memory_report():
    """Two log lines per start: what the GPU holds when vLLM sizes the KV cache, before and after its profile run, in
    MiB (the profiler's own report rounds to 0.01 GiB, five KV blocks). Two starts that should have the same KV
    capacity can be compared part by part: tensors, the blocks the allocator keeps, memory outside the allocator
    (context, kernel code, mappings), and the peak the profiler reserves on top."""
    try:
        from vllm.v1.worker import gpu_worker as gw
        orig = gw.Worker.determine_available_memory
    except Exception as e:  # noqa: BLE001
        _LOG(f"no memory report: {e!r}")
        return
    mib = 2.0 ** 20

    def line(worker, when, kv=None):
        try:
            dev = worker.device
            used = worker.init_snapshot.free_memory - torch.cuda.mem_get_info(dev)[0]
            st = torch.cuda.memory_stats(dev)
            alloc, held = st.get("allocated_bytes.all.current", 0), st.get("reserved_bytes.all.current", 0)
            peak = st.get("allocated_bytes.all.peak", 0)
            pools = ", ".join(f"{name} pool {st.get(f'reserved_bytes.{name}_pool.current', 0) / mib:.1f} in "
                              f"{st.get(f'segment.{name}_pool.current', 0)} blocks" for name in ("small", "large"))
            sys.stderr.write(
                f"INK2_MEMORY {when}: {dev} holds {used / mib:.1f} MiB more than before the engine: tensors "
                f"{alloc / mib:.1f}, allocator {held / mib:.1f} ({pools}), outside the allocator "
                f"{(used - held) / mib:.1f}; peak of tensors {peak / mib:.1f}"
                + (f"; KV cache {kv / mib:.1f} MiB" if kv is not None else "") + "\n")
        except Exception as e:  # noqa: BLE001
            _LOG(f"memory report failed: {e!r}")

    def determine_available_memory(self, *args, **kwargs):
        line(self, "weights loaded")
        kv = orig(self, *args, **kwargs)
        line(self, "profile run done", kv)
        return kv
    gw.Worker.determine_available_memory = determine_available_memory

    # A third line after the CUDA graphs are captured: what their private pools hold. A pool keeps every block it ever
    # needed; a freed block serves a later request only if it is large enough, so requests of several sizes that are
    # never alive together can still add up there. Segments are listed by size (MiB x count), largest first.
    try:
        from vllm.v1.worker.gpu import model_runner as mr
        orig_capture = mr.GPUModelRunner.capture_model
    except Exception as e:  # noqa: BLE001
        _LOG(f"no graph pool report: {e!r}")
        return

    def capture_model(self, *args, **kwargs):
        try:
            dev = torch.cuda.current_device()
            torch.cuda.empty_cache()
            free0, held0 = torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_reserved(dev)
        except Exception:  # noqa: BLE001
            free0 = held0 = None
        out = orig_capture(self, *args, **kwargs)
        try:
            segs = [s for s in torch.cuda.memory_snapshot()
                    if s["device"] == dev and tuple(s.get("segment_pool_id", (0, 0))) != (0, 0)]
            sizes = {}
            for s in segs:
                k = round(s["total_size"] / mib)
                sizes[k] = sizes.get(k, 0) + 1
            big = ", ".join(f"{k} x {n}" for k, n in sorted(sizes.items(), reverse=True)[:24])
            took = ""
            if free0 is not None:
                used = free0 - torch.cuda.mem_get_info(dev)[0]
                held = torch.cuda.memory_reserved(dev) - held0
                took = (f"the capture took {used / mib:.1f} MiB: {held / mib:.1f} in the allocator, "
                        f"{(used - held) / mib:.1f} outside it (kernel code, graphs); ")
            sys.stderr.write(
                f"INK2_MEMORY graphs captured: {took}the graphs' pools hold {sum(s['total_size'] for s in segs) / mib:.1f} "
                f"MiB in {len(segs)} segments on {len({s['stream'] for s in segs})} streams "
                f"({sum(s['active_size'] for s in segs) / mib:.1f} in live tensors); segments by size: {big}\n")
        except Exception as e:  # noqa: BLE001
            _LOG(f"graph pool report failed: {e!r}")
        return out
    mr.GPUModelRunner.capture_model = capture_model
