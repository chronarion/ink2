"""INK2_GROW_POOL=1 (with INK2_GROW and INK2_GROW_VMEM=1): the growing hot parts take their device memory from the KV
cache and give it back when the cache needs it.

vLLM's extensible KV cache is one reservation with a segment per layer group; after warm-up every block is backed by
device memory, in a few large driver allocations. Here the cache is mapped again, once, in UNITS: the smallest number
of blocks whose bytes are whole 2 MiB granules in every segment (512 blocks: 66 MiB per segment, 594 MiB and 32,768
tokens in all), one driver allocation per unit and segment; the blocks behind the last whole unit belong to it. A
unit is then one of

  KV        in vLLM's block pool: its blocks are free, cached or in use
  DRAINING  on its way out: its free blocks are taken out of the pool (cached contents are dropped: the host tier has
            them), blocks still in use follow as they are freed, and nothing new is allocated in it
  OUT       every block is out and every forward issued before that has completed: its memory is released and counts
            for the hot parts' budget (ink2/grow.py commits expert slots against it); a zeroed stand-in is mapped
            over its addresses instead, read-only
  (back)    its own memory mapped again, zeroed in stream order, its blocks appended to the pool's free queue

Nothing is copied when a unit leaves or returns; what moves is which use the bytes are mapped for.

Which units leave. vLLM hands blocks out oldest-freed first, so after a while every unit has some blocks in use and
none would ever be free as a whole. Hence the draining state: every unit beyond what the cache needs starts to drain
at once, the ones with the fewest blocks in use first; new requests then land in the units that stay, and the
draining ones leave as their requests and holds end. What the cache needs, in blocks: the ones in use (running
requests and holds, also those still in use in draining units: what follows those requests takes blocks from the
units that stay), the prompts still to be read (of running and waiting requests: that memory is never lent), and
INK2_GROW_POOL_SPARE units of free blocks; units start to drain only for what the pool has had free beyond that for
INK2_GROW_POOL_AFTER seconds. A draining unit whose last blocks are not freed within INK2_GROW_POOL_STUCK seconds (a
long generation, or a prefix that request after request shares) goes back to the cache and is left alone for five
times as long. Units that are ready leave together, up to four per departure; a departure waits for the step on the
GPU once, so none happens beside a prompt chunk (behind a chunk that wait costs the prompt the next chunk's
preparation, behind a decode step a few milliseconds). The lowest unit that is out comes back first.

Why a unit that is out still reads as zeros: kernels read blocks that no request owns. vLLM's forward tables keep,
past a request's last block, the block ids an earlier and longer request left in that row, and an attention kernel
can load such a block's first bytes (masked: its values never count). With the whole cache mapped that read is
harmless; with a unit's memory gone it faulted (12-03, arms s-pool and s-pool-dbg1: Xid 31, a kernel's read at the
first byte of a block of the unit that had left a moment before). So a unit that is out is never left unmapped: a
stand-in (one zeroed allocation per size of range, mapped at every such range) reads as zeros, and a write there
faults. A stand-in is always mapped whole: the driver maps an allocation only in full (error 801 for a part of one,
whatever was mapped before), so the last unit, which is larger, has a stand-in of its own size. A range changes hands
only while the forward's stream is idle: between the two driver calls nothing is mapped there. A stand-in exists
only while a range of its size is out, and the stand-ins' bytes and the pager's scratch come out of what the hot
parts may commit, so the GPU never has less free memory than without the pool.

Conversations that have just ended keep their blocks for INK2_GROW_POOL_HOLD seconds (30): four returns in five follow
a tool call within seconds (the agent benchmark's plans), and a unit that holds such blocks does not leave. When the
pool is short the order is: units that were about to leave stay, units that are out come back, and only then held
blocks are let go.

How memory comes back. A request that is about to get its first blocks takes back, before its first chunk, what its
whole prompt needs beyond the free blocks (admit()), and with it what the other waiting prompts need after their
prefix hits: the GPU is idle then or inside a decode step. The count is vLLM's own (blocks per token differ with a
request's length: KV groups of 4- and 64-token blocks, some keeping a window only). The fallback is the allocation
itself: when vLLM cannot allocate blocks for a request while units are out, take_back() runs inside that call (the
scheduler and the model runner are one thread) and the allocation is tried again, so a request never waits a step
longer for blocks than without the pool, and a running request is never preempted for blocks that the hot parts
hold. A take-back: units that were draining stay (no wait); for units that are out the pager lowers expert bounds,
waits for the forwards that could still read those slots, releases their memory, then the units are mapped, zeroed
and their blocks returned. That wait is for the step on the GPU, and the next step's preparation then has no step to
hide behind: in the middle of a prompt that is about 100 ms (12-03, arm s-pool-fix1: a 1M-token prompt that took a
unit back per chunk read 15% slower; 12-04, arm g-prof-pool-gb: a new 64K prompt 128 ms later for one such wait),
which is why the memory comes back in front of the prompt.

  INK2_GROW_POOL          1: on
  INK2_GROW_POOL_KEEP     units the KV cache always keeps (2: the null block's unit and one more)
  INK2_GROW_POOL_SPARE    free units the pool keeps beyond the ones that leave (2)
  INK2_GROW_POOL_AFTER    seconds the pool must have had them (1.0)
  INK2_GROW_POOL_MAX      most units out (default: all but KEEP)
  INK2_GROW_POOL_HOLD     seconds a finished request's blocks stay pinned (30; 0: not at all)
  INK2_GROW_POOL_DRAINS   units that may be draining at once (64)
  INK2_GROW_POOL_STUCK    seconds a unit may drain before it is given back to the cache (120)
  INK2_GROW_POOL_LEAVE    seconds between two departures (0.5; a departure's driver calls, about 2 ms per unit, run
                          with the GPU idle)
  INK2_GROW_POOL_SLOW_MS  an allocation that waited this long for memory is written to the log (20)
  INK2_GROW_POOL_TRACE    (development) address ranges, every unit and slot range that moves, vLLM's block count per
                          request length, every take-back in front of a prompt, what requests hold when they end
  INK2_GROW_POOL_STORM    (test) every that many forwards a random number of units is taken back
"""
import os
import sys
import time

import torch

_E = os.environ.get
ENABLE = _E("INK2_GROW_POOL", "0") == "1"
KEEP = int(_E("INK2_GROW_POOL_KEEP", "2"))
SPARE = int(_E("INK2_GROW_POOL_SPARE", "2"))
AFTER = float(_E("INK2_GROW_POOL_AFTER", "1.0"))
MAX_OUT = int(_E("INK2_GROW_POOL_MAX", "0"))
HOLD_S = float(_E("INK2_GROW_POOL_HOLD", "30"))
STORM = int(_E("INK2_GROW_POOL_STORM", "0"))
DRAINS = int(_E("INK2_GROW_POOL_DRAINS", "64"))
LEAVE_S = float(_E("INK2_GROW_POOL_LEAVE", "0.5"))
STUCK_S = float(_E("INK2_GROW_POOL_STUCK", "120"))
BATCH = 4                       # units that start to drain per forward, and that leave per departure
RESERVE = 64 << 20              # of the lent bytes, not for expert slots: the pager's scratch (ink2/grow.py)
SLOW_MS = float(_E("INK2_GROW_POOL_SLOW_MS", "20"))    # an allocation that waited this long for memory is logged
TRACE = _E("INK2_GROW_POOL_TRACE", "0") == "1"           # (development) addresses, and every unit that leaves or returns
_LOG = lambda m: sys.stderr.write(f"INK2_POOL {m}\n")
KV, DRAINING, OUT = 0, 1, 2


class Pool:
    def __init__(self):
        self.kv = None              # vLLM's ExtensibleKVCache
        self.buf = None             # its _VirtualBuffer
        self.pool = None            # vLLM's BlockPool of the GPU
        self.unit = 0               # blocks per unit
        self.unit_bytes = 0
        self.state = []             # per unit
        self.maps = []              # per unit: [(handle, offset, size)], one per segment, while it is the cache's
        self.ranges = []            # per unit: [(start, end)] byte ranges, one per segment
        self.stand = {}             # range size -> [handle, mappings]: the zeroed allocations mapped over units that are out
        self.stand_max = 0          # bytes of one stand-in of every size (what the hot parts never get)
        self.stood = []             # per unit: [(offset, size)] where the stand-in is mapped
        self.bytes_out = 0          # device memory released now
        self.holds = None           # deque of (expiry, blocks): finished requests' blocks, pinned for a while
        self.held = 0
        self.owned = []             # per unit: blocks out of the pool
        self.event = {}             # unit -> event behind the forwards that could still read it
        self.out = 0                # units whose memory is unmapped
        self.rich_since = None      # since when the pool has had units to spare, and the fewest it had since then
        self.rich_n = 0
        self.todo = []              # units that are to start draining, a few per forward: (blocks in use then, -unit)
        self.since = {}             # unit -> when it started to drain
        self.avoid = {}             # unit -> not chosen again before this time (it did not drain in STUCK_S seconds)
        self.left_at = 0.0          # when units last left
        self.prev_tokens = 0        # tokens of the forward before this one (the one a departure would wait for)
        self.said_at = 0.0
        self.quiet_until = 0.0      # no unit starts to drain before this time (an allocation has just had to wait)
        self.full = None
        self.stats = dict(lent=0, back=0, take_back=0, take_back_ms=0.0, worst_ms=0.0, waited=0, drains=0, dropped=0,
                          undrained=0)
        self.waits = []             # (ms in all, ms of it not waiting for the GPU's own work) per allocation that had to
                                    # take memory back (all its rounds), the last 4096
        self.rng = None
        self.ticks = 0
        self.sched = None           # vLLM's scheduler (its running and waiting requests)
        self.exact = None           # False once vLLM's own block count could not be asked
        self.blocks_per_token = 0.0  # blocks a long prompt takes per token, over all KV groups

    # ---- start: the KV cache mapped in units
    def adopt(self, runner):
        kv = getattr(runner, "extensible_kv_cache", None)
        if kv is None:
            _LOG("no extensible KV cache: the hot parts keep the memory they have")
            return
        buf = kv.buffer._buffer
        gran, n = buf.granularity, kv.num_committed_blocks
        unit = 1
        for stride in kv.segment_strides:           # the smallest block count that ends on a granule in every segment
            import math
            unit = math.lcm(unit, gran // math.gcd(stride, gran))
        if any(off % gran for off in kv.segment_offsets) or n // unit <= KEEP:
            _LOG(f"KV cache not unit-mapped (segment offsets on granules: {not any(off % gran for off in kv.segment_offsets)}, "
                 f"{n} blocks, unit {unit}): the hot parts keep the memory they have")
            return
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        units = n // unit                           # whole units; the blocks behind them stay with unit `units - 1`
        buf.release_physical()
        maps, ranges = ([[] for _ in range(units)] for _ in range(2))
        for off, stride in zip(kv.segment_offsets, kv.segment_strides):
            for u in range(units):
                a = off + u * unit * stride
                b = off + ((u + 1) * unit if u < units - 1 else n) * stride
                b = -(-b // gran) * gran
                maps[u].append(self._commit(buf, a, b))
                ranges[u].append((a, b))
        self.ranges = ranges
        self.stand_max = sum({b - a for r in ranges for a, b in r})
        self.stood = [[] for _ in range(units)]
        import collections
        self.holds = collections.deque()
        self.full = kv.buffer.full_view()
        for off, stride in zip(kv.segment_offsets, kv.segment_strides):
            self.full[off:off + n * stride].zero_()
        torch.cuda.synchronize()
        self.kv, self.buf, self.unit, self.maps = kv, buf, unit, maps
        self.unit_bytes = unit * kv.bytes_per_block
        self.state = [KV] * units
        self.owned = [[] for _ in range(units)]
        _LOG(f"KV cache mapped in {units} units of {unit} blocks ({self.unit_bytes / 2 ** 20:.0f} MiB, "
             f"{len(kv.segment_strides)} segments) in {time.perf_counter() - t0:.2f} s; the cache keeps at least {KEEP}")
        if TRACE:
            _LOG(f"trace: KV reservation 0x{buf.base_ptr:x} + 0x{buf.reserved_size:x}; {n} blocks; segment offsets "
                 f"{[hex(o) for o in kv.segment_offsets]}, block strides {sorted(set(kv.segment_strides))}; unit u of segment "
                 f"k: [base + off_k + u * {unit} * stride, + {unit} * stride)")

    def bind(self, scheduler):
        if self.pool is None and self.kv is not None:
            self.pool = scheduler.kv_cache_manager.block_pool
            assert len(self.pool.blocks) >= len(self.state) * self.unit
            self.sched = scheduler
            if TRACE:                               # what a request of n tokens takes, by vLLM's count for an admission
                try:
                    mgr, sizes = scheduler.kv_cache_manager, (64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
                                                              131072, 262144, 524288, 1000000)
                    probe = lambda n: mgr.coordinator.get_num_blocks_to_allocate(
                        request_id="ink2-pool-probe", num_tokens=n, new_computed_blocks=mgr.empty_kv_cache_blocks.blocks,
                        num_encoder_tokens=0, total_computed_tokens=0, num_local_computed_tokens=0,
                        num_tokens_main_model=n, apply_admission_cap=True, prefill_end=n)
                    _LOG("trace: blocks a request of n tokens takes: " + ", ".join(f"{n}: {probe(n)}" for n in sizes))
                except Exception as e:  # noqa: BLE001
                    _LOG(f"trace: vLLM's block count cannot be asked ({e!r})")
            # vLLM's KV size in tokens is the blocks over what a full-length request takes in all groups
            cfg = getattr(getattr(scheduler, "vllm_config", None), "cache_config", None)
            kvt = getattr(cfg, "kv_cache_size_tokens", None) or 0
            self.blocks_per_token = len(self.pool.blocks) / kvt if kvt else 0.0

    def rest_blocks(self, mgr, r, new_computed=None, local=None, total=None):
        """blocks the whole of request r still needs beyond the ones it has, by vLLM's own count for an admission
        (the KV groups differ in block size and in what they keep, so tokens alone do not say); None when the
        manager cannot be asked (said once: the estimate by tokens is used then)"""
        if self.exact is False:
            return None
        try:
            full = min(r.num_tokens, mgr.max_model_len)
            done = r.num_computed_tokens if local is None else local
            return mgr.coordinator.get_num_blocks_to_allocate(
                request_id=r.request_id, num_tokens=full,
                new_computed_blocks=mgr.empty_kv_cache_blocks.blocks if new_computed is None else new_computed,
                num_encoder_tokens=0, total_computed_tokens=done if total is None else total,
                num_local_computed_tokens=done, num_tokens_main_model=full, apply_admission_cap=True,
                prefill_end=max(r.num_prompt_tokens, r.num_tokens - 1))
        except Exception as e:  # noqa: BLE001
            self.exact = False
            _LOG(f"vLLM's block count cannot be asked ({e!r}): prompts are sized by their tokens")
            return None

    def prompt_need(self, but=None, hits=False):
        """blocks that the prompts still to be read will take (running and waiting requests, without `but`). A
        waiting request counts with its whole prompt, as the scheduler looks its cache hits up only when it
        schedules it; hits=True looks them up here (a walk over its prefix's hashes: for the moment memory comes
        back, where a conversation that returns with its prefix in GPU memory must not count as a new prompt)."""
        s = self.sched
        if s is None:
            return 0
        mgr = getattr(s, "kv_cache_manager", None)
        need = rest = 0
        for queue in (s.running, s.waiting):
            for r in queue:
                left = r.num_prompt_tokens - r.num_computed_tokens
                if left <= 0 or r is but:
                    continue
                n = None
                if mgr is not None:
                    if hits and r.num_computed_tokens == 0 and self.exact is not False:
                        try:
                            blocks, hit, _ = mgr.coordinator.find_longest_cache_hit(r.block_hashes, r.num_tokens - 1)
                            n = self.rest_blocks(mgr, r, blocks, hit, hit)
                        except Exception:  # noqa: BLE001  (no lookup: its whole prompt, as without hits)
                            n = None
                    if n is None:
                        n = self.rest_blocks(mgr, r)
                if n is None:
                    rest += left
                else:
                    need += n
        return need + int(rest * self.blocks_per_token)

    def short_now(self, mgr, request, args, kwargs):
        """(blocks this very allocation is short, blocks the request's whole sequence still needs), by the two
        checks vLLM's allocate_slots makes; None when they cannot be asked"""
        if self.exact is False:
            return None
        try:
            a = dict(zip(("num_new_tokens", "num_new_computed_tokens", "new_computed_blocks", "num_lookahead_tokens",
                          "num_external_computed_tokens"), args))
            a.update(kwargs)
            ncb = a.get("new_computed_blocks")
            lst = mgr.empty_kv_cache_blocks.blocks if ncb is None else ncb.blocks
            ext = a.get("num_external_computed_tokens") or 0
            hit = a.get("num_new_computed_tokens") or 0
            if ncb is not None and getattr(mgr, "retained_hit_group_ids", None):
                groups = list(lst)
                for g in mgr.retained_hit_group_ids:
                    groups[g] = groups[g][:-(-(hit + ext) // mgr.coordinator.single_type_managers[g].block_size)]
                lst = tuple(groups)
            local = request.num_computed_tokens + hit
            total = min(local + ext, mgr.max_model_len)
            from vllm.v1.request import RequestStatus
            wm = mgr.watermark_blocks if (a.get("has_scheduled_reqs", True) and request.status in (
                RequestStatus.WAITING, RequestStatus.PREEMPTED)) else 0
            whole = self.rest_blocks(mgr, request, lst, local, total)
            if whole is None:
                return None
            main = total + a["num_new_tokens"]
            step = mgr.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id, num_tokens=min(main + (a.get("num_lookahead_tokens") or 0), mgr.max_model_len),
                new_computed_blocks=lst, num_encoder_tokens=a.get("num_encoder_tokens") or 0,
                total_computed_tokens=local + ext, num_local_computed_tokens=local, num_tokens_main_model=main,
                prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1))
            free = mgr.block_pool.get_num_free_blocks()
            short = step + wm + (a.get("reserved_blocks") or 0) - free
            if a.get("full_sequence_must_fit"):
                short = max(short, whole + wm - free)
            return short, whole
        except Exception as e:  # noqa: BLE001
            self.exact = False
            _LOG(f"vLLM's block count cannot be asked ({e!r}): take-backs are sized by tokens")
            return None

    @property
    def active(self):
        return self.pool is not None

    def lent_bytes(self):
        """bytes the hot parts may commit: what the units that are out have released, less the stand-in and the
        pager's scratch"""
        return max(0, self.bytes_out - self.stand_max - RESERVE) if self.out else 0

    # ---- blocks
    def _blocks(self, u):
        last = len(self.state) - 1
        hi = (u + 1) * self.unit if u < last else self.kv.num_committed_blocks
        return self.pool.blocks[u * self.unit:hi]

    def _total(self, u):
        """blocks of unit u that can leave the pool (all but the null block)"""
        last = len(self.state) - 1
        return (self.unit if u < last else self.kv.num_committed_blocks - last * self.unit) - (1 if u == 0 else 0)

    def _take(self, block):
        """a free block out of the pool (its cached contents, if any, are dropped)"""
        pool = self.pool
        if pool._reuse_watchers:                    # (whoever still reads a released block is told, as at a reuse)
            pool._notify_reuse((block,))
        if block.block_hash is not None:
            self.stats["dropped"] += 1
            pool._maybe_evict_cached_block(block)
        pool.free_block_queue.remove(block)
        block.ref_cnt = 1
        self.owned[block.block_id // self.unit if block.block_id // self.unit < len(self.state) else len(self.state) - 1].append(block)

    def freed(self, blocks):
        """vLLM's free_blocks has run: blocks of a draining unit that became free leave the pool"""
        n = len(self.state)
        for block in blocks:
            if block.ref_cnt == 0 and not block.is_null:
                u = min(block.block_id // self.unit, n - 1)
                if self.state[u] == DRAINING:
                    self._take(block)

    def choose(self, n):
        """the n KV units that are to leave: the ones with the fewest blocks in use first (a unit with none is out a
        forward or two after it starts to drain), the highest first among equals, never one of the KEEP lowest"""
        now, avoid = time.monotonic(), self.avoid
        for u in [u for u, t in avoid.items() if t <= now]:
            del avoid[u]
        cand = sorted((sum(1 for b in self._blocks(u) if b.ref_cnt), -u)
                      for u in range(KEEP, len(self.state)) if self.state[u] == KV and u not in avoid)
        self.todo = cand[:max(n, 0)]

    def drain(self, n=BATCH):
        """up to n of the chosen units start to drain: their free blocks leave the pool now (about a millisecond per
        unit, hence a few per forward), the others as they are freed. Returns how many units."""
        done = 0
        while self.todo and done < n:
            u = -self.todo.pop(0)[1]
            if self.state[u] != KV:
                continue
            self.state[u] = DRAINING
            self.since[u] = time.monotonic()
            self.stats["drains"] += 1
            for block in self._blocks(u):
                if block.ref_cnt == 0 and not block.is_null:
                    self._take(block)
            done += 1
        return done

    def _undrain(self, u):
        """a draining unit stays after all: its blocks go back to the pool (at the end: they are used last)"""
        blocks, self.owned[u] = self.owned[u], []
        for b in blocks:
            b.ref_cnt = 0
        self.pool.free_block_queue.append_n(blocks)
        self.state[u] = KV
        self.event.pop(u, None)
        self.since.pop(u, None)
        self.stats["undrained"] += 1
        return len(blocks)

    def poll(self, main, chunk=False):
        """before a forward: draining units whose blocks are all out get an event on the forward's stream; the units
        whose event has passed leave, together, but not beside a prompt chunk (a departure waits for the step on the
        GPU; behind a chunk that wait costs the prompt the next chunk's preparation, behind a decode step a few ms)"""
        if DRAINING not in self.state:
            return
        ready, now = [], time.monotonic()
        for u, st in enumerate(self.state):
            if st != DRAINING:
                continue
            if len(self.owned[u]) < self._total(u):
                if now - self.since.get(u, now) > STUCK_S:      # (its last blocks stay in use: back to the cache)
                    if TRACE:
                        _LOG(f"trace: unit {u} did not drain in {STUCK_S:.0f} s ({self._total(u) - len(self.owned[u])} "
                             f"blocks still in use): back to the cache at forward {self.ticks}")
                    self._undrain(u)
                    self.avoid[u] = now + 5 * STUCK_S
                    self.stats["stuck"] = self.stats.get("stuck", 0) + 1
                continue
            ev = self.event.get(u)
            if ev is None:
                ev = self.event[u] = torch.cuda.Event()
                ev.record(main)
            elif ev.query():
                ready.append(u)
        if ready and (STORM or (now - self.left_at >= LEAVE_S and not chunk)):
            self._leave(ready[:BATCH], main)

    @staticmethod
    def _commit(buf, lo, hi):
        """one driver allocation mapped at [lo, hi) of the KV cache's reservation (whole granules), with access for
        this range only (vLLM's own commit grants access over the whole mapped run around it each time, which costs
        with the run's size); recorded as vLLM records its chunks. Returns the entry."""
        drv, size = buf._driver, hi - lo
        handle = drv.create(size, buf.device_index, buf.export_handle_types)
        try:
            drv.map(buf.base_ptr + lo, size, handle)
            drv.set_access(buf.base_ptr + lo, size, buf.device_index)
        except Exception:
            drv.release(handle)
            raise
        entry = (handle, lo, size)
        buf._handles.append(entry)
        buf._mapped_granules.update(range(lo // buf.granularity, hi // buf.granularity))
        return entry

    def _drop(self, entries):
        drv, buf = self.buf._driver, self.buf
        for entry in entries:
            handle, offset, size = entry
            drv.unmap(buf.base_ptr + offset, size)
            drv.release(handle)
            buf._handles.remove(entry)
            g0 = offset // buf.granularity
            buf._mapped_granules.difference_update(range(g0, g0 + size // buf.granularity))
            self.bytes_out += size
        del entries[:]

    @staticmethod
    def _zero_handle(buf, size):
        """a stand-in for ranges of `size` bytes: one driver allocation, zeroed. Returns its handle"""
        drv = buf._driver
        handle = drv.create(size, buf.device_index, 0)
        tmp = drv.reserve(size)
        try:
            drv.map(tmp, size, handle)
            try:
                drv.set_access(tmp, size, buf.device_index)
                if torch.cuda.is_available():
                    from vllm.utils.extensible_tensor import uint8_tensor_from_ptr
                    uint8_tensor_from_ptr(tmp, size, buf.device_index).zero_()
                    torch.cuda.synchronize()
            finally:
                drv.unmap(tmp, size)
        except Exception:
            drv.release(handle)
            raise
        finally:
            drv.free_reserved(tmp, size)
        return handle

    def _stand_ready(self, units):
        """the stand-ins these units' ranges need exist (made now if not: before any range is given up)"""
        for u in units:
            for a, b in self.ranges[u]:
                if b - a not in self.stand:
                    self.stand[b - a] = [self._zero_handle(self.buf, b - a), 0]

    def _stand_sweep(self):
        """stand-ins that cover no range any more go back"""
        for size in [k for k, ent in self.stand.items() if ent[1] == 0]:
            self.buf._driver.release(self.stand.pop(size)[0])

    def _stand_in(self, u):
        """the zeroed stand-in of each range's size mapped over unit u's ranges, whole and read-only"""
        drv, buf = self.buf._driver, self.buf
        for a, b in self.ranges[u]:
            ent = self.stand[b - a]
            drv.map(buf.base_ptr + a, b - a, ent[0])
            _read_only(drv, buf.base_ptr + a, b - a, buf.device_index)
            ent[1] += 1
            self.stood[u].append((a, b - a))

    def _stand_out(self, u):
        drv, buf = self.buf._driver, self.buf
        for a, size in self.stood[u]:
            drv.unmap(buf.base_ptr + a, size)
            self.stand[size][1] -= 1
        self.stood[u] = []
        self._stand_sweep()

    def _leave(self, units, main):
        """these units leave: their memory is released and the stand-in takes their addresses (see the module's text),
        with the forward's stream idle while they change hands: one wait for all of them"""
        from ink2 import grow
        t0, s0 = time.perf_counter(), grow._S.get("sync_s", 0.0)
        grow._sync(main)
        try:                                        # (the units' own bytes pay for the stand-ins)
            self._stand_ready(units)
        except Exception as e:  # noqa: BLE001
            self._stand_sweep()
            if not self.stats.get("stand_failed"):
                _LOG(f"no memory for a stand-in ({e!r}): the units stay with the cache for now")
            self.stats["stand_failed"] = self.stats.get("stand_failed", 0) + 1
            self.left_at = time.monotonic() + 30.0
            return
        for u in units:
            if TRACE:
                _LOG(f"trace: unit {u} out at forward {self.ticks}, t {time.monotonic():.3f}")
            self._drop(self.maps[u])
            self._stand_in(u)
            self.state[u] = OUT
            self.event.pop(u, None)
            self.since.pop(u, None)
            self.out += 1
        st = self.stats
        dt = time.perf_counter() - t0
        st["lent"] += len(units)
        st["out_n"] = st.get("out_n", 0) + 1
        st["out_ms"] = st.get("out_ms", 0.0) + dt * 1e3
        st["out_own_ms"] = st.get("out_own_ms", 0.0) + (dt - (grow._S.get("sync_s", 0.0) - s0)) * 1e3
        self.left_at = time.monotonic()
        grow.set_budget(self.lent_bytes())

    def _map(self, u, main):
        """a unit's own memory again (the stand-in leaves its addresses with the forward's stream idle), zeroed on the
        forward's stream, its blocks back in the pool; returns how many"""
        if TRACE:
            _LOG(f"trace: unit {u} back at forward {self.ticks}, t {time.monotonic():.3f}")
        from ink2 import grow
        grow._sync(main)
        self._stand_out(u)                          # (a stand-in that covers nothing any more goes back with it)
        for a, b in self.ranges[u]:
            self.maps[u].append(self._commit(self.buf, a, b))
            self.bytes_out -= b - a
        self.state[u] = DRAINING                    # (mapped; its blocks are still owned here)
        with torch.cuda.stream(main):
            for a, b in self.ranges[u]:
                self.full[a:b].zero_()
        self.out -= 1
        self.stats["back"] += 1
        self.stats["undrained"] -= 1
        return self._undrain(u)

    # ---- the KV cache asks
    def take_back(self, blocks, main):
        """the pool needs `blocks` blocks now: units that were about to leave stay (the ones that give the most
        first: nothing waits for those), then units that are out come back (lowest first), after the hot parts have
        let go of the memory they need. Returns the blocks returned to the pool."""
        from ink2 import grow
        t0 = time.perf_counter()
        got = 0
        if DRAINING in self.state:
            for u in sorted((u for u, st in enumerate(self.state) if st == DRAINING), key=lambda u: -len(self.owned[u])):
                if got >= blocks:
                    break
                got += self._undrain(u)
        if got < blocks and self.out:
            back = [u for u, st in enumerate(self.state) if st == OUT][:-(-(blocks - got) // self.unit)]
            need = sum(b - a for u in back for a, b in self.ranges[u])
            left = self.bytes_out - need - self.stand_max - RESERVE if len(back) < self.out else 0
            t1, s1 = time.perf_counter(), grow._S.get("sync_s", 0.0)
            if back and grow.shrink_to(max(0, left), main):
                t2 = time.perf_counter()
                for u in back:
                    got += self._map(u, main)
                st = self.stats             # (own work: the hot parts' side without its wait for the GPU; the units' side)
                st["shrink_ms"] = st.get("shrink_ms", 0.0) + (t2 - t1 - (grow._S.get("sync_s", 0.0) - s1)) * 1e3
                st["map_ms"] = st.get("map_ms", 0.0) + (time.perf_counter() - t2) * 1e3
                st["map_n"] = st.get("map_n", 0) + len(back)
        if not got and self.holds:                  # the last resort: conversations that might return lose their hold
            got = self.expire(None, max(blocks, self.unit))
        self.rich_since = None
        del self.todo[:]
        if got:
            ms = (time.perf_counter() - t0) * 1e3
            st = self.stats
            st["take_back"] += 1
            st["take_back_ms"] += ms
            st["worst_ms"] = max(st["worst_ms"], ms)
        return got

    def admit(self, mgr, request, args, kwargs):
        """a request is about to get its first blocks: if its whole prompt (and the other prompts still to be read)
        will not fit in the free blocks, the memory comes back now, in front of its first chunk. A take-back in the
        middle of a prompt waits for the chunk on the GPU and leaves the next chunk's preparation without a step to
        hide behind (12-04, arm g-prof-pool-gb: a new 64K prompt read 128 ms longer for one such wait; here the GPU
        is idle or inside a decode step)."""
        from ink2 import grow
        main = grow.main_stream()
        if main is None:
            return
        exact = self.short_now(mgr, request, args, kwargs)
        if exact is None:
            return
        free = mgr.block_pool.get_num_free_blocks()
        if exact[1] + 1 <= free:                    # it fits (the prompts behind it ask when their turn comes)
            return
        others = self.prompt_need(request, hits=True)   # a wait for the GPU is due: it serves every prompt in the queue
        need = exact[1] + others + 1 - free
        t0, s0 = time.perf_counter(), grow._S.get("sync_s", 0.0)
        n = self.take_back(need, main)
        if n:
            ms = (time.perf_counter() - t0) * 1e3
            self.stats["admit"] = self.stats.get("admit", 0) + 1
            self.waited_for(ms, ms - (grow._S.get("sync_s", 0.0) - s0) * 1e3, n, 1, True)
        if TRACE:
            _LOG(f"trace: a request of {request.num_prompt_tokens} prompt tokens comes in at forward {self.ticks}: it needs "
                 f"{exact[1]} blocks, the other prompts {others}, {free} were free: {n} blocks back, {self.out} units out")

    # ---- finished requests keep their blocks for a while
    def hold(self, manager, request):
        try:
            blocks = [b for group in manager.coordinator.get_blocks(request.request_id) for b in group]
        except Exception as e:  # noqa: BLE001
            if not self.stats.get("hold_failed"):
                self.stats["hold_failed"] = 1
                _LOG(f"blocks of a finished request not found ({e!r}): no hold for such requests")
            return
        self.hold_blocks(blocks, request)

    def hold_blocks(self, blocks, request=None):
        """a finished request's cached blocks stay pinned for HOLD_S seconds"""
        n = len(blocks)
        blocks = [b for b in blocks if not b.is_null and b.block_hash is not None and b.ref_cnt > 0]
        if TRACE and request is not None and self.stats.get("ended", 0) < 400:    # (what a conversation holds at rest)
            self.stats["ended"] = self.stats.get("ended", 0) + 1
            _LOG(f"trace: a request of {getattr(request, 'num_tokens', 0)} tokens ended with {n} block entries, "
                 f"{len(blocks)} of them cached and held")
        if not blocks:
            return
        self.pool.touch(blocks)
        self.holds.append((time.monotonic() + HOLD_S, blocks))
        self.held += len(blocks)
        if self.held > len(self.pool.blocks) // 2:  # (never more than half the cache pinned this way)
            self.expire(None, self.held - len(self.pool.blocks) // 2)

    def expire(self, now, blocks=0):
        """let go of the holds that are due (now), or of the oldest ones until `blocks` blocks are free of theirs;
        returns the blocks let go"""
        n = 0
        while self.holds and ((now is not None and self.holds[0][0] <= now) or (now is None and n < blocks)):
            _, bs = self.holds.popleft()
            self.held -= len(bs)
            n += len(bs)
            self.pool.free_blocks(reversed(bs))
        return n

    # ---- the policy's slow side: lend
    def plan(self, main, tokens=0):
        """before a forward of `tokens` tokens (the runner's hook, after the pager's tick): units that can leave"""
        if not self.active:
            return
        self.ticks += 1
        from ink2 import grow
        chunk = grow.HOLD > 0 and max(tokens, self.prev_tokens) >= grow.HOLD    # (this forward or the one on the GPU)
        self.prev_tokens = tokens
        if self.ticks % 4096 == 0 or self.ticks == 256:
            _LOG(f"forward {self.ticks}: {self.report()}")
        if STORM and self.ticks % STORM == 0:
            import numpy as np
            if self.rng is None:
                self.rng = np.random.default_rng(2)
            self.take_back(int(self.rng.integers(1, 4)) * self.unit, main)
        now = time.monotonic()
        if self.holds and self.holds[0][0] <= now:
            self.expire(now)
        self.poll(main, chunk)
        leaving = self.state.count(DRAINING)
        n = min((MAX_OUT or (len(self.state) - KEEP)) - self.out - leaving, DRAINS - leaving)
        if n >= 1 and now >= self.quiet_until:
            n = min(n, self.spare_units())
        if n >= 1:
            from ink2 import grow
            n = min(n, grow.wants_units(self.lent_bytes() + leaving * self.unit_bytes, self.unit_bytes))
        if n < 1 or now < self.quiet_until:
            self.rich_since = None
            del self.todo[:]
        elif self.todo:                             # (chosen at the last decision: a few start per forward)
            del self.todo[n:]
            self.drain()
        elif self.rich_since is None:
            self.rich_since, self.rich_n = now, n
        else:
            self.rich_n = min(self.rich_n, n)       # (only what was to spare the whole time)
            if now - self.rich_since >= (0.0 if STORM else AFTER):
                self.choose(self.rich_n)
                self.drain()
                self.rich_since = None

    def spare_units(self):
        """whole units of free blocks beyond the SPARE ones and beyond what the cache is known to need: the blocks
        still in use in units that are leaving (when they are freed they go with their unit, and what follows those
        requests takes blocks from the units that stay) and the prompts still to be read"""
        free = self.pool.get_num_free_blocks()
        floor = (SPARE + 1) * self.unit
        if free < floor:
            return 0
        if DRAINING in self.state:
            for u, st in enumerate(self.state):
                if st == DRAINING:
                    free -= self._total(u) - len(self.owned[u])
            if free < floor:
                return 0
        return (free - self.prompt_need()) // self.unit - SPARE

    def waited_for(self, ms, own_ms, blocks, rounds, ok):
        """an allocation took memory back: how long it waited for it in all, and the part that was not the GPU
        finishing the work it had been given (driver calls, bookkeeping: what a take-back adds to the next step)"""
        w = self.waits
        w.append((ms, own_ms))
        if len(w) > 4096:
            del w[:len(w) - 4096]
        if ms >= SLOW_MS or not ok:
            _LOG(f"an allocation waited {ms:.1f} ms for memory, {own_ms:.1f} ms of it its own work ({rounds} rounds, "
                 f"{blocks} blocks back, {'got it' if ok else 'still short'}); {self.out} units out")

    def latency(self):
        if not self.waits:
            return "no allocation waited for memory"
        out = []
        for i, what in ((0, "in all"), (1, "the take-back's own work")):
            w = sorted(x[i] for x in self.waits)
            q = lambda f: w[min(len(w) - 1, int(f * len(w)))]
            out.append(f"{what} p50 {q(0.5):.1f} / p99 {q(0.99):.1f} / most {w[-1]:.1f} ms")
        st = self.stats
        return f"{len(self.waits)} allocations waited for memory: " + "; ".join(out)

    def report(self):
        st = self.stats
        n = max(1, st["take_back"])
        return (f"{self.held} blocks held for returning conversations; "
                f"{self.out} of {len(self.state)} units out ({self.lent_bytes() / 2 ** 30:.1f} GiB), "
                f"{sum(1 for s in self.state if s == DRAINING)} draining; {st['lent']} left in {st.get('out_n', 0)} "
                f"departures ({st.get('out_ms', 0.0):.0f} ms in all, {st.get('out_own_ms', 0.0):.0f} ms of it not waiting "
                f"for the GPU), {st['back']} came back, {st['undrained']} stayed after all ({st.get('stuck', 0)} of them did not "
                f"drain in time); {st['dropped']} cached blocks "
                f"dropped with them; {st['take_back']} take-backs, {st['take_back_ms'] / n:.1f} ms on average, worst "
                f"{st['worst_ms']:.1f} ms ({st.get('map_n', 0)} units mapped again in {st.get('map_ms', 0.0):.0f} ms, the hot "
                f"parts' releases before them {st.get('shrink_ms', 0.0):.0f} ms; {st.get('admit', 0)} of the take-backs in "
                f"front of a prompt's first chunk); {self.latency()}")


_RO = {"ok": None}


def _read_only(drv, ptr, size, device_index):
    """read-only access to a mapped range (CU_MEM_ACCESS_FLAGS_PROT_READ through the driver's own binding); the
    driver's read-write access if that is refused (said once)"""
    if _RO["ok"] is not False:
        try:
            import ctypes
            from vllm.utils import vmm_driver as vd
            desc = vd._MemAccessDesc()
            desc.location.type = vd._MEM_LOCATION_TYPE_DEVICE
            desc.location.id = device_index
            desc.flags = 1
            drv._check(drv._fns["set_access"](ptr, size, ctypes.byref(desc), 1))
            _RO["ok"] = True
            return
        except Exception as e:  # noqa: BLE001
            if _RO["ok"] is None:
                _LOG(f"read-only access refused ({e!r}): the stand-in is mapped read-write")
            _RO["ok"] = False
    drv.set_access(ptr, size, device_index)


POOL = Pool() if ENABLE else None


def patch_extend(module):
    """vllm.v1.worker.extensible_kv_cache: after the KV cache is extended to its final size, map it in units"""
    if POOL is None:
        return
    extend = module.extend_kv_cache

    def extend_kv_cache(runner, kv_cache_config, num_blocks):
        out = extend(runner, kv_cache_config, num_blocks)
        POOL.adopt(runner)
        return out
    module.extend_kv_cache = extend_kv_cache


def patch_block_pool(module):
    """vllm.v1.core.block_pool: blocks of a draining unit leave the pool when they are freed; lent blocks do not count
    as used in the usage vLLM reports"""
    if POOL is None:
        return
    cls = module.BlockPool
    free_blocks, usage = cls.free_blocks, cls.get_usage

    def free_blocks_(self, ordered_blocks, evict_first=False):
        if self is not POOL.pool or DRAINING not in POOL.state:
            return free_blocks(self, ordered_blocks, evict_first)
        blocks = list(ordered_blocks)
        free_blocks(self, blocks, evict_first)
        POOL.freed(blocks)

    def get_usage(self):
        if self is not POOL.pool:
            return usage(self)
        total = self.num_gpu_blocks - 1
        held = sum(len(o) for o in POOL.owned)
        return 1.0 - (self.get_num_free_blocks() + held) / total if total else 0
    cls.free_blocks, cls.get_usage = free_blocks_, get_usage


def patch_kv_manager(module):
    """vllm.v1.core.kv_cache_manager: an allocation that fails for lack of blocks while units are out takes them back
    and is tried again, in the same call"""
    if POOL is None:
        return
    cls = module.KVCacheManager
    allocate, free = cls.allocate_slots, cls.free

    def free_(self, request):
        # only a request that has ended is held: the scheduler frees a preempted request's blocks through here too
        # (while its status still says running), and those must go back to the pool at once
        if HOLD_S > 0 and POOL.active and self.block_pool is POOL.pool and request.is_finished():
            POOL.hold(self, request)
        return free(self, request)
    cls.free = free_

    # with a KV connector and async scheduling a finished request's blocks are usually freed a step later (the step
    # that still had it in flight must finish first): they leave the manager here, and are held the same way
    if hasattr(cls, "pop_blocks_for_free"):
        pop = cls.pop_blocks_for_free

        def pop_blocks_for_free(self, request):
            blocks = pop(self, request)
            if HOLD_S > 0 and POOL.active and self.block_pool is POOL.pool and request.is_finished():
                POOL.hold_blocks(blocks, request)
            return blocks
        cls.pop_blocks_for_free = pop_blocks_for_free

    def allocate_slots(self, request, *args, **kwargs):
        if (POOL.active and POOL.exact is not False and (POOL.out or DRAINING in POOL.state)
                and request.num_computed_tokens == 0 and request.num_prompt_tokens > 0):
            try:                                    # (a request's first blocks: see admit())
                POOL.admit(self, request, args, kwargs)
            except Exception as e:  # noqa: BLE001
                POOL.exact = False
                _LOG(f"take-back at admission failed ({e!r}): memory comes back when an allocation fails, as before")
        out = allocate(self, request, *args, **kwargs)
        if out is not None or not POOL.active:
            return out
        from ink2 import grow
        main = grow.main_stream()
        need, rounds, got, t0 = POOL.unit, 0, 0, time.perf_counter()
        s0 = grow._S.get("sync_s", 0.0)
        # how much comes back at once (each round waits for the step on the GPU): what this allocation is short by
        # vLLM's own count; for a prompt that is being read what the rest of it needs (its tokens not yet computed,
        # less the ones a prefix hit brings now), and with it what the other prompts still to be read need (a burst
        # of prompts then waits for the GPU once, not once per prompt)
        hit = kwargs.get("num_new_computed_tokens", args[1] if len(args) > 1 else 0) or 0
        rest = max(0, request.num_prompt_tokens - request.num_computed_tokens - hit)
        free = self.block_pool.get_num_free_blocks()
        exact = POOL.short_now(self, request, args, kwargs)
        if exact is not None:
            need = max(1, exact[0])
            if rest:
                need = max(need, exact[1] + POOL.prompt_need(request) + 1 - free)
        elif rest and POOL.blocks_per_token:
            bpt = POOL.blocks_per_token
            need = max(need, int(rest * bpt) + 1 - free, POOL.prompt_need() - int(hit * bpt) + 1 - free)
        # (held blocks yield too, after the units: also when no unit is out)
        while out is None and main is not None and (POOL.out or DRAINING in POOL.state or POOL.holds):
            n = POOL.take_back(need, main)
            if not n:
                break
            rounds, got = rounds + 1, got + n
            out = allocate(self, request, *args, **kwargs)
            need *= 2
        if rounds:
            ms = (time.perf_counter() - t0) * 1e3
            POOL.waited_for(ms, ms - (grow._S.get("sync_s", 0.0) - s0) * 1e3, got, rounds, out is not None)
        if out is None:                             # (it waits for blocks that requests hold: nothing leaves meanwhile)
            POOL.stats["waited"] += 1
            now = time.monotonic()
            POOL.quiet_until = now + 5.0
            if TRACE and now - POOL.said_at >= 1.0:
                POOL.said_at = now
                _LOG(f"trace: an allocation for {getattr(request, 'request_id', '?')} still fails at forward {POOL.ticks}: "
                     f"{self.block_pool.get_num_free_blocks()} free blocks, {POOL.out} units out, "
                     f"{POOL.state.count(DRAINING)} draining, {POOL.held} blocks held, {rounds} rounds, {got} blocks back")
        return out
    cls.allocate_slots = allocate_slots


def patch_scheduler(module):
    if POOL is None:
        return
    cls = module.Scheduler
    schedule = cls.schedule

    def schedule_(self, *args, **kwargs):
        POOL.bind(self)
        return schedule(self, *args, **kwargs)
    cls.schedule = schedule_
