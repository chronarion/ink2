"""INK2_CONVSTATE=1: the short-convolution state keeps pages only where something can read them again.

The image keeps each layer's conv state (K, V, attention output, MLP output: the *inputs* of the kernel-4 convolutions)
in a sliding-window KV group (InklingConvState, sliding_window = block = kernel size 4, widened to 8 tokens by the page
unifier): one 32 KB slot per token and layer, one page (8 tokens, 256 KiB) per layer for every 8 tokens a step carries.
The scheduler therefore reserves, per request, (window - 1 + tokens in flight) / 8 + 1 pages in each of the 6 conv groups:
13.5 GiB at max_num_batched_tokens 4,096 (two batches in flight), 27 GiB at 8,192, 54 GiB at 16,384.

A later forward reads conv state in exactly one place: the first kernel - 1 = 3 rows of each request take their taps
from the 3 positions before the request's first row of that forward (ops/sconv.py, `cached = in_win & (row <
qstart)`); every other tap comes from the forward's own inputs. The prefix cache needs one more thing: the block that
ends on a boundary a later request can resume at (reachable_block_mask: with the default
prefix_cache_retention_interval = 0 that is the replay boundary of the prompt and a shared-prefix junction).

So this hook keeps the block table position-indexed, as the image has it, and gives real pages only to
  - the blocks that reach into the last `tail_tokens` of a step's range (and its speculative lookahead slots): the taps
    of the next step, wherever speculative rejections make it start;
  - the blocks the manager's own reachable_block_mask would hash for the prefix cache (same function, same arguments
    as cache_blocks, so the set of hashed blocks is the image's);
every other new entry is a placeholder. Prefix-cache lookups, hits, frees, slot mapping, block tables and the worker
are the image's code; decode-sized steps allocate exactly what they did before (every block of a short step is in its
tail). Per request the conv groups then hold at most a few pages per step in flight
(ConvStateSpec.max_admission_blocks_per_request, used both for the pool size at boot and for admission).

Every conv kernel of the image stores the current inputs of each row with a slot >= 0 (the Triton `_conv` of
ops/sconv.py, and the compiled `inkling2_conv_mix` that INK2_CONVMIX=1 uses for the attention- and MLP-output
streams: same predicate, and `slot < 0` also switches the row's taps off, so slots cannot be remapped to -1). A
token on a placeholder entry therefore still writes its state somewhere, and that must not be the null block: every
sliding-window attention layer loads block 0 (masked) in the KV tile where its window starts, the image keeps it
all-zero, and a masked NaN there propagates (BlockTables.gather_block_tables).

INK2_CONVSTATE_SINK=1 (default): the placeholder is a page of the pool that nothing reads (a "sink": taken once
    per pool, flagged like the null block so that it is never freed, hashed or zeroed, but with its own block id).
    The kernels are the image's, unchanged; rows on a placeholder store into a sink. The null block stays as the
    image has it. INK2_CONVSTATE_SINKS (8) such pages per pool: entry i of a request's table takes page i mod 8.
    With one page for all of them, a 16,384-token prompt chunk stores 16,384 x 4,608 values per conv into 256 KiB
    from every processor at once, and that store is half of the conv's time (hidden-stream conv 0.30 ms per launch
    against 0.16 with the stores masked); spread over 4 pages or more it costs what masked stores cost (0.16-0.17).
    Costs that many blocks of the pool.
INK2_CONVSTATE_SINK=0: the placeholder is the null block and `_conv` is rebuilt with the store mask `slot >= N`
    (no store into block 0, slots [0, N)). Only for the Triton kernels: with INK2_CONVMIX=1 the conv state is
    allocated as the image does. INK2_CONVSTATE_STORE=null keeps the image's `_conv` here (stores land in the null
    block; debugging only).
In both modes the convolution outputs do not depend on the store, so they are bit-identical.

INK2_CONVSTATE_TAIL (default 16): tokens below a step's end that keep pages. Needed: kernel - 1 = 3, plus the drafts
a step in flight can still lose (7 with DSpark), i.e. 10; the spec never goes below that, the rest is margin.
INK2_CONVSTATE_CHECK=raise (default) | log | 0: the scheduler-side check that the positions the next forward of a request
can take taps from sit on real pages (two list lookups per request and step, in one of the conv groups: they all
make the same decisions). `raise` stops the engine on a violation (first deployments, tests); `log` reports it once
per request and carries on.
"""
import inspect
import linecache
import os
import sys
import textwrap
import weakref
from dataclasses import dataclass

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec, replace_as
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

ENABLE = os.environ.get("INK2_CONVSTATE", "0") == "1"
_TAIL = int(os.environ.get("INK2_CONVSTATE_TAIL", "16"))
_SINK = os.environ.get("INK2_CONVSTATE_SINK", "1") == "1"
_NSINK = max(1, int(os.environ.get("INK2_CONVSTATE_SINKS", "8")))
_STORE = os.environ.get("INK2_CONVSTATE_STORE", "skip")
_CHECK = os.environ.get("INK2_CONVSTATE_CHECK", "raise")
_CHECK = "" if _CHECK in ("0", "") else _CHECK
_LOG = lambda m: sys.stderr.write(f"INK2_CONVSTATE {m}\n")
_LOGGED = set()


def _log_once(message: str) -> None:
    """the spec is asked for once per decoder layer"""
    if message not in _LOGGED:
        _LOGGED.add(message)
        _LOG(message)


# the request KVCacheManager.allocate_slots is working on (the managers only get its id); one scheduler thread
_CURRENT = [None]
# block pool -> the conv group that runs the tap check (all conv groups of a model make the same decisions)
_CHECKERS = weakref.WeakKeyDictionary()
# block pool -> its sink pages (INK2_CONVSTATE_SINK=1)
_SINKS = weakref.WeakKeyDictionary()


def _sinks_for(pool):
    """the pool's sink pages: where rows on a placeholder entry store their conv state. Nothing reads them (taps go
    through real pages only, see _check_taps; they are never hashed, so no prefix-cache hit returns one; no attention
    group ever holds one). `is_null` makes the pool and the managers treat them as they treat the null block (not
    freed, not hashed, not zeroed, ref count not kept); unlike the null block they have ids of their own, so the
    stores do not land in block 0. Several, so that a prompt chunk's rows do not all store into one page."""
    sinks = _SINKS.get(pool)
    if sinks is None:
        sinks = list(pool.get_new_blocks(_NSINK))
        for sink in sinks:
            sink.is_null = True
        _SINKS[pool] = sinks
        _wrap_reset(type(pool))
    return sinks


def _wrap_reset(pool_cls) -> None:
    """BlockPool.reset_prefix_cache only runs when nothing but the null block is in use: hand the sinks back for the
    call and take the same blocks again afterwards"""
    orig = pool_cls.reset_prefix_cache
    if getattr(orig, "_ink2_convstate", False):
        return

    def reset_prefix_cache(self):
        sinks = _SINKS.get(self)
        if not sinks:
            return orig(self)
        for sink in sinks:
            sink.is_null = False
        self.free_blocks(sinks)
        try:
            return orig(self)
        finally:
            self.touch(sinks)
            for sink in sinks:
                sink.is_null = True
    reset_prefix_cache._ink2_convstate = True
    pool_cls.reset_prefix_cache = reset_prefix_cache


@dataclass(frozen=True, kw_only=True)
class ConvStateSpec(SlidingWindowSpec):
    """The image's conv-state spec plus what the reservation depends on (all fixed at boot)."""

    # False: allocate as the image does (every token a slot)
    sparse: bool = True
    # tokens below a step's end that keep real pages
    tail_tokens: int = 16
    # slots a step reserves past its own tokens (VllmConfig.num_lookahead_tokens)
    step_lookahead: int = 0
    # steps of one request that can be in flight together (VllmConfig.max_concurrent_batches)
    concurrent_steps: int = 1
    # CacheConfig.prefix_cache_retention_interval (None: dense, 0: semantic boundaries only, > 0: periodic tails)
    retention_interval: int | None = 0
    # whether hits drop a trailing block (EAGLE / MTP drafters; DSpark does not)
    eagle_drop: bool = False
    # most tokens of a step in flight that verification can still reject (num_speculative_tokens)
    max_rollback: int = 0

    @property
    def tail(self) -> int:
        """tokens below a step's (optimistic) end that keep pages: the taps of the next forward, which starts up to
        `max_rollback` tokens lower when drafts are rejected"""
        return max(self.tail_tokens, self.num_retained_tokens + self.max_rollback)

    @property
    def hit_blocks(self) -> int:
        """contiguous blocks a prefix-cache hit needs at a boundary (SlidingWindowManager._contiguous_blocks_for_hit)"""
        return cdiv(self.sliding_window - 1, self.block_size) + int(self.eagle_drop)

    @property
    def step_blocks(self) -> int:
        """most pages one allocation takes for its tail: the blocks reaching into [end - tail, end + lookahead)"""
        return cdiv(self.tail + self.step_lookahead, self.block_size) + 1

    @property
    def boundary_blocks(self) -> int:
        """most pages one request keeps for prefix-cache boundaries with retention 0: the replay boundary (two
        positions with a trailing-block drop) and the shared-prefix junction (two with a drop)"""
        return self.hit_blocks * (4 if self.eagle_drop else 2)

    def max_admission_blocks_per_request(self, max_in_flight_tokens: int, max_model_len: int) -> int:
        dense = super().max_admission_blocks_per_request(max_in_flight_tokens, max_model_len)
        if not self.sparse or self.retention_interval is None:
            return dense
        # held at an allocation: what is left of the last processed step's tail, the steps in flight, the new step
        # (each its tail and its boundary blocks), a prefix-cache hit block, and one block of slack
        held = (self.concurrent_steps + 1) * self.step_blocks + self.boundary_blocks + 2
        if self.retention_interval:
            # periodic tails inside the range in flight
            span = min(max_in_flight_tokens, max_model_len) + self.tail
            held += (cdiv(span, self.retention_interval) + 1) * self.hit_blocks
        return min(dense, held)


class ConvStateManager(SlidingWindowManager):
    """SlidingWindowManager whose new block-table entries are placeholders (a sink page, or the null block with
    INK2_CONVSTATE_SINK=0) unless a later step or a prefix-cache hit can read the block. Lookup, hashing, hit
    handling and (apart from the scan below) freeing are the base class's."""

    def __init__(self, kv_cache_spec: ConvStateSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self._sparse = kv_cache_spec.sparse and kv_cache_spec.retention_interval is not None
        self._tail = kv_cache_spec.tail
        self._retention = kv_cache_spec.retention_interval
        self._retained = kv_cache_spec.num_retained_tokens
        self._max_rollback = kv_cache_spec.max_rollback
        # first block index remove_skipped_blocks has not scanned yet, per request
        self._retired: dict[str, int] = {}
        # (request id, first position) of the step being allocated: get_num_blocks_to_allocate -> allocate_new_blocks
        self._pending: tuple[str, int] | None = None
        self.stats = {"real": 0, "null": 0, "dense_fallback": 0, "max_held": 0, "missing": 0}
        self._reported: set[str] = set()
        self._checks = bool(_CHECK) and (
            _CHECKERS.setdefault(self.block_pool, self.kv_cache_group_id) == self.kv_cache_group_id)
        self._sinks = None
        if self._sparse and _SINK:
            # the placeholders this manager writes: new entries take the sinks in turn (allocate_new_blocks); skipped
            # prefixes and retired pages, which no row stores to, the first one; `is_null` holds for all of them
            self._sinks = _sinks_for(self.block_pool)
            self._null_block = self._sinks[0]
        if self._sparse and self.scheduler_block_size % self.block_size:
            # reachable_block_mask would call every block reachable: the dense reservation is the right one then
            raise ValueError(f"ink2.convstate: scheduler block {self.scheduler_block_size} is not a multiple of the "
                             f"conv-state block {self.block_size}; run with INK2_CONVSTATE=0")

    # ---- which new entries get pages -------------------------------------------------------------------------------
    def _boundaries(self, request) -> list[int]:
        """token positions whose tail cache_blocks keeps (the list SingleTypeKVCacheManager.cache_blocks builds)"""
        out = list(replay_boundaries(request.num_prompt_tokens, self.scheduler_block_size, use_eagle=False))
        if self.kv_cache_spec.eagle_drop:
            out += replay_boundaries(request.num_prompt_tokens, self.scheduler_block_size, use_eagle=True)
        if request.shared_prefix_boundary:
            out.append(request.shared_prefix_boundary)
            if self.use_eagle:
                out.append(request.shared_prefix_boundary - self.block_size)
        return out

    def _real_flags(self, request_id: str, prev_len: int, new_len: int, num_tokens_main_model: int) -> list[bool]:
        """for the new block indices [prev_len, new_len): True where the entry gets a page"""
        n = new_len - prev_len
        if n <= 0:
            return []
        request = _CURRENT[0]
        if request is None or request.request_id != request_id:
            self.stats["dense_fallback"] += 1         # a caller outside allocate_slots: allocate as the image does
            return [True] * n
        # the block holding token (end - tail) and everything above it
        first_tail = max(0, num_tokens_main_model - self._tail) // self.block_size
        first_tail = min(max(first_tail, prev_len), new_len)
        flags = [False] * (first_tail - prev_len) + [True] * (new_len - first_tail)
        if self.enable_caching and first_tail > prev_len:
            # below the tail: only what cache_blocks will hash (same function, same arguments)
            mask = self.reachable_block_mask(
                start_block=prev_len, end_block=first_tail, alignment_tokens=self.cache_hit_alignment_tokens,
                kv_cache_spec=self.kv_cache_spec, use_eagle=self.use_eagle, retention_interval=self._retention,
                reachable_boundaries=self._boundaries(request), dcp_world_size=self.dcp_world_size)
            if mask is None:
                return [True] * n
            for i, reachable in enumerate(mask):
                if reachable:
                    flags[i] = True
        return flags

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False,
                                   prefill_end=0) -> int:
        if not self._sparse:
            return super().get_num_blocks_to_allocate(request_id, num_tokens, new_computed_blocks,
                                                      total_computed_tokens, num_local_computed_tokens,
                                                      num_tokens_main_model, apply_admission_cap=apply_admission_cap,
                                                      prefill_end=prefill_end)
        new_len = -(num_tokens // -self.block_size)
        blocks = self.req_to_blocks.get(request_id)
        num_req_blocks = len(blocks) if blocks is not None else 0
        if request_id in self.num_cached_block:
            assert len(new_computed_blocks) == 0
            prev_len, evictable = num_req_blocks, 0
        else:
            # as the base class: the request's table starts with its skipped / prefix-cache-hit blocks
            num_skipped_blocks = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
            prev_len = max(num_skipped_blocks, len(new_computed_blocks) + num_req_blocks)
            evictable = self._get_num_evictable_blocks(
                new_computed_blocks[max(0, num_skipped_blocks - num_req_blocks):])
        if apply_admission_cap:
            # the whole sequence: never more than the per-request bound (the pool sizer's number)
            assert self.max_admission_blocks_per_request is not None
            return min(max(new_len - prev_len, 0), self.max_admission_blocks_per_request) + evictable
        if self._checks:
            self._pending = (request_id, total_computed_tokens)
        if new_len <= prev_len:
            return evictable
        return sum(self._real_flags(request_id, prev_len, new_len, num_tokens_main_model)) + evictable

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        if not self._sparse:
            return super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)
        req_blocks = self.req_to_blocks[request_id]
        prev_len, new_len = len(req_blocks), -(num_tokens // -self.block_size)
        if new_len <= prev_len:
            if self._checks:
                self._check_taps(request_id, req_blocks)
            return []
        assert request_id not in self._partial_hit_reqs       # hits end on conv-state blocks: no copy-on-write
        flags = self._real_flags(request_id, prev_len, new_len, num_tokens_main_model)
        num_real = sum(flags)
        pages = iter(self.block_pool.get_new_blocks(num_real)) if num_real else iter(())
        null, sinks = self._null_block, self._sinks
        if sinks:               # entry i of the table on sink page i mod their number
            new_blocks = [next(pages) if real else sinks[(prev_len + i) % len(sinks)] for i, real in enumerate(flags)]
        else:
            new_blocks = [next(pages) if real else null for real in flags]
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids:
            self.new_block_ids.extend(b.block_id for b in new_blocks if not b.is_null)
        self.stats["real"] += num_real
        self.stats["null"] += len(flags) - num_real
        if self._checks:
            self._check_taps(request_id, req_blocks)
            held = sum(not b.is_null for b in req_blocks[self._retired.get(request_id, 0):])
            if held > self.stats["max_held"]:
                self.stats["max_held"] = held
                cap = self.max_admission_blocks_per_request
                if cap is not None and held > cap:
                    _LOG(f"request {request_id} holds {held} conv-state pages in group {self.kv_cache_group_id}, "
                         f"above the reserved {cap}")
        return new_blocks

    def _check_taps(self, request_id, req_blocks) -> None:
        """the positions the forward of this step can take taps from sit on pages: the `window - 1` positions before
        its first row, which is the scheduler's (optimistic) first position or up to `max_rollback` tokens lower if
        drafts of the step in flight are rejected"""
        pending, self._pending = self._pending, None
        request = _CURRENT[0]
        if pending is None or pending[0] != request_id or request is None or request.request_id != request_id:
            return
        start = pending[1]
        bs = self.block_size
        lo = start - min(self._max_rollback, request.num_in_flight_tokens) - self._retained
        for index in range(max(lo, 0) // bs, min(-(start // -bs), len(req_blocks))):
            if req_blocks[index].is_null:
                message = (f"request {request_id}: no conv-state page for positions [{index * bs}, {(index + 1) * bs}) "
                           f"below the step starting at {start} ({request.num_in_flight_tokens} tokens in flight)")
                self.stats["missing"] += 1
                if _CHECK == "raise":
                    raise AssertionError("ink2.convstate: " + message)
                if request_id not in self._reported:
                    self._reported.add(request_id)
                    _LOG("ERROR " + message)
                break

    # ---- freeing: the base scan stops at the first null entry; these tables have nulls between pages --------------
    def _remove_blocks_in_range(self, request_id: str, first_block: int, last_block: int) -> None:
        if not self._sparse:
            return super()._remove_blocks_in_range(request_id, first_block, last_block)
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return
        first_block = max(first_block, self._retired.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        null = self._null_block
        freed = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i].is_null:
                continue
            freed.append(blocks[i])
            blocks[i] = null
        if freed:
            self.block_pool.free_blocks(freed)
        self._retired[request_id] = last_block

    def pop_blocks_for_free(self, request_id: str):
        self._retired.pop(request_id, None)
        self._reported.discard(request_id)
        return super().pop_blocks_for_free(request_id)


def _register() -> None:
    """ConvStateSpec -> ConvStateManager, after the image's own registrations (the registry fills itself only while
    it is empty)."""
    KVCacheSpecRegistry._ensure_registered()
    KVCacheSpecRegistry.register(ConvStateSpec, ConvStateManager, uniform_type_base_spec=SlidingWindowSpec)


_register()          # also when a spec is unpickled in a process that never ran install()

_STORE_OLD = "tl.store(dst, cur, mask=tc_mask & valid[:, None])"
_STORE_NEW = "tl.store(dst, cur, mask=tc_mask & (slot >= N)[:, None])  # ink2.convstate: no state in the null block"


def _patch_conv_store(sconv) -> bool:
    """sconv._conv recompiled from its own source with the store masked off for null-block slots"""
    from vllm.triton_utils import triton
    orig = sconv._conv
    if getattr(orig, "_ink2_convstate", False):
        return True
    lines = textwrap.dedent(inspect.getsource(getattr(orig, "fn", orig))).splitlines(keepends=True)
    lines = lines[next(i for i, line in enumerate(lines) if line.lstrip().startswith("def ")):]
    src = "".join(lines)
    if src.count(_STORE_OLD) != 1:
        _LOG("the image's _conv does not have the expected state store: kernel left as it is")
        return False
    src = src.replace(_STORE_OLD, _STORE_NEW)
    fname = f"<ink2-convstate {sconv.__name__}._conv>"
    linecache.cache[fname] = (len(src), None, src.splitlines(keepends=True), fname)   # triton reads the source back
    ns = sconv.__dict__                                # the module itself: _conv calls its siblings by name
    saved = ns["_conv"]
    exec(compile(src, fname, "exec"), ns)
    new = triton.jit(ns["_conv"])
    new._ink2_convstate = True
    ns["_conv"] = new
    del saved
    return True


def _kernels_use_patched_conv() -> bool:
    """every kernel that inlines _conv resolves the patched one (ink2/pdl.py rebuilds _sconv_kernel in a copy of the
    module namespace: point that copy at the patched _conv too; kernels compile on first use, later than this)"""
    from vllm.models.inkling2.ops import sconv
    conv = sconv._conv
    if not getattr(conv, "_ink2_convstate", False):
        return False
    for name in ("_sconv_kernel", "_kv_conv_tile"):
        kernel = getattr(sconv, name)
        g = getattr(kernel, "fn", kernel).__globals__
        if g.get("_conv") is not conv:
            if getattr(kernel, "hash", None) is not None:      # already compiled against the old _conv
                return False
            g["_conv"] = conv
    return True


def _conv_spec(base: SlidingWindowSpec, vllm_config) -> SlidingWindowSpec:
    cache_config = vllm_config.cache_config
    spec_config = vllm_config.speculative_config
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        # with more ranks the image's fused all-reduce / reduce-scatter convs write the state (not looked at here)
        _log_once("more than one tensor-parallel rank: conv state allocated as the image does")
        return base
    if not _SINK:
        if os.environ.get("INK2_CONVMIX", "0") == "1":
            _log_once("INK2_CONVMIX=1 stores conv state with the image's compiled kernel (slot >= 0), which would "
                      "write into the null block: needs INK2_CONVSTATE_SINK=1; conv state allocated as the image does")
            return base
        if _STORE != "null" and not _kernels_use_patched_conv():
            _log_once("the conv kernels do not carry the null-block store mask: conv state allocated as the image "
                      "does")
            return base
    return replace_as(
        base, ConvStateSpec,
        tail_tokens=_TAIL,
        step_lookahead=vllm_config.num_lookahead_tokens,
        concurrent_steps=vllm_config.max_concurrent_batches,
        retention_interval=(cache_config.prefix_cache_retention_interval
                            if cache_config.enable_prefix_caching else 0),
        eagle_drop=bool(spec_config is not None and spec_config.use_eagle_block_drop()
                        and not vllm_config.num_hash_lookahead_tokens),
        max_rollback=vllm_config.num_speculative_tokens,
    )


_INSTALLED = []


def install():
    """call before ink2.pdl.install() (either order works; this one needs no fix-up)"""
    if not ENABLE or _INSTALLED:
        return
    _INSTALLED.append(True)
    from vllm.models.inkling.nvidia import sconv_swa_attn as owner
    from vllm.models.inkling2.ops import sconv
    from vllm.v1.core import kv_cache_manager as kvm

    if not _SINK and _STORE != "null":
        _patch_conv_store(sconv)

    orig_spec = owner.InklingConvState.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        return _conv_spec(orig_spec(self, vllm_config), vllm_config)
    owner.InklingConvState.get_kv_cache_spec = get_kv_cache_spec

    orig_allocate = kvm.KVCacheManager.allocate_slots

    def allocate_slots(self, request, *args, **kwargs):
        _CURRENT[0] = request
        try:
            return orig_allocate(self, request, *args, **kwargs)
        finally:
            _CURRENT[0] = None
    kvm.KVCacheManager.allocate_slots = allocate_slots
    where = (f"{_NSINK} sink pages in turn" if _SINK else "the null block" if _STORE == "null"
             else "skipped (patched _conv)")
    _LOG(f"conv state keeps pages for the last {_TAIL} tokens of a step and for prefix-cache boundaries "
         f"(state store of the other rows: {where})")
