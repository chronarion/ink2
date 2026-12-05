"""Inkling 2 on one GB300: patch the image's Inkling 2 model as soon as it is imported (every process; no-op unless
INK2_SPLIT=1)."""
import importlib.abc
import importlib.util
import os
import sys

if os.environ.get("INK2_SPLIT", "1") == "1":
    class _Finder(importlib.abc.MetaPathFinder):
        target = "vllm.models.inkling2.model"

        def find_spec(self, name, path, target=None):
            if name != self.target:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                from ink2.split import install
                install()
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())

# INK2_GRACE: vLLM's own threads (every process) stay on cores 0 .. INK2_GRACE_CORE0 - 1; the Grace band's pool uses the rest
if os.environ.get("INK2_GRACE") in ("native", "int4"):
    try:
        os.sched_setaffinity(0, set(range(int(os.environ.get("INK2_GRACE_CORE0", "16")))))
    except OSError:
        pass


def _after_import(target, patch):
    """run patch(module) right after the module `target` is imported (in every process)"""
    class _Late(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, tgt=None):
            if name != target:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Late())


# INK2_FA4_SPLITS=1 (default): the prompt attention's split-KV combine kernel compiled at start-up for the split counts
# a long context reaches too (ink2/fa4warm.py)
if os.environ.get("INK2_FA4_SPLITS", "1") == "1":
    def _fa4_splits(module):
        from ink2 import fa4warm
        fa4warm.install(module)

    _after_import("vllm.models.inkling2.ops.attention", _fa4_splits)

# INK2_KV_HOST=1 (ink2.sh with KV_HOST_GB): vLLM refuses every KV connector beside
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, because a connector that registers the KV cache for RDMA would be
# left with stale physical pages if PyTorch's allocator remapped it. The simple CPU offload connector registers nothing
# on the GPU side (it copies blocks by address with the copy engines), and this server's KV cache is not in PyTorch's
# allocator at all (vLLM's extensible KV cache: a reservation of its own). So for that connector, and only for it, the
# check's last error is dropped; the rest of the method (sleep mode) stays as it is.
if os.environ.get("INK2_KV_HOST") == "1":
    def _kv_host_exempt(module):
        cls = module.VllmConfig
        check = cls._verify_kv_transfer_compat

        def verify(self):
            try:
                return check(self)
            except ValueError as e:
                kt = getattr(self, "kv_transfer_config", None)
                if kt is not None and kt.kv_connector == "SimpleCPUOffloadConnector" and "expandable_segments" in str(e):
                    return None
                raise
        cls._verify_kv_transfer_compat = verify

    _after_import("vllm.config.vllm", _kv_host_exempt)

    # The connector keeps its host copies in least-recently-used order. In eager mode it therefore walks every block
    # of a request's cached prefix, in every KV group, each time the request is admitted with a prefix hit in GPU
    # memory: 0.8 to 1 ms per 1,000 prompt tokens in Python (measured 12-03: a 64K conversation resumed from GPU memory
    # 242 -> 309 ms, a 256K one 631 -> 842 ms), on every turn of every conversation. The order only matters when the
    # store is full and something must leave, so a conversation's copies are refreshed at most once per
    # INK2_KV_HOST_REFRESH_S seconds (60): a turn that continues a prefix refreshed more recently skips the walk. The
    # conversation is recognised by its own block hashes (the previous turn's last block lies within the last
    # 8K tokens of this turn's cached prefix), so two conversations never share a timestamp unless they
    # share that much text. Nothing here changes which blocks are stored, loaded or computed.
    _KV_REFRESH_S = float(os.environ.get("INK2_KV_HOST_REFRESH_S", "60"))
    _KV_REFRESH_BACK = 128
    _KV_SCAN_LOADED = os.environ.get("INK2_KV_HOST_SCAN_LOADED", "1") == "1"    # (0: the scan as the image runs it)
    # INK2_KV_HOST_TRACE=1 (development): calls of the connector's scheduler side and of the load's bookkeeping that
    # take more than INK2_KV_HOST_TRACE_MS (2) are written to the server's log with their time
    _KV_TRACE = os.environ.get("INK2_KV_HOST_TRACE", "0") == "1"
    _KV_TRACE_MS = float(os.environ.get("INK2_KV_HOST_TRACE_MS", "2"))
    # (development, also with INK2_GROW_POOL_TRACE=1) a line for every request that loads blocks from the host store
    _KV_LOADS = _KV_TRACE or os.environ.get("INK2_GROW_POOL_TRACE", "0") == "1"
    _PAGEIN_TAG = "ink2-pagein-"
    _PAGEIN_DONE = []           # engine process: page-in requests that have nothing left to do

    def _timed(fn, name):
        import functools
        import time

        @functools.wraps(fn)
        def call(self, *args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(self, *args, **kwargs)
            finally:
                dt = (time.perf_counter() - t0) * 1e3
                if dt >= _KV_TRACE_MS:
                    rid = next((getattr(a, "request_id", None) for a in args if hasattr(a, "request_id")), None)
                    sys.stderr.write(f"INK2_KVH {name} {dt:.1f} ms" + (f" {rid}" if rid else "") + "\n")
        return call

    def _kv_host_refresh(module):
        import time
        from ink2 import kvsched
        kvsched.install(module)         # (INK2_KV_SCHED: the hit lists' null heads not walked; before the wrappers below)
        cls = module.SimpleCPUOffloadScheduler
        update = cls.update_state_after_alloc

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            n = self._pending_local_hits.get(request.request_id)
            if num_external_tokens and _KV_SCAN_LOADED:
                return _loaded(self, request, blocks, num_external_tokens, n)
            if n and _KV_REFRESH_S > 0:
                seen = self.__dict__.setdefault("_ink2_refreshed", {})
                hashes = request.block_hashes
                last = min(len(hashes), n // self.hash_block_size) - 1
                now = time.monotonic()
                when = None
                back = max(_KV_REFRESH_BACK, 8192 // max(1, self.hash_block_size))      # at least 8K tokens back
                for i in range(last, max(-1, last - back), -1):
                    when = seen.get(hashes[i])
                    if when is not None:
                        break
                skip = False
                if last >= 0:
                    if when is not None and now - when < _KV_REFRESH_S:
                        self._pending_local_hits.pop(request.request_id, None)      # (the walk is skipped)
                        seen[hashes[last]] = when
                        skip = True
                    else:
                        seen[hashes[last]] = now
                    if len(seen) > 16384:
                        for k in [k for k, t in seen.items() if now - t >= _KV_REFRESH_S]:
                            del seen[k]
                update(self, request, blocks, num_external_tokens)
                # The second walk, and the larger one (measured: scheduling to first token 96 -> 155 ms at 64K, 53 ->
                # 262 ms at 256K): at a new request's first step the store scan starts at block 0 and classifies every
                # block of its cached prefix in every group, to find that all of them are stored already. For a
                # conversation whose prefix was walked within the period the scan starts behind the prefix instead.
                # A block the host store dropped in the meantime is stored again at the next full walk.
                state = getattr(self, "_reqs_to_store", {}).get(request.request_id) if skip else None
                if state is not None and not any(state.num_stored_blocks):
                    for g in self.prefix_cacheable_group_ids:
                        state.num_stored_blocks[g] = n // self.group_block_sizes[g]
                return None
            return update(self, request, blocks, num_external_tokens)

        # A request whose prefix was just LOADED from the host store (a conversation that had left GPU memory): its
        # store scan would also start at block 0 and classify every loaded block, in every group, as stored already
        # (measured 12-03: the scan is most of what a 256K-token return adds behind 8 decoding requests, +170 to
        # +355 ms where the copy itself takes 13 ms of link time). What was loaded from the store is in the store: the
        # scan starts behind it. A GPU prefix in front of the loaded part keeps the rule above (it is scanned again
        # unless its conversation was walked within the period).
        def _loaded(self, request, blocks, num_external_tokens, n):
            pending = self._pending_cpu_hits.get(request.request_id)
            local = pending[2] if pending is not None else 0
            update(self, request, blocks, num_external_tokens)
            state = getattr(self, "_reqs_to_store", {}).get(request.request_id)
            if state is None or pending is None or any(state.num_stored_blocks):
                return None
            seen = self.__dict__.setdefault("_ink2_refreshed", {})
            hashes = request.block_hashes
            now = time.monotonic()
            if local:
                last = min(len(hashes), local // self.hash_block_size) - 1
                back = max(_KV_REFRESH_BACK, 8192 // max(1, self.hash_block_size))
                if not any(now - seen.get(hashes[i], -1e18) < _KV_REFRESH_S for i in range(last, max(-1, last - back), -1)):
                    return None
            for g in self.prefix_cacheable_group_ids:
                state.num_stored_blocks[g] = (local + num_external_tokens) // self.group_block_sizes[g]
            # (the load made these copies the most recently used ones: the conversation's next turn need not walk them)
            last = min(len(hashes), (local + num_external_tokens) // self.hash_block_size) - 1
            if last >= 0:
                seen[hashes[last]] = now
            return None
        cls.update_state_after_alloc = update_state_after_alloc

        # A page-in request (below) that has nothing to load ends at the lookup: the scheduler skips a request whose
        # connector answers None, and schedule() then finishes it.
        lookup = cls.get_num_new_matched_tokens

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            out = lookup(self, request, num_computed_tokens)
            if _PAGEIN_TAG in request.request_id and not (out[0] and out[1]):
                _PAGEIN_DONE.append(request.request_id)
                return None, False
            if _KV_LOADS and out[0]:
                sys.stderr.write(f"INK2_KVH load {out[0]} tokens behind {num_computed_tokens} in GPU memory, prompt "
                                 f"{request.num_prompt_tokens}, {request.request_id}\n")
            return out
        cls.get_num_new_matched_tokens = get_num_new_matched_tokens
        if _KV_TRACE:
            for name in ("get_num_new_matched_tokens", "update_state_after_alloc", "build_connector_meta",
                         "update_connector_output", "request_finished_all_groups"):
                setattr(cls, name, _timed(getattr(cls, name), "connector." + name))
            init = cls.__init__

            def __init__(self, *args, **kwargs):
                # (the KV cache's groups as the connector sees them, once, for CPU models of its bookkeeping)
                init(self, *args, **kwargs)
                try:
                    groups = self.cpu_kv_cache_config.kv_cache_groups
                    desc = "; ".join(
                        f"{g}: {type(grp.kv_cache_spec).__name__} block {self.group_block_sizes[g]}"
                        f"{' window ' + str(grp.kv_cache_spec.sliding_window) if hasattr(grp.kv_cache_spec, 'sliding_window') else ''}"
                        f", {len(grp.layer_names)} layers, cacheable {g in self.prefix_cacheable_group_ids}, "
                        f"stable {getattr(self.cpu_coordinator.single_type_managers[g], 'has_positionally_stable_blocks', '?')}"
                        for g, grp in enumerate(groups))
                    sys.stderr.write(f"INK2_KVH config: hash block {self.hash_block_size}, block {self.block_size}, "
                                     f"{self.cpu_block_pool.num_gpu_blocks} host blocks; groups {desc}\n")
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"INK2_KVH config: not described ({e!r})\n")
            cls.__init__ = __init__

    _after_import("vllm.v1.simple_kv_offload.manager", _kv_host_refresh)

    # With INK2_KV_HOST_TRACE=1 the connector's copies are timed too, on its copy thread: every load, and every store
    # that takes more than INK2_KV_HOST_TRACE_MS, with its blocks and copy descriptors and the time the call took to
    # enqueue them (the copy itself runs after it, on the copy engines)
    if _KV_TRACE:
        def _kv_copy_trace(module):
            import time
            copy = module.copy_blocks
            store_order = module.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM

            def copy_blocks(src_block_ids, dst_block_ids, params):
                t0 = time.perf_counter()
                try:
                    return copy(src_block_ids, dst_block_ids, params)
                finally:
                    dt = (time.perf_counter() - t0) * 1e3
                    attrs = getattr(params, "attrs", None)
                    store = attrs is not None and attrs.srcAccessOrder == store_order
                    if not store or dt >= _KV_TRACE_MS:
                        n = len(src_block_ids)
                        segs = getattr(params, "num_layers", None) or getattr(getattr(params, "plan", None), "segs", 0)
                        sys.stderr.write(f"INK2_KVH copy {'store' if store else 'load'} {n} blocks ({n * segs} "
                                         f"descriptors) enqueued in {dt:.1f} ms\n")
            module.copy_blocks = copy_blocks

        _after_import("vllm.v1.simple_kv_offload.copy_backend", _kv_copy_trace)

        # and a timeline of every request of INK2_KV_HOST_TRACE_LONG prompt tokens or more (32768), in the engine's
        # monotonic seconds: its arrival in the scheduler, every lookup in the host store (with the tokens found), the
        # load it issued and the load's end, its first step scheduled, its first token
        _KVT_LONG = int(os.environ.get("INK2_KV_HOST_TRACE_LONG", "32768"))
        _KVT = {}               # request id -> "added" | "scheduled"

        def _kvt(event, rid):
            import time
            sys.stderr.write(f"INK2_KVT {time.monotonic():.4f} {event} {rid}\n")

        def _kv_timeline(module):
            cls = module.Scheduler
            add, sched, upd = cls.add_request, cls.schedule, cls.update_from_output

            def add_request(self, request):
                if request.num_prompt_tokens >= _KVT_LONG:
                    _KVT[request.request_id] = "added"
                    _kvt(f"add {request.num_prompt_tokens}", request.request_id)
                return add(self, request)

            def schedule(self, *args, **kwargs):
                out = sched(self, *args, **kwargs)
                if _KVT:
                    for r in out.scheduled_new_reqs:
                        if _KVT.get(r.req_id) == "added":
                            _KVT[r.req_id] = "scheduled"
                            _kvt(f"scheduled {out.num_scheduled_tokens.get(r.req_id)}", r.req_id)
                    meta = out.kv_connector_metadata
                    ev = getattr(meta, "load_event", -1)
                    if ev is not None and ev >= 0:
                        for rid in meta.load_event_to_reqs.get(ev, ()):
                            if rid in _KVT:
                                _kvt(f"load_issued {len(meta.load_gpu_blocks)}", rid)
                return out

            def update_from_output(self, scheduler_output, model_runner_output):
                if _KVT:
                    kvo = getattr(model_runner_output, "kv_connector_output", None)
                    for rid in ((kvo.finished_recving or ()) if kvo is not None else ()):
                        if rid in _KVT:
                            _kvt("load_done", rid)
                out = upd(self, scheduler_output, model_runner_output)
                for rid, st in list(_KVT.items()):
                    if st != "scheduled":
                        continue
                    req = self.requests.get(rid)
                    if req is None:
                        del _KVT[rid]
                    elif req.num_output_tokens > 0:
                        _kvt("first_token", rid)
                        del _KVT[rid]
                return out
            cls.add_request, cls.schedule, cls.update_from_output = add_request, schedule, update_from_output

        def _kv_timeline_lookup(module):
            cls = module.SimpleCPUOffloadScheduler
            lookup = cls.get_num_new_matched_tokens

            def get_num_new_matched_tokens(self, request, num_computed_tokens):
                out = lookup(self, request, num_computed_tokens)
                if request.request_id in _KVT:
                    _kvt(f"lookup gpu={num_computed_tokens} host={out[0] if out else None}", request.request_id)
                return out
            cls.get_num_new_matched_tokens = get_num_new_matched_tokens

        _after_import("vllm.v1.core.sched.scheduler", _kv_timeline)
        _after_import("vllm.v1.simple_kv_offload.manager", _kv_timeline_lookup)

    # Page-in at arrival (INK2_KV_HOST_PAGEIN=1; off by default since the API server tokenizes long messages in
    # pieces (INK2_TOKPAR): the request then reaches the engine about as soon as a page-in would, and on gb300 the
    # page-in at arrival measured equal at 60K and 22-60 ms later at 240K than the copy at scheduling time, one
    # sample each). A conversation that left GPU memory comes
    # back as a copy from the host store, but the copy starts when the scheduler first sees the request, after the
    # API server has rendered and tokenized the prompt (1.4 ms per 1,000 tokens: 90 ms at 64K, 390 ms at 256K), and
    # its bookkeeping then runs in front of the request's first step. Here the API server remembers the token ids of
    # each conversation's last prompt (by a hash of its messages); when a request arrives that continues one, and
    # enough other traffic has passed that its blocks may have left GPU memory, it sends those ids to the engine at
    # once as a page-in request, before it renders the new prompt. In the engine a page-in request takes the normal
    # path of a request up to its load and no further: with nothing to load it ends at the lookup, otherwise when its
    # blocks have arrived and are in the prefix cache, where the real request finds them. It never runs a forward. (If
    # the scheduler should schedule one after all, it is an ordinary request for one token.)
    _PAGEIN = os.environ.get("INK2_KV_HOST_PAGEIN", "0") == "1"

    def _pagein_scheduler(module):
        from vllm.v1.request import RequestStatus
        cls = module.Scheduler
        blocked, schedule = cls._handle_blocked_waiting_request, cls.schedule

        def _handle_blocked_waiting_request(self, request):
            remote = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ok = blocked(self, request)
            if ok and remote and _PAGEIN_TAG in request.request_id:
                _PAGEIN_DONE.append(request.request_id)     # its blocks are loaded and cached: that was its work
                return False
            return ok

        def schedule_(self, *args, **kwargs):
            out = schedule(self, *args, **kwargs)
            if _PAGEIN_DONE:
                ids = list(_PAGEIN_DONE)
                del _PAGEIN_DONE[:]
                self.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
            return out
        cls._handle_blocked_waiting_request, cls.schedule = _handle_blocked_waiting_request, schedule_
        if _KV_TRACE:
            cls._update_waiting_for_remote_kv = _timed(cls._update_waiting_for_remote_kv, "scheduler.load_finished")

    _after_import("vllm.v1.core.sched.scheduler", _pagein_scheduler)

    if _PAGEIN:
        def _pagein_api(name):
            def patch(module):
                from ink2 import pagein
                getattr(pagein, name)(module)
            return patch
        _after_import("vllm.entrypoints.openai.chat_completion.serving", _pagein_api("patch_chat"))
        _after_import("vllm.entrypoints.openai.completion.serving", _pagein_api("patch_completion"))

# INK2_GROW_POOL=1 (ink2/pool.py): the growing hot parts take their device memory from the KV cache. Its hooks into
# vLLM's KV cache, block pool, slot allocation and scheduler are installed when those modules are imported.
if os.environ.get("INK2_GROW_POOL") == "1" and os.environ.get("INK2_SPLIT", "1") == "1":
    def _pool_patch(name):
        def patch(module):
            from ink2 import pool
            getattr(pool, name)(module)
        return patch

    _after_import("vllm.v1.worker.extensible_kv_cache", _pool_patch("patch_extend"))
    _after_import("vllm.v1.core.block_pool", _pool_patch("patch_block_pool"))
    _after_import("vllm.v1.core.kv_cache_manager", _pool_patch("patch_kv_manager"))
    _after_import("vllm.v1.core.sched.scheduler", _pool_patch("patch_scheduler"))


# The API server's text handling, patched when its chat renderer is imported: INK2_TOKPAR=1, long chat messages turned
# into tokens in pieces on several cores (ink2/tokpar.py); INK2_DETOK=1, the first token of a long prompt's answer
# turned into text without decoding the whole prompt (ink2/detok.py). Both give the same tokens and text.
_API_PATCHES = [m for m, v in (("ink2.tokpar", "INK2_TOKPAR"), ("ink2.detok", "INK2_DETOK"))
                if os.environ.get(v, "1") == "1"]
if _API_PATCHES:
    _after_import("vllm.renderers.inkling", lambda m: [importlib.import_module(x).install() for x in _API_PATCHES])
