"""The KV host tier's bookkeeping for a returning conversation without walking every null block (INK2_KV_SCHED=1).

The model's KV cache has twelve groups: one full-attention group and five 1,024-token window groups of 64-token
blocks, and six conv-state groups of 4-token blocks. A conversation of 240K tokens has 60,000 entries in each
conv-state group's hit list and 3,750 in each window group's, and all but the last few are null: a window group
needs only the blocks of its window at the hit's end, a conv-state group only the block where the next step takes
its taps. The connector (vLLM's SimpleCPUOffloadScheduler) walks every entry of every group three times when such a
conversation comes back from the host store: to pin the blocks it found (get_num_new_matched_tokens), to list the
copies (update_state_after_alloc) and to unpin them again (_free_pending_cpu_hit): 380,000 entries each time, 7.7 ms
and 18.5 ms of the scheduler's time per 240K return (and the same again on the GPU-prefix path of a turn that
continues one).

A sliding-window group's hit list is nulls followed by one run of blocks (SlidingWindowManager.find_longest_cache_hit
fills the run from the right and trims what follows it; the coordinator and the connector only cut lists from the
right), and a full-attention group's has no null at all. So each list's blocks are its non-null suffix, found by
walking back from its end until the first null: the same blocks in the same order, for the work of the blocks
themselves. The three methods here are the image's, with only that walk in place of the walk over every entry,
and two more shortcuts with the same effect: a list taken whole is not copied, and when the blocks a load copies are
the blocks its lookup pinned, their counts are not raised and lowered again (nothing else would change).
INK2_KV_SCHED_CHECK=1 (tests) also checks that everything before the suffix is null.
"""
import operator
import os

from vllm.utils.math_utils import cdiv

ENABLE = os.environ.get("INK2_KV_SCHED", "1") == "1"
CHECK = os.environ.get("INK2_KV_SCHED_CHECK", "0") == "1"


def _null_prefix(blocks):
    """the length of a hit list's null head: its blocks are blocks[j:]"""
    j = len(blocks)
    while j and not blocks[j - 1].is_null:
        j -= 1
    if CHECK:
        assert all(b.is_null for b in blocks[:j]), "ink2.kvsched: a block before a hit list's non-null suffix"
    return j


def _non_null(groups):
    """the blocks of every group's hit list, group by group, in order (the image: every non-null entry)"""
    out = []
    for grp in groups:
        out.extend(grp[_null_prefix(grp):])
    return out


def install(module):
    """module: vllm.v1.simple_kv_offload.manager"""
    if not ENABLE:
        return
    cls = module.SimpleCPUOffloadScheduler
    logger = module.logger
    ChunkedLocalAttentionSpec = module.ChunkedLocalAttentionSpec
    LoadRequestState, TransferMeta, StoreRequestState = (module.LoadRequestState, module.TransferMeta,
                                                         module.StoreRequestState)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if stale := self._pending_cpu_hits.pop(request.request_id, None):
            self._free_pending_cpu_hit(stale)
        self._pending_local_hits.pop(request.request_id, None)

        if request.skip_reading_external_kv:
            return 0, False

        if num_computed_tokens and not self._lazy_mode:
            self._pending_local_hits[request.request_id] = num_computed_tokens

        if num_computed_tokens % self.block_size != 0:
            logger.warning_once(
                "SimpleCPU external lookup requires scheduler-block-aligned "
                "local tokens, got %d tokens with scheduler block size %d.",
                num_computed_tokens,
                self.block_size,
            )
            return 0, False

        for group_id in self.prefix_cacheable_group_ids:
            spec = self.cpu_kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
            if (
                isinstance(spec, ChunkedLocalAttentionSpec)
                and num_computed_tokens % spec.attention_chunk_size
            ):
                return 0, False

        num_skipped_hashes = num_computed_tokens // self.hash_block_size
        remaining_hashes = (request.block_hashes[num_skipped_hashes:] if num_skipped_hashes
                            else request.block_hashes)

        if not remaining_hashes:
            return 0, False
        max_hit_len = request.num_tokens - 1 - num_computed_tokens
        if max_hit_len <= 0:
            return 0, False
        cpu_hit_blocks, hit_length, _ = self.cpu_coordinator.find_longest_cache_hit(
            remaining_hashes, max_hit_len
        )

        if hit_length > 0:
            pin_blocks = _non_null(cpu_hit_blocks)
            self.cpu_block_pool.touch(pin_blocks)
            self._pending_cpu_hits[request.request_id] = (
                cpu_hit_blocks,
                hit_length,
                num_computed_tokens,
            )
            return hit_length, True
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        req_id = request.request_id
        block_ids_by_group = blocks.get_block_ids()
        num_groups = len(block_ids_by_group)

        if not self._lazy_mode and req_id not in self._reqs_to_store:
            self._reqs_to_store[req_id] = StoreRequestState(
                request=request,
                block_ids=tuple([] for _ in range(num_groups)),
                num_stored_blocks=[0] * num_groups,
            )

        if num_local_tokens := self._pending_local_hits.pop(req_id, None):
            prefix_hit, _, _ = self.cpu_coordinator.find_longest_cache_hit(
                request.block_hashes, num_local_tokens
            )
            prefix_blocks = _non_null(prefix_hit)
            self.cpu_block_pool.touch(prefix_blocks)
            self.cpu_block_pool.free_blocks(reversed(prefix_blocks))

        pending = self._pending_cpu_hits.pop(req_id, None)

        if num_external_tokens == 0:
            if pending is not None:
                logger.warning(
                    "SimpleCPUOffloadScheduler: update_state_after_alloc "
                    "called for req_id=%s with no external tokens but "
                    "get_num_new_matched_tokens() unexpectedly recorded "
                    "a pending CPU hit; releasing the stale pin.",
                    req_id,
                )
                self._free_pending_cpu_hit(pending)
            return

        if pending is None:
            logger.warning(
                "SimpleCPUOffloadScheduler: update_state_after_alloc called "
                "for req_id=%s with num_external_tokens=%d but no pending "
                "CPU hit from get_num_new_matched_tokens(); skipping load.",
                req_id,
                num_external_tokens,
            )
            return

        cpu_hit_blocks_full, _, num_computed_tokens = pending

        assert num_computed_tokens % self.block_size == 0, (
            "SimpleCPU external loads must start at a scheduler-block boundary"
        )
        assert num_external_tokens % self.hash_block_size == 0, (
            f"num_external_tokens={num_external_tokens} is not aligned to "
            f"hash_block_size={self.hash_block_size}"
        )

        cpu_hit_blocks = []
        for g in range(num_groups):
            if g not in self.prefix_cacheable_group_ids:
                cpu_hit_blocks.append([])
                continue
            g_block_size = self.group_block_sizes[g]
            n_take_g = cdiv(num_external_tokens, g_block_size)
            full_g = cpu_hit_blocks_full[g]
            # (a 60,000-entry list is not copied when all of it is taken: it is only read below)
            cpu_hit_blocks.append(full_g if n_take_g >= len(full_g) else full_g[:n_take_g])

        gpu_block_ids = []
        cpu_block_ids = []
        cpu_blocks_to_touch = []

        for g in range(num_groups):
            cpu_blocks_g = cpu_hit_blocks[g]
            n_ext_g = len(cpu_blocks_g)
            if n_ext_g == 0:
                continue

            g_block_size = self.group_block_sizes[g]
            gpu_ext_start = num_computed_tokens // g_block_size
            group_gpu_ids = block_ids_by_group[g]

            # (the image: every entry, nulls skipped; here the non-null suffix, the same blocks in the same order)
            j = _null_prefix(cpu_blocks_g)
            if j < n_ext_g:
                if gpu_ext_start + n_ext_g > len(group_gpu_ids):
                    raise IndexError("list index out of range")
                tail = cpu_blocks_g[j:]
                gpu_block_ids.extend(group_gpu_ids[gpu_ext_start + j:gpu_ext_start + n_ext_g])
                cpu_block_ids.extend([b.block_id for b in tail])
                cpu_blocks_to_touch.extend(tail)

        # The image touches the blocks it copies and then unpins the ones the lookup pinned: when those are the same
        # blocks (the scheduler took the whole hit) each block's count goes up and down again and nothing else
        # happens (no count reaches 0, so the free queue is not touched): both are skipped then.
        pinned = _non_null(pending[0])
        if len(pinned) != len(cpu_blocks_to_touch) or not all(map(operator.is_, pinned, cpu_blocks_to_touch)):
            self.cpu_block_pool.touch(cpu_blocks_to_touch)
            if pinned:
                self.cpu_block_pool.free_blocks(pinned)

        assert self._gpu_block_pool is not None
        self._gpu_block_pool.touch(
            [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
        )

        assert self._reqs_to_load.get(req_id) is None
        self._reqs_to_load[req_id] = LoadRequestState(
            request=request, transfer_meta=TransferMeta(gpu_block_ids, cpu_block_ids)
        )

    def _free_pending_cpu_hit(self, pending):
        cpu_hit_blocks, _hit_length, _num_computed_tokens = pending
        blocks_to_free = _non_null(cpu_hit_blocks)
        if blocks_to_free:
            self.cpu_block_pool.free_blocks(blocks_to_free)

    cls.get_num_new_matched_tokens = get_num_new_matched_tokens
    cls.update_state_after_alloc = update_state_after_alloc
    cls._free_pending_cpu_hit = _free_pending_cpu_hit
    _install_scan(module)


# ---- the store scan over a long range (INK2_KV_SCHED_SCAN_MIN entries of a group or more: 512) ----
# Each step the connector walks every scheduled request's block table from where it stopped (its store cursor) to
# what the step has computed, and stores what the host store does not hold yet. A null entry (a window group's block
# that left the window, a conv-state placeholder) is looked up in the GPU's prefix cache by its hash, in case the block
# is still there to be stored. A conversation that comes back from GPU memory without having been walked recently
# (sitecustomize: INK2_KV_HOST_REFRESH_S) starts at cursor 0: at 240K tokens 6 x 60,000 conv-state entries and 5 x
# 3,750 window entries, one hash lookup each, ~180 ms of the scheduler's time in one step while every other request
# waits. Here such a range is read the other way round: the entries that are not null are found in one pass over the
# block ids (numpy), and the null entries the GPU cache could serve are found from the GPU cache's own keys for that
# group (one pass over the cache, then the request's hashes by position); every entry found that way is classified
# and stored exactly as the image's loop would, in the same order, and the cursor advances as far as the image's would
# (to the end, or to the entry where the host store ran out of free blocks).
SCAN_MIN = int(os.environ.get("INK2_KV_SCHED_SCAN_MIN", "512"))


def _install_scan(module):
    import numpy as np
    from array import array
    cls = module.SimpleCPUOffloadScheduler
    orig = cls._select_eager_blocks_to_store
    READY = module._StoreAdmission.READY
    resolve_block_hashes = module.resolve_block_hashes

    def _select_eager_blocks_to_store(self, state, block_ids_by_group):
        if self.enable_kv_cache_events:
            return orig(self, state, block_ids_by_group)
        assert self._gpu_block_pool is not None
        gpu_pool = self._gpu_block_pool
        gpu_block_ids = []
        advanced_per_group = [0] * len(self.cpu_kv_cache_config.kv_cache_groups)
        request = state.request
        confirmed_tokens = request.num_computed_tokens - request.num_output_placeholders
        num_free = self.cpu_block_pool.get_num_free_blocks()
        by_group = None                   # the GPU cache's keys by group: {group id bytes: [block hash, ...]}

        for g, group_gpu_ids in enumerate(block_ids_by_group):
            if g not in self.prefix_cacheable_group_ids:
                continue
            if len(gpu_block_ids) >= num_free:
                break
            group_manager = self.cpu_coordinator.single_type_managers[g]
            if not group_manager.has_positionally_stable_blocks:
                continue
            group_size = self.group_block_sizes[g]
            cacheable_tokens = self.cpu_coordinator.get_num_cacheable_tokens(confirmed_tokens, g)
            cacheable_tokens = min(cacheable_tokens, len(request.block_hashes) * self.hash_block_size)
            ready = min(len(group_gpu_ids), cacheable_tokens // group_size)
            resolved_hashes = resolve_block_hashes(request.block_hashes, self.hash_block_size, group_size)
            start = state.num_stored_blocks[g]

            if ready - start < SCAN_MIN:
                # the image's loop
                for i, gpu_block_id in enumerate(group_gpu_ids[start:ready], start=start):
                    gpu_block = gpu_pool.blocks[gpu_block_id]
                    if gpu_block.is_null:
                        recovered = self._cached_gpu_block(resolved_hashes, i, g)
                        if recovered is None:
                            advanced_per_group[g] += 1
                            continue
                        gpu_block = recovered
                        gpu_block_id = gpu_block.block_id
                    if self._classify_store_candidate(gpu_block) is not READY:
                        advanced_per_group[g] += 1
                        continue
                    if len(gpu_block_ids) >= num_free:
                        break
                    gpu_block_ids.append(gpu_block_id)
                    advanced_per_group[g] += 1
                continue

            ids = group_gpu_ids[start:ready]
            arr = np.frombuffer(array("q", ids), dtype=np.int64)
            uniq = np.unique(arr)
            null_ids = np.array([u for u in uniq.tolist() if gpu_pool.blocks[u].is_null], dtype=np.int64)
            null_mask = np.isin(arr, null_ids)
            entries = np.flatnonzero(~null_mask).tolist()          # the non-null entries, by offset from start
            if by_group is None:
                by_group = {}
                for key in gpu_pool.cached_block_hash_to_block._cache:
                    by_group.setdefault(key[-4:], []).append(key[:-4])
            cached = by_group.get(g.to_bytes(4, "big", signed=False))
            if cached:
                k = group_size // self.hash_block_size
                hs = request.block_hashes[(start + 1) * k - 1:ready * k:k]
                where = dict(zip(hs, range(len(hs))))
                found = [where[h] for h in cached if h in where]
                found = [p for p in found if null_mask[p]]
                if found:
                    entries = sorted(entries + found)
            n_adv = ready - start
            for p in entries:
                gpu_block = gpu_pool.blocks[ids[p]]
                gpu_block_id = ids[p]
                if gpu_block.is_null:
                    recovered = self._cached_gpu_block(resolved_hashes, start + p, g)
                    if recovered is None:
                        continue
                    gpu_block = recovered
                    gpu_block_id = gpu_block.block_id
                if self._classify_store_candidate(gpu_block) is not READY:
                    continue
                if len(gpu_block_ids) >= num_free:
                    n_adv = p
                    break
                gpu_block_ids.append(gpu_block_id)
            advanced_per_group[g] += n_adv

        return gpu_block_ids, advanced_per_group, None

    cls._select_eager_blocks_to_store = _select_eager_blocks_to_store
