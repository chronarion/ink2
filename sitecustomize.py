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

    def _kv_host_refresh(module):
        import time
        cls = module.SimpleCPUOffloadScheduler
        update = cls.update_state_after_alloc

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            n = self._pending_local_hits.get(request.request_id)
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
        cls.update_state_after_alloc = update_state_after_alloc

    _after_import("vllm.v1.simple_kv_offload.manager", _kv_host_refresh)

# INK2_TOKPAR=1: long chat messages turned into tokens in pieces on several cores, the same ids (ink2/tokpar.py; the API
# server's renderer, patched when it is imported)
if os.environ.get("INK2_TOKPAR", "1") == "1":
    def _tokpar(module):
        from ink2.tokpar import install
        install()

    _after_import("vllm.renderers.inkling", _tokpar)
