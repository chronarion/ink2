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


# INK2_TOKPAR=1: long chat messages turned into tokens in pieces on several cores, the same ids (ink2/tokpar.py; the API
# server's renderer, patched when it is imported)
if os.environ.get("INK2_TOKPAR", "1") == "1":
    def _tokpar(module):
        from ink2.tokpar import install
        install()

    _after_import("vllm.renderers.inkling", _tokpar)
