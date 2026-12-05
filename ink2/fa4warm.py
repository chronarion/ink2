"""The prompt attention's split-KV combine kernel compiled at start-up for every split count a long context reaches
(INK2_FA4_SPLITS=1), and FA4's compiled kernels kept on disk in the state folder (INK2_FA4_CACHE=1, ink2.sh).

The image's FA4 prompt attention (vllm/third_party/tml_fa4) compiles its split-KV combine kernel per key, and the key
holds log_max_splits = max(ceil(log2(num_splits)), 5). The number of splits is min(SMs // m-blocks, max splits, n-blocks),
so a short query over a long context (the next turn of a long conversation) runs with 33-152 splits: logs 6, 7 and 8.
The image's start-up compile (Inkling2FA4RelAttentionKernel.compile, for every power-of-two query bucket) runs with
2 splits, log 5, and keeps what it compiled in memory only: every long-context turn whose query bucket and split count
are new since the start compiled its combine kernel on the engine's thread (~0.5 s, every other request waiting),
after every restart again.

Here the start-up compile also compiles, for each combine key it made, the same key with logs 6, 7 and 8 (the kernel
is the same code for a larger bound on the splits); with INK2_FA4_CACHE=1 FA4's own on-disk cache keeps them for the
next start.
"""
import os
import sys

ENABLE = os.environ.get("INK2_FA4_SPLITS", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_FA4_SPLITS {m}\n")  # noqa: E731
_DONE = {"base": 0, "extra": 0}


def install(module):
    """module: vllm.models.inkling2.ops.attention"""
    if not ENABLE:
        return
    from vllm.third_party.tml_fa4 import interface as fa4

    cls = type(module._INKLING2_FA4_REL_ATTENTION_KERNEL)
    orig = cls.compile

    def compile(self, compile_key):
        cache = fa4._flash_attn_fwd_combine.compile_cache
        before = set(cache.cache)
        orig(self, compile_key)
        for key in [k for k in cache.cache if k not in before]:
            _DONE["base"] += 1
            for log in (6, 7, 8):          # key[6]: log_max_splits
                if key[6] >= log:
                    continue
                extra = key[:6] + (log,) + key[7:]
                if extra not in cache:
                    try:
                        cache[extra] = fa4._compile_fwd_combine(*extra)
                        _DONE["extra"] += 1
                        if _DONE["extra"] % 16 == 1:
                            _LOG(f"combine kernels for up to 2^{log} splits: {_DONE['extra']} compiled so far "
                                 f"(from {_DONE['base']} start-up keys)")
                    except Exception as e:  # noqa: BLE001
                        _LOG(f"not compiled ({e!r}): the kernel compiles when a request needs it")
                        return
    cls.compile = compile
