"""The prompt attention's split-KV combine kernel compiled at start-up for every split count a launch can reach
(INK2_FA4_SPLITS=1), and FA4's compiled kernels kept on disk in the state folder (INK2_FA4_CACHE=1, ink2.sh).

The image's FA4 prompt attention (vllm/third_party/tml_fa4) compiles its split-KV combine kernel per key, and the key
holds the query bucket (a power of two) and log_max_splits = max(ceil(log2(splits)), 5). The image's start-up compile
(Inkling2FA4RelAttentionKernel.compile, every power-of-two query bucket, with and without FA4's split scheduler) runs
with 2 splits: log 5. At run time the model's split plan (plan_attention) gives a full-attention launch of fewer than
512 / KV heads new tokens (63 here: the next turn of a conversation whose prompt is all cached, a page-in) 128 splits
and the scheduler: log 7, a key the start-up never compiled; every larger launch gets at most 32 splits (log 5). So
such a launch compiled its combine kernel on the engine's thread (~0.5 s, every other request waiting), after every
restart again (the cache was in memory only).

Here the start-up compile also compiles, for each combine key it made, the logs the model's own split plan reaches for
that key's query bucket and scheduler choice (asked of plan_attention for every query length of the bucket up to
128, and for its smallest and largest, over contexts of 16K, 128K and 1M tokens); with INK2_FA4_CACHE=1 FA4's own
on-disk cache keeps everything it compiled for the next start.
"""
import math
import os
import sys

import numpy as np

ENABLE = os.environ.get("INK2_FA4_SPLITS", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_FA4_SPLITS {m}\n")  # noqa: E731
_DONE = {"base": 0, "extra": 0, "keys": []}


def reachable_logs(ops, key):
    """the log_max_splits values the split plan gives launches of this start-up key's query bucket and scheduler
    choice (full-attention layers only: window layers never split)"""
    if key.is_local or not key.split_kv:
        return set()
    msq = key.max_seqlen_q
    lo = msq // 2 + 1 if msq > 1 else 1
    sched_family = key.num_warps_bucket is not None
    logs = set()
    for q in sorted(set(range(lo, min(msq, 128) + 1)) | {lo, msq}):
        for ctx in (1 << 14, 1 << 17, 1 << 20):
            splits, sched = ops.plan_attention(False, np.array([q]), np.array([q + ctx]), key.num_heads,
                                               key.num_kv_heads)
            if splits > 1 and sched == sched_family:
                logs.add(max(math.ceil(math.log2(splits)), 5))
    return logs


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
        new = [k for k in cache.cache if k not in before]
        if not new:
            return
        logs = reachable_logs(module, compile_key)
        for key in new:
            _DONE["base"] += 1
            for log in sorted(logs - {key[6]}):          # key[6]: log_max_splits
                extra = key[:6] + (log,) + key[7:]
                if extra in cache:
                    continue
                try:
                    cache[extra] = fa4._compile_fwd_combine(*extra)
                except Exception as e:  # noqa: BLE001
                    _LOG(f"not compiled ({e!r}): the kernel compiles when a request needs it")
                    return
                _DONE["extra"] += 1
                _DONE["keys"].append((compile_key.max_seqlen_q, log, compile_key.num_warps_bucket is not None))
                _LOG(f"combine kernel for query bucket {compile_key.max_seqlen_q}, up to 2^{log} splits"
                     f"{' (split scheduler)' if compile_key.num_warps_bucket is not None else ''}: "
                     f"{_DONE['extra']} compiled")
    cls.compile = compile
