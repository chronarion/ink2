"""A returning conversation's prompt block hashes taken over from its previous request (INK2_HASH_REUSE=1).

vLLM hashes a request's prompt for its prefix cache in blocks of the smallest block size among the KV cache's groups
(4 tokens here), each hash chained over the whole prefix: 55,743 hashes for a 223K-token prompt, 89 ms of Python in
the engine core's input thread before the request can be scheduled, holding the interpreter lock the engine's main
loop needs meanwhile. A conversation that comes back sends its whole history again, so all but its last blocks are
those of its previous request.

Here the hasher keeps the hashes of recent prompts with their tokens (INK2_HASH_REUSE_TOKENS tokens in all, least
recently used first out), finds among them the prompt that shares the longest token prefix with a new one, takes its
hashes for the blocks inside that prefix and computes the rest as vLLM does. A block's hash is a function of the
tokens it covers (its block, every block before it and the lookahead tokens after it, if the drafter needs them) and of
the request's LoRA, cache salt, images and prompt embeddings, so it is taken over only between prompts without images
or prompt embeddings that have the same LoRA and cache salt, and only for blocks whose covered tokens all match: the
hashes are the ones vLLM would compute.
"""
import os
import sys
import threading
from collections import OrderedDict

import numpy as np

TOKENS = int(os.environ.get("INK2_HASH_REUSE_TOKENS", str(8 << 20)))
MIN_TOKENS = int(os.environ.get("INK2_HASH_REUSE_MIN", "2048"))
CANDIDATES = 8


class Store:
    """recent prompts: (key, tokens as int32, their block hashes), at most `limit` tokens in all"""

    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.hits = 0
        self.reused = 0
        self._d = OrderedDict()
        self._n = 0
        self._lock = threading.Lock()

    def put(self, key, tokens, hashes):
        if len(tokens) > self.limit:
            return
        with self._lock:
            self._n += 1
            self._d[self._n] = (key, tokens, hashes)
            self.used += len(tokens)
            while self.used > self.limit and self._d:
                _, (_, t, _) = self._d.popitem(last=False)
                self.used -= len(t)

    def best(self, key, tokens, block, lookahead):
        """the longest run of leading hashes a stored prompt can give `tokens` (a list, maybe empty)"""
        with self._lock:
            cands = [(i, v) for i, v in reversed(self._d.items()) if v[0] == key][:CANDIDATES]
        best_k, best = 0, None
        for i, (_, t, h) in cands:
            n = min(len(t), len(tokens))
            if n < block + lookahead:
                continue
            diff = np.flatnonzero(t[:n] != tokens[:n])
            match = int(diff[0]) if diff.size else n
            k = min(len(h), max(0, (match - lookahead) // block))
            if k > best_k:
                best_k, best = k, (i, h)
        if not best_k:
            return []
        with self._lock:
            if best[0] in self._d:
                self._d.move_to_end(best[0])
            self.hits += 1
            self.reused += best_k
        return best[1][:best_k]


STORE = Store(TOKENS)


def wrap(hasher, block, lookahead):
    """vLLM's request_block_hasher with prompt hashes taken over where they can be"""

    def request_block_hasher(request):
        ids = request.prompt_token_ids
        if (request.block_hashes or ids is None or len(ids) < MIN_TOKENS or request.mm_features
                or getattr(request, "prompt_embeds", None) is not None):
            return hasher(request)
        lora = request.lora_request
        key = (getattr(lora, "lora_int_id", None) if lora is not None else None, request.cache_salt)
        tokens = np.asarray(ids, dtype=np.int32)
        taken = STORE.best(key, tokens, block, lookahead)
        if taken:
            request.block_hashes.extend(taken)       # vLLM's hasher continues from the last of them
        new = hasher(request)
        hashes = list(request.block_hashes) + new
        STORE.put(key, tokens[:len(hashes) * block + lookahead], hashes)
        return new

    request_block_hasher.ink2_hash_reuse = True
    return request_block_hasher


def install():
    from vllm.v1.core import kv_cache_utils as K

    orig = K.get_request_block_hasher
    if getattr(orig, "ink2_hash_reuse", False):
        return

    def get_request_block_hasher(hash_block_size, caching_hash_fn, num_hash_lookahead_tokens=0):
        return wrap(orig(hash_block_size, caching_hash_fn, num_hash_lookahead_tokens), hash_block_size,
                    num_hash_lookahead_tokens)

    get_request_block_hasher.ink2_hash_reuse = True
    K.get_request_block_hasher = get_request_block_hasher
    core = sys.modules.get("vllm.v1.engine.core")
    if core is not None and hasattr(core, "get_request_block_hasher"):
        core.get_request_block_hasher = get_request_block_hasher
