"""INK2_HASH_REUSE's test (CPU only, inside the image): the prompt block hashes with reuse equal vLLM's own.

  python3 tools/test_hashreuse.py

vLLM's Request and request_block_hasher (sha256, as the server), block sizes 4 and 16, lookahead 0, 1 and 3 tokens:
conversations whose next prompt extends the last one, prompts that leave it part-way, other conversations in between,
different cache salts and LoRA ids, prompts shorter than the threshold, and decode tokens appended afterwards. Every
request's block hashes must equal those of the plain hasher, and most long ones must have taken hashes over."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vllm import SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name  # noqa: E402
from vllm.v1.core import kv_cache_utils as K  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

import ink2.hashreuse as H  # noqa: E402

fn = get_hash_fn_by_name("sha256")
K.init_none_hash(fn)
H.MIN_TOKENS = 64
rnd = random.Random(5)
bad = total = 0
for block, look in ((4, 0), (4, 1), (16, 0), (4, 3)):
    H.STORE = H.Store(400000)
    plain = K.get_request_block_hasher(block, fn, look)
    ours = H.wrap(K.get_request_block_hasher(block, fn, look), block, look)
    convs = [[rnd.randrange(200000) for _ in range(rnd.randint(50, 3000))] for _ in range(6)]
    for step in range(60):
        c = rnd.randrange(len(convs))
        p = convs[c]
        r = rnd.random()
        if r < 0.6:
            p = p + [rnd.randrange(200000) for _ in range(rnd.randint(0, 800))]     # the conversation goes on
        elif r < 0.8:
            cut = rnd.randint(0, len(p))
            p = p[:cut] + [rnd.randrange(200000) for _ in range(rnd.randint(1, 500))]  # it leaves its last prompt
        else:
            p = [rnd.randrange(200000) for _ in range(rnd.randint(1, 2000))]         # a new conversation
        convs[c] = p
        salt = rnd.choice([None, None, "a", "b"])
        lora = rnd.choice([None, None, LoRARequest("x", 1, "/x"), LoRARequest("y", 2, "/y")])
        sp = SamplingParams(max_tokens=16)
        a = Request(f"a{step}", list(p), sp, None, lora_request=lora, cache_salt=salt, block_hasher=plain)
        b = Request(f"b{step}", list(p), sp, None, lora_request=lora, cache_salt=salt, block_hasher=ours)
        for t in [rnd.randrange(200000) for _ in range(rnd.randint(0, 40))]:          # decode tokens
            a.append_output_token_ids(t)
            b.append_output_token_ids(t)
        total += 1
        if a.block_hashes != b.block_hashes:
            bad += 1
            print("MISMATCH", block, look, step, len(p), len(a.block_hashes), len(b.block_hashes))
    print(f"block {block}, lookahead {look}: hashes taken over {H.STORE.reused} in {H.STORE.hits} prompts")

# Conversations that come back after more than CANDIDATES other long prompts (found by their prefix levels), some
# sharing a system prompt of 2.5K-9K tokens with others: every return must take its own previous prompt's hashes
H.MIN_TOKENS = 2048
for block, look in ((16, 0), (4, 1)):
    H.STORE = H.Store(4000000)
    plain = K.get_request_block_hasher(block, fn, look)
    ours = H.wrap(K.get_request_block_hasher(block, fn, look), block, look)
    systems = [[rnd.randrange(200000) for _ in range(n)] for n in (2500, 9000)]
    convs = [rnd.choice(systems) + [rnd.randrange(200000) for _ in range(rnd.randint(2000, 30000))] for _ in range(14)]
    seen, short = set(), 0
    for step in range(70):
        c = step % len(convs) if step < len(convs) else rnd.randrange(len(convs))   # each one first, then any order
        before = len(convs[c])
        convs[c] = convs[c] + [rnd.randrange(200000) for _ in range(rnd.randint(1, 3000))]
        sp = SamplingParams(max_tokens=16)
        a = Request(f"la{step}", list(convs[c]), sp, None, block_hasher=plain)
        hits = H.STORE.reused
        b = Request(f"lb{step}", list(convs[c]), sp, None, block_hasher=ours)
        total += 1
        if a.block_hashes != b.block_hashes:
            bad += 1
            print("MISMATCH (long)", block, look, step, len(convs[c]))
        if c in seen and H.STORE.reused - hits < (before - look) // block - 1:
            short += 1                  # a return that did not take its previous prompt's hashes over
        seen.add(c)
    print(f"long conversations, block {block}, lookahead {look}: returns short of their previous prompt: {short}")
    bad += short
print(f"hashreuse: {total} requests: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
sys.exit(1 if bad else 0)
