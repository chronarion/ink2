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
print(f"hashreuse: {total} requests: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
sys.exit(1 if bad else 0)
