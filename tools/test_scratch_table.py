"""ink2/kv8prompt.py's scratch_table against the host-built table it replaced (no GPU: CPU tensors; runs in the image).

  python3 tools/test_scratch_table.py

Random block tables (decode rows first, then prefill rows), random page ranges per prefill request, all of them or
a subset in the scratch: the table built on the tensor's device must equal the old one, entry for entry."""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ink2.kv8prompt import scratch_table  # noqa: E402


def old(bt, num_decodes, num_reqs, reqs, rows):
    new_rows = np.zeros((num_reqs - num_decodes, bt.shape[1]), dtype=np.int32)
    o = 1
    for i in rows:
        _, _, _, lo, hi = reqs[i]
        new_rows[i, lo:hi] = np.arange(o, o + hi - lo, dtype=np.int32)
        o += hi - lo
    full = bt.clone()
    full[num_decodes:num_reqs] = torch.from_numpy(new_rows)
    return full


rnd = random.Random(3)
bad = 0
for k in range(3000):
    W = rnd.choice([4, 64, 1024, 16384])
    num_decodes = rnd.randint(0, 6)
    num_prefill = rnd.randint(1, 5)
    num_reqs = num_decodes + num_prefill
    extra = rnd.randint(0, 3)                       # rows of the persistent table past num_reqs
    bt = torch.randint(0, 1 << 20, (num_reqs + extra, W), dtype=torch.int32)
    reqs = []
    for _ in range(num_prefill):
        hi = rnd.randint(0, W)
        lo = rnd.randint(0, hi)
        reqs.append((0, 0, 0, lo, hi))
    rows = list(range(num_prefill)) if rnd.random() < 0.7 else [rnd.randrange(num_prefill)]
    a = scratch_table(bt, num_decodes, num_reqs, reqs, rows)
    b = old(bt, num_decodes, num_reqs, reqs, rows)
    if not torch.equal(a, b):
        bad += 1
        print("MISMATCH", W, num_decodes, num_reqs, reqs, rows)
        if bad > 3:
            break
print(f"scratch_table: 3000 random tables: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
sys.exit(1 if bad else 0)
