"""Test of the conv state's sink pages (ink2/convstate.py, INK2_CONVSTATE_SINKS) on the scheduler's side, no GPU:
a block pool and a conv-state manager as the server builds them; a request's table gets real pages for its step's
tail and the sink pages in turn for every other entry; freeing a range hands back the real pages only; the pool's
prefix-cache reset hands the sinks back for the call and takes the same blocks again.
   In the serving image, with this repository mounted:  python3 -I tools/test_convstate_sinks.py"""
import os
import sys
import types

os.environ["INK2_CONVSTATE"] = "1"
os.environ.setdefault("INK2_CONVSTATE_SINKS", "8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from ink2 import convstate as CS  # noqa: E402

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


K, BS, N = CS._NSINK, 8, 4096
pool = BlockPool(N, False, 64)
free0 = pool.get_num_free_blocks()
spec = CS.ConvStateSpec(block_size=BS, num_kv_heads=8, head_size=2048, dtype=torch.bfloat16, sliding_window=4,
                        tail_tokens=16, max_rollback=7)
mgr = CS.ConvStateManager(spec, block_pool=pool, enable_caching=False, kv_cache_group_id=0, scheduler_block_size=64,
                          max_admission_blocks_per_request=spec.max_admission_blocks_per_request(32768, 1 << 20))
sinks = list(mgr._sinks)
check("the pool gives the manager its sink pages once", len(sinks) == K and all(s.is_null for s in sinks)
      and len({s.block_id for s in sinks}) == K and 0 not in {s.block_id for s in sinks}
      and pool.get_num_free_blocks() == free0 - K and CS._sinks_for(pool) is mgr._sinks,
      f"{K} pages, ids {sorted(s.block_id for s in sinks)}, free blocks {free0} -> {pool.get_num_free_blocks()}")

# a prompt of 3 chunks: every entry below a step's tail is a placeholder, entry i on sink page i mod K
rid, table = "r0", []
mgr.req_to_blocks[rid] = table
CS._CURRENT[0] = types.SimpleNamespace(request_id=rid, num_prompt_tokens=40000, shared_prefix_boundary=0,
                                       num_in_flight_tokens=0)
real_ids, good = [], True
for end in (16384, 32768, 40000):
    prev = len(table)
    new = mgr.allocate_new_blocks(rid, end, end)
    first_tail = max(0, end - spec.tail) // BS
    for i, b in enumerate(new, start=prev):
        if i < first_tail:
            good &= b.is_null and b is sinks[i % K]
        else:
            good &= (not b.is_null) and b.ref_cnt == 1
            real_ids.append(b.block_id)
    good &= len(table) == -(-end // BS)
CS._CURRENT[0] = None
used = [sum(b is s for b in table) for s in sinks]
check("placeholders take the sink pages in turn; a step's tail gets real pages", good and len(set(real_ids)) == len(real_ids)
      and not set(real_ids) & {s.block_id for s in sinks} and max(used) - min(used) <= 3,
      f"{len(table)} entries: {sum(used)} placeholders ({min(used)}-{max(used)} per sink page), {len(real_ids)} real pages; "
      f"free blocks {pool.get_num_free_blocks()}")
check("the pool lost only the real pages", pool.get_num_free_blocks() == free0 - K - len(real_ids))

# freeing a range hands back its real pages; their entries become placeholders
mgr._remove_blocks_in_range(rid, 0, len(table) - 2)
left = [b for b in table if not b.is_null]
check("freeing a range hands back its real pages only", len(left) <= 2 and all(s.is_null and s.ref_cnt == 1 for s in sinks)
      and pool.get_num_free_blocks() == free0 - K - len(left),
      f"{len(left)} real pages left, free blocks {pool.get_num_free_blocks()}")
mgr._remove_blocks_in_range(rid, len(table) - 2, len(table))
table.clear()
mgr.req_to_blocks.pop(rid)
mgr._retired.pop(rid, None)
check("the request gone: all but the sinks are free", pool.get_num_free_blocks() == free0 - K)

# the prefix-cache reset (it runs only while nothing but placeholders is in use): the same sink blocks afterwards
ids = [s.block_id for s in sinks]
res = pool.reset_prefix_cache()
check("the pool's reset keeps the sink pages", res and [s.block_id for s in mgr._sinks] == ids
      and all(s.is_null and s.ref_cnt == 1 for s in mgr._sinks) and pool.get_num_free_blocks() == free0 - K
      and all(pool.blocks[i] is s for i, s in zip(ids, mgr._sinks)), f"reset returned {res}")
got = pool.get_new_blocks(pool.get_num_free_blocks())
check("no sink page is handed out as a real page", not {b.block_id for b in got} & set(ids), f"{len(got)} blocks taken")
print("PASS" if ok else "FAIL")
