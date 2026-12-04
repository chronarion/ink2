"""INK2_GROW: a hot part that can grow (the profile without an RTX band; decode-sized calls).

A placement fixes how many of a layer's experts lie in GPU memory, H. With INK2_GROW the hot part's tensors hold S > H
experts, and decode-sized calls (up to 32 rows: the megakernel's) compute the positions below a bound B, H <= B <= S,
from GPU memory and only the ones from B on from Grace memory. B is a word in GPU memory per layer that the routing
kernel reads at every call (mega/route5.cu), so moving it changes no kernel argument, no tensor map and no CUDA graph.

  position p < H        in GPU memory only, as always
  H <= p < S            its bytes lie in Grace memory at index p - H of the Grace part, as always (the master), and
                        slot p of the hot part's tensors can hold a copy of them
  promote [B, B')       copy the masters of those positions into their slots, then raise the word to B'
  demote to B' < B      lower the word; nothing is copied back (the masters never left)
  p >= S                in Grace memory only

Every other call (prompt chunks, calls of more than 32 rows) keeps the placement's split: positions [0, H) from GPU
memory, [H, 384) from the masters. An expert's row is the same bits wherever its weights are read from and each
token's 8 rows are added in one order (the megakernel's combine), so the output does not depend on B.

Where the copies and the word are issued decides what a call may see: the word is written on the forward's stream
between two forwards, and only over positions whose copy is complete, so a call never computes from a half-written
slot. The expert set that follows the text (ink2/follow.py) trades experts between positions below B and positions
from B on; when the position below B is one with a master (p >= H), the swap also writes the incoming expert's bytes
to that master, so masters and slots never disagree.

Moving the bound while the server runs (the pager, tick()): before every forward, on the forward's thread,
  1. a promotion whose copy is complete raises its layer's word;
  2. a layer whose target lies below its bound gets its word lowered (at once: nothing waits for a demotion);
  3. layers below their target get the next copy, at most INK2_GROW_STEP experts per forward in all, on a side
     stream behind everything the forward's stream has issued (a swap may just have written those masters). The
     copy is decided here and started behind this forward's own pass through the model (issue(), from the runner's
     sample_tokens): it then runs beside sampling and drafting, which read no experts from Grace memory, instead of
     beside the first layers of the forward, whose expert kernels share the link with it (the decode step's free
     link window, DESIGN2.md 1.1). If no sample_tokens follows, the next tick starts it.
A slot whose copy is decided or in flight is neither read (the word is below it) nor traded by the follow rule
(busy()).

  INK2_GROW          a placement file (JSON, the format of INK2_PLACEMENT, the same order of experts): its "hot"
                     counts are the S of each layer; or a number: S = H + that many experts on every layer
  INK2_GROW_BOUND    where B starts: full (default: every slot is filled while the model loads), none (B = H), or a
                     number of experts above H
  INK2_GROW_TARGET   where the pager takes the bounds after the start: full, or a number of experts above H (default:
                     they stay where INK2_GROW_BOUND put them, until target() is called)
  INK2_GROW_STEP     experts whose copies may start per forward, over all layers (16: 0.28 GB of NVFP4 experts, under
                     a millisecond of the link)
  INK2_GROW_STORM    (test) before every forward that many layers get a random target between H and S
  INK2_GROW_HOLD     no copy starts before a forward of this many tokens or more (8192: a prompt chunk keeps the link
                     busy, and a copy beside it would queue behind the staged copies)
  INK2_GROW_ISSUE    tail (default): copies start behind the forward's own pass (above); start: at once, behind
                     everything issued so far (they then run beside the forward's first layers)

With INK2_GROW_VMEM=1 the slots behind H have device memory only while they are needed (ink2/vmem.py), and with
INK2_GROW_POOL=1 that memory is the KV cache's (ink2/pool.py): the pool says how many bytes are lent (set_budget),
the growth steps of all layers are ranked once by the routing counts behind the placement (rows served per byte,
_order()), the targets are the steps that fit the budget, and when the pool takes memory back the least valuable
steps go first (shrink_to()).
"""
import json
import os
import sys
import time

import torch

_E = os.environ.get
SPEC = _E("INK2_GROW", "")
ENABLE = bool(SPEC) and SPEC != "0"
BOUND0 = _E("INK2_GROW_BOUND", "full")
TARGET0 = _E("INK2_GROW_TARGET", "")
LOG_TICKS = int(_E("INK2_GROW_LOG", "4096"))
CHUNK = 16                      # experts per copy
# INK2_GROW_VMEM=1: the slots behind the placement's count get device memory only when they are needed (ink2/vmem.py:
# reservations with a committed prefix) and give it back when the bound falls; 0: allocated in full at load
VMEM = _E("INK2_GROW_VMEM", "0") == "1"
# with VMEM: device memory a commit must leave free (GiB)
FREE_GB = float(_E("INK2_GROW_FREE_GB", "4.0"))
STEP = int(_E("INK2_GROW_STEP", "16"))
STORM = int(_E("INK2_GROW_STORM", "0"))
HOLD = int(_E("INK2_GROW_HOLD", "8192"))
ISSUE = _E("INK2_GROW_ISSUE", "tail")
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
_LOG = lambda m: sys.stderr.write(f"INK2_GROW {m}\n")
_S = {"spec": None, "words": None, "layers": {}, "scratch": {}, "said": False, "side": None, "rng": None, "next": 0,
      "pending": [],                # layers whose copy tick() decided and issue() has not started
      "dirty": True,                # something may be left to do (a target moved, a copy or a release is pending)
      "stats": [0, 0, 0, 0],        # promotions committed, experts promoted, demotions, experts demoted
      "bytes": 0, "short": 0}       # device memory committed behind the placements now; commits put off for lack of it


def _spec():
    if _S["spec"] is None:
        if SPEC.isdigit():
            _S["spec"] = int(SPEC)
        else:
            _S["spec"] = json.load(open(SPEC))
            _LOG(f"capacities from {SPEC}")
    return _S["spec"]


def capacity(layer, H, E, nvfp4):
    """how many experts the hot part's tensors of this layer hold (0: it does not grow)"""
    if not ENABLE or not 0 < H < E:
        return 0
    from ink2 import mega as _mega
    if not (nvfp4 or _mega.MXFP8):
        return 0                                    # (a layer without a megakernel has nothing that reads the bound)
    spec = _spec()
    if isinstance(spec, int):
        cap = H + spec
    else:
        cap = int(spec["hot"].get(str(layer), H))
        order = spec.get("layers", {}).get(str(layer))
        from ink2 import split as _split
        mine = _split._placement()["layers"].get(str(layer))
        if order is not None and mine is not None and order != mine:
            raise RuntimeError(f"INK2_GROW: {SPEC} orders layer {layer}'s experts differently from the placement "
                               f"(INK2_PLACEMENT): the two files must come from the same counts")
    return max(H, min(cap, E))


def _words(device):
    if _S["words"] is None:
        _S["words"] = torch.zeros(64, dtype=torch.int32, device=device)
    return _S["words"]


def _scratch(like, n):
    """scale bytes of up to CHUNK experts, kept (nothing is allocated when a copy is issued, but the first with the pool)"""
    key = (like.dtype, tuple(like.shape[1:]), like.device)
    t = _S["scratch"].get(key)
    if t is None:
        t = _S["scratch"][key] = torch.empty((CHUNK, *like.shape[1:]), dtype=like.dtype, device=like.device)
    return t[:n]


class LayerGrow:
    """one layer's growing hot part: the bound word, the copies"""

    def __init__(self, layer, ex):
        self.layer, self.ex = layer, ex
        hot = ex.hot
        self.H, self.S = hot.n, hot.cap
        assert self.H < self.S <= ex.E and ex.cold.n >= self.S - self.H
        dev = hot.expert_bounds.device
        self.word = _words(dev)[layer:layer + 1]
        self.word.fill_(self.H)
        self.bound = self.H                         # what the word holds (the forward's thread writes both)
        self.target = self.H                        # where the pager takes the bound (tick())
        self.flight = None                          # (lo, hi, event): a promotion whose copy is not known complete
        self.backed = self.S if not hot.tails else self.H   # slots [0, backed) have device memory
        self.leaving = None                         # event behind the word that left slots [bound, backed) unread
        hot.bound = self.word
        if not _pool_enabled():                     # the scratch of the coded scales, now (with the pool: at the first
            for name in ("w13", "w2"):              # copy, from the bytes the KV cache has lent)
                if hot.sf6[name]:
                    _scratch(getattr(hot, f"{name}_weight_scale"), 1)

    def need(self, hi):
        """bytes of device memory a commit up to slot hi would map"""
        return sum(buf.need(hi * per) for buf, per in self.ex.hot.tails.values())

    def commit(self, hi):
        """device memory under the slots up to hi (driver calls: they do not wait for the GPU); returns the bytes"""
        n = sum(buf.commit_to(hi * per) for buf, per in self.ex.hot.tails.values())
        if n and _trace() and _S["said"]:
            _LOG(f"trace: layer {self.layer} committed to slot {hi} (+{n} bytes); bound {self.bound}")
        self.backed = max(self.backed, int(hi))
        return n

    def release(self, lo):
        """the device memory behind slot lo goes back (whole commit steps). The caller has made sure that no kernel
        and no copy can touch those slots any more: the word is at or below lo, every forward issued before the word
        moved has completed, and no promotion is in flight. Returns the bytes."""
        assert self.bound <= lo and (self.flight is None or (self.flight[2] is not None and self.flight[2].query()))
        n = sum(buf.release_to(lo * per) for buf, per in self.ex.hot.tails.values())
        if _trace():
            _LOG(f"trace: layer {self.layer} released from slot {lo} ({n} bytes); bound {self.bound}, backed {self.backed}")
        if self.ex.hot.tails:
            self.backed = min(self.backed, max(int(lo), min(buf.committed // per for buf, per in self.ex.hot.tails.values())))
        return n

    def promote(self, lo, hi):
        """the masters of positions [lo, hi) into their slots of the hot part's tensors, on the current stream (the
        weights and scale bytes by the copy engines from registered host memory; coded scales through a scratch and
        the pack kernel). The slots are not read before set() says so."""
        ex, H = self.ex, self.H
        hot, cold = ex.hot, ex.cold
        assert H <= lo <= hi <= self.S, (H, lo, hi, self.S)
        assert hi <= self.backed, "INK2_GROW: a promotion into slots without device memory"
        for a in range(lo, hi, CHUNK):
            b = min(a + CHUNK, hi)
            for name in _WEIGHTS:
                src = cold._host[name][a - H:b - H]
                proj = name.split("_")[0]
                if name.endswith("weight_scale") and hot.sf6[proj]:
                    tmp = _scratch(getattr(hot, name), b - a)
                    tmp.copy_(src, non_blocking=True)
                    hot.store_scales(proj, a, b, tmp)
                else:
                    hot.whole(name)[a:b].copy_(src, non_blocking=True)
        if hot.nvfp4 and hi > lo:
            for proj in ("w13", "w2"):
                amax = getattr(cold, f"{proj}_weight_amax")[lo - H:hi - H]
                hot.whole(f"{proj}_weight_amax")[lo:hi].copy_(amax)
                if hot.sf6[proj]:                   # the megakernel path's amax of a coded tensor: times 2^8
                    torch.mul(amax, 256.0, out=hot.whole(f"{proj}_amax6")[lo:hi])

    def set(self, bound):
        """the bound, in stream order on the current stream (the forward's, between two forwards): from the next call
        on, positions below it are computed from GPU memory"""
        bound = int(bound)
        assert self.H <= bound <= self.S, (self.H, bound, self.S)
        assert bound <= self.backed, f"INK2_GROW: layer {self.layer}'s bound {bound} above its slots with memory ({self.backed})"
        assert not torch.cuda.is_current_stream_capturing(), "INK2_GROW: the bound moved inside a CUDA graph capture"
        self.word.fill_(bound)
        self.bound = bound
        from ink2.follow import FOLLOW
        if FOLLOW is not None:
            FOLLOW.bound(self.layer, bound)

    def fill(self):
        """while the model loads (the weights are in place): the slots up to the first bound"""
        if _pool_enabled():
            target = self.H                         # (the memory comes from the KV cache, later)
        elif BOUND0 == "full":
            target = self.S
        elif BOUND0 == "none":
            target = self.H
        else:
            target = min(self.S, self.H + int(BOUND0))
        _S["bytes"] += self.commit(target)
        self.promote(self.H, target)
        self.set(target)
        self.target = target
        if _trace():
            hot = self.ex.hot
            _LOG(f"trace: layer {self.layer} H {self.H} S {self.S}: " + "; ".join(
                f"{name} 0x{buf.base:x} + 0x{buf.reserved:x}, {per} bytes per expert, committed 0x{buf.committed:x}"
                for name, (buf, per) in sorted(hot.tails.items())))
        if TARGET0 and not _pool_enabled():
            self.target = self.S if TARGET0 == "full" else min(self.S, self.H + int(TARGET0))
        if not _S["said"]:
            _S["said"] = True
            ls = _S["layers"].values()
            per = sum((g.S - g.H) * g.expert_bytes() for g in ls) / 2 ** 30
            _LOG(f"{len(_S['layers'])} layers can grow: {sum(g.S - g.H for g in ls)} slots beyond the placement "
                 f"({per:.1f} GiB), bound at the start: {BOUND0}")

    def expert_bytes(self):
        hot = self.ex.hot
        return sum(hot.whole(n)[0].numel() * hot.whole(n).element_size()
                   for n in ("w13_weight", "w2_weight")) + sum(hot.mega_scale_tensor(p)[0].numel() for p in ("w13", "w2"))


def _trace():
    return _E("INK2_GROW_POOL_TRACE", "0") == "1"


def attach(layer, ex):
    g = _S["layers"][layer] = LayerGrow(layer, ex)
    return g


def layers():
    return _S["layers"]


def _side():
    """the copies' own stream (nothing is allocated on it)"""
    if _S["side"] is None:
        _S["side"] = torch.cuda.Stream()
    return _S["side"]


def busy(layer):
    """positions [lo, hi) of this layer whose promotion is decided or in flight: their masters must not change
    (ink2/follow.py leaves them out of its swaps), or None"""
    g = _S["layers"].get(layer)
    return None if g is None or g.flight is None else g.flight[:2]


def target(layer, bound):
    """where the pager should take a layer's bound (any thread's wish; the forward's thread acts on it in tick())"""
    g = _S["layers"][layer]
    g.target = max(g.H, min(int(bound), g.S))
    _S["dirty"] = True


def tick(tokens=0, hold=False):
    """before a forward, on its thread and stream: commit, demote, start copies. hold: start none (a prompt chunk is
    about to keep the link busy)."""
    ls = _S["layers"]
    if not ls:
        return
    _S["main"] = torch.cuda.current_stream()
    if _S["pending"]:                                       # (decided at the last tick, never started: start now)
        issue()
    hold = hold or (HOLD > 0 and tokens >= HOLD)
    if "budget" in _S:
        _order()
        if _S.pop("retarget", False):
            set_budget(_S["budget"])
    if STORM:
        _storm()
    _S["ticks"] = _S.get("ticks", 0) + 1
    if _S["ticks"] % LOG_TICKS == 0 or _S["ticks"] == 64:
        _LOG(f"tick {_S['ticks']}: {report()}")
    if not _S["dirty"]:                                     # every bound at its target, nothing in flight or leaving
        return
    st = _S["stats"]
    for g in ls.values():
        f = g.flight
        if f is not None and f[2] is not None and f[2].query():
            g.flight = None
            up = min(f[1], g.target, g.backed)
            if f[0] == g.bound and up > g.bound:            # (a bound that fell meanwhile leaves the copy unused)
                st[0] += 1
                st[1] += up - g.bound
                g.set(up)
        if g.target < g.bound:
            st[2] += 1
            st[3] += g.bound - g.target
            g.set(g.target)
            if g.ex.hot.tails:                              # its memory goes back once this word has passed
                g.leaving = torch.cuda.Event()
                g.leaving.record(torch.cuda.current_stream())
        if g.leaving is not None and (g.flight is None or (g.flight[2] is not None and g.flight[2].query())) \
                and g.leaving.query():
            g.leaving = None
            if g.backed > g.bound:
                _S["bytes"] -= g.release(max(g.bound, g.target))
    if hold or STEP <= 0:
        _S["dirty"] = _busy(ls)
        return
    budget, order, n, start = STEP, sorted(ls), len(ls), _S["next"]
    main = torch.cuda.current_stream()
    for i in range(n):                                      # round robin over the layers, where the last tick stopped
        if budget <= 0:
            break
        g = ls[order[(start + i) % n]]
        if g.flight is not None or g.bound >= g.target:
            continue
        lo = g.bound
        hi = min(g.target, lo + min(CHUNK, budget))
        if hi > g.backed:                                   # device memory first, if the GPU has it to spare
            if g.leaving is not None:
                continue                                    # (a release of these slots is pending: let it pass)
            need = g.need(hi)
            pool = _pool()
            if pool is not None:                            # the KV cache's memory: never more than it has lent
                if _S["bytes"] + need > pool.lent_bytes():
                    _S["short"] += 1
                    continue
            elif torch.cuda.mem_get_info(main.device if hasattr(main, "device") else None)[0] - need < FREE_GB * 2 ** 30:
                _S["short"] += 1
                break
            _S["bytes"] += g.commit(hi)
        g.flight = (lo, hi, None)                           # decided; issue() starts the copy
        _S["pending"].append(g)
        budget -= hi - lo
        _S["next"] = (start + i + 1) % n
    if ISSUE != "tail":
        issue()
    _S["dirty"] = _busy(ls)


def _busy(ls):
    """whether a later tick has anything to do"""
    return any(g.flight is not None or g.leaving is not None or g.target != g.bound for g in ls.values())


def issue():
    """start the copies tick() decided, on the side stream behind everything the forward's stream has been given so
    far: called from the runner's sample_tokens, right behind the step's pass through the model (or by the next
    tick, if no sample_tokens came)"""
    pend = _S["pending"]
    if not pend:
        return
    side = _side()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for g in pend:
            lo, hi, _ = g.flight
            g.promote(lo, hi)
            ev = torch.cuda.Event()
            ev.record(side)
            g.flight = (lo, hi, ev)
    pend.clear()


def _sync(x):
    """x.synchronize() (an event or a stream), its time counted in _S["sync_s"]: the part of a take-back that is the
    GPU finishing work it was given anyway, not latency the take-back adds"""
    t = time.perf_counter()
    x.synchronize()
    _S["sync_s"] = _S.get("sync_s", 0.0) + time.perf_counter() - t


def _settle(g):
    """a layer's promotion is done with: a decided copy that was not started is dropped, a started one awaited"""
    f = g.flight
    if f is None:
        return
    if f[2] is None:
        _S["pending"].remove(g)
        g.flight = None
    else:
        _sync(f[2])


def _storm():
    """test only: random targets, so that bounds rise and fall under the forwards"""
    import numpy as np
    if _S["rng"] is None:
        _S["rng"] = np.random.default_rng(1)
    rng, ls = _S["rng"], _S["layers"]
    keys = sorted(ls)
    for _ in range(STORM):
        g = ls[keys[int(rng.integers(0, len(keys)))]]
        g.target = int(rng.integers(g.H, g.S + 1))
    _S["dirty"] = True


def report():
    st = _S["stats"]
    ls = _S["layers"].values()
    return (f"bounds {sum(g.bound - g.H for g in ls)} of {sum(g.S - g.H for g in ls)} slots in use; {st[0]} promotions "
            f"({st[1]} experts), {st[2]} demotions ({st[3]} experts)"
            + (f"; {_S['bytes'] / 2 ** 30:.2f} GiB committed behind the placements, {_S['short']} commits put off"
               if VMEM else ""))


# ---- the KV cache's memory (ink2/pool.py)
def _pool_enabled():
    from ink2 import pool
    return pool.POOL is not None and VMEM


def _pool():
    from ink2 import pool
    p = pool.POOL
    return p if (p is not None and p.active and VMEM) else None


def main_stream():
    """the forward's stream, as the last tick saw it (None before the first)"""
    return _S.get("main")


def _order():
    """every layer's growth steps of CHUNK experts in the order they are worth their memory: (layer, hi, bytes), the
    most rows served per byte first, a layer's steps in their own order. The rows come from the routing counts behind
    the placement (the follow rule's prior, by position); without them the layers take turns."""
    from ink2.follow import FOLLOW
    armed = FOLLOW is not None and FOLLOW.armed
    if _S.get("order") is None or _S.get("order_armed") != armed:
        import heapq
        ls = _S["layers"]
        prior = FOLLOW.prior if armed else None

        def step(l, lo):
            g = ls[l]
            hi = min(lo + CHUNK, g.S)
            nbytes = (hi - lo) * g.expert_bytes()
            rows = float(prior[l, lo:hi].sum()) if prior is not None else 1.0 / (1 + lo - g.H)
            return (-rows / nbytes, l, hi, nbytes)
        heap = [step(l, g.H) for l, g in ls.items() if g.S > g.H]
        heapq.heapify(heap)
        order = []
        while heap:
            _, l, hi, nbytes = heapq.heappop(heap)
            order.append((l, hi, nbytes))
            if hi < ls[l].S:
                heapq.heappush(heap, step(l, hi))
        if _S.get("order") is not None:
            _S["retarget"] = True                   # (the order changed under a budget: its targets are set again)
        _S["order"], _S["order_armed"] = order, armed
        _S["order_bytes"] = sum(n for _, _, n in order) * 1.02
    return _S["order"]


def set_budget(budget):
    """the bytes the hot parts may have committed behind the placements: targets = the first steps of the order
    that fit (with 2% for the granules a commit rounds up to)"""
    ls = _S["layers"]
    tgt = {l: g.H for l, g in ls.items()}
    used, taken = 0.0, 0
    for l, hi, nbytes in _order():
        if used + nbytes * 1.02 > budget:
            break
        used += nbytes * 1.02
        tgt[l] = hi
        taken += 1
    for l, g in ls.items():
        g.target = tgt[l]
    _S["taken"], _S["budget"] = taken, budget
    _S["dirty"] = True


def wants_units(budget, unit):
    """how many more units of `unit` bytes the steps that do not fit `budget` could use"""
    _order()
    short = _S["order_bytes"] - budget
    return int(-(-short // unit)) if short > 0 else 0


def shrink_to(budget, main):
    """the pool takes memory back, now: the bounds fall to the steps that fit `budget`, every forward that was issued
    before the words and every copy in flight is awaited, and the memory behind the new bounds is released. Returns
    whether the committed bytes fit."""
    ls, st = _S["layers"], _S["stats"]

    def lower():
        moved = False
        with torch.cuda.stream(main):
            for g in ls.values():
                if g.target < g.bound:
                    st[2] += 1
                    st[3] += g.bound - g.target
                    g.set(g.target)
                    moved = True
            ev = torch.cuda.Event()
            ev.record(main)
        _sync(ev)
        for g in ls.values():
            _settle(g)                              # (a copy into slots that may be about to lose their memory)
            g.leaving = None
            keep = max(g.bound, g.target)
            if g.flight is not None and g.flight[1] > keep:
                g.flight = None                     # (its slots go: the copy must never raise the bound over them)
            if g.backed > keep:
                _S["bytes"] -= g.release(keep)
        return moved

    set_budget(budget)
    lower()
    while _S["bytes"] > budget and _S.get("taken", 0) > 0:      # (the estimate was short: one more step goes)
        order = _order()
        _S["taken"] -= 1
        l, hi, _ = order[_S["taken"]]
        g = ls[l]
        g.target = max(g.H, min(g.target, hi - CHUNK if hi - CHUNK >= g.H else g.H))
        lower()
    if budget <= 0 and _S["bytes"] == 0:            # (everything went back: so does the scratch; no copy is in flight)
        _S["scratch"].clear()
    return _S["bytes"] <= budget
