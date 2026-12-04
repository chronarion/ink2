"""Hot experts that follow the text (decode), with guarantees.

A fixed placement ranks experts on a general corpus; one conversation routes more narrowly. Every 8 steps the routing
counts (filled by the combine kernel, combine2.py, at no extra launch) update two decayed rates per expert (fast: 128
counted steps, medium: 1,024), with the corpus counts behind the placement as 128 steps of pseudo-counts. A Grace
expert replaces a GPU-memory one only if, with margins in standard errors, the rows it would serve from GPU memory over
a horizon (512 / 4,096 steps) exceed twice the swap's own cost in expert reads. The corpus-top H - 128 experts of each
layer are never evicted; promoted / evicted experts stay put for 128 / 256 steps; at most 4 swaps per tick. Every swap
is scored from the counters afterwards (ledger); swaps that do not pay raise the margin (governor). A log line every 256
ticks compares the rows read outside GPU memory with what the boot placement would have read on the same rows.

A swap exchanges two experts' weights (three block copies per tensor on the forward's own stream: Grace -> HBM scratch,
HBM -> Grace, scratch -> HBM) and the two gate rows / bias entries, so the routing stays the same function of the input
and every tensor keeps its address (no graph is invalidated); with the single combine the outputs are bit-identical
whatever the placement. A swap that fails half way stops the server.

A hot part that can grow (ink2/grow.py): H here is the layer's bound, the positions decode steps compute from GPU
memory now, and it moves (bound()). A position below it that lies behind the placement's own count keeps a master in
Grace memory, which prompt chunks read; a swap that brings an expert into such a slot writes it to that master too (a
fourth copy, GPU memory -> Grace, the direction nothing else uses).

Three tiers with the exact RTX band (ink2/band4.py; INK2_FOLLOW_BAND = b > 0, default 0 = band experts stay put): a row
the band serves costs b of a row read from Grace memory (0.25: about 12 us against 52 us per expert). route3 counts
the band's rows per position; the rates of experts outside GPU memory are kept in Grace reads (rows read from Grace
memory + b x rows the band served), so one rule ranks band and Grace experts: a band expert is promoted when the reads
it saves at b per row pay for the swap, which takes about 1 / b times the rows a Grace expert needs, and the evicted
expert's rows are charged what a row costs at a band position. The evicted expert takes the band position: its bytes
go to the RTX first (band4.prepare: one copy on the forward's stream, the rest on the RTX's) and the swap is applied at
a later tick, once they are complete there (band4.commit, then the usual exchange), so the band never computes with a
half-written expert and the three places of an expert (gate row, weights, RTX bytes) change between the same two
forwards. One band swap per layer can be in preparation; band swaps count in the swaps per tick. Only on layers where
the RTX forms the same sums as the GB300 (NVFP4): elsewhere an expert's result would depend on its tier.
  INK2_FOLLOW (default 1), INK2_FOLLOW_PRIOR (routing counts json; default: the placement's corpus counts),
  INK2_FOLLOW_PERIOD 8, _SWAPS 4, _TAU_F 128, _TAU_M 1024, _Z 2.0, _KAPPA 128, _TH 512, _TM 4096, _MARGIN 2, _PMAX 128,
  _GRACE 128, _GRACE_OUT 256, _COST_NV 5.8, _COST_MX 4.1 (reads per swap), _SELFTEST=1 (log the swap cost at arm time),
  _STORM n (test only: n random swaps per layer before every step, and a random band swap per step),
  INK2_FOLLOW_BAND b (0), _COST_BAND 3 (reads a band swap takes on top of _COST_*: the copy towards the RTX and the
  wait for its tables)"""
import json
import math
import os
import sys

import numpy as np
import torch

_E = os.environ.get
# off with an int4 Grace tail (INK2_GRACE=int4): the cores hold their own int4 copy of each tail expert, which a hot <-> tail
# swap of the native weights would not follow
ENABLE = _E("INK2_FOLLOW", "1") == "1" and _E("INK2_GRACE", "") != "int4"
PERIOD = int(_E("INK2_FOLLOW_PERIOD", "8"))
SWAPS = int(_E("INK2_FOLLOW_SWAPS", "4"))
TAU_F = float(_E("INK2_FOLLOW_TAU_F", "128"))
TAU_M = float(_E("INK2_FOLLOW_TAU_M", "1024"))
Z = float(_E("INK2_FOLLOW_Z", "2.0"))
KAPPA = float(_E("INK2_FOLLOW_KAPPA", "128"))
TH = float(_E("INK2_FOLLOW_TH", "512"))
TM = float(_E("INK2_FOLLOW_TM", "4096"))
MARGIN = float(_E("INK2_FOLLOW_MARGIN", "2"))
PMAX = int(_E("INK2_FOLLOW_PMAX", "128"))
GRACE = int(_E("INK2_FOLLOW_GRACE", "128"))
GRACE_OUT = int(_E("INK2_FOLLOW_GRACE_OUT", "256"))
COST = (float(_E("INK2_FOLLOW_COST_NV", "5.8")), float(_E("INK2_FOLLOW_COST_MX", "4.1")))
STORM = int(_E("INK2_FOLLOW_STORM", "0"))
SELFTEST = _E("INK2_FOLLOW_SELFTEST", "0") == "1"
PRIOR = _E("INK2_FOLLOW_PRIOR", "")
BAND = min(max(float(_E("INK2_FOLLOW_BAND", "0") or 0), 0.0), 1.0)      # a band row in Grace reads; 0: no band swaps
COST_BAND = float(_E("INK2_FOLLOW_COST_BAND", "3"))
COUNT_MAX = int(_E("INK2_COUNT_MAX", "64"))
LOG_TICKS = int(_E("INK2_FOLLOW_LOG", "256"))
_LOG = lambda m: sys.stderr.write(f"INK2_FOLLOW {m}\n")
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _pinned(shape):
    return torch.zeros(shape, dtype=torch.int64, pin_memory=True)


def _event():
    return torch.cuda.Event()


class Follow:
    def __init__(self):
        self.moes = {}
        self.acc = None                 # [L, E] int64 on the GPU, rows per position (filled by the combine kernel)
        self.accb = None                # [L, E] int64: rows the exact RTX band served, per position (filled by route3)
        self.armed = False
        self.dead = False
        self.step = 0                   # every execute_model call with tokens
        self.counted = 0                # calls of <= COUNT_MAX tokens since the last tick (the ones the counters see)
        self.pending = []               # counted steps of the periods whose snapshots are still in flight
        self.grow = None                # ink2/grow.py, when a layer's hot part can grow (arm())

    # ---- registration (unchanged interface)
    def counter(self, layer, num_layers, E, device, band=False):
        if band:
            if self.accb is None:
                self.accb = torch.zeros((num_layers, E), dtype=torch.int64, device=device)
            return self.accb[layer]
        if self.acc is None:
            self.acc = torch.zeros((num_layers, E), dtype=torch.int64, device=device)
        return self.acc[layer]

    @staticmethod
    def band_promotion(band):
        """this layer's band can trade experts with GPU memory: the exact band on a layer where the RTX computes the
        same bits as the GB300 (band4.py: movable, a spare slot), with INK2_FOLLOW_BAND"""
        return BAND > 0.0 and bool(getattr(band, "movable", False))

    def register(self, layer, moe):
        self.moes[layer] = moe

    # ---- arming: first real request
    def arm(self):
        L, E = self.acc.shape
        layers = sorted(self.moes)
        assert layers == list(range(L))
        ex0 = [self.moes[l].experts for l in layers]
        # positions below H are in GPU memory for decode steps: the placement's count, or a growing part's bound
        self.H = np.array([ex.grow.bound if getattr(ex, "grow", None) is not None else ex.H for ex in ex0])
        self.grow = None
        if any(getattr(ex, "grow", None) is not None for ex in ex0):
            from ink2 import grow as _grow
            self.grow = _grow
        # experts in an RTX band (positions [H, H + W)) never move, and candidates come from the tail only, unless the
        # band can take another expert (the exact band, ink2/band4.py): then they are candidates at the band's cost
        self.Wb = np.array([getattr(ex, "W", 0) for ex in ex0])
        self.bandx = [ex.band if self.band_promotion(getattr(ex, "band", None)) else None for ex in ex0]
        self.pend = {}          # layer -> (hot slot, band position, cost of a band row then, scored): prepared swaps
        self.wb = BAND                                      # what a row at a band position costs now, in Grace reads
        self.bswaps = 0
        self.nbytes = np.array([sum(getattr(ex.hot, n)[0].numel() * getattr(ex.hot, n).element_size() for n in _WEIGHTS)
                                if ex.H else 0 for ex in ex0], dtype=np.float64)
        self.cost = np.array([COST[0] if ex.nvfp4 else COST[1] for ex in ex0])
        self.rank0 = np.tile(np.arange(E), (L, 1))          # boot rank of the expert at each position
        self.pos0 = np.tile(np.arange(E), (L, 1))           # position of each boot rank
        self.f = np.zeros((L, E)); self.m = np.zeros((L, E))
        self.ef = 0.0; self.em = 0.0                        # counted steps behind the two rates
        self.born = np.full((L, E), -10 ** 9, dtype=np.int64); self.gone = self.born.copy()
        self.prior = np.zeros((L, E))                       # rows per decode row, by position
        if PRIOR:
            c = json.load(open(PRIOR))
            for l in layers:
                row = np.array(c[str(l)], dtype=np.float64)
                self.prior[l] = (row / max(row.sum() / 8.0, 1.0))[ex0[l].perm.numpy()]
        else:
            _LOG("no INK2_FOLLOW_PRIOR: evidence only (KAPPA has no effect)")
        self.prev = self.prevb = None
        self.host = _pinned((L, E))
        self.hostb = _pinned((L, E)) if self.accb is not None else None
        self.event = _event()
        self.margin = MARGIN; self.ema = 0.0; self.closed = 0; self.paid = 0; self.net = 0.0; self.since = 0
        self.ledger = []                # [layer, rank_in, rank_out, step, base_in, base_out, weight_in, cost]
        self.swaps = 0; self.ticks = 0
        # rows, rows outside GPU memory now, the same under the boot placement, steps, rows on the RTX band (x bytes)
        self.stat = np.zeros(5)
        self.rng = np.random.default_rng(0)
        # scratch for one expert of every tensor shape, allocated now: a swap must not be able to fail half way
        self.tmp, self.tmp2, self.sf6_bad = {}, {}, None
        for l in layers:
            hot = ex0[l].hot
            if not hot.n:
                continue
            for n in _WEIGHTS:
                t = getattr(hot, n)[0]
                self.tmp.setdefault((t.dtype, tuple(t.shape)), torch.empty_like(t))
                if n.endswith("weight_scale") and hot.sf6[n.split("_")[0]]:      # 6-bit scale codes: a second scratch
                    self.tmp2.setdefault((t.dtype, tuple(t.shape)), torch.empty_like(t))
                    if self.sf6_bad is None:
                        self.sf6_bad = torch.zeros(1, dtype=torch.int32, device=t.device)
        self.acc.zero_()
        if self.accb is not None:
            self.accb.zero_()
        self.stream = torch.cuda.current_stream()
        self.armed = True
        try:        # what each GPU holds once the server is warm (kernel code and graphs are outside the allocator)
            for d in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(d)
                held, used = torch.cuda.memory_reserved(d) / 2 ** 20, torch.cuda.memory_allocated(d) / 2 ** 20
                _LOG(f"memory at the first request: GPU {d} {(total - free) / 2 ** 20:.0f} MiB in use, the tensor "
                     f"allocator holds {held:.0f} MiB ({used:.0f} in tensors)")
        except Exception as e:  # noqa: BLE001
            _LOG(f"memory report failed: {e!r}")
        if SELFTEST:
            t = self.selftest()
            _LOG("selftest: stream time per swap " + ", ".join(f"layer {k} {v * 1e6:.0f} us" for k, v in t.items()))
        _LOG(f"armed: period {PERIOD}, {SWAPS} swaps per tick, tau {TAU_F:.0f}/{TAU_M:.0f}, z {Z}, kappa {KAPPA:.0f}, "
             f"horizons {TH:.0f}/{TM:.0f}, margin {MARGIN}, pool {PMAX}, cost {COST} reads"
             + (f"; band experts of {sum(b is not None for b in self.bandx)} layers can be promoted, a band row = "
                f"{BAND} reads" if any(b is not None for b in self.bandx) else ""))

    def bound(self, layer, bound):
        """a growing hot part's bound moved (ink2/grow.py, on the forward's thread): candidates follow it"""
        if self.armed:
            self.H[layer] = bound

    # ---- the swap: stream-ordered on the forward's stream, between forwards; no host->device copies
    def _swap(self, layer, s, c):
        moe = self.moes[layer]; ex = moe.experts
        hot, cold, H = ex.hot, ex.cold, ex.H                # (H: the placement's count, where the Grace part begins)
        j = c - H
        # a slot behind the placement's count (a growing hot part, ink2/grow.py) has a master in the Grace part, which
        # prompt chunks read: the incoming expert's bytes go there too
        m = s - H if s >= H else None
        try:
            for name in _WEIGHTS:
                g_host = cold._host[name][j]
                proj = name.split("_")[0]
                if name.endswith("weight_scale") and hot.sf6[proj]:
                    # 6-bit scale codes in GPU memory (ink2/sf6.py), bytes in Grace memory: the same three moves, the
                    # two that touch the codes as the unpack and the pack kernel
                    key = (g_host.dtype, tuple(g_host.shape))
                    tmp, tmp2, code = self.tmp[key], self.tmp2[key], hot.whole(f"{proj}_scale6")[s]
                    tmp.copy_(g_host, non_blocking=True)    # Grace -> scratch
                    hot._sf6_k.unpack(tmp2, code)           # GPU memory (codes) -> bytes
                    g_host.copy_(tmp2, non_blocking=True)   # -> Grace
                    hot._sf6_k.pack(code, tmp, self.sf6_bad)  # scratch -> GPU memory (codes)
                    if m is not None:
                        cold._host[name][m].copy_(tmp, non_blocking=True)   # scratch -> the slot's master
                    continue
                h = hot.whole(name)[s]
                tmp = self.tmp[(h.dtype, tuple(h.shape))]
                tmp.copy_(g_host, non_blocking=True)        # Grace -> scratch (copy engine, registered memory)
                g_host.copy_(h, non_blocking=True)          # GPU memory -> Grace
                h.copy_(tmp, non_blocking=True)             # scratch -> GPU memory
                if m is not None:
                    cold._host[name][m].copy_(tmp, non_blocking=True)       # scratch -> the slot's master
            if ex.nvfp4:
                for name in ("w13_weight_amax", "w2_weight_amax"):
                    a, b = hot.whole(name), getattr(cold, name)
                    t = a[s].clone(); a[s].copy_(b[j]); b[j].copy_(t)
                    if m is not None:
                        b[m].copy_(a[s])
                    if hot.sf6[name.split("_")[0]]:         # the megakernel path's amax of the expert now in slot s
                        hot.whole(name.split("_")[0] + "_amax6")[s].copy_(a[s] * 256.0)
            # (the positions' checkpoint ids move with the bias: ink2/tie.py)
            for t in (moe.gate.weight.data, moe.gate.bias.data, getattr(moe, "_tie_ids", None), moe._count_acc,
                      getattr(moe, "_count_band", None)):
                if t is not None:
                    x = t[s].clone(); t[s].copy_(t[c]); t[c].copy_(x)   # python-int indexing: kernels only, no sync
        except BaseException:
            self.dead = True                                # weights and gate may disagree now: never serve from this
            raise
        p = ex.perm
        p[s], p[c] = p[c].item(), p[s].item()
        for a in (self.f, self.m, self.prior, self.rank0, self.born, self.gone, self.prev, self.prevb):
            if a is not None:
                a[layer, [s, c]] = a[layer, [c, s]]
        self.pos0[layer, self.rank0[layer, s]] = s; self.pos0[layer, self.rank0[layer, c]] = c
        self.born[layer, s] = self.step; self.gone[layer, c] = self.step
        self.swaps += 1

    # ---- band swaps (the exact RTX band): the evicted expert's bytes go to the RTX first, the swap follows
    def _begin(self, layer, s, c, scored=True):
        self.bandx[layer].prepare(self.moes[layer].experts.hot, s, self.stream)
        self.pend[layer] = (s, c, self.wb, scored)

    def _commit_ready(self):
        for layer, (s, c, w, scored) in list(self.pend.items()):
            band = self.bandx[layer]
            if not band.ready():
                continue
            try:
                band.commit(c - int(self.H[layer]), self.stream)
            except BaseException:
                self.dead = True                            # the band's tables may be half written
                raise
            if scored:
                self._open(layer, s, c, w, COST_BAND)
            self._swap(layer, s, c)
            for a in (self.f, self.m):                      # each history in the units of its new tier
                a[layer, s] /= w
                a[layer, c] *= w
            del self.pend[layer]
            self.bswaps += 1

    # ---- per step
    def tick(self, num_tokens):
        if self.dead:
            raise RuntimeError("INK2_FOLLOW: a swap failed half way; restart the server")
        if not self.moes:
            return
        if not self.armed:
            self.arm()
        assert torch.cuda.current_stream() == self.stream, "INK2_FOLLOW: execute_model runs on another stream"
        self.step += 1
        self.counted += num_tokens <= COUNT_MAX
        if STORM:
            self._storm()
        if self.step % PERIOD:
            return
        if self.prev is None:                               # first tick: baseline
            self.prev = self.acc.cpu().numpy().copy()       # one sync, once
            if self.accb is not None:
                self.prevb = self.accb.cpu().numpy().copy()
        elif self.pending and self.event.query():
            n = self.pending.pop(0)
            snapb = self.hostb.numpy().copy() if self.hostb is not None else None
            todo = self._decide(self.host.numpy().copy(), snapb, n)
            self._commit_ready()                            # (after the snapshot was read: it has the old positions)
            for layer, s, c in todo:
                if c < self.H[layer] + self.Wb[layer]:      # a band position: the swap follows when the RTX is ready
                    if layer not in self.pend and self.bandx[layer].can_prepare():
                        self._begin(layer, s, c)
                else:
                    self._open(layer, s, c)
                    self._swap(layer, s, c)
        elif self.pending:
            return                                          # snapshot still in flight: this period joins the next one
        self.host.copy_(self.acc, non_blocking=True)        # after this tick's swaps: same positions as the counters
        if self.hostb is not None:
            self.hostb.copy_(self.accb, non_blocking=True)
        self.event.record()
        self.pending.append(self.counted); self.counted = 0
        self.ticks += 1

    def _open(self, layer, s, c, w=1.0, extra=0.0):
        # baselines are filled from the next snapshot (taken after the swap); positions follow the experts; w: what a
        # row of the promoted expert cost where it was, in Grace reads; extra: reads the swap took beyond a tail swap
        self.ledger.append([layer, int(self.rank0[layer, c]), int(self.rank0[layer, s]), self.step, None, None, w,
                            self.cost[layer] + extra])

    def _decide(self, snap, snapb, n):
        L, E = snap.shape
        delta = np.maximum(snap - self.prev, 0).astype(np.float64)
        self.prev = snap
        band = np.zeros_like(delta)                         # rows the RTX band served (band positions only)
        if snapb is not None:
            band = np.maximum(snapb - self.prevb, 0).astype(np.float64)
            self.prevb = snapb
        self._ledger(snap + BAND * snapb if snapb is not None else snap)
        rows = delta.sum() + band.sum()
        if n <= 0 or rows <= 0:
            return []                                       # nothing counted (prefill, mixed batches): no decay, no swaps
        # rates outside GPU memory in Grace reads: a row read from Grace memory 1, a row the band served BAND
        reads = delta + BAND * band
        inb = np.zeros((L, E), dtype=bool)                  # positions of the bands that can trade experts
        for i in range(L):
            if self.bandx[i] is not None:
                inb[i, self.H[i]:self.H[i] + self.Wb[i]] = True
        seen = delta[inb].sum() + band[inb].sum()
        if seen > 0:                                        # what a row at a band position costs with this traffic
            self.wb = 0.9 * self.wb + 0.1 * min(max(reads[inb].sum() / seen, BAND), 1.0)
        df, dm = math.exp(-n / TAU_F), math.exp(-n / TAU_M)
        self.f = self.f * df + reads; self.m = self.m * dm + reads
        self.ef = self.ef * df + n; self.em = self.em * dm + n
        streams = rows / (L * 8.0 * n)                      # decode rows per counted step
        g = self.prior * streams                            # corpus rate per step, by position
        g[inb] *= self.wb
        pm = self.m + KAPPA * g
        wf, wm = self.ef, self.em + KAPPA
        keep = np.minimum((pm + Z * np.sqrt(pm + 1.0)) / wm, (self.f + Z * np.sqrt(self.f + 1.0)) / wf)
        # (the margins are standard errors of row counts: a band position's history is rows x its cost per row)
        u = np.where(inb, self.wb, 1.0)
        lf = np.maximum(self.f - Z * np.sqrt(u * self.f), 0.0) / wf
        lm = np.maximum(pm - Z * np.sqrt(u * pm), 0.0) / wm
        # shadow comparison on the same rows: outside GPU memory now / under the boot placement
        out = delta + band                                  # rows by position, whoever served them
        cold_now = sum(out[i, self.H[i]:].sum() * self.nbytes[i] for i in range(L))
        cold_boot = sum(out[i][self.rank0[i] >= self.H[i]].sum() * self.nbytes[i] for i in range(L))
        self.stat += (sum(out[i].sum() * self.nbytes[i] for i in range(L)), cold_now, cold_boot, n,
                      sum(band[i].sum() * self.nbytes[i] for i in range(L)))
        cands = []
        now = self.step
        for i in range(L):
            H = int(self.H[i])
            Hc = H + int(self.Wb[i])
            # candidates: the tail, and the band's positions where the band can take the evicted expert (one such swap
            # in preparation per layer: its two positions wait for it)
            lo = H if (self.bandx[i] is not None and i not in self.pend) else Hc
            if H == 0 or lo >= E:
                continue
            kv = keep[i, :H].copy()
            kv[self.rank0[i, :H] < H - PMAX] = np.inf       # protected core: the boot-top H - PMAX experts
            kv[now - self.born[i, :H] < GRACE] = np.inf
            if i in self.pend:
                kv[self.pend[i][0]] = np.inf
            val = np.maximum(lf[i, lo:] * TH, lm[i, lo:] * TM)
            val[now - self.gone[i, lo:] < GRACE_OUT] = -1.0
            if self.grow is not None and (fl := self.grow.busy(i)) is not None:
                val[max(fl[0] - lo, 0):max(fl[1] - lo, 0)] = -1.0     # (a promotion's copy is reading these masters)
            k = min(4, H, E - lo)
            hot = np.argpartition(kv, k - 1)[:k]; hot = hot[np.argsort(kv[hot])]
            cold = np.argpartition(-val, k - 1)[:k]; cold = cold[np.argsort(-val[cold])]
            for s, cj in zip(hot, cold):
                c = lo + int(cj)
                if not np.isfinite(kv[s]) or val[cj] <= 0.0:
                    break
                w = self.wb if c < Hc else 1.0              # what a row of the evicted expert will cost at position c
                cost = self.cost[i] + (COST_BAND if c < Hc else 0.0)
                gain = max((lf[i, c] - w * kv[s]) * TH, (lm[i, c] - w * kv[s]) * TM) - self.margin * cost
                if gain > 0.0:
                    cands.append((gain * self.nbytes[i], i, int(s), c))
        cands.sort(reverse=True)
        if self.ticks % LOG_TICKS == 0 and self.sf6_bad is not None and int(self.sf6_bad):
            self.dead = True        # (cannot happen: every scale of a coded layer was checked at load)
            raise RuntimeError("INK2_FOLLOW: a swapped-in expert has a block scale outside the 6-bit code range")
        if self.ticks % LOG_TICKS == 0 and self.stat[3] > 0:
            r, cn, cb, st, rb = self.stat
            more = ""
            if any(b is not None for b in self.bandx):
                more = (f"; on the RTX band {rb / r:.3f} of the rows, band swaps {self.bswaps} (+{len(self.pend)} in "
                        f"preparation), a band row = {self.wb:.2f} reads")
            _LOG(f"tick {self.ticks}: rows outside GPU memory {cn / r:.3f} (boot placement on the same rows {cb / r:.3f}), "
                 f"{cn / st / 1e9:.2f} vs {cb / st / 1e9:.2f} GB per step (row bound); swaps {self.swaps}, ledger "
                 f"{self.paid}/{self.closed} paid, mean {self.net / max(1, self.closed):+.1f} reads, margin "
                 f"{self.margin:.1f}{more}")
            self.stat[:] = 0
        return [(i, s, c) for _, i, s, c in cands[:SWAPS]]

    def _ledger(self, snap):
        """score the swaps from the counters (in Grace reads: band rows count INK2_FOLLOW_BAND): the reads the promoted
        expert's rows would have cost where it was, minus what the evicted one's rows cost where it went"""
        keep = []
        for e in self.ledger:
            layer, rin, rout, t0, bin_, bout, w, cost = e
            vin, vout = snap[layer, self.pos0[layer, rin]], snap[layer, self.pos0[layer, rout]]
            if bin_ is None:
                e[4], e[5] = vin, vout; keep.append(e); continue
            moved = self.pos0[layer, rin] >= self.H[layer] or self.pos0[layer, rout] < self.H[layer]
            if self.step - t0 < TH and not moved:
                keep.append(e); continue
            pay = w * float(vin - bin_) - float(vout - bout) - cost
            self.closed += 1; self.paid += pay > 0; self.net += pay
            self.ema = 0.9 * self.ema + 0.1 * pay; self.since += 1
        self.ledger = keep
        if self.since >= 16:                                # governor: swaps must pay, or they get rarer
            self.since = 0
            if self.ema < 0.0:
                self.margin = min(self.margin * 1.5, 64.0)
            elif self.ema > 2.0 * COST[0]:
                self.margin = max(self.margin / 1.25, MARGIN)

    def _storm(self):
        """test only: STORM random swaps per layer before every step (every forward runs right after swaps)"""
        if self.prev is None:
            return
        self._commit_ready()
        for layer in sorted(self.moes):
            H = int(self.H[layer]); E = self.acc.shape[1]
            Hc = H + int(self.Wb[layer])                    # (band positions never move this way)
            fl = self.grow.busy(layer) if self.grow is not None else None
            for _ in range(STORM):
                if Hc >= E:
                    break
                s, c = int(self.rng.integers(0, H)), int(self.rng.integers(Hc, E))
                if fl is not None and fl[0] <= c < fl[1]:
                    continue                                # (a promotion's copy is reading this master)
                if layer not in self.pend or s != self.pend[layer][0]:
                    self._swap(layer, s, c)
        # and band swaps, one in preparation at a time, through the path the promotion uses
        free = [l for l in sorted(self.moes) if self.bandx[l] is not None and l not in self.pend]
        if free:
            layer = free[int(self.rng.integers(0, len(free)))]
            if self.bandx[layer].can_prepare():
                H = int(self.H[layer])
                self._begin(layer, int(self.rng.integers(0, H)), H + int(self.rng.integers(0, int(self.Wb[layer]))),
                            scored=False)

    def selftest(self, n=200):
        """seconds of stream time per swap, per layer kind: call once on an idle server, set COST_* from it
        (COST = t_swap / (expert bytes / C2C rate))"""
        out = {}
        for layer in (0, 47):
            torch.cuda.synchronize(); ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
            H = int(self.H[layer]); ev0.record()
            Hc = H + int(self.Wb[layer])                    # (the tail: band positions take the path below)
            for i in range(n):
                a, b = i % H, Hc + i % (self.acc.shape[1] - Hc)
                self._swap(layer, a, b); self._swap(layer, a, b)        # there and back: the placement is unchanged
            ev1.record(); ev1.synchronize()
            out[layer] = ev0.elapsed_time(ev1) / (2 * n) * 1e-3
            band = self.bandx[layer]
            if band is None:
                continue
            # a band swap: the copy towards the RTX (prepare) and, once the RTX has the expert, the table update and
            # the exchange; the RTX's own work in between is not on the forward's stream and is not counted
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            t, m = 0.0, 16
            for i in range(2 * m):                          # each pair twice: the placement is unchanged
                s, c = (i // 2) % H, H + (i // 2) % int(self.Wb[layer])
                ev[0].record(); band.prepare(self.moes[layer].experts.hot, s, self.stream); ev[1].record()
                band.wait()
                ev[2].record(); band.commit(c - H, self.stream); self._swap(layer, s, c); ev[3].record()
                ev[3].synchronize()
                t += ev[0].elapsed_time(ev[1]) + ev[2].elapsed_time(ev[3])
            out[f"{layer} (band)"] = t / (2 * m) * 1e-3
        return out


FOLLOW = Follow() if ENABLE else None


def install_runner_hook():
    from ink2 import grow as _grow
    from ink2 import pool as _pool
    if FOLLOW is None and not _grow.ENABLE:
        return
    from vllm.v1.worker.gpu import model_runner as mr
    cls = mr.GPUModelRunner
    orig = cls.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        n = scheduler_output.total_num_scheduled_tokens
        # boot warm-up requests are real execute_model calls (v1/worker/gpu/warmup.py:139, 643, 705); their ids
        # (_warmup_*, _context_warmup_*, _v2_mixed_warmup_*, _dummy_req_*) all start with an underscore
        real = n and not kwargs.get("dummy_run", False) and not any(
            r.startswith("_") for r in scheduler_output.num_scheduled_tokens)
        if real:
            if FOLLOW is not None:
                FOLLOW.tick(n)                              # exceptions propagate: a broken promotion must stop the server
            if _grow.ENABLE:                                # the growing hot parts' pager, after this tick's swaps
                _grow.tick(n)
                if _pool.POOL is not None:                  # and the KV cache's units that can leave
                    _pool.POOL.plan(torch.cuda.current_stream(), n)
        return orig(self, scheduler_output, *args, **kwargs)
    cls.execute_model = execute_model
    if _grow.ENABLE and hasattr(cls, "sample_tokens"):
        orig_sample = cls.sample_tokens

        def sample_tokens(self, *args, **kwargs):
            # the copies the pager decided before this step's forward start now, behind the forward's pass through the
            # model: beside sampling and drafting, which read no experts from Grace memory (ink2/grow.py issue())
            _grow.issue()
            return orig_sample(self, *args, **kwargs)
        cls.sample_tokens = sample_tokens
