"""CPU model of the Gluon int8 kernel (ink2/draftw8g.py), which runs only on a Blackwell GPU (Gluon has no
interpreter). The model follows the kernel's index arithmetic and synchronisation line by line:
  1. coverage: for every drafter shape, row class and configuration the bench may pick (draftw8g.candidates), the
     weight boxes the CTAs load cover each (row, k) of the weight exactly once (rows past N: zeros from the TMA), the
     activation boxes cover each K step's columns, the epilogue stores each output of the call once (rows < M), the
     workspace offsets of the K shares stay inside [SPLIT, WS, N] and do not overlap, the counters are one per tile;
  2. the pipeline: the kernel's five partitions (weight loader, activation loader, converters, MMA warp, epilogue)
     as coroutines over mbarriers with their init counts, arrive, arrive.expect_tx, TMA completions and parity waits,
     the TMA loads and tcgen05 MMAs completing at random later times: in many random interleavings no deadlock, each
     wait returns in exactly the phase the kernel means (never early, never a full phase late), each consumer reads
     the data of its own K step, no buffer is overwritten while anyone still reads it, the epilogue reads the
     accumulator after the last MMA;
  3. the arithmetic: a small product through the model's steps (codes exact in bf16, fp32 sums per K step and tile,
     the K shares' partials added in share order by whichever share arrives last, scale, bias, one bf16 rounding):
     the same bits whatever share arrives last, within tools/test_draftw8.py's tolerance of the float64 reference.
   In the serving image, with this repository mounted, one core:
     python3 -I tools/test_draftw8g_model.py [coverage pipeline arith] [--seeds N]"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from ink2 import draftw8g as G  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--seeds"), "40"))
SECTIONS = ARGS or ["coverage", "pipeline", "arith"]
SMS = 152
SHAPES = [("qkv", 8192, 4608), ("o", 4608, 6144), ("gate_up", 36864, 4608), ("down", 4608, 18432),
          ("kv_ctx", 2048, 4608), ("head", 201024, 4608), ("fold", 201024, 256)]
CLASSES = (8, 16, 32, 64, 128)
FAIL = []
T0 = time.time()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def all_configs():
    for name, n, k in SHAPES:
        for bm in CLASSES:
            for cfg in G.candidates(n, k, bm, SMS):
                yield name, n, k, bm, cfg


# ------------------------------------------------------------------------------------------------ 1. coverage


def coverage(n, k, m, cfg, ws=128):
    """-> list of problems (empty: fine). Mirrors _g8_kernel / _g8_wload / _g8_xload / _g8_epilogue indexing"""
    bn, bk, split, wst, xst = cfg
    mt = bn // G.TM
    np_ = G.rows_padded(m)
    ks = k // split
    num_k = ks // bk
    probs = []
    if ks * split != k or num_k * bk != ks:
        return [f"K {k} not split by {split} x {bk}"]
    if m > np_ or np_ > 128:
        probs.append(f"rows {m} > NP {np_}")
    grid0 = -(-n // bn)
    rows_hit = np.zeros(-(-n // G.TM) * G.TM + bn, dtype=np.int32)       # times each weight row block is loaded
    kcols = np.zeros(k, dtype=np.int32)
    out_hit = np.zeros((m, n), dtype=np.int8)
    ws_hit = np.zeros((split, ws, n), dtype=np.int8)
    for pid_n in range(grid0):
        for pid_s in range(split):
            n0 = pid_n * (128 * mt)
            k0 = pid_s * ks
            for i in range(num_k):
                for t in range(mt):
                    r0 = n0 + t * 128
                    if pid_s == 0 and i == 0:
                        rows_hit[r0:r0 + 128] += 1                   # (the box [128, BK] at row r0)
                    if pid_n == 0 and t == 0:
                        kcols[k0 + i * bk:k0 + i * bk + bk] += 1     # (and at column k0 + i BK)
                # the activation box [NP, BK] at [0, k0 + i BK]: rows >= m are outside the descriptor (zeros)
            # the epilogue: rows n0 + t * 128 + r < N, columns m' < M
            for t in range(mt):
                rr = np.arange(n0 + t * 128, n0 + t * 128 + 128)
                rr = rr[rr < n]
                if rr.size == 0:                # (a second tile wholly past N: the epilogue masks it all)
                    continue
                if split == 1:
                    out_hit[:, rr] += 1
                else:
                    ws_hit[pid_s, :m, rr[0]:rr[-1] + 1] += 1
                    if pid_s == 0:              # each slice of the call's rows, once (by its last arriver)
                        ms = -(-m // split)
                        for jj in range(split):
                            m_lo, m_hi = jj * ms, min(jj * ms + ms, m)
                            if m_hi > m_lo:
                                out_hit[m_lo:m_hi, rr] += 1
    if (rows_hit[:n] != 1).any():
        probs.append(f"weight rows loaded {sorted(set(rows_hit[:n].tolist()))} times")
    if (kcols != 1).any():
        probs.append("K columns not covered once")
    if (out_hit != 1).any():
        probs.append(f"outputs stored {sorted(set(out_hit.ravel().tolist()))} times")
    if split > 1 and (ws_hit[:, :m, :] != 1).any():
        probs.append("workspace partials not written once")
    # the counters: one per tile, C + pid_n < cdiv(N, BN); the workspace flat offsets inside SPLIT x WS x N
    if split > 1 and (split - 1) * ws * n + (m - 1) * n + (n - 1) >= split * ws * n:
        probs.append("workspace offset out of range")
    return probs


if "coverage" in SECTIONS:
    bad, count = [], 0
    for name, n, k, bm, cfg in all_configs():
        for m in sorted({max(1, bm // 2 + 1), bm} if bm > 8 else {1, 3, 8}):
            count += 1
            if n > 40000:               # (wide shapes: the same arithmetic on the first 16 tiles and the last)
                nn = 16 * cfg[0] + (n % cfg[0] or 0)
                p = coverage(nn, k, m, cfg)
            else:
                p = coverage(n, k, m, cfg)
            if p:
                bad.append((name, n, k, m, cfg, p))
            reason = G.check_cfg(n, k, cfg, G.rows_padded(bm))
            if reason:
                bad.append((name, n, k, m, cfg, [reason]))
    check(f"coverage: {count} (shape, rows, configuration) cases", not bad, "; ".join(map(str, bad[:3])))
    # N not a multiple of the tile, odd rows
    odd = [(200, 512, 5, (128, 128, 2, 2, 2)), (72, 256, 1, (128, 64, 1, 2, 2)), (640, 1024, 33, (256, 64, 4, 4, 2)),
           (130, 768, 128, (256, 128, 3, 2, 3)), (201024, 256, 16, (256, 128, 1, 2, 2))]
    bad = [(c, coverage(*c)) for c in odd if coverage(*c)]
    check("coverage: N not a multiple of the tile, odd row counts", not bad, str(bad[:2]))
    # TMA and tensor memory limits of every candidate: boxes <= 256 per dimension, 16-byte rows, tensor memory columns
    lim = []
    for name, n, k, bm, cfg in all_configs():
        bn, bk, split, wst, xst = cfg
        np_ = G.rows_padded(bm)
        tmem = (bn // G.TM) * (np_ + G.AST * bk // 2)
        smem = wst * bn * bk + xst * np_ * bk * 2
        if not (np_ <= 256 and bk * 1 >= 16 and tmem <= 512 and smem <= G.SMEM_MAX and np_ % 16 == 0):
            lim.append((name, bm, cfg, tmem, smem))
    check("coverage: boxes, tensor memory (<= 512 columns) and shared memory of every candidate", not lim, str(lim[:3]))


# ------------------------------------------------------------------------------------------------ 2. pipeline


class Bar:
    """an mbarrier: arrivals per phase, pending arrivals and transaction bytes of the current phase, phases done"""

    def __init__(self, name, count):
        self.name, self.count, self.pending, self.tx, self.done = name, count, count, 0, 0

    def _complete(self):
        if self.pending == 0 and self.tx == 0:
            self.done += 1
            self.pending = self.count

    def arrive(self):
        assert self.pending > 0, f"{self.name}: arrival beyond the count"
        self.pending -= 1
        self._complete()

    def expect_arrive(self, nbytes):        # mbarrier.arrive.expect_tx: the bytes, then one arrival
        self.tx += nbytes
        self.arrive()

    def complete_tx(self, nbytes):
        self.tx -= nbytes
        self._complete()

    def ready(self, parity):                # try_wait.parity: the phase of that parity has completed
        return (self.done & 1) != parity


class Sim:
    """random interleavings of the kernel's partitions (coroutines yielding operations) and its asynchronous units"""

    def __init__(self, rng):
        self.rng = rng
        self.bufs = {}          # buffer name -> the tag of the data in it
        self.inflight = []      # asynchronous operations: [kind, data...]
        self.mma_queue = []     # tcgen05 operations of the MMA warp, in issue order
        self.errors = []
        self.events = 0
        self.acc = {}           # accumulator -> MMAs executed into it

    def err(self, msg):
        if len(self.errors) < 5:
            self.errors.append(msg)

    def run(self, parts, limit=10 ** 6):
        """parts: {name: generator}. Generators yield ('wait', bar, parity, phase), ('arrive', bar),
        ('expect', bar, bytes), ('tma', bar, bytes, buf, tag), ('read', buf, tag), ('write', buf, tag),
        ('mma', reads[(buf, tag)], acc, commit_bars[]), ('commit', bar), ('check', fn, message). A wait blocks its
        partition until its barrier's phase of that parity has completed (a phase completed and passed again before
        the partition looks counts as missed, as on the GPU); TMA loads land, and the MMA warp's tcgen05 operations
        execute in issue order, at random later points"""
        blocked = {name: None for name in parts}
        steps = 0
        while parts or self.inflight or self.mma_queue:
            steps += 1
            if steps > limit:
                self.err("no progress (livelock)")
                return
            choices = [("part", nm) for nm in parts if blocked[nm] is None or blocked[nm][1].ready(blocked[nm][2])]
            if self.inflight:
                choices.append(("tma", None))
            if self.mma_queue:
                choices.append(("tc", None))
            if not choices:
                self.err("deadlock: " + ", ".join(f"{nm} waits {op[1].name} parity {op[2]} for phase {op[3]} "
                                                 f"({op[1].done} done)" for nm, op in blocked.items() if op))
                return
            kind, name = self.rng.choice(choices)
            if kind == "tma":           # a TMA load lands: its data, then its bytes on the barrier
                _, bar, nbytes, buf, tag = self.inflight.pop(self.rng.randrange(len(self.inflight)))
                self.bufs[buf] = tag
                bar.complete_tx(nbytes)
                continue
            if kind == "tc":            # the oldest tcgen05 operation executes; its commits arrive after it
                op = self.mma_queue.pop(0)
                if op[0] == "mma":
                    _, reads, acc, commits = op
                    for buf, tag in reads:
                        if self.bufs.get(buf) != tag:
                            self.err(f"MMA reads {buf} = {self.bufs.get(buf)}, wants {tag}")
                    self.acc[acc] = self.acc.get(acc, 0) + 1
                    for bar in commits:
                        bar.arrive()
                else:
                    op[1].arrive()
                continue
            op = blocked[name]
            if op is not None:          # its wait returns now: in the phase the kernel means?
                if op[1].done != op[3] + 1:
                    self.err(f"{name}: wait on {op[1].name} for phase {op[3]} returned with {op[1].done} done")
                blocked[name] = None
                continue
            try:
                op = next(parts[name])
            except StopIteration:
                del parts[name]
                del blocked[name]
                continue
            self.events += 1
            if op[0] == "wait":
                blocked[name] = op
            elif op[0] == "arrive":
                op[1].arrive()
            elif op[0] == "expect":
                op[1].expect_arrive(op[2])
            elif op[0] == "tma":
                self.inflight.append(op)
            elif op[0] == "read":
                if self.bufs.get(op[1]) != op[2]:
                    self.err(f"{name} reads {op[1]} = {self.bufs.get(op[1])}, wants {op[2]}")
            elif op[0] == "write":
                self.bufs[op[1]] = op[2]
            elif op[0] in ("mma", "commit"):
                self.mma_queue.append(op)
            elif op[0] == "check":
                if not op[1]():
                    self.err(op[2])


def run_safe(sim, parts):
    """Sim.run, an arrival beyond a barrier's count reported as an error"""
    try:
        sim.run(parts)
    except AssertionError as e:
        sim.err(str(e))


def pipeline(num_k, mt, wst, xst, ast, rng):
    """the kernel's partitions for one CTA (K steps num_k, MT weight tiles), as in _g8_kernel"""
    w_ready = [Bar(f"w_ready{i}", 1) for i in range(wst)]
    w_empty = [Bar(f"w_empty{i}", mt) for i in range(wst)]         # one arrival per converter partition
    x_ready = [Bar(f"x_ready{i}", 1) for i in range(xst)]
    x_empty = [Bar(f"x_empty{i}", 1) for i in range(xst)]
    a_ready = [Bar(f"a_ready{i}", 1) for i in range(ast * mt)]
    a_empty = [Bar(f"a_empty{i}", 1) for i in range(ast * mt)]
    acc_ready = Bar("acc_ready", 1)
    sim = Sim(rng)
    nbytes_w = mt * 128 * 64
    nbytes_x = 16 * 64 * 2

    def wload():                    # _g8_wload
        for i in range(wst):
            if i < num_k:
                yield ("expect", w_ready[i], nbytes_w)
                for t in range(mt):
                    yield ("tma", w_ready[i], nbytes_w // mt, f"w{i * mt + t}", ("w", i, t))
        for i in range(wst, num_k):
            s = i % wst
            yield ("wait", w_empty[s], ((i // wst) & 1) ^ 1, i // wst - 1)
            yield ("expect", w_ready[s], nbytes_w)
            for t in range(mt):
                yield ("tma", w_ready[s], nbytes_w // mt, f"w{s * mt + t}", ("w", i, t))

    def xload():                    # _g8_xload (after the PDL wait)
        for i in range(num_k):
            s = i % xst
            yield ("wait", x_empty[s], ((i // xst) & 1) ^ 1, i // xst - 1)
            yield ("expect", x_ready[s], nbytes_x)
            yield ("tma", x_ready[s], nbytes_x, f"x{s}", ("x", i))

    def convert(t):                 # _g8_convert, partition of weight tile t (4 warps: one coroutine)
        for i in range(num_k):
            s = i % wst
            yield ("wait", w_ready[s], (i // wst) & 1, i // wst)
            yield ("read", f"w{s * mt + t}", ("w", i, t))         # (then the codes are in registers)
            yield ("arrive", w_empty[s])
            b = (i % ast) * mt + t
            yield ("wait", a_empty[b], ((i // ast) & 1) ^ 1, i // ast - 1)
            yield ("write", f"a{b}", ("a", i, t))
            yield ("arrive", a_ready[b])

    def mma():                      # _g8_mma
        for i in range(num_k):
            sx = i % xst
            yield ("wait", x_ready[sx], (i // xst) & 1, i // xst)
            for t in range(mt):
                b = (i % ast) * mt + t
                yield ("wait", a_ready[b], (i // ast) & 1, i // ast)
                commits = [a_empty[b]] + ([x_empty[sx]] if t == mt - 1 else [])
                yield ("mma", [(f"a{b}", ("a", i, t)), (f"x{sx}", ("x", i))], t, commits)
        yield ("commit", acc_ready)

    def epilogue():                 # _g8_epilogue: waits for the last MMA
        yield ("wait", acc_ready, 0, 0)
        yield ("check", lambda: all(sim.acc.get(t, 0) == num_k for t in range(mt)), "epilogue before the last MMA")

    parts = {"wload": wload(), "xload": xload(), "mma": mma(), "epilogue": epilogue()}
    for t in range(mt):
        parts[f"convert{t}"] = convert(t)
    run_safe(sim, parts)
    return sim


if "pipeline" in SECTIONS:
    rng = random.Random(1234)
    cases = set()
    for name, n, k, bm, cfg in all_configs():
        bn, bk, split, wst, xst = cfg
        cases.add((k // (split * bk), bn // G.TM, wst, xst))
    # small and edge cases too: fewer K steps than stages, one step, many steps
    for num_k in (1, 2, 3, 5, 9, 17):
        for mt in (1, 2):
            for wst in (2, 3, 4, 8):
                for xst in (2, 3):
                    cases.add((num_k, mt, wst, xst))
    worst, events, bad = 0, 0, []
    for num_k, mt, wst, xst in sorted(cases):
        nk = min(num_k, 40)             # (long K loops repeat the same pattern: 40 steps cover every stage phase)
        for seed in range(SEEDS):
            sim = pipeline(nk, mt, wst, xst, G.AST, random.Random(rng.random()))
            events += sim.events
            if sim.errors:
                bad.append(((nk, mt, wst, xst, seed), sim.errors[:2]))
                break
    check(f"pipeline: {len(cases)} (K steps, weight tiles, weight stages, activation stages) cases x {SEEDS} random "
          f"interleavings: no deadlock, every wait in its phase, no stale or overwritten data", not bad,
          f"({events} events) " + str(bad[:2]))


# ------------------------------------------------------------------------------------------ 2b. the K-split sums


def reduction(split, m, rot, rng):
    """one tile's SPLIT shares in random interleavings, as _g8_epilogue: write the partial (all rows), fence, then per
    slice jj = (pid_s + j) % SPLIT an acq_rel increment of the slice's counter; the share that gets SPLIT - 1 adds the
    slice's partials in share order and puts the counter back. -> problems"""
    counters = [0] * split
    written = [False] * split
    reduced = [0] * split
    probs = []

    def share(pid):
        pid_s = (pid + rot) % split
        yield
        written[pid_s] = True                          # (the partial, then the fence)
        for j in range(split):
            jj = (pid_s + j) % split
            yield
            arrived = counters[jj]
            counters[jj] += 1
            if arrived == split - 1:
                if not all(written):
                    probs.append(f"slice {jj} summed before every partial was written")
                reduced[jj] += 1                           # (an empty slice too: masked loads and stores)
                yield
                counters[jj] = 0
    live = [share(p) for p in range(split)]
    while live:
        g = rng.choice(live)
        try:
            next(g)
        except StopIteration:
            live.remove(g)
    if any(c != 0 for c in counters):
        probs.append(f"counters {counters} after the call")
    if any(r != 1 for r in reduced):
        probs.append(f"slices summed {reduced} times")
    return probs


if "pipeline" in SECTIONS:
    rng = random.Random(99)
    bad, n_cases = [], 0
    for split in sorted({c[2] for _, _, _, _, c in all_configs()} | {2, 3, 5, 9, 16, 36}):
        for m in (1, 3, 8, 16, 33, 64, 128):
            for rot in (0, 1, split - 1):
                for seed in range(SEEDS):
                    n_cases += 1
                    p = reduction(split, m, rot, random.Random(rng.random()))
                    if p:
                        bad.append((split, m, rot, p[:2]))
                        break
    check(f"pipeline: K-split sums, {n_cases} interleavings: every slice summed once after all partials, counters 0",
          not bad, str(bad[:2]))


# ------------------------------------------------------------------------------------------------ 3. arithmetic


def bf16_round(a):
    """fp32 -> nearest bf16 (ties to even), as fp32"""
    b = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def model_product(x, q, scale, bias, cfg, last_order):
    """y as the kernel computes it: per CTA and K step an fp32 sum of exact products added into the accumulator;
    SPLIT > 1: partials to the workspace, the last share of each tile (last_order[pid_n]) adds them in share order"""
    m, k = x.shape
    n = q.shape[0]
    bn, bk, split, wst, xst = cfg
    ks = k // split
    xb = bf16_round(x)
    y = np.zeros((m, n), dtype=np.float32)
    for pid_n in range(-(-n // bn)):
        r0, r1 = pid_n * bn, min(n, pid_n * bn + bn)
        parts = []
        for pid_s in range(split):
            acc = np.zeros((m, r1 - r0), dtype=np.float32)
            for i in range(ks // bk):
                c0 = pid_s * ks + i * bk
                acc = (acc + (xb[:, c0:c0 + bk].astype(np.float32) @ q[r0:r1, c0:c0 + bk].astype(np.float32).T)
                       ).astype(np.float32)
            parts.append(acc)
        if split == 1:
            tot = parts[0]
        else:
            last = last_order[pid_n]                    # (which share arrives last does not enter the sum)
            assert 0 <= last < split
            tot = parts[0].copy()                       # share 0's partial, then 1 .. SPLIT-1 added in order
            for s in range(1, split):
                tot = (tot + parts[s]).astype(np.float32)
        yy = (tot * scale[None, r0:r1]).astype(np.float32)
        if bias is not None:
            yy = (yy + bias[None, r0:r1]).astype(np.float32)
        y[:, r0:r1] = bf16_round(yy)
    return y


if "arith" in SECTIONS:
    rng = np.random.default_rng(0)
    ok_all, worst = True, 0.0
    for n, k, m, cfg, has_bias in ((300, 512, 5, (128, 128, 2, 2, 2), False), (640, 1024, 33, (256, 64, 4, 4, 2), True),
                                   (256, 768, 128, (128, 64, 3, 4, 3), False), (200, 256, 1, (256, 128, 1, 2, 2), True)):
        w = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
        w[:, ::97] *= 8
        sc = np.abs(w).max(1) / 127.0
        q = np.clip(np.rint(w / np.where(sc > 0, sc, 1)[:, None]), -127, 127).astype(np.int8)
        sc = sc.astype(np.float32)
        x = rng.standard_normal((m, k)).astype(np.float32)
        if m > 2:
            x[1] *= 30
            x[2] *= 1e-3
        bias = bf16_round(rng.standard_normal(n) * 3) if has_bias else None
        tiles = -(-n // cfg[0])
        ys = [model_product(x, q, sc, bias, cfg, [r % cfg[2] for _ in range(tiles)]) for r in range(cfg[2])]
        same = all(np.array_equal(ys[0], yy) for yy in ys[1:])
        xb = bf16_round(x).astype(np.float64)
        wd = q.astype(np.float64) * sc.astype(np.float64)[:, None]
        ref = xb @ wd.T + (bias.astype(np.float64) if bias is not None else 0)
        mag = np.abs(xb) @ np.abs(wd).T
        ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(ref), 2.0 ** -126))) - 7)
        err = float((np.abs(ys[0] - ref) / (ulp + mag * 2.0 ** -16)).max())
        worst = max(worst, err)
        ok = same and err <= 1.0
        ok_all &= ok
        check(f"arith N={n} K={k} M={m} cfg {cfg}{' bias' if has_bias else ''}: the same bits whichever share "
              f"arrives last, within the tolerance", ok, f"worst {err:.3f} of the tolerance")

print(f"{'ALL PASS' if not FAIL else f'{len(FAIL)} FAILED: ' + ', '.join(FAIL)} ({time.time() - T0:.0f} s)")
sys.exit(1 if FAIL else 0)
