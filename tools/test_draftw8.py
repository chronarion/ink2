"""Unit test of the int8 drafter (ink2/draftw8.py, INK2_DRAFT_W8=1).
  - quantize_rows: |w - q x scale| <= scale / 2, the row's largest value at +-127, zero rows;
  - the kernel against a float64 reference of the same quantized weights (each output within one bf16 step of the
    exact sum, nearly all correctly rounded): every drafter shape (qkv 8192 x 4608, o 4608 x 6144, gate_up 36864 x
    4608, down 4608 x 18432, context 2048 x 4608, LM head 201024 x 4608, fold 201024 x 256 with its bias) at every
    row class (1-16, 17-32, 33-64, 65-128 rows, the call counts of 1-16 requests), with the shapes' own tile
    configurations; full-size calls for the wide shapes;
  - split-K: the result does not depend on which K share arrives last (bit for bit), the counters are 0 after
    every call, repeated calls give the same bits;
  - the strided view of the used sample rows (base_logits_used) == the same rows as a 2D tensor, bit for bit;
  - N not a multiple of the tile, calls above INK2_DRAFT_W8_ROWS (the dequantized weight + the caller's linear, and
    the 256-row pieces);
  - the graph path: no host synchronisation (item / tolist / cpu / bool / synchronize raise) and no new workspace;
  - the integration on a stand-in of the image's dspark module: load_weights converts the five projections (bf16
    storage freed), dspark's linear routes them to the kernel, attach_target builds the head and fold copies,
    compute_base_logits and the Markov step use them, other weights keep the image's path;
  - the tile table of the Gluon kernel (table): every entry a drafter shape and one of draftw8g's candidates for a
    152-SM GB300 within its limits; which kernel a call takes (the table's class, none above 128 rows, none with
    INK2_DRAFT_W8_GLUON=0) and INK2_DRAFT_W8_CFG's precedence (a file's Gluon entry over the table, a file's Triton
    entry for a class of the table: the Triton kernel); no kernel runs.
GPU only (--gpu): every int8 code through each widening sequence the GPU has (unpack, fp32, plain) == the code; the
kernel in a CUDA graph (captured, replayed 3 times) == eager, bit for bit; full-size calls at every row class.
The Gluon kernel (ink2/draftw8g.py, Blackwell GPUs only; its CPU model is tools/test_draftw8g_model.py), with --gpu:
  - gshapes / gfull: every drafter shape at every row count with the configuration draftw8g.default_cfg gives its row
    class and one with the other weight-tile count or K tile (first 4 tiles of the wide shapes; gfull: whole
    weights), against the reference as above; the fp32 widening sequence once;
  - gsplit: every K share arriving last gives the same bits, repeats identical, counters 0;
  - gview: the head's strided rows (1 of 7 per request, 3 of 7 at one request) == the gathered rows bit for bit;
    rows the kernel cannot take as one TMA tensor (2 of 7 at 2+ requests) go to the Triton kernel;
  - gsync / ggraph: no host synchronisation, no new workspace; CUDA graph replays == eager;
  - godd: N not a multiple of the tile, a single row, K of 256 with a bias, a K share of one tile.
   CPU (Triton's interpreter), in the serving image, with this repository mounted, one core:
     TRITON_INTERPRET=1 python3 -I tools/test_draftw8.py [sections]
   GPU: python3 -I tools/test_draftw8.py --gpu [sections]
   sections: quant table shapes full split view odd big sync integ cvt graph gshapes gfull gsplit gview gsync ggraph
   godd
   (default: all that apply)"""
import os
import sys
import time

GPU = "--gpu" in sys.argv
if not GPU:
    os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ["INK2_DRAFT_W8"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from ink2 import draftw8 as W  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ALL = ["quant", "table", "shapes", "full", "split", "view", "odd", "big", "sync", "integ"] + (
    ["cvt", "graph", "gshapes", "gfull", "gsplit", "gview", "gsync", "ggraph", "godd"] if GPU else [])
SECTIONS = ARGS or ALL
DEV = torch.device("cuda" if GPU else "cpu")
if not GPU:
    torch.set_num_threads(1)        # (one core: more threads than the container's CPU share slow it down 1000x)
if not GPU:         # CPU torch has no addmm(..., out_dtype): bf16 operands in fp32 (exact products), fp32 sums
    _addmm = torch.addmm

    def _addmm_cpu(c, a, b, *args, out_dtype=None, **kw):
        if out_dtype is None:
            return _addmm(c, a, b, *args, **kw)
        return _addmm(c.to(out_dtype), a.to(out_dtype), b.to(out_dtype), *args, **kw)
    torch.addmm = _addmm_cpu
torch.manual_seed(0)
FAIL = []
T0 = time.time()
# the drafter's shapes: (name, N, K, bias)
SHAPES = [("qkv", 8192, 4608, False), ("o", 4608, 6144, False), ("gate_up", 36864, 4608, False),
          ("down", 4608, 18432, False), ("kv_ctx", 2048, 4608, False), ("head", 201024, 4608, False),
          ("fold", 201024, 256, True)]
# rows of a call: 8 x requests (layers), n_use x requests (head: 3 at 1 request, 1 at 2-16), requests (fold)
ROWS = {"qkv": [8, 16, 32, 64, 128], "o": [8, 32, 64, 128], "gate_up": [8, 24, 64, 128], "down": [8, 32, 56, 128],
        "kv_ctx": [1, 8, 17, 40, 128], "head": [3, 4, 16, 7, 28, 56, 112], "fold": [1, 4, 8, 16, 32]}
if GPU:             # the profile run's 32-request calls too (256 rows: no split, two row tiles)
    ROWS["qkv"].append(256)
    ROWS["kv_ctx"].append(200)
    ROWS["head"].append(224)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def bf16_ulp(ref):
    """the spacing of bf16 numbers at |ref| (8 significant bits), at least that of the smallest normal"""
    a = ref.abs().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(a)) - 7)


# the reference's arithmetic: float64 on the CPU; on the GPU fp32 without TF32 (the GB300's float64 is too slow for
# these products), whose own summation error is far inside the tolerance's second term
REF = torch.float32 if GPU else torch.float64
torch.backends.cuda.matmul.allow_tf32 = False


def compare(y, x, w8, bias=None):
    """-> (largest |y - exact| in units of the tolerance, share of outputs not correctly rounded); exact: the sum of
    x times the quantized weight (+ bias) in REF. Tolerance: one bf16 step of the exact value (the output's rounding
    and a little of fp32 summation) plus 2^-16 of sum |x w| (fp32 summation where the terms cancel)"""
    x2 = x.to(REF).reshape(-1, w8.k)
    y2 = y.reshape(x2.shape[0], w8.n)
    worst, wrong = 0.0, 0
    for n0 in range(0, w8.n, 16384):                     # in slices of the weight's rows (memory)
        wd = w8.q[n0:n0 + 16384].to(REF) * w8.scale[n0:n0 + 16384].to(REF)[:, None]
        ref = x2 @ wd.T
        mag = x2.abs() @ wd.abs().T
        if bias is not None:
            ref = ref + bias[n0:n0 + 16384].to(REF)
        yy = y2[:, n0:n0 + 16384].to(REF)
        worst = max(worst, ((yy - ref).abs() / (bf16_ulp(ref) + mag * 2.0 ** -16)).max().item())
        wrong += int((yy != ref.to(torch.bfloat16).double()).sum())
    return worst, wrong / y2.numel()


def weight(n, k, outliers=True):
    w = torch.empty((n, k), dtype=torch.bfloat16, device=DEV)
    for n0 in range(0, n, 8192):                         # in slices (memory)
        blk = torch.randn(min(8192, n - n0), k, device=DEV) * 0.02
        if outliers:
            blk[:, ::97] *= 8                            # a few large columns, as trained layers have
        w[n0:n0 + 8192] = blk.to(torch.bfloat16)
    if outliers:
        w[n // 3] = 0                                    # a zero row
    return w


def acts(m, k):
    x = torch.randn(m, k, device=DEV)
    if m > 2:
        x[1] *= 30                                       # a row of large activations
        x[2] *= 1e-3
    return x.to(torch.bfloat16)


def run_shape(tag, n, k, m, bias=False, truncate=True, rot=0, swap=None):
    """the kernel at (N, K, m rows) with the real shape's configuration (swap: with SWAP forced to 0 / 1); truncate:
    the first rows of the weight only (4 tiles), the same configuration (a program's work does not depend on N)"""
    bm, bn, bk, split, warps, stages, sw, ws = W.config(n, k, m)
    if swap is not None:
        sw = swap
    n2 = min(n, 4 * bn) if truncate else n
    if n2 != n or swap is not None:
        W._CFG_OVERRIDE[(n2, k, bm)] = (bn, bk, split, warps, stages, sw, ws)
    w = weight(n2, k)
    w8 = W.W8.of(w)
    b = (torch.randn(n2, device=DEV) * 3).to(torch.bfloat16) if bias else None
    x = acts(m, k)
    W.reserve(DEV, [(n2, k)])
    t = time.time()
    try:
        y = W.w8_linear(x, w8, b, _rot=rot)
    finally:
        if n2 == n and swap is not None:
            W._CFG_OVERRIDE.pop((n, k, bm), None)
    dt = time.time() - t
    worst, share = compare(y, x, w8, b)
    cnt = int(W._WS[DEV][1].abs().sum())
    ok = worst <= 1.0 and share <= 0.02 and cnt == 0
    check(f"{tag} N={n2}{'' if n2 == n else f'(of {n})'} K={k} M={m}",
          ok, f"cfg BM {bm} BN {bn} BK {bk} SPLIT {split} SWAP {sw}: worst {worst:.3f} of the tolerance, not correctly "
              f"rounded "
              f"{100 * share:.3f}%, counters {cnt} ({dt:.1f} s)")
    # against the bf16 weights (the int8 rounding itself; for information)
    if tag.startswith("shape") and m <= 16:
        ref = x.to(REF) @ w.to(REF).T + (b.to(REF) if b is not None else 0)
        rel = ((y.to(REF) - ref).norm() / ref.norm()).item()
        print(f"     int8 vs bf16 weights: relative error {rel:.5f}")
    return y, x, w8, b


# ------------------------------------------------------------------------------------------------------- sections

if "quant" in SECTIONS:
    w = weight(512, 4608)
    w[7, 5] = 3.0                                        # an outlier
    w[9] = 1e-30                                         # tiny row (bf16 subnormal range)
    q, s = W.quantize_rows(w)
    deq = q.double() * s.double()[:, None]
    err = (deq - w.double()).abs()
    bound = s.double()[:, None] * (0.5 + 127 * 2.0 ** -23) + 1e-45     # (+ the fp32 quotient's rounding)
    amax_ok = all(int(q[r].abs().max()) == 127 for r in range(512) if float(w[r].abs().max()) > 0)
    zero_ok = bool((q[512 // 3] == 0).all()) and float(s[512 // 3]) == 0.0
    check("quant: |w - q s| <= s / 2", bool((err <= bound).all()), f"max {float((err / bound).max()):.4f} of bound")
    check("quant: each nonzero row's largest value at +-127, zero row -> codes 0, scale 0", amax_ok and zero_ok)
    rel = (deq - w.double()).norm() / w.double().norm()
    print(f"     relative RMS error of the weights {rel.item():.5f}")

if "table" in SECTIONS:
    # gconfig's choice only (no kernel runs, so the interpreter's switch is lifted for the section)
    import json
    import tempfile
    from ink2 import draftw8g as G
    shapes = {(n, k) for _, n, k, _ in SHAPES}
    bad = [(key, cfg) for key, cfg in W._GCFG.items()
           if key[:2] not in shapes or key[2] not in (8, 16, 32, 64, 128) or cfg not in G.candidates(*key, 152)
           or G.check_cfg(key[0], key[1], cfg, G.rows_padded(key[2]))]
    check(f"table: the {len(W._GCFG)} Gluon entries are drafter shapes and candidates of a 152-SM GB300 within its "
          f"limits", not bad and len(W._GCFG) > 0, repr(bad))
    saved = (W.INTERPRET, W.GLUON, W.CFG_FILE, dict(W._CFG_OVERRIDE), dict(W._GCFG_OVERRIDE))
    W.INTERPRET, W.GLUON = False, True
    W._CFG_OVERRIDE.clear()
    W._GCFG_OVERRIDE.clear()
    try:
        picks = all(W.gconfig(n, k, m) == cfg for (n, k, bm), cfg in W._GCFG.items() for m in (bm // 2 + 1, bm))
        rest = [(nm, m) for nm, n, k, _ in SHAPES for m in (1, 8, 16, 32, 64, 128)
                if (n, k, W.row_class(m)) not in W._GCFG and W.gconfig(n, k, m) is not None]
        big = all(W.gconfig(n, k, 129) is None and W.gconfig(n, k, 256) is None for n, k, _ in W._GCFG)
        check("table: a call takes the Gluon kernel exactly where the table has its row class (none above 128 rows)",
              picks and not rest and big, repr(rest))
        W.GLUON = False
        check("table: INK2_DRAFT_W8_GLUON=0: no call takes the Gluon kernel",
              all(W.gconfig(n, k, bm) is None for n, k, bm in W._GCFG))
        W.GLUON = True
        base = dict(W._GCFG)
        tri = (64, 128, 1, 8, 3, 1, 0)
        f = {"g:36864,4608,32": [128, 128, 1, 7, 4],            # a Gluon entry for a class of the table
             "36864,4608,64": list(tri),                         # a Triton entry for a class of the table
             "4608,18432,8": [64, 256, 6, 4, 4, 0, 0], "g:4608,18432,8": [128, 128, 4, 7, 4]}   # both, no table entry
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(f, fh)
        W.CFG_FILE = fh.name
        W._load_cfg_file()
        os.unlink(fh.name)
        check("table: INK2_DRAFT_W8_CFG: the file's Gluon entry over the table, its Triton entry for a class of the "
              "table takes the Triton kernel with that configuration, with both the Gluon one; other classes as the "
              "table",
              W.gconfig(36864, 4608, 32) == (128, 128, 1, 7, 4) and W.gconfig(36864, 4608, 64) is None
              and W.config(36864, 4608, 64)[1:] == tri and W.gconfig(4608, 18432, 8) == (128, 128, 4, 7, 4)
              and W.gconfig(36864, 4608, 128) == base[(36864, 4608, 128)] and W._GCFG == base)
    finally:
        W.INTERPRET, W.GLUON, W.CFG_FILE = saved[:3]
        W._CFG_OVERRIDE.clear()
        W._CFG_OVERRIDE.update(saved[3])
        W._GCFG_OVERRIDE.clear()
        W._GCFG_OVERRIDE.update(saved[4])

if "shapes" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m in ROWS[name]:
            for sw in (0, 1):
                run_shape(f"shape {name}", n, k, m, bias=b, swap=sw)

if "full" in SECTIONS:
    # full-size calls (every tile): the wide shapes at their smallest and largest row classes; everything on GPU
    cases = [("gate_up", 36864, 4608, False, 8), ("head", 201024, 4608, False, 3), ("fold", 201024, 256, True, 1)]
    if GPU:
        cases = [(nm, n, k, b, m) for nm, n, k, b in SHAPES for m in ROWS[nm]]
    for name, n, k, b, m in cases:
        run_shape(f"full {name}", n, k, m, bias=b, truncate=False)
        if GPU:
            run_shape(f"full {name} swapped", n, k, m, bias=b, truncate=False, swap=1 - W.config(n, k, m)[6])

if "split" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m, sw in ((8, 0), (8, 1), (128, 0)):
            bm, bn, bk, split, warps, stages, _, _ = W.config(n, k, m)
            if split == 1:
                continue
            y0, x0, w80, b0 = run_shape(f"split {name}", n, k, m, bias=b, swap=sw)
            # the same inputs with every share's program in the place of the last one to run
            again = [W.w8_linear(x0, w80, b0, _rot=r) for r in range(split)]
            check(f"split {name} M={m}: every share arriving last gives the same bits ({split} shares)",
                  all(torch.equal(y0, a) for a in again))
            check(f"split {name} M={m}: repeated call identical, counters 0",
                  torch.equal(W.w8_linear(x0, w80, b0), y0) and int(W._WS[DEV][1].abs().sum()) == 0)

if "view" in SECTIONS:
    for rq, n_use in ((1, 3), (4, 1), (16, 1), (2, 2)):
        n, k = 4 * 64, 4608
        for bm in (8, 16):
            W._CFG_OVERRIDE[(n, k, bm)] = W.config(201024, 4608, bm)[1:]
        h8 = W.W8.of(weight(n, k))
        hidden = acts(rq * 7, k)
        y3 = W.w8_linear(hidden.view(rq, 7, k)[:, :n_use], h8)
        y2 = W.w8_linear(hidden.view(rq, 7, k)[:, :n_use].reshape(-1, k).contiguous(), h8)
        model = type("M", (), {})()
        model._ink2_w8_head = h8
        yb = W.base_logits_used(model, hidden, rq, 7, n_use)
        check(f"view: {rq} requests, {n_use} of 7 rows: strided == gathered rows, bit for bit",
              torch.equal(y3, y2) and torch.equal(yb.reshape(-1, n), y2) and tuple(yb.shape) == (rq, n_use, n))
    check("view: base_logits_used without the int8 head or with every row -> None",
          W.base_logits_used(type("M", (), {})(), hidden, 2, 7, 1) is None
          and W.base_logits_used(model, hidden, 2, 7, 7) is None)

if "odd" in SECTIONS:
    for n, k, m, cfg in ((200, 512, 20, (64, 128, 4, 4, 4, 0)), (72, 256, 5, (64, 256, 1, 4, 4, 1)),
                         (130, 1024, 33, (128, 128, 2, 8, 3, 1)), (64, 768, 70, (64, 256, 3, 8, 3, 0)),
                         (100, 512, 3, (32, 128, 2, 4, 4, 1)), (96, 512, 200, (32, 128, 2, 4, 4, 1)),
                         (64, 256, 256, (64, 128, 2, 4, 4, 0))):
        W._CFG_OVERRIDE[(n, k, W.row_class(m))] = cfg
        w8 = W.W8.of(weight(n, k))
        x = acts(m, k)
        W.reserve(DEV, [(n, k)])
        y = W.w8_linear(x, w8)
        worst, share = compare(y, x, w8)
        check(f"odd N={n} K={k} M={m} cfg {cfg}", worst <= 1.0 and share <= 0.02 and int(W._WS[DEV][1].sum()) == 0,
              f"worst {worst:.3f}, {100 * share:.3f}%")

if "big" in SECTIONS:
    # more rows than MAX_ROWS: (1) a weight of up to 32M values: dequantized to bf16, then the caller's linear
    n, k, m = 256, 4608, W.MAX_ROWS + 37
    w8 = W.W8.of(weight(n, k))
    x = acts(m, k)
    calls = []

    def lin(a, b):
        calls.append(tuple(b.shape))
        return (a.float() @ b.float().T).to(torch.bfloat16)
    y = W.w8_linear(x, w8, _orig_linear=lin)
    deq = W.dequant_bf16(w8)
    check("big: dequantized weight == bf16(q x scale)", torch.equal(deq, (w8.q.float() * w8.scale[:, None]).to(
        torch.bfloat16)))
    ref = (x.float() @ deq.float().T).to(torch.bfloat16)
    check(f"big: {m} rows through the dequantized weight and the caller's linear", torch.equal(y, ref) and calls == [
        (n, k)])
    # (2) without the caller's linear: 256-row pieces of the kernel, the same bits as the pieces alone
    y2 = W.w8_linear(x, w8)
    p1 = W.w8_linear(x[:W.MAX_ROWS], w8)
    p2 = W.w8_linear(x[W.MAX_ROWS:], w8)
    check(f"big: {m} rows in pieces of {W.MAX_ROWS} == the pieces", torch.equal(y2, torch.cat([p1, p2])))

if "sync" in SECTIONS:
    # (the interpreter itself copies tensors with cpu() / numpy(): those two only on the GPU)
    names = ("item", "tolist", "__bool__", "__int__", "__float__") + (("cpu", "numpy") if GPU else ())
    saved = {nm: getattr(torch.Tensor, nm) for nm in names}
    saved_sync = torch.cuda.synchronize
    cases = []
    for name, n, k, b in SHAPES:
        for m in (8, 128):
            bm, bn, bk, split, warps, stages, sw, ws = W.config(n, k, m)
            n2 = min(n, 4 * bn)
            W._CFG_OVERRIDE[(n2, k, bm)] = (bn, bk, split, warps, stages, sw, ws)
            cases.append((name, W.W8.of(weight(n2, k)), acts(m, k), (torch.randn(n2, device=DEV).to(
                torch.bfloat16) if b else None)))
    W.reserve(DEV, sorted({(c[1].n, c[1].k) for c in cases}))
    ws = tuple(id(t) for t in W._WS[DEV])

    def boom(*a, **kw):
        raise RuntimeError("host synchronisation in the graph path")
    err = None
    try:
        for nm in names:
            setattr(torch.Tensor, nm, boom)
        torch.cuda.synchronize = boom
        for name, w8, x, b in cases:
            W.w8_linear(x, w8, b)
        W.w8_linear(cases[0][2].view(2, 4, -1)[:, :2], cases[0][1])
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        for nm, f in saved.items():
            setattr(torch.Tensor, nm, f)
        torch.cuda.synchronize = saved_sync
    check("sync: the graph path (<= 128 rows, every shape) does no host synchronisation", err is None, repr(err or ""))
    check("sync: no new workspace in those calls", ws == tuple(id(t) for t in W._WS[DEV]))

if "integ" in SECTIONS:
    import types
    D = types.ModuleType("dspark_standin")

    def image_linear(x, weight, out=None):
        D.calls.append(tuple(weight.shape))
        y = (x.float() @ weight.float().T).to(torch.bfloat16)
        return out.copy_(y) if out is not None else y

    def markov_gate(raw, state):
        g, c, o = raw.float().chunk(3, dim=-1)
        g = torch.sigmoid(g)
        return (g * state.float() + (1 - g) * torch.tanh(c)).to(state.dtype), torch.tanh(o).to(state.dtype)

    class Lin(torch.nn.Module):
        def __init__(self, n, k):
            super().__init__()
            self.weight = torch.nn.Parameter(weight(n, k), requires_grad=False)

    class MarkovHead(torch.nn.Module):          # the image's Inkling2MarkovHead, as far as the step and fold go
        def __init__(self, vocab, hidden, rank):
            super().__init__()
            self.markov_rank = rank
            self.markov_w1 = torch.nn.Embedding(vocab, rank, _weight=torch.randn(vocab, rank, device=DEV).to(
                torch.bfloat16), _freeze=True)
            self.rnn_proj = Lin(3 * rank, 2 * rank + 2 * hidden)
            self.hidden_out_w = (torch.randn(hidden, rank, device=DEV) * 0.05).to(torch.bfloat16)
            self.fold_weight = self.fold_bias = None

        def fold(self, head_w):
            self.fold_weight = (head_w.double() @ self.hidden_out_w.double()).to(torch.bfloat16)
            self.fold_bias = (torch.randn(head_w.shape[0], device=DEV) * 0.1).to(torch.bfloat16)

        def step(self, state, prev_tokens, context):
            assert self.fold_weight is not None and self.fold_bias is not None
            inputs = torch.cat([state, self.markov_w1(prev_tokens)], dim=-1)
            weight_ = self.rnn_proj.weight[:, : 2 * self.markov_rank]
            raw = torch.addmm(context, inputs.float(), weight_.T.float())
            state, latent = D.markov_gate(raw, state)
            return state, (self.fold_bias.float() + latent.float() @ self.fold_weight.T.float()).to(torch.bfloat16)

    H, V, R = 256, 640, 64

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.qkv_proj, self.self_attn.kv_proj_ctx = Lin(512, H), Lin(128, H)
            self.self_attn.o_proj = Lin(H, 384)
            self.mlp = torch.nn.Module()
            self.mlp.gate_up_proj, self.mlp.down_proj = Lin(1024, H), Lin(H, 512)
            self.input_layernorm = Lin(1, H)            # not a projection: keeps its bf16 weight

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer() for _ in range(2)])
            self.model.markov_head = MarkovHead(V, H, R)
            self.lm_head = None

        def load_weights(self, weights):
            return set()

        def attach_target(self, target):
            self.lm_head = target.lm_head
            self.model.markov_head.fold(self.lm_head.weight)

        def compute_base_logits(self, hidden_states):
            return D.linear(hidden_states, self.lm_head.weight)

    D.calls = []
    D.linear = image_linear
    D.markov_gate = markov_gate
    D.Inkling2DSparkModel = Model
    D.Inkling2MarkovHead = MarkovHead
    W._STATE.update(linear=None, shapes={}, freed=0, added=0)
    W.install(D)
    m = Model()
    lay = m.model.layers[0]
    keep = {nm: getattr(lay.self_attn if hasattr(lay.self_attn, nm) else lay.mlp, nm).weight.data.clone()
            for nm in W._NAMES}
    m.load_weights([])
    projs = [getattr(lay.self_attn if hasattr(lay.self_attn, nm) else lay.mlp, nm).weight for nm in W._NAMES]
    check("integ: load_weights gives the five projections int8 copies and frees their bf16 storage",
          all(hasattr(p, "_ink2_w8") and p.numel() == 0 for p in projs)
          and lay.input_layernorm.weight.numel() == H and not hasattr(lay.input_layernorm.weight, "_ink2_w8"))
    ok = True
    for nm, p in zip(W._NAMES, projs):
        x = acts(8, p._ink2_w8.k)
        D.calls.clear()
        y = D.linear(x, p)
        ok &= torch.equal(y, W.w8_linear(x, p._ink2_w8)) and not D.calls
        ok &= bool((p._ink2_w8.dequant(torch.float32) - keep[nm].float()).abs().max() <= p._ink2_w8.scale.max())
    check("integ: dspark's linear routes the converted weights to the kernel (not the image's linear)", ok)
    D.calls.clear()
    x = acts(4, H)
    D.linear(x, lay.input_layernorm.weight)
    check("integ: other weights keep the image's linear", D.calls == [(1, H)])
    target = torch.nn.Module()
    target.lm_head = Lin(V, H)
    head_bf16 = target.lm_head.weight.data.clone()
    m.attach_target(target)
    h8, f8 = getattr(m, "_ink2_w8_head", None), getattr(m.model.markov_head, "_ink2_w8_fold", None)
    check("integ: attach_target builds the head copy (target's bf16 head unchanged) and the int8 fold (bf16 freed)",
          h8 is not None and f8 is not None and torch.equal(target.lm_head.weight.data, head_bf16)
          and m.model.markov_head.fold_weight.numel() == 0 and (f8.n, f8.k) == (V, R))
    hid = acts(14, H)
    D.calls.clear()
    check("integ: compute_base_logits reads the int8 head", torch.equal(m.compute_base_logits(hid),
                                                                        W.w8_linear(hid, h8)) and not D.calls)
    yb = W.base_logits_used(m, hid, 2, 7, 3)
    check("integ: base_logits_used == compute_base_logits on the used rows",
          torch.equal(yb, m.compute_base_logits(hid.view(2, 7, H)[:, :3].reshape(-1, H)).view(2, 3, V)))
    head = m.model.markov_head
    state = acts(2, R)
    prev = torch.tensor([5, 9], device=DEV)
    ctx = torch.randn(2, 3 * R, device=DEV)
    s1, b1 = head.step(state, prev, ctx)
    inputs = torch.cat([state, head.markov_w1(prev)], dim=-1)
    raw = torch.addmm(ctx, inputs, head.rnn_proj.weight[:, : 2 * R].T, out_dtype=torch.float32)
    s_ref, lat = markov_gate(raw, state)
    b_ref = W.w8_linear(lat, f8, bias=head.fold_bias)
    worst, share = compare(b1, lat, f8, head.fold_bias)
    check("integ: the Markov step's bias from the int8 fold (+ fold_bias in the epilogue)",
          torch.equal(s1, s_ref) and torch.equal(b1, b_ref) and worst <= 1.0, f"worst {worst:.3f} steps")
    W._STATE["base_logits"], saved_head = W._STATE["base_logits"], m.__dict__.pop("_ink2_w8_head")
    D.calls.clear()
    m.compute_base_logits(hid)
    check("integ: without the head copy compute_base_logits is the image's", D.calls == [(V, H)])
    m._ink2_w8_head = saved_head
    lay_n = 8192 * 4608 + 2048 * 4608 + 4608 * 6144 + 36864 * 4608 + 4608 * 18432
    lay_rows = 8192 + 2048 + 4608 + 36864 + 4608
    print(f"     memory of the real drafter: layers bf16 {5 * 2 * lay_n / 2**30:.3f} GiB -> int8 "
          f"{5 * (lay_n + 4 * lay_rows) / 2**30:.3f} GiB; head copy {(201024 * 4608 + 4 * 201024) / 2**30:.3f} GiB; "
          f"fold {201024 * 256 * 2 / 2**30:.3f} -> {(201024 * 256 + 4 * 201024) / 2**30:.3f} GiB")

if "integ" in SECTIONS:                     # INK2_DRAFT_W8_ONLY: only the listed weights are converted
    W.ONLY[:] = ["gate_up_proj", "head", "fold"]
    try:
        m2 = Model()
        m2.load_weights([])
        lay2 = m2.model.layers[0]
        conv = {nm: hasattr(getattr(lay2.self_attn if hasattr(lay2.self_attn, nm) else lay2.mlp, nm).weight, "_ink2_w8")
                for nm in W._NAMES}
        target2 = torch.nn.Module()
        target2.lm_head = Lin(V, H)
        m2.attach_target(target2)
        check("integ: INK2_DRAFT_W8_ONLY=gate_up_proj,head,fold converts those and nothing else",
              conv == {"qkv_proj": False, "kv_proj_ctx": False, "o_proj": False, "gate_up_proj": True,
                       "down_proj": False}
              and getattr(m2, "_ink2_w8_head", None) is not None
              and getattr(m2.model.markov_head, "_ink2_w8_fold", None) is not None
              and lay2.self_attn.qkv_proj.weight.numel() == 512 * H)
        W.ONLY[:] = ["down_proj"]
        m3 = Model()
        m3.load_weights([])
        m3.attach_target(target2)
        check("integ: INK2_DRAFT_W8_ONLY=down_proj: no head copy, no int8 fold, base logits the image's",
              getattr(m3, "_ink2_w8_head", None) is None and m3.model.markov_head.fold_weight.numel() > 0
              and W.base_logits_used(m3, acts(14, H), 2, 7, 3) is None)
    finally:
        W.ONLY[:] = []

if "cvt" in SECTIONS:                       # GPU: every code through every widening sequence this GPU has
    import triton
    import triton.language as tl
    from ink2.draftw8 import _widen

    @triton.jit
    def _cvt_kernel(Q, Y, CVT: tl.constexpr):
        i = tl.arange(0, 256)
        tl.store(Y + i, _widen(tl.load(Q + i), CVT))

    codes = torch.arange(-128, 128, device=DEV, dtype=torch.int32).to(torch.int8)
    mode, ptxas = W._cvt(DEV)
    for cvt in range(mode + 1):
        y = torch.empty(256, dtype=torch.bfloat16, device=DEV)
        with W._ptxas(ptxas if cvt == 2 else None):
            _cvt_kernel[(1,)](codes, y, cvt)
        check(f"cvt {['plain', 'fp32', 'unpack'][cvt]}: all 256 codes exact", torch.equal(y.float(), codes.float()))

if "graph" in SECTIONS:                     # GPU: captured and replayed == eager
    for name, n, k, b in SHAPES:
        for m in ROWS[name]:
            w8 = W.W8.of(weight(n, k, outliers=False))
            bias = torch.randn(n, device=DEV).to(torch.bfloat16) if b else None
            x = acts(m, k)
            W.reserve(DEV, [(n, k)])
            eager = W.w8_linear(x, w8, bias)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                W.w8_linear(x, w8, bias)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = W.w8_linear(x, w8, bias)
            same = True
            for _ in range(3):
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                same &= torch.equal(out, eager)
            check(f"graph {name} M={m}: 3 replays == eager", same and int(W._WS[DEV][1].abs().sum()) == 0)
            del w8, g

# ------------------------------------------------------------------------------------- the Gluon kernel (GPU)

if GPU and any(sec.startswith("g") for sec in SECTIONS):
    from ink2 import draftw8g as G
    SMS = torch.cuda.get_device_properties(DEV).multi_processor_count
    GOK = W._G is not None and W._gluon_arch(DEV)
    check("gluon: this GPU runs the Gluon kernel (sm_100 / sm_103)", GOK)
else:
    GOK = False


def gcfgs(n, k, m):
    """the row class's default configuration and one with the other weight-tile count or K tile"""
    bm = W.row_class(m)
    cands = G.candidates(n, k, bm, SMS)
    other = next((c for c in cands[1:] if (c[0], c[1]) != (cands[0][0], cands[0][1])), None)
    return [cands[0]] + ([other] if other else [])


def run_gluon(tag, n, k, m, cfg, bias=False, truncate=True, rot=0, x=None, w8=None, b=None):
    """the Gluon kernel at (N, K, m rows) with configuration cfg; truncate: the first 4 tiles of the weight (a CTA's
    work does not depend on N)"""
    bm = W.row_class(m)
    n2 = min(n, 4 * cfg[0]) if truncate else n
    W._GCFG_OVERRIDE[(n2, k, bm)] = tuple(cfg)
    try:
        if w8 is None:
            w8 = W.W8.of(weight(n2, k))
            b = (torch.randn(n2, device=DEV) * 3).to(torch.bfloat16) if bias else None
        if x is None:
            x = acts(m, k)
        W.reserve(DEV, [(n2, k)])
        y = W.w8_linear(x, w8, b, _rot=rot, _kind="gluon")
        worst, share = compare(y, x, w8, b)
        cnt = int(W._WS[DEV][1].abs().sum())
        check(f"{tag} N={n2}{'' if n2 == n else f'(of {n})'} K={k} M={m} cfg {tuple(cfg)}",
              worst <= 1.0 and share <= 0.02 and cnt == 0,
              f"worst {worst:.3f} of the tolerance, not correctly rounded {100 * share:.3f}%, counters {cnt}")
    finally:
        W._GCFG_OVERRIDE.pop((n2, k, bm), None)
    return y, x, w8, b


GROWS = {nm: [m for m in ROWS[nm] if m <= W.G_ROWS] for nm in ROWS}

if GOK and "gshapes" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m in GROWS[name]:
            for cfg in gcfgs(n, k, m):
                run_gluon(f"gshapes {name}", n, k, m, cfg, bias=b)
    W._CVT_FORCE[:] = [1]                      # the fp32 widening sequence (assemblers without the unpack)
    try:
        for name, n, k, b in SHAPES[:1] + SHAPES[-1:]:
            run_gluon(f"gshapes {name} fp32 widening", n, k, 8, gcfgs(n, k, 8)[0], bias=b)
    finally:
        W._CVT_FORCE[:] = []

if GOK and "gfull" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m in sorted({GROWS[name][0], GROWS[name][-1]}):
            for cfg in gcfgs(n, k, m):
                run_gluon(f"gfull {name}", n, k, m, cfg, bias=b, truncate=False)

if GOK and "gsplit" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m in (8, 128):
            for cfg in gcfgs(n, k, m):
                if cfg[2] == 1:
                    continue
                y0, x0, w80, b0 = run_gluon(f"gsplit {name}", n, k, m, cfg, bias=b)
                bm = W.row_class(m)
                W._GCFG_OVERRIDE[(w80.n, k, bm)] = tuple(cfg)
                try:
                    again = [W.w8_linear(x0, w80, b0, _rot=r, _kind="gluon") for r in range(cfg[2])]
                    check(f"gsplit {name} M={m} cfg {cfg}: every share arriving last gives the same bits",
                          all(torch.equal(y0, a) for a in again))
                    check(f"gsplit {name} M={m} cfg {cfg}: repeated call identical, counters 0",
                          torch.equal(W.w8_linear(x0, w80, b0, _kind="gluon"), y0)
                          and int(W._WS[DEV][1].abs().sum()) == 0)
                finally:
                    W._GCFG_OVERRIDE.pop((w80.n, k, bm), None)

if GOK and "gview" in SECTIONS:
    n, k = 4 * 128, 4608
    h8 = W.W8.of(weight(n, k))
    for rq, n_use, usable in ((1, 3, True), (4, 1, True), (16, 1, True), (2, 2, False), (4, 2, False)):
        hidden = acts(rq * 7, k)
        xv = hidden.view(rq, 7, k)[:, :n_use]
        check(f"gview: {rq} requests, {n_use} of 7 rows {'are' if usable else 'are not'} one TMA tensor",
              G.usable(xv) == usable)
        bm = W.row_class(rq * n_use)
        W._GCFG_OVERRIDE[(n, k, bm)] = G.default_cfg(201024, k, bm, SMS)        # (the head's own configuration)
        try:
            y3 = W.w8_linear(xv, h8)
            # the same rows gathered, through the kernel the strided rows took (the Triton one when not usable)
            y2 = W.w8_linear(xv.reshape(-1, k).contiguous(), h8, _kind="gluon" if usable else "triton")
            model = type("M", (), {})()
            model._ink2_w8_head = h8
            yb = W.base_logits_used(model, hidden, rq, 7, n_use)
            worst, share = compare(y3, xv.reshape(-1, k), h8)
            check(f"gview: {rq} requests, {n_use} of 7 rows: strided == gathered rows, bit for bit, within the "
                  f"tolerance", torch.equal(y3, y2) and torch.equal(yb.reshape(-1, n), y2) and worst <= 1.0,
                  f"worst {worst:.3f}")
        finally:
            W._GCFG_OVERRIDE.pop((n, k, bm), None)

if GOK and "godd" in SECTIONS:
    for n, k, m, cfg, b in ((200, 512, 5, (128, 128, 2, 2, 2), False), (72, 256, 1, (128, 64, 1, 2, 2), True),
                            (640, 1024, 33, (256, 64, 4, 4, 2), False), (130, 768, 128, (256, 128, 3, 2, 3), True),
                            (384, 2048, 64, (128, 128, 16, 2, 2), False), (201024, 256, 16, (256, 128, 1, 2, 2), True),
                            (201024, 256, 1, (128, 128, 1, 2, 2), True)):
        run_gluon("godd", n, k, m, cfg, bias=b, truncate=False)

if GOK and "gsync" in SECTIONS:
    names = ("item", "tolist", "__bool__", "__int__", "__float__", "cpu", "numpy")
    saved = {nm: getattr(torch.Tensor, nm) for nm in names}
    saved_sync = torch.cuda.synchronize
    cases = []
    for name, n, k, b in SHAPES:
        for m in (8, 128):
            for cfg in gcfgs(n, k, m):
                n2 = min(n, 4 * cfg[0])
                cases.append((W.W8.of(weight(n2, k)), acts(m, k), (torch.randn(n2, device=DEV).to(torch.bfloat16)
                                                                   if b else None), cfg))
    W.reserve(DEV, sorted({(c[0].n, c[0].k) for c in cases}))
    for w8, x, b, cfg in cases:                  # (compiled before the check: compiling may copy to the host)
        W._GCFG_OVERRIDE[(w8.n, w8.k, W.row_class(x.shape[0]))] = tuple(cfg)
        W.w8_linear(x, w8, b, _kind="gluon")
        W._GCFG_OVERRIDE.pop((w8.n, w8.k, W.row_class(x.shape[0])))
    torch.cuda.synchronize()
    ws = tuple(id(t) for t in W._WS[DEV])

    def boom(*a, **kw):
        raise RuntimeError("host synchronisation in the graph path")
    err = None
    try:
        for nm in names:
            setattr(torch.Tensor, nm, boom)
        torch.cuda.synchronize = boom
        for w8, x, b, cfg in cases:
            W._GCFG_OVERRIDE[(w8.n, w8.k, W.row_class(x.shape[0]))] = tuple(cfg)
            W.w8_linear(x, w8, b, _kind="gluon")
            W._GCFG_OVERRIDE.pop((w8.n, w8.k, W.row_class(x.shape[0])))
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        for nm, f in saved.items():
            setattr(torch.Tensor, nm, f)
        torch.cuda.synchronize = saved_sync
    check("gsync: the Gluon path (every shape, 8 and 128 rows) does no host synchronisation", err is None,
          repr(err or ""))
    check("gsync: no new workspace in those calls", ws == tuple(id(t) for t in W._WS[DEV]))

if GOK and "ggraph" in SECTIONS:
    for name, n, k, b in SHAPES:
        for m in GROWS[name]:
            cfg = gcfgs(n, k, m)[0]
            w8 = W.W8.of(weight(n, k, outliers=False))
            bias = torch.randn(n, device=DEV).to(torch.bfloat16) if b else None
            x = acts(m, k)
            bm = W.row_class(m)
            W._GCFG_OVERRIDE[(n, k, bm)] = tuple(cfg)
            try:
                W.reserve(DEV, [(n, k)])
                eager = W.w8_linear(x, w8, bias, _kind="gluon")
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    W.w8_linear(x, w8, bias, _kind="gluon")
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = W.w8_linear(x, w8, bias, _kind="gluon")
                same = True
                for _ in range(3):
                    out.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    same &= torch.equal(out, eager)
                check(f"ggraph {name} M={m} cfg {cfg}: 3 replays == eager", same and int(W._WS[DEV][1].abs().sum()) == 0)
            finally:
                W._GCFG_OVERRIDE.pop((n, k, bm), None)
            del w8

print(f"{'ALL PASS' if not FAIL else f'{len(FAIL)} FAILED: ' + ', '.join(FAIL)} ({time.time() - T0:.0f} s)")
sys.exit(1 if FAIL else 0)
