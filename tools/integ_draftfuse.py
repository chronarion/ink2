"""tools/test_draftfuse.py's integration section: one draft step of a small DSpark drafter made of the image's own
classes (vllm/models/inkling2/dspark.py, speculator.py; their __init__ skipped: the attributes set here), run with
the image's methods and with INK2_DRAFT_FUSE's, from the same state:
  - the draft graph's context step (_prepare_graph_forward): f_rnn, every layer's 8-bit cache;
  - the drafter's forward (embedding, 5 layers, final norm): every attention call's inputs (q, the layer's cache),
    the output rows;
  - the trimmed sampling loop (ink2/draftw.py, with INK2_DRAFT_W8's int8 head and fold): the cached draft logits and
    the drafts, at 1 request (3 positions) and 3 requests (1 position);
  - the same step with the drafter's cache not the 8-bit kind (KV_BITS=16 in the server): the context step and the
    attention take the image's code and stores, the embedding and the sampling stay fused: the image's results.
The attention is replaced in both runs (it records its inputs and returns q), and so are the products and
flashinfer's norms (torch code); without a GPU also the image's kernels that need libdevice (its 8-bit store, gate,
soft-cap, SiLU), and the fused kernels run in Triton's interpreter. With a GPU (--gpu) the image's Triton kernels are
the real ones, and the fused draft step is also captured in a CUDA graph and replayed."""
import types

import torch

H, HQ, HK, D, INTER, NL, TAPS, RANK, V, BQ = 256, 16, 2, 128, 512, 5, 3, 64, 1000, 8
NSPEC, MAXR, MAXT, N, NB, EPS = BQ - 1, 4, 64, 64, 24, 1e-6


class nosync:
    """inside (when on): reading a tensor's value on the host raises (a CUDA graph cannot contain it)"""
    NAMES = ("item", "tolist", "cpu", "__bool__", "__int__", "__float__", "numpy")

    def __init__(self, on):
        self.on, self.saved = on, {}

    def __enter__(self):
        if self.on:
            def boom(*a, **k):
                raise RuntimeError("host synchronisation in the fused draft step")
            for n in self.NAMES:
                self.saved[n] = getattr(torch.Tensor, n)
                setattr(torch.Tensor, n, boom)
            self.saved["sync"] = torch.cuda.synchronize
            torch.cuda.synchronize = boom

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            if n == "sync":
                torch.cuda.synchronize = f
            else:
                setattr(torch.Tensor, n, f)
        return False


def graph_check(spec, model, raws, R, T, draftw, S):
    """the fused draft step (context step, forward, sampling) captured in a CUDA graph and replayed on new inputs ==
    the same step run eagerly on those inputs, bit for bit"""
    import types as _t
    spec.query_cudagraph_manager = _t.SimpleNamespace(_decode_descs={BQ: [_t.SimpleNamespace(num_reqs=R)]})
    lut = spec._ink2_trim_table
    width = max(lut[b] for b in range(1, min(R, len(lut) - 1) + 1))    # (what draftw bakes into a graph of R)
    snap = [r_.clone() for r_ in raws]

    def step():
        S.Inkling2DSparkSpeculator._prepare_graph_forward(spec, R, None)
        hidden = model(spec.input_buffers.input_ids[:T], spec.input_buffers.positions[:T])
        spec._sample_sequential(R, hidden)

    def reset():
        for r_, s0 in zip(raws, snap):
            r_.copy_(s0)
        spec.draft_logits.values.zero_()
        spec.draft_tokens.fill_(-7)

    def result():
        return ([r_.clone() for r_ in raws], spec.draft_logits.values.clone(), spec.draft_tokens[:R, :width].clone(),
                spec.f_rnn[:R].clone())

    draftw._STEP["w"] = width
    cur = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        for _ in range(2):
            reset()
            step()
    cur.wait_stream(side)
    reset()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    # new inputs in the same buffers: features, anchors, the previous verify's lengths
    gen = torch.Generator(device="cpu").manual_seed(7 + R)
    spec.hidden_states.copy_((torch.randn(spec.hidden_states.shape, generator=gen) * 2).to(torch.bfloat16))
    spec.input_buffers.input_ids[:T:BQ] = torch.randint(1, V, (R,), generator=gen).to(torch.int32).cuda()
    spec._num_rejected[:R] = 0
    reset()
    g.replay()
    torch.cuda.synchronize()
    got = result()
    reset()
    step()
    torch.cuda.synchronize()
    ref = result()
    same = all(torch.equal(x, y) for x, y in zip(got[0], ref[0])) and all(torch.equal(x, y) for x, y in
                                                                         zip(got[1:], ref[1:]))
    del spec.query_cudagraph_manager
    return [(f"integ R={R}: the fused draft step in a CUDA graph, replayed on new inputs == eager ({width} "
             f"position(s))", same, "")]


def run(dev, gpu):
    from ink2 import draftfuse as F
    from ink2 import draftw
    from ink2 import draftw8 as W
    from ink2 import kv8
    from vllm.models.inkling2 import dspark as DS
    from vllm.models.inkling2 import speculator as S
    g = torch.Generator(device="cpu").manual_seed(1)
    res = []

    def bf(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(dev)

    # ---- torch stand-ins for what the CPU cannot run (both runs use them) ----
    calls = []

    def attention(q, key_cache, value_cache, out, *, block_table, cache_seqlens, cu_seqlens_q, block, window,
                  num_splits):
        calls.append((q.clone(), key_cache.clone(), block_table.clone(), cache_seqlens.clone(), block, window))
        out.copy_(q.reshape(out.shape))
    DS.block_decode_attention = attention
    DS.plan_decode_attention = lambda *a: 1
    DS.tensor_model_parallel_all_gather = lambda x: x
    DS.all_reduce_add_rmsnorm = lambda x, residual, norm: norm(x, residual)

    # the products and flashinfer's norms as torch code in both runs and on both devices (on the GPU flashinfer's CuTe
    # DSL kernels would compile for every new shape of this small drafter)
    def linear(x, w, out=None):
        y = (x.float() @ w.float().T).to(torch.bfloat16)
        return out.copy_(y) if out is not None else y

    def rmsnorm(x, w, eps):
        xf = x.float()
        inv = 1.0 / torch.sqrt((xf * xf).sum(-1, keepdim=True) / x.shape[-1] + eps)
        return (xf * inv * w.float()).to(torch.bfloat16)

    def fused_add_rmsnorm(x, residual, w, eps):
        s = x.float() + residual.float()
        residual.copy_(s.to(torch.bfloat16))
        inv = 1.0 / torch.sqrt((s * s).sum(-1, keepdim=True) / s.shape[-1] + eps)
        x.copy_((s * inv * w.float()).to(torch.bfloat16))
    DS.linear, DS.rmsnorm, DS.fused_add_rmsnorm = linear, rmsnorm, fused_add_rmsnorm
    if not gpu:
        def tanh_i(x):
            e = torch.exp(-2.0 * x.abs())
            t = (1.0 - e) / (1.0 + e)
            return torch.where(x < 0, -t, t)

        def markov_gate(raw, state):
            r = lambda x: x.float().to(torch.bfloat16).float()  # noqa: E731
            k = state.shape[1]
            gate, cand, out = r(raw[:, :k]), r(raw[:, k:2 * k]), r(raw[:, 2 * k:])
            gate = r(1.0 / (1.0 + torch.exp(-gate)))
            cand = r(tanh_i(cand))
            keep = r(gate * state.float())
            update = r(r(1.0 - gate) * cand)
            return (keep + update).to(torch.bfloat16), tanh_i(out).to(torch.bfloat16)

        def add_softcap(a, b, sc):
            x = (a.float() + b.float()).to(torch.bfloat16).float() / sc
            return (tanh_i(x) * sc).to(torch.bfloat16)

        def silu_and_mul(x):
            gt, up = x.float().chunk(2, -1)
            return (gt / (1.0 + torch.exp(-gt)) * up).to(torch.bfloat16)

        def store_rows(k, v, kv_cache, slot_mapping):
            nb, h, n, c = kv_cache.shape
            d = c // 2
            raw = torch.as_strided(kv_cache, (nb, kv_cache.stride(0)), (kv_cache.stride(0), 1))
            data = n * h * c
            sel = slot_mapping >= 0
            if not bool(sel.any()):
                return
            blk, pos = slot_mapping[sel] // n, slot_mapping[sel] % n
            codes, eb = kv8.encode_ref(torch.stack([k[sel], v[sel]], 2))
            raw[:, :data].view(nb, n, h, 2, d)[blk, pos] = codes
            raw[:, data:data + n * h * 2 * kv8.G].view(nb, h, 2, n, kv8.G).permute(0, 3, 1, 2, 4)[blk, pos] = eb

        class TargetNorm(torch.nn.Module):          # the target's embed_norm (ops/norm.py's arithmetic)
            def __init__(self, w, eps):
                super().__init__()
                self.weight, self.eps = torch.nn.Parameter(w[None], requires_grad=False), eps

            def forward(self, x):
                xf = x.float()
                rstd = torch.rsqrt((xf * xf).sum(-1, keepdim=True) / xf.shape[-1] + self.eps)
                return (xf * rstd * self.weight[0].float()).to(torch.bfloat16)
        DS.markov_gate, DS.add_softcap, DS.silu_and_mul = markov_gate, add_softcap, silu_and_mul
        kv8.store_rows = store_rows
    else:
        from vllm.models.inkling2.model import Inkling2RMSNorm

        def TargetNorm(w, eps):                     # noqa: N802  (bf16 weights, as the served model's)
            m = Inkling2RMSNorm(H, eps, out_dtype=None)
            m.weight.data = w[None].clone()
            return m

    writes = []                                     # the image's K / V stores (context step and layers)

    def _write_kv(self, k, v, slot_mapping):
        writes.append(1)
        kv8.store_rows(k, v, self.attn.kv_cache, slot_mapping)
    DS.Inkling2DraftSelfAttention._write_kv = _write_kv

    # the image's methods, then INK2_DRAFT_W8 / the trimmed loop / INK2_DRAFT_FUSE installed over them
    W.install(DS)
    draftw.install()
    orig = {"dec": DS.Inkling2DSparkDecoder.forward, "attn": DS.Inkling2DraftSelfAttention.forward,
            "prep": S.Inkling2DSparkSpeculator._prepare_graph_forward}
    F.install()
    fused = {"dec": DS.Inkling2DSparkDecoder.forward, "attn": DS.Inkling2DraftSelfAttention.forward,
             "prep": S.Inkling2DSparkSpeculator._prepare_graph_forward}

    def use(which):
        DS.Inkling2DSparkDecoder.forward = which["dec"]
        DS.Inkling2DraftSelfAttention.forward = which["attn"]
        S.Inkling2DSparkSpeculator._prepare_graph_forward = which["prep"]
        F.ENABLE = which is fused

    # ---- the drafter, from the image's classes ----
    def new(cls):
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        return m

    def lin(n, k, bias=False):
        m = torch.nn.Module()
        m.weight = torch.nn.Parameter(bf(n, k, scale=k ** -0.5), requires_grad=False)
        if bias:
            m.bias = torch.nn.Parameter(bf(n, scale=0.1), requires_grad=False)
        return m

    def norm(n):
        m = DS._RMSNorm(n, EPS)
        m.weight.data = (1 + 0.1 * torch.randn(n, generator=g)).to(torch.bfloat16).to(dev)
        return m

    raws = []
    layers = torch.nn.ModuleList()
    for i in range(NL):
        a = new(DS.Inkling2DraftSelfAttention)
        a.head_dim, a.num_heads, a.num_kv_heads = D, HQ, HK
        a.q_size, a.kv_size, a.eps, a.block, a.is_local = HQ * D, HK * D, EPS, BQ, i != 2
        a.qkv_proj, a.kv_proj_ctx, a.o_proj = lin((HQ + 2 * HK) * D, H), lin(2 * HK * D, H), lin(H, HQ * D)
        a.q_norm, a.k_norm, a.k_norm_ctx = norm(D), norm(D), norm(D)
        _, _, page = kv8.page_bytes(N, HK, D)
        raw = torch.zeros(NB, page, dtype=torch.uint8, device=dev)
        raws.append(raw)
        a.attn = types.SimpleNamespace(kv_cache=torch.as_strided(raw, (NB, HK, N, 2 * D), (page, 2 * D, HK * 2 * D, 1)),
                                       layer_name=f"l{i}")
        a.window = 1024 + BQ if a.is_local else 0
        a.register_buffer("cu_seqlens_q", torch.arange(MAXR + 1, dtype=torch.int32, device=dev) * BQ,
                          persistent=False)
        mlp = new(DS.Inkling2DraftMLP)
        mlp.gate_up_proj, mlp.down_proj = lin(2 * INTER, H), lin(H, INTER)
        ly = new(DS.Inkling2DraftLayer)
        ly.input_layernorm, ly.post_attention_layernorm, ly.dflare_norm = norm(H), norm(H), norm(H)
        ly.self_attn, ly.mlp = a, mlp
        layers.append(ly)
    mh = new(DS.Inkling2MarkovHead)
    mh.markov_rank = RANK
    mh.markov_w1 = torch.nn.Embedding(V, RANK, _weight=bf(V, RANK, scale=0.5), _freeze=True)
    mh.rnn_proj = lin(3 * RANK, 2 * RANK + 2 * H, bias=True)
    mh.hidden_out = lin(H, RANK, bias=True)
    mh.dflare_norm = norm(H)
    cfg = types.SimpleNamespace(hidden_size=H, draft_block_size=BQ, markov_rank=RANK, vocab_size=V,
                                final_logit_softcapping=30.0, num_hidden_layers=NL, rms_norm_eps=EPS)
    dec = new(DS.Inkling2DSparkDecoder)
    dec.config, dec.layers, dec.norm, dec.markov_head = cfg, layers, norm(H), mh
    dec.fuse_weight = torch.nn.Parameter(torch.randn(NL + 1, TAPS, generator=g).to(dev), requires_grad=False)
    dec.mask_embed = torch.nn.Parameter(bf(H), requires_grad=False)
    dec.register_buffer("fuse_alpha", torch.softmax(dec.fuse_weight.float(), -1))
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    f = torch.arange(8192, dtype=torch.float64)[:, None] * inv[None, :]
    dec.cos_sin_cache = torch.cat([f.cos(), f.sin()], -1).float().to(dev)
    dec.embed_tokens = torch.nn.Embedding(V, H, _weight=bf(V, H, scale=0.05), _freeze=True)
    dec.embed_norm = TargetNorm((1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16).to(dev), 1e-5)
    model = new(DS.Inkling2DSparkModel)
    model.config, model.model, model.lm_head = cfg, dec, lin(V, H)
    model.max_num_reqs = MAXR
    mh.fold(model.lm_head.weight)
    mh.rnn_bias = mh.rnn_proj.bias.float()
    model.vocab_offset, model.valid_vocab = 0, V
    W.convert_head(model)                                   # the int8 head copy and fold (INK2_DRAFT_W8)
    W.reserve(dev, [(V, H), (V, RANK)])
    F._state(model)
    object.__setattr__(dec, "_ink2_fuse_owner", model)
    res.append(("integ: the drafter's fuse state applies (stacked norms, one GPU, 8-bit cache)",
                model._ink2_fuse.ok and F._kv8_ok(), f"{NL} layers, taps {TAPS}"))

    # ---- the speculator ----
    spec = S.Inkling2DSparkSpeculator.__new__(S.Inkling2DSparkSpeculator)
    spec.model = model
    spec.num_speculative_steps, spec.num_query_per_req, spec.max_num_tokens = NSPEC, BQ, MAXT
    spec._aux_staging, spec.supports_decode_metadata_update, spec._layer_group_idx = None, False, [0, 1, 2, 1, 0]
    spec.hidden_states = bf(MAXT, TAPS * H, scale=2.0)
    spec.target_input_buffers = types.SimpleNamespace(query_start_loc=torch.zeros(MAXR + 1, dtype=torch.int32,
                                                                                  device=dev))
    spec._num_rejected = torch.zeros(MAXR, dtype=torch.int32, device=dev)
    spec._context_slot_mappings = torch.full((3, MAXT), -1, dtype=torch.int64, device=dev)
    spec.context_positions = torch.zeros(MAXT, dtype=torch.int64, device=dev)
    spec.input_buffers = types.SimpleNamespace(input_ids=torch.zeros(MAXT, dtype=torch.int32, device=dev),
                                               positions=torch.zeros(MAXT, dtype=torch.int64, device=dev))
    spec.sample_indices = torch.zeros(MAXR * NSPEC, dtype=torch.int64, device=dev)
    spec.sample_pos = torch.zeros(MAXR * NSPEC, dtype=torch.int64, device=dev)
    spec.sample_idx_mapping = torch.full((MAXR * NSPEC,), -1, dtype=torch.int64, device=dev)
    spec._anchor_idx = torch.arange(MAXR, dtype=torch.int64, device=dev) * BQ
    spec.draft_tokens = torch.zeros(MAXR, NSPEC, dtype=torch.int64, device=dev)
    spec.draft_logits = types.SimpleNamespace(values=torch.zeros(MAXR + 2, NSPEC, V, dtype=torch.bfloat16,
                                                                 device=dev), row_mapping=None)
    spec.temperature = torch.tensor([1.0, 0.7, 1.0, 1.3, 1.0, 1.0], device=dev)
    spec.seeds = torch.arange(6, dtype=torch.int64, device=dev) * 7919 + 13
    spec._step_cols = torch.arange(NSPEC, dtype=torch.int32, device=dev)
    spec.use_fp64_gumbel, spec._d2t_scatter_index, spec.draft_watermarker = False, None, None
    spec.acceptance_estimator = None
    spec.f_rnn = torch.zeros(MAXR, H, dtype=torch.bfloat16, device=dev)
    spec._ink2_trim_table = [0, 3, 1, 1, 1, 1, 1]          # draft width by batch size (ink2/draftw.py)

    for R, width in ((1, 3), (3, 1)):
        T = R * BQ
        mc = spec._num_graph_context_tokens(R)
        # the step's inputs: the previous verify's rows (accepted / rejected), context positions and slots, the
        # block's tokens, positions and slots, the sampling rows
        lens = torch.randint(1, BQ + 1, (R,), generator=g)
        qsl = torch.zeros(R + 1, dtype=torch.int32)
        qsl[1:] = lens.cumsum(0)
        spec.target_input_buffers.query_start_loc[:R + 1] = qsl.to(dev)
        spec._num_rejected[:R] = torch.minimum(torch.randint(0, 3, (R,), generator=g), lens - 1).to(torch.int32).to(dev)
        spec.hidden_states.copy_(bf(MAXT, TAPS * H, scale=2.0))
        last = torch.randint(100, 3000, (R,), generator=g)
        cpos = torch.zeros(mc, dtype=torch.int64)
        for r in range(R):
            cpos[qsl[r]:qsl[r + 1]] = last[r] - lens[r] + 1 + torch.arange(int(lens[r]))
        spec.context_positions[:mc] = cpos.to(dev)
        perm = torch.randperm(NB * N - 1, generator=g) + 1
        spec._context_slot_mappings.fill_(-1)
        for gi in range(3):
            s = perm[gi * mc:(gi + 1) * mc].clone()
            s[mc // 2] = -1                                 # a rejected row: no store
            spec._context_slot_mappings[gi, :mc] = s.to(dev)
        ids = torch.zeros(T, dtype=torch.int32)
        ids[::BQ] = torch.randint(1, V, (R,), generator=g).to(torch.int32)
        spec.input_buffers.input_ids[:T] = ids.to(dev)
        qpos = (last[:, None] + 1 + torch.arange(BQ)[None, :]).reshape(-1)
        spec.input_buffers.positions[:T] = qpos.to(dev)
        qslots = (perm[3 * mc:3 * mc + T]).to(dev)
        for r in range(R):
            spec.sample_indices[r * NSPEC:(r + 1) * NSPEC] = torch.arange(1, BQ, device=dev) + r * BQ
            spec.sample_pos[r * NSPEC:(r + 1) * NSPEC] = qpos[r * BQ + 1:(r + 1) * BQ].to(dev)
            spec.sample_idx_mapping[r * NSPEC:(r + 1) * NSPEC] = r + 1
        md = types.SimpleNamespace(slot_mapping=qslots, seq_lens=(last + 1 + BQ).to(torch.int32).to(dev)[:R],
                                   block_table=torch.arange(R * 4, dtype=torch.int32, device=dev).view(R, 4))
        for ly in layers:
            ly.self_attn._metadata = lambda md=md: md
        draftw._STEP["w"] = width
        state0 = [r_.clone() for r_ in raws]
        out = {}
        draft8 = kv8.DRAFT
        # fused-kv16: the drafter's cache not the 8-bit kind (KV_BITS=16 in the server): the context step and the
        # layers' attention take the image's code (its K / V stores), the embedding and the sampling stay fused. The
        # cache here keeps the 8-bit layout and the image's stores write it, so the result must be the image's; no
        # synchronisation check in that run (the CPU stand-in of the image's store reads a flag on the host)
        for name, which, markov, kv16 in (("image", orig, True, False), ("fused", fused, True, False),
                                          ("fused-m0", fused, False, False), ("fused-kv16", fused, True, True)):
            F.MARKOV = markov
            kv8.DRAFT = draft8 and not kv16
            for r_, s0 in zip(raws, state0):
                r_.copy_(s0)
            spec.f_rnn.zero_()
            spec.draft_logits.values.zero_()
            spec.draft_tokens.fill_(-7)
            calls.clear()
            writes.clear()
            use(which)
            with nosync(which is fused and not kv16):
                S.Inkling2DSparkSpeculator._prepare_graph_forward(spec, R, None)
            ctx_caches = [r_.clone() for r_ in raws]
            f_rnn = spec.f_rnn[:R].clone()
            with nosync(which is fused and not kv16):
                hidden = model(spec.input_buffers.input_ids[:T], spec.input_buffers.positions[:T])
                spec._sample_sequential(R, hidden)
            out[name] = dict(ctx=ctx_caches, f_rnn=f_rnn, calls=list(calls), caches=[r_.clone() for r_ in raws],
                             hidden=hidden.clone(), logits=spec.draft_logits.values.clone(),
                             drafts=spec.draft_tokens[:R, :width].clone(), writes=len(writes))
        kv8.DRAFT = draft8
        use(fused)
        F.MARKOV = True
        a, b, b0 = out["image"], out["fused"], out["fused-m0"]
        # on the CPU the image's arithmetic is reproduced exactly; on the GPU the fused kernels sum in other orders and
        # norm with one formula where the image calls flashinfer: compare within a small relative error there
        rel = lambda x, y: float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-30))  # noqa: E731
        nctx = sum(int((x != y).sum()) for x, y in zip(a["ctx"], b["ctx"]))
        written = sum(int((x != 0).sum()) for x in a["ctx"])
        ok = (torch.equal(a["f_rnn"], b["f_rnn"]) and nctx == 0) if not gpu else (
            rel(b["f_rnn"], a["f_rnn"]) < 5e-3 and nctx <= written // 100)
        res.append((f"integ R={R}: context step (no host synchronisation): f_rnn and the 5 layers' 8-bit caches "
                    f"== the image's", ok, f"({nctx} of {written} written cache bytes differ, f_rnn rel. error "
                                           f"{rel(b['f_rnn'], a['f_rnn']):.1e})"))
        same_meta = len(a["calls"]) == len(b["calls"]) == NL and all(
            torch.equal(x[2], y[2]) and torch.equal(x[3], y[3]) and x[4:] == y[4:] for x, y in zip(a["calls"], b["calls"]))
        q_err = max((rel(y[0], x[0]) for x, y in zip(a["calls"], b["calls"])), default=1.0)
        c_diff = sum(int((x[1] != y[1]).sum()) for x, y in zip(a["calls"], b["calls"]))
        c_all = sum(int((x[1] != 0).sum()) for x in a["calls"])
        ok = same_meta and ((q_err == 0 and c_diff == 0) if not gpu else (q_err < 2e-2 and c_diff <= c_all // 50))
        res.append((f"integ R={R}: every layer's attention gets the same q, 8-bit cache (context + block rows), "
                    f"block table, lengths, window", ok, f"(q rel. error {q_err:.1e}, cache bytes differing {c_diff} "
                                                         f"of {c_all})"))
        nh = int((a["hidden"] != b["hidden"]).sum())
        eh = rel(b["hidden"], a["hidden"])
        res.append((f"integ R={R}: drafter output == the image's", nh == 0 if not gpu else eh < 2e-2,
                    f"({nh} of {a['hidden'].numel()} differ, rel. error {eh:.1e})"))
        nl = int((a["logits"] != b["logits"]).sum())
        el = rel(b["logits"], a["logits"])
        ok = (nl == 0 and torch.equal(a["drafts"], b["drafts"])) if not gpu else el < 2e-2
        res.append((f"integ R={R}: draft logits cache ({width} position(s)) and drafts == the image's", ok,
                    f"({nl} logits differ, rel. error {el:.1e}; drafts {a['drafts'].tolist()} / "
                    f"{b['drafts'].tolist()})"))
        nl0 = int((a["logits"] != b0["logits"]).sum())
        el0 = rel(b0["logits"], a["logits"])
        ok = (nl0 == 0 and torch.equal(a["drafts"], b0["drafts"])) if not gpu else el0 < 2e-2
        res.append((f"integ R={R}: with INK2_DRAFT_FUSE_MARKOV=0 (the image's Markov step) the same", ok,
                    f"({nl0} logits differ, rel. error {el0:.1e}; drafts {b0['drafts'].tolist()})"))
        res.append((f"integ R={R}: the drafts were written ({width} of {NSPEC} positions)",
                    bool((b["drafts"] >= 0).all()) and bool((b["logits"][1:R + 1, :width] != 0).any(-1).all()), ""))
        k16 = out["fused-kv16"]
        n16 = sum(int((x != y).sum()) for x, y in zip(a["caches"], k16["caches"]))
        q16 = max((rel(y[0], x[0]) for x, y in zip(a["calls"], k16["calls"])), default=1.0)
        same16 = len(k16["calls"]) == NL and all(torch.equal(x[2], y[2]) and torch.equal(x[3], y[3]) and x[4:] == y[4:]
                                                 for x, y in zip(a["calls"], k16["calls"]))
        e16 = (rel(k16["hidden"], a["hidden"]), rel(k16["logits"], a["logits"]))
        # the context step is the image's in both runs (the same bits on either device); the stores: the image's in
        # this run as many as in the image's run, none in the fused run
        ok = (same16 and a["writes"] == k16["writes"] > 0 and b["writes"] == 0 and torch.equal(a["f_rnn"], k16["f_rnn"])
              and all(torch.equal(x, y) for x, y in zip(a["ctx"], k16["ctx"])))
        if not gpu:
            ok &= (n16 == 0 and q16 == 0 and torch.equal(a["hidden"], k16["hidden"])
                   and torch.equal(a["logits"], k16["logits"]) and torch.equal(a["drafts"], k16["drafts"]))
        else:
            ok &= n16 <= c_all // 50 and q16 < 2e-2 and e16[0] < 2e-2 and e16[1] < 2e-2
        res.append((f"integ R={R}: with the drafter's cache not 8-bit (KV_BITS=16) the context step and attention take "
                    f"the image's code, the embedding and the sampling stay fused: the same as the image's", ok,
                    f"(K / V stores image {a['writes']}, fused {b['writes']}, this run {k16['writes']}; cache bytes "
                    f"differing {n16}, q rel. error {q16:.1e}, output / logits rel. error {e16[0]:.1e} / {e16[1]:.1e}; "
                    f"drafts {k16['drafts'].tolist()})"))
        if gpu:
            res.extend(graph_check(spec, model, raws, R, T, draftw, S))
    return res
