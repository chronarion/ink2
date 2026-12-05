"""INK2_DRAFT_TRIM (default 1): the drafter's recurrent head runs only the draft positions a step can use.

DSpark drafts a block in one pass of its five layers and then samples the block's tokens one after the other: every
position runs the recurrent (Markov) head, a product with the folded LM head (a 103 MB matrix), the soft cap and the
sampling kernels, about 45 us per position at one request. The checkpoint's block has 7 draft positions and the
image samples all of them in every step, but a step only ever verifies the first few: the draft width of its batch
size (`num_speculative_tokens_per_batch_size`: 3 at one request, 1 at 2-16), and the model runner discards the rest
(it sets them to -1). Here the loop stops at the width: 4 of 7 positions less at one request, 6 of 7 at 2-16
(measured 12-01 with the attention's side streams: +5.0 / +3.3 / +1.5% steps per second at 1 / 8 / 16 requests,
greedy texts, fixed-seed sampled texts and prompt logprobs identical).

Nothing a step uses changes. The five layers, the base logits of the whole block (one product with the LM head, read
once whatever the number of rows) and the positions that are sampled run exactly as before, on the same inputs and
seeds, so the drafts, their cached logits and with them every output are the same bit for bit. (With INK2_DRAFT_W8=1,
ink2/draftw8.py, the base logits come from an int8 copy of the head, for the sampled positions' rows only.)

The draft step is one CUDA graph per captured request count R, which serves the batch sizes (R', R] above the next
smaller captured count R'. The graph of R samples max(width(b) for b in (R', R]) positions; steps outside a graph
sample their own width. run_fullgraph checks every replay against the width its step asked for (a graph that would
sample fewer positions than the step verifies stops the engine instead of verifying stale drafts; by the dispatch
rule above this cannot happen).

INK2_DRAFT_TRIM=0: every position, as the image does.

The same loop hosts INK2_DRAFT_CUT (ink2/dcut.py), which decides after the sampling how many of a step's drafts
get a row."""
import os
import sys

import torch

from ink2 import dcut as _dcut
from ink2 import draftfuse as _fuse
from ink2 import draftw8 as _w8

ENABLE = os.environ.get("INK2_DRAFT_TRIM", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_DRAFT_TRIM {m}\n")
_STEP = {"w": None}             # the draft width of the step whose propose() is running (None: not a real step)
_BAKED = {}                     # captured request count -> positions its graph samples
_SEEN = set()
_CUT_OFF = []                   # non-empty: the draft cut failed at its first call and stays off


def _table(spec):
    """batch size -> draft width, as the scheduler builds it; None without a per-batch-size table"""
    t = getattr(spec, "_ink2_trim_table", False)
    if t is False:
        t = None
        sc = spec.vllm_config.speculative_config
        if sc is not None and sc.num_speculative_tokens_per_batch_size:
            from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
            t = build_dynamic_sd_schedule_lookup(
                sc.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=spec.vllm_config.scheduler_config.max_num_seqs,
                vllm_num_speculative_tokens=spec.vllm_config.num_scheduled_spec_tokens)
        spec._ink2_trim_table = t
    return t


def _sizes(spec):
    """request counts of the captured draft graphs (the dispatch tables of the draft's graph manager)"""
    mgr = getattr(spec, "query_cudagraph_manager", None)
    tabs = getattr(mgr, "_decode_descs", None) or {}
    return sorted({d.num_reqs for t in tabs.values() for d in t if d is not None and d.num_reqs})


def _steps(spec, num_reqs):
    """draft positions to sample in this call of _sample_sequential"""
    n_spec = spec.num_speculative_steps
    lut = _table(spec) if ENABLE else None
    if lut is None:
        return n_spec
    if torch.cuda.is_current_stream_capturing():
        sizes = _sizes(spec)
        if num_reqs not in sizes:
            if "nosize" not in _SEEN:
                _SEEN.add("nosize")
                _LOG(f"a draft graph of {num_reqs} requests is not in the dispatch table {sizes}: every position there")
            return n_spec
        prev = max((s for s in sizes if s < num_reqs), default=0)
        n = max(1, min(n_spec, max(lut[b] for b in range(prev + 1, min(num_reqs, len(lut) - 1) + 1))))
        _BAKED[num_reqs] = n
        return n
    w = _STEP["w"]
    return n_spec if w is None else max(1, min(n_spec, int(w)))


def install():
    _dcut.install()
    if not ENABLE and not _dcut.ENABLE:
        return
    from vllm.models.inkling2 import speculator as S
    cls = S.Inkling2DSparkSpeculator
    orig_sample, orig_propose, orig_capture = cls._sample_sequential, cls.propose, cls.capture

    def _sample_sequential(self, num_reqs, head_hidden):
        n_spec = self.num_speculative_steps
        n_use = min(_steps(self, num_reqs), n_spec)
        cut = _dcut.ENABLE and self.draft_logits is not None and not _CUT_OFF and num_reqs <= _dcut.MAX_REQS
        if n_use >= n_spec and not cut:
            return orig_sample(self, num_reqs, head_hidden)
        # the image's _sample_sequential (models/inkling2/speculator.py), its loop cut at n_use
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self.sample_indices[:num_sample]]
        # INK2_DRAFT_W8 (ink2/draftw8.py): the int8 head multiplies only the rows of the n_use sampled positions
        base_logits = _w8.base_logits_used(self.model, hidden, num_reqs, n_spec, n_use) if _w8.ENABLE else None
        if base_logits is None:
            base_logits = self.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        if _fuse.ENABLE and _fuse.sample_ok(self, num_reqs, n_use):
            # INK2_DRAFT_FUSE (ink2/draftfuse.py): the same loop, the recurrent head's context for the n_use positions
            # in one kernel and its step in one kernel per position
            _fuse.sample_loop(self, num_reqs, n_spec, n_use, base_logits, hidden, idx_map, sample_pos)
        else:
            context = self.model.model.markov_head.context(hidden, self.f_rnn[:num_reqs])
            state = hidden.new_zeros(num_reqs, self.model.config.markov_rank)
            prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
            for i in range(n_use):
                state, bias = self.model.markov_step(state, prev, context[i])
                if self.draft_logits is None:
                    prev = self.model.markov_argmax(base_logits[:, i], bias)
                else:
                    logits = self.model.markov_logits(base_logits[:, i], bias)
                    prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
                self.draft_tokens[:num_reqs, i] = prev
        if cut:
            # INK2_DRAFT_CUT (ink2/dcut.py): the drafts after each request's cut become -1. A failure outside a
            # capture (the first call compiles the kernels) turns the cut off for good; the graphs are captured after
            capturing = torch.cuda.is_current_stream_capturing()
            try:
                if not capturing:
                    _dcut.setup(self)
                _dcut.apply(self, num_reqs, n_use, idx_map)
            except Exception as e:  # noqa: BLE001
                if capturing:
                    raise
                _CUT_OFF.append(repr(e))
                _LOG(f"INK2_DRAFT_CUT is off: {e!r}"[:400])
        if n_use not in _SEEN:
            _SEEN.add(n_use)
            _LOG(f"a draft step of {num_reqs} request(s) samples {n_use} of {n_spec} positions"
                 + (" (captured)" if torch.cuda.is_current_stream_capturing() else ""))

    def propose(self, *args, **kwargs):
        _STEP["w"] = kwargs.get("num_speculative_tokens")
        try:
            return orig_propose(self, *args, **kwargs)
        finally:
            _STEP["w"] = None

    def capture(self, *args, **kwargs):
        if _dcut.ENABLE and not _CUT_OFF:
            try:
                _dcut.setup(self)           # (its buffers exist before the first graph is captured)
            except Exception as e:  # noqa: BLE001
                _CUT_OFF.append(repr(e))
                _LOG(f"INK2_DRAFT_CUT is off: {e!r}"[:400])
        out = orig_capture(self, *args, **kwargs)
        mgr = getattr(self, "query_cudagraph_manager", None)
        if mgr is not None and _BAKED and not getattr(mgr, "_ink2_trim_guard", False):
            run = mgr.run_fullgraph
            n_spec = self.num_speculative_steps

            def run_fullgraph(desc, *a, **kw):
                w, have = _STEP["w"], _BAKED.get(desc.num_reqs, n_spec)
                if w is not None and have < w:
                    raise RuntimeError(f"INK2_DRAFT_TRIM: the draft graph of {desc.num_reqs} requests samples {have} "
                                       f"positions, the step verifies {w}; restart with INK2_DRAFT_TRIM=0")
                return run(desc, *a, **kw)
            mgr.run_fullgraph = run_fullgraph
            mgr._ink2_trim_guard = True
            _LOG("draft graphs sample (requests: positions) "
                 + ", ".join(f"{r}: {n}" for r, n in sorted(_BAKED.items())) + f" of {n_spec}")
        return out
    cls._sample_sequential = _sample_sequential
    cls.propose = propose
    cls.capture = capture
    _LOG("the drafter samples only the draft positions a step can verify")


def install_graphs():
    """INK2_DRAFT_GRAPHS=used (default): the draft step's CUDA graphs only for the request counts that draft. The
    image captures one for every count up to the most requests (32), but a step with K = 0 drafts
    (`num_speculative_tokens_per_batch_size`: gb300 from 5 requests, rtx and rtx-fast from 17) never runs the draft
    step: the speculator returns before it (it stores the context keys and values eagerly). The graphs of those counts
    are never replayed and their memory goes to the experts. INK2_DRAFT_GRAPHS=all: every count, as the image does."""
    if os.environ.get("INK2_DRAFT_GRAPHS", "used") != "used":
        return
    from vllm.models.inkling2 import speculator as S
    cls = S.Inkling2DSparkSpeculator
    orig = cls.init_cudagraph_manager

    def init_cudagraph_manager(self, cudagraph_mode):
        orig(self, cudagraph_mode)
        mgr = getattr(self, "query_cudagraph_manager", None)
        lut = _table(self)
        if mgr is None or not mgr.cudagraph_mode or lut is None:
            return
        drafting = [b for b in range(1, len(lut)) if lut[b] > 0]
        top = max(drafting, default=0)
        if not top or all(r <= top for r in mgr.decode_max_reqs.values()):
            return
        self.query_cudagraph_manager = type(mgr)(self.vllm_config, self.device, mgr.cudagraph_mode,
                                                 decode_query_lens={q: top for q in mgr.decode_max_reqs})
        _LOG(f"draft graphs for 1-{top} requests (from {top + 1} requests no step drafts)")
    cls.init_cudagraph_manager = init_cudagraph_manager
