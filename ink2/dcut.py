"""INK2_DRAFT_CUT=1 (off by default): a verify step spends rows only on the drafts that are likely to be reached.

A step at one request verifies its drafts in one forward: row 0 carries the last token, row i + 1 the draft i.
Every row costs its experts (about 0.4 ms of a 7.9 ms step), but the row of draft i only yields a token when the
drafts 0..i are all accepted, and on hard text the third draft is reached one time in six. The drafter knows how
sure it is: a draft whose distribution has a top probability above 0.995 is accepted 95% of the time, one at
0.2-0.4 38% (12-01, unrelated conversations). So the draft step itself decides how many of its drafts are worth a
row:

    p_i = sigmoid(b_i + w * logit(t_i))      the chance that draft i is accepted when the drafts before it were,
                                             from the top probability t_i of the distribution it is sampled from
    keep draft i while p_0 * ... * p_(i-1) * p_i >= tau      (the chance that its row yields a token)

The drafts after the cut become -1. vLLM's own machinery takes it from there: a -1 draft ends the verification of
its request (the token after the last kept draft is sampled from the target's distribution, as a bonus token is), and
before the forward the rows of -1 drafts are marked as padding, which gives them no experts (the routing kernel
skips padded rows; their attention runs on a placeholder token and nothing reads its results). So a step can draft
more than before (ink2.sh: up to INK2_DRAFT_CUT_DRAFTS = 5 instead of 3 at one request) and pays the rows only
where the drafter is sure.

Measured 12-01 / 12-02 at one request against 3 drafts, all verified (the default without the cut):

    at most 5 drafts   unrelated conversations +3.5% (separate servers) to +5% (one server, the settings switched
                       through the control file); lil's essay prompt -1% (one server, 16K tokens per setting) to
                       -4% (separate servers, quick cells)
    at most 4 drafts   the essay prompt +1.6% (quick cells; +2.2% in the one-server comparison), unrelated
                       conversations +0.3%, the essay prompt with 64K tokens of context -1.6%
    at most 3 drafts   the essay prompt -3%, conversations +1.5% (one server)

A wider step costs whatever the text (per draft of the cap one more position to sample, 0.045 ms, and one more
row in the graph, 0.05-0.07 ms; the two kernels here 0.03 ms; a step is 7.9 ms), and what comes back depends on
how often the drafts past the third are accepted: on the essay prompt a fourth draft is reached and accepted in 7%
of the steps, on conversations in 24%. The drafter's confidence holds only about a third of what there is to know
about a draft's acceptance (the rest is the target's; a rule that knew the true chances would gain 6% and 13%),
and a step that ends at a cut starts the next one behind an unsure position, where first drafts are accepted less
often. So it is a trade between kinds of text, not a gain, and it is off by default: for conversational traffic.

The output distribution is unchanged, because the rule never looks at the token it decides about. Whether draft i
is verified depends on the drafts 0..i-1 (the prefix when position i is reached: the drafter's distributions are
functions of it) and on the distribution draft i is drawn from, never on draft i itself, nor on the target's logits
or random numbers of the step. Given the prefix, the token at position i is then either a speculative-sampling step
on a draft from a known distribution or a plain sample from the target: both have the target's distribution. (A
rule that looked at draft i's own probability would not: it would verify likely drafts more often than unlikely
ones and shift mass towards them.) tools/test_cut_dist.py runs vLLM's sampling and verification kernels over many
rounds with the rule, and with that biased rule as a control that must be flagged.

What does change in the fast profile: which rows share a step. There the RTX band's sums depend on the rows of the
call (its plan splits the work by them), so a token's logits move in their last bits with the number of kept
drafts, as they do with the number of requests in a step or with another drafter, and greedy texts can part at
near-ties. A step that keeps k drafts computes what a step of a server configured for k drafts computes.

  INK2_DRAFT_CUT_TAU (0.16)
  INK2_DRAFT_CUT_TOP ("0.328,-0.060,-0.135,-0.225,-0.284,-0.318,-0.308,-0.222"): w, then b by draft position
      (fitted 12-01 on unrelated conversations, each draft weighted by the chance that it is reached; lil's
      prompt held out)
  INK2_DRAFT_CUT_SAMPLED ("top"): the drafts before the decided one are judged by p_j too. "v,c0,c1,...": by
      sigmoid(c_j + v * logit(q_j)) of the probability q_j the drafter gave the token it sampled instead (no better
      on the data above)
  INK2_DRAFT_CUT_MIN (0: drafts that are never cut), INK2_DRAFT_CUT_CAP (8: the most drafts a step keeps),
  INK2_DRAFT_CUT_MAX_REQS (1: steps of one request only)
  INK2_DRAFT_CUT_CTL=<file> (development): three lines "tau min cap", "w b ...", "v c ..." (or "top"), re-read
  twice a second ("1 k k": every step keeps exactly k drafts; "default": back to the settings above)."""
import os
import sys

import torch

from vllm.triton_utils import tl, triton

ENABLE = os.environ.get("INK2_DRAFT_CUT", "0") == "1"
TAU = float(os.environ.get("INK2_DRAFT_CUT_TAU", "0.16"))
TOP = [float(x) for x in os.environ.get("INK2_DRAFT_CUT_TOP",
                                        "0.328,-0.060,-0.135,-0.225,-0.284,-0.318,-0.308,-0.222").split(",")]
_SAMP = os.environ.get("INK2_DRAFT_CUT_SAMPLED", "top")
SAMPLED = None if _SAMP == "top" else [float(x) for x in _SAMP.split(",")]
NMIN = int(os.environ.get("INK2_DRAFT_CUT_MIN", "0"))
CAP = int(os.environ.get("INK2_DRAFT_CUT_CAP", "8"))
# draft graphs of up to this many requests cut (1: steps of one request only)
MAX_REQS = int(os.environ.get("INK2_DRAFT_CUT_MAX_REQS", "1"))
CTL = os.environ.get("INK2_DRAFT_CUT_CTL", "")
MODE_REFINED, MODE_BIASED, MODE_TOP = 0, 1, 2       # (MODE_BIASED: the test's control only)
_LOG = lambda m: sys.stderr.write(f"INK2_DRAFT_CUT {m}\n")
_S = {}
MAXW = 8


@triton.jit
def _conf_kernel(cache_ptr, stride_row, stride_col, temp_ptr, idx_ptr, idx_stride, out_ptr, tok_ptr, tok_stride, V,
                 W: tl.constexpr, BLOCK: tl.constexpr):
    """one program per (request, draft position), from the draft logits the sampling kernel cached, at the request's
    temperature (temperature 1 for greedy requests): out[r, s, 0] the log of the top probability of the distribution
    the draft was sampled from, out[r, s, 1] the log probability of the sampled draft"""
    r = tl.program_id(0)
    s = tl.program_id(1)
    rs = tl.load(idx_ptr + r * idx_stride).to(tl.int64)
    if rs < 0:                              # an inert row of a padded draft graph
        return
    t = tl.load(temp_ptr + rs).to(tl.float32)
    inv = tl.where(t > 0.0, 1.0 / t, 1.0)
    base = cache_ptr + rs * stride_row + s * stride_col
    m = tl.full((), -1.0e30, tl.float32)
    acc = tl.zeros((), tl.float32)
    for off in tl.range(0, V, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(base + idx, mask=idx < V, other=-1.0e30).to(tl.float32) * inv
        m_new = tl.maximum(m, tl.max(x, axis=0))
        acc = acc * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = tl.log(acc)
    tok = tl.load(tok_ptr + r * tok_stride + s).to(tl.int64)
    xt = tl.load(base + tl.maximum(tok, 0)).to(tl.float32) * inv
    tl.store(out_ptr + (r * W + s) * 2, -lse)                   # log softmax of the largest logit
    tl.store(out_ptr + (r * W + s) * 2 + 1, xt - m - lse)


@triton.jit
def _logit(lq):
    q = tl.minimum(tl.maximum(tl.exp(lq), 1.0e-12), 1.0 - 1.0e-7)
    return tl.log(q / (1.0 - q))


@triton.jit
def _cut_kernel(lq_ptr, tok_ptr, tok_stride, par_ptr, kept_ptr, idx_ptr, idx_stride, W: tl.constexpr,
                NW: tl.constexpr):
    """one program per request: the drafts after the cut become -1; kept_ptr counts kept drafts by number (a
    histogram over all steps, for the log). par: log tau, w, v, never-cut count, mode, the most drafts kept, then
    b[8] at 8 and c[8] at 16"""
    r = tl.program_id(0)
    if tl.load(idx_ptr + r * idx_stride) < 0:   # an inert row of a padded draft graph
        return
    ltau = tl.load(par_ptr)
    w = tl.load(par_ptr + 1)
    v = tl.load(par_ptr + 2)
    nmin = tl.load(par_ptr + 3)
    mode = tl.load(par_ptr + 4)
    cap = tl.load(par_ptr + 5)
    before = tl.zeros((), tl.float32)           # log of the chance that the drafts before this one are accepted
    n = tl.zeros((), tl.int32)
    alive = tl.full((), 1, tl.int32)
    for s in tl.static_range(NW):
        ltop = tl.load(lq_ptr + (r * W + s) * 2)
        lsam = tl.load(lq_ptr + (r * W + s) * 2 + 1)
        ztop = tl.load(par_ptr + 8 + s) + w * _logit(ltop)
        zsam = tl.load(par_ptr + 16 + s) + v * _logit(lsam)
        ptop = -tl.log(1.0 + tl.exp(-ztop))     # log sigmoid
        psam = -tl.log(1.0 + tl.exp(-zsam))
        # the draft decided: its distribution's top probability (the test's biased control: its own probability)
        own = tl.where(mode == 1.0, psam, ptop)
        tok = tl.load(tok_ptr + r * tok_stride + s)
        keep = (alive != 0) & (tok >= 0) & ((before + own >= ltau) | (s < nmin)) & (s < cap)
        alive = tl.where(keep, alive, 0)
        n += keep.to(tl.int32)
        tl.store(tok_ptr + r * tok_stride + s, tl.where(keep, tok, -1))
        # the drafts after it know this draft: its own probability (mode 2: the top probability again)
        before += tl.where(mode == 2.0, ptop, psam)
    tl.store(kept_ptr + n, tl.load(kept_ptr + n) + 1)       # (a diagnostic count: a lost update is harmless)


def _params(device):
    if "par" not in _S:
        _S["par"] = torch.zeros(24, dtype=torch.float32, device=device)
        _S["kept"] = torch.zeros(MAXW + 1, dtype=torch.int64, device=device)
        set_params(TAU, TOP, SAMPLED, NMIN)
        if CTL:
            _watch()
    return _S["par"]


def set_params(tau, top, sampled, nmin, mode=None, cap=None):
    """top: [w, b...]; sampled: [v, c...] or None (the drafts before the decided one use the top probability too);
    cap: the most drafts a step keeps (None: all)"""
    cap = CAP if cap is None else cap
    import math
    if mode is None:
        mode = MODE_TOP if sampled is None else MODE_REFINED
    pad = lambda x: (list(x) + [x[-1]] * MAXW)[:MAXW]  # noqa: E731
    b = pad(top[1:] or [0.0])
    c = pad((sampled or [0.0, 0.0])[1:] or [0.0])
    v = torch.tensor([math.log(max(tau, 1e-30)), top[0], (sampled or [0.0])[0], float(nmin), float(mode), float(cap),
                      0.0, 0.0, *b, *c], dtype=torch.float32)
    _S["par"].copy_(v.to(_S["par"].device))
    _LOG(f"tau {tau:g}; the draft decided: slope {top[0]:g}, intercepts {[round(x, 3) for x in b]}; the drafts before: "
         + (f"slope {sampled[0]:g}, intercepts {[round(x, 3) for x in c]}" if mode != MODE_TOP else "the same")
         + f"; never cut: the first {nmin}; at most {cap} drafts" + ("; BIASED CONTROL" if mode == MODE_BIASED else ""))


def _watch():
    import threading
    import time

    def run():
        last = None
        torch.cuda.set_device(_S["par"].device)
        while True:
            time.sleep(0.5)
            try:
                with open(CTL) as f:
                    text = f.read().strip()
            except OSError:
                continue
            if text == last or not text:
                continue
            last = text
            try:
                lines = [ln.split() for ln in text.splitlines()] + [[], []]
                if lines[0][:1] == ["default"]:         # back to the settings of the environment
                    with torch.inference_mode():
                        _LOG(f"kept-draft histogram so far: {_S['kept'].tolist()}")
                        _S["kept"].zero_()
                        set_params(TAU, TOP, SAMPLED, NMIN)
                    continue
                tau, nmin = float(lines[0][0]), int(float(lines[0][1])) if len(lines[0]) > 1 else NMIN
                cap = int(float(lines[0][2])) if len(lines[0]) > 2 else CAP
                top = [float(x) for x in lines[1]] or TOP
                samp = None if lines[2][:1] == ["top"] else ([float(x) for x in lines[2]] or SAMPLED)
                with torch.inference_mode():        # (the tensors may have been made inside a forward)
                    _LOG(f"kept-draft histogram so far: {_S['kept'].tolist()}")
                    _S["kept"].zero_()
                    set_params(tau, top, samp, nmin, cap=cap)
            except Exception as e:  # noqa: BLE001
                _LOG(f"control file not understood: {e!r}")
    threading.Thread(target=run, daemon=True, name="ink2-draft-cut-control").start()


def setup(spec):
    """outside a graph capture: the parameter tensor and the kernels' buffers of this speculator"""
    if getattr(spec, "_ink2_cut_lq", None) is None:
        dev = spec.draft_tokens.device
        _params(dev)
        spec._ink2_cut_lq = torch.zeros((spec.max_num_reqs, MAXW, 2), dtype=torch.float32, device=dev)


def apply(spec, num_reqs, n_use, idx_map):
    """in the draft step, after its n_use positions are sampled (spec.draft_tokens[:num_reqs, :n_use], their logits
    in the cache): cut each request's drafts. idx_map: [num_reqs, n_spec] request state index of each sample row"""
    cache = spec.draft_logits
    if cache is None or cache.row_mapping is not None or n_use > MAXW or getattr(spec, "_ink2_cut_lq", None) is None:
        return
    vals, toks = cache.values, spec.draft_tokens
    V = vals.shape[-1]
    lq = spec._ink2_cut_lq
    _conf_kernel[(num_reqs, n_use)](vals, vals.stride(0), vals.stride(1), spec.temperature, idx_map, idx_map.stride(0),
                                    lq, toks, toks.stride(0), V, W=MAXW, BLOCK=8192, num_warps=8)
    _cut_kernel[(num_reqs,)](lq, toks, toks.stride(0), _S["par"], _S["kept"], idx_map, idx_map.stride(0), W=MAXW,
                             NW=n_use, num_warps=1)


def install():
    if not ENABLE:
        return
    import vllm.envs as envs
    from vllm.models.inkling2 import model as M
    from vllm.v1.worker.gpu import model_runner as mr
    R = mr.GPUModelRunner
    orig_prep = R.prepare_inputs

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        ib = orig_prep(self, scheduler_output, batch_req_state, batch_desc, num_active_loras)
        if ib.num_draft_tokens and envs.VLLM_MOE_SKIP_PADDING:
            # rows whose input is a cut draft (-1) are padding for the routing (two small kernels per step)
            n = ib.num_tokens
            torch.lt(self.input_buffers.input_ids[:n], 0, out=self.input_buffers.is_padding[:n])
        return ib
    R.prepare_inputs = prepare_inputs

    orig_embed = M.Inkling2Model.embed_input_ids

    def embed_input_ids(self, input_ids):
        return orig_embed(self, input_ids.clamp_min(0))      # (a cut draft's row carries token 0)
    M.Inkling2Model.embed_input_ids = embed_input_ids
    _LOG("on: a draft step cuts its drafts where the row after them is unlikely to yield a token")
