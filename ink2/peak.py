"""The activation peak of a prompt chunk in the model's forward: two changes to Inkling2Model.forward (recompiled from
the image's source with the lines below changed) that keep less memory alive and compute the same bits.

vLLM keeps free, beside the KV cache, the largest amount of memory a forward allocates and frees (its memory profile
run: a 16,384-token prompt chunk), plus a margin of 3/4 of it. That peak comes in a late full-attention layer's
attention, and part of what is alive then is not needed any more:

INK2_DRAFT_FEATS=1 (default): the drafter's target features go straight into the drafter's buffer. DSpark (the draft
  model) reads the target's partial AttnRes block at 7 layers and the final output, per token, from one buffer of its
  own ([max tokens, 8 x hidden], vLLM's DFlash speculator). The image's forward keeps a clone of each of the 7 partial
  blocks as it passes them (7 x 144 MiB at a 16,384-token chunk, alive until the forward ends), and the speculator
  then concatenates the 8 features into a new tensor (1,152 MiB) and copies that into its buffer. Here each partial
  block is copied into its place in the drafter's buffer instead, and the speculator copies only the final output:
  the buffer holds the same values. The CUDA graphs' pool also loses the clones of its largest prompt graph (0.5 GiB).
  The buffer is written by a step's forward and read by the same step's drafter after it (one stream); rows past the
  step's tokens (CUDA-graph padding) hold the padding's features instead of an earlier step's, which the drafter
  computes in padded rows whose keys and values are not stored, as before. A step with more tokens than the buffer
  (none in a server) takes the clones.
INK2_FWD_DROP=1 (default): tensors are let go when they are no longer read. Python names in the forward's loop (the
  attention's output, the MLP input, the mixed and reduced outputs) keep the previous layer's tensors alive through the
  next layer's attention (288-576 MiB at a 16,384-token chunk), and the layer's mixed attention inputs (432 MiB in a
  full-attention layer) stay alive through its attention although the projections have read them: the forward lets go
  of the former as a layer starts, and hands the inputs to the attention in a box (Inkling2DecoderLayer.attention
  passes it on; Inkling2Attention.forward takes them out and lets go of them once projected; a module call would
  keep its arguments alive until it returns).

0 keeps the image's line for either."""
import inspect
import linecache
import os
import re
import sys
import textwrap

import torch

FEATS = os.environ.get("INK2_DRAFT_FEATS", "1") == "1"
DROP = os.environ.get("INK2_FWD_DROP", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_PEAK {m}\n")
_S = {"buf": None}
_FEAT_OLD = "aux_hidden_states.append(partial.clone())"
_FEAT_NEW = "aux_hidden_states.append(_ink2_feat(partial, len(aux_hidden_states)))"
_LOOP = "partial = stack[num_blocks]\n"
# the layer's attention call: its inputs go in a box, and the forward's name lets go of them
_CALL = re.compile(r"(attn_partial = layer\.attention\(\n(\s+)positions,\n\s+)inputs,\n")
# the attention's own forward: take the inputs out of the box; let go of them before the attention step
# (the method's source dedented: its body at 4 spaces)
_AF_TOP = "    if self.is_local:\n        x_k = x_v = x_q\n"
_AF_CALL = """    self._attention(
        positions,
        q,
        r,
        gate,
        sinks,
        k,
        v,
        self.k_sconv.dynamic_taps(x_k),
        self.v_sconv.dynamic_taps(x_v),
        tau,
        output,
    )
"""
# the loop's names that hold the previous layer's tensors (each is assigned again before it is read in a layer)
_DROP = "attn_partial = attn_reduced = attn_out = mix_args = mlp_in = moe_reduced = None"


def _ink2_feat(partial, j):
    """the partial block of the j-th target layer: copied into slot j of the drafter's buffer (that view), or a clone"""
    buf = _S["buf"]
    T, H = partial.shape
    if buf is None or T > buf.shape[0] or buf.shape[1] < (j + 1) * H or partial.dtype != buf.dtype:
        return partial.clone()
    dst = buf[:T, j * H:(j + 1) * H]
    dst.copy_(partial)
    return dst


def _in_place(buf, aux, num_tokens):
    """aux[:-1] are the views _ink2_feat returns for this buffer"""
    H = aux[-1].shape[1]
    for j, h in enumerate(aux[:-1]):
        if (h.data_ptr() != buf.data_ptr() + j * H * buf.element_size() or h.stride() != buf.stride()
                or h.shape[0] < num_tokens or h.shape[1] != H):
            return False
    return buf.shape[1] == len(aux) * H


class _Ink2Box:
    """a layer's mixed attention inputs on their way to Inkling2Attention.forward, which takes them out"""
    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x

    def take(self, is_local):
        x, self.x = self.x, None
        return x[0], (None if is_local else x[1]), (None if is_local else x[2])


def _ink2_box(inputs, _cleared):
    return _Ink2Box(inputs)


def _recompile(cls, name, src, tag):
    """cls.name recompiled from `src` in its own module's globals"""
    orig = getattr(cls, name)
    mod = sys.modules[orig.__module__]
    fname = f"<ink2-peak {cls.__name__}.{name} ({tag})>"
    linecache.cache[fname] = (len(src), None, src.splitlines(keepends=True), fname)
    ns = mod.__dict__
    ns["_ink2_feat"], ns["_ink2_box"], ns["_Ink2Box"] = _ink2_feat, _ink2_box, _Ink2Box
    had = ns.get(name, ns)
    exec(compile(src, fname, "exec"), ns)
    fn = ns.pop(name)
    if had is not ns:
        ns[name] = had
    fn.__module__, fn.__qualname__ = orig.__module__, orig.__qualname__
    setattr(cls, name, fn)


def _patch_attention():
    """Inkling2Attention.forward takes its inputs out of a box and lets go of them once projected;
    Inkling2DecoderLayer.attention passes a box on. False if the image's sources are not the expected ones."""
    from vllm.models.inkling2 import attention as A
    from vllm.models.inkling2 import model as M
    src = textwrap.dedent(inspect.getsource(A.Inkling2Attention.forward))
    src_l = inspect.getsource(M.Inkling2DecoderLayer.attention)
    if (src.count(_AF_TOP) != 1 or src.count(_AF_CALL) != 1
            or "return self.attn(positions, inputs[0], out=out)" not in src_l
            or "return self.attn(positions, inputs[0], inputs[1], inputs[2], tau, out)" not in src_l):
        return False
    src = src.replace(_AF_TOP, "    if isinstance(x_q, _Ink2Box):  # ink2: the inputs come in a box (ink2/peak.py)\n"
                               "        x_q, x_k, x_v = x_q.take(self.is_local)\n" + _AF_TOP)
    src = src.replace(_AF_CALL,
                      "    k_dynamic, v_dynamic = self.k_sconv.dynamic_taps(x_k), self.v_sconv.dynamic_taps(x_v)\n"
                      "    del x_q, x_k, x_v  # ink2: the mixed inputs are not read again\n"
                      "    self._attention(positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output)\n")
    _recompile(A.Inkling2Attention, "forward", src, "drop")
    orig = M.Inkling2DecoderLayer.attention

    def attention(self, positions, inputs, tau, out=None):
        if isinstance(inputs, _Ink2Box):
            if self.is_local:
                return self.attn(positions, inputs, out=out)
            return self.attn(positions, inputs, None, None, tau, out)
        return orig(self, positions, inputs, tau, out)
    M.Inkling2DecoderLayer.attention = attention
    return True


def _patch_forward():
    """Inkling2Model.forward recompiled from its own source with the changes that are on; which of them it has"""
    from vllm.models.inkling2 import model as M
    orig = M.Inkling2Model.forward
    src = textwrap.dedent(inspect.getsource(orig))
    done = []
    if FEATS:
        if src.count(_FEAT_OLD) == 1:
            src = src.replace(_FEAT_OLD, _FEAT_NEW)
            done.append("feats")
        else:
            _LOG("INK2_DRAFT_FEATS: the image's forward does not clone the target features as expected: off")
    if DROP:
        if src.count(_LOOP) == 1 and all(f"{n} = " in src for n in ("attn_partial", "attn_out", "mlp_in")):
            i = src.index(_LOOP)
            indent = src[src.rindex("\n", 0, i) + 1:i]
            src = src.replace(_LOOP, _LOOP + f"{indent}{_DROP}  # ink2: the previous layer's tensors\n")
            done.append("drop")
            if len(_CALL.findall(src)) == 1 and _patch_attention():
                src = _CALL.sub(lambda m: m.group(1) + "_ink2_box(inputs, (inputs := None)),\n", src)
                done.append("inputs")
            else:
                _LOG("INK2_FWD_DROP: the image's attention call is not the expected one: the inputs stay alive")
        else:
            _LOG("INK2_FWD_DROP: the image's forward loop does not start as expected: off")
    if not done:
        return done
    _recompile(M.Inkling2Model, "forward", src, "+".join(done))     # (in the module's own globals)
    return done


def install():
    """before anything wraps Inkling2Model.forward (ink2/split.py)"""
    if not FEATS and not DROP:
        return
    done = _patch_forward()
    if "feats" in done:
        from vllm.models.inkling2 import speculator as S
        cls = S.Inkling2DSparkSpeculator
        orig_load, orig_store = cls.load_draft_model, cls._store_hidden_states

        def load_draft_model(self, *args, **kwargs):
            # (the speculator is built before the model's module is imported, so this is the first of its methods
            # that runs after the patch, and before any forward)
            out = orig_load(self, *args, **kwargs)
            _S["buf"] = self.hidden_states
            _LOG(f"the drafter's target features go straight into its buffer ({self.hidden_states.shape[0]} tokens x "
                 f"{self.hidden_states.shape[1]})")
            return out

        def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
            if (aux_hidden_states and self._aux_staging is None and self.hidden_states is _S["buf"]
                    and _in_place(self.hidden_states, aux_hidden_states, num_tokens)):
                H, n = aux_hidden_states[-1].shape[1], len(aux_hidden_states) - 1
                self.hidden_states[:num_tokens, n * H:(n + 1) * H].copy_(aux_hidden_states[-1][:num_tokens])
                return
            return orig_store(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)
        cls.load_draft_model = load_draft_model
        cls._store_hidden_states = _store_hidden_states
    _LOG("forward: " + ", ".join({"feats": "the drafter's features in its buffer",
                                  "drop": "the previous layer's tensors let go",
                                  "inputs": "the attention's inputs let go once projected"}[d] for d in done))
