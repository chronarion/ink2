"""INK2_EMBED_HOST=1: the input embedding table in Grace memory, read in place.

The table (`model.llm.embed.weight`, 201,024 x 4,608 BF16 = 1.73 GiB) is only gathered from: a decode step reads one
row of 9 KB per request (and per draft position), a prompt chunk of 16,384 tokens reads 151 MB. After the weights are
loaded the table is copied into registered host memory and the embedding layer's weight becomes a device view of that
copy (the GB300 reads host memory at the same address); the GPU copy is freed before vLLM sizes the KV cache, so the
room can hold experts instead. The values are copied bit for bit and compared before the swap; the gather kernel is
the same, so every embedding is unchanged. The DSpark drafter uses the target's embedding layer itself
(vLLM's maybe_share_target_embed), so it reads the same view and keeps no copy of its own.

INK2_EMBED_HOST=0 (the module's default; ink2.sh sets 1) keeps the table in GPU memory."""
import os
import sys

import torch

ENABLE = os.environ.get("INK2_EMBED_HOST", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_EMBED {m}\n")
_KEEP = []          # the host copies (the views do not own them)


def to_host(module) -> int:
    """move module.weight to registered host memory; returns the GPU bytes freed"""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    w = module.weight.data
    if not (w.is_cuda and w.dim() == 2 and w.is_contiguous()) or getattr(module, "_ink2_host", False):
        return 0
    nbytes = w.numel() * w.element_size()
    host = torch.empty(w.shape, dtype=w.dtype, device="cpu")
    err = torch.cuda.cudart().cudaHostRegister(host.data_ptr(), nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(f"INK2_EMBED_HOST: cudaHostRegister failed: {err}")
    host.copy_(w)
    torch.cuda.synchronize(w.device)
    view = get_accelerator_view_from_cpu_tensor(host)
    if view.device != w.device or view.shape != w.shape or view.dtype != w.dtype:
        raise RuntimeError(f"INK2_EMBED_HOST: the device view is {view.device} {tuple(view.shape)} {view.dtype}")
    # the GPU reads the host copy: every bit as in the GPU copy (compared on the GPU, as 16-bit integers)
    step = 16384
    for a in range(0, w.shape[0], step):
        if not torch.equal(view[a:a + step].view(torch.int16), w[a:a + step].view(torch.int16)):
            raise RuntimeError(f"INK2_EMBED_HOST: rows {a}.. read from host memory differ from the GPU copy")
    module.weight.data = view
    module._ink2_host = True
    _KEEP.append(host)
    del w
    torch.cuda.empty_cache()
    _LOG(f"input embedding {tuple(view.shape)} {view.dtype}: {nbytes / 2**20:.0f} MiB moved to host memory, read in "
         f"place (all rows compared bit for bit)")
    return nbytes


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import model as M
    cls = M.Inkling2ForConditionalGeneration
    orig = cls.load_weights

    def load_weights(self, weights, *a, **kw):
        out = orig(self, weights, *a, **kw)
        to_host(self.model.embed_tokens)
        return out
    cls.load_weights = load_weights
    try:        # the drafter must use the target's layer, not a copy: say so if a later image changes that
        from vllm.models.inkling2 import dspark as D
        orig_share = D.Inkling2DSparkModel.attach_target

        def attach_target(self, target_model, *a, **kw):
            out = orig_share(self, target_model, *a, **kw)
            e = getattr(self.model, "embed_tokens", None)
            if e is target_model.model.embed_tokens:
                _LOG("the drafter reads the target's embedding layer (the same view)")
            elif e is not None:
                _LOG("note: the drafter holds an embedding layer of its own; its table stays in GPU memory")
            return out
        D.Inkling2DSparkModel.attach_target = attach_target
    except Exception as e:  # noqa: BLE001
        _LOG(f"drafter check not installed: {e!r}")
