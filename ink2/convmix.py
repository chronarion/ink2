"""INK2_CONVMIX=1: the image's fused short-conv + AttnRes mix (sconv.conv_mix -> fused_conv_mix) at one GPU.

The image runs each layer's two short convolutions and two AttnRes mixes as four kernels unless an all-reduce workspace
exists (tensor parallelism > 1), where the hidden-stream conv runs fused with the next mix. Its model forward takes that
path when `allreduce_workspace` is set; a stand-in whose plan never fuses the all-reduce itself sends one GPU through
`conv_mix` for both sublayers (the all-reduce is the identity at one rank), two kernels per layer instead of four.
Profile runs (no conv-state cache) keep the separate kernels, as the image does."""
import os

ENABLE = os.environ.get("INK2_CONVMIX", "0") == "1"


class _NoFusedAllReduce:
    """allreduce_workspace stand-in: plan() says no sublayer's all-reduce runs fused (one rank)"""

    def plan(self, num_tokens):
        return [(False, False), (False, False)]


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import model as _model
    orig_init = _model.Inkling2Model.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        if self.allreduce_workspace is None and self.normalize_values:
            self.allreduce_workspace = _NoFusedAllReduce()
    _model.Inkling2Model.__init__ = __init__
    print("ink2: INK2_CONVMIX on (fused short conv + AttnRes mix)", flush=True)
