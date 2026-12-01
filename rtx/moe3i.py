"""Python side of moe3i (the RTX band of EXL3 / TR3 trellis experts for Inkling 2): build, weight tables, call.

    m = load()                                   # JIT build for sm_120a (cached in ./build)
    band = Band(m, experts, dev, shared=None)    # experts: list of {"gate"|"up"|"down": {"trellis", "suh", "svh"}}
                                                 # shared: {"gate_up_suh": fp16 [4608], "down_svh": fp16 [4608]} or None
    out = band(x, ids, gam)                      # x bf16 [R, 4608], ids int32 [R, 8] (local ids, -1 = not in the band),
                                                 # gam fp32 [R, 8]  ->  fp32 [R, 4608]
Bit widths come from the trellis shapes (16 K int16 per tile, K = 3, 4 or 5, per expert and projection). With a shared
vector, the experts' own copy of it may be omitted (TR3v4 stores gate_up_suh / down_svh once per layer).

The persistent kernel (peer.cuh, the end of moe3i.cu): one launch that takes call after call from a mailbox and the
layers' slots in host memory instead of a chain of launches per call, with the chain's bits:
    layers, work = peer_buffers(m, dev)          # the launch's layer table and its state, once per GPU
    band.peer_layer(layers, layer, x, out, done)   # addresses of the layer's slot as this GPU maps them
    peer_launch(m, layers, work, scratch, kmax, box, idle_s, wait_s, pref)   # on the current stream; returns at once
"""
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
H, I, TOPK = 4608, 2304, 8
FLAGS = ["-O3", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"]
SHAPES = {"gate": (H, I), "up": (H, I), "down": (I, H)}          # (in, out)


def build_key(source, include_dirs, flags):
    """16 hex digits over the source, the local headers it includes (#include "...", followed through), the flags and
    the torch build it is compiled against: the name of the build's own directory, so a binary is only ever loaded
    for the text it was built from (the JIT build itself goes by file times, which a restored tree or a state
    directory left by another version can get wrong)"""
    import hashlib
    import re
    texts, todo = {}, [("", source)]
    while todo:
        name, path = todo.pop()
        if name in texts:
            continue
        with open(path) as f:
            texts[name] = f.read()
        for inc in re.findall(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', texts[name], re.M):
            for d in (os.path.dirname(path), *include_dirs):
                if os.path.exists(os.path.join(d, inc)):
                    todo.append((inc, os.path.join(d, inc)))
                    break
    h = hashlib.sha256()
    for name in sorted(texts):
        h.update(f"{name}\0{texts[name]}\0".encode())
    h.update(" ".join([*flags, torch.__version__, str(torch.version.cuda)]).encode())
    return h.hexdigest()[:16]


def load(name="moe3i", extra=(), build=None):
    """JIT build of moe3i.cu, in a directory of `build` named by build_key(). INK2_RTX_CFLAGS: more compiler flags
    (measurement builds)"""
    from torch.utils.cpp_extension import load as _load
    extra = list(extra) + os.environ.get("INK2_RTX_CFLAGS", "").split()
    src = os.path.join(HERE, "moe3i.cu")
    bd = os.path.join(build or os.path.join(HERE, "build", name), build_key(src, [], FLAGS + extra))
    os.makedirs(bd, exist_ok=True)
    return _load(name=name, sources=[src], build_directory=bd, verbose=False, extra_cuda_cflags=FLAGS + extra)


def peer_buffers(m, dev):
    """(layer table, state) of the persistent kernel on dev: zeroed once, then the kernel's own"""
    layers = torch.zeros(m.PEER_LAYERS * m.PEER_LAYER_BYTES, dtype=torch.uint8, device=dev)
    work = torch.zeros(m.PEER_WORK_BYTES, dtype=torch.uint8, device=dev)
    assert work.data_ptr() % 128 == 0
    return layers, work


def peer_launch(m, layers, work, scratch, kmax, box, idle_s=2.0, wait_s=2.0, pref=0):
    """the persistent kernel on the current stream of the table's GPU. box: address of the mailbox (m.PEER_BOX_BYTES
    of host memory as this GPU maps it); it leaves after idle_s without a call (0: never); a wait inside a call that
    takes longer than wait_s stops it; pref: between two calls it pulls the weights of up to this many experts of the
    next layer's last call into the GPU's cache (0: none)"""
    idle_ns = max(1, round(idle_s * 1e9)) if idle_s > 0 else 0
    m.peer_launch(layers, work, *scratch, int(kmax), int(box), idle_ns, max(1, round(wait_s * 1e9)), int(pref))


def tensor_bits(trellis, proj):
    k, n = SHAPES[proj]
    assert trellis.dtype == torch.int16 and trellis.dim() == 3 and trellis.shape[:2] == (k // 16, n // 16), \
        f"{proj}: trellis {tuple(trellis.shape)}"
    K = trellis.shape[2] // 16
    assert trellis.shape[2] == 16 * K and 3 <= K <= 5, f"{proj}: {trellis.shape[2]} int16 per tile (K 3..5 supported)"
    return K


class Band:
    """One layer's band: per local id the trellis / suh / svh of gate, up, down (device tensors; several local ids may
    share one expert's tensors), the bit-width table, optionally the layer-shared gate / up input vector and down output
    vector. Holds the pointer tables and the scratch (one scratch can serve every layer: the chain leaves it clean)."""

    def __init__(self, m, experts, dev, scratch=None, shared=None):
        self.m, self.dev, self.nb = m, dev, len(experts)
        assert 1 <= self.nb <= m.NBMAX, f"band size {self.nb} > {m.NBMAX}"
        shared = shared or {}
        self.gsu = shared.get("gate_up_suh")
        self.dsv = shared.get("down_svh")
        for name, v in (("gate_up_suh", self.gsu), ("down_svh", self.dsv)):
            if v is not None:
                assert v.dtype == torch.float16 and v.numel() == H, f"{name}: fp16 [{H}]"
        self.gsu = self.gsu.to(dev).contiguous().view(-1) if self.gsu is not None else None
        self.dsv = self.dsv.to(dev).contiguous().view(-1) if self.dsv is not None else None
        self.keep, self.tabs = [], []
        kb = [[tensor_bits(e[p]["trellis"], p) for e in experts] for p in ("gate", "up", "down")]
        for proj in ("gate", "up", "down"):
            for key in ("trellis", "suh", "svh"):
                ts = []
                for e in experts:
                    t = e[proj].get(key)
                    if t is None:          # a vector the layer shares: the shared copy's pointer (never read per expert)
                        assert (key == "suh" and proj != "down" and self.gsu is not None) or \
                               (key == "svh" and proj == "down" and self.dsv is not None), f"{proj}.{key} missing"
                        t = self.gsu if key == "suh" else self.dsv
                    t = t.to(dev).contiguous()
                    ts.append(t)
                self.keep += ts
                self.tabs.append(torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64, device=dev))
        self.kbits = torch.tensor(kb, dtype=torch.int8, device=dev).contiguous()
        self.kmax = max(max(k) for k in kb)
        self.scr = scratch if scratch is not None else m.scratch(dev)
        self.empty = torch.empty(0, dtype=torch.int32, device=dev)
        self.empty_h = torch.empty(0, dtype=torch.float16, device=dev)

    def peer_layer(self, layers, layer, x, out, done):
        """this band as entry `layer` of a persistent kernel's table; x, out, done: addresses of the layer's slot (bf16
        rows, the fp32 partial, the done word) as the band's GPU maps them"""
        g, u, d = self.tabs[0:3], self.tabs[3:6], self.tabs[6:9]
        self.m.peer_layer(layers, int(layer), int(x), int(out), int(done), self.nb, self.kbits,
                          self.kmax, *g, *u, *d, self.gsu if self.gsu is not None else self.empty_h,
                          self.dsv if self.dsv is not None else self.empty_h)

    def forward(self, x, ids, gam, out=None, rows=None, round_bf16=False, stages=31, rot_all=False):
        """rows: optional int32 [1] device word with the live row count (<= x.shape[0]): one CUDA graph for every count;
        stages: the kernels to launch (bits: 1 rot, 2 a, 4 act, 8 b, 16 fin); rot_all: rot rotates every row (it then reads
        no ids: the early band rotates before the routing exists)"""
        if out is None:
            out = torch.empty(x.shape[0], H, dtype=torch.float32, device=self.dev)
        g, u, d = self.tabs[0:3], self.tabs[3:6], self.tabs[6:9]
        self.m.forward(x, ids, gam, self.nb, self.kbits, self.kmax, *g, *u, *d,
                       self.gsu if self.gsu is not None else self.empty_h, self.dsv if self.dsv is not None else self.empty_h,
                       *self.scr, out, self.empty if rows is None else rows, round_bf16, int(stages), bool(rot_all))
        return out

    __call__ = forward
