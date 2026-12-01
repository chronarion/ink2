"""INK2_BAND_PEER=1 (with INK2_MEGA=1): the RTX band as one persistent kernel per forward of the model, instead of a
chain of five launches per layer behind an event of the serving GPU.

Without it, every decode call of a layer with a band runs like this: the routing kernel writes the band's slot, an
event lets the RTX stream go, a kernel stages the slot into RTX memory, the band's kernels run (rtx/moe3i.cu or
rtx4/moe4i.cu), a stream operation sets the slot's done word, and the megakernel on the serving GPU, which has waited
for that word, adds the band's partial. In the fast profile the megakernel waits for the RTX in every call.

With it, the RTX runs one kernel for the whole forward (rtx/peer.cuh; the kernels at the end of moe3i.cu / moe4i.cu):
  - it is launched when the forward starts, on the band's stream, and polls a mailbox in pinned host memory;
  - the routing kernel writes a call's routing weights and ids into the mailbox (mega/route5.cu), the ids last and
    with the call's sequence number, about a microsecond before it ends: no event, no launch. Earlier, as soon as a
    row is in the slot, it says so in the mailbox, and the kernel stages or rotates the rows while the routing runs;
  - the kernel takes the call: it runs the chain's phases with the chain's arithmetic and stream-K split (the same
    bits), writes the fp32 partial into the slot and sets the done word itself; the megakernel waits for that word
    as before (a bounded wait);
  - at the end of the forward a one-thread kernel on the serving GPU writes a mailbox head that makes it leave, and
    the forward's stream joins the band's stream.
So the kernel is part of the CUDA graph vLLM captures for a decode step: one node on the RTX instead of about 250,
replayed with the graph. Nothing runs on the RTX between two forwards: an idle server does not keep the RTX busy,
and everything else that uses the RTX keeps its place in stream order (the exact band's loads and its trades of
experts with GPU memory, ink2/band4.py; a layer whose call still takes the chain of launches).

A launch serves the layers of one kind: the 3-bit band (one kind), or one format of the exact band (NVFP4 or MXFP8:
their kernels use the GPU differently). When a forward comes to a layer of another kind, or to a band call that takes
the chain of launches, the running kernel is told to leave first; the next kind is launched when its first call comes.
The official checkpoint's exact band has both: layers 0-39 NVFP4, layers 40-47 MXFP8, so a decode step runs two
kernels one after the other (INK2_BAND_PEER_MXFP8=0 keeps the MXFP8 layers on the chain of launches).

Waits: the kernel's waits inside a call and the megakernel's wait for the done word are bounded and end in an error,
never in a silent stall. Without a call for INK2_BAND_PEER_IDLE_S the kernel leaves by itself; a graph replay never
pauses that long (a step takes milliseconds), so a call nobody serves can only follow a fault, and it ends in the
megakernel's bounded wait.

Which forwards: those vLLM captures as one CUDA graph (its FULL graphs: the decode steps). Forwards outside a capture
(vLLM's warm-up forwards, a step without a captured graph) keep the chain of launches: Python between two layers can
take any time there. So do forwards captured in pieces (vLLM's breakable capture of mixed batches ends the graph at
every attention call and runs that call from Python): a graph must end with every stream joined, which a kernel that
lives across the pieces cannot be. The outputs are the same bits either way.

  INK2_BAND_PEER (0)             1: on (needs INK2_MEGA=1; layers the megakernel does not serve keep the chain)
  INK2_BAND_PEER_MXFP8 (1)       0: the exact band's MXFP8 layers keep the chain of launches
  INK2_BAND_PEER_IDLE_S (10)     the kernel leaves after this long without a call
  INK2_BAND_PEER_WAIT_S (10)     bound of the kernel's waits inside a call
  INK2_BAND_PEER_EARLY (1)       1: the routing kernel announces a call's rows as soon as they are in the slot, and
                                 the kernel stages them while the routing still runs; 0: with the call
  INK2_BAND_PEER_PREFETCH (0)    3-bit band: between two calls the kernel pulls the weights of up to this many
                                 experts that the next layer's call used last time into the RTX's cache (16 at most,
                                 and never more than fit three quarters of that cache)
  INK2_BAND_PEER_STATS_S (0)     above 0: every that many seconds a log line with the kernel's counters, when they
                                 have changed (calls served; how many of a call's experts the same layer's call before
                                 had used too)
  INK2_BAND_PEER_EAGER (0)       1: also in forwards outside a graph capture (tests)
"""
import os
import sys

import torch

ENABLE = os.environ.get("INK2_BAND_PEER", "0") == "1"
EAGER = os.environ.get("INK2_BAND_PEER_EAGER", "0") == "1"
IDLE_S = float(os.environ.get("INK2_BAND_PEER_IDLE_S", "10"))
WAIT_S = float(os.environ.get("INK2_BAND_PEER_WAIT_S", "10"))
PREFETCH = int(os.environ.get("INK2_BAND_PEER_PREFETCH", "0"))
EARLY = os.environ.get("INK2_BAND_PEER_EARLY", "1") == "1"
MXFP8 = os.environ.get("INK2_BAND_PEER_MXFP8", "1") == "1"
STATS_S = float(os.environ.get("INK2_BAND_PEER_STATS_S", "0"))
BOX_LINE = 1024                         # the mailbox's first line in ink2/mega.py's host buffer of done words (128-byte
                                        # lines; the layers' done words are the first ones)
_LOG = lambda m: sys.stderr.write(f"INK2_BAND_PEER {m}\n")
_S = {"bands": {}, "on": False, "running": None, "open": False, "capturing": False, "warm": set(), "off": set()}
WHY = {1: "asked to leave", 2: "a call for another launch", 3: "idle", 4: "asked to leave (the next call was there already)"}


class Backend:
    """the band module's side: its GPU, stream, kernels and scratch (ink2/band.py or ink2/band4.py makes one)"""

    def __init__(self, py, m, dev, stream, scratch, fit, key):
        self.py, self.m, self.dev, self.stream, self.scratch = py, m, dev, stream, scratch
        self.fit, self.key = fit, key      # fit(kind) -> (blocks per SM that fit, needed); key(kind) -> launch argument
        with torch.cuda.device(dev):
            self.layers, self.work = py.peer_buffers(m, dev)

    def launch(self, kind, box, idle_s):
        """on the current stream of the band's GPU; box: the mailbox's address as that GPU maps it"""
        self.py.peer_launch(self.m, self.layers, self.work, self.scratch, self.key(kind), box, idle_s, WAIT_S,
                            min(PREFETCH, self.m.PEER_PREF))


def _setup(be, gb300):
    st = _S
    if "be" in st:
        assert st["be"] is be, "one band module per server"
        return
    from ink2 import mega as _mega
    from ink2 import route5 as _r5
    st["be"], st["gb300"] = be, gb300
    m = be.m
    assert (m.PEER_BOX_IDS, m.PEER_BOX_GAM, m.PEER_BOX_EARLY, m.PEER_ROWS) == (
        _r5.BOX_IDS, _r5.BOX_GAM, _r5.BOX_EARLY, _r5.BOX_ROWS), "mailbox layouts differ"
    # the mailbox: PEER_BOX_BYTES of the host buffer, as both GPUs map it (zero: no call, sequence number 0)
    st["box_h"], g, r = _mega.done_word(BOX_LINE, (gb300, be.dev))
    _mega.done_word(BOX_LINE + (m.PEER_BOX_BYTES + 127) // 128 - 1, ())          # (its last line is inside the buffer)
    st["box_g"], st["box_r"], st["stat"] = g.data_ptr(), r.data_ptr(), 32 * BOX_LINE + m.PEER_BOX_STAT // 4
    st["rows"] = m.PEER_ROWS
    st["k5"] = _r5.setup(gb300)
    if STATS_S > 0:
        _stats()
    st["ev_start"], st["ev_end"], st["ev_gone"] = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()


def status():
    """(how the band's last launch ended, calls served so far by all launches), from the kernel's status words"""
    from ink2 import mega as _mega
    w, i = _mega._STATE["done"], _S["stat"]
    s, n = int(w[i]) & 0xffffffff, int(w[i + 1]) & 0xffffffff
    why = s >> 28
    if why & 8:
        return f"stopped in a wait (place {(s >> 20) & 0xff}, block {s & 0xfffff})", n
    return WHY.get(why, "running" if why == 0 else str(why)), n


def reuse():
    """(band experts of all calls so far, how many of them the same layer's call before had used too): what the
    prefetch between two calls can hit"""
    from ink2 import mega as _mega
    w, i = _mega._STATE["done"], _S["stat"]
    return int(w[i + 2]) & 0xffffffff, int(w[i + 3]) & 0xffffffff


def _stats():
    """a host thread that reads the kernel's counters (four words of host memory) now and then and logs them"""
    import threading
    import time

    def run():
        last = None
        while True:
            time.sleep(STATS_S)
            (why, calls), (experts, again) = status(), reuse()
            if (calls, experts) != last:
                last = (calls, experts)
                _LOG(f"counters: {calls} calls served, {experts} band experts in them, {again} of those "
                     f"({again / max(experts, 1) * 100:.0f}%) also used by the same layer's call before; last launch: {why}")
    threading.Thread(target=run, daemon=True, name="ink2-band-peer-counters").start()


def register(band, be, gb300, lo, hi):
    """a layer whose band calls the megakernel path serves (ink2/split.py): the persistent kernel can take them.
    band: its .layer, .peer_kind, .peer_ready() and .peer_entry(table); lo, hi: rows of a call the band takes"""
    _setup(be, gb300)
    st = _S
    st["bands"][band.layer] = band
    st["lo"], st["hi"] = lo, min(hi, st["rows"])
    band.peer_ok = False


def _warm():
    """outside a graph capture: every kind that has become ready is launched once without a call (its kernel is loaded
    and its grid is checked now, never during a capture) and its layers enter the kernel's table"""
    st = _S
    be = st["be"]
    todo = {}
    for band in st["bands"].values():
        k = band.peer_kind
        if k not in st["warm"] and k not in st["off"] and band.peer_ready():
            todo.setdefault(k, []).append(band)
        elif k in st["warm"] and not band.peer_ok and band.peer_ready():
            band.peer_entry(be.layers)
            band.peer_ok = True
    for k, bands in todo.items():
        if any(not b.peer_ready() for b in st["bands"].values() if b.peer_kind == k):
            continue                    # (the exact band's layers load one by one in the first forward)
        main = torch.cuda.current_stream()
        with torch.cuda.device(be.dev):
            fit, need = be.fit(k)
            if fit < need:
                st["off"].add(k)
                _LOG(f"off for {k}: {fit} blocks of the persistent kernel fit one SM at once, {need} are needed; these "
                     "layers keep the chain of launches")
                continue
            for b in bands:
                b.peer_entry(be.layers)
            with torch.cuda.stream(be.stream):
                be.launch(k, st["box_r"], 1e-9)
                be.stream.synchronize()
        torch.cuda.set_stream(main)     # (vLLM's record of the current stream, as in _launch)
        why, _ = status()
        if why != "idle":
            raise RuntimeError(f"INK2_BAND_PEER: the persistent kernel ({k}) did not start and leave as expected: {why}")
        st["warm"].add(k)
        for b in bands:
            b.peer_ok = True
        _LOG(f"persistent band kernel ready for {len(bands)} layers ({k}) on {torch.cuda.get_device_name(be.dev)}: "
             f"{fit} blocks per SM, it leaves after {IDLE_S:g} s without a call, waits inside a call end after {WAIT_S:g} s")


def _in_pieces():
    """this forward is captured in pieces: vLLM's breakable capture is active and will end the current graph at the
    next attention call (the conditions of its eager_break_during_capture)"""
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    capture = BreakableCUDAGraphCapture.current()
    if capture is None or not capture._capturing:
        return False
    return not (is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL)


def _launch(kind):
    st = _S
    be = st["be"]
    main = torch.cuda.current_stream()
    st["ev_start"].record(main)
    with torch.cuda.device(be.dev), torch.cuda.stream(be.stream):
        be.stream.wait_event(st["ev_start"])
        be.launch(kind, st["box_r"], IDLE_S)
        if not st["capturing"]:
            st["ev_gone"].record(be.stream)
    torch.cuda.set_stream(main)         # (vLLM keeps its own record of the current stream: ink2/split.py _forward_mega)
    st["running"], st["open"] = kind, True


def _left():
    """outside a capture: the launch has ended by itself (no call for the idle time)"""
    st = _S
    if st["running"] is not None and not st["capturing"] and st["ev_gone"].query():
        st["running"] = None
    return st["running"] is None


def flush():
    """the running kernel is told to leave (a mailbox head from the serving GPU, in stream order behind the calls so
    far): before anything else uses the band's stream in this forward, and at the forward's end"""
    st = _S
    if st["running"] is None or _left():
        return
    st["k5"].leave(st["box_g"])
    st["running"] = None


def begin(tokens):
    """a forward of the model starts (ink2/split.py): the kind of the first layer with a band is launched now, so the
    kernel is polling when that layer's routing sends its call"""
    st = _S
    st["on"] = False
    if not st["bands"]:
        return
    if st["running"] is not None or st["open"]:
        end()                           # (a forward that did not reach its end)
    st["capturing"] = torch.cuda.is_current_stream_capturing()
    if not st["capturing"]:
        _warm()
        if not EAGER:
            return
    elif _in_pieces():
        if not st.get("pieces"):
            st["pieces"] = True
            _LOG("forwards captured in pieces (a graph per stretch between two attention calls) keep the band's chain "
                 "of launches")
        return                          # (the chain joins the capture at every call)
    elif not st.get("whole") and st["lo"] <= tokens <= st["hi"]:
        st["whole"] = True
        _LOG(f"forwards captured as one graph run the band's persistent kernel (calls of {st['lo']}-{st['hi']} rows)")
    if not st["lo"] <= tokens <= st["hi"]:
        return
    st["on"] = True
    first = st["bands"][min(st["bands"])]
    if first.peer_ok:
        _launch(first.peer_kind)


def call(band):
    """a band call of the megakernel path: (address of the mailbox on the serving GPU, layer, rows announced early)
    when the persistent kernel takes it (the routing kernel then writes the call into the mailbox), None when the call
    takes the chain of launches"""
    st = _S
    if not st["on"] or not getattr(band, "peer_ok", False):
        flush()
        return None
    if _left() or st["running"] != band.peer_kind:
        flush()
        _launch(band.peer_kind)
    return st["box_g"], band.layer, EARLY


def end():
    """the forward ends: the kernel leaves and the forward's stream joins the band's"""
    st = _S
    flush()
    if st["open"]:
        be = st["be"]
        main = torch.cuda.current_stream()
        with torch.cuda.device(be.dev), torch.cuda.stream(be.stream):
            st["ev_end"].record(be.stream)
        torch.cuda.set_stream(main)
        main.wait_event(st["ev_end"])
        st["open"] = False
    st["on"] = False
    if st["bands"] and not torch.cuda.is_current_stream_capturing():
        _warm()                         # (bands that became ready in this forward: before the next one is captured)
