"""Overlap-aware summary of a vLLM torch-profiler trace (Chrome JSON, .json.gz) of decode steps.

trace_summary.py adds up kernel durations. Kernels launched with programmatic dependent launch (PDL) become resident
early and spin in griddepcontrol.wait while their predecessor runs, so their raw durations overlap and their sum
overstates both the kernel's cost and the device's load. This tool reports, per device:
  union busy   the union of all kernel intervals (the device's real load)
  excl         per kernel: the time it runs after the previous kernel on the same stream has ended
  gap          per kernel: idle stream time just before it (waiting on another stream or device)
Per layer-step figures divide by STEPS x LAYERS.

   python3 trace_excl.py TRACE.json.gz STEPS [LAYERS=48] [TOP=20]"""
import collections
import gzip
import json
import re
import sys


def label(name):
    m = re.search(r"moe3i_(\w+?)_kernel", name)
    if m:
        return "moe3i_" + m.group(1)
    m = re.match(r"(_\w+_kernel|bmm_\w{0,40}|nvjet_\w{0,30}|kernel_cutlass_kernel_\w{0,44}|[\w:<> ]{0,40})", name)
    return (m.group(1) if m else name)[:60]


def main():
    path, steps = sys.argv[1], int(sys.argv[2])
    layers = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    top = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    events = [e for e in json.load(gzip.open(path))["traceEvents"] if e.get("cat") == "kernel"]
    by_dev = collections.defaultdict(list)
    for e in events:
        by_dev[e.get("args", {}).get("device")].append(e)
    per = steps * layers
    for dev, es in sorted(by_dev.items(), key=lambda x: str(x[0])):
        es.sort(key=lambda e: e["ts"])
        t0, t1 = es[0]["ts"], max(e["ts"] + e["dur"] for e in es)
        union, cs, ce = 0.0, None, None
        for e in es:
            s, t = e["ts"], e["ts"] + e["dur"]
            if ce is None or s > ce:
                if ce is not None:
                    union += ce - cs
                cs, ce = s, t
            else:
                ce = max(ce, t)
        union += ce - cs
        span = t1 - t0
        print(f"=== device {dev}: {len(es)} kernels, span {span / 1e3:.1f} ms ({span / steps:.0f} us per step, "
              f"{span / per:.1f} per layer-step), union busy {union / 1e3:.1f} ms ({100 * union / span:.0f}%, "
              f"{union / per:.1f} us per layer-step), raw duration sum {sum(e['dur'] for e in es) / 1e3:.1f} ms")
        streams = collections.defaultdict(list)
        for e in es:
            streams[e.get("args", {}).get("stream", e.get("tid"))].append(e)
        n, dur, excl, gap = (collections.Counter() for _ in range(4))
        for xs in streams.values():
            end = None
            for e in xs:
                k = label(e["name"])
                s, t = e["ts"], e["ts"] + e["dur"]
                n[k] += 1
                dur[k] += e["dur"]
                excl[k] += max(0.0, t - max(s, end)) if end is not None else e["dur"]
                if end is not None and s > end:
                    gap[k] += s - end
                end = t if end is None else max(end, t)
        print(f"  per layer-step: excl total {sum(excl.values()) / per:.1f} us, gaps total {sum(gap.values()) / per:.1f}"
              f" us (summed over {len(streams)} streams)")
        print(f"  {'kernel':60s} {'n/ls':>6s} {'dur':>7s} {'excl':>7s} {'gap':>7s}   (us per layer-step)")
        for k in sorted(excl, key=lambda k: -excl[k])[:top]:
            print(f"  {k:60s} {n[k] / per:6.2f} {dur[k] / per:7.1f} {excl[k] / per:7.1f} {gap[k] / per:7.1f}")


if __name__ == "__main__":
    main()
