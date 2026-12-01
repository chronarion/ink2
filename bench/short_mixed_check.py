"""Short prompts that arrive while other requests decode. The step that reads such a prompt carries its tokens together
with the running requests' rows, so it is one call of a few dozen rows: larger than a decode step, far smaller than a
prompt chunk. In the fast profile, calls of 33-64 rows take a path of their own (a routing kernel per tier and the
RTX's experts as separate launches, where smaller calls run one routing kernel, one kernel per layer on the GB300 and
one kernel per step on the RTX), and no other check aims at it. Here STREAMS requests decode in the background
(temperature 1, ignore_eos) while known-answer questions of a few dozen prompt tokens are sent one after another
(greedy, no thinking). The questions are asked alone first: those answered right alone are the check's prompts, and
beside the running requests every one of them must be answered right again, none may stall, and the server must stay
up.
   python3 -I short_mixed_check.py [URL] [--streams 8] [--rounds 4] [--slow 10]
The last line gives the prompt sizes and the rows of the steps they made: the prompt's tokens + one row per running
request (two rows where the running requests draft a token each: the fast profile and BAND4=1 at 2-16 requests)."""
import argparse, json, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url", nargs="?", default="http://127.0.0.1:8111/v1")
ap.add_argument("--streams", type=int, default=8, help="requests that decode in the background")
ap.add_argument("--rounds", type=int, default=4, help="times the six questions are sent beside them")
ap.add_argument("--slow", type=float, default=10.0, help="seconds beyond which a short request counts as stalled")
a = ap.parse_args()
base = a.url.rsplit("/v1", 1)[0]
model = json.load(urllib.request.urlopen(f"{a.url}/models", timeout=30))["data"][0]["id"]
QA = [("What is 17*23? Answer with the number only.", "391"), ("What is the capital of Australia? One word.", "canberra"),
      ("What is the chemical symbol for gold? Symbol only.", "au"), ("How many sides does a hexagon have? Number only.", "6"),
      ("Who wrote Pride and Prejudice? Name only.", "austen"), ("What is 2 to the power of 10? Number only.", "1024")]
PAD = "Answer the question below briefly. "            # 0, 1 or 2 of these in front: prompts of three sizes
TOPICS = ["the history of lighthouses", "how bread is baked", "the rules of chess", "rivers of Europe", "the water cycle",
          "how bicycles work", "the seasons of the year", "famous bridges", "the planets", "how tea is made",
          "the history of the alphabet", "sailing ships", "mountain weather", "old maps", "city gardens", "clock making"]


def post(body, timeout):
    req = urllib.request.Request(f"{a.url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def ask(pad, j):
    """one short question: (answer right, seconds, prompt tokens, text or the error)"""
    q, want = QA[j]
    body = {"model": model, "temperature": 0, "max_tokens": 64, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": PAD * pad + q}]}
    t0 = time.perf_counter()
    try:
        out = post(body, 300)
        text = (out["choices"][0]["message"].get("content") or "").strip()
        return want in text.lower(), time.perf_counter() - t0, out["usage"]["prompt_tokens"], text
    except Exception as e:  # noqa: BLE001
        return False, time.perf_counter() - t0, 0, f"{type(e).__name__}: {e}"


alone = {(pad, j): ask(pad, j) for j in range(len(QA)) for pad in range(3)}
for (pad, j), (ok, s, n, text) in alone.items():
    if not ok:
        print(f"not used (wrong alone)  {n:3d} prompt tokens  {QA[j][0][:44]:44s} -> {text[:60]!r}")
use = [k for k, v in alone.items() if v[0]]
if 2 * len(use) < len(alone):
    print(f"SHORT-MIXED CHECK not run: only {len(use)} of {len(alone)} questions are answered right alone")
    raise SystemExit(1)

stop = threading.Event()
bg_done, bg_errors, lock = [0], [], threading.Lock()


def background(i):
    k = 0
    while not stop.is_set():
        body = {"model": model, "max_tokens": 300, "temperature": 1.0, "ignore_eos": True,
                "messages": [{"role": "user", "content": f"Write a long essay about {TOPICS[(i + k) % len(TOPICS)]}."}]}
        k += 1
        try:
            post(body, 600)
            with lock:
                bg_done[0] += 1
        except Exception as e:  # noqa: BLE001
            with lock:
                bg_errors.append(f"{type(e).__name__}: {e}")
            time.sleep(1.0)


threads = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(a.streams)]
for t in threads:
    t.start()
time.sleep(5.0)                                         # the background requests are decoding by now
res = []                                                # (pad, question, answer right, seconds, prompt tokens, text)
for r in range(a.rounds):
    for j in range(len(QA)):
        if ((r + j) % 3, j) in alone and alone[(r + j) % 3, j][0]:
            res.append(((r + j) % 3, j, *ask((r + j) % 3, j)))
stop.set()
for t in threads:
    t.join(timeout=120)
try:
    health = urllib.request.urlopen(f"{base}/health", timeout=30).status
except Exception as e:  # noqa: BLE001
    health = f"{type(e).__name__}: {e}"
wrong = [x for x in res if not x[2]]
slow = [x for x in res if x[3] > a.slow]
for pad, j, ok, s, n, text in wrong + [x for x in slow if x[2]]:
    print(f"{'SLOW' if ok else 'FAIL'}  {n:3d} prompt tokens, {s:5.1f} s  {QA[j][0][:44]:44s} -> {text[:60]!r}  "
          f"(alone: {alone[pad, j][3][:40]!r})")
if bg_errors:
    print(f"background requests failed {len(bg_errors)} times, e.g. {bg_errors[0][:120]}")
changed = sum(x[2] and x[5] != alone[x[0], x[1]][3] for x in res)
sizes = [alone[k][2] for k in use]
lo, hi, S = min(sizes), max(sizes), a.streams
if (hi + S <= 32 or lo + S > 64) and (hi + 2 * S <= 32 or lo + 2 * S > 64):
    print(f"NOTE: with --streams {S} no step has 33-64 rows: choose --streams so that the prompt's tokens ({lo}-{hi}) "
          f"and the running requests' rows add up to that")
print(f"SHORT-MIXED CHECK {len(res) - len(wrong)}/{len(res)} correct, {len(slow)} slower than {a.slow:g} s (slowest "
      f"{max((x[3] for x in res), default=0):.1f} s), {changed} right answers worded differently than alone; prompts of {lo}-{hi} "
      f"tokens beside {S} running request{'s' * (S != 1)} ({bg_done[0]} finished meanwhile): steps of about "
      f"{lo + S}-{hi + S} rows, {lo + 2 * S}-{hi + 2 * S} where each running request drafts a token; health {health}")
raise SystemExit(0 if res and not wrong and not slow and not bg_errors and health == 200 else 1)
