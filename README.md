# ink2: Inkling 2 Small on a DGX Station GB300

> **Early release, likely buggy.** This is the eighteenth public version. It has been tested (see
> [Output quality](#output-quality)), but not under real traffic for long, and it runs a few patches on top of a
> vLLM preview image. Please report problems as issues.

A server for Thinking Machines' [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) that speaks
the OpenAI API and runs on one DGX Station GB300, built around a custom MoE megakernel.

Inkling 2 Small is a mixture-of-experts model: each of its 48 MoE layers has 384 experts, of which every token uses
8. As published it is about 390 GB and the GB300 has 252 GB of memory, so the experts the model uses most stay in GPU
memory, the next ones can run on the station's second GPU (the RTX PRO 6000), and the rest stay in the Grace CPU's
memory, where the GPU reads them in place over NVLink-C2C.

**The megakernel.** For every generated token, each MoE layer runs as one launch of a custom megakernel, our own
version of DeepGEMM's mega-MoE kernel (DeepSeek's GPU matrix library) rebuilt for this split. Most of the GB300's
processors work through the experts in GPU memory while a few are set aside to read the Grace-resident ones at the
link's full speed, and the RTX's share is added the moment it arrives. Before, a chain of kernels waited on each other
and the slow memory held up the fast one. The megakernel computes exactly what the model's own kernels compute: the
outputs are the same bit for bit (prompt log-probabilities, greedy texts and the KL-divergence test's logits are
identical with it on and off). With a new routing kernel and one kernel per step on the RTX, it made 1.4 generate
10-25% faster than 1.3 at 1-16 requests. [How it works](#how-it-works) has the details.

Around it is vLLM's own Inkling 2 code: prompts are read in 16,384-token chunks while the next layer's experts are
copied into GPU memory ahead of time (about 23,300-31,300 tokens per second), the KV cache keeps the attention's keys
and values as 8-bit numbers, which leaves room for more experts or more context, and the set of experts kept in GPU
memory follows the text being written. There are four profiles (`PROFILE=...`):

- **`rtx-fast`** (the default): the fastest weights, about 270 / 930 / 1,330 tokens per second for 1 / 8 / 16
  requests. The next most used experts run on the RTX as 3-bit copies, and the experts of layers 40-47 are
  recalibrated to 4 bits so more of them fit in GPU memory. Its next-token probabilities are slightly further from the
  model's 8-bit release than the official weights' (KL divergence 0.0216 against 0.0177, see
  [Output quality](#output-quality)). It needs both GPUs and 140 GB of extra weights from Hugging Face. Its KV cache
  holds 3.1M tokens of context in total, enough for 16 requests of 128K tokens each.
- **`long-rtx-fast`**: the same as `rtx-fast`. With `KV_BITS=16` it is `rtx-fast` with room for 2.35M tokens in a
  16-bit KV cache, paid for with experts in GPU memory (see [A larger KV cache](#a-larger-kv-cache)).
- **`rtx`**: the official NVFP4 weights, unchanged, on both GPUs: the next most used experts also run on the RTX, and
  the model drafts tokens. About 245 / 795 / 1,160 tokens per second, with next-token probabilities as close
  to the 8-bit release as on the GB300 alone.
- **`gb300`**: the official NVFP4 weights, unchanged, on the GB300 alone, drafting tokens for 1-4 requests. About
  210 tokens per second for one request, 615 in total for 8 and 850 for 16. It needs nothing but the model
  itself. `SPEC=` turns drafting off: faster from 8 requests on, slower at 1-4 (see [Speed](#speed)).

The names of 1.4 are still accepted: `PROFILE=standard` is `gb300`, `BAND4=1` is `rtx`, `PROFILE=fast` is `rtx-fast`.

## Requirements

- A DGX Station GB300 with Docker and the NVIDIA Container Toolkit (CDI). `ink2.sh` picks the GPUs by their CDI UUIDs:
  set `GB` (and, for the profiles that use the RTX, `RTX`) to yours (`docker info | grep -A6 'Discovered Devices'`
  lists them).
- The image `vllm/vllm-openai:inkling-2-small-arm64`.
- The model `thinkingmachines/Inkling-2-Small` (the NVFP4 repository, 393.5 GB) in the Hugging Face cache under
  `/data/hf`, or any directory given as `MODEL`.
- About 220 GB of free CPU memory: the experts that do not fit in GPU memory are pinned there.
- For `rtx-fast` (the default) and `long-rtx-fast`: the `fast` folder of
  [chronarion/Inkling-2-Small-ink2](https://huggingface.co/chronarion/Inkling-2-Small-ink2) (140 GB):
  `HF_HOME=/data/hf hf download chronarion/Inkling-2-Small-ink2 --include "fast/*"`.

## Run

    ./ink2.sh up                     # rtx-fast; port 8111. The first start compiles kernels: ~10 minutes, later ~7
    PROFILE=rtx ./ink2.sh up         # the official weights on both GPUs
    PROFILE=gb300 ./ink2.sh up       # the official weights on the GB300 alone
    KV_BITS=16 ./ink2.sh up          # any profile with the keys and values in 16 bits
    curl http://127.0.0.1:8111/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "inkling2", "messages": [{"role": "user", "content": "Hello"}]}'
    ./ink2.sh down

`rtx-fast` and `long-rtx-fast` find the downloaded folder in the Hugging Face cache under `/data/hf`; elsewhere, set
`FAST_DIR`. If the folder or the RTX is missing, `ink2.sh up` stops and says what to do. At the start it prints how
many full-length requests the KV cache holds.
The server answers to the names `inkling2`, `inkling-2-small` and `Inkling-2-Small`. Thinking and tool calls use
vLLM's Inkling parsers. `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` (or a number from 0
to 0.99); without it the model's default applies. Contexts up to 1M tokens are accepted.

## Speed

Local Inference Lab's [standard benchmark](https://github.com/local-inference-lab/llm-inference-bench) (`lil-bench`,
standard/1), generated tokens per second (8 and 16 requests: all requests together), each profile with its defaults:

| context | profile | 1 request | 8 requests | 16 requests |
|---|---|---:|---:|---:|
| empty | `rtx-fast` | 286.6 | 936.0 | 1,358.3 |
| | `rtx` | 256.1 | 826.6 | 1,164.5 |
| | `gb300` | 224.5 | 613.3 | 864.1 |
| 64K tokens | `rtx-fast` | 269.9 | 839.4 | 1,112.2 |
| | `rtx` | 237.0 | 726.1 | 990.6 |
| | `gb300` | 208.5 | 560.7 | 761.0 |
| 128K tokens | `rtx-fast` | 253.7 | 730.9 | 957.8 |
| | `rtx` | 235.0 | 662.0 | (skipped, see below) |
| | `gb300` | 214.5 | 506.8 | (skipped) |

`gb300` drafts by default. With `SPEC=` it generates about 4% more at 8 and 16 requests (10-12% more on unrelated
conversations) and about 23% less for one request. With `KV_HOST_GB=128 KV_LEND=1` (see
[Lending the KV cache's spare memory to experts](#lending-the-kv-caches-spare-memory-to-experts-kv_lend1-gb300)) it
generates 213.2 / 653.5 / 906.4 tokens per second at an empty context and 222.1 / 480.2 / 643.0 on unrelated
conversations.

Prompt reading, tokens per second for a 32K- and a 128K-token prompt (first token after): `rtx-fast` 31,602 (1.0 s)
and 25,687 (5.0 s); `rtx` 28,095 (1.1 s) and 23,897 (5.4 s); `gb300` 28,169 (1.1 s) and 23,675 (5.4 s). 16 prompts
of 30K tokens sent at once are all read after 15.1 s (`rtx-fast`) and 17.3 s (`gb300`).

A conversation that comes back with one more message, its KV cache still in GPU memory, gets its first token after
69 / 109 ms at 59K / 231K tokens (`rtx-fast`), 127 / 94 ms (`rtx`) and 166 / 88 ms (`gb300`), the first one after a
start included (1.12: 0.54-0.64 s, see [How it works](#how-it-works)); once other requests have pushed it out of GPU
memory, 2.1 / 11.3 s, 2.3 / 12.1 s and 2.3 / 12.3 s, or 0.10 / 0.15 s (`rtx-fast`) and 0.15 / 0.12 s (`gb300`) with
the KV cache's second home (see [A larger KV cache](#a-larger-kv-cache); `bench/resume_ttft.py`). A raw prompt of 242K
tokens sent again through `/v1/completions` gets its first token after 92 ms (`rtx-fast`; 1.12: 427 ms;
`bench/raw_ttft.py`).

Unrelated conversations (`bench/mixed_bench.py`: 52 different prompts of wiki summaries, chat, maths, Chinese and
code, 1,024 tokens each, temperature 1), generated tokens per second:

| profile | 1 conversation | 8 conversations | 16 conversations |
|---|---:|---:|---:|
| `rtx-fast` | 319.2 | 884.8 | 1,218.1 |
| `rtx` | 269.4 | 700.2 | 945.0 |
| `gb300` | 207.7 | 416.0 | 533.3 |

<details><summary>How it was measured</summary>

lil-bench ran inside the server container with `python3 -m lil_bench --no-upload --no-p2pmark --url
http://127.0.0.1:8111` (`bench/lil_full.sh`), all on 2026-12-05 with the default settings of this release (maximum
context 1M, prompts in 16,384-token chunks, 8-bit KV cache, drafting on with 8-bit draft weights). The 16-request cell
at 128K needs 2.13M tokens of KV cache: `rtx-fast` has 3,150,429 and runs it; `rtx` (1,098,492) and `gb300`
(1,149,393) do not, and the benchmark skips it. The mixed numbers are from one boot per profile, 90 s per cell after
20 s of warm-up; `gb300`'s comparison without drafting is from lil-bench's quick cells (30 s per cell) on one boot
each. Boots differ by 2-4%, and one request with drafting by up to 10%: with the same generation code, `rtx-fast`
measured 266-280 tokens per second at one request and an empty context in the four releases' checks before this one,
`gb300` 194-209, and `rtx` at 128K tokens 199-236; this release's 8-bit draft weights add about 3-4% at one request
(see [How it works](#how-it-works)).

</details>

## A larger KV cache

The KV cache is the memory a conversation's context takes. `rtx` and `gb300` keep room for a little over one request
at the full 1M tokens and give the rest of the GB300's memory to the experts, because every expert that is not in GPU
memory has to be read from Grace memory when a token needs it. `rtx-fast` keeps its own set of experts in GPU memory
and gives the rest to the cache: the experts it leaves in Grace memory serve only 0.6% of the rows, so more of them in
GPU memory would buy little. With 8-bit keys and values that is room for 3.1M tokens, more than the 2.13M that 16
requests of 128K tokens each need.

So `long-rtx-fast` is the same as `rtx-fast`. With `KV_BITS=16` it keeps its own meaning: `rtx-fast` with a 16-bit KV
cache of 2.35M tokens instead of 1.69M, which keeps 1,664 fewer experts in GPU memory (7,712 instead of 9,376) and is
1-8% slower in the benchmark and 16-36% on unrelated conversations.

For `rtx` and `gb300` a larger cache is an advanced setting: `KV_STREAMS=2.06` (or any other number of full-length
requests) makes the start-up rule pick a smaller set of experts from `placement/` that leaves that much KV cache;
`MAXBT=8192` leaves more memory for both at slower prompt reading. `ink2.sh` prints the cache's size at the start and
says so if it is below what was asked.

`KV_HOST_GB` gives the KV cache a second home in the Grace side's memory (any profile; off by default). Every block of
keys and values is copied there as it fills, so when a conversation's blocks have had to leave GPU memory for other
requests, its next request copies them back instead of reading the whole conversation again: on gb300 a 60K-token
conversation answers after about 0.15 s instead of about 2.5 s, a 240K one behind 8 other requests after about 0.4 s
instead of about 14 s, with the same outputs as from GPU memory. On an agent workload that is what decides the day: in
our 25-minute department benchmark (16 people, coding agents and scheduled jobs) the median first token fell from 26 s
to 0.7 s and the whole day's requests were served in 22 minutes, because 47% of the prompt tokens came back from the
second home instead of being computed again. The second home pays when it holds a few times what GPU memory holds:
`KV_HOST_GB=128` (7.2M tokens) for `gb300`, whose GPU cache holds 1.13M (with 128 the department day computed 1.06x
the prompt tokens an unlimited cache would, with 64 1.6x and without the second home 15x; 64 is enough for lighter
use), `KV_HOST_GB=64` (3.6M tokens) for `rtx`, whose GPU cache holds 1.1M, and `KV_HOST_GB=160` (9M) for `rtx-fast`,
which keeps 3.15M in GPU memory (with 64, a conversation pushed out of GPU memory there is mostly pushed out of the
second home too). The server needs that much host memory and 200 GiB more when it starts, and says so if they are
missing. Everything else stays as it is: the GPU's KV cache, the experts in GPU memory, decoding and prompt reading
within the run-to-run spread of the same server without it.

<details><summary>How it was measured</summary>

Per profile, the same tree with and without `KV_HOST_GB`, in adjacent runs: decoding at empty context and at 64K
(1-16 requests), unrelated conversations (4 / 8 / 16), prompts of 32K and 128K tokens, a 1M-token needle, 16 prompts
of 30K tokens at once, the request-order and API checks, the prompt log-probabilities and greedy texts against the
release's; on gb300 also the release panel's own checks with the second home on. The return test: conversations of
60K tokens (idle) and 240K tokens (idle and behind 8 decoding requests) answered from GPU memory, then again after
other prompts pushed them out. The agent benchmark (department, full) with and without, and 2 hours of all its
scenarios with 16 x 30K prompt bursts every 8 minutes (no errors, host memory flat, GPU memory as without).

</details>

### Lending the KV cache's spare memory to experts (`KV_LEND=1`, gb300)

With the second home on, `gb300` can also lend the part of its GPU KV cache that conversations are not using to more
experts in GPU memory, and take it back as soon as requests need it. It is off by default and needs `KV_HOST_GB`: a
lent piece of the cache drops the conversations cached in it, and only the second home brings them back without
reading them again.

    PROFILE=gb300 KV_HOST_GB=128 KV_LEND=1 ./ink2.sh up

The cache is lent in pieces of 512 blocks (0.6 GiB each), up to 1,264 more experts in all. An expert copied into lent
memory also stays in Grace memory, so the outputs are the same with and without it; when a piece goes back to the
cache, its experts are read from Grace memory again first. What it gives on `gb300` (against the same server with
only the second home, in the same hour): decoding at empty context 2-8% faster at 1-16 requests (16 requests: 906
instead of 838 tokens per second), at 64K context 5-10%, unrelated conversations 7-25% (16 conversations: 643 instead
of 514 tokens per second); prompt reading within 1%, the first token of new 64K and 240K prompts and the needles
unchanged. On the 25-minute department benchmark with `KV_HOST_GB=128` the day was the same with and
without it (median first token 0.67 and 0.68 s, decoding 36 and 35 tokens per second, the same prompt tokens computed),
because agent traffic needs its KV cache: most of the time the lent memory had come back, and conversations it had
held came back from the second home. What it costs: on unrelated conversations it is 1.4-3.3% slower than a fixed
expert set of the same size, because memory is lent and taken back as new prompts arrive; when a burst of prompts
needs memory, pieces come back in front of them (over 2 hours of the benchmark's scenarios: 1,321 times, 16 ms on
average and 0.5 s at worst, mostly waiting for the step the GPU is running); a 240K-token conversation coming back
behind 8 decoding requests waited 61 ms longer (one sample).

<details><summary>How it was measured</summary>

The decoding, prompt and return cells: this release's checks with and without it, both with `KV_HOST_GB=128`, in
adjacent runs (on 1.9's code, both with `KV_HOST_GB=64`, the gains were 3-11%, 6-7% and 17-25%), and against the fixed
expert set of the same size (every slot filled at load; it
leaves only 73K tokens of KV cache). The agent benchmark (department, full, `KV_HOST_GB=128`) with and without it on
1.11's code, and 2 hours of all its scenarios with 16 x 30K prompt bursts every 8 minutes and a 1M-token prompt sent
while 34 of the cache's 40 pieces were lent (no errors, no preemptions, GPU memory as without, host memory flat). The
kernels' tests give the same bits wherever the bound between GPU and Grace memory is, under swaps and while it moves.

</details>

## How it works

- **Three places for expert weights (`rtx-fast`).** Each of the 48 MoE layers has 384 experts. The ones the model
  uses most (by routing counts collected on generated text) stay in GPU memory in their 4-bit form (NVFP4). The next
  most used, about 125-140 per layer, run on the RTX PRO 6000 as 3-bit copies. The rest stay in pinned Grace memory
  and the GB300 reads them in place over NVLink-C2C. For every decode step, the rows routed to the RTX's experts go to
  it through pinned host memory; the RTX computes them while the GB300 computes its own experts and the Grace-resident
  ones; one kernel per layer adds the three (next point). Prompts (long calls) do not use the RTX: they read the
  Grace-resident copies of those experts instead.
- **A custom DeepGEMM megakernel for every layer of a decode step.** Each MoE layer of a decode step used to run
  a chain of kernels on the GB300: the matrix products of the experts in GPU memory, the same for the Grace-resident
  experts on a second stream, the activation and its rounding to 4 bits in between, and a combine at the end. One
  kernel now does all of it. Most of the GPU's processors work through the experts in GPU memory while a few are set
  aside to read the Grace-resident experts over NVLink-C2C (a few readers get more out of the link than many), so the
  slower memory no longer holds up the rest; each token's 8 expert outputs are added in the same order as before, and
  the RTX's share is added as soon as it lands. Every product and rounding is the one the image's kernels compute, so
  the outputs are the same bit for bit: prompt log-probabilities, greedy texts and the logits of the KL-divergence
  test (all 36,848 positions) are identical with it on and off. It is our own version of DeepGEMM's NVFP4 mega-MoE
  kernel (MIT; the copy vLLM's image ships): DeepGEMM's kernel spreads tokens over several GPUs and rounds in its own
  way, so its dispatch between GPUs was taken out and four things were added: the lane of processors that reads the
  Grace-resident experts in place, epilogues that compute the image's activation and its 4-bit rounding exactly, a
  combine that adds each token's experts in the fixed order above, and the hand-over that adds the RTX's partial
  result. Layers 40-47 (8-bit experts) have their own MXFP8 version. `INK2_MEGA=0` returns to the chain.
- **The RTX's experts as one kernel per step (`rtx-fast` and `rtx`).** The RTX used to get five kernel
  launches per layer, each started by a signal from the GB300. Now one kernel per decode step runs on the RTX for all
  layers: the routing kernel writes each layer's work into a mailbox in host memory, the RTX's kernel takes it as soon
  as it is complete, computes it and raises a flag that the GB300's kernel waits for. The same bits; about 4-7% more
  decode steps in `rtx-fast`. It runs only while a step runs (it polls between layers, about 15-25 W more on the
  RTX); steps that mix prompt chunks with decoding keep the launches per layer. `INK2_BAND_PEER=0` returns to them.
- **The 3-bit copies.** They follow brandonmusic's TR3v4 recipe for 3-bit trellis quantization (the EXL3 format of
  ExLlamaV3, based on QTIP): randomized Hadamard rotations, per-expert channel orderings and scales, error-feedback
  rounding against each expert's own captured inputs, with the down projection calibrated on the quantized gate and
  up outputs. They were made from the model's 8-bit (MXFP8) release, with the earlier layers' 3-bit copies active
  while later layers were captured.
- **The official experts on the RTX too (`rtx`).** `rtx` is `gb300` with the next
  most used experts of every layer also on the RTX PRO 6000, about 4,700 of them (92 GB), as the checkpoint's own bytes:
  the RTX's tensor cores take the 4-bit codes and their block scales as they are, with no conversion. For every decode
  step the routing kernel hands the RTX the token rows already quantized the way the GB300 quantizes them, and the
  RTX's kernel forms the same products and adds them in the same order, so on the 40 layers stored in 4 bits it
  computes what the GB300 would. Layers 40-47 are stored in 8 bits (MXFP8), whose sums the RTX rounds in another
  order: texts can part at a near-tie, but the next-token probabilities are as close to the 8-bit release as without
  the band (`BAND4_RULE=nv` keeps those layers off the RTX: slower, and its greedy texts matched the GB300 alone in
  every check). The experts in GPU memory and the KV cache stay as they are. With the band, drafting pays with the
  official weights too, so `rtx` turns DSpark on.
- **Layers 40-47 at 4 bits.** The official checkpoint keeps the experts of its last 8 layers in 8 bits (MXFP8), as
  NVIDIA's NVFP4 training recipe does. `rtx-fast` requantizes them to NVFP4 from the 8-bit release with GPTQ,
  calibrated on the model's own activations, choosing each 16-value block's scale with the error of the columns still
  to come in view. That halves their size and frees 18.7 GiB of GPU memory, which holds more experts and, by default,
  the draft model below.
- **Drafting.** The checkpoint ships a small draft model (DSpark) that proposes the next tokens; the full model checks
  them all in one step. In `rtx-fast` and `rtx` it proposes 3 tokens for one request, 1 for 2-16 requests and none
  from 17, and the draft model only scores the positions a step can check. The RTX computes the extra rows of a
  checking step at almost no extra cost, so drafting pays: about +60% for one request and +17% for eight in
  `rtx-fast`. `gb300` drafts 2 tokens for 1-4 requests and none above: there the extra rows read more experts from
  Grace memory, and the draft model, its CUDA graphs and its KV cache take about 10 GiB of GPU memory, room for about
  500 experts, which every request pays for. The trade is in [Speed](#speed).
- **Checking only the drafts that are likely to count (`rtx-fast`, one request, optional).** Every checked draft
  costs a row of the step, but its row only yields a token if all the drafts before it were accepted. The draft
  model knows how sure it is, so with `INK2_DRAFT_CUT=1` it proposes up to 5 tokens for one request and the step
  checks only the first few whose chance of being reached is high enough; the others get no row. The decision never
  looks at the token it is about, only at how sure the draft model was, so the text keeps the full model's own
  probabilities. It is a trade: ordinary conversations get about 4% faster, text the draft model finds hard gets
  1-4% slower (the benchmark's essay prompt), so it is off by default.
- **The draft model reads 8-bit weights.** At every step that drafts, the draft model reads its weights from GPU memory:
  its five layers (3.3 GB in 16 bits) and the full model's output projection, which gives its first guesses (1.85 GB).
  Its large weights are kept as 8-bit numbers with one scale per row: in each layer the attention's input projection and
  both projections of the feed-forward part (in `gb300` also the attention's output projection), the projection of its
  sequential head (the part that adjusts each guess to the one before it), and a copy of the output projection (the full
  model keeps its own 16-bit one). The numbers it multiplies them with stay in 16 bits and the products are added in 32
  bits, so the only change is that each weight is rounded to one of 255 levels of its row. The output projection is also
  applied only to the positions a step checks. Kernels of their own widen the 8-bit numbers to 16 bits as they read
  them, one instruction for two. The first (1.14) works well for a few requests, but at 8-16 requests it was slower than
  the 16-bit product for most of the layers' weights, so 1.14 converted only the first feed-forward projection (in
  `gb300` also the second). The second kernel (1.15) is written for the GB300's newest matrix instructions: it widens
  each tile of weights straight into the matrix unit's own memory, and each tile of the numbers they are multiplied with
  is fetched once for 128 or 256 rows of weights. Every call takes the kernel that measured faster for its weight and
  number of rows. With it the attention's input projection and the second feed-forward projection are in 8 bits in every
  profile, and so is the attention's output projection in `gb300` (it is faster in 8 bits up to 8 requests; `gb300`
  drafts for 1-4, the other profiles for up to 16 and keep it in 16 bits); only the small context projection (9.4 MB)
  stays in 16 bits everywhere. The full model checks every token the draft model proposes and keeps its own
  probabilities, so what can change is only how many proposals are accepted, and that stayed the same on code, chat,
  Chinese, math and prose (tokens per step at one request in `rtx-fast`: 2.55 without 8-bit weights and 2.56 with 1.14's
  in one pair of runs, 2.56 with 1.14's and 2.55 with 1.15's in another; in `gb300` 2.25 without and 2.25 with 1.14's).
  1.14's weights, decode steps per second at 1 / 4 / 8 / 16 requests: +3.7 / +3.4 / +0.7 / +0.6% in `rtx-fast`, +3.3 /
  +2.2% at 1 / 4 in `gb300`; unrelated conversations +0.4 / +2.4 / +2.2 / +1.4% and +2.7 / +4.3%; in `rtx` (the release
  checks, in the same hour) steps per second +2.3 / +3.1% at 1 / 8 requests and unrelated conversations +1.4 / +2.6 /
  +1.3% at 1 / 8 / 16; `gb300`'s KV cache grew by 1.4% (16,000 tokens). 1.15's against 1.14's in `rtx-fast`: the KV
  cache holds 3,180,117 tokens instead of 3,150,429 (the layers now free more memory than the copy of the output
  projection takes), decode steps per second +1.0 / +0.4 / +0.7 / +0.6% at 1 / 4 / 8 / 16 requests (measured with an
  earlier version of the second kernel), and by the kernel benchmark the draft step's products take 73 / 112 / 152 / 155
  us less per step at 1 / 4 / 8 / 16 requests (`INK2_DRAFT_W8`, `INK2_DRAFT_W8_ONLY`, `INK2_DRAFT_W8_GLUON`).
- **Fewer, larger kernels in the draft step.** Besides its matrix products, a draft step ran about 110 small kernels at
  one request: norms, rotations, the stores of its keys and values, zero fills, and chains of indexing, copying and
  joining around its embedding and its sequential head. Each does little and costs 1-8 us, most of it in starting up.
  Merged kernels now do the same work: the part that takes in the full model's features (the five layers' mixes, then
  their keys' norms, rotations and stores) in 2 kernels besides its 5 products instead of 37 kernels; the embedding of
  the drafted block with the first layer's norm in one; in each layer the norms and rotations of the queries and keys,
  the stores of the keys and values and the zero fill in one; the sequential head's context in one and each of its steps
  in one, and its last soft-cap inside the 8-bit product before it. A step at one request launches 74 kernels instead of
  144 and takes 739 us instead of 866, and 775 instead of 895 us at 4 requests, 848 instead of 974 at 8, 915 instead of
  1,066 at 16 (`rtx-fast`). The merged kernels round to 16 bits where the kernels they replace do, but some sums run in
  another order, so a draft can differ in the last bit of a number. As with the 8-bit weights, the full model checks
  every draft and keeps its own probabilities, so what can change is only how many drafts are accepted, and that stayed
  the same on code, chat, Chinese, math and prose (tokens per step at one request in `rtx-fast`: 2.55 before, 2.57
  after; 1.74 and 1.74 at four). Unrelated conversations: +3.0 / +1.1 / +1.5 / -0.6% decode steps per second at 1 / 4 /
  8 / 16 requests, the last within the runs' spread (`INK2_DRAFT_FUSE`, `INK2_DRAFT_FUSE_MARKOV`).
- **The expert set follows the text.** While serving, routing counts are kept for every expert (at no extra cost).
  Every 8 steps an expert that the current text uses a lot can replace a little-used one in GPU memory (up to 16 per 8
  steps in `gb300`, 4 in the other profiles), but only if it is likely to pay back the copy, judged with error margins
  on two time scales and with the general-purpose counts as a prior. The most generally useful experts are never
  replaced, and every swap is scored afterwards: swaps that do not pay make further swaps rarer. In `rtx-fast`, the
  RTX's experts stay where they are; swaps happen between GPU memory and Grace memory. In `rtx` an expert can also
  trade places between GPU memory and the RTX: its official bytes are copied to a spare slot on the RTX first, and the
  swap takes effect between two steps, so no step sees a half-moved expert (thousands of random swaps leave every
  output unchanged).
- **One sum, one rounding.** Each token's 8 expert outputs are added in fp32 in a fixed order and rounded once,
  whichever place holds an expert, so moving experts between GPU and Grace memory never changes the output. The RTX's
  kernel splits each expert's work across many warps and adds their partial sums as 64-bit integers (fixed point),
  whose order does not matter, so the same call gives the same result bit for bit.
- **The prompt-attention kernel.** vLLM's preview image sends all prompt attention on this GPU through a slower fallback
  kernel; here it uses the faster kernel, which halves the time to read a 128K-token prompt.
- **A compact routing kernel.** Between two layers about a hundred other kernels run and stream gigabytes of weights,
  so each small kernel starts with its own program out of the GPU's caches, and a long program then runs several times
  slower than in isolation. The routing kernel is therefore one compact CUDA program: the router's scores, each
  token's 8 experts, the rows rounded to 4 bits and the layouts for the three places, in one launch for calls of up to
  32 tokens.
- **Starting the next kernel early.** Every decode kernel here may start before the previous one has finished and wait
  at the point where it needs its result, but only if the previous kernel allows it. Three small kernels of the image
  (two before the attention and MoE inputs, one before the attention's output projection) allow it, so the next
  kernel's preparation, such as loading the first part of its weights, overlaps them. The outputs are unchanged bit
  for bit.
- **8-bit attention input projection (`rtx-fast`).** The attention's input projection, the largest weight matrix
  of each layer (140 MB in 16 bits), is converted to 8 bits (FP8) when the model loads and computed with cuBLAS,
  with cuBLAS's own algorithm for each call size (a choice by timing would differ from one start-up cache to the
  next, and with it the numbers). Each token reads half the bytes, the 3.3 GB saved go to the KV cache, and the
  next-token distributions move by about 0.0002 in KL divergence (within the measurement's noise, see
  [Output quality](#output-quality)). In the 8 full-attention layers the key and value projections run beside the
  query projection instead of after it.
- **Experts packed tighter in GPU memory.** The 4-bit experts' block scales (one byte per 16 values) all fall in a
  narrow range, so the experts in GPU memory keep them as 6-bit codes, which the decode kernel's copy unit widens as
  it loads them: an expert takes 2.8% less room, with the same bits (a tensor whose scales fall outside the range
  keeps its bytes). The input embedding table (1.7 GiB) lies in Grace memory and is read in place, and PyTorch's
  expandable allocator segments leave about 1.5 GiB more free under load. Together that makes room for about 290 more
  experts in `gb300`.
- **Ties between experts.** When two experts' selection values are exactly equal (about ten times in a 500K-token
  prompt), the one with the lower id in the checkpoint wins, as in the image itself. So where an expert happens to
  sit never decides a tie, and moving experts leaves long prompts' outputs unchanged too.
- **Short-convolution state only where it is read again.** Inkling 2 runs a short convolution (4 tokens wide) on four
  streams in every layer. vLLM's preview keeps its inputs like attention keys and values, one 32 KB slot per token and
  layer, and reserves room for a whole prompt chunk per request in all 48 layers. But a convolution only ever looks
  back 3 tokens, so only the last few tokens of each step (and the points where a cached prompt can be resumed) need a
  real slot; here every other token's state goes to a few shared scratch pages. The outputs are unchanged bit for bit
  (prompt log-probabilities and greedy texts identical), the KV cache holds 35% more tokens in the same memory at the
  same chunk size, and a request at the full
  1M-token context no longer needs more room than the GPU has when prompts are read in larger chunks.
- **The memory goes where it pays.** The KV cache keeps room for one request at the full 1M tokens plus 4%, so 16
  requests of 64K tokens fit too
  (`KV_STREAMS`; the start-up rule's estimate of the cache was within 0.3% of the measured cache in every launch
  checked); vLLM may use 0.985 of the GPU's memory (measured to leave at least 3.1 GiB free under load), and
  everything else holds experts (`rtx-fast` keeps its own set and gives the rest to the cache, see
  [A larger KV cache](#a-larger-kv-cache)). At the start `ink2.sh` picks the largest of the profile's placements that
  still leaves the KV cache its room, from the GPU's free memory, and `KV_STRICT=1` refuses to start below it. `gb300`
  keeps 10,464 experts in GPU memory beside the draft model (10,928 with `SPEC=`), `rtx` 10,656 plus a 92 GB band on
  the RTX.
- **A second home for the KV cache (optional, `KV_HOST_GB`).** vLLM's CPU offload connector, in its simple form that
  needs no change to the cache's layout, copies every full block of keys and values to pinned Grace memory as the block
  fills, with the copy engines and in the direction nothing else uses. A conversation whose blocks had to leave GPU
  memory then comes back as a copy (19 KB per token: 1.2 GB for 64K tokens) instead of being read again. The connector's
  per-block bookkeeping walks a conversation's copies at most once a minute and does not check blocks it has just copied
  in. For a returning conversation it finds the blocks of each of the cache's groups as the end of that group's list
  instead of walking every entry (most are empty: 60,000 in each convolution-state group at 240K tokens), and it stores
  long runs of blocks with one pass over arrays instead of one lookup per block: a 240K-token conversation comes back
  from the second home after 127 ms instead of 233 ms on `gb300` (`INK2_KV_SCHED`). vLLM refuses any connector beside
  `expandable_segments:True`, a check meant for connectors that register the cache for RDMA; this one copies by address
  and the server's KV cache is not in PyTorch's allocator, so the check is passed for this connector only.
  (`INK2_KV_HOST_PAGEIN=1` starts the copy when the request arrives, from the token ids the API server kept; with long
  messages tokenized in pieces it gains nothing and is off.)
- **8-bit keys and values.** For every token, each layer keeps a key and a value of 128 numbers per attention head
  in the KV cache. They are stored as 8-bit whole numbers with one power-of-two scale for every 32 of them (the 8-bit
  integer format of the MX specification, with the scale chosen so that no number is clipped): 8.25 bits per number
  instead of 16, so a token's keys and values take 52% of the memory. A power-of-two scale keeps every stored number
  an exact 16-bit number, so the kernels widen them back without rounding. Decode steps, the draft model's included,
  read the cache through their own attention kernel: it widens the 8-bit numbers in the GPU's on-chip memory (two per
  instruction) and from there computes exactly what the 16-bit kernel computes on those values, reading half the
  bytes, so at long contexts it is faster than the 16-bit kernel. Prompt chunks first widen the pages they read into a
  16-bit buffer (one layer of a full-length request: 4 GiB at 1M tokens) and run the usual prompt kernel on it. So the
  outputs are those of a 16-bit cache that holds the rounded numbers, bit for bit (prompt log-probabilities, greedy
  texts, greedy continuations of prompts up to 159K tokens and the KL test's logits). The placement rule counts the
  smaller cache: `gb300` keeps 10,464 experts in GPU memory beside the draft model instead of 9,440 with 16 bits,
  `rtx` 10,656 instead of 9,152, and `rtx-fast` keeps its set and holds 3.1M tokens instead of 1.69M. What it costs:
  the KL divergence of the next-token distributions from the 8-bit release moves by at most 0.0014 (see
  [Output quality](#output-quality)), and the outputs are no longer the official kernels' bit for bit.
  `KV_BITS=16` keeps the keys and values as the model computes them and changes nothing else.
- **Less memory kept free for prompt chunks.** vLLM measures at the start how much memory a 16,384-token prompt
  chunk allocates and frees at its peak, and keeps that much free beside the KV cache, plus a margin of 3/4 of it.
  Three changes keep less alive at that peak, with the same outputs bit for bit: the prompt attention works on 4,096
  query rows at a time, so its relative-position logits (1.9 GiB for a whole chunk) and its output take a quarter of
  the room; the draft model's input features are written straight into its own buffer instead of into copies first
  (1 GiB); and tensors that are not read again are let go at once (the previous layer's, and the attention's inputs
  once projected: 0.7-1 GiB). The peak drops from 6.2 to 2.8 GiB, and vLLM's margin with it. Two more free memory
  that is held all the time: the 8-bit cache's 16-bit prompt buffer (used inside a layer's attention) and the expert
  step's prompt buffers (used inside its expert step) share one block instead of two (2.8 GiB less, 2.2 GiB in
  `rtx-fast`), and the draft step's CUDA graphs are captured only for the batch sizes that draft (with the features
  written in place, the graphs take 1 GiB less).
- **Prompt reading.** Reading a prompt streams most of the model's experts from Grace memory once per chunk of 16,384
  tokens, so the link to Grace memory sets the speed. While a layer's attention runs, the GPU's copy engines bring the
  next layer's most used Grace-resident experts into a 3 GB buffer in GPU memory, and the prompt's expert step
  computes those from there and only the rest in place, so the link no longer sits idle during attention. The outputs
  are the same bit for bit with the buffer on or off; it comes out of the experts kept in GPU memory, not out of the
  KV cache. `MAXBT=8192` halves the chunks and gives the memory to experts instead (faster generation at 8-16
  requests, slower prompts).
- **The rest of a prompt chunk's layer.** Besides the experts, a layer sets up its attention (keys and values
  convolved, clipped and stored; queries clipped; relative-position logits), runs it, and runs two short convolutions
  and two residual mixes. Four things there cost more than they had to, and none of the fixes changes a bit of the
  output:
  - The image does the set-up in one kernel whose relative-position part uses the GPU's tensor memory, and a
    processor runs only one program at a time of a kernel that uses tensor memory: for a 16,384-token chunk 262,144
    small programs wait in line, most of which never touch it. Here the keys and values, the clips and the
    relative-position logits are kernels of their own that run side by side (1.1 ms of a layer instead of 3.0).
  - The copy of the next layer's experts started and ended with the attention, which was as long as the copy. With
    a shorter attention it would only have waited. Now the copy starts when the previous layer is done and is awaited
    where the expert step first reads it.
  - A short convolution keeps its inputs for the next step. A prompt chunk needs that only for its last few tokens,
    and all its other rows wrote theirs into one spare page that nothing reads, 16,384 rows from every processor at
    once: half of the convolutions' time. They now take eight spare pages in turn (0.38 ms per layer for both
    convolutions instead of 0.62).
  - The clipped queries are written over the unclipped ones instead of into 192 MiB of their own, which the KV cache
    gets (about 6,800 tokens more).

  Together they read prompts 8-14% faster (lil-bench's 32K- and 128K-token prompts against 1.8 with the same expert
  placement: `gb300` +13.9% / +11.2%, `rtx` +13.0% / +10.6%, `rtx-fast` +10.2% / +7.8%); generation is as fast as
  before, and prompt log-probabilities, greedy texts, long greedy continuations and needles are identical in all
  three profiles. The GPU reads prompts at its power limit, so time won by doing the same work more densely comes back
  only in part: the attention's set-up takes a third of its time, a whole layer about 15% less.
- **New prompt lengths compile nothing.** A prompt chunk of more than 8,192 tokens runs outside the CUDA graphs,
  and the image compiles its routing kernel for the number of tiles the chunk's expert GEMMs may need, a number
  that changes every 32 tokens: each new length of such a chunk (the 13,616-token last chunk of a 30,000-token
  prompt, say) waited 0.5-1.3 s for a compile the first time it came up. The number is only an upper bound (the
  GEMMs skip the tiles past the last one filled), so it is now rounded up in steps of 1,024 tokens: 9 compiled
  kernels cover every chunk length from 8,193 to 16,384 tokens instead of 257, with the same outputs bit for bit.
- **Steps that read several prompts no longer wait for the CPU.** With the 8-bit cache, each layer of a prompt chunk
  widens the pages it reads into a 16-bit buffer and points the attention at that buffer through a block table of its
  own. The table was filled on the CPU and copied over from ordinary memory: quick for one prompt, but for two or more
  in one step (a prompt's last chunk beside the next prompt's first, a short question beside a long prompt) the copy
  made the CPU wait until the GPU had finished everything queued before it, in every layer, and the GPU then waited
  for the CPU. The table is now filled on the GPU, with the same numbers: on `gb300` 16 prompts of 30K tokens sent at
  once are read in 17.1 s instead of 18.4 (their first tokens 8% sooner), three in 3.39 s instead of 3.56.
- **Long messages turned into tokens on several cores.** The image turns a chat's messages into tokens one after
  another on one core, about 1.6 us per token: half a second for a 300K-token conversation before the server starts on
  it, paid again each time the conversation comes back with one more message. Here a message of 16,384 characters or
  more is cut into pieces of about 8,192 characters, only where the tokenizer's rules always end one piece of text and
  start the next the same way (after a line break followed by neither whitespace nor `/`, or before a space that
  follows anything but whitespace), and the pieces are tokenized at once on 16 threads: the same tokens, about 50
  times faster. On `gb300` a 231K-token conversation that comes back gets its first token after 242 ms instead of
  561, a 59K-token one after 163 instead of 234, and new prompts of 32K and 128K tokens 3% sooner. Raw prompts
  (`/v1/completions`) are cut the same way; there the text of special tokens stays special (none of them contains
  or absorbs whitespace, and every cut lies next to a whitespace character) and the tokenizer's truncation applies
  to the joined tokens: a cached 242K-token raw prompt answers after 92 ms instead of 427.
- **The first token of a long prompt's answer without decoding the prompt.** The image's detokenizer, which turns
  generated tokens into text, primes its decode stream with the whole prompt, and its first step decodes all of it to
  find where the new text starts: 82 ms for a 231K-token prompt, before the first token of every such request reaches
  the client. It is now primed with the prompt's last few tokens (the shortest run of 4-23 that decodes to whole
  characters), as vLLM did before; every step gives the same text. On `gb300` a 231K-token conversation that comes
  back gets its first token after 174 ms instead of 250.
- **A returning conversation's prompt is not hashed again.** vLLM's prefix cache hashes every prompt in blocks of 4
  tokens, each hash chained over everything before it: 89 ms of the engine's Python for a 223K-token prompt before the
  request can be scheduled, holding the lock the engine's main loop needs meanwhile. A conversation that comes back
  sends its whole history again, so the hashes of its earlier blocks are those its previous request already had: they
  are now taken over from it (only where the tokens they cover and the LoRA and cache salt all match, so they are the
  hashes vLLM would compute) and only the new blocks are hashed. On `gb300` a 231K-token conversation that comes back
  gets its first token after 81 ms instead of 171, a 59K-token one after 143 instead of 166. The previous request is
  found among recent prompts by fingerprints of their beginnings (one every 4,096 tokens, each over everything before
  it), so a conversation that comes back after many others, as with many agents at once, is found too (1.11 and 1.12
  looked at the 8 latest long prompts only).
- **No compiles in the middle of serving.** The prompt attention merges the pieces of a long context with a kernel
  that is compiled for each split count. The image compiles it at start-up for 2 pieces only, so the first next turn
  over a long context compiled its 128-piece version on the engine's thread: about half a second in which every
  running request waited, after every start. It is now compiled at start-up for every split count a launch reaches,
  and the prompt attention's compiled kernels are kept in the state directory (in a folder named by the image, the
  driver, the GPU and the engine code), so a later start loads them: the first long return after a start answers
  after 71-163 ms instead of 0.54-0.64 s, and `gb300` is ready after 181-255 s instead of 300-390 s
  (`INK2_FA4_SPLITS`, `INK2_FA4_CACHE`).
- **Short convolution and residual mix in one kernel (`rtx-fast`, `rtx`).** The image has a fused kernel for the
  short convolution and the following attention-residual mix, used only when the model is split over several GPUs.
  `rtx-fast` and `rtx` use it on one GPU too: two kernels per layer instead of four, 4-6% more decode steps per second
  in `rtx-fast`, and in `rtx` 2-4% more tokens per second at 1-16 requests, on unrelated conversations as well. It adds
  in another order than the separate kernels and its result for a token depends a little on the rest of the batch; the
  next-token distributions stay as close to the 8-bit release (in `gb300` and `rtx` it moves the KL divergence by
  -0.0008 to +0.0008, within the measurement's noise). `gb300` keeps the separate kernels by default
  (`INK2_CONVMIX=1` turns the fused one on there too).

## Output quality

The reference is the model's 8-bit release
([thinkingmachines/Inkling-2-Small-MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8)). Mean KL
divergence of the next-token distribution from it, and how often both pick the same most likely token (in brackets),
over 36,848 positions in 18 windows of wiki text, code, chat, maths and Chinese (full vocabulary), each profile with
its defaults. The windows are read as a server reads prompts (whole) and in steps of 32 tokens, so that every step
goes through the decode path and `rtx`'s band:

| | whole windows | 32-token steps |
|---|---:|---:|
| `gb300` (the official NVFP4 weights) | 0.0177 (96.20%) | 0.0190 (96.03%) |
| `rtx` (the same weights, part of them on the RTX) | | 0.0183 (96.28%) |
| `rtx-fast` | 0.0216 (95.91%) | 0.0218 (95.75%) |

With `KV_BITS=16` the same measurements give 0.0181 and 0.0177 for `gb300`, 0.0177 for `rtx` (with the separate
short-convolution kernels of 1.8) and 0.0216 and 0.0210 for `rtx-fast`: the 8-bit cache adds about 0.001 in 32-token
steps and nothing measurable in whole windows. Measured against the 16-bit server itself, it moves the next-token
distributions about as much as reading the prompts in other chunks does: KL 0.015 between the 16-bit and the 8-bit
`gb300` server, 0.014 between the 16-bit `gb300` server reading in whole windows and in 32-token steps. DSpark changes
none of this: speculative sampling keeps the model's own distribution.

The 3-bit copies on the RTX compute with 16-bit activations, so they lose less than the official 4-bit weights with
4-bit activations (with the copies on the RTX and the official weights everywhere else, 0.0183 against 0.0188 measured
the same way); recalibrating layers 40-47 to 4 bits costs about 0.003, and `rtx-fast`'s 8-bit attention projection
and fused short convolution + mix about 0.001 together (within the measurement's noise). `rtx`'s band costs nothing
measurable: in 32-token steps `rtx` gives what `gb300` gives, with the band on every layer or only on the 4-bit ones
(`BAND4_RULE=nv`; 0.0177 each with 16 bits). The chunk size changes the order of a few sums: an 8,512-token prompt
read in one chunk instead of two moves a token's log-probability by 0.002 on average, with the same most likely token
at 8,502 of 8,511 positions.

Checks run on this release (each profile with its defaults; `gb300` / `rtx` / `rtx-fast`; `rtx` ran a shorter set in
1.11, QA, its outputs against 1.10's, returns, unrelated conversations and lil-bench, so its other numbers are
1.10's, with the same outputs):

- QA 6/6 / 6/6 / 6/6, and everyday prompts read by eye: an essay, an explanation, code, Chinese, a multi-turn chat, a
  list, a summary, maths (`bench/sample_outputs.py`);
- OpenAI API options (sampling settings, stop strings, logprobs, n, JSON schema, penalties): 20/25 / 20/25 / 20/25.
  With drafting on (every profile) the five that fail set `min_p` or `logit_bias`, which vLLM refuses while
  speculative decoding is on;
- tool calls 2/2 / 2/2 / 2/2, with thinking on and off;
- answers independent of request order: one stream 93/96 / 93/96 / 92/96, four streams 176/192 / 172/192 / 175/192
  (see [Limitations](#limitations));
- short prompts answered beside 8 decoding requests (`bench/short_mixed_check.py`): 23/23 / 23/23 / 23/23 (the 24th,
  which is answered wrongly even alone, left out; see [Limitations](#limitations));
- 16 prompts of 30K tokens at once: 16 / 15 / 16 answered correctly (in `rtx` one request spent its 600-token budget
  thinking and gave no answer), and 16 / 16 in `gb300` and `rtx-fast` with the KV cache's second home;
- GSM8K at temperature 1 with 8 requests at once: 196 / 196 / 193 of 200;
- a needle at three depths of 129K- and 513K-token prompts and in the middle of a 996K-token one
  (`bench/needle.py --seed 7 --max-tokens 256`): 7 / 7 / 7 of 7 found;
- the 8-bit server against a 16-bit cache that holds the same rounded numbers (`gb300` and `rtx-fast`): prompt
  log-probabilities (8,511 and 15,684 positions), greedy texts (12 prompts), greedy continuations of 22K-, 53K- and
  159K-token prompts, needles and the KL test's logits identical; the same logits with two different expert
  placements; and `rtx-fast` with `KV_BITS=16` against a build without the 8-bit code: prompt log-probabilities and
  greedy texts identical;
- the tighter packing (6-bit scale codes, the embedding in Grace memory, the allocator) against the same tree
  without it: prompt log-probabilities (8,511 and 15,684 positions), greedy texts (12 prompts) and greedy
  continuations of 22K-, 53K- and 159K-token prompts identical in `gb300`, `rtx` and `long-rtx-fast`;
- the smaller memory of a prompt chunk (the shared buffer block, the prompt attention in pieces, the draft model's
  features written in place, tensors let go early, draft graphs only for the batch sizes that draft) against a build
  without it, with the same expert placements: prompt log-probabilities (8,511 and 15,684 positions), greedy texts (12
  prompts), greedy continuations of 22K-, 53K- and 159K-token prompts and a needle at three depths of a 129K-token
  prompt identical in `gb300` (also with `KV_BITS=16`), `rtx` and `rtx-fast`; and each profile's default launch,
  with its larger expert set, against the same profile with fewer experts in GPU memory: prompt log-probabilities and
  greedy texts identical in all three;
- the faster prompt chunks (the attention's set-up as kernels of their own, the queries clipped in place, the copy
  awaited at the expert step, the spare pages) against 1.8 with the same expert placements: prompt
  log-probabilities (8,511 and 15,684 positions), greedy texts (12 prompts), greedy continuations of 22K-, 53K- and
  159K-token prompts and a needle at three depths of a 129K-token prompt identical in `gb300`, `rtx` and
  `rtx-fast`; in `gb300` also short and resumed prompts (1.5K-6K tokens, and a prompt grown from 5K to 20K tokens
  behind its cached prefix) and the KL test's logits in 32-token steps;
- the scratch's block table filled on the GPU against the one filled on the CPU: 3,000 random tables equal
  (`tools/test_scratch_table.py`); the server with and without it (`gb300`): prompt log-probabilities and greedy texts
  identical (and identical to 1.9), 16 x 30K-token prompts at once 16/16, short prompts beside 8 decoding requests
  23/23;
- the KV cache's second home (`KV_HOST_GB`): QA and the outputs against 1.10's (prompt log-probabilities, greedy
  texts) in `gb300` at 128 GiB and `rtx-fast` at 160 GiB, 16 x 30K-token prompts at once 16/16 in both, conversations
  returned from it with the tokens they get from GPU memory; 2 hours of the agent benchmark's scenarios with 16 x 30K
  prompts at once every 8 minutes (`gb300`, 64 GiB: no errors, host memory flat, the least free GPU memory as without
  it); the agent benchmark with and without it (see [A larger KV cache](#a-larger-kv-cache));
- the start-up warm-up of the decode attention's split-merge and the routing kernel (`INK2_WARMUP`): the same outputs
  with and without it, the first long requests without their compile stalls (a new 64K-token prompt's first token 2.6 s
  instead of 3.1 s on a fresh state directory), 30 s more start-up on a fresh state directory and 0.2 s on a warm one;
- the prompt block hashes taken over against vLLM's own: equal for 240 requests (block sizes 4 and 16, lookahead 0-3
  tokens, extended, diverging and new conversations, salts, LoRA ids; `tools/test_hashreuse.py`); the server with and
  without it (`gb300`): the same texts, log-probabilities and prompt lengths for 26 requests;
- the detokenizer started from the prompt's last few tokens against the image's: every step's text equal for 3,400
  prompt / continuation pairs, 1,070 of them without a clean suffix (`tools/test_detok.py`); the server with and
  without it (`gb300`): the same texts, log-probabilities and prompt lengths for 26 requests;
- long messages tokenized in pieces against the image's tokenization: the same ids for 4,606 texts cut at all of
  their 306,206 safe points (wiki text, Chinese, code, chats, random strings) and for 40 rendered conversations
  (`tools/test_tokpar.py`); the server with and without it: the same texts, log-probabilities and prompt lengths for 26
  requests of 7K-231K tokens (`bench/resume_ttft.py`, `gb300`); raw prompts against the image's call: the same ids for
  180 prompts with special tokens' text under 8 request options (truncation to the context, `truncate_prompt_tokens`
  on either side, no special tokens, offsets) at 4 piece sizes and from 8 threads at once; a 242K-token raw prompt
  the same 242,462 tokens on 1.12's server and on this one;
- the prefix fingerprints that find a returning conversation's previous request: vLLM's own hashes for 380 requests
  of 14 conversations interleaved, some sharing a system prompt of 2.5K or 9K tokens, every return finding its own
  previous request (`tools/test_hashreuse.py`);
- the start-up compile and the kept kernels of the prompt attention: 0 kernels compiled while serving three 255K-token
  conversations that come back behind 8 decoding requests, from an empty folder and from a filled one;
- the second home's bookkeeping against the image's: the same blocks loaded and stored and the same state of both
  caches after every step, in 5 cases on a CPU model of the server's cache groups; with
  `KV_HOST_GB` no errors and no preemptions in the return tests, and the same tokens for a conversation from the
  second home as from GPU memory;
- 1.13's release checks in every profile: QA, API options, 16 x 30K-token prompts at once, raw prompts, returns, the
  decode cells at 1 / 8 / 16 requests (the same code as 1.12: within the spread between starts); in `rtx-fast` also
  everyday prompts, tool calls, request order (92/96 one stream, 173/192 four), short prompts beside 8 requests
  (23/23), GSM8K (195/200), needles (7/7) and unrelated conversations; with the second home (`gb300` at 128 GiB,
  `rtx-fast` at 160) QA, 16 x 30K at once and returns after eviction;
- the coarse expert plans of long prompt chunks against the image's plans: prompt log-probabilities of 25K-, 30K-
  and 41K-token prompts and the greedy continuation of a 159K-token prompt identical in `gb300`;
- the tie rule: greedy continuations of a 159K- and a 534K-token prompt identical with the expert set fixed and with
  two random swaps per layer before every step (without the rule only 13 of 48 tokens matched after the 159K one);
- `rtx-fast` started from two different state directories: greedy texts (12 prompts), prompt log-probabilities
  (8,511 positions) and the answer to a 513K-token needle identical, token for token.

Moving experts between GPU memory, the RTX band and Grace memory is exact: prompt log-probabilities and greedy texts
are identical with the expert set fixed, following the text, or swapped at random before every step (102,133 swaps,
2,065 of them with the RTX). The faster prompt-attention kernel gives slightly different numbers than the fallback
(mean |Δ log-prob| 0.11 per token on an 8K-token text, the same as between any two attention kernels here), with the
same mean log-likelihood.

## Limitations

- **Early release.** Expect rough edges; issues are welcome.
- A request gives the same answer every time it runs alone, but its numbers can change slightly with what else runs at
  the same time: the attention kernels divide their work by the size of the batch, drafting changes the rows of a
  step, in `rtx-fast` the RTX's kernel divides each expert's work by it too, and in `rtx-fast` and `rtx` the fused
  short convolution + mix adds in an order that depends on it. A greedy answer at a near-tie can then change (the
  request-order check with four streams: 176/192 / 172/192 / 175/192, `gb300` / `rtx` / `rtx-fast`).
  Some near-ties sit differently for good: one of the check's 24 short prompts (how many sides a hexagon has) gets an
  explanation instead of the number even alone, so the check leaves it out.
- A prompt resumed from a cached prefix is read in other chunks than the same prompt read new, which changes a few
  sums. That only shows at a near-tie, but very long prompts have some: asked for the passphrase hidden in a
  513K-token needle, the model's first word is close to a three-way tie between the passphrase, an explanation that
  ends with it, and a refusal, so the same request can be answered either way depending on the build and on what was
  cached (in this release's check: no profile refused or missed one). Short prompts can sit on one too: in the
  request-order check with one stream (93/96 / 93/96 / 92/96) the request for the first 20 even numbers after a short
  preamble is answered in full when read new, but once its preamble is cached it often starts thinking despite
  `reasoning_effort` none or stops early.
- Every profile drafts tokens with DSpark by default (see [How it works](#how-it-works)). While it is on, vLLM refuses
  requests that set `min_p` or `logit_bias`; `SPEC=` turns it off (`rtx-fast` then keeps about 580 more experts in GPU
  memory, `gb300` about 500).
- With the default 8-bit KV cache the attention reads keys and values rounded to 8 bits, so a text can part from a
  16-bit server's at a near-tie; `KV_BITS=16` computes the attention exactly as the official kernels do. What is exact
  in this README stays exact with 8 bits: moving experts between GPU memory, the RTX band and Grace memory, the
  megakernel, the tie rule, prompt staging and the 6-bit scale codes give the same outputs bit for bit either way.
- Computing the least used experts on the Grace cores (as 4-bit copies) is built but off: on this machine it was
  slower than letting the GB300 read them in place (7% at 8 requests, 16% at 16), because the cores take longer per
  expert than the GPU's read over NVLink-C2C. It stays in the code as an experiment (`INK2_GRACE`).
- A prompt chunk holds up the other requests while it runs (about 0.9 s at 16,384 tokens, 0.65 s at 8,192).
- With the RTX in use (`rtx`, `rtx-fast`, `long-rtx-fast`) the RTX's kernel polls for its work while a decode step
  runs (about 15-25 W more there). If the RTX stops answering in the middle of a step (for example while its PCIe link
  recovers), the GB300's kernel stops the server after a bounded wait instead of hanging; `./ink2.sh up` starts it
  again.
- One server per station; the patches assume vLLM's preview image named above.

## Credits

- **Inkling 2 Small** by Thinking Machines (Apache 2.0), and the vLLM project's Inkling 2 support (model code,
  kernels, parsers) in the preview image.
- **The 3-bit copies**: brandonmusic's TR3v4 recipe
  ([GLM-5.2-EXL3-TR3v4 model card](https://huggingface.co/brandonmusic/GLM-5.2-EXL3-TR3v4-3.5bpw-MTP78), MIT),
  implemented here on ExLlamaV3's ([turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), MIT)
  trellis and LDLQ primitives; QTIP (Tseng, Sun, Hou & De Sa, [arXiv:2406.11235](https://arxiv.org/abs/2406.11235)) for
  trellis-coded quantization, QuIP# (Tseng et al., [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)) for Hadamard
  incoherence processing, and QuIP (Chee et al., [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)) for LDLQ
  rounding. HOBBIT (Tang et al., [arXiv:2411.01433](https://arxiv.org/abs/2411.01433)) for keeping lower-precision
  copies of less used experts.
- **Layers 40-47 at 4 bits**: GPTQ (Frantar, Ashkboos, Hoefler & Alistarh,
  [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)); NVIDIA, [Pretraining Large Language Models with
  NVFP4](https://arxiv.org/abs/2509.25149) (the format and the recipe's higher-precision last layers); Four Over Six
  (Cook et al., [arXiv:2512.02010](https://arxiv.org/abs/2512.02010)), the activation scale rule vLLM uses for NVFP4,
  which the calibration models.
- **Keeping the most used experts on the GPU, the rest in CPU memory**: Fiddler (Kamahori et al.,
  [arXiv:2402.07033](https://arxiv.org/abs/2402.07033)); MoE-Infinity (Xue et al.,
  [arXiv:2401.14361](https://arxiv.org/abs/2401.14361)) for activation-aware expert caching; HybriMoE (Zhong et al.,
  [arXiv:2504.05897](https://arxiv.org/abs/2504.05897)) for splitting a layer's experts between processors.
- **An expert cache that follows the text**: Eliseev & Mazur, [Fast Inference of Mixture-of-Experts Language Models
  with Offloading](https://arxiv.org/abs/2312.17238) (per-layer expert cache); Lin, He & Chen, [In-depth Analysis on
  Caching and Pre-fetching in MoE Offloading](https://arxiv.org/abs/2511.05814) (frequency-based replacement);
  FineMoE (Yu et al., [arXiv:2502.05370](https://arxiv.org/abs/2502.05370)) for score-based caching under changing
  traffic.
- **Reading CPU memory in place over NVLink-C2C**: DAK (Lin, Guo & Lin,
  [arXiv:2604.26074](https://arxiv.org/abs/2604.26074)), and NVIDIA's DGX Station development guide (coherency, ATS).
- **Speculative decoding** (the DSpark drafter): Leviathan, Kalman & Matias, [Fast Inference from
  Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192); Chen et al., [Accelerating Large Language
  Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318); [DSpark: Confidence-Scheduled
  Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147); draft length per batch
  size as in TurboSpec (Liu et al., [arXiv:2406.14066](https://arxiv.org/abs/2406.14066)). Choosing how many drafts
  to check from the draft model's own confidence follows SpecDec++ (Huang, Guo & Wang,
  [arXiv:2405.19715](https://arxiv.org/abs/2405.19715)) and dynamic speculation lookahead (Mamou et al.,
  [arXiv:2405.04304](https://arxiv.org/abs/2405.04304)); here (`INK2_DRAFT_CUT`) the rule is a fixed formula on
  the top probability of each draft's distribution and cuts the rows of a step that is already drafted.
- **8-bit attention projection**: the E4M3 format of Micikevicius et al., [FP8 Formats for Deep
  Learning](https://arxiv.org/abs/2209.05433), computed with cuBLAS through FlashInfer.
- **The draft model's 8-bit weights**: one absolute-maximum scale per row as in LLM.int8() (Dettmers, Lewis, Belkada &
  Zettlemoyer, [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)), here on the weights only.
- **8-bit keys and values**: the shared power-of-two scale per block of 32 numbers is the microscaling (MX) format of
  Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537).
- **The custom DeepGEMM megakernel**: DeepGEMM (DeepSeek,
  [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), MIT; vLLM's fork in the image), whose NVFP4
  mega-MoE kernel it is built from; MonoMoE (Gong et al., [arXiv:2609.04244](https://arxiv.org/abs/2609.04244)), one
  launch for routing, quantization, both projections, activation and reduction in quantized MoE decoding; MPK (Cheng
  et al., [arXiv:2512.22219](https://arxiv.org/abs/2512.22219)), a kernel's work scheduled as tasks inside it; Comet
  (Zhang et al., [arXiv:2502.19811](https://arxiv.org/abs/2502.19811)) and FlashMoE (Aimuyo, Oh & Singh,
  [arXiv:2506.04667](https://arxiv.org/abs/2506.04667)), part of a kernel's processors given to the slow resource
  while the rest compute.
- **6-bit scale codes**: storing the experts' scale factors in fewer bits without loss is the idea of MXFP4-CSF in
  Local Inference Lab's [b12x](https://github.com/local-inference-lab/b12x/blob/2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88/docs/lossless-scale-compression.md)
  (Luke Alonso and Martin Vit; now part of [FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/5767)) and
  of their [lossless-CSF checkpoint](https://huggingface.co/local-inference-lab/Inkling-2-Small-NVFP4-CSF) of this
  model; the simpler code here, widened for free by the GPU's copy unit, follows derpseek's. Related work on lossless
  coding of exponents and block scales: Heilper and Singer, [Lossless Compression of Neural Network
  Components](https://arxiv.org/abs/2508.19263); Fan et al., [ZipServ](https://arxiv.org/abs/2603.17435).
- **Prompt staging**: Pre-gated MoE (Hwang et al., [arXiv:2308.12066](https://arxiv.org/abs/2308.12066)), moving
  the next block's experts from CPU memory to the GPU while the current block computes.
- **Local Inference Lab**'s llm-inference-bench (lil-bench) for the benchmark protocol.

## Layout

`ink2.sh` starts and stops the server; `ink2/` holds the patches that `sitecustomize.py` installs into vLLM's Inkling
2 model; `mega/` holds the decode step's per-layer kernels and its routing kernel (built at the first start); `rtx/`
holds the RTX's 3-bit expert kernel (`rtx-fast`) and `rtx4/` its kernel for the official 4- and 8-bit experts
(`rtx`, with a CPU reference of its arithmetic); `placement/` holds `gb300`'s expert placements and
the routing counts they were built from; `tools/mkplace.py` and `tools/mkplace4.py` build placements from routing
counts; `bench/` holds the checks and benchmarks. `rtx-fast`'s weights and placement are on Hugging Face
([chronarion/Inkling-2-Small-ink2](https://huggingface.co/chronarion/Inkling-2-Small-ink2)).

<details><summary>Settings (environment variables)</summary>

| variable | default | what it does |
|---|---|---|
| `PROFILE` | rtx-fast | `rtx-fast`: the RTX's 3-bit band, layers 40-47 at 4 bits and a larger GPU set, from `FAST_DIR`; `long-rtx-fast`: `rtx-fast` with `KV_STREAMS=2.06` (with the 8-bit KV cache the same launch as `rtx-fast`); `rtx`: the official weights with the next most used experts also on the RTX PRO 6000 (the checkpoint's own bytes, `rtx4/`) and drafting; `gb300`: the official weights on the GB300 alone, drafting at 1-4 requests. |
| `FAST_DIR` | the `fast` folder of chronarion/Inkling-2-Small-ink2 under `/data/hf` | the files of `rtx-fast` and `long-rtx-fast` (`band/`, `gptq40/`, `placement.json`) |
| `BAND4_RULE` | all | `all`: every layer's band on the RTX; `nv`: the 4-bit layers only (outputs as on the GB300 alone, slower) |
| `INK2_BAND4_BUILD` | fast | the RTX kernel's build: `fast`, `fasti` (sums independent of the batch by construction, slower), `exact` (the test reference) |
| `INK2_FOLLOW_BAND` | 0.25 in `rtx` | experts may trade places between GPU memory and the RTX band (the cost of a band row next to a Grace read; 0: the band stays as placed) |
| `PORT` | 8111 | server port |
| `GB`, `RTX` | the author's UUIDs | CDI UUIDs of the GB300 and the RTX PRO 6000 |
| `MODEL` | the Inkling-2-Small snapshot under `/data/hf` | model directory |
| `MAXLEN` | 1048576 | maximum context length |
| `MAXSEQS` | 32 | maximum requests decoded together |
| `MAXBT` | 16384 | prompt tokens per step. More reads prompts faster and needs more memory: 16384 with its 3 GB staging buffer takes about 7.5 GiB more than 8192; with `MAXBT=8192` that memory goes to the experts instead (faster at 8-16 requests, prompts read about 30% slower) |
| `KV_STREAMS` | 1.04 (`long-rtx-fast`: 2.06) | how many requests of `MAXLEN` tokens the KV cache should hold: `up` prints what it holds and says so if that is less (`KV_STRICT=1`: it then stops the server). Below one request vLLM does not start at all |
| `KV_BITS` | 8 | `8`: the keys and values in the KV cache as 8-bit numbers with a power-of-two scale per 32 numbers (`ink2/kv8.py`): 52% of the memory per token, which the placement rule gives to experts (`rtx-fast`: to context; a larger `KV_STREAMS` gives it to context in every profile); `16`: the model's own 16-bit numbers; nothing else changes |
| `INK2_KV8_PROMPT_TOKENS` | `MAXLEN` | with `KV_BITS=8`: how many tokens the 16-bit buffer for prompt chunks holds (one layer, 4,096 bytes per token). Smaller saves that memory; a longer context is then read in pieces whose sums run in another order |
| `INK2_KV8_UNPACK` | 1 | with `KV_BITS=8`: `1` the decode kernel widens two 8-bit numbers per instruction (the GPU's packed conversion; where the image's assembler is too old for it, the kernel is assembled with Triton's own); `0` one multiply-add per number instead, slower, the same values |
| `GPU_MEM_UTIL` | 0.985 (`gb300` at `MAXBT` above 8192 with `ALLOC_CONF=`: 0.975) | share of GPU memory vLLM may use (it keeps its own margin for peaks on top of what it measures at the start) |
| `SPEC` | DSpark in every profile: `rtx-fast` and `rtx` 3 / 1 / 0 drafts for 1 / 2-16 / 17+ requests (`rtx-fast` with `INK2_DRAFT_CUT=1`: up to 5 / 1 / 0), `gb300` 2 drafts for 1-4 requests and none above | vLLM `--speculative-config` JSON; empty turns drafting off, and the start-up rule gives the draft model's memory to experts; `on` is the profile's own drafting |
| `EXTRA_ARGS` | | more `vllm serve` arguments |
| `INK2_PLACEMENT` | the largest of the profile's files that leaves the KV cache `KV_STREAMS` requests of `MAXLEN` tokens, by the GPU's free memory at the start. On an idle DGX Station GB300: `rtx-fast` and `long-rtx-fast` `placement-dspark.json` in `FAST_DIR`, `rtx` `placement/band4-all-92-count193-dspark.json`, `gb300` `placement/gen-count196-s16.json` (`gen-count205-s16.json` with `SPEC=`); with `KV_BITS=16` `rtx` `band4-all-92-count172-dspark.json`, `gb300` `gen-count177-s16.json` (`gen-count187-s16.json` with `SPEC=`), `long-rtx-fast` `fast-dspark-count129.json` (with `MAXBT=8192` larger files) | which experts stay in GPU memory and on the RTX (JSON: per layer the experts most used first, how many stay in GPU memory and how many go to the RTX). The files differ only in where an expert's bytes lie. Setting it skips the rule |
| `INK2_BAND` | (fast: `band/` in `FAST_DIR`) | the RTX's 3-bit expert files |
| `INK2_BAND_MAX`, `INK2_BAND_MIN_T` | 64 (`rtx`: 32), 1 | calls of this many tokens use the RTX (longer ones read the Grace-resident copies) |
| `INK2_EXPERT_OVERRIDE` | (fast: `gptq40/` in `FAST_DIR`) | per-layer expert weights that replace the checkpoint's (layers 40-47) |
| `INK2_FOLLOW` | 1 | the expert set follows the text (0: fixed) |
| `INK2_FOLLOW_PRIOR` | `placement/counts-gen.json` | routing counts behind the placement, the prior of the rule |
| `INK2_FOLLOW_PERIOD`, `_SWAPS`, `_TAU_F`, `_TAU_M`, `_Z`, `_KAPPA`, `_TH`, `_TM`, `_MARGIN`, `_PMAX`, `_GRACE`, `_GRACE_OUT`, `_COST_NV`, `_COST_MX` | 8, 4 (`gb300`: 16), 128, 1024, 2.0, 128, 512, 4096, 2, 128, 128, 256, 5.8, 4.1 | the rule's parameters (see `ink2/follow.py`) |
| `INK2_PARALLEL` | 1 | Grace-resident experts on a second stream (calls up to `INK2_PAR_MAX` = 512 tokens) |
| `INK2_FA4` | all | prompt attention kernel: `all` (fast kernel everywhere), `window` (sliding-window layers only), `none` (vLLM's choice) |
| `INK2_COUNT` | (off) | path: write routing counts of generated tokens there every 30 s (to build a placement) |
| `INK2_GRACE`, `INK2_GRACE_INT4`, `INK2_GRACE_MIN_T`, `INK2_GRACE_THREADS`, `INK2_GRACE_CORE0`, `INK2_GRACE_TIMEOUT_MS` | (off) | experimental: the least used experts computed on the Grace cores (see `ink2/graceband.py`) |
| `INK2_ROUTE3` | 1 | with `INK2_ROUTE5=0`: the older routing kernel for calls of up to 32 tokens (0: a route per place) |
| `INK2_ROUTE5` | 1 | the compact routing kernel (0: the older one) |
| `INK2_MEGA` | 1 | decode steps: the megakernel for all experts of a layer (0: a chain of kernels) |
| `INK2_MEGA_MXFP8` | 1 | layers 40-47 (8-bit experts) take it too (0: their kernel chain) |
| `INK2_BAND_PEER` | as `INK2_MEGA` | `rtx-fast` and `rtx`: the RTX's experts as one kernel per decode step (0: launches per layer) |
| `INK2_BAND_PEER_MXFP8` | 1 | the same for the RTX's 8-bit experts of layers 40-47 (`rtx`) |
| `INK2_TIE` | ckpt | when two experts' selection values are exactly equal (about ten times in a 500K-token prompt), the one with the lower id in the checkpoint wins, as in the image itself; `position`: the lower position in the placement, (a long prompt's result then depends on where the experts lie) |
| `INK2_EMBED_HOST` | 1 | the input embedding table (1.73 GiB) lies in Grace memory and is read in place (the same rows bit for bit; a 16,384-token prompt chunk gathers its rows in 0.4 ms); 0 keeps it in GPU memory |
| `INK2_SF6` | 1 (with `INK2_MEGA=1`) | the block scales of the 4-bit experts in GPU memory as 6-bit codes: an expert takes 2.8% less there, with the same outputs bit for bit (the decode kernel reads the codes as they are; prompt chunks unpack a layer's codes into one shared buffer first); 0: scale bytes |
| `ALLOC_CONF` | `expandable_segments:True` | PyTorch's allocator options for the server (`PYTORCH_CUDA_ALLOC_CONF`): about 1.5 GiB more free GPU memory under load; empty: PyTorch's defaults |
| `KV_HOST_GB` | 0 (off) | a second home for the KV cache in the Grace side's memory, in GiB (64 holds about 3.6M tokens). Every block is copied there as it fills; a conversation whose blocks have left GPU memory then comes back as a copy instead of being read again (64K tokens: 0.3 s instead of 2.9 s), with the same outputs. Needs that much host memory free beside the experts kept there; the start says so if it is missing |
| `KV_LEND` | 0 | `gb300` with `KV_HOST_GB`: 1 lends the KV cache's spare memory to more experts in GPU memory ([Lending the KV cache's spare memory to experts](#lending-the-kv-caches-spare-memory-to-experts-kv_lend1-gb300)); it sets `INK2_GROW` to `placement/gen-count220-s16.json`, `INK2_GROW_VMEM=1` and `INK2_GROW_POOL=1` |
| `INK2_KV_HOST_PAGEIN` | 0 | with `KV_HOST_GB`, 1: the API server keeps each conversation's last prompt as token ids (found again by a hash of the request's messages, or of a completion's text). When a request continues a conversation whose blocks may have left GPU memory, those ids go to the engine at once, so the copy from the host store starts before the new prompt is rendered and tokenized; the engine ends such a page-in request when the blocks are in GPU memory, without computing anything (`ink2/pagein.py`). Off by default: with long messages tokenized in pieces (`INK2_TOKPAR`) the request itself reaches the engine about as soon as the page-in would, and on gb300 the page-in at arrival measured the same at 60K tokens and 22-60 ms later at 240K than the copy started by the scheduler (one sample each). 0: the copy starts when the scheduler first sees the request. `INK2_KV_HOST_PAGEIN_MIN`, `_VOLUME`, `_KEEP`, `_TIMEOUT` (8192, 0.5, 33554432, 15): the shortest conversation paged in ahead, in tokens; how much other requests must have had computed since the conversation's last request, as a share of the GPU KV cache; token ids kept in all; seconds after which a page-in request is given up. With `INK2_GROW_POOL=1` a conversation whose last request arrived longer ago than the pool's hold counts the cache as `INK2_KV_HOST_PAGEIN_POOL` (16384) tokens, since the pool lends what the cache does not hold |
| `INK2_KV_HOST_REFRESH_S`, `INK2_KV_HOST_SCAN_LOADED` | 60, 1 | with `KV_HOST_GB`: a conversation's host copies are walked block by block (to keep them the most recently used) at most this often; a request whose prefix was just copied in from the host store does not have that prefix checked block by block again (0: the image's check, about 0.8 ms per 1,000 tokens at the request's first step) |
| `INK2_KV_HOST_TRACE` | 0 | development, with `KV_HOST_GB`: the slow calls of the tier's bookkeeping in the server's log, every copy from the second home (and every slow one to it) with the time it took to hand to the copy engines, the KV cache's groups, and a timeline of every request of `INK2_KV_HOST_TRACE_LONG` (32,768) prompt tokens or more (arrival, lookups, the load and its end, first step, first token) |
| `INK2_KV_SCHED` | 1 | with `KV_HOST_GB`: the second home's bookkeeping for a returning conversation finds the blocks of each group's hit as its non-null tail instead of walking every entry (60,000 per conv-state group at 240K), and stores long block ranges by reading their non-null entries and the GPU cache's own keys instead of looking up every null entry; the same copies in the same order (it is what made the first return from GPU memory of a long conversation not walked in the last minute hold one step, with every other request waiting, for about 0.2 s) |
| `INK2_GROW` | (off) | experimental, `gb300`: each layer's part in GPU memory can hold more experts than its placement says. The value is a placement file built from the same routing counts, whose counts are the capacities, or a number of experts per layer. Decode steps compute the positions below a bound from GPU memory and the rest from Grace memory; the bound is a word the routing kernel reads at every call, so it can move while the server runs, and the slots behind the placement's count hold copies of experts that also stay in Grace memory (`ink2/grow.py`). Prompt chunks keep the placement's split. The megakernel's tests give the same bits wherever the bound is, under swaps and while it moves |
| `INK2_GROW_BOUND`, `INK2_GROW_TARGET`, `INK2_GROW_STEP`, `INK2_GROW_HOLD`, `INK2_GROW_ISSUE` | full, (unset), 16, 8192, tail | with `INK2_GROW`: where the bound starts (`full`, `none` or a number of experts above the placement's count) and where the pager takes it afterwards; how many experts' copies may start per forward; no copy starts before a forward of this many tokens (a prompt chunk keeps the link to Grace memory busy); `tail`: a forward's copies start behind its pass through the model, beside sampling and drafting, which read nothing from Grace memory (`start`: before the forward, beside its first layers) |
| `INK2_GROW_VMEM` | 0 | with `INK2_GROW`: 1 gives the slots behind the placement's count device memory only while the bound needs them (address space reserved at load, memory mapped and unmapped in steps, `ink2/vmem.py`) |
| `INK2_GROW_POOL` | 0 | with `INK2_GROW_VMEM=1` and `KV_HOST_GB` (required: the launch stops without it): 1 takes that memory from the KV cache and gives it back when the cache needs it (`ink2/pool.py`: the cache is mapped in units of 512 blocks; the units beyond what the cache needs (blocks in use and held, the prompts still to be read, the spare units) drain side by side, the ones with the fewest blocks in use first, and leave when their last block is free; a zeroed allocation stands in for a unit that is out, read-only (one per size of range, always mapped whole), so a kernel that reads a block no request owns still reads memory; the stand-ins and the pager's scratch come out of the lent bytes, so the GPU has no less free memory than without the pool; a request takes back what its whole prompt needs before its first chunk, counted by vLLM's own block count, and an allocation that would still fail takes blocks back first; units leave up to four at a time and never beside a prompt chunk). `INK2_GROW_POOL_KEEP`, `_SPARE`, `_AFTER`, `_MAX`, `_HOLD`, `_DRAINS`, `_LEAVE` (2, 2, 1.0, all, 30, 64, 0.5): units the cache always keeps, free units it must have had for that many seconds before others start to drain, the most units out, how many seconds a finished request's blocks stay pinned, units that may drain at once, seconds between two departures (up to four units each; a departure waits for the step on the GPU once). `_SLOW_MS` (20): a take-back that long is written to the log; `_TRACE` (0): development, address ranges, every unit and slot range that moves, every request that loads blocks from the host store, and why an allocation still fails after a take-back |
| `INK2_STAGE_GB` | 3.0 (1.5 per 8,192 tokens of `MAXBT`; at `MAXBT=8192` and below 1.5, `rtx-fast`: 1.0) | the prompt staging buffer in GB (0: off) |
| `INK2_STAGE_MIN` | 1024 | prompt chunks of at least this many tokens use the staging buffer |
| `INK2_ARENA` | 1 | the 8-bit KV cache's prompt buffer (used inside a layer's attention) and the staging path's buffers (used inside its expert step) share one block of GPU memory; 0: a block each |
| `INK2_ATTN_SUB` | 4096 | a prompt chunk's attention works on at most this many query rows at a time (its relative-position logits and its output); 0: the whole chunk at once |
| `INK2_ATTN_PRO` | `own` | the set-up of a prompt chunk's attention (keys and values convolved, clipped and stored; queries clipped; relative-position logits) as kernels of their own, which run side by side; `image`: the image's one kernel, of which a processor runs one program at a time |
| `INK2_ATTN_INPLACE` | 1 | those kernels clip the queries where the projection wrote them, so a prompt chunk allocates no clipped copy (192 MiB of its memory peak at 16,384 tokens); 0: a copy |
| `INK2_STAGE_LATE` | 1 | a prompt chunk of more than 8,192 tokens waits for a layer's staged experts where its expert step first reads them, and starts the second half of their copy as soon as the previous layer is done; 0: the second half starts and ends with the layer's attention, as in 1.8 |
| `INK2_CONVSTATE_SINKS` | 8 | rows whose convolution inputs no later step reads store them into this many spare pages in turn; 1: one page for all of them, as in 1.8 (half of a prompt chunk's short-convolution time) |
| `INK2_PLAN_STEP` | 32 | a prompt chunk of more than 8,192 tokens rounds its expert GEMMs' tile count up to a multiple of this many tiles (1,024 tokens of chunk), so that its routing kernel is compiled for 9 chunk lengths instead of 257, with the same outputs bit for bit; 0: the image's plans |
| `INK2_TOKPAR` | 1 | messages, and raw prompts (`/v1/completions`), of `INK2_TOKPAR_MIN` (16,384) characters or more are cut into pieces of about `INK2_TOKPAR_PIECE` (8,192) characters at the tokenizer's safe points and tokenized at once on `INK2_TOKPAR_THREADS` (16) threads, with the same token ids (in raw prompts the special tokens' text stays special, and the tokenizer's truncation applies as before); 0: one piece of text after another on one core, as the image does |
| `INK2_DETOK` | 1 | for prompts of more than `INK2_DETOK_MIN` (64) tokens the detokenizer's stream starts from the prompt's last 4-23 tokens (the shortest run that decodes to whole characters), not from the whole prompt, with the same text; 0: the whole prompt, as the image does |
| `INK2_HASH_REUSE` | 1 | a prompt of `INK2_HASH_REUSE_MIN` (2,048) tokens or more takes over the prefix-cache block hashes of the recent prompt it shares the longest token prefix with (recent prompts kept up to `INK2_HASH_REUSE_TOKENS`, 8M tokens; found by their prefixes every 4,096 tokens, so a conversation that comes back after many other long prompts still finds its own) and hashes only the rest, with the same hashes; 0: every block hashed again, as the image does |
| `INK2_WARMUP` | 1 | the start-up compiles the kernel variants that new request shapes would otherwise compile in the middle of a request (once per variant and state directory, 0.1-0.3 s each): the decode attention's split-merge at every split count, block shape and token-count class a decode or verify step can launch, and the MoE route kernel at the rounded plans of long prompt chunks; compiles only, nothing runs, the outputs cannot change; one line in the server's log says what it compiled; 0: each variant compiles when it is first launched |
| `INK2_FA4_SPLITS` | 1 | the start-up also compiles the prompt attention's split-merge for the split count of a full-attention launch of fewer than 64 new tokens (128 splits: the next turn of a conversation whose prompt is all cached), which the image's start-up does not (7 more kernels); before, such a turn compiled it in the middle of a step, about 0.5 s with every other request waiting |
| `INK2_FA4_CACHE` | 1 | the prompt attention's compiled kernels kept in the state folder (`vllm/fa4/<hash of the image, driver, GPU and engine code>`), so a later start loads them instead of compiling them again |
| `INK2_DRAFT_FEATS` | 1 | the draft model's input features are written straight into its own buffer; 0: copies first, as the image does |
| `INK2_FWD_DROP` | 1 | tensors are let go once they are not read again (the previous layer's when the next starts, the attention's inputs once projected); 0: as the image |
| `INK2_DRAFT_GRAPHS` | used | the draft step's CUDA graphs only for the request counts that draft; `all`: for 1-32 requests |
| `INK2_PDL` | 1 | small kernels let the next kernel start early (0: off; the outputs are the same either way) |
| `INK2_QKVR_FP8` | `rtx-fast`: 1, others: 0 | the attention's input projection in 8 bits (FP8), converted at load |
| `INK2_QKVR_TACTIC` | default | which cuBLAS algorithm the 8-bit projection runs. `default`: cuBLAS's own choice for each call size, the same at every start. `tuned`: FlashInfer times the algorithms at the first start and keeps the winners in the state directory; no faster in the benchmark here, and two state directories can then compute slightly different numbers (the algorithms add in different orders) |
| `INK2_CONVSTATE` | 1 | short-convolution state pages only where they are read again (0: vLLM's page per token) |
| `INK2_CONVMIX` | `rtx-fast`, `rtx`: 1; `gb300`: 0 | 1: the image's fused short convolution + residual mix (two kernels per layer instead of four) |
| `INK2_DRAFT_FP8` | 0 | 1: the drafter's dense layers in 8 bits (1.5 GB more KV cache, slightly fewer drafts accepted) |
| `INK2_DRAFT_CUT` | 0 | 1 (`rtx-fast`): at one request the server drafts up to `INK2_DRAFT_CUT_DRAFTS` (5) tokens and a step checks only the drafts whose rows are likely to yield a token (`INK2_DRAFT_CUT_TAU`, 0.16: the smallest chance worth a row). Ordinary conversations about +4%, the benchmark's essay prompt -1 to -4%; with 4 drafts about even on both |
| `INK2_DRAFT_TRIM` | 1 | the draft model samples only the positions a step can check (0: all 7; the outputs are the same either way) |
| `INK2_DRAFT_W8` | 1 with drafting | the draft model's largest weights in 8 bits with one scale per row, the numbers it multiplies them with in 16 bits (`ink2/draftw8.py`): the text is the full model's either way, only how many drafts are accepted can change; 0: its 16-bit weights. Off without drafting (`SPEC=`) and with `INK2_DRAFT_FP8=1` |
| `INK2_DRAFT_W8_ONLY` | `rtx-fast`, `long-rtx-fast`, `rtx`: `qkv_proj,gate_up_proj,down_proj,head,fold`; `gb300`: `qkv_proj,o_proj,gate_up_proj,down_proj,head,fold` | which weights `INK2_DRAFT_W8` converts, from `qkv_proj`, `kv_proj_ctx`, `o_proj`, `gate_up_proj`, `down_proj`, `head` (an 8-bit copy of the output projection for the draft model's first guesses) and `fold` (its sequential head's projection); empty: all of them. The defaults are those whose 8-bit product is faster at every number of requests the profile drafts for; what they free goes to the KV cache |
| `INK2_DRAFT_W8_GLUON` | 1 | on the GB300 (and other GPUs of its generation, sm_100 / sm_103) the 8-bit products take the second kernel (`ink2/draftw8g.py`) for the weights and numbers of rows where it measured faster than the first (the table `_GCFG` in `ink2/draftw8.py`); 0: the first kernel for every call. `INK2_DRAFT_W8_CFG` (a JSON file, development) replaces either kernel's tile sizes for the weights and numbers of rows it names |
| `INK2_DRAFT_FUSE` | 1 with drafting | the draft step's small kernels merged into a few (`ink2/draftfuse.py`): 74 kernels per step at one request instead of 144; the text is the full model's either way, only how many drafts are accepted can change; 0: the image's kernels. Off without drafting (`SPEC=`); with `KV_BITS=16` the attention's parts keep the image's kernels |
| `INK2_DRAFT_FUSE_MARKOV` | 1 | with `INK2_DRAFT_FUSE`: each step of the draft model's sequential head as one kernel; 0: the image's step (the head's context and the soft-cap stay merged) |
| `INK2_ATTN_PAR` | `rtx-fast`: 1, others: 0 | 1: in the 8 full-attention layers the key and value projections run beside the query projection in steps of up to 8 rows (0: one after the other; the outputs are the same either way) |
| `INK2_L2PUMP` | 0 | 1 (experiment): prefetch the next layer's 8-bit attention projection behind the megakernel (about +1.5% at one request; off because kernels of this kind have stalled a server, see `ink2/pump.py`) |
| `INK2_BAND_EARLY` | 0 | 1 (`rtx-fast`): the RTX stages and rotates a step's rows while the routing kernel runs (about +1-2% at one request) |
| `INK2_DEBUG` | 0 | 1: checks after every MoE stage outside CUDA graphs (names the stage of a GPU fault) |
| `INK2_PROF_STEPS` | (off) | `start:stop`: cudaProfilerStart / Stop around those decode steps (development) |

</details>

<details><summary>Files</summary>

| file | what it is |
|---|---|
| `ink2.sh` | start / stop / status / logs of the server container |
| `sitecustomize.py` | installs the patches when vLLM imports its Inkling 2 model |
| `ink2/split.py` | the MoE layer: experts split between GPU memory, the RTX and Grace memory, the second stream, routing counts |
| `ink2/band.py` | the RTX's part: its experts, the pinned hand-off slot, the send and stage kernels |
| `ink2/route3.py` | the older routing kernel (`INK2_ROUTE5=0`) |
| `ink2/combine2.py` | one combine kernel over all parts (and the counts) |
| `ink2/mega.py`, `mega/megamoe.py`, `mega/include/ink2_mega/` | the per-layer decode kernel: NVFP4 and MXFP8 versions and their exact epilogues (`exact.cuh`); built at the first start |
| `mega/LICENSE.DeepGEMM` | DeepGEMM's license (MIT): the per-layer kernel is built from DeepGEMM's mega-MoE kernel |
| `ink2/route5.py`, `mega/route5.cu` | the routing kernel |
| `ink2/peer.py`, `rtx/peer.cuh` | the RTX's one-kernel-per-step mode: the mailbox and its protocol |
| `ink2/stage.py` | prompt staging: the copies and the staged expert step |
| `ink2/embed.py` | the input embedding table in Grace memory |
| `ink2/tie.py` | equal selection values go to the lower checkpoint expert id |
| `ink2/sf6.py`, `mega/sf6.cu` | 6-bit scale codes for the 4-bit experts in GPU memory: the rule, the pack and unpack kernels |
| `ink2/band4.py`, `rtx4/moe4i.py`, `rtx4/moe4i.cu` | the RTX's kernel for the official 4- and 8-bit experts (`rtx`) |
| `ink2/pdl.py` | lets three of the image's small kernels start their successor early |
| `ink2/qkvr8.py` | the 8-bit attention input projection (`rtx-fast`) |
| `ink2/follow.py` | the expert set that follows the text: rates, the swap rule, the ledger |
| `ink2/attn.py` | the prompt-attention kernel choice |
| `ink2/pagein.py` | `KV_HOST_GB`: the API server's side of starting a returning conversation's copy when its request arrives |
| `ink2/grow.py`, `ink2/vmem.py`, `ink2/pool.py` | experimental (`INK2_GROW`): a part in GPU memory that can grow: the bound and its pager; device memory that is mapped and unmapped in steps; the KV cache's memory lent in units |
| `ink2/graceband.py`, `cpuband/` | experimental: the least used experts on the Grace cores |
| `ink2/debug.py` | `INK2_DEBUG` checks |
| `rtx/moe3i.py`, `rtx/moe3i.cu` | the RTX's 3-bit trellis expert kernel (built at the first start) |
| `inc/` | links to CUDA headers inside the image that its default include path lacks (for the kernel builds) |
| `tools/mkplace.py`, `mkplace4.py`, `mkplace_small.py`, `plsize.py` | a placement from routing counts and a GPU memory budget; the RTX band of `rtx`; a smaller GPU set around a band that stays (`long-rtx-fast`); what a placement takes in GPU memory |
| `ink2/kv8.py`, `ink2/kv8attn.py`, `ink2/kv8prompt.py` | `KV_BITS=8`: the 8-bit cache's layout and its store; the decode and draft attention kernel that widens it; the prompt chunks' 16-bit buffer |
| `ink2/arena.py`, `ink2/attnsub.py`, `ink2/peak.py` | the memory of a prompt chunk: one block for the attention's and the expert step's buffers; the prompt attention in pieces of query rows; the draft model's features written in place and the previous layer's tensors let go |
| `ink2/kvtile.py`, `ink2/relrows.py` | the set-up of a prompt chunk's attention: the key / value store, the query and relative-position clips and the relative-position logits as kernels of their own |
| `ink2/plancap.py`, `tools/test_plancap.py` | the expert GEMMs' plan of a long prompt chunk in coarse steps; its test without a GPU |
| `ink2/tokpar.py`, `tools/test_tokpar.py` | long messages and raw prompts tokenized in pieces on several cores; its test against the image's tokenization (texts cut at every safe point, rendered conversations, raw prompts under the request options that reach the tokenizer, threads) |
| `ink2/detok.py`, `tools/test_detok.py` | the detokenizer started from a short clean suffix of the prompt; its test against the image's detokenizer (every step's text, prompts ending inside characters included) |
| `ink2/hashreuse.py`, `tools/test_hashreuse.py` | a returning conversation's prompt block hashes taken over from its previous request; its test against vLLM's own hasher |
| `ink2/warmup.py` | `INK2_WARMUP`: the split-merge's and the route kernel's variants compiled at start-up |
| `ink2/fa4warm.py` | `INK2_FA4_SPLITS`: the prompt attention's split-merge for the split counts a launch reaches, compiled at start-up |
| `ink2/kvsched.py` | `INK2_KV_SCHED`: the second home's bookkeeping without walking null blocks |
| `ink2/draftw8.py`, `tools/test_draftw8.py` | `INK2_DRAFT_W8`: the draft model's 8-bit weights, their first kernel and the tables that pick a kernel and its tile sizes for each weight and number of rows; its test, without a GPU through Triton's interpreter and with `--gpu` on the GPU (both kernels: every weight's shape at every number of rows against a reference, every 8-bit number's widening, the split sums' order, CUDA graphs; the tables' choices) |
| `ink2/draftw8g.py`, `tools/test_draftw8g_model.py` | the second kernel of the 8-bit products (Gluon, for the GB300's tensor-memory matrix instructions); a model of it without a GPU: every weight and input tile read and every output written once, its pipeline's waits and hand-overs under random completion orders, the split sums' counters, its arithmetic |
| `tools/bench_draftw8.py` | both 8-bit kernels against the 16-bit product for every weight and number of rows, and the search for their tile sizes |
| `ink2/draftfuse.py`, `tools/test_draftfuse.py`, `tools/integ_draftfuse.py` | `INK2_DRAFT_FUSE`: the draft step's merged kernels; their test against the image's kernels (without a GPU through Triton's interpreter, with `--gpu` on the GPU), with one draft step of a small draft model built from the image's own classes run with the image's methods and with the merged ones (the same caches, attention inputs, logits and drafts; on the GPU also captured in a CUDA graph and replayed) |
| `bench/resume_ttft.py` | time to the first token of long new prompts, of long conversations that come back and of a growing agent conversation, with the outputs saved for comparing two servers |
| `tools/test_attn_sub.py` | the prompt attention in pieces against the image's attention step: output, KV cache and convolution state bit for bit |
| `tools/test_attn_pro.py` | those kernels, and the attention step with them, against the image's: KV cache, convolution state, clipped queries, relative-position logits and outputs bit for bit |
| `tools/test_stage_order.py` | the order of a prompt chunk's staging, without a GPU: an expert step reads the buffer only behind both halves of its copy, each half starts only when its place in the buffer is free, the attention waits for no copy |
| `ink2/convstate.py`, `tools/test_convstate_sinks.py` | short-convolution state pages only where they are read again; the spare pages' bookkeeping, without a GPU |
| `tools/test_kv8_store.py`, `test_kv8_decode.py`, `test_kv8_prompt.py`, `test_kv8_cvt.py`, `test_scratch_table.py` | `KV_BITS=8`'s tests: the store against a reference, the decode and prompt paths against the image's kernels on the widened numbers (bit for bit), the decode kernel's widening for every 8-bit number and scale; the prompt path's block table filled on the GPU against the host-built one |
| `placement/gen-count196-s16.json`, `gen-count205-s16.json` | `gb300`'s placements with the 8-bit KV cache: 10,464 experts in GPU memory beside the draft model (the default), 10,928 without it (`SPEC=`) |
| `placement/gen-count197-s16.json` ... `gen-count209-s16.json` | larger ones, taken with `MAXBT=8192` (`gen-count201`, `gen-count209` with `SPEC=`), a smaller `MAXLEN` or a smaller `KV_STREAMS` |
| `placement/gen-count187-s16.json`, `gen-count189-s16.json` | `gb300`'s placements with `KV_BITS=16` and `SPEC=`: 9,968 experts in GPU memory (187 GiB as bytes, 183.4 GiB with 6-bit scale codes) and 10,096 (with `MAXBT=8192`) |
| `placement/gen-count220-s16.json` | `KV_LEND=1`: how many experts each layer of `gb300` may hold in GPU memory when the KV cache lends its spare memory (11,728 in all, the same order of experts as the placements) |
| `placement/gen-count194-s16.json`, `gen-count188-s16.json`, `gen-count184-s16.json`, `gen-count180-s16.json`, `gen-count176-s16.json` | the next smaller ones |
| `placement/gen-count177-s16.json`, `gen-count182-s16.json` | `gb300` with drafting and `KV_BITS=16`: 9,440 experts, which leave room for the draft model (9,680 with `MAXBT=8192`) |
| `placement/gen-count169-s16.json`, `gen-count167-s64.json`, `gen-count159-s64.json`, `gen-count154-s64.json`, `gen-count150-s16.json`, `gen-count138-s16.json` | smaller ones, taken when the GPU has less free memory or `KV_STREAMS` asks for a larger KV cache |
| `placement/band4-all-92-count193-dspark.json`, `band4-all-92-count176-dspark.json` ... `count198` | `rtx`'s placement with the 8-bit KV cache (10,656 experts in GPU memory and the 92 GB band on the RTX) and its neighbours |
| `placement/band4-all-92-count172-dspark.json`, `band4-all-92-count180-dspark.json`, `band4-all-92-count174-dspark.json`, `band4-all-92-count168-dspark.json`, `band4-all-92-count164-dspark.json`, `band4-*-86*.json` | `rtx`'s placements with `KV_BITS=16`: 9,152 experts in GPU memory (9,856 with `MAXBT=8192`) and the 92 GB band on the RTX, and the next ones |
| `placement/band4-all-92-count134-dspark.json`, `band4-all-92-count122-dspark.json` | smaller ones for `rtx` (a larger KV cache) |
| `placement/fast-dspark-count129.json`, `fast-dspark-count137.json`, `fast-dspark-count124.json` | `long-rtx-fast`'s placements with `KV_BITS=16` (129 GiB of experts in GPU memory as bytes; 137 GiB with `MAXBT=8192`); the RTX band is `rtx-fast`'s |
| `placement/counts-gen.json` | routing counts of 267K generated tokens (a general corpus) |
| `bench/qa.py`, `api_check.py`, `tools_check.py`, `order_check.py`, `burst_check.py`, `short_mixed_check.py`, `gsm8k_acc.py`, `needle.py`, `longcheck.py`, `logprob_check.py` | correctness checks |
| `bench/mixed_bench.py`, `quick.sh`, `lil_full.sh`, `route_corpus.py` | benchmarks and the routing-count corpus driver |
| `bench/greedy_compare.py` | greedy decode of fixed prompts with logprobs, to compare two builds token for token |
| `bench/accept_kinds.py` | how many drafts are accepted on code, chat, Chinese, math and prose (prompts `mixed_bench.py` does not use), from the server's speculative-decoding counters |
| `tools/trace_summary.py` | kernel time per device and stream from a vLLM torch-profiler trace |

`bench/*` scripts that read text take a corpus JSON (`INK2_CORPUS`: `{"wikitext_test": [...], "no_robots_test":
[...], "gsm8k_test": [{"q", "a"}], "zhwiki": [{"text"}]}` built from WikiText-2, HuggingFaceH4/no_robots, GSM8K and
Chinese Wikipedia) and a directory of Python source files (`INK2_CODE_DIR`).

</details>

## License

MIT (this code). Inkling 2 Small is released by Thinking Machines under Apache 2.0; `rtx-fast`'s weights are
derived from it and carry the same license. `mega/` contains code adapted from DeepGEMM (MIT,
`mega/LICENSE.DeepGEMM`).
