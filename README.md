# ink2: Inkling 2 Small on a DGX Station GB300

> **Early release, likely buggy.** This is the tenth public version. It has been tested (see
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
copied into GPU memory ahead of time (about 19,900-27,400 tokens per second), and the set of experts kept in GPU
memory follows the text being written. There are four profiles (`PROFILE=...`):

- **`rtx-fast`** (the default): the fastest weights, about 260 / 925 / 1,340 tokens per second for 1 / 8 / 16
  requests. The next most used experts run on the RTX as 3-bit copies, and the
  experts of layers 40-47 are recalibrated to 4 bits so more of them fit in GPU memory. Its next-token probabilities
  are slightly further from the model's 8-bit release than the official weights' (KL divergence 0.0221 against
  0.0188, see [Output quality](#output-quality)). It needs both GPUs and 140 GB of extra weights from Hugging Face.
  Its KV cache holds 1.5M tokens of context in total.
- **`long-rtx-fast`**: the same weights with room for 2M tokens of context in total (for example 16 requests of 128K
  tokens each). Fewer experts then stay in GPU memory, and it is slower: 1-8% in the benchmark, 16-36% on unrelated
  conversations (see [A larger KV cache](#a-larger-kv-cache)). Take it only if the requests that run together need
  more than 1.5M tokens.
- **`rtx`**: the official NVFP4 weights, unchanged, on both GPUs: the next most used experts also run on the RTX, and
  the model drafts tokens. About 205-230 / 790 / 1,120 tokens per second, with
  next-token probabilities as close to the 8-bit release as on the GB300 alone.
- **`gb300`**: the official NVFP4 weights, unchanged, on the GB300 alone. About 138 tokens per second for one
  request, 560 in total for 8 and 740 for 16. It needs nothing but the model itself. With `SPEC=on` it also drafts
  tokens: about 180 tokens per second for one request, 8 and 16 requests 8-16% slower, prompts 3% slower.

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
    PROFILE=long-rtx-fast ./ink2.sh up   # the same weights, a KV cache of 2.16M tokens, slower
    PROFILE=rtx ./ink2.sh up         # the official weights on both GPUs
    PROFILE=gb300 ./ink2.sh up       # the official weights on the GB300 alone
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
standard/1), generated tokens per second (8 and 16 requests: all requests together):

| context | profile | 1 request | 8 requests | 16 requests |
|---|---|---:|---:|---:|
| empty | `rtx-fast` | 259.8 | 925.9 | 1,339.0 |
| | `rtx` | 203.5 | 791.5 | 1,118.3 |
| | `gb300` | 137.6 | 560.6 | 742.2 |
| | `gb300` with `SPEC=on` | 180.3 | 478.1 | 671.4 |
| 64K tokens | `rtx-fast` | 246.4 | 790.1 | 1,130.2 |
| | `rtx` | 212.1 | 673.6 | 966.2 |
| | `gb300` | 144.4 | 506.9 | 691.3 |
| | `gb300` with `SPEC=on` | 183.8 | 458.0 | 608.5 |
| 128K tokens | `rtx-fast` | 227.1 | 686.2 | (skipped, see below) |
| | `rtx` | 199.6 | 605.8 | (skipped) |
| | `gb300` | 136.6 | 464.6 | (skipped) |
| | `gb300` with `SPEC=on` | 181.6 | 428.6 | (skipped) |

`long-rtx-fast`'s numbers are in [A larger KV cache](#a-larger-kv-cache).

Prompt reading, tokens per second for a 32K- and a 128K-token prompt (first token after): `rtx-fast` 27,363 and 23,067
(1.2 s, 5.6 s); `rtx` 22,425 and 19,885 (1.4 s, 6.5 s); `gb300` 23,286 and 20,485 (1.4 s, 6.3 s), with `SPEC=on`
22,413 and 19,805 (1.4 s, 6.5 s).

Unrelated conversations (`bench/mixed_bench.py`: 52 different prompts of wiki summaries, chat, maths, Chinese and
code, 1,024 tokens each, temperature 1), generated tokens per second:

| profile | 1 conversation | 8 conversations | 16 conversations |
|---|---:|---:|---:|
| `rtx-fast` | 309.3 | 874.6 | 1,205.0 |
| `rtx` | 233.2 | 636.1 | 848.6 |
| `gb300` | 140.4 | 355.3 | 431.3 |
| `gb300` with `SPEC=on` | 176.1 | 317.8 | 363.1 |

<details><summary>How it was measured</summary>

lil-bench ran inside the server container with `python3 -m lil_bench --no-upload --no-p2pmark --url
http://127.0.0.1:8111` (`bench/lil_full.sh`), all on 2026-12-02 with the default settings of this release
(maximum context 1M, prompts in 16,384-token chunks; `SPEC=on` only where a row says so). The 16-request cell at 128K is skipped by the benchmark itself:
it needs 2.13M tokens of KV cache and the server has 1,522,011 (`rtx-fast`), 1,144,798 (`rtx`), 1,135,339 (`gb300`)
or 1,132,516 (`gb300` with `SPEC=on`).
The mixed numbers are from one boot per profile, 90 s per cell after 20 s of warm-up. Boots differ by 2-4%, and one
request with drafting by more: two quick runs on a fresh `rtx` boot read 230.3 and 231.7 at one request where the full
run above read 203.5. lil-bench reports the GB300 at its power limit while it reads the 128K prompt (all three) and,
in `rtx-fast`, at 8 and 16 requests.

</details>

## A larger KV cache

The KV cache is the memory a conversation's context takes. `rtx-fast`, `rtx` and `gb300` keep room for a little over
one request at the full 1M tokens (1.07-1.31 such requests) and give the rest of the GB300's memory to the experts,
because every expert that is not in GPU memory has to be read from Grace memory when a token needs it. Sixteen
requests of 128K tokens each need 2.13M tokens, which those profiles do not have.

`long-rtx-fast` is `rtx-fast` with a KV cache of 2.19M tokens. It keeps 1,664 fewer experts in GPU memory (7,712
instead of 9,376); they move to Grace memory, the RTX's experts stay where they are, and the weights are the same.

Generated tokens per second in the full benchmark (the cells of [Speed](#speed)), one run per profile:

| context | profile | 1 request | 8 requests | 16 requests |
|---|---|---:|---:|---:|
| empty | `rtx-fast` | 259.8 | 925.9 | 1,339.0 |
| | `long-rtx-fast` | 257.7 | 872.8 | 1,236.3 |
| 64K tokens | `rtx-fast` | 246.4 | 790.1 | 1,130.2 |
| | `long-rtx-fast` | 234.8 | 751.0 | 1,034.0 |
| 128K tokens | `rtx-fast` | 227.1 | 686.2 | (does not fit) |
| | `long-rtx-fast` | 225.8 | 653.1 | 899.5 |

Unrelated conversations (`bench/mixed_bench.py`, as above):

| profile | 1 conversation | 8 conversations | 16 conversations |
|---|---:|---:|---:|
| `rtx-fast` | 309.3 | 874.6 | 1,205.0 |
| `long-rtx-fast` | 261.3 | 603.7 | 775.5 |

Prompt reading, a 32K- and a 128K-token prompt: `rtx-fast` 27,363 and 23,067 tokens per second, `long-rtx-fast`
24,205 and 20,975.

Unrelated conversations lose the most because each uses other experts, and more of them now have to be read from
Grace memory. What the larger cache buys is the 16-request cell at 128K, which `rtx-fast` cannot run.

For `rtx` and `gb300` a larger cache is an advanced setting: `KV_STREAMS=2.06` (or any other number of full-length
requests) makes the start-up rule pick a smaller set of experts from `placement/` that leaves that much KV cache;
`MAXBT=8192` leaves more memory for both at slower prompt reading. `ink2.sh` prints the cache's size at the start and
says so if it is below what was asked.

`KV_BITS=8` (8-bit keys and values, see [How it works](#how-it-works)) halves the memory a token takes, so a large
cache costs far fewer experts: `long-rtx-fast` with `KV_BITS=8` keeps 9,824 experts in GPU memory, more than
`rtx-fast` with 16 bits, and 2.38M tokens of KV cache. In lil-bench's cells (30 s each, run the same day) it is as
fast as `rtx-fast` with 16 bits (285 / 932 / 1,329 tokens per second for 1 / 8 / 16 requests against 269 / 940 /
1,348) and runs the cell `rtx-fast` cannot, 16 requests at 128K tokens: 954 tokens per second.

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
- **Drafting (`rtx-fast` and `rtx`).** The checkpoint ships a small draft model (DSpark) that proposes the next
  tokens; the full model checks them all in one step. Here it proposes 3 tokens for one request, 1 for 2-16 requests
  and none from 17, and the draft model only scores the positions a step can check. The RTX computes the extra rows
  of a checking step at almost no extra cost, so drafting pays:
  about +60% for one request and +17% for eight in `rtx-fast`. `gb300` does not draft by default: the draft model,
  its CUDA graphs and the larger KV cache it needs take about 11 GiB of GPU memory, room for about 670 experts, and
  every request pays for that. `SPEC=on` turns it on there for 1-4 requests (2 drafts) and the start-up rule picks a
  smaller expert set by itself: it pays for one request, breaks even at four and costs at 8-16.
- **Checking only the drafts that are likely to count (`rtx-fast`, one request, optional).** Every checked draft
  costs a row of the step, but its row only yields a token if all the drafts before it were accepted. The draft
  model knows how sure it is, so with `INK2_DRAFT_CUT=1` it proposes up to 5 tokens for one request and the step
  checks only the first few whose chance of being reached is high enough; the others get no row. The decision never
  looks at the token it is about, only at how sure the draft model was, so the text keeps the full model's own
  probabilities. It is a trade: ordinary conversations get about 4% faster, text the draft model finds hard gets
  1-4% slower (the benchmark's essay prompt), so it is off by default.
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
  real slot; here every other token's state goes to one shared scratch page. The outputs are unchanged bit for bit
  (prompt log-probabilities and greedy texts identical), the KV cache holds 35% more tokens in the same memory at the
  same chunk size, and a request at the full
  1M-token context no longer needs more room than the GPU has when prompts are read in larger chunks.
- **The memory goes where it pays.** The KV cache keeps room for one request at the full 1M tokens plus 6%
  (`KV_STREAMS`); vLLM may use 0.98 of the GPU's memory (measured to leave
  at least 2 GiB free under load), and everything else holds experts. At the start `ink2.sh` picks the largest of the
  profile's placements that still leaves the KV cache its room, from the GPU's free memory, and `KV_STRICT=1` refuses
  to start below it. Placements grow in steps of 16 experts per layer: `gb300` keeps 9,680 experts in GPU memory,
  `rtx` 8,960 plus a 92 GB band on the RTX.
- **8-bit keys and values (`KV_BITS=8`, optional).** For every token, each layer keeps a key and a value of 128 numbers
  per attention head in the KV cache, as 16-bit numbers. With `KV_BITS=8` they are stored as 8-bit whole numbers with
  one power-of-two scale for every 32 of them (the 8-bit integer format of the MX specification, with the scale chosen
  so that no number is clipped): 8.25 bits per number instead of 16, so a token's keys and values take 52% of the
  memory. A power-of-two scale keeps every stored number an exact 16-bit number, so the kernels widen them back without
  rounding. Decode steps, the draft model's included, read the cache through their own attention kernel: it widens the
  8-bit numbers in the GPU's on-chip memory and from there computes exactly what the 16-bit kernel computes on those
  values. Prompt chunks first widen the pages they read into a 16-bit buffer (one layer of a full-length request: 4 GiB
  at 1M tokens) and run the usual prompt kernel on it. So the outputs are those of a 16-bit cache that holds the rounded
  numbers, bit for bit (prompt log-probabilities, greedy texts, greedy continuations of prompts up to 159K tokens and
  the KL test's logits). The placement rule counts the smaller cache, and the memory it frees goes to experts: `gb300`
  keeps 10,464 experts in GPU memory instead of 9,680, `rtx` 9,968 instead of 8,960 and `rtx-fast` 11,296 instead of
  9,376. In lil-bench's cells (30 s each, run the same day) `gb300` then generates 163 / 627 / 863 tokens per second for
  1 / 8 / 16 requests instead of 162 / 586 / 748, and 150 / 500 at 128K tokens of context instead of 143 / 456, with
  room for 1.22M tokens instead of 1.14M; `rtx` and `rtx-fast` gain less (about the same at an empty context, up to 6%
  at 128K tokens, 17% for `rtx` on unrelated conversations with 16 requests), and all three read prompts 2-9% faster. A
  larger `KV_STREAMS` gives the memory to context instead: with `gb300`'s 16-bit expert set
  (`INK2_PLACEMENT=placement/gen-count182-s16.json`) the cache holds 1.97M tokens instead of 1.14M. What it costs: the
  KL divergence of the next-token distributions from the 8-bit release stays within 0.0014 of the 16-bit cache's (see
  [Output quality](#output-quality)); the needle check finds all 7 needles in `gb300` (prompts of 129K, 513K and 996K
  tokens), as with 16 bits. `KV_BITS=16`, the default, keeps the keys and values as the model computes them; the
  bit-for-bit checks elsewhere in this README were run with it.
- **Prompt reading.** Reading a prompt streams most of the model's experts from Grace memory once per chunk of 16,384
  tokens, so the link to Grace memory sets the speed. While a layer's attention runs, the GPU's copy engines bring the
  next layer's most used Grace-resident experts into a 3 GB buffer in GPU memory, and the prompt's expert step
  computes those from there and only the rest in place, so the link no longer sits idle during attention. The outputs
  are the same bit for bit with the buffer on or off; it comes out of the experts kept in GPU memory, not out of the
  KV cache. `MAXBT=8192` halves the chunks and gives the memory to experts instead (faster generation at 8-16
  requests, slower prompts).
- **Short convolution and residual mix in one kernel (`rtx-fast`).** The image has a fused kernel for the short
  convolution and the following attention-residual mix, used only when the model is split over several GPUs.
  `rtx-fast` uses it on one GPU too: two kernels per layer instead of four, 4-6% more decode steps per second. It adds
  in another order than the separate kernels and its result for a token depends a little on the rest of the batch, so
  `gb300` and `rtx` keep the separate kernels (its answers then stay independent of what else runs).

## Output quality

The reference is the model's 8-bit release
([thinkingmachines/Inkling-2-Small-MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8)). Mean KL
divergence of the next-token distribution from it, and how often both pick the same most likely token, over 36,848
positions in 18 windows of wiki text, code, chat, maths and Chinese (full vocabulary):

| | KL divergence | same top token |
|---|---:|---:|
| `gb300` (the official NVFP4 weights) | 0.0188 | 96.02% |
| `long-rtx-fast` and `rtx-fast` | 0.0221 | 95.80% |
| the RTX's 3-bit copies, official weights everywhere else | 0.0183 | 96.11% |

The 3-bit copies on the RTX compute with 16-bit activations, so they lose less than the official 4-bit weights with
4-bit activations; recalibrating layers 40-47 to 4 bits costs about 0.003, and `rtx-fast`'s 8-bit attention
projection and fused short convolution + mix about 0.001 together (within the measurement's noise). DSpark changes
none of this: speculative sampling keeps the model's own distribution. With the prompts read as served (whole
windows) this release gives 0.0181 for `gb300` and 0.0216 for `rtx-fast` (same top token 96.15% and 95.79%).

`rtx`'s band of official experts is checked the same way, with the prompts read in steps of 32 tokens so
that every step goes through the band (smaller steps than above, hence the slightly different baseline):

| 32-token steps | KL divergence | same top token |
|---|---:|---:|
| `gb300` | 0.0177 | 96.29% |
| `rtx` | 0.0177 | 96.23% |
| the same with `BAND4_RULE=nv` (4-bit layers only on the RTX) | 0.0177 | 96.26% |

The chunk size changes the order of a few sums: an 8,512-token
prompt read in one chunk instead of two moves a token's log-probability by 0.002 on average, with the same most likely
token at 8,502 of 8,511 positions.

With `KV_BITS=8` (8-bit keys and values, see [How it works](#how-it-works)), whole windows give 0.0177 for `gb300`
and 0.0216 for `rtx-fast` (same top token 96.20% and 95.91%), as close as with 16 bits; in 32-token steps the 8-bit
cache adds about 0.001: 0.0190 for `gb300` and `rtx` (16 bits: 0.0177) and 0.0218 for `rtx-fast` (16 bits: 0.0210;
same top token 96.03%, 95.99% and 95.75%). Measured against the 16-bit server itself, it moves the next-token
distributions about as much as reading the prompts in other chunks does: KL 0.015 between the 16-bit and the 8-bit
`gb300` server, 0.014 between the 16-bit `gb300` server reading in whole windows and in 32-token steps.

Checks run on this release (each profile; `gb300` / `rtx` / `rtx-fast`):

- QA 6/6 / 6/6 / 6/6, and everyday prompts read by eye: an essay, an explanation, code,
  Chinese, a multi-turn chat, a list, a summary, maths (`bench/sample_outputs.py`);
- OpenAI API options (sampling settings, stop strings, logprobs, n, JSON schema, penalties): 24/25 / 20/25 / 20/25.
  With drafting on (`rtx`, `rtx-fast`) the five that fail set `min_p` or `logit_bias`, which vLLM refuses while
  speculative decoding is on; in `gb300` one sampled answer of the 48-request mixed batch missed its count;
- tool calls 2/2, with thinking on and off, in all three;
- the tighter packing (6-bit scale codes, the embedding in Grace memory, the allocator) against the same tree
  without it: prompt log-probabilities (8,511 and 15,684 positions), greedy texts (12 prompts) and greedy
  continuations of 22K-, 53K- and 159K-token prompts identical in `gb300`, `rtx` and `long-rtx-fast`;
- the tie rule: greedy continuations of a 159K- and a 534K-token prompt identical with the expert set fixed and with
  two random swaps per layer before every step (without the rule only 13 of 48 tokens matched after the 159K one);
- `rtx-fast` started from two different state directories: greedy texts (12 prompts), prompt log-probabilities
  (8,511 positions) and the answer to a 513K-token needle identical, token for token;
- answers independent of request order: one stream 96/96 / 96/96 / 88/96, four streams 188/192 / 187/192 / 171/192
  (see [Limitations](#limitations));
- short prompts answered beside 8 decoding requests (`bench/short_mixed_check.py`): 23/24 / 24/24 / 24/24 (in `gb300`
  one answer began explaining instead of giving the number; the request-order check's near-ties, below);
- 16 prompts of 30K tokens at once: 16 / 15 / 16 answered correctly (in `rtx` one request spent its 600-token budget
  thinking and gave no answer);
- GSM8K at temperature 1 with 8 requests at once: 193 / 195 / 194 of 200;
- a needle at three depths of 129K- and 513K-token prompts and in the middle of a 996K-token one
  (`bench/needle.py --seed 7 --max-tokens 256`): 7 / 6 / 6 of 7 found. In `rtx` and `rtx-fast` one 513K-token needle
  each was answered with a refusal ("I can't provide the passphrase…"); see [Limitations](#limitations).

`gb300` with `SPEC=on` passed the same checks: QA 6/6, API options 20/25 (the same five as `rtx`), tool calls 2/2,
request order 96/96 and 186/192, short prompts 23/24, 30K-token prompts 15/16 (one spent its budget thinking, as in
`rtx`), GSM8K 195/200, needles 6/7 (a refusal at 513K, as in `rtx`).

Moving experts between GPU memory, the RTX band and Grace memory is exact: prompt log-probabilities and greedy texts
are identical with the expert set fixed, following the text, or swapped at random before every step (102,133 swaps,
2,065 of them with the RTX). The faster prompt-attention kernel gives slightly different numbers than the fallback
(mean |Δ log-prob| 0.11 per token on an 8K-token text, the same as between any two attention kernels here), with the
same mean log-likelihood.

## Limitations

- **Early release.** Expect rough edges; issues are welcome.
- In `rtx-fast` a request gives the same answer every time it runs alone, but the numbers can change slightly
  with what else runs at the same time: the RTX's kernel divides each expert's work according to the size of the whole
  batch. A greedy answer at a near-tie can then change (the request-order check with four streams: 171/192, the
  `gb300` 188/192). The 3-bit copies also shift a few near-ties for good: one of the check's 24 short
  prompts (a countdown from 30 after a short preamble) always gets an answer the check does not accept.
- A prompt resumed from a cached prefix is read in other chunks than the same prompt read new, which changes a few
  sums. That only shows at a near-tie, but very long prompts have some: asked for the passphrase hidden in a
  513K-token needle, the model's first word is close to a three-way tie between the passphrase, an explanation that
  ends with it, and a refusal, so the same request can be answered either way depending on the build and on what was
  cached (in this release's check `rtx`, `rtx-fast` and `gb300` with `SPEC=on` refused one each, `gb300` without it
  none).
- `rtx`, `rtx-fast` and `long-rtx-fast` (and `gb300` with `SPEC=on`) draft tokens with DSpark (see How it works).
  While it is on, vLLM refuses requests that set `min_p` or `logit_bias`; `SPEC=` turns it off (in `rtx-fast` it then
  keeps about 580 more experts in GPU memory instead).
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
| `PROFILE` | rtx-fast | `rtx-fast`: the RTX's 3-bit band, layers 40-47 at 4 bits and a larger GPU set, from `FAST_DIR`; `long-rtx-fast`: `rtx-fast` with `KV_STREAMS=2.06`; `rtx`: the official weights with the next most used experts also on the RTX PRO 6000 (the checkpoint's own bytes, `rtx4/`) and drafting; `gb300`: the official weights on the GB300 alone. |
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
| `KV_STREAMS` | 1.06 (`long-rtx-fast`: 2.06) | how many requests of `MAXLEN` tokens the KV cache should hold: `up` prints what it holds and says so if that is less (`KV_STRICT=1`: it then stops the server). Below one request vLLM does not start at all |
| `KV_BITS` | 16 | `8`: the keys and values in the KV cache as 8-bit numbers with a power-of-two scale per 32 numbers (`ink2/kv8.py`): 52% of the memory per token, which the placement rule gives to experts (a larger `KV_STREAMS` gives it to context); `16`: the model's own 16-bit numbers |
| `INK2_KV8_PROMPT_TOKENS` | `MAXLEN` | with `KV_BITS=8`: how many tokens the 16-bit buffer for prompt chunks holds (one layer, 4,096 bytes per token). Smaller saves that memory; a longer context is then read in pieces whose sums run in another order |
| `INK2_KV8_UNPACK` | 1 | with `KV_BITS=8`: `1` the decode kernel widens two 8-bit numbers per instruction (the GPU's packed conversion; where the image's assembler is too old for it, the kernel is assembled with Triton's own); `0` one multiply-add per number instead, slower, the same values |
| `GPU_MEM_UTIL` | 0.98 (`gb300` at `MAXBT` above 8192 with `ALLOC_CONF=`: 0.975) | share of GPU memory vLLM may use (it keeps its own margin for peaks on top of what it measures at the start) |
| `SPEC` | `rtx-fast` and `rtx`: DSpark (3 / 1 / 0 drafts for 1 / 2-16 / 17+ requests; `rtx-fast` with `INK2_DRAFT_CUT=1`: up to 5 / 1 / 0); `gb300`: off | vLLM `--speculative-config` JSON; empty turns drafting off; `on` is the profile's own drafting (`gb300`: 2 drafts for 1-4 requests, none above, and a smaller expert set that leaves room for the draft model) |
| `EXTRA_ARGS` | | more `vllm serve` arguments |
| `INK2_PLACEMENT` | the largest of the profile's files that leaves the KV cache `KV_STREAMS` requests of `MAXLEN` tokens, by the GPU's free memory at the start. On an idle DGX Station GB300: `gb300` `placement/gen-count182-s16.json` (with drafting `gen-count169-s16.json`), `rtx` `placement/band4-all-92-count168-dspark.json` (with `MAXBT=8192` the 189 and 172 GiB files), `rtx-fast` `placement-dspark.json` in `FAST_DIR`, `long-rtx-fast` `placement/fast-dspark-count129.json`; with `KV_BITS=8` larger ones (see the placement files below) | which experts stay in GPU memory and on the RTX (JSON: per layer the experts most used first, how many stay in GPU memory and how many go to the RTX). The files differ only in where an expert's bytes lie. Setting it skips the rule |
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
| `INK2_STAGE_GB` | 3.0 (1.5 per 8,192 tokens of `MAXBT`; at `MAXBT=8192` and below 1.5, `rtx-fast`: 1.0) | the prompt staging buffer in GB (0: off) |
| `INK2_STAGE_MIN` | 2048 | prompt chunks of at least this many tokens use the staging buffer |
| `INK2_PDL` | 1 | small kernels let the next kernel start early (0: off; the outputs are the same either way) |
| `INK2_QKVR_FP8` | `rtx-fast`: 1, others: 0 | the attention's input projection in 8 bits (FP8), converted at load |
| `INK2_QKVR_TACTIC` | default | which cuBLAS algorithm the 8-bit projection runs. `default`: cuBLAS's own choice for each call size, the same at every start. `tuned`: FlashInfer times the algorithms at the first start and keeps the winners in the state directory; no faster in the benchmark here, and two state directories can then compute slightly different numbers (the algorithms add in different orders) |
| `INK2_CONVSTATE` | 1 | short-convolution state pages only where they are read again (0: vLLM's page per token) |
| `INK2_CONVMIX` | `rtx-fast`: 1, others: 0 | 1: the image's fused short convolution + residual mix (two kernels per layer instead of four) |
| `INK2_DRAFT_FP8` | 0 | 1: the drafter's dense layers in 8 bits (1.5 GB more KV cache, slightly fewer drafts accepted) |
| `INK2_DRAFT_CUT` | 0 | 1 (`rtx-fast`): at one request the server drafts up to `INK2_DRAFT_CUT_DRAFTS` (5) tokens and a step checks only the drafts whose rows are likely to yield a token (`INK2_DRAFT_CUT_TAU`, 0.16: the smallest chance worth a row). Ordinary conversations about +4%, the benchmark's essay prompt -1 to -4%; with 4 drafts about even on both |
| `INK2_DRAFT_TRIM` | 1 | the draft model samples only the positions a step can check (0: all 7; the outputs are the same either way) |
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
| `ink2/graceband.py`, `cpuband/` | experimental: the least used experts on the Grace cores |
| `ink2/debug.py` | `INK2_DEBUG` checks |
| `rtx/moe3i.py`, `rtx/moe3i.cu` | the RTX's 3-bit trellis expert kernel (built at the first start) |
| `inc/` | links to CUDA headers inside the image that its default include path lacks (for the kernel builds) |
| `tools/mkplace.py`, `mkplace4.py`, `mkplace_small.py`, `plsize.py` | a placement from routing counts and a GPU memory budget; the RTX band of `rtx`; a smaller GPU set around a band that stays (`long-rtx-fast`); what a placement takes in GPU memory |
| `ink2/kv8.py`, `ink2/kv8attn.py`, `ink2/kv8prompt.py` | `KV_BITS=8`: the 8-bit cache's layout and its store; the decode and draft attention kernel that widens it; the prompt chunks' 16-bit buffer |
| `tools/test_kv8_store.py`, `test_kv8_decode.py`, `test_kv8_prompt.py`, `test_kv8_cvt.py` | `KV_BITS=8`'s tests: the store against a reference, the decode and prompt paths against the image's kernels on the widened numbers (bit for bit), the decode kernel's widening for every 8-bit number and scale |
| `tools/mkplace_large.py` | a larger GPU set around a band that stays (`rtx-fast` with `KV_BITS=8`) |
| `placement/gen-count182-s16.json`, `gen-count189-s16.json` | `gb300`'s placements: 9,680 experts in GPU memory (the default with 16,384-token prompt chunks; 182 GiB as bytes, 178.5 GiB with 6-bit scale codes) and 10,096 (with `MAXBT=8192`) |
| `placement/gen-count180-s16.json`, `gen-count176-s16.json`, `gen-count184-s16.json` | the next smaller ones |
| `placement/gen-count169-s16.json` | `gb300` with drafting (`SPEC=on`): 9,008 experts, which leave room for the draft model |
| `placement/gen-count187-s16.json`, `gen-count194-s16.json` ... `gen-count206-s16.json`, `band4-all-92-count176-dspark.json` ... `count188`, `fast-dspark-count160.json` ... `count188` | larger sets for `KV_BITS=8`. On an idle station the rule takes `gen-count196-s16.json` for `gb300` (10,464 experts), `gen-count187-s16.json` with drafting (9,968), `band4-all-92-count182-dspark.json` for `rtx` (9,968 and the 92 GB band), `fast-dspark-count184.json` for `rtx-fast` (11,296; the band stays `rtx-fast`'s) and `fast-dspark-count160.json` for `long-rtx-fast` (9,824) |
| `placement/gen-count167-s64.json`, `gen-count159-s64.json`, `gen-count154-s64.json`, `gen-count150-s16.json`, `gen-count138-s16.json` | smaller ones, taken when the GPU has less free memory or `KV_STREAMS` asks for a larger KV cache |
| `placement/band4-all-92-count168-dspark.json`, `band4-all-92-count172-dspark.json`, `band4-all-92-count164-dspark.json`, `band4-*-86*.json` | the same for `rtx`: experts in GPU memory (168 GiB as bytes; 172 with `MAXBT=8192`) and on the RTX (92 GB) |
| `placement/band4-all-92-count134-dspark.json`, `band4-all-92-count122-dspark.json` | smaller ones for `rtx` (a larger KV cache) |
| `placement/fast-dspark-count129.json`, `fast-dspark-count137.json`, `fast-dspark-count124.json` | `long-rtx-fast`'s placements (129 GiB of experts in GPU memory as bytes; 137 GiB with `MAXBT=8192`); the RTX band is `rtx-fast`'s |
| `placement/counts-gen.json` | routing counts of 267K generated tokens (a general corpus) |
| `bench/qa.py`, `api_check.py`, `tools_check.py`, `order_check.py`, `burst_check.py`, `short_mixed_check.py`, `gsm8k_acc.py`, `needle.py`, `longcheck.py`, `logprob_check.py` | correctness checks |
| `bench/mixed_bench.py`, `quick.sh`, `lil_full.sh`, `route_corpus.py` | benchmarks and the routing-count corpus driver |
| `bench/greedy_compare.py` | greedy decode of fixed prompts with logprobs, to compare two builds token for token |
| `tools/trace_summary.py` | kernel time per device and stream from a vLLM torch-profiler trace |

`bench/*` scripts that read text take a corpus JSON (`INK2_CORPUS`: `{"wikitext_test": [...], "no_robots_test":
[...], "gsm8k_test": [{"q", "a"}], "zhwiki": [{"text"}]}` built from WikiText-2, HuggingFaceH4/no_robots, GSM8K and
Chinese Wikipedia) and a directory of Python source files (`INK2_CODE_DIR`).

</details>

## License

MIT (this code). Inkling 2 Small is released by Thinking Machines under Apache 2.0; `rtx-fast`'s weights are
derived from it and carry the same license. `mega/` contains code adapted from DeepGEMM (MIT,
`mega/LICENSE.DeepGEMM`).
