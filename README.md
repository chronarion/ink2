# ink2: Inkling 2 Small on a DGX Station GB300

> **Early release, likely buggy.** This is the fourth public version. It has been tested (see
> [Output quality](#output-quality)), but not under real traffic for long, and it runs a few patches on top of a
> vLLM preview image. Please report problems as issues.

A server for Thinking Machines' [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) that speaks
the OpenAI API and runs on one DGX Station GB300. It uses vLLM's own Inkling 2 code. The model is about 390 GB as
published and the GB300 has 252 GB of memory, so the experts the model uses most stay in GPU memory and the rest are
spread over the rest of the machine. There are two ways to run it:

- **standard**: the official NVFP4 weights, unchanged. On the GB300 alone it generates about 125 tokens per
  second for one request, 370 in total for 8 and 495 for 16. With the station's second GPU, the RTX PRO 6000
  (`BAND4=1`), the next most used experts also run there, as the checkpoint's own bytes, and the model drafts tokens:
  about 170 / 585 / 800 tokens per second, with next-token probabilities as close to the model's 8-bit release as on
  the GB300 alone (see [Output quality](#output-quality)).
- **fast**: the next most used experts run on the RTX PRO 6000 as 3-bit copies, and the experts of layers 40-47 are
  recalibrated to 4 bits so more of them fit in GPU memory: about 215 / 790 / 1,185 tokens per second. Its
  next-token probabilities stay close to the 8-bit release of the model. It needs both GPUs and 140 GB of extra
  weights from Hugging Face.

In both, the least used experts stay in the Grace CPU's memory, where the GPU reads them in place, and prompts are read
at about 10,000-13,000 tokens per second. While serving, the set of experts kept in GPU memory follows the text being
written.

## Requirements

- A DGX Station GB300 with Docker and the NVIDIA Container Toolkit (CDI). `ink2.sh` picks the GPUs by their CDI UUIDs:
  set `GB` (and, for the fast profile or `BAND4=1`, `RTX`) to yours (`docker info | grep -A6 'Discovered Devices'`
  lists them).
- The image `vllm/vllm-openai:inkling-2-small-arm64`.
- The model `thinkingmachines/Inkling-2-Small` (the NVFP4 repository, 393.5 GB) in the Hugging Face cache under
  `/data/hf`, or any directory given as `MODEL`.
- About 220 GB of free CPU memory: the experts that do not fit in GPU memory are pinned there.
- For the fast profile: the `fast` folder of
  [chronarion/Inkling-2-Small-ink2](https://huggingface.co/chronarion/Inkling-2-Small-ink2) (140 GB):
  `HF_HOME=/data/hf hf download chronarion/Inkling-2-Small-ink2 --include "fast/*"`.

## Run

    ./ink2.sh up                  # the standard profile on the GB300; port 8111
    BAND4=1 ./ink2.sh up          # the standard profile with the RTX PRO 6000 as well
    PROFILE=fast ./ink2.sh up     # the fast profile; the first start compiles kernels and takes ~10 minutes, later ~7
    curl http://127.0.0.1:8111/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "inkling2", "messages": [{"role": "user", "content": "Hello"}]}'
    ./ink2.sh down

The fast profile finds the downloaded folder in the Hugging Face cache under `/data/hf`; elsewhere, set `FAST_DIR`.
The server answers to the names `inkling2`, `inkling-2-small` and `Inkling-2-Small`. Thinking and tool calls use
vLLM's Inkling parsers. `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` (or a number from 0
to 0.99); without it the model's default applies. Contexts up to 1M tokens are accepted.

## Speed

Local Inference Lab's [standard benchmark](https://github.com/local-inference-lab/llm-inference-bench) (`lil-bench`,
standard/1), generated tokens per second (8 and 16 requests: all requests together):

| context | profile | 1 request | 8 requests | 16 requests |
|---|---|---:|---:|---:|
| empty | fast | 215.4 | 790.8 | 1,185.0 |
| | standard with the RTX band (`BAND4=1`) | 168.5 | 585.8 | 799.6 |
| | standard (GB300 only) | 124.9 | 371.9 | 493.8 |
| 64K tokens | fast | 203.2 | 697.1 | 961.1 |
| | standard with the RTX band | 158.8 | 541.1 | 728.7 |
| | standard (GB300 only) | 123.6 | 385.1 | 491.2 |
| 128K tokens | fast | 186.0 | 596.2 | (skipped, see below) |
| | standard with the RTX band | 159.5 | 482.7 | (skipped) |
| | standard (GB300 only) | 121.7 | 364.6 | (skipped) |

Prompt reading, tokens per second for a 32K- and a 128K-token prompt (first token after): fast 12,934 and 12,321
(2.5 s, 10.4 s); standard with the RTX band 10,319 and 10,082 (3.1 s, 12.8 s); standard 10,904 and 10,613
(3.0 s, 12.1 s).

Unrelated conversations (`bench/mixed_bench.py`: 52 different prompts of wiki summaries, chat, maths, Chinese and
code, 1,024 tokens each, temperature 1), generated tokens per second:

| profile | 1 conversation | 8 conversations | 16 conversations |
|---|---:|---:|---:|
| fast | 250.5 | 733.6 | 1,067.1 |
| standard with the RTX band (`BAND4=1`) | 184.1 | 428.9 | 534.5 |
| standard (GB300 only) | 119.9 | 249.5 | 285.1 |

<details><summary>How it was measured</summary>

lil-bench ran inside the server container with `python3 -m lil_bench --no-upload --no-p2pmark --url
http://127.0.0.1:8111` (`bench/lil_full.sh`), all three on 2026-11-29 with the default settings of this release
(maximum context 1M, prompts in 8,192-token chunks). The 16-request cell at 128K is skipped by the benchmark itself: it
needs 2.13M tokens of KV cache and the server has 1,377,809 (fast), 1,354,775 (standard with the band) or 1,336,380
(standard). The mixed numbers are from one boot per profile, 90 s per cell after 20 s of warm-up. Boots differ by
2-4%.

</details>

## How it works

- **Three places for expert weights (fast profile).** Each of the 48 MoE layers has 384 experts. The ones the model
  uses most (by routing counts collected on generated text) stay in GPU memory in their 4-bit form (NVFP4). The next
  most used, about 125-140 per layer, run on the RTX PRO 6000 as 3-bit copies. The rest stay in pinned Grace memory
  and the GB300 reads them in place over NVLink-C2C. For every decode step, the rows routed to the RTX's experts go to
  it through pinned host memory; the RTX computes them while the GB300 computes its own experts and the Grace-resident
  ones; one combine adds the three. One kernel routes each token once for all three places (the router, its top 8
  experts, the GPU parts' layouts and the RTX's hand-off), for calls of up to 32 tokens. Prompts (long calls) do not
  use the RTX: they read the Grace-resident copies of those experts instead.
- **The 3-bit copies.** They follow brandonmusic's TR3v4 recipe for 3-bit trellis quantization (the EXL3 format of
  ExLlamaV3, based on QTIP): randomized Hadamard rotations, per-expert channel orderings and scales, error-feedback
  rounding against each expert's own captured inputs, with the down projection calibrated on the quantized gate and
  up outputs. They were made from the model's 8-bit (MXFP8) release, with the earlier layers' 3-bit copies active
  while later layers were captured.
- **The official experts on the RTX too (standard profile, `BAND4=1`).** The standard profile can also put the next
  most used experts of every layer on the RTX PRO 6000, about 4,200 of them (86 GB), as the checkpoint's own bytes:
  the RTX's tensor cores take the 4-bit codes and their block scales as they are, with no conversion. For every decode
  step the routing kernel hands the RTX the token rows already quantized the way the GB300 quantizes them, and the
  RTX's kernel forms the same products and adds them in the same order, so on the 40 layers stored in 4 bits it
  computes what the GB300 would. Layers 40-47 are stored in 8 bits (MXFP8), whose sums the RTX rounds in another
  order: texts can part at a near-tie, but the next-token probabilities are as close to the 8-bit release as without
  the band (`BAND4_RULE=nv` keeps those layers off the RTX: slower, and its greedy texts matched the GB300 alone in
  every check). The experts in GPU memory and the KV cache stay as they are. With the band, drafting pays in the
  standard profile too, so `BAND4=1` turns DSpark on.
- **Layers 40-47 at 4 bits.** The official checkpoint keeps the experts of its last 8 layers in 8 bits (MXFP8), as
  NVIDIA's NVFP4 training recipe does. The fast profile requantizes them to NVFP4 from the 8-bit release with GPTQ,
  calibrated on the model's own activations, choosing each 16-value block's scale with the error of the columns still
  to come in view. That halves their size and frees 18.7 GiB of GPU memory, which holds more experts and, by default,
  the draft model below.
- **Drafting (fast profile and `BAND4=1`).** The checkpoint ships a small draft model (DSpark) that proposes the next
  tokens; the full model checks them all in one step. Here it proposes 3 tokens for one request, 1 for 2-16 requests
  and none from 17. The RTX computes the extra rows of a checking step at almost no extra cost, so drafting pays much
  more than in the first release: about +60% for one request and +17% for eight in the fast profile (in the first
  release +12% for one request and a loss for eight). Without the RTX the standard profile does not draft: there the
  extra rows each read more experts from Grace memory and cost as much as they gain.
- **The expert set follows the text.** While serving, routing counts are kept for every expert (inside the combine
  kernel, at no extra cost). Every 8 steps an expert that the current text uses a lot can replace a little-used one in
  GPU memory, but only if it is likely to pay back the copy, judged with error margins on two time scales and with the
  general-purpose counts as a prior. The most generally useful experts are never replaced, and every swap is scored
  afterwards: swaps that do not pay make further swaps rarer. In the fast profile, the RTX's experts stay where they
  are; swaps happen between GPU memory and Grace memory. With `BAND4=1` an expert can also trade places between GPU
  memory and the RTX: its official bytes are copied to a spare slot on the RTX first, and the swap takes effect between
  two steps, so no step sees a half-moved expert (thousands of random swaps leave every output unchanged).
- **One sum, one rounding.** Each token's 8 expert outputs are added in fp32 in a fixed order and rounded once,
  whichever place holds an expert, so moving experts between GPU and Grace memory never changes the output. The RTX's
  kernel splits each expert's work across many warps and adds their partial sums as 64-bit integers (fixed point),
  whose order does not matter, so the same call gives the same result bit for bit.
- **Faster prompt reading.** vLLM's preview image sends all prompt attention on this GPU through a slower fallback
  kernel; here it uses the faster kernel, which halves the time to read a 128K-token prompt.
- **Small kernels that start cold.** Between two layers about a hundred other kernels run and stream gigabytes of
  weights, so each small kernel starts with its own program out of the GPU's caches, and a long program then runs
  several times slower than in isolation. The routing kernel was rebuilt around this: its three jobs per token (the
  GPU-memory experts, the Grace-resident experts and the RTX's hand-off) run side by side on one shared, shorter
  program, and the state it needs loads while the previous kernel finishes. It now also covers calls of 17-32 tokens
  (16 requests with one draft each), which before took three separate routing launches.
- **Starting the next kernel early.** Every decode kernel here may start before the previous one has finished and
  wait at the point where it needs its result, but only if the previous kernel allows it. Three small kernels of the
  image (two before the attention and MoE inputs, one before the attention's output projection) and the combine now
  allow it, so the next kernel's preparation, such as loading the first part of its weights, overlaps them. The
  outputs are unchanged bit for bit.
- **8-bit attention input projection (fast profile).** The attention's input projection, the largest weight matrix
  of each layer (140 MB in 16 bits), is converted to 8 bits (FP8) when the model loads and computed with cuBLAS. Each
  token reads half the bytes, the 3.3 GB saved go to the KV cache, and the next-token distributions move by about
  0.0002 in KL divergence (within the measurement's noise, see [Output quality](#output-quality)).
- **Short-convolution state only where it is read again.** Inkling 2 runs a short convolution (4 tokens wide) on four
  streams in every layer. vLLM's preview keeps its inputs like attention keys and values, one 32 KB slot per token and
  layer, and reserves room for a whole prompt chunk per request in all 48 layers. But a convolution only ever looks
  back 3 tokens, so only the last few tokens of each step (and the points where a cached prompt can be resumed) need a
  real slot; here every other token's state goes to one shared scratch page. The outputs are unchanged bit for bit
  (prompt log-probabilities and greedy texts identical), the KV cache holds 35% more tokens in the same memory at the
  same chunk size (17% more than in the last release with the larger chunks below), and a request at the full
  1M-token context no longer needs more room than the GPU has when prompts are read in larger chunks.
- **Larger prompt chunks.** Reading a prompt streams most of the model's experts from Grace memory once per chunk, so
  the chunk size sets the prompt speed. Chunks are now 8,192 tokens (before: 4,096): prompts read about 60% faster,
  with more KV cache than before. 16,384-token chunks (`MAXBT=16384`) read prompts twice as fast as before at about the
  old KV capacity.
- **Short convolution and residual mix in one kernel (fast profile).** The image has a fused kernel for the short
  convolution and the following attention-residual mix, used only when the model is split over several GPUs. The fast
  profile uses it on one GPU too: two kernels per layer instead of four, 4-6% more decode steps per second. It adds in
  another order than the separate kernels and its result for a token depends a little on the rest of the batch, so the
  standard profile keeps the separate kernels (its answers then stay independent of what else runs).

## Output quality

The reference is the model's 8-bit release
([thinkingmachines/Inkling-2-Small-MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8)). Mean KL
divergence of the next-token distribution from it, and how often both pick the same most likely token, over 36,848
positions in 18 windows of wiki text, code, chat, maths and Chinese (full vocabulary):

| | KL divergence | same top token |
|---|---:|---:|
| standard profile (the official NVFP4 weights) | 0.0188 | 96.02% |
| fast profile | 0.0221 | 95.80% |
| the RTX's 3-bit copies, official weights everywhere else | 0.0183 | 96.11% |

The 3-bit copies on the RTX compute with 16-bit activations, so they lose less than the official 4-bit weights with
4-bit activations; recalibrating layers 40-47 to 4 bits costs about 0.003, and the fast profile's 8-bit attention
projection and fused short convolution + mix about 0.001 together (within the measurement's noise). DSpark changes
none of this: speculative sampling keeps the model's own distribution.

The standard profile's RTX band (`BAND4=1`) is checked the same way, with the prompts read in steps of 32 tokens so
that every step goes through the band (smaller steps than above, hence the slightly different baseline):

| 32-token steps | KL divergence | same top token |
|---|---:|---:|
| standard profile | 0.0176 | 96.29% |
| standard profile with the RTX band (`BAND4=1`) | 0.0177 | 96.21% |
| the same with `BAND4_RULE=nv` (4-bit layers only on the RTX) | 0.0177 | 96.26% |

Checks run on this release (each profile; standard / `BAND4=1` / fast):

- QA 6/6 / 6/6 / 6/6, and everyday prompts read by eye: an essay, an explanation, code, Chinese, a multi-turn chat, a
  list, a summary, maths (`bench/sample_outputs.py`);
- OpenAI API options (sampling settings, stop strings, logprobs, n, JSON schema, penalties): 24/25 / 20/25 / 20/25.
  With drafting on (`BAND4=1`, fast) the five that fail set `min_p` or `logit_bias`, which vLLM refuses while
  speculative decoding is on; in the standard profile one of 48 requests of the mixed-options batch, a sampled one,
  missed the expected count;
- tool calls 2/2, with thinking on and off, in all three;
- answers independent of request order: one stream 96/96 / 96/96 / 93/96, four streams 188/192 / 182/192 / 176/192
  (see [Limitations](#limitations));
- 16 prompts of 30K tokens at once: 16 / 16 / 15 answered correctly (in the fast profile one request spent its
  600-token budget thinking and gave no answer);
- GSM8K at temperature 1 with 8 requests at once: 194 / 195 / 193 of 200;
- a needle found at three depths of 129K- and 513K-token prompts and in the middle of an 878K-token one, in all three
  (`bench/needle.py --seed 7 --max-tokens 256`).

Moving experts between GPU memory, the RTX band and Grace memory is exact: prompt log-probabilities and greedy texts
are identical with the expert set fixed, following the text, or swapped at random before every step (102,133 swaps,
2,065 of them with the RTX). The faster prompt-attention kernel gives slightly different numbers than the fallback
(mean |Δ log-prob| 0.11 per token on an 8K-token text, the same as between any two attention kernels here), with the
same mean log-likelihood.

## Limitations

- **Early release.** Expect rough edges; issues are welcome.
- The fast profile and `BAND4=1` need both GPUs of the station; the fast profile also needs its weights from Hugging
  Face.
- In the fast profile a request gives the same answer every time it runs alone, but the numbers can change slightly
  with what else runs at the same time: the RTX's kernel divides each expert's work according to the size of the whole
  batch. A greedy answer at a near-tie can then change (the request-order check with four streams: 176/192, the
  standard profile 188/192). The 3-bit copies also shift a few near-ties for good: one of the check's 24 short
  prompts (a countdown from 30 after a short preamble) always gets an answer the check does not accept.
- The fast profile and `BAND4=1` draft tokens with DSpark (see How it works). While it is on, vLLM refuses requests
  that set `min_p` or `logit_bias`; `SPEC=` turns it off (in the fast profile it then keeps about 580 more experts in
  GPU memory instead).
- Computing the least used experts on the Grace cores (as 4-bit copies) is built but off: on this machine it was
  slower than letting the GB300 read them in place (7% at 8 requests, 16% at 16), because the cores take longer per
  expert than the GPU's read over NVLink-C2C. It stays in the code as an experiment (`INK2_GRACE`).
- Prompt reading is limited by streaming the Grace-resident experts once per 8,192-token chunk (`MAXBT=16384` reads
  prompts faster at a somewhat smaller KV cache).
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
  size as in TurboSpec (Liu et al., [arXiv:2406.14066](https://arxiv.org/abs/2406.14066)).
- **8-bit attention projection**: the E4M3 format of Micikevicius et al., [FP8 Formats for Deep
  Learning](https://arxiv.org/abs/2209.05433), computed with cuBLAS through FlashInfer.
- **Local Inference Lab**'s llm-inference-bench (lil-bench) for the benchmark protocol.

## Layout

`ink2.sh` starts and stops the server; `ink2/` holds the patches that `sitecustomize.py` installs into vLLM's Inkling 2
model; `rtx/` holds the RTX's 3-bit expert kernel (fast profile) and `rtx4/` its kernel for the official 4- and 8-bit
experts (`BAND4=1`, with a CPU reference of its arithmetic); `placement/` holds the standard profile's expert
placements and the routing counts they were built from; `tools/mkplace.py` and `tools/mkplace4.py` build placements
from routing counts; `bench/` holds the checks and benchmarks. The fast profile's weights and placement are on Hugging
Face ([chronarion/Inkling-2-Small-ink2](https://huggingface.co/chronarion/Inkling-2-Small-ink2)).

<details><summary>Settings (environment variables)</summary>

| variable | default | what it does |
|---|---|---|
| `PROFILE` | standard | `fast`: the RTX band, layers 40-47 at 4 bits and the larger GPU set, from `FAST_DIR` |
| `FAST_DIR` | the `fast` folder of chronarion/Inkling-2-Small-ink2 under `/data/hf` | the fast profile's files (`band/`, `gptq40/`, `placement.json`) |
| `BAND4` | 0 | 1 (standard profile): the next most used experts also on the RTX PRO 6000, as the checkpoint's own bytes (`rtx4/`), with drafting on |
| `BAND4_RULE` | all | `all`: every layer's band on the RTX; `nv`: the 4-bit layers only (outputs as on the GB300 alone, slower) |
| `INK2_BAND4_BUILD` | fast | the RTX kernel's build: `fast`, `fasti` (sums independent of the batch by construction, slower), `exact` (the test reference) |
| `INK2_FOLLOW_BAND` | 0.25 with `BAND4=1` | experts may trade places between GPU memory and the RTX band (the cost of a band row next to a Grace read; 0: the band stays as placed) |
| `PORT` | 8111 | server port |
| `GB`, `RTX` | the author's UUIDs | CDI UUIDs of the GB300 and the RTX PRO 6000 |
| `MODEL` | the Inkling-2-Small snapshot under `/data/hf` | model directory |
| `MAXLEN` | 1048576 | maximum context length |
| `MAXSEQS` | 32 | maximum requests decoded together |
| `MAXBT` | 8192 | prompt tokens per step (more reads prompts faster and needs more KV room) |
| `GPU_MEM_UTIL` | 0.94 | share of GPU memory vLLM may use |
| `SPEC` | fast and `BAND4=1`: DSpark (3 / 1 / 0 drafts for 1 / 2-16 / 17+ requests); standard: off | vLLM `--speculative-config` JSON; empty turns drafting off |
| `EXTRA_ARGS` | | more `vllm serve` arguments |
| `INK2_PLACEMENT` | `placement/gen-count167-s64.json` (fast: `placement.json` in `FAST_DIR`; `BAND4=1`: `placement/band4-all-86-dspark.json`) | which experts stay in GPU memory and on the RTX (JSON: per layer the experts most used first, how many stay in GPU memory and, for the fast profile, how many go to the RTX) |
| `INK2_BAND` | (fast: `band/` in `FAST_DIR`) | the RTX's 3-bit expert files |
| `INK2_BAND_MAX`, `INK2_BAND_MIN_T` | 64 (`BAND4=1`: 32), 1 | calls of this many tokens use the RTX (longer ones read the Grace-resident copies) |
| `INK2_EXPERT_OVERRIDE` | (fast: `gptq40/` in `FAST_DIR`) | per-layer expert weights that replace the checkpoint's (layers 40-47) |
| `INK2_FOLLOW` | 1 | the expert set follows the text (0: fixed) |
| `INK2_FOLLOW_PRIOR` | `placement/counts-gen.json` | routing counts behind the placement, the prior of the rule |
| `INK2_FOLLOW_PERIOD`, `_SWAPS`, `_TAU_F`, `_TAU_M`, `_Z`, `_KAPPA`, `_TH`, `_TM`, `_MARGIN`, `_PMAX`, `_GRACE`, `_GRACE_OUT`, `_COST_NV`, `_COST_MX` | 8, 4, 128, 1024, 2.0, 128, 512, 4096, 2, 128, 128, 256, 5.8, 4.1 | the rule's parameters (see `ink2/follow.py`) |
| `INK2_PARALLEL` | 1 | Grace-resident experts on a second stream (calls up to `INK2_PAR_MAX` = 512 tokens) |
| `INK2_FA4` | all | prompt attention kernel: `all` (fast kernel everywhere), `window` (sliding-window layers only), `none` (vLLM's choice) |
| `INK2_COUNT` | (off) | path: write routing counts of generated tokens there every 30 s (to build a placement) |
| `INK2_GRACE`, `INK2_GRACE_INT4`, `INK2_GRACE_MIN_T`, `INK2_GRACE_THREADS`, `INK2_GRACE_CORE0`, `INK2_GRACE_TIMEOUT_MS` | (off) | experimental: the least used experts computed on the Grace cores (see `ink2/graceband.py`) |
| `INK2_ROUTE3` | 1 | the one routing kernel for calls of up to 32 tokens (0: a route per place, as before) |
| `INK2_PDL` | 1 | small kernels let the next kernel start early (0: off; the outputs are the same either way) |
| `INK2_QKVR_FP8` | fast: 1, standard: 0 | the attention's input projection in 8 bits (FP8), converted at load |
| `INK2_CONVSTATE` | 1 | short-convolution state pages only where they are read again (0: vLLM's page per token) |
| `INK2_CONVMIX` | fast: 1, standard: 0 | 1: the image's fused short convolution + residual mix (two kernels per layer instead of four) |
| `INK2_DRAFT_FP8` | 0 | 1: the drafter's dense layers in 8 bits (1.5 GB more KV cache, slightly fewer drafts accepted) |
| `INK2_BAND_EARLY` | 0 | 1 (fast profile): the RTX stages and rotates a step's rows while the routing kernel runs (about +1-2% at one request) |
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
| `ink2/route3.py` | one routing kernel for a decode call: the GPU parts' layouts and the RTX's hand-off from one top 8 |
| `ink2/combine2.py` | one combine kernel over all parts (and the counts) |
| `ink2/pdl.py` | lets three of the image's small kernels start their successor early |
| `ink2/qkvr8.py` | the 8-bit attention input projection (fast profile) |
| `ink2/follow.py` | the expert set that follows the text: rates, the swap rule, the ledger |
| `ink2/attn.py` | the prompt-attention kernel choice |
| `ink2/graceband.py`, `cpuband/` | experimental: the least used experts on the Grace cores |
| `ink2/debug.py` | `INK2_DEBUG` checks |
| `rtx/moe3i.py`, `rtx/moe3i.cu` | the RTX's 3-bit trellis expert kernel (built at the first start) |
| `inc/` | links to CUDA headers inside the image that its default include path lacks (for the kernel builds) |
| `tools/mkplace.py` | a placement from routing counts and a GPU memory budget |
| `placement/gen-count167-s64.json` | the standard profile's placement (167 GiB of experts in GPU memory) |
| `placement/gen-count159-s64.json` | a smaller one, for DSpark |
| `placement/counts-gen.json` | routing counts of 267K generated tokens (a general corpus) |
| `bench/qa.py`, `api_check.py`, `tools_check.py`, `order_check.py`, `burst_check.py`, `gsm8k_acc.py`, `needle.py`, `longcheck.py`, `logprob_check.py` | correctness checks |
| `bench/mixed_bench.py`, `quick.sh`, `lil_full.sh`, `route_corpus.py` | benchmarks and the routing-count corpus driver |
| `bench/greedy_compare.py` | greedy decode of fixed prompts with logprobs, to compare two builds token for token |
| `tools/trace_summary.py` | kernel time per device and stream from a vLLM torch-profiler trace |

`bench/*` scripts that read text take a corpus JSON (`INK2_CORPUS`: `{"wikitext_test": [...], "no_robots_test":
[...], "gsm8k_test": [{"q", "a"}], "zhwiki": [{"text"}]}` built from WikiText-2, HuggingFaceH4/no_robots, GSM8K and
Chinese Wikipedia) and a directory of Python source files (`INK2_CODE_DIR`).

</details>

## License

MIT (this code). Inkling 2 Small is released by Thinking Machines under Apache 2.0; the fast profile's weights are
derived from it and carry the same license.
