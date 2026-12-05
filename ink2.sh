#!/bin/bash
# ink2: Inkling 2 Small on one DGX Station GB300 (vLLM's Inkling 2 model; routed experts split between GPU memory and
# Grace memory, ink2/split.py).
#   ink2.sh up | down | status | logs
#   PROFILE=gb300: the official weights on the GB300 alone; DSpark drafting at 1-4 requests (SPEC= turns it off)
#   PROFILE=rtx: the same, and the next most used experts of every layer also go to the RTX PRO 6000 as their official
#     bytes and are computed there with the GB300's numerics (ink2/band4.py, rtx4/); DSpark drafting
#   PROFILE=rtx-fast (default): the RTX PRO 6000 holds 3-bit copies of the warm experts; GPTQ NVFP4 layers 40-47 and a larger
#     hot set, from FAST_DIR (the "fast" folder of huggingface.co/chronarion/Inkling-2-Small-ink2); DSpark drafting;
#     with the 8-bit KV cache 3.1M tokens of context (16 requests of 128K each fit)
#   PROFILE=long-rtx-fast: with the 8-bit KV cache the same as rtx-fast; with KV_BITS=16, rtx-fast with a KV cache of
#     2.35M tokens, paid for with experts in GPU memory (27 GiB fewer of them stay there)
#   The names of 1.4 still work: PROFILE=standard (gb300), BAND4=1 (rtx), PROFILE=fast (rtx-fast).
#   KV_BITS=16 (any profile; default 8): the KV cache's keys and values in 16 bits instead of 8; nothing else changes
#   ENTRY / ENTRY_ARGS (development): another entrypoint wrapping vllm, e.g. ENTRY=/nsys/bin/nsys
#   ENTRY_ARGS="profile ... -o /prof/run vllm" with DOCKER_EXTRA mounting /opt/nvidia/nsight-systems at /nsys
set -euo pipefail
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${NAME:-inkling2}
PORT=${PORT:-8111}
IMG=${IMG:-vllm/vllm-openai:inkling-2-small-arm64}
MODEL=${MODEL:-$(ls -d /data/hf/hub/models--thinkingmachines--Inkling-2-Small/snapshots/*/ 2>/dev/null | head -1 || true)}
GB=${GB:-GPU-73779fc7-ce41-b87b-5239-16e36ce490fe}
RTX=${RTX:-GPU-84b21d5a-e28c-3068-93f1-5ca038d90ded}
log() { echo "[ink2 $(date +%T)] $*"; }
down() { docker rm -f $NAME >/dev/null 2>&1 || true
  for i in $(seq 1 60); do docker inspect $NAME >/dev/null 2>&1 || break; sleep 1; done   # removal can lag behind rm -f
  log down; }
case "${1:-}" in        # these need no profile (and none of its files)
  up) if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
        echo "the model is not there: thinkingmachines/Inkling-2-Small was not found in the Hugging Face cache under /data/hf${MODEL:+ (MODEL=$MODEL)}"
        echo "  Download it: HF_HOME=/data/hf hf download thinkingmachines/Inkling-2-Small   (393.5 GB; if it is somewhere else, set MODEL to its directory)"
        exit 2
      fi ;;
  down) down; exit 0 ;;
  status) docker ps --filter name=$NAME --format '{{.Names}} {{.Status}}'; curl -s http://127.0.0.1:$PORT/v1/models | head -c 300; echo; exit 0 ;;
  logs) docker logs --tail 80 $NAME; exit 0 ;;
  *) echo "usage: $0 up | down | status | logs"; exit 2 ;;
esac
# what a profile that cannot start says: the two ways on (no other profile is started in its place)
missing() {
  echo "PROFILE=$PROFILE_NAME$([ -z "$PROFILE_ASKED" ] && echo " (the default)") cannot start: $1"
  echo "  $2"
  echo "  or start the official weights on the GB300 alone, which need neither: PROFILE=gb300 $0 up"
  exit 2
}
rtx_there() {       # the RTX PRO 6000 must be on this machine for the profiles that use it
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local seen; seen=$(nvidia-smi -L 2>/dev/null || true)
  case "$seen" in ""|*"$RTX"*) ;; *)
    missing "it uses a second GPU, and $RTX is not on this machine (nvidia-smi -L lists the GPUs)." \
            "If the RTX PRO 6000 is there under another UUID, set RTX to it;" ;;
  esac
}
# The profile's name -> the script's own switches: PROFILE (standard | fast), BAND4, KV_STREAMS. PROFILE_NAME is what
# the logs say.
PROFILE_ASKED=${PROFILE:-}
case "${PROFILE:-}:${BAND4:-0}" in :1) PROFILE_ASKED="BAND4=1" ;; standard:1) PROFILE_ASKED="standard BAND4=1" ;; esac
case "${PROFILE:-}" in
  "")            if [ "${BAND4:-0}" = 1 ]; then PROFILE_NAME=rtx; else PROFILE_NAME=rtx-fast; fi ;;
  standard)      if [ "${BAND4:-0}" = 1 ]; then PROFILE_NAME=rtx; else PROFILE_NAME=gb300; fi ;;
  gb300)         if [ "${BAND4:-0}" = 1 ]; then echo "PROFILE=gb300 does not use the RTX; the profile with BAND4=1 is PROFILE=rtx"; exit 2; fi
                 PROFILE_NAME=gb300 ;;
  rtx)           PROFILE_NAME=rtx ;;
  fast|rtx-fast) PROFILE_NAME=rtx-fast ;;
  long-rtx-fast) PROFILE_NAME=long-rtx-fast ;;
  *) echo "PROFILE is rtx-fast (default), long-rtx-fast, rtx or gb300"; exit 2 ;;
esac
case $PROFILE_NAME in
  gb300)         PROFILE=standard; BAND4=0 ;;
  rtx)           PROFILE=standard; BAND4=1 ;;
  rtx-fast)      if [ "${BAND4:-0}" = 1 ]; then echo "BAND4=1 belongs to PROFILE=rtx (rtx-fast has its own RTX band)"; exit 2; fi; PROFILE=fast ;;
  long-rtx-fast) if [ "${BAND4:-0}" = 1 ]; then echo "BAND4=1 belongs to PROFILE=rtx (rtx-fast has its own RTX band)"; exit 2; fi; PROFILE=fast
                 # 2.06 requests of 1M tokens = 2,160,066 tokens: 16 requests of 128K each need 2,129,920. With the
                 # 8-bit KV cache rtx-fast's own expert set already leaves 3.0 requests, so the rule below picks it:
                 # the same launch as rtx-fast; with KV_BITS=16 it picks a smaller set
                 KV_STREAMS=${KV_STREAMS:-2.06} ;;
esac
# SPEC: drafting with DSpark, the draft model in the checkpoint. Every profile drafts by default; SPEC= (empty) turns it
# off, SPEC=on is the profile's own drafting, anything else is vLLM's --speculative-config JSON. gb300 drafts 2 tokens
# for 1-4 requests and none above; the draft model's memory comes out of the experts in GPU memory (the placement rule
# below). gb300 with the 8-bit KV cache, 12-02 (lil quick cells): against no drafting +29% at one request, +7% at 4, -4%
# at 8 and 16 (unrelated conversations at 8 and 16: -10 / -12%); against 16-bit KV without drafting faster in every cell
if [ "$PROFILE_NAME" = gb300 ] && [ -z "${SPEC+set}" ]; then SPEC=on; fi
if [ "${SPEC:-}" = on ]; then
  if [ "$PROFILE_NAME" = gb300 ]; then
    SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","num_speculative_tokens_per_batch_size":[[1,4,2],[5,32,0]]}'
  else
    unset SPEC
  fi
fi
if [ "$PROFILE" = fast ]; then
  FAST_DIR=${FAST_DIR:-$(ls -d /data/hf/hub/models--chronarion--Inkling-2-Small-ink2/snapshots/*/fast 2>/dev/null | head -1 || true)}
  if [ -n "${FAST_DIR:-}" ]; then FAST_WHY="FAST_DIR=$FAST_DIR does not have them"; else FAST_WHY="none is in the Hugging Face cache under /data/hf"; fi
  if [ ! -d "${FAST_DIR:-}/band" ] || [ ! -d "$FAST_DIR/gptq40" ] || [ ! -f "$FAST_DIR/placement.json" ]; then
    missing "it needs the 'fast' folder of huggingface.co/chronarion/Inkling-2-Small-ink2 (140 GB) with band/, gptq40/ and placement.json, and $FAST_WHY." \
            "Download it: HF_HOME=/data/hf hf download chronarion/Inkling-2-Small-ink2 --include \"fast/*\"   (if it is somewhere else, set FAST_DIR to the folder);"
  fi
  rtx_there
  FAST_DIR=$(cd "$FAST_DIR" && pwd)
  DOCKER_EXTRA="${DOCKER_EXTRA:-} -v $FAST_DIR:$FAST_DIR:ro"
  export INK2_BAND=${INK2_BAND:-$FAST_DIR/band} INK2_EXPERT_OVERRIDE=${INK2_EXPERT_OVERRIDE:-$FAST_DIR/gptq40}
  # the attention's input projection in FP8 (ink2/qkvr8.py: KLD +0.0002, frees 3.3 GB for the KV cache); 0 keeps bf16
  export INK2_QKVR_FP8=${INK2_QKVR_FP8:-1}
  # the full-attention layers' key and value projections beside the query side, on two side streams, in calls of up
  # to 8 rows (ink2/qkvr8.py): the same kernels on the same inputs; +0.6% at 1 request, +1.0% with 64K tokens of
  # context (12-02); 0: one chain
  export INK2_ATTN_PAR=${INK2_ATTN_PAR:-1}
  # DSpark (the draft model in the checkpoint) is on: 3 drafts at 1 request, 1 at 2-16, none above (quick lil cells, 11-14:
  # 197 / 723 / 995 vs 181 / 619 / 945 with 2 / 1 (2-4) / 0); its placement leaves GPU memory for the drafter.
  # SPEC= (empty) turns it off; while it is on, vLLM refuses min_p and logit_bias.
  # INK2_DRAFT_CUT=1 (off by default): at 1 request the server drafts up to INK2_DRAFT_CUT_DRAFTS (5) and the draft
  # step keeps only the drafts whose rows are likely to yield a token, judged by how sure the drafter is
  # (ink2/dcut.py; the output distribution is unchanged: the rule never looks at the draft it decides about).
  # Measured 12-01 / 12-02 at 1 request against 3 drafts, all verified: with at most 5 drafts unrelated conversations
  # +3.5 to +5% and lil's essay prompt -1 to -4% (its drafts are rarely accepted past the third, and the wider step
  # costs 3%); with at most 4, +1.6% on the essay prompt, +0.3% on conversations, -1.6% with 64K tokens of context.
  # A trade, not a gain: for conversational traffic. 2-16 requests are not touched.
  export INK2_DRAFT_CUT=${INK2_DRAFT_CUT:-0}
  if [ "$INK2_DRAFT_CUT" = 1 ]; then FAST_W1=${INK2_DRAFT_CUT_DRAFTS:-5}; else FAST_W1=3; fi
  case "$FAST_W1" in [1-7]) ;; *) echo "INK2_DRAFT_CUT_DRAFTS is 1-7 (the most drafts of a step at 1 request)"; exit 2 ;; esac
  # The drafts are checked one by one (vLLM's default). Checking them as one block ("rejection_sample_method":"block";
  # Sun et al. 2024) samples the same distribution on this image, but accepts only 0.9% more tokens per step at 1
  # request, here and with BAND4=1 (12-01, one boot each: lil -0.7 / +1.2%, unrelated conversations +1.7 / +0.7%;
  # with one draft, 2-16 requests, the two rules are the same): not the default.
  SPEC=${SPEC-'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","num_speculative_tokens_per_batch_size":[[1,1,'$FAST_W1'],[2,16,1],[17,32,0]]}'}
  if [ -n "$SPEC" ]; then FAST_PLACEMENT=placement-dspark.json; else FAST_PLACEMENT=placement.json; fi
  # with drafting the placement is picked by the free GPU memory (place_pick below; the files in placement/ keep
  # fewer experts in GPU memory and the band as it is, for a larger KV cache)
  if [ -z "$SPEC" ]; then export INK2_PLACEMENT=${INK2_PLACEMENT:-$FAST_DIR/$FAST_PLACEMENT}; fi
fi
# BAND4=1 (standard profile): the exact RTX band. The official weights stay as they are: the experts in GPU memory and
# the KV cache do not change; the next most used experts of every layer (placement "warm" counts, tools/mkplace4.py)
# are also loaded into the RTX PRO 6000's memory, as their official bytes, and decode steps compute them there instead
# of reading them from Grace memory. BAND4_RULE=all (default) also places layers 40-47 (MXFP8 in the checkpoint: the RTX
# rounds their sums in another order, so texts can part at near-ties; KL divergence 0.0177 vs 0.0176 without the band,
# 11-29); BAND4_RULE=nv places the NVFP4 layers only, where the RTX forms the same sums as the GB300 (greedy texts as
# without the band) and is about 6 / 17 / 27% slower at 1 / 8 / 16 requests. DSpark is on by default here, as in the fast profile: with the band the drafts' extra rows cost
# little (quick cells, 11-28: +38% at 1 request over the band alone); its placement has a smaller GPU set, which leaves the
# drafter's memory to the KV cache (KV not below the standard profile's). SPEC= turns drafting off.
# INK2_BAND4_BUILD=fast (default) | fasti | exact: the RTX kernel's build (ink2/band4.py).
# INK2_FOLLOW_BAND=0.25 (default with BAND4=1): the expert set that follows the text may also trade an expert in GPU
# memory for one on the RTX (NVFP4 layers; the outputs do not change); the number is what a row computed on the RTX
# costs next to a row read from Grace memory (ink2/follow.py); 0 keeps the band's experts where they are (quick cells,
# 11-28: +2.6 / +4.3 / +4.7% at 1 / 8 / 16 requests with it). INK2_BAND_MIN_T=2: one-row calls skip the RTX.
if [ "${BAND4:-0}" = 1 ]; then
  SPEC=${SPEC-'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","num_speculative_tokens_per_batch_size":[[1,1,3],[2,16,1],[17,32,0]]}'}
  case "${BAND4_RULE:-all}" in nv|all) ;; *) echo "BAND4_RULE is all (default: every layer) or nv (NVFP4 layers only)"; exit 2 ;; esac
  rtx_there
  export INK2_BAND=official INK2_BAND_MAX=${INK2_BAND_MAX:-32} INK2_FOLLOW_BAND=${INK2_FOLLOW_BAND:-0.25}
  # the default rule with drafting picks its placement by the free GPU memory (place_pick below); the others keep 1.4's
  if [ "${BAND4_RULE:-all}" != all ] || [ -z "$SPEC" ]; then
    export INK2_PLACEMENT=${INK2_PLACEMENT:-/ink2engine/placement/band4-${BAND4_RULE:-all}-86${SPEC:+-dspark}.json}
  fi
  RTX_SRC=${RTX_SRC:-$E/rtx4}
fi
# INK2_BAND (dir of TR3 band weights, ink2/band.py; "official": ink2/band4.py): the RTX joins the container as cuda:1
# (GB300 first); its kernels build from RTX_SRC (the moe3i or moe4i sources) with the CUDA headers the image lacks (inc/,
# symlinks into the image)
RTX_SRC=${RTX_SRC:-$E/rtx}
GPUS="--device nvidia.com/gpu=$GB"
# INK2_GRACE (ink2/graceband.py, experimental, off): the tail on the Grace cores; its host code builds from cpuband/
if [ -n "${INK2_GRACE:-}" ]; then
  GPUS="$GPUS -v $(cd ${CPUBAND_SRC:-$E/cpuband} && pwd):/ink2cpuband:ro"
fi
if [ -n "${INK2_BAND:-}" ]; then
  GPUS="$GPUS --device nvidia.com/gpu=$RTX -e CUDA_VISIBLE_DEVICES=$GB,$RTX -v $(cd $RTX_SRC && pwd):/ink2rtx:ro -e CPATH=/ink2engine/inc"
fi
MAXLEN=${MAXLEN:-1048576}
# KV_HOST_GB=<GiB> (0: off): a second home for the KV cache in Grace memory (vLLM's CPU offload, its simple connector).
# Every full block is written there as it fills (pinned host memory; copies by the copy engines on their own streams),
# and a conversation whose blocks have left GPU memory comes back as a copy instead of being read again: 64K tokens in
# 0.31 s instead of 2.9 s, 256K behind 8 decoding requests in 1.06 s instead of 15.8 s, with the outputs of GPU memory
# (12-03: 12 greedy texts and 8,511 prompt log-probabilities identical; a resume from Grace memory identical to one
# from GPU memory). 64 holds about 3.6M tokens. vLLM refuses a KV connector beside expandable_segments:True, a check
# meant for connectors that register KV memory for RDMA; sitecustomize.py lets this one connector pass it
# (INK2_KV_HOST=1), so the allocator setting and the experts in GPU memory stay as without the tier.
KV_HOST_GB=${KV_HOST_GB:-0}
case "$KV_HOST_GB" in ''|*[!0-9]*) echo "KV_HOST_GB is a whole number of GiB (0: off)"; exit 2 ;; esac
if [ "$KV_HOST_GB" != 0 ]; then export INK2_KV_HOST=1; fi
# KV_LEND=1 (gb300 with KV_HOST_GB; experimental, off by default): the KV cache lends the memory conversations are not
# using to more experts in GPU memory, in pieces of 512 blocks, and takes it back when requests need it (INK2_GROW
# with the capacities of placement/gen-count220-s16.json, INK2_GROW_VMEM=1, INK2_GROW_POOL=1: ink2/grow.py, pool.py)
KV_LEND=${KV_LEND:-0}
if [ "$KV_LEND" = 1 ]; then
  if [ "$PROFILE_NAME" != gb300 ]; then echo "KV_LEND=1 is for PROFILE=gb300 (the profiles with the RTX keep their own expert sets)"; exit 2; fi
  export INK2_GROW=${INK2_GROW:-/ink2engine/placement/gen-count220-s16.json} INK2_GROW_VMEM=1 INK2_GROW_POOL=1
fi
if [ "${INK2_GROW_POOL:-0}" = 1 ] && [ "$KV_HOST_GB" = 0 ]; then
  echo "INK2_GROW_POOL=1 needs KV_HOST_GB: a unit of the KV cache that is lent drops the conversations cached in it, and only the host tier brings them back without reading them again"; exit 2
fi
# prompt tokens per step: a prompt is read in chunks of this many tokens. 16,384 with a 3 GB staging buffer reads
# prompts 40-55% faster than 8,192 with 1.5 GB (12-01: standard 12.6K -> 17.7-18.5K tokens per second, fast 14.5K ->
# 21.4-22.0K) and takes about 7.5 GiB more (buffers 5 GiB, and one full-length request needs 2.5 GiB more KV cache);
# MAXBT=8192 gives that memory back to the experts (place_pick below then picks a larger set).
MAXBT=${MAXBT:-16384}
# share of the GB300's memory vLLM may use. 0.985 (1.7: 0.98, 1.4: 0.94). vLLM keeps free, beside the KV cache, the peak
# of its profile run (a prompt chunk) and caps the cache by the smaller of this share and its free memory less 3/4 of
# that peak; with the smaller peak of this release the share is the cap, and 0.985 left at least 3.4 GiB free
# under the stress loads in every profile (16 x 30K-token prompts at once, 16 conversations, rtx-fast's 16 requests at
# 128K; 12-02). Without expandable allocator segments (ALLOC_CONF=) the standard profile on the GB300 alone takes 0.975
# with chunks above 8,192 tokens (its long prompts then needed 1.4 GiB more than vLLM measured, 12-01).
case "${ALLOC_CONF-expandable_segments:True}" in *expandable_segments:True*) ;; *)
  if [ "$PROFILE" = standard ] && [ "${BAND4:-0}" != 1 ] && [ "$MAXBT" -gt 8192 ]; then GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.975}; fi ;;
esac
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.985}
# routing counts the placement was built from: the promotion's prior (ink2/follow.py)
export INK2_FOLLOW_PRIOR=${INK2_FOLLOW_PRIOR:-/ink2engine/placement/counts-gen.json}
# INK2_FOLLOW_SWAPS: experts the promotion may trade per tick of 8 steps (ink2/follow.py: 4). The standard profile on
# the GB300 alone takes 16: on unrelated conversations 4 per tick are used up every tick and the set barely beats the
# boot placement (rows read from Grace memory at 8 conversations 0.14, the boot placement's 0.15; 0.13 with 16).
# 12-01, two boots each: mixed_bench 8 conversations 285.5 -> 305.8 tok/s (+7.1%), 16 +14.4%, 1 -0.6%; quick lil cells
# 1 / 8 / 16 requests -0.6 / +0.9 / -0.2% (about -1% at 8 and 16 once the set has settled); greedy texts identical
# (swaps are exact). BAND4=1 and the fast profile keep 4 (not measured there).
if [ "$PROFILE" = standard ] && [ "${BAND4:-0}" != 1 ]; then export INK2_FOLLOW_SWAPS=${INK2_FOLLOW_SWAPS:-16}; fi
# the short-convolution state keeps pages only where something reads it again (ink2/convstate.py): +35% KV at the
# same memory, and 8,192-token prompt chunks at the full 1M context; 0 keeps vLLM's page per token
export INK2_CONVSTATE=${INK2_CONVSTATE:-1}
# INK2_EMBED_HOST=1: the input embedding table (1.73 GiB) lies in Grace memory and is read in place (ink2/embed.py):
# a decode step gathers a row of 9 KB per request, a 16,384-token prompt chunk 151 MB. The same rows bit for bit; the
# room in GPU memory goes to the experts. 0 keeps the table in GPU memory.
export INK2_EMBED_HOST=${INK2_EMBED_HOST:-1}
# ALLOC_CONF: PyTorch's CUDA allocator options for the server (PYTORCH_CUDA_ALLOC_CONF). expandable_segments:True
# (default): the allocator grows and returns its blocks in 2 MiB steps instead of keeping every block size it ever
# needed: 1.5 GiB more free memory under load at the same speed (12-01). ALLOC_CONF= (empty): PyTorch's defaults.
ALLOC_CONF=${ALLOC_CONF-expandable_segments:True}
# prompt staging (ink2/stage.py): while a layer's attention and its experts in GPU memory run, the copy engines move
# the next layer's most used Grace-resident experts into a staging buffer in GPU memory, and prompt chunks compute
# those from there: the link to Grace memory, the slowest part of reading a prompt, no longer idles. Outputs are the
# same bit for bit. INK2_STAGE_GB is the buffer's size in GB (0: off). The staged path keeps its buffers instead of
# allocating them per prompt chunk, which takes less memory than before: the KV cache does not shrink.
# The default follows the prompt chunk (MAXBT): 1.5 GB per 8,192 tokens above 8,192 (3.0 GB at the default 16,384), and
# 1.5 GB (fast profile: 1.0 GB) at 8,192 and below. The rows of a chunk's first two parts lie in the buffer's end (MAXBT x 8 rows of 4,608 16-bit values: 0.6 GB
# at 8,192 tokens, 1.2 GB at 16,384), and the first half of a layer's copy must fit below them: a buffer sized for
# 8,192-token chunks leaves that half little room at 16,384 (standard) or cannot hold the rows at all (fast: they
# then take 1.2 GB of their own, which the KV cache loses). The outputs do not depend on the buffer's size.
stage_gb() { if [ "$MAXBT" -gt 8192 ]; then awk -v m="$MAXBT" 'BEGIN { printf "%g", 1.5 * m / 8192 }'; else echo "$1"; fi; }
if [ "$PROFILE" = fast ]; then STAGE_DEF=$(stage_gb 1.0); else STAGE_DEF=$(stage_gb 1.5); fi
export INK2_STAGE_GB=${INK2_STAGE_GB:-$STAGE_DEF}
# INK2_ROUTE5 (default 1; profiles with a band: fast, BAND4=1): the routing of decode steps through one compact CUDA
# kernel (ink2/route5.py, mega/route5.cu) instead of ink2/route3.py. It writes the same bytes (prompt log-probabilities
# and greedy texts identical) and gives about +6% decode steps at 1 request, +3% at 8, +2% at 16; the kernel is built by
# the image's nvcc at the first start (a few seconds, cached in the state directory). 0: route3.
export INK2_ROUTE5=${INK2_ROUTE5:-1}
# INK2_MEGA (default 1; needs INK2_ROUTE5=1): decode steps in two launches per layer, route5 in megakernel mode and
# one exact megakernel of the layer's format (NVFP4, or MXFP8 for layers 40-47 of the official checkpoint; ink2/mega.py,
# mega/), instead of the hot experts' and the Grace tail's GEMM chains and the combine; the Grace tail runs on a lane
# of its own, so it no longer holds up the experts in GPU memory, and the RTX band's partial is taken through a done
# word instead of a wait between the GPUs. The same bits (prompt log-probabilities and greedy texts identical); with
# the NVFP4 layers alone about +4 / +3 / +1% decode steps at 1 / 8 / 16 requests in the fast profile, +5 / +9 / +12%
# with BAND4=1 and +5 / +9 / +11% in the standard profile, and a slightly larger KV cache. Built by the image's nvcc at
# the first start (cached in the state directory). 0: the GEMM chains. It does not run with the experimental
# INK2_GRACE or INK2_BAND_EARLY, nor without route5: the default is 0 then.
# INK2_MEGA_MXFP8 (default 1): the layers with MXFP8 experts take their megakernel too; 0 keeps their GEMM chains.
if [ "$INK2_ROUTE5" = 1 ] && [ "${INK2_ROUTE3:-1}" = 1 ] && [ -z "${INK2_GRACE:-}" ] && [ "${INK2_BAND_EARLY:-0}" != 1 ]; then
  export INK2_MEGA=${INK2_MEGA:-1}
else
  export INK2_MEGA=${INK2_MEGA:-0}
fi
export INK2_MEGA_MXFP8=${INK2_MEGA_MXFP8:-1}
# INK2_SF6 (default: as INK2_MEGA, which it needs): the block scales of the NVFP4 experts in GPU memory as 6-bit codes
# (ink2/sf6.py): an expert takes 2.78% less there (3.1 GiB of the gb300 profile's set, 12-01). The megakernel reads the
# codes as they are and gives the same bits (decode steps as fast or up to 2% faster per call); prompt chunks and other
# calls of the image's kernels unpack a layer's codes into one shared buffer of scale bytes first (0.2 ms per layer;
# prompts read about 1% slower at the same expert set). A tensor with a scale outside the code range keeps its
# bytes (layer 10's gate / up tensor of the official checkpoint). 0: scale bytes everywhere.
export INK2_SF6=${INK2_SF6:-$INK2_MEGA}
# KV_BITS=8 (default) | 16: the attention's keys and values in the KV cache in 8 bits (ink2/kv8.py: int8 codes with a
# power-of-two scale per 32 values, 8.25 bits per value with the scales: 0.516 of the 16-bit bytes per token) or in 16
# bits (bf16, as the image stores them). With 8 bits decode steps read the keys and values through a widening kernel
# (ink2/kv8attn.py: the image's attention on the dequantized values, bit for bit), prompt chunks through a bf16 copy of
# the pages they attend to (ink2/kv8prompt.py); the placement rule below counts the smaller KV blocks and the copy's
# scratch, so the same KV_STREAMS floor leaves the freed memory to the experts (rtx-fast keeps its set: more context).
KV_BITS=${KV_BITS:-8}
case "$KV_BITS" in 8|16) ;; *) echo "KV_BITS is 8 or 16"; exit 2 ;; esac
export INK2_KV_BITS=$KV_BITS
# the prompt path's bf16 scratch holds one layer's whole context (MAXLEN tokens: 4 GiB at 1M), so every prompt chunk
# reads its keys in one FA4 call; a smaller INK2_KV8_PROMPT_TOKENS saves that memory and computes longer contexts in
# pieces (ink2/kv8prompt.py)
if [ "$KV_BITS" = 8 ]; then export INK2_KV8_PROMPT_TOKENS=${INK2_KV8_PROMPT_TOKENS:-$MAXLEN}; fi
# The memory of a prompt chunk: vLLM keeps the largest amount a chunk allocates and frees (its start-up profile run of
# a 16,384-token chunk) free beside the KV cache. These keep less alive at that peak, with the same outputs bit for bit
# (each on or off); the placement rule below counts them on (with one off the KV cache comes out smaller than KV_STREAMS
# asks for, and `up` says so).
# INK2_ARENA=1: the 8-bit cache's prompt scratch (used inside a layer's attention) shares one block of GPU memory with
#   the staging path's GEMM outputs and the megakernel's buffers (used inside its MoE): ink2/arena.py, 2.2-2.8 GiB.
# INK2_ATTN_SUB=4096: a prompt chunk's attention computes its relative logits and FA4's output for at most this many
#   query rows at a time (ink2/attnsub.py: 1.7 GiB at a 16,384-token chunk; 0: the whole chunk at once).
# INK2_DRAFT_FEATS=1: the draft model's input features go straight into its own buffer instead of into copies (1 GiB at
#   the peak, and 0.5 GiB of the CUDA graphs' pool); INK2_FWD_DROP=1: tensors are let go once they are not read again,
#   the previous layer's when the next starts and the attention's inputs once projected (0.7-1.0 GiB): ink2/peak.py.
#   INK2_DRAFT_GRAPHS=used: the draft step's CUDA graphs only for the request counts that draft (gb300 1-4, rtx and
#   rtx-fast 1-16; all: 1-32).
export INK2_ARENA=${INK2_ARENA:-1} INK2_ATTN_SUB=${INK2_ATTN_SUB:-4096} INK2_DRAFT_FEATS=${INK2_DRAFT_FEATS:-1}
# The attention block of a prompt chunk (everything in a layer but the experts), same outputs bit for bit:
# INK2_ATTN_PRO=own (default; with INK2_ATTN_SUB on): the parts of a prompt call's attention prologue as kernels of
#   their own (ink2/attnsub.py, ink2/kvtile.py, ink2/relrows.py). The image runs the K / V convolutions and store,
#   the q and r clips and the relative logits as programs of one kernel that reserves the GPU's tensor memory, so
#   each of its processors runs one program of it at a time; as separate kernels they run side by side (3.0 -> 1.1 ms
#   of a 16,384-token chunk's layer). Prompt calls from INK2_ATTN_PRO_MIN rows (1,024) take it. image: the image's
#   prologue kernel, as before.
# INK2_ATTN_INPLACE=1: those kernels clip q and r where they lie in the projection's output, so a prompt call
#   allocates no clipped q (192 MiB of the memory peak at a 16,384-token chunk, which vLLM keeps free 1.75 times).
#   0: tensors of their own, as the image's step has them.
# INK2_STAGE_LATE=1: a chunk of more than 8,192 tokens (one that runs outside the CUDA graphs) awaits a layer's
#   staged experts where the expert step first reads them, and starts the second half of their copy behind the
#   previous layer's combine (ink2/stage.py): an attention step that is done before the copy no longer waits for it.
#   0: the second half starts and ends with the attention step, as in 1.8.
# INK2_CONVSTATE_SINKS=8: the rows of a prompt chunk whose conv state nothing reads again store it into 8 pages in
#   turn instead of one (ink2/convstate.py): with one page the store is half of a short convolution's time
#   (16,384 x 4,608 values into 256 KiB from every processor at once). 1: one page, as in 1.8.
export INK2_ATTN_PRO=${INK2_ATTN_PRO:-own} INK2_ATTN_INPLACE=${INK2_ATTN_INPLACE:-1}
export INK2_STAGE_LATE=${INK2_STAGE_LATE:-1} INK2_CONVSTATE_SINKS=${INK2_CONVSTATE_SINKS:-8}
export INK2_FWD_DROP=${INK2_FWD_DROP:-1} INK2_DRAFT_GRAPHS=${INK2_DRAFT_GRAPHS:-used}
# Expert placement (placement/*.json: tools/mkplace.py, tools/mkplace4.py from decode routing counts). The more experts
# stay in GPU memory, the fewer rows are read from Grace memory (the slowest part of a decode step at 8-16 requests),
# and the less is left for the KV cache. Rule: the KV cache holds KV_STREAMS (1.04) requests of MAXLEN tokens, the rest
# goes to the experts. place_pick takes the largest shipped placement that leaves that much:
#     KV = min(GPU_MEM_UTIL x total, free - vLLM's margin) - FIXED - experts in GPU memory
# with FIXED (the other weights, prompt buffers, CUDA graphs, vLLM's warm-up peak) as measured per profile at 16,384-token
# chunks with a 16-bit KV cache on a DGX Station GB300 (12-02; at 8,192-token chunks measured with 8 bits for gb300, rtx
# and rtx-fast, gb300 SPEC= from gb300's difference) and the free memory nvidia-smi reports now, so a machine with less
# free memory gets a smaller expert set, not a smaller KV cache. The placements differ only in where an expert's bytes lie: the
# outputs are the same. INK2_PLACEMENT=<file> skips the rule; `up` checks the result either way.
# With INK2_EMBED_HOST=1 the embedding's 1.73 GiB are not in FIXED; with INK2_SF6=1 a placement takes its second
# size (6-bit scale codes and the shared scale bytes, tools/plsize.py SF6=1) plus 0.2 GiB for tensors that keep bytes.
# WS: the staging path's kept GEMM outputs and quantized rows (in FIXED), whose block the 8-bit KV cache's prompt
# scratch shares (ink2/arena.py): with KV_BITS=8 FIXED grows by what the scratch takes beyond them, and by C8 (the
# 8-bit cache's other buffers and graphs, measured per profile as the rest of the 8-bit launch's FIXED).
# INK2_DRAFT_W8 (the draft model's weights in int8, below) is not counted here: what it frees goes to the KV cache
# (the default subsets: gb300 0.68 GiB, the other profiles 0.55 GiB; the KV cache is not traded for experts without
# the agent-traffic benchmark).
# place_pick FIXED8 FIXED16 PEAK8 PEAK16 BLOCK_MiB DRAFT_BLOCKS WS8 WS16 C8 "GiB/GiB6:file ..." (largest first; the
# last if none fits)
place_pick() {
  local f8=$1 f16=$2 p8=$3 p16=$4 blk=$5 db=$6 w8=$7 w16=$8 c8=$9 list=${10} mem
  mem=$(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits -i "$GB" 2>/dev/null | head -1 | tr -d ' ' || true)
  case "$mem" in [0-9]*,[0-9]*) ;; *) mem=255857,256703 ;; esac    # no answer: an idle DGX Station GB300's numbers
  awk -v free="${mem%,*}" -v total="${mem#*,}" -v util="$GPU_MEM_UTIL" -v bt="$MAXBT" -v len="$MAXLEN" \
      -v f8="$f8" -v f16="$f16" -v p8="$p8" -v p16="$p16" -v blk="$blk" -v db="$db" -v ks="${KV_STREAMS:-1.04}" \
      -v w8="$w8" -v w16="$w16" -v c8="$c8" -v arena="$INK2_ARENA" \
      -v sg="$INK2_STAGE_GB" -v sd="$STAGE_DEF" -v list="$list" -v emb="$INK2_EMBED_HOST" -v sf6="$INK2_SF6" \
      -v kvb="$KV_BITS" -v kvg="$([ "${INK2_KV8_SCHEME:-int8_32}" = int8_row ] && echo 1 || echo 4)" \
      -v pst="${INK2_KV8_PROMPT_TOKENS:-0}" 'BEGIN {
    x = (bt > 8192) ? (bt - 8192) / 8192 : 0                    # between the two chunk sizes
    fixed = f8 + (f16 - f8) * x + (sg - sd) * 0.9313; peak = p8 + (p16 - p8) * x; ws = w8 + (w16 - w8) * x
    if (emb == 1) fixed -= 1.725
    if (sf6 == 1) fixed += 0.2
    # 8-bit KV: a page of 64 tokens (one layer) takes 131,072 code bytes plus the exponents (kvg per row), padded to
    # whole token rows of 2,048 bytes, instead of 262,144; the short-convolution state keeps blocks of 4 tokens (twice
    # the blocks per request, padded to the same page); plus the prompt scratch (4,096 bytes per token of one layer and
    # 0.04 GiB of megakernel buffers before it) beyond the staging workspace it shares a block with, and C8
    if (kvb == 8) {
      e = 1024 * kvg; e = (e % 2048) ? e - e % 2048 + 2048 : e; blk *= (131072 + e) / 262144; db *= 2
      sc = (pst + 256) * 4096 / 1073741824 + 0.04; if (arena != 1) ws = 0
      fixed += (sc > ws ? sc - ws : 0) + c8
    }
    t = total / 1024 - 0.83; f = free / 1024 - 0.87             # what the server sees of nvidia-smi total and free (GiB)
    margin = 0.75 * peak; if (margin < 1) margin = 1
    allow = util * t; if (f - margin < allow) allow = f - margin
    c = (1023 + 2 * bt) / 64; if (c > int(c)) c = int(c) + 1    # one request of MAXLEN tokens: KV blocks
    n = len / 64; if (n > int(n)) n = int(n) + 1
    need = ks * (n + 5 * (c + 1) + 6 * db) * blk / 1024
    k = split(list, a, " ")
    for (i = 1; i <= k; i++) {
      split(a[i], q, ":"); split(q[1], z, "/"); size = (sf6 == 1 && z[2] != "") ? z[2] : z[1]
      if (allow - fixed - size - 0.3 >= need || i == k) { print q[2]; exit }
    }
  }'
}
# INK2_DRAFT_W8 (default 1 whenever the profile drafts; 0 turns it off; SPEC= leaves it off): the draft model reads
# its largest weights as int8 with one scale per row, activations in bf16 (ink2/draftw8.py, and on the GB300 a Gluon
# kernel, ink2/draftw8g.py, for the row counts where the sweep found it faster than the Triton one): only the weights
# whose int8 product beats the bf16 one at every row count the profile drafts at (GB300 sweep 12-05, second window;
# kv_proj_ctx loses at every row count, o_proj at 128 rows): rtx-fast, long-rtx-fast and rtx (1-16 requests) qkv,
# gate_up, down, an int8 copy of the LM head for the base logits (the target keeps its bf16 head) and the fold; gb300
# (1-4 requests) those and o. INK2_DRAFT_W8_ONLY=<list> picks others from qkv_proj, kv_proj_ctx, o_proj,
# gate_up_proj, down_proj, head, fold (empty: all); INK2_DRAFT_W8_GLUON=0 keeps the Triton kernel for every call.
# Memory each converted weight frees: qkv 0.176, kv_proj_ctx 0.044, o 0.132, gate_up 0.791, down 0.396, the fold
# 0.048 GiB; the head copy takes 0.863 GiB. Measured 12-05 against INK2_DRAFT_W8=0 (v1.13, adjacent boots; 1.14's
# set: gate_up, head, fold, gb300 also down, the Triton kernel): rtx-fast decode steps/s +3.7 / +3.4 / +0.7 / +0.6% at
# 1 / 4 / 8 / 16 requests, unrelated conversations +0.4 / +2.4 / +2.2 / +1.4%; gb300 +3.3 / +2.2% steps/s at 1 / 4,
# conversations +2.7 / +4.3%, KV cache +1.4%. 1.15's rtx-fast set against 1.14's (adjacent boots, the Gluon kernel
# before its split-K fix): KV cache 3,150,429 -> 3,180,117 tokens, decode steps/s +1.0 / +0.4 / +0.7 / +0.6%; with
# the fix the sweep puts the draft step's products 73 / 73 / 112 / 152 / 155 us below 1.14's at 1 / 2 / 4 / 8 / 16
# requests. Drafts accepted per step by kind of text (code, chat, Chinese, math, prose) within noise.
if [ -n "${SPEC:-}" ]; then INK2_DRAFT_W8=${INK2_DRAFT_W8:-1}; else INK2_DRAFT_W8=0; fi
if [ "$INK2_DRAFT_W8" = 1 ] && [ -z "${INK2_DRAFT_W8_ONLY+set}" ]; then
  if [ "$PROFILE_NAME" = gb300 ]; then INK2_DRAFT_W8_ONLY=qkv_proj,o_proj,gate_up_proj,down_proj,head,fold
  else INK2_DRAFT_W8_ONLY=qkv_proj,gate_up_proj,down_proj,head,fold; fi
fi
export INK2_DRAFT_W8 ${INK2_DRAFT_W8_ONLY+INK2_DRAFT_W8_ONLY}
# INK2_DRAFT_FUSE (default 1 whenever the profile drafts; 0 turns it off; SPEC= leaves it off): the draft step's small
# kernels fused (ink2/draftfuse.py): its context step in 2 kernels besides its 5 products (37 kernels with them
# before), the block's embedding and layer 0's norm in one, each layer's q / k norm, RoPE, K / V store and output zero
# fill in one, the recurrent head's context in one and its step in one per sampled position (INK2_DRAFT_FUSE_MARKOV=0
# keeps the image's step), the fold's soft-cap in its epilogue. The context step and the per-layer kernel need the
# 8-bit KV cache (with KV_BITS=16 they keep the image's kernels). Measured 12-05 (rtx-fast with 1.15's int8 set,
# adjacent boots): the draft step's graph 866 -> 739 / 895 -> 775 / 974 -> 848 / 1,066 -> 915 us per step at 1 / 4 /
# 8 / 16 requests (144 -> 74 kernels at 1), unrelated conversations steps/s +3.0 / +1.1 / +1.5 / -0.6%; drafts
# accepted per step by kind within noise.
if [ -n "${SPEC:-}" ]; then INK2_DRAFT_FUSE=${INK2_DRAFT_FUSE:-1}; else INK2_DRAFT_FUSE=0; fi
export INK2_DRAFT_FUSE
PL=/ink2engine/placement
if [ -z "${INK2_PLACEMENT:-}" ]; then
  if [ "$PROFILE" = fast ]; then
    # the fast profile keeps FAST_DIR's set and the KV cache takes the rest: its experts that stay in Grace memory carry
    # 0.6% of the rows, so more of them in GPU memory buy little (12-02, 8-bit KV with 1,920 more: decode +0-2%, the
    # 128K cells equal, prompts +9%) and the context is worth more (1.68M tokens with 16 bits, 3.1M with 8). The smaller
    # sets serve a larger KV_STREAMS (long-rtx-fast with 16 bits)
    INK2_PLACEMENT=$(place_pick 22.93 27.33 1.74 2.82 2.25 16 1.439 2.160 0.35 "156.4/152.6:$FAST_DIR/$FAST_PLACEMENT 137.5/134.1:$PL/fast-dspark-count137.json 128.7/125.5:$PL/fast-dspark-count129.json 124.7/121.6:$PL/fast-dspark-count124.json")
  elif [ "${BAND4:-0}" = 1 ]; then
    INK2_PLACEMENT=$(place_pick 26.03 29.98 1.74 2.82 2.25 16 1.912 2.764 0.40 "201.8/198.0:$PL/band4-all-92-count198-dspark.json 199.6/195.9:$PL/band4-all-92-count196-dspark.json 196.7/193.0:$PL/band4-all-92-count193-dspark.json 193.5/189.9:$PL/band4-all-92-count190-dspark.json 191.4/187.8:$PL/band4-all-92-count188-dspark.json 187.4/183.9:$PL/band4-all-92-count184-dspark.json 185.2/181.8:$PL/band4-all-92-count182-dspark.json 183.4/180.0:$PL/band4-all-92-count180-dspark.json 179.1/175.8:$PL/band4-all-92-count176-dspark.json 177.2/174.0:$PL/band4-all-92-count174-dspark.json 171.6/168.5:$PL/band4-all-92-count172-dspark.json 168.4/165.4:$PL/band4-all-92-count168-dspark.json 163.9/160.9:$PL/band4-all-92-count164-dspark.json 153.8/151.0:$PL/band4-all-86-dspark.json 134.0/131.7:$PL/band4-all-92-count134-dspark.json 122.0/120.0:$PL/band4-all-92-count122-dspark.json")
  elif [ -n "${SPEC:-}" ]; then
    # gb300 with drafting (the default; SPEC= turns it off): the draft model's weights, graphs and buffers take about
    # 5.6 GiB more and its full-attention layer 12.5% more KV cache per token (12-02), so the rule picks a smaller set:
    # gen-count197-s16 (10,512 experts) with the 8-bit KV cache, gen-count177-s16 (9,440) with 16 bits
    INK2_PLACEMENT=$(place_pick 25.99 29.94 1.74 2.82 2.25 16 1.912 2.764 0.40 "208.8/204.9:$PL/gen-count209-s16.json 205.9/202.1:$PL/gen-count206-s16.json 204.8/201.1:$PL/gen-count205-s16.json 203.8/200.1:$PL/gen-count204-s16.json 201.9/198.3:$PL/gen-count202-s16.json 200.8/197.2:$PL/gen-count201-s16.json 199.8/196.2:$PL/gen-count200-s16.json 197.7/194.1:$PL/gen-count198-s16.json 197.0/193.4:$PL/gen-count197-s16.json 196.0/192.4:$PL/gen-count196-s16.json 193.8/190.3:$PL/gen-count194-s16.json 189.4/186.0:$PL/gen-count189-s16.json 187.9/184.4:$PL/gen-count188-s16.json 186.8/183.4:$PL/gen-count187-s16.json 183.9/180.6:$PL/gen-count184-s16.json 181.8/178.5:$PL/gen-count182-s16.json 180.4/177.2:$PL/gen-count180-s16.json 176.9/173.6:$PL/gen-count177-s16.json 175.8/172.6:$PL/gen-count176-s16.json 169.0/165.9:$PL/gen-count169-s16.json 166.1/163.1:$PL/gen-count167-s64.json 158.9/156.0:$PL/gen-count159-s64.json 153.8/151.0:$PL/gen-count154-s64.json 149.9/147.1:$PL/gen-count150-s16.json 138.6/136.0:$PL/gen-count138-s16.json")
  else
    INK2_PLACEMENT=$(place_pick 21.02 24.41 1.74 2.82 2.00 13 1.912 2.764 0.21 "208.8/204.9:$PL/gen-count209-s16.json 205.9/202.1:$PL/gen-count206-s16.json 204.8/201.1:$PL/gen-count205-s16.json 203.8/200.1:$PL/gen-count204-s16.json 201.9/198.3:$PL/gen-count202-s16.json 200.8/197.2:$PL/gen-count201-s16.json 199.8/196.2:$PL/gen-count200-s16.json 197.7/194.1:$PL/gen-count198-s16.json 197.0/193.4:$PL/gen-count197-s16.json 196.0/192.4:$PL/gen-count196-s16.json 193.8/190.3:$PL/gen-count194-s16.json 189.4/186.0:$PL/gen-count189-s16.json 187.9/184.4:$PL/gen-count188-s16.json 186.8/183.4:$PL/gen-count187-s16.json 183.9/180.6:$PL/gen-count184-s16.json 181.8/178.5:$PL/gen-count182-s16.json 180.4/177.2:$PL/gen-count180-s16.json 176.9/173.6:$PL/gen-count177-s16.json 175.8/172.6:$PL/gen-count176-s16.json 169.0/165.9:$PL/gen-count169-s16.json 166.1/163.1:$PL/gen-count167-s64.json 158.9/156.0:$PL/gen-count159-s64.json 153.8/151.0:$PL/gen-count154-s64.json 149.9/147.1:$PL/gen-count150-s16.json 138.6/136.0:$PL/gen-count138-s16.json")
  fi
fi
export INK2_PLACEMENT
# the image's fused short convolution + AttnRes mix at one GPU (ink2/convmix.py): two kernels per layer instead of four.
# It adds in another order than the separate kernels, and its result for a row depends on the batch. Against the
# separate kernels (12-03): the KL divergence from the 8-bit release within its noise (gb300 whole windows +0.0008,
# 32-token steps -0.0008; rtx 32-token steps -0.0007); rtx 2-4% faster at 1-16 requests, on lil's cells and on
# unrelated conversations alike. gb300 keeps the separate kernels by default: there lil's cells gain 2-6% at 1-8
# requests (none at 16), but unrelated conversations stay within their run-to-run spread (8 requests: 391-426 tok/s in
# three runs with it, 412-420 in two without), the request-order check with four streams gives 167-172/192 against
# 176-180, and 0.26 GiB less stays free under load (3.18 GiB in the 16 x 30K burst). INK2_CONVMIX=1 turns it on there.
if [ "$PROFILE_NAME" = gb300 ]; then export INK2_CONVMIX=${INK2_CONVMIX:-0}; else export INK2_CONVMIX=${INK2_CONVMIX:-1}; fi
# INK2_DRAFT_FP8=1: the DSpark drafter's dense layers in FP8 (ink2/draft8.py): 1.54 GiB more KV cache (+37K tokens in
# the fast profile) at the same step rate, but slightly fewer drafts accepted (about -2% tokens per second at 1 and 8
# requests, quick cells 11-28); speculative sampling keeps the model's own distribution. Off by default (with it on,
# INK2_DRAFT_W8 stays off).
export INK2_DRAFT_FP8=${INK2_DRAFT_FP8:-0}
# INK2_BAND_PEER (default: as INK2_MEGA, which it needs; profiles with an RTX band: fast, BAND4=1): the RTX band as
# one kernel per decode step that takes each layer's call by itself from a mailbox the routing kernel writes, instead
# of five launches per layer behind an event of the serving GPU (ink2/peer.py, rtx/peer.cuh). The same bits (prompt
# log-probabilities and greedy texts identical); about +7% decode steps at 1 request and +4% at 8 and 16 in the fast
# profile, +3 / +1 / +1% with BAND4=1. Nothing runs on the RTX between two steps; during a step it polls, which
# costs about 12 W there. Steps that vLLM captures in pieces (mixed batches) keep the launches per layer. 0: the
# launches per layer everywhere. INK2_BAND_PEER_MXFP8=0 keeps them for the exact band's MXFP8 layers only.
export INK2_BAND_PEER=${INK2_BAND_PEER:-$INK2_MEGA}
STATE=${STATE:-$E/state}

# The KV cache must hold at least one request of MAXLEN tokens: vLLM does not start otherwise, and kv_note says so in
# plain words. KV_STREAMS (default 1.04, so that 16 requests of 64K tokens also fit: 1,081,344 tokens): how many such
# requests the cache should hold. Below it `up` says so (with KV_STRICT=1 it stops the server): a machine with less
# free GPU memory than the placement assumes is then noticed at the start, not at the first long prompt.
KV_STREAMS=${KV_STREAMS:-1.04}
kv_note() {     # after a failed start: was it the KV cache?
  local l n
  l=$(docker logs $NAME 2>&1 | grep -E "To serve at least one request with the model's max seq len|No available memory for the cache blocks" | tail -1 || true)
  if [ -n "$l" ]; then
    log "the GPU has too little free memory for one request of $MAXLEN tokens: the experts kept in GPU memory, the prompt buffers and the KV cache of one full-length request do not fit together"
    n=$(echo "$l" | grep -oE 'estimated maximum model length is [0-9]+' | tr -dc 0-9 || true)
    if [ -n "$n" ]; then log "as it is, the longest request that fits has about $n tokens (MAXLEN=$n)"; fi
    log "check that nothing else uses the GB300 (nvidia-smi), or start with a smaller MAXLEN, a smaller MAXBT, or a placement that keeps fewer experts in GPU memory (INK2_PLACEMENT)"
  fi
}
kv_check() {    # after a start: the cache's size against KV_STREAMS requests of MAXLEN tokens
  local tok
  tok=$(docker logs $NAME 2>&1 | grep -oE 'KV cache size: [0-9,]+ tokens' | tail -1 | tr -dc 0-9 || true)
  if [ -z "$tok" ]; then log "KV cache size not found in the server's log: not checked"; return 0; fi
  log "KV cache: $tok tokens = $(awk -v t="$tok" -v m="$MAXLEN" 'BEGIN { printf "%.3f", t / m }') requests of $MAXLEN tokens"
  if awk -v t="$tok" -v m="$MAXLEN" -v k="$KV_STREAMS" 'BEGIN { exit !(t < k * m) }'; then
    log "note: that is below KV_STREAMS=$KV_STREAMS. The GPU has less free memory than this placement assumes (another process on the GB300? nvidia-smi shows it), or MAXBT, INK2_STAGE_GB or the placement take more than the defaults"
    if [ "${KV_STRICT:-0}" = 1 ]; then log "KV_STRICT=1: stopping the server"; down; return 1; fi
  fi
  return 0
}

up() {
  down
  mkdir -p $STATE/vllm $STATE/triton $STATE/flashinfer
  if [ -n "$PROFILE_ASKED" ] && [ "$PROFILE_ASKED" != "$PROFILE_NAME" ]; then log "profile: $PROFILE_ASKED is $PROFILE_NAME (the 1.4 names still work)"; fi
  log "starting: profile $PROFILE_NAME${SPEC:+ + speculative decoding}, ${KV_BITS}-bit KV cache, port $PORT, max model length $MAXLEN, placement ${INK2_PLACEMENT:-none (INK2_HOT ${INK2_HOT:-192})}"
  # every INK2_* variable of this shell goes into the container (below): all of them on one line, so a leftover one shows
  log "INK2 variables: $(env | grep "^INK2_[A-Z0-9_]*=" | sort | tr '\n' ' ')"
  # the KV cache's second home: its store is pinned host memory beside the experts kept in Grace memory (up to about
  # 170 GiB of them). Checked before the start: a server that cannot pin its memory dies late and unclearly.
  local kvh=() kvh_env=() fa4_env=()
  # INK2_FA4_CACHE=1 (default): FA4's compiled prompt-attention kernels kept in the state folder, so that a kernel a
  # request needed after one start is loaded after the next instead of compiled on the engine's thread. FA4 files them
  # under a fingerprint of its own sources, the CuTe DSL and tvm_ffi versions and the Python version, and each kernel
  # by its compile key; neither holds the GPU, the driver, the CUDA toolkit or this engine's code, so the folder's
  # name is a hash of the image, the driver and the GB300's compute capability and of ink2/ and sitecustomize.py:
  # another image, driver or engine tree starts a folder of its own
  if [ "${INK2_FA4_CACHE:-1}" = 1 ]; then
    local fa4_id
    fa4_id=$( { docker image inspect --format '{{.Id}}' "$IMG"
                nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader -i "$GB" 2>/dev/null
                cat "$E"/ink2/*.py "$E"/sitecustomize.py; } | sha256sum | cut -c1-16)
    mkdir -p "$STATE/vllm/fa4/$fa4_id"
    fa4_env=(-e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 -e "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/root/.cache/vllm/fa4/$fa4_id")
    log "FA4 kernels kept in the state folder (vllm/fa4/$fa4_id: $(find "$STATE/vllm/fa4/$fa4_id" -name '*.o' 2>/dev/null | wc -l) compiled so far)"
  fi
  if [ "$KV_HOST_GB" != 0 ]; then
    local avail need
    avail=$(awk '/MemAvailable/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
    need=$(( KV_HOST_GB + ${KV_HOST_RESERVE_GB:-200} ))
    if [ "$avail" -lt "$need" ]; then
      log "KV_HOST_GB=$KV_HOST_GB cannot start: it needs about $need GiB of available host memory ($KV_HOST_GB for the KV store, ${KV_HOST_RESERVE_GB:-200} for the experts kept in Grace memory and the server itself), and $avail GiB are available"
      log "start with a smaller KV_HOST_GB, or without it (the KV cache then lives in GPU memory only, as before)"
      return 1
    fi
    kvh=(--kv-offloading-size "$KV_HOST_GB" --kv-offloading-backend native)
    kvh_env=(-e VLLM_USE_SIMPLE_KV_OFFLOAD=1)
    log "KV host tier: $KV_HOST_GB GiB of Grace memory, about $(awk -v g="$KV_HOST_GB" -v b="$KV_BITS" 'BEGIN { printf "%.1f", g * 2^30 / (b == 8 ? 19008 : 36864) / 1e6 }')M tokens of conversations that left GPU memory ($avail GiB of host memory available)"
  fi
  # --ulimit core=0: a crash would otherwise write a core file as large as the pinned host memory (hundreds of GB)
  docker run -d --name $NAME --restart no $GPUS --ipc host --network host \
    --cap-add SYS_NICE --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 --ulimit core=0 \
    --security-opt label=disable \
    -v /data/hf:/data/hf:ro -v $E:/ink2engine:ro -e PYTHONPATH=/ink2engine ${DOCKER_EXTRA:-} \
    -v $STATE/vllm:/root/.cache/vllm -v $STATE/triton:/root/.triton -v $STATE/flashinfer:/root/.cache/flashinfer \
    $(env | grep -o "^INK2_[A-Z0-9_]*" | sed "s/^/-e /" | tr "\n" " ") \
    -e HF_HUB_OFFLINE=1 -e VLLM_LOGGING_LEVEL=INFO "${fa4_env[@]}" ${ALLOC_CONF:+-e PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF} "${kvh_env[@]}" \
    --entrypoint ${ENTRY:-vllm} $IMG ${ENTRY_ARGS:-} serve $MODEL --served-model-name inkling-2-small Inkling-2-Small inkling2 \
    --tensor-parallel-size 1 --max-model-len $MAXLEN --max-num-seqs ${MAXSEQS:-32} --max-num-batched-tokens $MAXBT \
    --gpu-memory-utilization $GPU_MEM_UTIL \
    --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
    ${SPEC:+--speculative-config "$SPEC"} "${kvh[@]}" ${EXTRA_ARGS:-} \
    --host 0.0.0.0 --port $PORT >/dev/null
  for i in $(seq 1 240); do
    st=$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null || echo missing)
    [ "$st" != running ] && { log "container $st"; docker logs --tail 40 $NAME 2>&1; kv_note; return 1; }
    if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ]; then
      log "ready on :$PORT after $((i*15)) s"; kv_check; return $?
    fi
    sleep 15
  done
  log "not ready after 60 min"; return 1
}

up
