// The band's persistent kernel: what a launch that serves many calls shares with the GPU that sends them.
// Included by rtx/moe3i.cu and rtx4/moe4i.cu (their kernels are at the end of each file); mega/route5.cu is the sender.
//
// Today's band is a chain of launches per call behind an event of the other GPU. A persistent kernel is launched once
// (ink2/peer.py: once per forward of the model) and then takes every call by itself:
//
//   serving GPU (mega/route5.cu)   every row block of the routing kernel writes its row into the layer's slot (as
//                                  before); a fence at system scope; its EARLY word in the MAILBOX (one mailbox for
//                                  all layers, pinned host memory), the first row block also the early head. This is
//                                  done while the routers still run. Once the picks are known: the routing weights
//                                  into the mailbox; a fence; then the eight ids, each id word carrying the call's
//                                  sequence number. The first row block also zeroes the slot's done word (before
//                                  that fence) and writes the head: sequence number, layer, rows
//   this kernel                    warp 0 of block 0 polls both heads, every row's early word and its id words in
//                                  one round over the link. Early head and early words carry the next sequence
//                                  number: the coming call's rows are in the slot, and the grid stages or rotates
//                                  them ahead of the call. Head and id words carry it: the call is complete, and
//                                  its weights are visible (the fences). Block 0 writes the ids into GPU memory and
//                                  releases the call to the grid: the rows if they were not early, the plan, gate /
//                                  up, the activation, down, the sum, each phase behind the one before through a
//                                  counting word, the fp32 partial written into the slot as the last phase produces
//                                  it; then the slot's done word is set (system scope), which the serving GPU's
//                                  kernel waits for before it reads the partial. Block 0 also fetches the weights
//                                  (needed by the activation only) and wipes the words it took
//   leaving                        a head with 0 rows; a head for a layer this launch cannot serve (not taken: the
//                                  next launch takes it); no call for idle_ns; a head past the next one (below)
//
// An id word or an early word is valid only with its head's sequence number, and a taken one is wiped before the done
// word: a word left from an earlier call can never pass for a new one. Sequence numbers whose low 23 bits are all
// zeros or all ones are skipped (a wiped word, a plain -1). The early words are an offer: a sender that never writes
// them, or writes them late, gets the rows staged when the call is taken.
//
// A call's head stays in the mailbox until its call is done (the sender waits for the done word before anything else).
// A leave's head is not waited for: when the next launch's first call follows closely, its head may replace the leave
// before this launch has seen it. So a head a few numbers past the next one tells this launch that it was asked to
// leave; it leaves without taking the call, which the next launch takes. A head from anywhere else stops the kernel.
//
// Every wait inside a call is bounded: a block that does not arrive within wait_ns stops the kernel with a trap
// (after a word in host memory has said where), never a silent stall. Waiting for the next call is bounded by the
// idle time, after which the kernel leaves; a call nobody takes then runs into the serving GPU's own bounded wait.
//
// Rules a persistent kernel has to keep (the launches per call get them for free):
//   - a block's own cache may hold what a location held in the last call. An acquire drops it: what another block
//     wrote is read only behind the acquire of the word that hands it over (then it may be cached again, as the
//     chain's kernels cache it); what the block polls is read past its cache; the slot and the mailbox past every
//     cache: the load policy PeerLd of each file;
//   - a block's writes, a block barrier, then one release by its thread 0 hand them over; the reader's thread 0
//     acquires, a block barrier follows, then every thread reads;
//   - counting words wrap by themselves and flags carry the call's number: nothing is reset between calls.
#pragma once
#include <cstdint>

namespace peer {

constexpr int LAYERS = 64;                 // layers a launch has a table entry for
constexpr int ROWS = 32;                   // rows of a call at most (the megakernel's limit)
constexpr int PICKS = ROWS * 8;            // ids and weights of a call
constexpr int PREF = 16;                   // experts remembered per layer (what the next call of the layer may use)
// the mailbox (host memory, 128-byte lines): the heads, the id words, the routing weights, the early words, the
// kernel's status words
constexpr int BOX_HEAD = 0;                // u64: sequence number << 32 | layer << 8 | rows (0 rows: leave)
constexpr int BOX_EHEAD = 8;               // u64, the same form: this call's rows are in the slot once every row's
                                           // early word carries the number
constexpr int BOX_IDS = 128;               // u32 [ROWS][8]: sequence number (low 23 bits) << 9 | id (511: not in the band)
constexpr int BOX_GAM = BOX_IDS + PICKS * 4;   // f32 [ROWS][8]
constexpr int BOX_EARLY = BOX_GAM + PICKS * 4; // u32 [ROWS]: the sequence number of the call whose row is in the slot
constexpr int BOX_STAT = BOX_EARLY + 128;      // u32 [4]: how the last launch ended; calls served; band experts of all
                                               // calls; those the layer's call before had used too
constexpr int BOX_BYTES = BOX_STAT + 128;
constexpr uint32_t NO_ID = 511u;
// the sequence number after s: + 1, skipping the numbers whose low 23 bits no id word may carry
__host__ __device__ constexpr uint32_t next_seq(uint32_t s)
{
    return ((s + 1u) & 0x7fffffu) == 0u ? s + 2u : (((s + 1u) & 0x7fffffu) == 0x7fffffu ? s + 3u : s + 1u);
}
__host__ __device__ constexpr uint32_t id_word(uint32_t seq, uint32_t id) { return (seq << 9) | (id & NO_ID); }
__host__ __device__ constexpr unsigned long long head_word(uint32_t seq, uint32_t layer, uint32_t rows)
{
    return ((unsigned long long) seq << 32) | (layer << 8) | rows;
}
// phases of a call (a flag and a counting word each); START: every block of a launch has read its starting state
enum { PH_START = 0, PH_ROWS, PH_A, PH_ACT, PH_B, PH_FIN, PH_N };
// why a launch ended (the status word's top bits); with TRAPPED the next bits say where
enum { LEFT_ASKED = 1, LEFT_OTHER = 2, LEFT_IDLE = 3, LEFT_PASSED = 4, TRAPPED = 8 };
// where a wait gave up (AT_TAG: a head whose sequence number is neither the last call's nor one of the next few)
enum { AT_START = 1, AT_GAM, AT_ROWS, AT_A, AT_ACT, AT_B, AT_TAG };

// the call word (device memory): a count of the words released so far (calls and leaves; kept across launches),
// layer, rows (0: leave)
__host__ __device__ constexpr uint32_t call_word(uint32_t calls, uint32_t layer, uint32_t rows) { return (calls << 14) | (layer << 7) | rows; }
__host__ __device__ constexpr uint32_t call_count(uint32_t w) { return w >> 14; }
__host__ __device__ constexpr uint32_t call_layer(uint32_t w) { return (w >> 7) & 0x7fu; }
__host__ __device__ constexpr uint32_t call_rows(uint32_t w) { return w & 0x7fu; }
constexpr uint32_t CALL_MASK = (1u << 18) - 1u;   // flags compare the call count modulo 2^18

// a word many blocks poll or count on has a 128-byte line to itself
struct alignas(128) Line
{
    uint32_t v;
    uint32_t pad[31];
};
struct Work                  // device memory, zero before the first launch
{
    Line call;               // the call word (the call's ids are in ids_r when it is released)
    Line pre;                // v: sequence number of the call whose rows may be staged ahead of it; pad[0]: its
                             // layer << 7 | rows
    Line gam;                // the call whose routing weights are in gam_r
    Line arr[PH_N];          // blocks that have reached the end of a phase (wraps at the grid size)
    Line flag[PH_N];         // the call whose phase is complete (START: a count of launches)
    uint32_t seq;            // block 0: sequence number of the last head taken (kept across launches)
    uint32_t served;         // block 0: calls served by all launches
    uint32_t experts, hits;  // block 0: band experts of all calls; those the layer's call before had used too
    uint32_t pad[28];
    // What a layer's last call used, and which layer came after it: while the kernel waits for the next call, the
    // weights that call will probably read are pulled into the GPU's cache (block 0 writes, the others read)
    unsigned char last[LAYERS][PREF];   // the first PREF band experts of the layer's last call
    unsigned char last_n[LAYERS];       // how many
    unsigned char next[LAYERS];         // 1 + the layer whose call followed this layer's last time (0: not known)
    unsigned char first, pad2[63];      // 1 + the layer of the last launch's first call (0: not known)
    int ids_r[PICKS];        // the call's ids and routing weights, taken from the mailbox by block 0
    float gam_r[PICKS];
#ifdef PEER_STAMPS           // (a measurement build: the clock at eight points of each of the last 64 calls)
    unsigned long long stamps[64][8];
#endif
};
// -DPEER_STAMPS: 0 the call released (its ids in GPU memory), 1 the weights fetched, 2 the rows complete, 3 gate / up
// complete, 4 the activation complete, 5 down complete, 6 block 0's part of the partial written and fenced, 7 the done
// word set (by the block that arrived last); points 0-6 are block 0's clock readings
#ifdef PEER_STAMPS
#define PEER_STAMP(W, k, call, lead) \
    do { if ((lead) && threadIdx.x == 0) (W)->stamps[(call) & 63u][k] = peer::clock_ns(); } while (0)
#else
#define PEER_STAMP(W, k, call, lead) do { } while (0)
#endif

#ifdef __CUDACC__
__device__ __forceinline__ unsigned long long clock_ns()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long ld_acq_sys64(const void* p)
{
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// words of the slot and the mailbox (host memory, written by the other GPU)
__device__ __forceinline__ unsigned long long ld_sys64(const void* p)
{
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_sys(const void* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_sys16(const void* p)
{
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_sys(uint32_t* p, uint32_t v)
{
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ uint32_t ld_acq_gpu(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// a word another block will change: read past this block's own cache, without the acquire (while polling)
__device__ __forceinline__ uint32_t ld_gpu(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel_gpu(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
// old = *p; *p = old >= lim ? 0 : old + 1: a counter that is back at zero after lim + 1 arrivals
__device__ __forceinline__ uint32_t atom_inc(uint32_t* p, uint32_t lim)
{
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(lim) : "memory");
    return old;
}

struct Ctl
{
    Work* W;
    char* box;                         // the mailbox
    unsigned long long wait_ns;        // bound of every wait inside a call
    uint32_t grid;
};
// a wait that cannot end: say where (host memory), then stop the kernel
__device__ __forceinline__ void stop(const Ctl& c, uint32_t where)
{
    st_rel_sys((uint32_t*) (c.box + BOX_STAT), ((uint32_t) TRAPPED << 28) | (where << 20) | (blockIdx.x & 0xfffffu));
    asm volatile("trap;" ::: "memory");
}
// one thread: until *f == want. The polls are plain reads of the shared cache; the acquire (which also drops this
// SM's own cached copies of everything else) is done once, when the word has arrived
__device__ __forceinline__ void wait_flag(const Ctl& c, const uint32_t* f, uint32_t want, uint32_t where)
{
    if (ld_gpu(f) != want)
    {
        const unsigned long long t0 = clock_ns();
        for (uint32_t n = 1; ld_gpu(f) != want; ++n)
            if ((n & 255u) == 0u && clock_ns() - t0 > c.wait_ns) stop(c, where);
    }
    (void) ld_acq_gpu(f);
}
// every thread of a block: the block has finished phase ph of call `call` (its writes are handed over by thread 0's
// release); the block that arrives last sets the phase's flag
__device__ __forceinline__ void arrive(const Ctl& c, int ph, uint32_t call)
{
    __syncthreads();
#ifdef PEER_TEST_STALL       // (a test build: block 1 never reports the end of the activation; the others' wait stops)
    if (ph == PH_ACT && blockIdx.x == 1) return;
#endif
    if (threadIdx.x == 0 && atom_inc(&c.W->arr[ph].v, c.grid - 1u) == c.grid - 1u) st_rel_gpu(&c.W->flag[ph].v, call);
}
// every thread of a block: until the word says `want`
__device__ __forceinline__ void await_word(const Ctl& c, const uint32_t* f, uint32_t want, uint32_t where)
{
    if (threadIdx.x == 0) wait_flag(c, f, want, where);
    __syncthreads();
}
// every thread of a block: until every block has finished phase ph of call `call`
__device__ __forceinline__ void await(const Ctl& c, int ph, uint32_t call, uint32_t where)
{
    await_word(c, &c.W->flag[ph].v, call, where);
}

// Thread 0 of a block, after the block's barrier behind its part of the partial: that part is in host memory before the
// block counts itself (a fence at system scope; wrote: the block had a part), and the block that arrives last sets the
// slot's done word
__device__ __forceinline__ void finish(const Ctl& c, uint32_t* done, bool wrote, uint32_t call)
{
    if (wrote) fence_sys();
    PEER_STAMP(c.W, 6, call, blockIdx.x == 0);
    if (atom_inc(&c.W->arr[PH_FIN].v, c.grid - 1u) == c.grid - 1u)
    {
        st_rel_sys(done, 1u);
        PEER_STAMP(c.W, 7, call, true);
    }
}

// One thread of a launch's block: when it starts. Returns the calls released before this launch (the base of its call
// numbers). Block 0 goes on only when every block of the grid has done this: no block can then miss the first call,
// and a launch whose grid does not fit the GPU at once stops here instead of stalling in the first call.
__device__ __forceinline__ uint32_t start(const Ctl& c)
{
    // (no early word of an earlier launch can pass for one of this launch, however many calls lie between them)
    if (blockIdx.x == 0) st_rel_gpu(&c.W->pre.v, 0u);
    const uint32_t calls = call_count(ld_acq_gpu(&c.W->call.v));
    const uint32_t launches = ld_acq_gpu(&c.W->flag[PH_START].v);
    if (atom_inc(&c.W->arr[PH_START].v, c.grid - 1u) == c.grid - 1u) st_rel_gpu(&c.W->flag[PH_START].v, launches + 1u);
    if (blockIdx.x == 0) wait_flag(c, &c.W->flag[PH_START].v, launches + 1u, AT_START);
    return calls;
}
// Block 0, every lane of warp 0: the next thing for the grid. One round over the link reads both heads (lane 0) and
// every row's early word and eight id words (lane = row).
//   - head and all id words of its rows carry the next sequence number: the call. Its ids go into GPU memory (ids_r)
//     and the call word to release is returned; rows 0: this launch leaves (`why` says why);
//   - else, early head and all early words of its rows carry it: the coming call's rows are in the slot. The word is
//     returned with early = true, once per call (pre: the number this was done for), if early_ok(layer);
//   - serves(layer): this launch has the layer's band. A head a few numbers past the next one: this launch's leave was
//     replaced by the next launch's call (the header of this file): it leaves. Any other head stops the kernel.
template <typename Serves, typename EarlyOk>
__device__ __forceinline__ uint32_t next_call(const Ctl& c, uint32_t& seq, uint32_t& pre, uint32_t calls,
                                              unsigned long long idle_ns, uint32_t& why, bool& early, Serves serves,
                                              EarlyOk early_ok)
{
    const int lane = threadIdx.x & 31;
    const uint32_t leave = call_word((calls + 1u) & CALL_MASK, 0u, 0u), nxt = next_seq(seq);
    const char* ids = c.box + BOX_IDS + lane * 32;
    const unsigned long long t0 = clock_ns();
    early = false;
    for (uint32_t n = 1;; ++n)
    {
        unsigned long long h = 0ull, eh = 0ull;
        if (lane == 0)
        {
            h = ld_acq_sys64(c.box + BOX_HEAD);
            eh = ld_sys64(c.box + BOX_EHEAD);
        }
        const uint4 a = ld_sys16(ids), b = ld_sys16(ids + 16);
        const uint32_t ew = ld_sys(c.box + BOX_EARLY + lane * 4);
        h = __shfl_sync(0xffffffffu, h, 0);
        eh = __shfl_sync(0xffffffffu, eh, 0);
        const uint32_t s = (uint32_t) (h >> 32);
        if (s == nxt)
        {
            const uint32_t rows = (uint32_t) h & 0xffu, layer = ((uint32_t) h >> 8) & 0xffu;
            if (rows == 0u) { seq = s; why = LEFT_ASKED; return leave; }
            if (rows > (uint32_t) ROWS || layer >= (uint32_t) LAYERS || !serves((int) layer)) { why = LEFT_OTHER; return leave; }
            const uint32_t want = s & 0x7fffffu;
            const bool mine = (a.x >> 9) == want && (a.y >> 9) == want && (a.z >> 9) == want && (a.w >> 9) == want
                              && (b.x >> 9) == want && (b.y >> 9) == want && (b.z >> 9) == want && (b.w >> 9) == want;
            if (__all_sync(0xffffffffu, lane >= (int) rows || mine))
            {
                if (lane < (int) rows)
                {
                    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    #pragma unroll
                    for (int k = 0; k < 8; ++k)
                        c.W->ids_r[lane * 8 + k] = (w[k] & NO_ID) == NO_ID ? -1 : (int) (w[k] & NO_ID);
                }
                if (lane == 0) ++c.W->served;
                seq = s;
                return call_word((calls + 1u) & CALL_MASK, layer, rows);
            }
        }
        else if (s != seq)
        {
            bool passed = false;
            uint32_t q = nxt;
            for (int k = 0; k < 4 && !passed; ++k)
            {
                q = next_seq(q);
                passed = s == q;
            }
            if (passed) { seq = nxt; why = LEFT_PASSED; return leave; }
            if (lane == 0) stop(c, AT_TAG);
        }
        if ((uint32_t) (eh >> 32) == nxt && pre != nxt)
        {
            const uint32_t rows = (uint32_t) eh & 0xffu, layer = ((uint32_t) eh >> 8) & 0xffu;
            if (rows != 0u && rows <= (uint32_t) ROWS && layer < (uint32_t) LAYERS && serves((int) layer)
                && early_ok((int) layer) && __all_sync(0xffffffffu, lane >= (int) rows || ew == nxt))
            {
                pre = nxt;
                early = true;
                return call_word((calls + 1u) & CALL_MASK, layer, rows);
            }
        }
        bool late = false;
        if (lane == 0 && (n & 15u) == 0u && idle_ns != 0ull) late = clock_ns() - t0 > idle_ns;
        if (__shfl_sync(0xffffffffu, (int) late, 0)) { why = LEFT_IDLE; return leave; }
    }
}
// Block 0, lane 0 of warp 0: what next_call returned goes to the grid (a call's ids are in GPU memory: the release
// hands them over)
__device__ __forceinline__ void release(const Ctl& c, uint32_t w, bool early, uint32_t seq_next)
{
    if (!early) { st_rel_gpu(&c.W->call.v, w); return; }
    c.W->pre.pad[0] = w & 0x3fffu;
    st_rel_gpu(&c.W->pre.v, seq_next);
}
// Block 0, every thread, right after a call's release: the routing weights from the mailbox into GPU memory (the
// activation needs them), and the id words and early words taken are wiped (in host memory before the call's done
// word: finish())
__device__ __forceinline__ void take_weights(const Ctl& c, int rows, uint32_t call)
{
    for (int i = threadIdx.x; i < rows * 8; i += blockDim.x)
    {
        c.W->gam_r[i] = __uint_as_float(ld_sys(c.box + BOX_GAM + i * 4));
        st_sys((uint32_t*) (c.box + BOX_IDS + i * 4), 0u);
        if (i < rows) st_sys((uint32_t*) (c.box + BOX_EARLY + i * 4), 0u);
    }
    __syncthreads();
    if (threadIdx.x == 0) st_rel_gpu(&c.W->gam.v, call);
}
// Block 0, one thread, when the launch leaves
__device__ __forceinline__ void leave(const Ctl& c, uint32_t seq, uint32_t why)
{
    c.W->seq = seq;
    const uint32_t served = c.W->served;
    uint32_t* stat = (uint32_t*) (c.box + BOX_STAT);
    st_sys(stat + 1, served);
    st_sys(stat + 2, c.W->experts);
    st_sys(stat + 3, c.W->hits);
    st_rel_sys(stat, (why << 28) | (served & 0x0fffffffu));
}
// Block 0, one thread, when a call's plan is known: ve(v) is the band expert of the plan's group v (nv groups, sorted
// by expert). Counts how many of the call's experts the layer's call before had used too, then remembers the first
// PREF of them for the layer's next call, and which layer followed which (prev: the layer of the call before in this
// launch, LAYERS at its first call).
template <typename Ve>
__device__ __forceinline__ void remember(Work* W, int layer, int prev, int nv, Ve ve)
{
    const int was = W->last_n[layer];
    int hits = 0, total = 0, before = -1;
    for (int v = 0; v < nv; ++v)
    {
        const int e = ve(v);
        if (e == before) continue;
        before = e;
        ++total;
        for (int j = 0; j < was; ++j) hits += W->last[layer][j] == e;
    }
    W->experts += (uint32_t) total;
    W->hits += (uint32_t) hits;
    int n = 0;
    before = -1;
    for (int v = 0; v < nv && n < PREF; ++v)
    {
        const int e = ve(v);
        if (e == before) continue;
        before = e;
        W->last[layer][n++] = (unsigned char) e;
    }
    W->last_n[layer] = (unsigned char) n;
    if (prev < LAYERS) W->next[prev] = (unsigned char) (layer + 1);
    else W->first = (unsigned char) (layer + 1);
}
// a piece of a weight tensor into the GPU's second-level cache (a hint: nothing waits for it, no result depends on it)
__device__ __forceinline__ void pull(const void* p, uint32_t bytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
// One thread of every other block: the next word of block 0. The call word (early = false), or, when this block has
// not staged the coming call's rows yet (staged = false) and block 0 has released them, that word (early = true);
// seq_next: the coming call's sequence number (a launch's calls carry consecutive numbers)
__device__ __forceinline__ uint32_t next_word(const Ctl& c, uint32_t calls, uint32_t seq_next, bool staged, bool& early)
{
    const uint32_t want = (calls + 1u) & CALL_MASK;
    for (;;)
    {
        if (call_count(ld_gpu(&c.W->call.v)) == want)
        {
            early = false;
            return ld_acq_gpu(&c.W->call.v);
        }
        if (!staged && ld_gpu(&c.W->pre.v) == seq_next && ld_acq_gpu(&c.W->pre.v) == seq_next)
        {
            early = true;
            return (want << 14) | (c.W->pre.pad[0] & 0x3fffu);
        }
    }
}
#endif

}  // namespace peer
