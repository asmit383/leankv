// decode_mega.cu -- one Mistral-7B decode step (32 layers, final norm, lm_head, argmax) in one
// persistent launch, batch 1, W4A8.  Design and budget: docs/b300-1400.md.
//
// One block per SM: CWARPS consumer warps and one producer warp.  The producer claims a phase's
// weight chunks from a shared counter (several claims in flight) and copies each claimed chunk
// into a ring of RING shared-memory slots, one mbarrier pair per slot, the slot's tag beside it:
// (phase, chunk index).  It never waits on an activation and moves straight on to the next phase
// when a phase's counter runs out, so an SM that streams faster takes more chunks and every phase
// ends within about one chunk of its last byte on every SM.  On sm_90+ a slot is one TMA bulk copy;
// on sm_80/86 the warp issues 16-byte cp.async and arrives with cp.async.mbarrier.arrive, so the
// same kernel runs on an RTX 3090 for correctness.
//
// Consumer warp w takes slots w, w + CWARPS, w + 2 CWARPS, ... of the ring's sequence and does a
// whole chunk alone: all its rows, reduced inside the warp, written by lane 0.  A slot tagged with
// a later phase ends the warp's current phase (the slot stays for that phase).  One warp per chunk
// keeps the per-chunk synchronisation (one mbarrier wait, one arrival, one warp reduction) small
// next to the chunk's arithmetic; a hand-off wait never stops the weight stream, only a full ring.
//
// Per layer (8 SM groups, one per KV head; spare SMs when the SM count is not a multiple of 8):
//   QKV     group g: the 768 rows of KV head g (4 q heads, k, v) after RMSNorm, written raw
//   attn    group g: positions split over the first n_split SMs of the group, RoPE applied as q
//           and the new k are read; the split holding the current position writes its K/V row;
//           the last split to arrive combines the partials and publishes 512 attention outputs
//   o_proj  every SM: rows of o_proj + residual -> h1                    (waits 8 groups)
//   gate/up every SM: RMSNorm, rows of gate and up, SiLU(gate)*up -> act (waits all o rows)
//   down    every SM: rows of down + residual -> h0                       (waits all of act)
// then the final RMSNorm, lm_head rows (fp16 weights, fp32 logits) and a last-arriver argmax.
// Which SM computes a chunk changes from run to run; what it computes does not (a chunk is
// reduced inside one warp in a fixed order), so results stay bit-identical.
//
// Arithmetic is the production W4A8 (sparse_int4_ext_wave64_direct.cu): int4 weights with an
// fp16 scale per 128 inputs, offset binary (n - 8); activations quantized to int8 per 64 inputs
// with s = max|x| / 127; sum((n - 8) q) = dp4a(n, q) - 8 sum(q).  RMSNorm, RoPE, residual adds
// and SiLU(gate)*up round where the Hugging Face fp16 graph rounds.
//
// Hand-offs: counters on separate 128-byte lines count the chunks done per phase (or arrivals);
// a warp publishes its chunks with one release add by lane 0, the only lane that stores them; a
// wait is an ld.acquire poll by one thread and a consumer barrier; hand-off data is read with
// ld.global.cg.  The done counters only grow: a launch reads the generation `gen` (advanced by the
// last block at the end) and waits for gen-relative values.  The claim counters start from 0:
// block 0 resets a layer's two layers later, when no claim on it can still be in flight.
//
// Deadlock freedom: grid = SM count, one block per SM (shared memory > half the SM), launched
// cooperatively, so every block is resident; each block walks the acyclic phase graph in order.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int HID = 4096, FF = 14336, NLAYER = 32, KVH = 8, HD = 128, QPG = 4, GROUP_ROWS = 768;
#ifndef MEGA_CWARPS
#define MEGA_CWARPS 8
#endif
constexpr int CWARPS = MEGA_CWARPS, CTHREADS = 32 * CWARPS, THREADS = CTHREADS + 32;
static_assert(CWARPS % 4 == 0 && CWARPS <= 16, "4, 8, 12 or 16 consumer warps");
constexpr int AW = CWARPS < 8 ? CWARPS : 8;   // warps that attend
// 16-value units of a 4096-wide vector per consumer thread (threads past unit 255 idle)
constexpr int SU = CTHREADS >= 256 ? 1 : 256 / CTHREADS;
static_assert(SU * CTHREADS >= 256, "staging covers 4096 values");
// chunk = one ring slot's content
constexpr int CH_A = 16896;   // 8 rows x 4096 int4 (16384 B) + scales [8 rows][32] fp16 (512 B, order below)
constexpr int CH_D = 14784;   // 2 rows x 14336 int4 (14336 B) + scales [2 rows][112 groups] fp16 (448 B)
constexpr int CH_H = 16384;   // 2 rows x 4096 fp16
constexpr int SLOT = 16896;
#ifndef RING
#define RING 11
#endif
// a warp that has finished a phase holds its next slot (tagged with a later phase) until every
// warp is done; with RING <= CWARPS those held slots could fill the ring and stop the rest
static_assert(RING > CWARPS, "the ring must be deeper than the consumer warp count");
constexpr int MAXG = 32;          // most SMs per group
constexpr int PART = HD + 2;      // one head's attention partial: acc[128], max, sum
// staging: int8 activations xq (<= 14336 B) at 0 and their scales xs (<= 896 B) at 14336, or the
// head's normed input (8 KB fp16) at 0; the phase's residual (8 KB) at RES_OFF; or the attention
// scratch (16640 B) at 0
constexpr int UNION_BYTES = 24576, RES_OFF = 16384;
constexpr int OFF_U = RING * SLOT;
constexpr int OFF_MISC = OFF_U + UNION_BYTES;   // 128 words
constexpr int OFF_BAR = OFF_MISC + 512;         // full[RING], empty[RING]
constexpr int SMEM = OFF_BAR + 16 * RING;
static_assert(SLOT % 128 == 0 && CH_D <= SLOT && CH_H <= SLOT, "slot size");
static_assert(8 * 4 * PART * 4 <= UNION_BYTES && 14336 + 896 <= RES_OFF && RES_OFF + 2 * HID <= UNION_BYTES, "union");
static_assert(RING <= 24, "slot tags");

// weight stream: [layer][group][96] QKV chunks, [layer][512] o, [layer][3584] gate/up, [layer][2048]
// down, [vocab / 2] head
constexpr int N_QKV = 96, N_O = 512, N_GU = 3584, N_D = 2048;
constexpr size_t W_QKV = 0;
constexpr size_t W_O = W_QKV + static_cast<size_t>(NLAYER) * KVH * N_QKV * CH_A;
constexpr size_t W_GU = W_O + static_cast<size_t>(NLAYER) * N_O * CH_A;
constexpr size_t W_D = W_GU + static_cast<size_t>(NLAYER) * N_GU * CH_A;
constexpr size_t W_H = W_D + static_cast<size_t>(NLAYER) * N_D * CH_D;
constexpr int CLAIMS = 4;   // claims in flight per producer
// slot tags: phase << 20 | chunk index; phase 4 l + kind (QKV, o, gate/up, down), the head, the end
constexpr int TAG_SHIFT = 20, PH_HEAD = 4 * NLAYER, PH_END = PH_HEAD + 1;

// counters: chunks done (QKV per group, o, gate/up, down), attention arrivals per group, groups
// done with attention, blocks done with the head, the generation, and one claim counter per
// (layer, phase) and for the head
enum { C_QKV = 0, C_ATT = 8, C_AO = 16, C_O, C_GU, C_D, C_HEAD, C_GEN, CL_H, CL_LAYER, NCTR = CL_LAYER + NLAYER * 11 };
constexpr int CSTRIDE = 32;   // counters 128 bytes apart
// MEGA_TRACE builds: per SM, globaltimer at 13 points per layer (11 phase points; 11: o released),
// the head's wait and end, the producer's slot-wait time per layer [TR_STALL + l], and warp 0's
// slot waits [TR_WAIT + kind] and compute time [TR_BUSY + kind] per phase kind (QKV, o, gate/up,
// down, head)
constexpr int TR_EV = 13, TR_HEAD = NLAYER * TR_EV, TR_STALL = 420, TR_PEND = 460, TR_WAIT = 461, TR_BUSY = 466,
              TRACE_STRIDE = 480;

struct Params {
    const uint8_t* stream;     // the weight chunks at W_QKV, W_O, W_GU, W_D, W_H
    const int* sched_sm;       // [nsm][8]: group, index in group
    const half* embed;         // [vocab][4096]
    const half* norm1;         // [NLAYER][4096]
    const half* norm2;         // [NLAYER][4096]
    const half* normf;         // [4096]
    const half* cosv;          // [capacity][128]
    const half* sinv;
    const long long* kptr;     // [NLAYER] K cache [8][capacity][128] fp16
    const long long* vptr;
    half* h0;                  // [4096] layer input/output
    half* h1;                  // [4096] after attention
    half* qkv;                 // [8][768] QKV rows of each group, before RoPE
    half* attn;                // [4096] attention output
    half* act;                 // [14336] SiLU(gate) * up
    float* part;               // [8][MAXG][4][PART]
    float* logits;             // [vocab]
    float* argval;             // [nsm]
    int* argidx;               // [nsm]
    unsigned* ctr;             // [NCTR * CSTRIDE]
    const long long* token_in;
    const long long* pos_in;
    long long* token_out;      // greedy: next token (nullptr: logits only)
    long long* pos_out;        // greedy: position + 1
    int nsm, vocab, capacity, gsize, write_logits;
    float eps;
    unsigned long long* trace;   // [nsm][TRACE_STRIDE] in MEGA_TRACE builds
};

// ---- primitives ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#ifdef MEGA_TRACE
#define TRACE(slot)                                                                               \
    do {                                                                                          \
        if (t == 0) p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + (slot)] = gtime();           \
    } while (0)
#else
#define TRACE(slot) \
    do {            \
    } while (0)
#endif

__device__ __forceinline__ unsigned saddr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, %0;" ::"n"(CTHREADS) : "memory"); }

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// every consumer waits until *p reaches target: one thread polls, the barrier passes it on.
// MEGA_NOWAIT (diagnostic, wrong results): no waiting, so a step's time is its weight stream
// and arithmetic alone.
__device__ __forceinline__ void wait_all(const unsigned* p, unsigned target) {
#ifndef MEGA_NOWAIT
    if (threadIdx.x == 0)
        while (static_cast<int>(ld_acquire(p) - target) < 0) {
        }
#endif
    cbar();
}
// this warp's chunks of the phase are published: lane 0 made every store of them
__device__ __forceinline__ void warp_arrive(unsigned* p, unsigned n, int lane) {
    __syncwarp();
    if (lane == 0 && n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(n) : "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(saddr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n\t.reg .pred p;\n"
        "MBAR_WAIT_%=:\n\t"
        "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n\t"
        "@!p bra MBAR_WAIT_%=;\n\t}" ::"r"(saddr(b)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}" ::"r"(saddr(b)) : "memory");
}

// unsigned weight bytes . signed activation bytes
__device__ __forceinline__ int dp4(unsigned w, unsigned x, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(w), "r"(x), "r"(c));
    return d;
}
constexpr unsigned NIB = 0x0F0F0F0Fu, HIB = 0xF0F0F0F0u;
// sum of 4 signed bytes x 4 words
__device__ __forceinline__ int qsum(const uint4& q) {
    int s = __dp4a(static_cast<int>(q.x), 0x01010101, 0);
    s = __dp4a(static_cast<int>(q.y), 0x01010101, s);
    s = __dp4a(static_cast<int>(q.z), 0x01010101, s);
    return __dp4a(static_cast<int>(q.w), 0x01010101, s);
}

// one lane's activations for 4096-wide chunks: units i < 4 of 32 values, K [32 lane + 1024 i, + 32)
struct ActA {
    uint4 q[8];   // unit i: q[2 i] = K +0..15, q[2 i + 1] = K +16..31
    float as[4];
    int qs8[4];
};

// A word holds K [8i, 8i + 8): low nibbles K 8i..8i+3, high nibbles 8i+4..8i+7.  The high
// nibbles are taken in place (16 n) and their sum shifted down once: exact.
__device__ __forceinline__ int dot16(unsigned w0, unsigned w1, const uint4& x, int qs8) {
    int lo = dp4(w0 & NIB, x.x, 0), hi = dp4(w0 & HIB, x.y, 0);
    lo = dp4(w1 & NIB, x.z, lo);
    hi = dp4(w1 & HIB, x.w, hi);
    return lo + (hi >> 4) - qs8;
}
__device__ __forceinline__ int dot32(const uint4& w, const uint4& x0, const uint4& x1, int qs8) {
    int lo = dp4(w.x & NIB, x0.x, 0), hi = dp4(w.x & HIB, x0.y, 0);
    lo = dp4(w.y & NIB, x0.z, lo);
    hi = dp4(w.y & HIB, x0.w, hi);
    lo = dp4(w.z & NIB, x1.x, lo);
    hi = dp4(w.z & HIB, x1.y, hi);
    lo = dp4(w.w & NIB, x1.z, lo);
    hi = dp4(w.w & HIB, x1.w, hi);
    return lo + (hi >> 4) - qs8;
}

// 16 values of the four lanes 4s..4s+3, one 64-value split, to int8 (every lane of the warp
// must be here); returns the words and the split's scale
__device__ __forceinline__ uint4 quant16(const float (&y)[16], float& scale) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(y[j]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    scale = m / 127.f;
    const float iv = m > 0.f ? 127.f / m : 0.f;
    unsigned q[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        unsigned word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int v = min(127, max(-127, __float2int_rn(y[4 * w + b] * iv)));
            word |= static_cast<unsigned>(v & 0xFF) << (8 * b);
        }
        q[w] = word;
    }
    return make_uint4(q[0], q[1], q[2], q[3]);
}

__device__ __forceinline__ void unpack8(const uint4& r, float* x) {
    const half* h = reinterpret_cast<const half*>(&r);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = __half2float(h[j]);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum over the consumer threads (ss: CWARPS floats of shared memory)
__device__ __forceinline__ float block_sum(float v, float* ss, int warp, int lane) {
    v = warp_sum(v);
    if (lane == 0) ss[warp] = v;
    cbar();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < CWARPS; ++w) total += ss[w];
    return total;
}

// LlamaRMSNorm in fp16: fp16(fp16(x * inv) * weight), inv as PyTorch's one fp32 rsqrt
__device__ __forceinline__ float rms_inv(float sumsq, float eps) {
    return static_cast<float>(1.0 / sqrt(static_cast<double>(sumsq * (1.f / HID) + eps)));
}
__device__ __forceinline__ float rms_apply(float x, float inv, half w) {
    return __half2float(__hmul(__float2half_rn(x * inv), w));
}

// ---- staging: a phase's input vector into int8 activations --------------------------------
// Unit u < 256 of 16 values, K [16 u, 16 u + 16), is quantized by thread u mod CTHREADS into
// shared memory; then lane l of every warp takes K [32 l + 1024 i, + 32), i < 4 (the K a lane
// reads in every 4096-wide chunk).
template <bool NORM>
__device__ __forceinline__ void stage_a(const half* src, const half* nw, float eps, float* ss, uint8_t* xq, float* xs,
                                        ActA& a, int t, int warp, int lane) {
    float x[SU][16];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < SU; ++k) {
        const int u = t + CTHREADS * k;
        if (u < 256) {   // warp-uniform
            unpack8(__ldcg(reinterpret_cast<const uint4*>(src + 16 * u)), x[k]);
            unpack8(__ldcg(reinterpret_cast<const uint4*>(src + 16 * u + 8)), x[k] + 8);
            if (NORM)
#pragma unroll
                for (int j = 0; j < 16; ++j) s += x[k][j] * x[k][j];
        }
    }
    if (NORM) {
        const float inv = rms_inv(block_sum(s, ss, warp, lane), eps);
#pragma unroll
        for (int k = 0; k < SU; ++k) {
            const int u = t + CTHREADS * k;
            if (u < 256) {
                const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(nw + 16 * u));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(nw + 16 * u + 8));
                const half* hw0 = reinterpret_cast<const half*>(&w0);
                const half* hw1 = reinterpret_cast<const half*>(&w1);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    x[k][j] = rms_apply(x[k][j], inv, hw0[j]);
                    x[k][j + 8] = rms_apply(x[k][j + 8], inv, hw1[j]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < SU; ++k) {
        const int u = t + CTHREADS * k;
        if (u < 256) {
            float scale;
            *reinterpret_cast<uint4*>(xq + 16 * u) = quant16(x[k], scale);
            if ((lane & 3) == 0) xs[u >> 2] = scale;
        }
    }
    cbar();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 32 * lane + 1024 * i;
        a.q[2 * i] = *reinterpret_cast<const uint4*>(xq + k);
        a.q[2 * i + 1] = *reinterpret_cast<const uint4*>(xq + k + 16);
        a.as[i] = xs[k >> 6];
        a.qs8[i] = 8 * (qsum(a.q[2 * i]) + qsum(a.q[2 * i + 1]));
    }
}

// down: 896 units of 16 over 14336, quantized into shared memory (read there by every chunk)
__device__ __forceinline__ void stage_d(const half* act, uint8_t* xq, float* xs, int t, int lane) {
    for (int u = t; u < 896; u += CTHREADS) {   // 896 is a multiple of 32: warp-uniform
        float x[16];
        unpack8(__ldcg(reinterpret_cast<const uint4*>(act + 16 * u)), x);
        unpack8(__ldcg(reinterpret_cast<const uint4*>(act + 16 * u + 8)), x + 8);
        float scale;
        *reinterpret_cast<uint4*>(xq + 16 * u) = quant16(x, scale);
        if ((lane & 3) == 0) xs[u >> 2] = scale;
    }
    cbar();
}

// ---- chunks: one warp, the whole chunk -------------------------------------------------------
__device__ __forceinline__ void give_back(uint64_t* empty, unsigned slot, int lane) {
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
}

// v[8] per lane (rows) -> every lane holds the 8 row sums (fixed order)
__device__ __forceinline__ void reduce8(float (&v)[8], int lane) {
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = b4 ? v[i + 4] : v[i], give = b4 ? v[i] : v[i + 4];
        a[i] = keep + __shfl_xor_sync(0xffffffffu, give, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = b3 ? a[i + 2] : a[i], give = b3 ? a[i] : a[i + 2];
        b[i] = keep + __shfl_xor_sync(0xffffffffu, give, 8);
    }
    const float keep = b2 ? b[1] : b[0], give = b2 ? b[0] : b[1];
    float c = keep + __shfl_xor_sync(0xffffffffu, give, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    // lane 4 r holds row (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0) = r
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __shfl_sync(0xffffffffu, c, 4 * r);
}

// 8 rows x 4096: row r at 2048 r, lane l reads 16 bytes at 16 l + 512 i (K 32 l + 1024 i); a row's
// 32 scales at 16384 + 64 r are stored [l / 4][i], so a lane's four are one 8-byte word
__device__ __forceinline__ void chunk_a(const uint8_t* s, uint64_t* empty, unsigned slot, const ActA& a, int lane,
                                        float (&v)[8]) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = *reinterpret_cast<const uint4*>(s + r * 2048 + 16 * lane + 512 * i);
        const uint2 sc = *reinterpret_cast<const uint2*>(s + 16384 + r * 64 + (lane >> 2) * 8);
        const half* hs = reinterpret_cast<const half*>(&sc);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            acc = fmaf(static_cast<float>(dot32(w[i], a.q[2 * i], a.q[2 * i + 1], a.qs8[i])), __half2float(hs[i]) * a.as[i],
                       acc);
        v[r] = acc;
    }
    give_back(empty, slot, lane);
    reduce8(v, lane);
}

__device__ __forceinline__ void warp_sum2(float& a, float& b) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
}

// 2 rows x 14336: row r at 7168 r, unit u (16 K) at 8 u, lane units u = lane + 32 j; scales at
// 14336 as [2 rows][112]; activations from shared memory
__device__ __forceinline__ void chunk_d(const uint8_t* s, uint64_t* empty, unsigned slot, const uint8_t* xq,
                                        const float* xs, int lane, float& v0, float& v1) {
    float a0 = 0.f, a1 = 0.f;
#pragma unroll 4
    for (int j = 0; j < 28; ++j) {
        const int u = lane + 32 * j;
        const uint4 x = *reinterpret_cast<const uint4*>(xq + 16 * u);
        const float as = xs[u >> 2];
        const int qs8 = 8 * qsum(x);
        const uint2 w0 = *reinterpret_cast<const uint2*>(s + 8 * u);
        const uint2 w1 = *reinterpret_cast<const uint2*>(s + 7168 + 8 * u);
        const float s0 = __half2float(*reinterpret_cast<const half*>(s + 14336 + 2 * (u >> 3)));
        const float s1 = __half2float(*reinterpret_cast<const half*>(s + 14336 + 224 + 2 * (u >> 3)));
        a0 = fmaf(static_cast<float>(dot16(w0.x, w0.y, x, qs8)), s0 * as, a0);
        a1 = fmaf(static_cast<float>(dot16(w1.x, w1.y, x, qs8)), s1 * as, a1);
    }
    give_back(empty, slot, lane);
    warp_sum2(a0, a1);
    v0 = a0;
    v1 = a1;
}

// 2 rows x 4096 fp16: row r at 8192 r, lane units u = lane + 32 j of 8 values at 16 u; the normed
// input (fp16) from shared memory
__device__ __forceinline__ void chunk_h(const uint8_t* s, uint64_t* empty, unsigned slot, const half* xn, int lane,
                                        float& v0, float& v1) {
    float a0 = 0.f, a1 = 0.f;
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        const int u = lane + 32 * j;
        float x[8];
        unpack8(*reinterpret_cast<const uint4*>(xn + 8 * u), x);
        const uint4 w0 = *reinterpret_cast<const uint4*>(s + 16 * u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(s + 8192 + 16 * u);
        const half* h0 = reinterpret_cast<const half*>(&w0);
        const half* h1 = reinterpret_cast<const half*>(&w1);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            a0 = fmaf(__half2float(h0[e]), x[e], a0);
            a1 = fmaf(__half2float(h1[e]), x[e], a1);
        }
    }
    give_back(empty, slot, lane);
    warp_sum2(a0, a1);
    v0 = a0;
    v1 = a1;
}

// ---- producer ------------------------------------------------------------------------------
#if __CUDA_ARCH__ >= 900
#define MEGA_BCAST(v) (v)
#else
#define MEGA_BCAST(v) __shfl_sync(0xffffffffu, (v), 0)
#endif
// Take the claim made CLAIMS claims ago.  Past the phase's end, or past this SM's quota (a NONE
// claim), stop: the claims still in flight all lie past the end too (one thread's claims on one
// counter only grow), and no claim is ever made past the quota, so no chunk is claimed and
// dropped.  Else claim again while under the quota, and copy the chunk.
#define MEGA_CLAIM(q)                                                                          \
    {                                                                                          \
        const unsigned idx = MEGA_BCAST(q);                                                    \
        if (idx >= total) break;                                                               \
        q = claim();                                                                           \
        issue(src0 + static_cast<size_t>(idx) * bytes, bytes, tag | static_cast<int>(idx));    \
    }

__device__ __forceinline__ void produce(const Params& p, int sm, uint8_t* ring, uint64_t* full, uint64_t* empty,
                                        int* meta, volatile unsigned* seqs, int lane) {
#if __CUDA_ARCH__ >= 900
    if (lane != 0) return;
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
#endif
    const int g = p.sched_sm[sm * 8];
    const unsigned nsm = p.nsm, S = p.gsize;
    unsigned c = 0;
    unsigned long long stall = 0;   // MEGA_TRACE: time this layer's copies waited for a free slot
    auto acquire = [&]() {
        const unsigned slot = c % RING, k = c / RING;
        if (k > 0) {
#ifdef MEGA_TRACE
            const unsigned long long t0 = gtime();
            mbar_wait(&empty[slot], (k - 1) & 1);
            stall += gtime() - t0;
#else
            mbar_wait(&empty[slot], (k - 1) & 1);
#endif
        }
        // The slot is free for sequence c: its fill for c - RING has completed (it was consumed).
        // A consumer waits for this before testing the full barrier's parity for c, so the
        // parity can never be mistaken for that of the fill two phases back.
        if (lane == 0) seqs[slot] = c;
        return slot;
    };
    auto issue = [&](const uint8_t* src, unsigned bytes, int tagged) {
        const unsigned slot = acquire();
        uint8_t* dst = ring + slot * SLOT;
#if __CUDA_ARCH__ >= 900
        meta[slot] = tagged;   // published by the arrive below (release)
        asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n\t}" ::"r"(saddr(&full[slot])),
                     "r"(bytes)
                     : "memory");
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
                saddr(dst)),
            "l"(src), "r"(bytes), "r"(saddr(&full[slot])), "l"(policy)
            : "memory");
#else
        for (unsigned off = lane * 16; off < bytes; off += 512)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr(dst) + off), "l"(src + off) : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(saddr(&full[slot])) : "memory");
        if (lane == 0) {   // the 33rd arrival publishes the tag
            meta[slot] = tagged;
            mbar_arrive(&full[slot]);
        }
#endif
        ++c;
    };
    auto marker = [&](int tagged) {   // a slot with a tag and no data
        const unsigned slot = acquire();
#if __CUDA_ARCH__ >= 900
        meta[slot] = tagged;
        mbar_arrive(&full[slot]);
#else
        if (lane == 0) {
            meta[slot] = tagged;
            mbar_arrive(&full[slot]);
        }
        mbar_arrive(&full[slot]);
#endif
        ++c;
    };
    // A phase's chunks are claimed from its counter (reset to 0 between launches, see the step):
    // at most share + share / 8 per SM (at least share + 1), so an SM that reaches a small phase
    // first, with a ring of room, cannot take most of it while the others wait.
    auto phase = [&](unsigned* counter, unsigned members, unsigned total, const uint8_t* src0, unsigned bytes,
                     int ph) {
        constexpr unsigned NONE = 0xFFFFFFFFu;
        const int tag = ph << TAG_SHIFT;
        const unsigned share = (total + members - 1) / members;
        const unsigned quota = share + max(1u, share / 8);
        unsigned made = 0;
        auto claim = [&]() -> unsigned {
            if (made == quota) return NONE;
            ++made;
            return lane == 0 ? atomicAdd(counter, 1u) : NONE;
        };
        unsigned q0 = claim(), q1 = claim(), q2 = claim(), q3 = claim();
        for (;;) {
            MEGA_CLAIM(q0)
            MEGA_CLAIM(q1)
            MEGA_CLAIM(q2)
            MEGA_CLAIM(q3)
        }
        // wait for the claims still in flight, so none lands after the counter's reset
        asm volatile("" ::"r"(q0), "r"(q1), "r"(q2), "r"(q3));
    };
    static_assert(CLAIMS == 4, "phase() keeps four claims in flight");
    for (int l = 0; l < NLAYER; ++l) {
        unsigned* cl = p.ctr + (CL_LAYER + l * 11) * CSTRIDE;
        if (g >= 0)
            phase(cl + g * CSTRIDE, S, N_QKV, p.stream + W_QKV + (static_cast<size_t>(l) * KVH + g) * N_QKV * CH_A, CH_A,
                  4 * l);
        phase(cl + 8 * CSTRIDE, nsm, N_O, p.stream + W_O + static_cast<size_t>(l) * N_O * CH_A, CH_A, 4 * l + 1);
        phase(cl + 9 * CSTRIDE, nsm, N_GU, p.stream + W_GU + static_cast<size_t>(l) * N_GU * CH_A, CH_A, 4 * l + 2);
        phase(cl + 10 * CSTRIDE, nsm, N_D, p.stream + W_D + static_cast<size_t>(l) * N_D * CH_D, CH_D, 4 * l + 3);
#ifdef MEGA_TRACE
        if (lane == 0) p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_STALL + l] = stall;
        stall = 0;
#endif
    }
    phase(p.ctr + CL_H * CSTRIDE, nsm, p.vocab / 2, p.stream + W_H, CH_H, PH_HEAD);
    for (int w = 0; w < CWARPS; ++w) marker(PH_END << TAG_SHIFT);   // one per consumer warp
#ifdef MEGA_TRACE
    if (lane == 0) {
        p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_STALL + NLAYER] = stall;
        p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_PEND] = gtime();
    }
#endif
}

// RoPE at fp16 on the 4 dims a lane holds (4 lane .. 4 lane + 3), the partner half in lane ^ 16:
// x cos + rotate_half(x) sin, each product and the sum rounded to fp16
__device__ __forceinline__ uint2 rope4(uint2 raw, const half* cosr, const half* sinr, int lane) {
    uint2 other;
    other.x = __shfl_xor_sync(0xffffffffu, raw.x, 16);
    other.y = __shfl_xor_sync(0xffffffffu, raw.y, 16);
    const half* x = reinterpret_cast<const half*>(&raw);
    const half* o = reinterpret_cast<const half*>(&other);
    uint2 out;
    half* y = reinterpret_cast<half*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = 4 * lane + i;
        const half rot = lane < 16 ? __hneg(o[i]) : o[i];
        y[i] = __hadd(__hmul(x[i], cosr[d]), __hmul(rot, sinr[d]));
    }
    return out;
}

__device__ __forceinline__ uint4 pack8(const half (&h)[8]) {
    uint4 r;
    half* d = reinterpret_cast<half*>(&r);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = h[i];
    return r;
}

// ---- the step -------------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS, 1) mega_step_kernel(const Params p) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ring = smem;
    uint8_t* uni = smem + OFF_U;
    float* fmisc = reinterpret_cast<float*>(smem + OFF_MISC);
    int* imisc = reinterpret_cast<int*>(smem + OFF_MISC);
    // misc words: block sums [0, 16), scalars [32, 36), slot tags [40, 40 + RING), head maxima
    // [64, 80) and their rows [80, 96), slot sequence numbers [96, 96 + RING)
    int* meta = imisc + 40;
    volatile unsigned* seqs = reinterpret_cast<volatile unsigned*>(imisc + 96);
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
    uint64_t* empty = full + RING;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, sm = blockIdx.x;
    unsigned* ctr = p.ctr;

    if (t == 0) {
#if __CUDA_ARCH__ >= 900
        constexpr unsigned full_count = 1;   // the producer's arrive (with the copy's bytes, if any)
#else
        constexpr unsigned full_count = 33;  // one cp.async arrival per producer lane + lane 0's
#endif
        for (int i = 0; i < RING; ++i) {
            mbar_init(&full[i], full_count);
            mbar_init(&empty[i], 1);   // the one consumer warp of the slot
            seqs[i] = 0xFFFFFFFFu;
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
        imisc[32] = static_cast<int>(__ldcg(ctr + C_GEN * CSTRIDE));
        imisc[33] = static_cast<int>(p.pos_in[0]);
        imisc[34] = static_cast<int>(p.token_in[0]);
    }
    __syncthreads();
    const unsigned gen = static_cast<unsigned>(imisc[32]);
    if (warp == CWARPS) {
        produce(p, sm, ring, full, empty, meta, seqs, lane);
        return;
    }

    const int* ss = p.sched_sm + sm * 8;
    const int g = ss[0], gs = ss[1], S = p.gsize, cap = p.capacity;
    const int pos = imisc[33], token = imisc[34], ctx = pos + 1;
    const int nsplit = min(S, (ctx + 15) / 16);
    float* ssum = fmisc;   // CWARPS floats for block sums
    uint8_t* xq = uni;
    float* xs = reinterpret_cast<float*>(uni + 14336);
    half* res = reinterpret_cast<half*>(uni + RES_OFF);   // o and down: the residual row values
    unsigned c = warp;   // this warp's next slot sequence number (warp, warp + CWARPS, ...)
    // Run this warp's chunks of phase `ph`: body(slot bytes, slot, chunk index) for every slot
    // tagged with it, until a slot with a later tag (left for its phase).  Returns the count.
    // MEGA_TRACE: warp 0's time waiting for slots and computing, per phase kind.
    unsigned long long twait[5] = {0, 0, 0, 0, 0}, tbusy[5] = {0, 0, 0, 0, 0};
    auto consume = [&](int ph, int kind, auto&& body) {
        unsigned n = 0;
        for (;;) {
            const unsigned slot = c % RING;
#ifdef MEGA_TRACE
            const unsigned long long t0 = gtime();
#endif
            while (seqs[slot] != c) {   // the producer has taken the slot for sequence c
            }
            mbar_wait(&full[slot], (c / RING) & 1);
            const int m = meta[slot];
#ifdef MEGA_TRACE
            const unsigned long long t1 = gtime();
            twait[kind] += t1 - t0;
#endif
            if ((m >> TAG_SHIFT) != ph) break;
            body(ring + slot * SLOT, slot, m & ((1 << TAG_SHIFT) - 1));
            c += CWARPS;
            ++n;
#ifdef MEGA_TRACE
            tbusy[kind] += gtime() - t1;
#endif
        }
        (void)kind;
        return n;
    };

    for (int l = 0; l < NLAYER; ++l) {
        TRACE(l * TR_EV + 0);
        const half* hin = l == 0 ? p.embed + static_cast<size_t>(token) * HID : p.h0;
        const unsigned base = gen * NLAYER + l;
        half* kc = reinterpret_cast<half*>(p.kptr[l]);
        half* vc = reinterpret_cast<half*>(p.vptr[l]);

        // ---- QKV and attention (group members) ----
        if (g >= 0) {
            const bool attends = gs < nsplit;
            const int L = (ctx + nsplit - 1) / nsplit, p0 = gs * L, p1 = min(ctx, p0 + L);
            if (attends) {   // this split's older K/V rows into L2 while the QKV rows stream
                for (int i = t; i < (p1 - p0) * 4; i += CTHREADS) {
                    const int pp = p0 + (i >> 2);
                    const half* row = ((i & 2) ? vc : kc) + (static_cast<size_t>(g) * cap + pp) * HD + (i & 1) * 64;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(row));
                }
            }
            if (l > 0) wait_all(ctr + C_D * CSTRIDE, base * N_D);
            TRACE(l * TR_EV + 1);
            if (sm == 0 && t == 0) {
                // Reset the claim counters of layer l - 2 (of the previous launch's layer 30 and 31
                // at l = 0, 1): every chunk of that layer was computed before layer l - 1's down
                // rows were (the wait above), and every claim on it has landed (produce()).
                const int r = (l + NLAYER - 2) % NLAYER;
                for (int i = 0; i < 11; ++i) atomicExch(ctr + (CL_LAYER + r * 11 + i) * CSTRIDE, 0u);
                if (l == 2) atomicExch(ctr + CL_H * CSTRIDE, 0u);   // the previous launch's head
            }
            ActA a;
            stage_a<true>(hin, p.norm1 + static_cast<size_t>(l) * HID, p.eps, ssum, xq, xs, a, t, warp, lane);
            half* raw = p.qkv + g * GROUP_ROWS;
            const unsigned n = consume(4 * l, 0, [&](const uint8_t* s, unsigned slot, int ci) {
                float v[8];
                chunk_a(s, empty, slot, a, lane, v);
                if (lane == 0) {
                    half h[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[r] = __float2half_rn(v[r]);
                    *reinterpret_cast<uint4*>(raw + 8 * ci) = pack8(h);
                }
            });
            TRACE(l * TR_EV + 2);
            warp_arrive(ctr + (C_QKV + g) * CSTRIDE, n, lane);

            if (attends) {
                wait_all(ctr + (C_QKV + g) * CSTRIDE, (base + 1) * N_QKV);
                TRACE(l * TR_EV + 3);
                const half* cosr = p.cosv + static_cast<size_t>(pos) * HD;
                const half* sinr = p.sinv + static_cast<size_t>(pos) * HD;
                float* att = reinterpret_cast<float*>(uni);
                if (warp < AW) {   // warps 0 .. AW - 1 attend
                    float q[4][4], m[4], sum[4], o[4][4];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint2 qq = rope4(__ldcg(reinterpret_cast<const uint2*>(raw + h * HD + 4 * lane)), cosr, sinr, lane);
                        const half* qh = reinterpret_cast<const half*>(&qq);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[h][i] = __half2float(qh[i]);
                            o[h][i] = 0.f;
                        }
                        m[h] = -INFINITY;
                        sum[h] = 0.f;
                    }
                    // the current position's K (rotated) and V, from this step's rows
                    const uint2 kn = rope4(__ldcg(reinterpret_cast<const uint2*>(raw + 4 * HD + 4 * lane)), cosr, sinr, lane);
                    const uint2 vn = __ldcg(reinterpret_cast<const uint2*>(raw + 5 * HD + 4 * lane));
                    if (p0 <= pos && pos < p1 && warp == 0) {   // this split holds the position: write the cache row
                        const size_t off = (static_cast<size_t>(g) * cap + pos) * HD + 4 * lane;
                        *reinterpret_cast<uint2*>(kc + off) = kn;
                        *reinterpret_cast<uint2*>(vc + off) = vn;
                    }
                    constexpr float scale = 0.08838834764831845f;   // 1 / sqrt(128)
                    for (int b0 = p0 + warp; b0 < p1; b0 += 4 * AW) {   // 4 positions per warp, loads first
                        uint2 kk[4], vv[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int pp = b0 + AW * u;
                            kk[u] = kn;
                            vv[u] = vn;
                            if (pp < p1 && pp != pos) {
                                const size_t off = (static_cast<size_t>(g) * cap + pp) * HD + 4 * lane;
                                kk[u] = __ldcg(reinterpret_cast<const uint2*>(kc + off));
                                vv[u] = __ldcg(reinterpret_cast<const uint2*>(vc + off));
                            }
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (b0 + AW * u >= p1) break;
                            const half* kh = reinterpret_cast<const half*>(&kk[u]);
                            const half* vh = reinterpret_cast<const half*>(&vv[u]);
                            float sc[4];
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                float s = 0.f;
#pragma unroll
                                for (int i = 0; i < 4; ++i) s = fmaf(q[h][i], __half2float(kh[i]), s);
                                sc[h] = warp_sum(s) * scale;
                            }
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                const float mn = fmaxf(m[h], sc[h]);
                                const float corr = __expf(m[h] - mn), e = __expf(sc[h] - mn);
                                sum[h] = sum[h] * corr + e;
#pragma unroll
                                for (int i = 0; i < 4; ++i) o[h][i] = o[h][i] * corr + e * __half2float(vh[i]);
                                m[h] = mn;
                            }
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float* dst = att + (warp * 4 + h) * PART;
#pragma unroll
                        for (int i = 0; i < 4; ++i) dst[4 * lane + i] = o[h][i];
                        if (lane == 0) {
                            dst[HD] = m[h];
                            dst[HD + 1] = sum[h];
                        }
                    }
                }
                cbar();
                // combine the AW warps: item i -> head i / 64, dims 2 (i % 64) and + 1
                for (int item = t; item < 256; item += CTHREADS) {
                    const int h = item >> 6, d = 2 * (item & 63);
                    float M = -INFINITY;
#pragma unroll
                    for (int w = 0; w < AW; ++w) M = fmaxf(M, att[(w * 4 + h) * PART + HD]);
                    float Sm = 0.f, O0 = 0.f, O1 = 0.f;
#pragma unroll
                    for (int w = 0; w < AW; ++w) {
                        const float* src = att + (w * 4 + h) * PART;
                        const float e = src[HD] == -INFINITY ? 0.f : __expf(src[HD] - M);
                        Sm += src[HD + 1] * e;
                        O0 += src[d] * e;
                        O1 += src[d + 1] * e;
                    }
                    float* dst = p.part + ((static_cast<size_t>(g) * MAXG + gs) * 4 + h) * PART;
                    dst[d] = O0;
                    dst[d + 1] = O1;
                    if ((item & 63) == 0) {
                        dst[HD] = M;
                        dst[HD + 1] = Sm;
                    }
                }
                cbar();
                if (t == 0) {
                    __threadfence();
                    const unsigned old = atomicAdd(ctr + (C_ATT + g) * CSTRIDE, 1u);
                    imisc[35] = old == static_cast<unsigned>(nsplit - 1);
                    if (imisc[35]) __threadfence();
                }
                cbar();
                if (imisc[35]) {   // the last split combines the group's partials, in split order
                    for (int item = t; item < 256; item += CTHREADS) {
                        const int h = item >> 6, d = 2 * (item & 63);
                        float M = -INFINITY, Sm = 0.f, O0 = 0.f, O1 = 0.f;
#pragma unroll 4
                        for (int s = 0; s < nsplit; ++s) {
                            const float* src = p.part + ((static_cast<size_t>(g) * MAXG + s) * 4 + h) * PART;
                            const float ms = __ldcg(src + HD), ls = __ldcg(src + HD + 1);
                            const float o0 = __ldcg(src + d), o1 = __ldcg(src + d + 1);
                            if (ms == -INFINITY) continue;
                            const float mn = fmaxf(M, ms), a = __expf(M - mn), b = __expf(ms - mn);
                            Sm = Sm * a + ls * b;
                            O0 = O0 * a + o0 * b;
                            O1 = O1 * a + o1 * b;
                            M = mn;
                        }
                        const float inv = 1.f / Sm;
                        p.attn[g * 512 + h * HD + d] = __float2half_rn(O0 * inv);
                        p.attn[g * 512 + h * HD + d + 1] = __float2half_rn(O1 * inv);
                    }
                    cbar();
                    if (t == 0) {
                        atomicExch(ctr + (C_ATT + g) * CSTRIDE, 0u);
                        __threadfence();
                        atomicAdd(ctr + C_AO * CSTRIDE, 1u);
                    }
                }
                TRACE(l * TR_EV + 4);
            }
        }

        // ---- o_proj + residual -> h1 ----
        wait_all(ctr + C_AO * CSTRIDE, (base + 1) * KVH);
        TRACE(l * TR_EV + 5);
        {
            // the residual rows into shared memory (stage_a's barrier publishes them)
            for (int u = t; u < 256; u += CTHREADS) {
                *reinterpret_cast<uint4*>(res + 16 * u) = __ldcg(reinterpret_cast<const uint4*>(hin + 16 * u));
                *reinterpret_cast<uint4*>(res + 16 * u + 8) = __ldcg(reinterpret_cast<const uint4*>(hin + 16 * u + 8));
            }
            ActA a;
            stage_a<false>(p.attn, nullptr, 0.f, ssum, xq, xs, a, t, warp, lane);
            const unsigned n = consume(4 * l + 1, 1, [&](const uint8_t* s, unsigned slot, int ci) {
                float v[8];
                chunk_a(s, empty, slot, a, lane, v);
                if (lane == 0) {
                    const uint4 rv = *reinterpret_cast<const uint4*>(res + 8 * ci);
                    const half* rh = reinterpret_cast<const half*>(&rv);
                    half h[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[r] = __hadd(rh[r], __float2half_rn(v[r]));
                    *reinterpret_cast<uint4*>(p.h1 + 8 * ci) = pack8(h);
                }
            });
            TRACE(l * TR_EV + 6);
            warp_arrive(ctr + C_O * CSTRIDE, n, lane);
            TRACE(l * TR_EV + 11);
        }

        // ---- gate/up -> SiLU(gate) * up ----
        wait_all(ctr + C_O * CSTRIDE, (base + 1) * N_O);
        TRACE(l * TR_EV + 7);
        {
            ActA a;
            stage_a<true>(p.h1, p.norm2 + static_cast<size_t>(l) * HID, p.eps, ssum, xq, xs, a, t, warp, lane);
            const unsigned n = consume(4 * l + 2, 2, [&](const uint8_t* s, unsigned slot, int ci) {
                float v[8];   // rows: gate c, up c for channels c = 4 ci .. 4 ci + 3
                chunk_a(s, empty, slot, a, lane, v);
                if (lane == 0) {
                    uint2 out;
                    half* o = reinterpret_cast<half*>(&out);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gt = __half2float(__float2half_rn(v[2 * j]));
                        const half silu = __float2half_rn(gt / (1.f + expf(-gt)));
                        o[j] = __hmul(silu, __float2half_rn(v[2 * j + 1]));
                    }
                    *reinterpret_cast<uint2*>(p.act + 4 * ci) = out;
                }
            });
            TRACE(l * TR_EV + 8);
            warp_arrive(ctr + C_GU * CSTRIDE, n, lane);
        }

        // ---- down + residual -> h0 ----
        wait_all(ctr + C_GU * CSTRIDE, (base + 1) * N_GU);
        TRACE(l * TR_EV + 9);
        {
            for (int u = t; u < 256; u += CTHREADS) {
                *reinterpret_cast<uint4*>(res + 16 * u) = __ldcg(reinterpret_cast<const uint4*>(p.h1 + 16 * u));
                *reinterpret_cast<uint4*>(res + 16 * u + 8) = __ldcg(reinterpret_cast<const uint4*>(p.h1 + 16 * u + 8));
            }
            stage_d(p.act, xq, xs, t, lane);
            const unsigned n = consume(4 * l + 3, 3, [&](const uint8_t* s, unsigned slot, int ci) {
                float v0, v1;
                chunk_d(s, empty, slot, xq, xs, lane, v0, v1);
                if (lane == 0) {
                    const __half2 r2 = *reinterpret_cast<const __half2*>(res + 2 * ci);
                    *reinterpret_cast<__half2*>(p.h0 + 2 * ci) =
                        __halves2half2(__hadd(__low2half(r2), __float2half_rn(v0)), __hadd(__high2half(r2), __float2half_rn(v1)));
                }
            });
            TRACE(l * TR_EV + 10);
            warp_arrive(ctr + C_D * CSTRIDE, n, lane);
        }
    }

    // ---- final RMSNorm + lm_head + argmax ----
    wait_all(ctr + C_D * CSTRIDE, (gen * NLAYER + NLAYER) * N_D);
    TRACE(TR_HEAD);
    half* xn = reinterpret_cast<half*>(uni);   // the normed input, fp16
    {
        float y[SU][16], s = 0.f;
#pragma unroll
        for (int k = 0; k < SU; ++k) {
            const int u = t + CTHREADS * k;
            if (u < 256) {
                unpack8(__ldcg(reinterpret_cast<const uint4*>(p.h0 + 16 * u)), y[k]);
                unpack8(__ldcg(reinterpret_cast<const uint4*>(p.h0 + 16 * u + 8)), y[k] + 8);
#pragma unroll
                for (int j = 0; j < 16; ++j) s += y[k][j] * y[k][j];
            }
        }
        const float inv = rms_inv(block_sum(s, ssum, warp, lane), p.eps);
#pragma unroll
        for (int k = 0; k < SU; ++k) {
            const int u = t + CTHREADS * k;
            if (u < 256)
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    xn[16 * u + j] = __float2half_rn(rms_apply(y[k][j], inv, p.normf[16 * u + j]));
        }
        cbar();
    }
    float best = -INFINITY;
    int besti = 0x7fffffff;
    consume(PH_HEAD, 4, [&](const uint8_t* s, unsigned slot, int ci) {
        float v0, v1;
        chunk_h(s, empty, slot, xn, lane, v0, v1);
        if (lane == 0) {
            const int row = 2 * ci;
            if (p.write_logits) {
                p.logits[row] = v0;
                p.logits[row + 1] = v1;
            }
            if (v0 > best || (v0 == best && row < besti)) {
                best = v0;
                besti = row;
            }
            if (v1 > best || (v1 == best && row + 1 < besti)) {
                best = v1;
                besti = row + 1;
            }
        }
    });
    if (lane == 0) {
        fmisc[64 + warp] = best;
        imisc[80 + warp] = besti;
    }
    TRACE(TR_HEAD + 1);
#ifdef MEGA_TRACE
    if (t == 0)
        for (int k = 0; k < 5; ++k) {
            p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_WAIT + k] = twait[k];
            p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_BUSY + k] = tbusy[k];
        }
#endif
    cbar();
    if (t == 0) {
        for (int w = 1; w < CWARPS; ++w) {
            const float v = fmisc[64 + w];
            const int i = imisc[80 + w];
            if (v > best || (v == best && i < besti)) {
                best = v;
                besti = i;
            }
        }
        p.argval[sm] = best;
        p.argidx[sm] = besti;
        __threadfence();
        const unsigned old = atomicAdd(ctr + C_HEAD * CSTRIDE, 1u);
        if (old == static_cast<unsigned>(p.nsm - 1)) {   // the last block: argmax, next position, next generation
            __threadfence();
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int s = 0; s < p.nsm; ++s) {
                const float v = __ldcg(p.argval + s);
                const int i = __ldcg(p.argidx + s);
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
            if (p.token_out) {
                p.token_out[0] = bi;
                p.pos_out[0] = pos + 1;
            }
            atomicExch(ctr + C_HEAD * CSTRIDE, 0u);
            atomicExch(ctr + C_GEN * CSTRIDE, gen + 1);
            __threadfence();
        }
    }
}

template <typename T>
T* ptr(const torch::Tensor& x) {
    return reinterpret_cast<T*>(x.data_ptr());
}

void check(const torch::Tensor& x, at::ScalarType type, int64_t numel, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), name, " must be a contiguous CUDA tensor");
    TORCH_CHECK(x.scalar_type() == type, name, " has the wrong dtype");
    TORCH_CHECK(numel < 0 || x.numel() == numel, name, " has ", x.numel(), " elements, expected ", numel);
}

}  // namespace

int64_t mega_smem_bytes() { return SMEM; }
int64_t mega_ring() { return RING; }
int64_t mega_counters() { return NCTR * CSTRIDE; }
int64_t mega_part_floats() { return static_cast<int64_t>(KVH) * MAXG * QPG * PART; }
int64_t mega_max_group() { return MAXG; }
// byte offsets of the five chunk arrays in the weight stream, and its total size for `vocab`
std::vector<int64_t> mega_layout(int64_t vocab) {
    return {static_cast<int64_t>(W_QKV), static_cast<int64_t>(W_O), static_cast<int64_t>(W_GU),
            static_cast<int64_t>(W_D), static_cast<int64_t>(W_H), static_cast<int64_t>(W_H) + vocab / 2 * CH_H};
}

// One decode step.  token_out/pos_out empty: logits only (token and position unchanged).
void mega_step(torch::Tensor stream, torch::Tensor sched_sm, torch::Tensor embed, torch::Tensor norm1,
               torch::Tensor norm2, torch::Tensor normf, torch::Tensor cosv, torch::Tensor sinv, torch::Tensor kptr,
               torch::Tensor vptr, torch::Tensor h0, torch::Tensor h1, torch::Tensor qkv, torch::Tensor attn,
               torch::Tensor act, torch::Tensor part, torch::Tensor logits, torch::Tensor argval, torch::Tensor argidx,
               torch::Tensor ctr, torch::Tensor token_in, torch::Tensor pos_in, torch::Tensor token_out,
               torch::Tensor pos_out, torch::Tensor trace, int64_t gsize, int64_t capacity, double eps,
               bool write_logits) {
    const int nsm = static_cast<int>(sched_sm.size(0));
    const int vocab = static_cast<int>(embed.size(0));
    check(stream, at::kByte, mega_layout(vocab)[5], "stream");
    check(sched_sm, at::kInt, static_cast<int64_t>(nsm) * 8, "sched_sm");
    check(embed, at::kHalf, static_cast<int64_t>(vocab) * HID, "embed");
    check(norm1, at::kHalf, static_cast<int64_t>(NLAYER) * HID, "norm1");
    check(norm2, at::kHalf, static_cast<int64_t>(NLAYER) * HID, "norm2");
    check(normf, at::kHalf, HID, "normf");
    check(cosv, at::kHalf, capacity * HD, "cos");
    check(sinv, at::kHalf, capacity * HD, "sin");
    check(kptr, at::kLong, NLAYER, "kptr");
    check(vptr, at::kLong, NLAYER, "vptr");
    check(h0, at::kHalf, HID, "h0");
    check(h1, at::kHalf, HID, "h1");
    check(qkv, at::kHalf, KVH * GROUP_ROWS, "qkv");
    check(attn, at::kHalf, HID, "attn");
    check(act, at::kHalf, FF, "act");
    check(part, at::kFloat, mega_part_floats(), "part");
    check(logits, at::kFloat, vocab, "logits");
    check(argval, at::kFloat, nsm, "argval");
    check(argidx, at::kInt, nsm, "argidx");
    check(ctr, at::kInt, NCTR * CSTRIDE, "ctr");
    check(token_in, at::kLong, 1, "token_in");
    check(pos_in, at::kLong, 1, "pos_in");
    const bool greedy = token_out.numel() > 0;
    if (greedy) {
        check(token_out, at::kLong, 1, "token_out");
        check(pos_out, at::kLong, 1, "pos_out");
    }
    TORCH_CHECK(gsize >= 1 && gsize <= MAXG && KVH * gsize <= nsm, "bad group size");
    TORCH_CHECK(vocab % 2 == 0 && vocab / 2 < (1 << TAG_SHIFT), "vocab must be even and below 2^21");

    const c10::cuda::CUDAGuard guard(stream.device());
    int dev = 0, sms = 0, coop = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    TORCH_CHECK(sms == nsm, "the schedule is for ", nsm, " SMs, the device has ", sms);
    static int configured = -1;
    if (configured != dev) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(mega_step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        configured = dev;
    }

    Params p;
    p.stream = ptr<uint8_t>(stream);
    p.sched_sm = ptr<int>(sched_sm);
    p.embed = ptr<half>(embed);
    p.norm1 = ptr<half>(norm1);
    p.norm2 = ptr<half>(norm2);
    p.normf = ptr<half>(normf);
    p.cosv = ptr<half>(cosv);
    p.sinv = ptr<half>(sinv);
    p.kptr = ptr<long long>(kptr);
    p.vptr = ptr<long long>(vptr);
    p.h0 = ptr<half>(h0);
    p.h1 = ptr<half>(h1);
    p.qkv = ptr<half>(qkv);
    p.attn = ptr<half>(attn);
    p.act = ptr<half>(act);
    p.part = ptr<float>(part);
    p.logits = ptr<float>(logits);
    p.argval = ptr<float>(argval);
    p.argidx = ptr<int>(argidx);
    p.ctr = ptr<unsigned>(ctr);
    p.token_in = ptr<long long>(token_in);
    p.pos_in = ptr<long long>(pos_in);
    p.token_out = greedy ? ptr<long long>(token_out) : nullptr;
    p.pos_out = greedy ? ptr<long long>(pos_out) : nullptr;
    p.nsm = nsm;
    p.vocab = vocab;
    p.capacity = static_cast<int>(capacity);
    p.gsize = static_cast<int>(gsize);
    p.write_logits = write_logits ? 1 : 0;
    p.eps = static_cast<float>(eps);
#ifdef MEGA_TRACE
    check(trace, at::kLong, static_cast<int64_t>(nsm) * TRACE_STRIDE, "trace");
    p.trace = ptr<unsigned long long>(trace);
#else
    p.trace = nullptr;
#endif

    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(nsm);
    config.blockDim = dim3(THREADS);
    config.dynamicSmemBytes = SMEM;
    config.stream = c10::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeCooperative;
    attribute[0].val.cooperative = coop ? 1 : 0;
    config.attrs = attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, mega_step_kernel, p));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mega_step", &mega_step, "one persistent W4A8 Mistral-7B decode step");
    m.def("mega_smem_bytes", &mega_smem_bytes);
    m.def("mega_ring", &mega_ring);
    m.def("mega_counters", &mega_counters);
    m.def("mega_part_floats", &mega_part_floats);
    m.def("mega_max_group", &mega_max_group);
    m.def("mega_layout", &mega_layout);
}
