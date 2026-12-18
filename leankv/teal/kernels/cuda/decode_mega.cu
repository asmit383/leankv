// decode_mega.cu -- one Mistral-7B decode step (32 layers, final norm, lm_head, argmax) in one
// persistent launch, batch 1, W4A8.  Design and budget: docs/b300-1400.md.
//
// One block per SM, 9 warps.  Warp 8 is the producer: it claims a phase's weight chunks from a
// shared counter (several claims in flight), copies each claimed chunk into a ring of RING
// shared-memory slots (one mbarrier per slot, the chunk's index beside it) and never waits on an
// activation; when a phase's counter runs out it queues an end-of-phase marker and moves on to the
// next phase.  So an SM that streams faster takes more chunks, and every phase ends within about
// one chunk of its last byte on every SM.  On sm_90+ a slot is one TMA bulk copy; on sm_80/86 the
// warp issues 16-byte cp.async and arrives with cp.async.mbarrier.arrive, so the same kernel runs
// on an RTX 3090 for correctness.  Warps 0-7 are the consumers: they wait for a slot, take the
// weights into registers, free the slot and compute.  A hand-off wait never stops the weight
// stream; only a full ring does.
//
// Per layer (8 SM groups, one per KV head; spare SMs when the SM count is not a multiple of 8):
//   QKV     group g: the 768 rows of KV head g (4 q heads, k, v), RMSNorm, RoPE, new K/V row
//   attn    group g: positions split over the first n_split SMs of the group; the last to
//           arrive combines the partials and publishes 512 attention outputs
//   o_proj  every SM: rows of o_proj + residual -> h1                    (waits 8 groups)
//   gate/up every SM: RMSNorm, rows of gate/up, SiLU(gate)*up -> act     (waits all o rows)
//   down    every SM: rows of down + residual -> h0                      (waits all of act)
// then the final RMSNorm, lm_head rows (fp16 weights, fp32 logits) and a last-arriver argmax.
// Which SM computes a chunk changes from run to run; what it computes does not (every chunk is
// reduced inside one block in a fixed order), so results stay bit-identical.
//
// Arithmetic is the production W4A8 (sparse_int4_ext_wave64_direct.cu): int4 weights with an
// fp16 scale per 128 inputs, offset binary (n - 8); activations quantized to int8 per 64 inputs
// with s = max|x| / 127; sum((n - 8) q) = dp4a(n, q) - 8 sum(q).  RMSNorm, RoPE, residual adds
// and SiLU(gate)*up round where the Hugging Face fp16 graph rounds.
//
// Hand-offs: counters on separate 128-byte lines (rows done per phase, or arrivals), released
// with a fence + atomic after a consumer barrier and acquired with ld.acquire by one thread
// followed by a consumer barrier; hand-off data is read with ld.global.cg.  Counters only grow: a
// launch reads the generation `gen` (advanced by the last block at the end) and waits for and
// claims at gen-relative values, so nothing is reset between launches (a phase's claim counter
// grows by its chunk count plus CLAIMS per claiming SM, the claims that find it exhausted).
//
// Deadlock freedom: grid = SM count, one block per SM (shared memory > half the SM), launched
// cooperatively, so every block is resident; each block walks the acyclic phase graph in order.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

constexpr int HID = 4096, FF = 14336, NLAYER = 32, KVH = 8, HD = 128, QPG = 4;
constexpr int CTHREADS = 256, THREADS = 288;
// chunk = one ring slot's content
constexpr int CH_A = 16896;   // 8 rows x 4096 int4 (16384 B) + scales [32 groups][8 rows] fp16 (512 B)
constexpr int CH_D = 14784;   // 2 rows x 14336 int4 (14336 B) + scales [2 rows][112 groups] fp16 (448 B)
constexpr int CH_H = 16384;   // 2 rows x 4096 fp16
constexpr int SLOT = 16896;
#ifndef RING
#define RING 11
#endif
constexpr int MAXG = 32;          // most SMs per group
constexpr int PART = HD + 2;      // one head's attention partial: acc[128], max, sum
constexpr int UNION_BYTES = 16896;   // down staging (14336 + 896 B) or attention scratch (16640 B)
constexpr int OFF_U = RING * SLOT;
constexpr int OFF_RED = OFF_U + UNION_BYTES;   // 2 x 8 warps x 8 rows floats
constexpr int OFF_MISC = OFF_RED + 512;        // 64 words
constexpr int OFF_BAR = OFF_MISC + 256;        // full[RING], empty[RING]
constexpr int SMEM = OFF_BAR + 16 * RING;
static_assert(SLOT % 128 == 0 && CH_D <= SLOT && CH_H <= SLOT, "slot size");
static_assert(8 * 4 * PART * 4 <= UNION_BYTES && 14336 + 896 <= UNION_BYTES, "union size");

// weight stream: [layer][group][96] QKV chunks, [layer][512] o, [layer][3584] gate/up, [layer][2048]
// down, [vocab / 2] head
constexpr int N_QKV = 96, N_O = 512, N_GU = 3584, N_D = 2048;
constexpr size_t W_QKV = 0;
constexpr size_t W_O = W_QKV + static_cast<size_t>(NLAYER) * KVH * N_QKV * CH_A;
constexpr size_t W_GU = W_O + static_cast<size_t>(NLAYER) * N_O * CH_A;
constexpr size_t W_D = W_GU + static_cast<size_t>(NLAYER) * N_GU * CH_A;
constexpr size_t W_H = W_D + static_cast<size_t>(NLAYER) * N_D * CH_D;
constexpr int CLAIMS = 4;   // claims in flight per producer

// counters: rows done (QKV per group, o, gate/up, down), attention arrivals per group, groups
// done with attention, blocks done with the head, the generation, and one claim counter per
// (layer, phase) and for the head
enum { C_QKV = 0, C_ATT = 8, C_AO = 16, C_O, C_GU, C_D, C_HEAD, C_GEN, CL_H, CL_LAYER, NCTR = CL_LAYER + NLAYER * 11 };
constexpr int CSTRIDE = 32;   // counters 128 bytes apart
// MEGA_TRACE builds: per SM, globaltimer at 11 points per layer, the head's wait and end, and the
// producer's slot-wait time per layer (the time HBM sat idle for this SM because the ring was full)
constexpr int TR_EV = 11, TR_HEAD = NLAYER * TR_EV, TR_STALL = 400, TR_PEND = 440, TRACE_STRIDE = 448;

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
    half* qbuf;                // [8][512] rotated q
    half* attn;                // [4096] attention output
    half* act;                 // [14336] SiLU(gate)*up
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
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// every consumer waits until *p reaches target: one thread polls, the barrier passes it on
__device__ __forceinline__ void wait_all(const unsigned* p, unsigned target) {
    if (threadIdx.x == 0)
        while (static_cast<int>(ld_acquire(p) - target) < 0) {
        }
    cbar();
}
// every consumer's writes so far are published by one arrival
__device__ __forceinline__ void arrive_all(unsigned* p) {
    cbar();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(p, 1u);
    }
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

// 16 activations of one thread, int8, with their 64-value split's scale and 8 * sum(q)
struct Act16 {
    unsigned q[4];
    float as;
    int qs8;
};

// one 16-value unit: word i holds k [8i, 8i + 8): low nibbles k 8i..8i+3, high nibbles 8i+4..8i+7
__device__ __forceinline__ int dot16(unsigned w0, unsigned w1, const Act16& a) {
    int acc = dp4(w0 & 0x0F0F0F0Fu, a.q[0], 0);
    acc = dp4((w0 >> 4) & 0x0F0F0F0Fu, a.q[1], acc);
    acc = dp4(w1 & 0x0F0F0F0Fu, a.q[2], acc);
    acc = dp4((w1 >> 4) & 0x0F0F0F0Fu, a.q[3], acc);
    return acc - a.qs8;
}

// the four lanes 4s..4s+3 hold one 64-value split; every lane of the warp must be here
__device__ __forceinline__ Act16 quant16(const float (&y)[16]) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(y[j]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    Act16 a;
    a.as = m / 127.f;
    const float iv = m > 0.f ? 127.f / m : 0.f;
    int s = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        unsigned word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int v = min(127, max(-127, __float2int_rn(y[4 * w + b] * iv)));
            s += v;
            word |= static_cast<unsigned>(v & 0xFF) << (8 * b);
        }
        a.q[w] = word;
    }
    a.qs8 = 8 * s;
    return a;
}

__device__ __forceinline__ void unpack8(const uint4& r, float* x) {
    const half* h = reinterpret_cast<const half*>(&r);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = __half2float(h[j]);
}

// hand-off data written by other SMs in this launch: read at L2, never from a stale L1 line
__device__ __forceinline__ half ld_half_cg(const half* p) {
    return __ushort_as_half(__ldcg(reinterpret_cast<const unsigned short*>(p)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum over the 256 consumer threads (ss: 8 floats of shared memory)
__device__ __forceinline__ float block_sum(float v, float* ss, int warp, int lane) {
    v = warp_sum(v);
    if (lane == 0) ss[warp] = v;
    cbar();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += ss[w];
    return total;
}

// LlamaRMSNorm in fp16: fp16(fp16(x * inv) * weight), inv as PyTorch's one fp32 rsqrt
__device__ __forceinline__ float rms_inv(float sumsq, float eps) {
    return static_cast<float>(1.0 / sqrt(static_cast<double>(sumsq * (1.f / HID) + eps)));
}
__device__ __forceinline__ float rms_apply(float x, float inv, half w) {
    return __half2float(__hmul(__float2half_rn(x * inv), w));
}

// ---- staging: a phase's input vector into this thread's int8 activations ------------------
// K = 4096 phases: thread t owns K [16 t, 16 t + 16) in every chunk of the phase.
template <bool NORM>
__device__ __forceinline__ Act16 stage_a(const half* src, const half* nw, float eps, float* ss, int t, int warp, int lane) {
    float x[16];
    unpack8(__ldcg(reinterpret_cast<const uint4*>(src + 16 * t)), x);
    unpack8(__ldcg(reinterpret_cast<const uint4*>(src + 16 * t + 8)), x + 8);
    if (NORM) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) s += x[j] * x[j];
        const float inv = rms_inv(block_sum(s, ss, warp, lane), eps);
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(nw + 16 * t));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(nw + 16 * t + 8));
        const half* hw0 = reinterpret_cast<const half*>(&w0);
        const half* hw1 = reinterpret_cast<const half*>(&w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = rms_apply(x[j], inv, hw0[j]);
            x[j + 8] = rms_apply(x[j + 8], inv, hw1[j]);
        }
    }
    return quant16(x);
}

// down: 896 units of 16 over 14336; the chunk's unit u = t + 256 j (j < 7) is row u / 896,
// K unit u % 896.  Staging quantizes units t + 256 j (j < 4) into shared memory first.
__device__ __forceinline__ void stage_d(const half* act, uint8_t* xq, float* xs, Act16 (&a)[7], int t, int warp, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u = t + 256 * j;
        if (j < 3 || warp < 4) {   // u < 896, warp-uniform
            float x[16];
            unpack8(__ldcg(reinterpret_cast<const uint4*>(act + 16 * u)), x);
            unpack8(__ldcg(reinterpret_cast<const uint4*>(act + 16 * u + 8)), x + 8);
            const Act16 q = quant16(x);
            *reinterpret_cast<uint4*>(xq + 16 * u) = make_uint4(q.q[0], q.q[1], q.q[2], q.q[3]);
            if ((lane & 3) == 0) xs[u >> 2] = q.as;
        }
    }
    cbar();
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int u = t + 256 * j, ku = u >= 896 ? u - 896 : u;
        const uint4 q = *reinterpret_cast<const uint4*>(xq + 16 * ku);
        a[j].q[0] = q.x;
        a[j].q[1] = q.y;
        a[j].q[2] = q.z;
        a[j].q[3] = q.w;
        a[j].as = xs[ku >> 2];
        int s = __dp4a(static_cast<int>(q.x), 0x01010101, 0);
        s = __dp4a(static_cast<int>(q.y), 0x01010101, s);
        s = __dp4a(static_cast<int>(q.z), 0x01010101, s);
        s = __dp4a(static_cast<int>(q.w), 0x01010101, s);
        a[j].qs8 = 8 * s;
    }
}

// ---- reductions over the 256 consumer threads, fixed order --------------------------------
// v[8] (rows) -> red[warp][row]
__device__ __forceinline__ void reduce8(const float (&v)[8], float* red, int warp, int lane) {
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
    if ((lane & 3) == 0) red[warp * 8 + (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0)] = c;
}
__device__ __forceinline__ void reduce2(float v0, float v1, float* red, int warp, int lane) {
    const bool b4 = lane & 16;
    const float keep = b4 ? v1 : v0, give = b4 ? v0 : v1;
    float c = keep + __shfl_xor_sync(0xffffffffu, give, 16);
    c += __shfl_xor_sync(0xffffffffu, c, 8);
    c += __shfl_xor_sync(0xffffffffu, c, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    if ((lane & 15) == 0) red[warp * 8 + (b4 ? 1 : 0)] = c;
}

// ---- the consumer's view of the ring --------------------------------------------------------
// meta[slot] holds the slot's chunk index within its phase, or -1 for the end of the phase.
struct Cursor {
    unsigned c;
    int par;
};
// the next slot and its chunk index; an end-of-phase slot is freed here
__device__ __forceinline__ const uint8_t* next_chunk(uint8_t* ring, uint64_t* full, uint64_t* empty, const int* meta,
                                                    Cursor& cur, int lane, int& id) {
    const unsigned slot = cur.c % RING;
    mbar_wait(&full[slot], (cur.c / RING) & 1);
    id = meta[slot];
    if (id < 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        ++cur.c;
    }
    return ring + slot * SLOT;
}
__device__ __forceinline__ void give_back(uint64_t* empty, const Cursor& cur, int lane) {
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[cur.c % RING]);
}
// the row sums of this chunk, in lanes 0..R-1 of warp 0 (0 elsewhere)
template <int R>
__device__ __forceinline__ float finish(float* red, Cursor& cur, int warp, int lane) {
    cbar();
    float r = 0.f;
    if (warp == 0 && lane < R) {
        const float* rr = red + cur.par * 64;
#pragma unroll
        for (int w = 0; w < 8; ++w) r += rr[w * 8 + lane];
    }
    ++cur.c;
    cur.par ^= 1;
    return r;
}

// 8 rows x 4096: thread t reads 8 bytes of every row at 8 t (K [16 t, 16 t + 16))
__device__ __forceinline__ float chunk_a(const uint8_t* s, uint64_t* empty, Cursor& cur, const Act16& a, float* red,
                                         int t, int warp, int lane) {
    uint2 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = *reinterpret_cast<const uint2*>(s + j * 2048 + 8 * t);
    const uint4 sc = *reinterpret_cast<const uint4*>(s + 16384 + (t >> 3) * 16);
    give_back(empty, cur, lane);
    const half* hs = reinterpret_cast<const half*>(&sc);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = static_cast<float>(dot16(w[j].x, w[j].y, a)) * (__half2float(hs[j]) * a.as);
    reduce8(v, red + cur.par * 64, warp, lane);
    return finish<8>(red, cur, warp, lane);
}

// 2 rows x 14336: thread t, unit u = t + 256 j at byte 8 u
__device__ __forceinline__ float chunk_d(const uint8_t* s, uint64_t* empty, Cursor& cur, const Act16 (&a)[7], float* red,
                                         int t, int warp, int lane) {
    uint2 w[7];
    half sc[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int u = t + 256 * j, row = u >= 896, ku = u - 896 * row;
        w[j] = *reinterpret_cast<const uint2*>(s + 8 * u);
        sc[j] = *reinterpret_cast<const half*>(s + 14336 + 2 * (row * 112 + (ku >> 3)));
    }
    give_back(empty, cur, lane);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int u = t + 256 * j;
        const float f = static_cast<float>(dot16(w[j].x, w[j].y, a[j])) * (__half2float(sc[j]) * a[j].as);
        if (u >= 896) v1 += f; else v0 += f;
    }
    reduce2(v0, v1, red + cur.par * 64, warp, lane);
    return finish<2>(red, cur, warp, lane);
}

// 2 rows x 4096 fp16: thread t, unit u = t + 256 j (8 values) at byte 16 u; row j / 2
__device__ __forceinline__ float chunk_h(const uint8_t* s, uint64_t* empty, Cursor& cur, const float (&x)[16], float* red,
                                         int t, int warp, int lane) {
    uint4 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = *reinterpret_cast<const uint4*>(s + 16 * (t + 256 * j));
    give_back(empty, cur, lane);
    float v[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half* h = reinterpret_cast<const half*>(&w[j]);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[j >> 1] = fmaf(__half2float(h[e]), x[(j & 1) * 8 + e], v[j >> 1]);
    }
    reduce2(v[0], v[1], red + cur.par * 64, warp, lane);
    return finish<2>(red, cur, warp, lane);
}

// every consumer's chunks of this phase are published by one addition of their count
__device__ __forceinline__ void arrive_add(unsigned* p, int n) {
    cbar();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(p, static_cast<unsigned>(n));
    }
}

// ---- producer ------------------------------------------------------------------------------
#if __CUDA_ARCH__ >= 900
#define MEGA_BCAST(v) (v)
#else
#define MEGA_BCAST(v) __shfl_sync(0xffffffffu, (v), 0)
#endif
// take the claim made CLAIMS claims ago; past the phase's end, stop (the CLAIMS claims in flight
// all lie past it too, since one thread's claims on one counter only grow); else claim again
#define MEGA_CLAIM(q)                                                                          \
    {                                                                                          \
        const unsigned idx = MEGA_BCAST(q) - base;                                             \
        if (idx >= total) break;                                                               \
        if (lane == 0) q = atomicAdd(counter, 1u);                                             \
        issue(src0 + static_cast<size_t>(idx) * bytes, bytes, static_cast<int>(idx));          \
    }

__device__ __forceinline__ void produce(const Params& p, int sm, unsigned gen, uint8_t* ring, uint64_t* full,
                                        uint64_t* empty, int* meta, int lane) {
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
        return slot;
    };
    auto issue = [&](const uint8_t* src, unsigned bytes, int id) {
        const unsigned slot = acquire();
        uint8_t* dst = ring + slot * SLOT;
#if __CUDA_ARCH__ >= 900
        meta[slot] = id;   // published by the arrive below (release)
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
        if (lane == 0) {   // the 33rd arrival publishes the index
            meta[slot] = id;
            mbar_arrive(&full[slot]);
        }
#endif
        ++c;
    };
    auto marker = [&]() {
        const unsigned slot = acquire();
#if __CUDA_ARCH__ >= 900
        meta[slot] = -1;
        mbar_arrive(&full[slot]);
#else
        if (lane == 0) {
            meta[slot] = -1;
            mbar_arrive(&full[slot]);
        }
        mbar_arrive(&full[slot]);
#endif
        ++c;
    };
    auto phase = [&](unsigned* counter, unsigned members, unsigned total, const uint8_t* src0, unsigned bytes) {
        const unsigned base = gen * (total + members * CLAIMS);
        unsigned q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (lane == 0) {
            q0 = atomicAdd(counter, 1u);
            q1 = atomicAdd(counter, 1u);
            q2 = atomicAdd(counter, 1u);
            q3 = atomicAdd(counter, 1u);
        }
        for (;;) {
            MEGA_CLAIM(q0)
            MEGA_CLAIM(q1)
            MEGA_CLAIM(q2)
            MEGA_CLAIM(q3)
        }
        marker();
    };
    static_assert(CLAIMS == 4, "phase() keeps four claims in flight");
    for (int l = 0; l < NLAYER; ++l) {
        unsigned* cl = p.ctr + (CL_LAYER + l * 11) * CSTRIDE;
        if (g >= 0)
            phase(cl + g * CSTRIDE, S, N_QKV, p.stream + W_QKV + (static_cast<size_t>(l) * KVH + g) * N_QKV * CH_A, CH_A);
        phase(cl + 8 * CSTRIDE, nsm, N_O, p.stream + W_O + static_cast<size_t>(l) * N_O * CH_A, CH_A);
        phase(cl + 9 * CSTRIDE, nsm, N_GU, p.stream + W_GU + static_cast<size_t>(l) * N_GU * CH_A, CH_A);
        phase(cl + 10 * CSTRIDE, nsm, N_D, p.stream + W_D + static_cast<size_t>(l) * N_D * CH_D, CH_D);
#ifdef MEGA_TRACE
        if (lane == 0) p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_STALL + l] = stall;
        stall = 0;
#endif
    }
    phase(p.ctr + CL_H * CSTRIDE, nsm, p.vocab / 2, p.stream + W_H, CH_H);
#ifdef MEGA_TRACE
    if (lane == 0) {
        p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_STALL + NLAYER] = stall;
        p.trace[static_cast<size_t>(sm) * TRACE_STRIDE + TR_PEND] = gtime();
    }
#endif
}

// ---- the step -------------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS, 1) mega_step_kernel(const Params p) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ring = smem;
    uint8_t* uni = smem + OFF_U;
    float* red = reinterpret_cast<float*>(smem + OFF_RED);
    float* fmisc = reinterpret_cast<float*>(smem + OFF_MISC);
    int* imisc = reinterpret_cast<int*>(smem + OFF_MISC);
    int* meta = imisc + 40;   // [RING]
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
            mbar_init(&empty[i], 8);   // one arrival per consumer warp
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
    if (warp == 8) {
        produce(p, sm, gen, ring, full, empty, meta, lane);
        return;
    }

    const int* ss = p.sched_sm + sm * 8;
    const int g = ss[0], gs = ss[1], S = p.gsize, cap = p.capacity;
    const int pos = imisc[33], token = imisc[34], ctx = pos + 1;
    const int nsplit = min(S, (ctx + 31) / 32);
    float* ssum = fmisc;   // 8 floats for block sums
    Cursor cur{0u, 0};
    // run body(slot bytes, chunk index) over this SM's chunks of the phase; returns their count
    auto consume = [&](auto&& body) {
        int n = 0;
        for (;;) {
            int id;
            const uint8_t* s = next_chunk(ring, full, empty, meta, cur, lane, id);
            if (id < 0) break;
            body(s, id);
            ++n;
        }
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
            const Act16 a = stage_a<true>(hin, p.norm1 + static_cast<size_t>(l) * HID, p.eps, ssum, t, warp, lane);
            const int n = consume([&](const uint8_t* s, int ci) {
                const float r = chunk_a(s, empty, cur, a, red, t, warp, lane);
                if (warp == 0) {
                    const int hb = ci >> 4;
                    const int d = 4 * (ci & 15) + ((lane & 7) >> 1) + 64 * (lane & 1);
                    const half rh = __float2half_rn(r);
                    half out = rh;
                    const half other = __shfl_xor_sync(0xffffffffu, rh, 1);
                    if (hb < 5 && lane < 8) {   // RoPE at fp16: x cos + rotate_half(x) sin
                        const float o = __half2float(other);
                        const half a1 = __hmul(rh, p.cosv[static_cast<size_t>(pos) * HD + d]);
                        const half a2 = __hmul(__float2half_rn((lane & 1) ? o : -o), p.sinv[static_cast<size_t>(pos) * HD + d]);
                        out = __hadd(a1, a2);
                    }
                    if (lane < 8) {
                        if (hb < 4) p.qbuf[g * 512 + hb * HD + d] = out;
                        else if (hb == 4) kc[(static_cast<size_t>(g) * cap + pos) * HD + d] = out;
                        else vc[(static_cast<size_t>(g) * cap + pos) * HD + d] = out;
                    }
                }
            });
            TRACE(l * TR_EV + 2);
            arrive_add(ctr + (C_QKV + g) * CSTRIDE, n);

            if (attends) {
                wait_all(ctr + (C_QKV + g) * CSTRIDE, (base + 1) * N_QKV);
                TRACE(l * TR_EV + 3);
                float* att = reinterpret_cast<float*>(uni);
                float q[4][4], m[4], sum[4], o[4][4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint2 qq = __ldcg(reinterpret_cast<const uint2*>(p.qbuf + g * 512 + h * HD + 4 * lane));
                    const half* qh = reinterpret_cast<const half*>(&qq);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        q[h][i] = __half2float(qh[i]);
                        o[h][i] = 0.f;
                    }
                    m[h] = -INFINITY;
                    sum[h] = 0.f;
                }
                constexpr float scale = 0.08838834764831845f;   // 1 / sqrt(128)
                for (int pp = p0 + warp; pp < p1; pp += 8) {
                    const size_t off = (static_cast<size_t>(g) * cap + pp) * HD + 4 * lane;
                    const uint2 kk = __ldcg(reinterpret_cast<const uint2*>(kc + off));
                    const uint2 vv = __ldcg(reinterpret_cast<const uint2*>(vc + off));
                    const half* kh = reinterpret_cast<const half*>(&kk);
                    const half* vh = reinterpret_cast<const half*>(&vv);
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
                cbar();
                {   // combine the 8 warps: thread t -> head t / 64, dims 2 (t % 64) and + 1
                    const int h = t >> 6, d = 2 * (t & 63);
                    float M = -INFINITY;
#pragma unroll
                    for (int w = 0; w < 8; ++w) M = fmaxf(M, att[(w * 4 + h) * PART + HD]);
                    float Sm = 0.f, O0 = 0.f, O1 = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const float* src = att + (w * 4 + h) * PART;
                        const float e = src[HD] == -INFINITY ? 0.f : __expf(src[HD] - M);
                        Sm += src[HD + 1] * e;
                        O0 += src[d] * e;
                        O1 += src[d + 1] * e;
                    }
                    float* dst = p.part + ((static_cast<size_t>(g) * MAXG + gs) * 4 + h) * PART;
                    dst[d] = O0;
                    dst[d + 1] = O1;
                    if ((t & 63) == 0) {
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
                if (imisc[35]) {   // the last split combines the group's partials
                    const int h = t >> 6, d = 2 * (t & 63);
                    float M = -INFINITY;
                    for (int s = 0; s < nsplit; ++s)
                        M = fmaxf(M, __ldcg(p.part + ((static_cast<size_t>(g) * MAXG + s) * 4 + h) * PART + HD));
                    float Sm = 0.f, O0 = 0.f, O1 = 0.f;
                    for (int s = 0; s < nsplit; ++s) {
                        const float* src = p.part + ((static_cast<size_t>(g) * MAXG + s) * 4 + h) * PART;
                        const float ms = __ldcg(src + HD);
                        const float e = ms == -INFINITY ? 0.f : __expf(ms - M);
                        Sm += __ldcg(src + HD + 1) * e;
                        O0 += __ldcg(src + d) * e;
                        O1 += __ldcg(src + d + 1) * e;
                    }
                    const float inv = 1.f / Sm;
                    p.attn[g * 512 + h * HD + d] = __float2half_rn(O0 * inv);
                    p.attn[g * 512 + h * HD + d + 1] = __float2half_rn(O1 * inv);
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
            const Act16 a = stage_a<false>(p.attn, nullptr, 0.f, ssum, t, warp, lane);
            const int n = consume([&](const uint8_t* s, int ci) {
                const float r = chunk_a(s, empty, cur, a, red, t, warp, lane);
                if (warp == 0 && lane < 8) {
                    const int row = 8 * ci + lane;
                    p.h1[row] = __hadd(ld_half_cg(hin + row), __float2half_rn(r));
                }
            });
            TRACE(l * TR_EV + 6);
            arrive_add(ctr + C_O * CSTRIDE, n);
        }

        // ---- gate/up -> act ----
        wait_all(ctr + C_O * CSTRIDE, (base + 1) * N_O);
        TRACE(l * TR_EV + 7);
        {
            const Act16 a = stage_a<true>(p.h1, p.norm2 + static_cast<size_t>(l) * HID, p.eps, ssum, t, warp, lane);
            const int n = consume([&](const uint8_t* s, int ci) {
                const float r = chunk_a(s, empty, cur, a, red, t, warp, lane);
                if (warp == 0) {
                    const float up = __shfl_down_sync(0xffffffffu, r, 4);
                    if (lane < 4) {
                        const float gt = __half2float(__float2half_rn(r));
                        const half silu = __float2half_rn(gt / (1.f + expf(-gt)));
                        p.act[4 * ci + lane] = __hmul(silu, __float2half_rn(up));
                    }
                }
            });
            TRACE(l * TR_EV + 8);
            arrive_add(ctr + C_GU * CSTRIDE, n);
        }

        // ---- down + residual -> h0 ----
        wait_all(ctr + C_GU * CSTRIDE, (base + 1) * N_GU);
        TRACE(l * TR_EV + 9);
        {
            Act16 a[7];
            stage_d(p.act, uni, reinterpret_cast<float*>(uni + 14336), a, t, warp, lane);
            const int n = consume([&](const uint8_t* s, int ci) {
                const float r = chunk_d(s, empty, cur, a, red, t, warp, lane);
                if (warp == 0 && lane < 2) {
                    const int row = 2 * ci + lane;
                    p.h0[row] = __hadd(ld_half_cg(p.h1 + row), __float2half_rn(r));
                }
            });
            TRACE(l * TR_EV + 10);
            arrive_add(ctr + C_D * CSTRIDE, n);
        }
    }

    // ---- final RMSNorm + lm_head + argmax ----
    wait_all(ctr + C_D * CSTRIDE, (gen * NLAYER + NLAYER) * N_D);
    TRACE(TR_HEAD);
    float x[16];
    {
        unpack8(__ldcg(reinterpret_cast<const uint4*>(p.h0 + 8 * t)), x);
        unpack8(__ldcg(reinterpret_cast<const uint4*>(p.h0 + 2048 + 8 * t)), x + 8);
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) s += x[j] * x[j];
        const float inv = rms_inv(block_sum(s, ssum, warp, lane), p.eps);
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(p.normf + 8 * t));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(p.normf + 2048 + 8 * t));
        const half* hw0 = reinterpret_cast<const half*>(&w0);
        const half* hw1 = reinterpret_cast<const half*>(&w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = rms_apply(x[j], inv, hw0[j]);
            x[j + 8] = rms_apply(x[j + 8], inv, hw1[j]);
        }
    }
    float best = -INFINITY;
    int besti = 0x7fffffff;
    consume([&](const uint8_t* s, int ci) {
        const float r = chunk_h(s, empty, cur, x, red, t, warp, lane);
        if (warp == 0 && lane < 2) {
            const int row = 2 * ci + lane;
            if (p.write_logits) p.logits[row] = r;
            if (r > best || (r == best && row < besti)) {
                best = r;
                besti = row;
            }
        }
    });
    if (warp == 0) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, 1);
        const int oi = __shfl_xor_sync(0xffffffffu, besti, 1);
        if (lane == 0) {
            if (ob > best || (ob == best && oi < besti)) {
                best = ob;
                besti = oi;
            }
            p.argval[sm] = best;
            p.argidx[sm] = besti;
        }
    }
    TRACE(TR_HEAD + 1);
    cbar();
    if (t == 0) {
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
void mega_step(torch::Tensor stream, torch::Tensor sched_sm, torch::Tensor embed,
               torch::Tensor norm1, torch::Tensor norm2, torch::Tensor normf, torch::Tensor cosv, torch::Tensor sinv,
               torch::Tensor kptr, torch::Tensor vptr, torch::Tensor h0, torch::Tensor h1, torch::Tensor qbuf,
               torch::Tensor attn, torch::Tensor act, torch::Tensor part, torch::Tensor logits, torch::Tensor argval,
               torch::Tensor argidx, torch::Tensor ctr, torch::Tensor token_in, torch::Tensor pos_in,
               torch::Tensor token_out, torch::Tensor pos_out, torch::Tensor trace, int64_t gsize, int64_t capacity,
               double eps,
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
    check(qbuf, at::kHalf, KVH * QPG * HD, "qbuf");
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
    TORCH_CHECK(vocab % 2 == 0, "vocab must be even");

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
    p.qbuf = ptr<half>(qbuf);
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
