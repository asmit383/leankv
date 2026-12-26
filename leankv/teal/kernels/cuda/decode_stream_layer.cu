// decode_stream_layer.cu -- Mistral-7B's decoder layers in one persistent launch, batch 1, W4A8.
//
// 256 workgroups x 8 waves, one workgroup per CU, run `count` consecutive layers.  Every workgroup
// walks every phase in dependency order; a phase's output rows are divided exactly over its waves
// (QKV 3 rows per wave, o 2, down 2; gate/up 16 per wave of the 224 workgroups without a head):
//
//   QKV       6144 rows  input RMSNorm + W4A8 + RoPE + the new K/V row
//   attention 32 heads   one workgroup per head over the visible positions
//   o_proj    4096 rows  W4A8 + residual -> h2
//   gate/up  28672 rows  post-attention RMSNorm + W4A8 + SiLU(gate)*up -> g
//   down      4096 rows  W4A8 over 14336 + residual -> h
//
// Weights are loaded while a phase waits for its input, all pages of every phase: into registers, and
// for gate/up (32 pages per wave) DEPTH pages into registers and the rest into shared memory.
//
// Hand-offs.  QKV -> attention is by value: q and the new K/V row start as fp16 NaN and the head's
// workgroup polls exactly the bytes it needs.  The four that go to every workgroup (attention -> o,
// o -> gate/up, gate/up -> down, down -> the next layer) are by flag: a producer raises one word when
// memory has acknowledged its rows, a consumer polls the words and then reads the rows through its
// XCD's L2.
//
// The L2s of the eight XCDs are not coherent, so an address read through one must not be rewritten
// within a launch.  Hand-off buffers are therefore a ring of SLOTS copies, one per layer executed
// (at most 32 per launch); a launch boundary invalidates the L2s.  Every layer has a tag, a counter
// that never restarts (`epoch` holds the last one used): the flags hold tags and the slot is
// tag % SLOTS.  Each layer resets the NaN sentinels of the slot before it, whose readers are done.
//
// Deadlock freedom: the grid is the CU count and the block needs more than half a CU's LDS, so every
// workgroup is resident from the first cycle; the phase graph is acyclic and walked in order.
//
// Arithmetic is the production W4A8 of sparse_int4_ext_wave64_direct.cu: int4 weights with an fp16
// scale per 128 inputs, activations quantized to int8 per 64-value split (s = max|x| / 127, TEAL
// threshold first), v_dot4_i32_i8, sum((n - 8) q) = acc - 8 sum(q), RMSNorm with LlamaRMSNorm's fp16
// roundings, RoPE with both products at fp16.  The weights are the production pack_weights bytes,
// permuted once into page order (stream_pack).  Tests: test_decode_stream_layer.py.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <optional>
#include <vector>

namespace {

constexpr int HIDDEN = 4096, FF = 14336, QKV_N = 6144, HEADS = 32, KV_HEADS = 8, DIM = 128;
constexpr int GROUP = 128;                        // weights' scale group
constexpr int WAVES = 8, THREADS = WAVES * 64;    // one workgroup: 8 waves, 512 threads
constexpr int BLOCKS = 256;                       // one workgroup per CU
constexpr int PAGE = 1024;                        // bytes of int4 one wave reads at once (2048 K)
// Every weight page of a phase is loaded before its input arrives.  gate/up has 32 pages per wave:
// DEPTH stay in registers and the rest go to shared memory, because 32 in registers spill.
#ifndef DEPTH
#define DEPTH 16                                  // gate/up pages per wave held in registers
#endif
#ifndef NOWAIT
#define NOWAIT 0                                  // 1: no hand-off waits; wrong results, times the stream alone
#endif
constexpr int PAGES4 = HIDDEN / 2048;             // 2 pages per 4096-wide row
constexpr int PAGESF = FF / 2048;                 // 7 pages per 14336-wide row
constexpr int GPROW4 = HIDDEN / GROUP;            // 32 scales per 4096-wide row
constexpr int GPROWF = FF / GROUP;                // 112 scales per 14336-wide row
constexpr unsigned NAN16 = 0x7E00u;               // fp16 NaN, the sentinel

// AUX fields: STREAM (nt) marks the weights, read once per token; COHERENT (sc0 sc1)
// bypasses the per-XCD L2 for data written and read inside a launch; POLL adds the
// volatile bit.  That bit alone does not stop clang from hoisting a sentinel load out of its
// retry loop (bench_handoff.hip hung on exactly that), so ld32/ld128 add a compiler barrier.
constexpr int STREAM = 2, COHERENT = 1 | 16, POLL = COHERENT | (1u << 31);

// ---- buffer memory ------------------------------------------------------------------------
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
// The cache-policy field of a buffer instruction must be a compile-time constant.
template <int AUX>
__device__ __forceinline__ uint4 ld128(const void* base, int off) {
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    if ((unsigned)AUX >> 31) asm volatile("" ::: "memory");   // a poll: see POLL
    const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc(base), off, 0, AUX);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
template <int AUX>
__device__ __forceinline__ unsigned ld32(const void* base, int off) {
    if ((unsigned)AUX >> 31) asm volatile("" ::: "memory");   // a poll: see POLL
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc(base), off, 0, AUX);
}
template <int AUX>
__device__ __forceinline__ void st32(void* base, int off, unsigned v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, rsrc(base), off, 0, AUX);
}
template <int AUX>
__device__ __forceinline__ void st16(void* base, int off, unsigned short v) {
    __builtin_amdgcn_raw_buffer_store_b16(v, rsrc(base), off, 0, AUX);
}
template <int AUX>
__device__ __forceinline__ void st128(void* base, int off, const uint4& v) {
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    __builtin_amdgcn_raw_buffer_store_b128(u32x4{v.x, v.y, v.z, v.w}, rsrc(base), off, 0, AUX);
}

__device__ __forceinline__ bool isnan16(unsigned v) {
    return (v & 0x7C00u) == 0x7C00u && (v & 0x03FFu) != 0u;
}
__device__ __forceinline__ bool nan2(unsigned v) { return isnan16(v & 0xFFFFu) || isnan16(v >> 16); }

__device__ __forceinline__ half h_lo(unsigned v) { return __ushort_as_half((unsigned short)(v & 0xFFFFu)); }
__device__ __forceinline__ half h_hi(unsigned v) { return __ushort_as_half((unsigned short)(v >> 16)); }
__device__ __forceinline__ unsigned pack_h(half a, half b) {
    return (unsigned)__half_as_ushort(a) | ((unsigned)__half_as_ushort(b) << 16);
}
// fp16 product kept at fp16, as _rotate_and_store and store_rope round it.
__device__ __forceinline__ half mul16(half x, half y) {
    unsigned bits = __half_as_ushort(__hmul(x, y));
    asm volatile("" : "+v"(bits));
    return __ushort_as_half((unsigned short)bits);
}
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 32; o > 0; o /= 2) v += __shfl_xor(v, o, 64);
    return v;
}

// ---- one page of the W4A8 dot -------------------------------------------------------------
// 16 bytes = 32 int4 weights of one output row: dword k carries K rows 8k..8k+3 in its low
// nibbles and 8k+4..8k+7 in its high nibbles.  a[0..7] are the matching int8 activations.
__device__ __forceinline__ int page_dot(const uint4& w, const int* a, int qsum) {
    const unsigned wd[4] = {w.x, w.y, w.z, w.w};
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        s += __builtin_amdgcn_sdot4((int)(wd[k] & 0x0F0F0F0Fu), a[2 * k], 0, false);
        s += __builtin_amdgcn_sdot4((int)((wd[k] >> 4) & 0x0F0F0F0Fu), a[2 * k + 1], 0, false);
    }
    return s - 8 * qsum;
}

// ---- staging and int8 quantization of one phase's activation vector -----------------------
// Page q of a row is K [2048 q, 2048 q + 2048) and lane l owns K [2048 q + 32 l, + 32) of it, so a
// 64-value quantization split is lanes 2s and 2s + 1.  Thread t stages K [8 t, 8 t + 8) of each
// 4096-value pass: it loads all its values at once, normalizes and quantizes them into shared
// memory, and after a barrier every lane takes its own values into registers (Act).
template <int PAGES>
struct Act {
    int q[PAGES * 8];   // int8 activations of this lane, 32 per page
    int sum[PAGES];     // their sum per page
    float scale[PAGES]; // s = max|x| / 127 of the page's 64-value split
};

template <int K, bool NORM>
__device__ __forceinline__ void prepare(const half* src, const half* norm, float eps, float threshold, int8_t* act_q,
                                        int* qsum, float* ascale, float* ss_slot, Act<K / 2048>& act) {
    static_assert(!NORM || K == HIDDEN, "the fused RMSNorm is 4096 wide");
    constexpr int PASSES = (K + 4095) / 4096;
    const int t = threadIdx.x, lane = t & 63;
    uint4 raw[PASSES], nraw = make_uint4(0, 0, 0, 0);
    bool mine[PASSES];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) mine[p] = p * 4096 + t * 8 < K;
    if (NORM) nraw = ld128<0>(norm, t * 16);
    // The caller has waited until src is complete, so these go through this XCD's L2: one fetch
    // from memory per XCD.  256 workgroups reading a vector past the L2 get ~0.7 TB/s (4 us for
    // 8 KB each, 10 us for 28 KB), whether or not they have to wait for it.
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        raw[p] = make_uint4(0, 0, 0, 0);
        if (mine[p]) raw[p] = ld128<0>(src, p * 8192 + t * 16);
    }
    float inv = 0.f;
    if (NORM) {
        float ss = 0.f;
        const half* h = reinterpret_cast<const half*>(&raw[0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __half2float(h[j]);
            ss += v * v;
        }
        ss = wave_sum(ss);
        if (lane == 0) ss_slot[t >> 6] = ss;
    }
    __syncthreads();   // also: this workgroup's slower waves have taken the last phase's values
    if (NORM) {
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) total += ss_slot[w];
        // as PyTorch and the RMSNorm kernel: one fp32 reciprocal square root
        inv = (float)(1.0 / sqrt((double)(total * (1.f / HIDDEN) + eps)));
    }
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const half* h = reinterpret_cast<const half*>(&raw[p]);
        const half* hw = reinterpret_cast<const half*>(&nraw);
        float v[8], m = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = __half2float(h[j]);
            if (NORM) {   // fp16(fp16(x * inv) * weight), each product kept at fp16
                float sc = x * inv;
                asm volatile("" : "+v"(sc));
                x = __half2float(__float2half(__half2float(__float2half(sc)) * __half2float(hw[j])));
            }
            v[j] = fabsf(x) <= threshold ? 0.f : x;
            m = fmaxf(m, fabsf(v[j]));
        }
#pragma unroll
        for (int o = 1; o < 8; o *= 2) m = fmaxf(m, __shfl_xor(m, o, 64));   // 64-value split
        const float scale = m / 127.f, iv = m > 0.f ? 127.f / m : 0.f;
        int q0 = 0, q1 = 0, sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int value = min(127, max(-127, __float2int_rn(v[j] * iv)));
            sum += value;
            if (j < 4) q0 |= (value & 0xFF) << (8 * j);
            else q1 |= (value & 0xFF) << (8 * (j - 4));
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2) sum += __shfl_xor(sum, o, 64);         // a lane's 32
        if (mine[p]) {
            const int k = p * 4096 + t * 8;
            *reinterpret_cast<int2*>(act_q + k) = make_int2(q0, q1);
            if ((t & 3) == 0) qsum[k >> 5] = sum;
            if ((t & 7) == 0) ascale[k >> 6] = scale;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < K / 2048; ++q) {
        const int4 a = *reinterpret_cast<const int4*>(act_q + 2048 * q + 32 * lane);
        const int4 b = *reinterpret_cast<const int4*>(act_q + 2048 * q + 32 * lane + 16);
        act.q[8 * q] = a.x; act.q[8 * q + 1] = a.y; act.q[8 * q + 2] = a.z; act.q[8 * q + 3] = a.w;
        act.q[8 * q + 4] = b.x; act.q[8 * q + 5] = b.y; act.q[8 * q + 6] = b.z; act.q[8 * q + 7] = b.w;
        act.sum[q] = qsum[64 * q + lane];
        act.scale[q] = ascale[32 * q + (lane >> 1)];
    }
}

// ---- a wave's rows of one projection ------------------------------------------------------
// All pages of the phase, the first WINDOW in registers and the other HELD in shared memory.
// start() issues the loads and returns, so a phase's weights arrive while it waits for its input;
// run() consumes the rows.  Everything is unrolled so every index is a constant: a run-time index
// would put the arrays in scratch, whose accesses share vmcnt with the weight loads and would drain
// them on every page.  weights and scales point at this wave's first row, held at its own shared memory
// (the same pointer in every lane: the hardware adds the lane's 16 bytes).
template <int ROWS, int PAGES, int WINDOW, int HELD = 0>
struct Rows {
    static constexpr int TOTAL = ROWS * PAGES, GP = PAGES * 16;
    static_assert(WINDOW >= 1 && HELD % 2 == 0 && WINDOW + HELD == TOTAL, "every page of the phase has a place");
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    const int8_t* weights;
    const half* scales;
    uint4* held;
    u32x4 w[WINDOW];
    unsigned short sc[TOTAL];

    __device__ __forceinline__ void load(int j) {
        const int lane = threadIdx.x & 63;
        if (j < WINDOW)
            w[j] = __builtin_amdgcn_raw_buffer_load_b128(rsrc(weights), lane * 16, j * PAGE, STREAM);
        else
            __builtin_amdgcn_raw_ptr_buffer_load_lds(
                rsrc(weights), (__attribute__((address_space(3))) void*)(held + (j - WINDOW) * 64), 16, lane * 16,
                j * PAGE, 0, STREAM);
        sc[j] = __builtin_amdgcn_raw_buffer_load_b16(rsrc(scales), (lane >> 2) * 2,
                                                     ((j / PAGES) * GP + (j % PAGES) * 16) * 2, STREAM);
    }
    __device__ __forceinline__ void point(const int8_t* first_weights, const half* first_scales, uint4* first_held = nullptr) {
        weights = first_weights;
        scales = first_scales;
        held = first_held;
    }
    __device__ __forceinline__ void start(const int8_t* first_weights, const half* first_scales, uint4* first_held = nullptr) {
        point(first_weights, first_scales, first_held);
#pragma unroll
        for (int j = 0; j < TOTAL; ++j) load(j);
    }
    // Each lane's part of every row; consumed(j) runs when page j's registers are free.  With HELD
    // pages, the caller has waited for vmcnt 0 since start(): the shared-memory reads are inline asm,
    // before which the compiler does not wait (it would drain the loads that consumed() issues).
    template <typename F>
    __device__ __forceinline__ void partial(const Act<PAGES>& act, float (&out)[ROWS], F&& consumed) {
        const int lane = threadIdx.x & 63;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) out[r] = 0.f;
        u32x4 pair[2];   // two shared-memory pages per round trip
#pragma unroll
        for (int j = 0; j < TOTAL; ++j) {
            if (j >= WINDOW && (j - WINDOW) % 2 == 0) {
                const auto at = (__attribute__((address_space(3))) const void*)(held + (j - WINDOW) * 64 + lane);
                asm volatile("ds_read_b128 %0, %2\n\tds_read_b128 %1, %2 offset:1024\n\ts_waitcnt lgkmcnt(0)"
                             : "=&v"(pair[0]), "=&v"(pair[1]) : "v"((unsigned)(uintptr_t)at) : "memory");
            }
            const u32x4 c = j < WINDOW ? w[j < WINDOW ? j : 0] : pair[(j - WINDOW) & 1];
            const float s = __half2float(__ushort_as_half(sc[j]));
            const int q = j % PAGES;
            out[j / PAGES] += (float)page_dot(make_uint4(c[0], c[1], c[2], c[3]), act.q + 8 * q, act.sum[q]) * (act.scale[q] * s);
            // page j is used up before any later load is issued: the compiler would otherwise hoist
            // the loads over the arithmetic, hold both sets of registers and spill
            asm volatile("" : "+v"(out[j / PAGES]) :: "memory");
            consumed(j);
        }
    }
    __device__ __forceinline__ void run(const Act<PAGES>& act, float (&out)[ROWS]) {
        partial(act, out, [](int) {});
#pragma unroll
        for (int o = 32; o > 0; o /= 2)   // all rows' wave reductions overlap
#pragma unroll
            for (int r = 0; r < ROWS; ++r) out[r] += __shfl_xor(out[r], o, 64);
    }
};

// ---- attention: one workgroup per query head ----------------------------------------------
// Each wave takes every eighth visible position with an online softmax (max, sum, 2 dims of
// output per lane); the waves combine in shared memory.
struct AttnShared {
    float part[WAVES][DIM + 2];
    float peak[WAVES];         // each wave's largest score
    float4 prob[WAVES][8];     // each wave's 32 unnormalized probabilities
};

// The head's older K/V rows for the first 8 x KV_ROWS positions, one load per lane and row.  They
// do not depend on this step, so they are loaded before the QKV weights start to stream.
constexpr int KV_ROWS = 32, BATCH = 8;
struct OldRows {
    unsigned k[KV_ROWS], v[KV_ROWS];
};
// row t, but never the current one: it is being written, and a copy of it left in this XCD's L2
// would be stale for the next token
__device__ __forceinline__ int old_row(int t, int current) { return min(t, max(current - 1, 0)); }

__device__ __forceinline__ void load_rows(OldRows& old, const half* keys, const half* values, int capacity, int current,
                                          int head) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const half* kc = keys + (size_t)(head >> 2) * capacity * DIM;
    const half* vc = values + (size_t)(head >> 2) * capacity * DIM;
#pragma unroll
    for (int i = 0; i < KV_ROWS; ++i) {
        const int off = (old_row(wave + WAVES * i, current) * DIM + 2 * lane) * 2;
        old.k[i] = ld32<0>(kc, off);
        old.v[i] = ld32<0>(vc, off);
    }
}

// Sums 2 N values per lane over the wave, N = 16 first: each step keeps half of the values and gives
// the other half to the lane O = 2 N away.  Lane l ends with the sum of value l >> 1, over the lanes
// of its parity; 31 shuffles where a separate reduction per value takes 192.
template <int N>
__device__ __forceinline__ void fold(float* s, int lane) {
    if constexpr (N > 0) {
        const bool upper = (lane & (2 * N)) != 0;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float keep = upper ? s[i + N] : s[i], give = upper ? s[i] : s[i + N];
            s[i] = keep + __shfl_xor(give, 2 * N, 64);
        }
        fold<N / 2>(s, lane);
    }
}

__device__ __forceinline__ void attend_body(OldRows& old, const half* q_buf, const half* kv_fresh, const half* keys, const half* values,
                                            half* attn_out, int capacity, int current, int head, AttnShared& sh,
                                            unsigned long long* stamps) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int kv = head >> 2, n = min(current + 1, capacity);
    const half* kc = keys + (size_t)kv * capacity * DIM;
    const half* vc = values + (size_t)kv * capacity * DIM;
    const half* kf = kv_fresh + (size_t)kv * 2 * DIM;
    unsigned qp, kp, vp;
    do {
        qp = ld32<POLL>(q_buf, (head * DIM + 2 * lane) * 2);
        kp = ld32<POLL>(kf, (2 * lane) * 2);
        vp = ld32<POLL>(kf, (DIM + 2 * lane) * 2);
    } while (!NOWAIT && (nan2(qp) || nan2(kp) || nan2(vp)));
    if (stamps && tid == 0) stamps[4] = __builtin_amdgcn_s_memrealtime();   // q, k, v have arrived
    const float q0 = __half2float(h_lo(qp)), q1 = __half2float(h_hi(qp));
    // the first 256 positions: one score per pair of lanes, one exponential per score
    static_assert(KV_ROWS == 32, "fold leaves value lane >> 1");
    float s[KV_ROWS];
#pragma unroll
    for (int i = 0; i < KV_ROWS; ++i) {
        if (wave + WAVES * i == current) { old.k[i] = kp; old.v[i] = vp; }
        s[i] = q0 * __half2float(h_lo(old.k[i])) + q1 * __half2float(h_hi(old.k[i]));
    }
    fold<KV_ROWS / 2>(s, lane);
    const bool visible = wave + WAVES * (lane >> 1) < n;
    const float score = visible ? (s[0] + __shfl_xor(s[0], 1, 64)) * 0.08838834764831845f : -INFINITY;   // / sqrt(128)
    float peak = score;
#pragma unroll
    for (int o = 32; o > 1; o /= 2) peak = fmaxf(peak, __shfl_xor(peak, o, 64));
    __syncthreads();   // sh shares memory with the last phase's activations
    if (lane == 0) sh.peak[wave] = peak;
    __syncthreads();
    float m = sh.peak[0];
#pragma unroll
    for (int w = 1; w < WAVES; ++w) m = fmaxf(m, sh.peak[w]);
    const float prob = visible ? __expf(score - m) : 0.f;
    if ((lane & 1) == 0) reinterpret_cast<float*>(sh.prob[wave])[lane >> 1] = prob;
    float l = prob, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int o = 32; o > 1; o /= 2) l += __shfl_xor(l, o, 64);
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");   // the wave's writes above come before its reads here
#pragma unroll
    for (int i = 0; i < KV_ROWS / 4; ++i) {
        const float4 p = sh.prob[wave][i];
        o0 += p.x * __half2float(h_lo(old.v[4 * i])) + p.y * __half2float(h_lo(old.v[4 * i + 1])) +
              p.z * __half2float(h_lo(old.v[4 * i + 2])) + p.w * __half2float(h_lo(old.v[4 * i + 3]));
        o1 += p.x * __half2float(h_hi(old.v[4 * i])) + p.y * __half2float(h_hi(old.v[4 * i + 1])) +
              p.z * __half2float(h_hi(old.v[4 * i + 2])) + p.w * __half2float(h_hi(old.v[4 * i + 3]));
    }
    auto batch = [&](int base_t, unsigned* ck, unsigned* cv) {   // positions base_t + 8 i, i < BATCH
        float sc[BATCH];
#pragma unroll
        for (int i = 0; i < BATCH; ++i) {
            if (base_t + WAVES * i == current) { ck[i] = kp; cv[i] = vp; }
            sc[i] = q0 * __half2float(h_lo(ck[i])) + q1 * __half2float(h_hi(ck[i]));
        }
#pragma unroll
        for (int o = 32; o > 0; o /= 2)
#pragma unroll
            for (int i = 0; i < BATCH; ++i) sc[i] += __shfl_xor(sc[i], o, 64);
#pragma unroll
        for (int i = 0; i < BATCH; ++i) {
            if (base_t + WAVES * i >= n) break;
            const float s = sc[i] * 0.08838834764831845f;   // 1 / sqrt(128)
            const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
            l = l * c + e;
            o0 = o0 * c + e * __half2float(h_lo(cv[i]));
            o1 = o1 * c + e * __half2float(h_hi(cv[i]));
            m = mn;
        }
    };
    for (int base_t = wave + WAVES * KV_ROWS; base_t < n; base_t += WAVES * BATCH) {   // longer contexts
        unsigned kk[BATCH], vv[BATCH];
#pragma unroll
        for (int i = 0; i < BATCH; ++i) {
            const int off = (old_row(base_t + WAVES * i, current) * DIM + 2 * lane) * 2;
            kk[i] = ld32<0>(kc, off);
            vv[i] = ld32<0>(vc, off);
        }
        batch(base_t, kk, vv);
    }
    __syncthreads();
    if (stamps && tid == 0) stamps[5] = __builtin_amdgcn_s_memrealtime();   // every wave has scanned its rows
    sh.part[wave][2 * lane] = o0;
    sh.part[wave][2 * lane + 1] = o1;
    if (lane == 0) { sh.part[wave][DIM] = m; sh.part[wave][DIM + 1] = l; }
    __syncthreads();
    if (wave == 0) {
        float M = -INFINITY, den = 0.f, r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) M = fmaxf(M, sh.part[w][DIM]);
#pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            const float c = (sh.part[w][DIM] == -INFINITY) ? 0.f : __expf(sh.part[w][DIM] - M);
            den += c * sh.part[w][DIM + 1];
            r0 += c * sh.part[w][2 * lane];
            r1 += c * sh.part[w][2 * lane + 1];
        }
        st32<COHERENT>(attn_out, (head * DIM + 2 * lane) * 2, pack_h(__float2half(r0 / den), __float2half(r1 / den)));
    }
    __syncthreads();   // the next phase reuses this shared memory
}

// ---- the layer's weights, caches and thresholds, one entry per layer ----------------------
struct LayerArgs {
    const int8_t* qkv_w; const half* qkv_s;
    const int8_t* o_w; const half* o_s;
    const int8_t* gu_w; const half* gu_s;
    const int8_t* dn_w; const half* dn_s;
    const half* input_norm; const half* post_norm;
    half* keys; half* values;
    float t_qkv, t_o, t_gu, t_dn;
};

constexpr int SLOTS = 64;      // copies of the hand-off buffers, one per layer executed
constexpr int MAX_COUNT = 32;  // layers per launch: a slot is used once in a launch
static_assert(SLOTS > MAX_COUNT, "no hand-off address is rewritten within a launch");
constexpr int KV_FRESH = KV_HEADS * 2 * DIM;
constexpr int GU_ROWS = 2 * FF / ((BLOCKS - HEADS) * WAVES);   // gate/up rows per wave, 224 workgroups
static_assert(GU_ROWS * (BLOCKS - HEADS) * WAVES == 2 * FF && GU_ROWS / 2 * WAVES <= 64, "gate/up rows divide exactly");

// The arrival flags: 32 workgroups' words share a 128-byte line and a kind's eight lines lie
// FLAG_STRIDE apart, so that 256 workgroups polling all of them do not queue at one memory channel.
#ifndef FLAG_STRIDE
#define FLAG_STRIDE 512   // 4608 and 16896 measured slower
#endif
static_assert(FLAG_STRIDE >= 4 * 128 && FLAG_STRIDE % 128 == 0, "four kinds of flags per stride");
__device__ __forceinline__ int flag_offset(int kind, int block) {
    return (block >> 5) * FLAG_STRIDE + kind * 128 + (block & 31) * 4;
}

struct LayerRun {
    const LayerArgs* layers;
    int first, count;
    const half* h_in; half* h_out;
    const half* cos; const half* sin; const int64_t* position; const int64_t* slot;
    int capacity; float eps;
    half* q_buf; half* kv_fresh; half* attn_buf; half* h2_buf; half* g_buf; half* h_buf;   // [SLOTS][...]
    unsigned* epoch;   // the last tag used
    unsigned* flags;   // at flag_offset(kind, b): the last tag for which workgroup b finished attention, o_proj, gate/up, down
    // optional, 24 per workgroup (100 MHz), of the launch's layer count / 2: [phase * 3 + {start, input
    // staged, rows done}]; attention has {start, inputs arrived, scanned}; [15 + kind] the await of
    // hand-off `kind` returned, [19 + kind] its rows were acknowledged by memory
    unsigned long long* stamps;
};

struct alignas(16) ProjShared {
    int8_t act_q[FF];        // the int8 activations of a phase
    int qsum[FF / 32];       // sum(q) per 32-value half-split
    float ascale[FF / 64];   // s = max|x| / 127 per 64-value split
    float ss[WAVES];
    alignas(16) half rows[64];   // this workgroup's outputs of o, gate/up (64) or down, stored 16 bytes at a time
    float rowval[24];        // QKV: this workgroup's 24 output rows, for the RoPE epilogue
};
// Shared memory of a workgroup.  The gate/up pages also make it larger than half of a CU's 160 KB, so
// every CU holds one workgroup.
constexpr int GU_HELD = GU_ROWS * PAGES4 - DEPTH;
struct alignas(16) Scratch {
    union { ProjShared proj; AttnShared attn; };
    uint4 gu[WAVES][GU_HELD][64];
};
static_assert(PAGE == 64 * sizeof(uint4), "a page is 16 bytes per lane");
static_assert(sizeof(Scratch) > 80 * 1024 && sizeof(Scratch) <= 160 * 1024, "one workgroup per CU");

// Layer `index` of the launch.  h of the layer before it is awaited here, except for the first.
// `qkv` holds this layer's QKV weights on entry and the next layer's on return: they load while
// this layer computes gate/up.
using QkvRows = Rows<3, PAGES4, 3 * PAGES4>;
__device__ __forceinline__ void run_layer(const LayerRun& S, int index, unsigned tag, Scratch& sh, QkvRows& qkv) {
    const LayerArgs& W = S.layers[S.first + index];
    const LayerArgs& N = S.layers[S.first + min(index + 1, S.count - 1)];   // the last layer reloads its own
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int g0 = __builtin_amdgcn_readfirstlane(blockIdx.x * WAVES + wave);   // this wave's index in the 2048-wave grid
    const int copy = (int)(tag % SLOTS), before = (int)((tag - 1) % SLOTS);
    const bool last = index == S.count - 1;
    const half* h_in = index == 0 ? S.h_in : S.h_buf + before * HIDDEN;
    half* h_out = last ? S.h_out : S.h_buf + copy * HIDDEN;
    half *q_buf = S.q_buf + copy * HIDDEN, *kv_fresh = S.kv_fresh + copy * KV_FRESH;
    half *attn_buf = S.attn_buf + copy * HIDDEN, *h2_buf = S.h2_buf + copy * HIDDEN, *g_buf = S.g_buf + copy * FF;
    unsigned long long* stamps = S.stamps && index == S.count / 2 ? S.stamps + blockIdx.x * 24 : nullptr;

    auto stamp = [&](int k) {
        if (stamps && tid == 0) stamps[k] = __builtin_amdgcn_s_memrealtime();
    };

    // Hand-offs to every workgroup: each producer raises one word once its rows are acknowledged by
    // memory, one wave of each consumer polls the words of all producers, workgroups first .. BLOCKS - 1
    // or first .. HEADS - 1.
    auto arrive = [&](int kind) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        stamp(19 + kind);
        if (tid == 0) st32<COHERENT>(S.flags, flag_offset(kind, blockIdx.x), tag);
    };
    auto await = [&](int kind, int first, int producers, unsigned value) {
        if (wave == 0 && !NOWAIT) {
            for (bool wait = true; wait;) {
                wait = false;
                if (lane * 4 < producers) {
                    const uint4 v = ld128<POLL>(S.flags, flag_offset(kind, first + 4 * lane));
                    wait = v.x != value || v.y != value || v.z != value || v.w != value;
                }
            }
        }
        __syncthreads();
        stamp(15 + kind);
    };

    stamp(0);
    // The new rows' RoPE factors (one row pair per thread) and position, also before the stream.
    const int n0 = blockIdx.x * 24 + 2 * tid, pos = (int)*S.position, slot = (int)*S.slot;
    half c = __float2half(0.f), s = c;
    if (tid < 12 && n0 < 5120) {
        c = S.cos[pos * DIM + (n0 % DIM) / 2];
        s = S.sin[pos * DIM + (n0 % DIM) / 2];
    }
    // The outputs of workgroups first .., n each, collected in sh.proj.rows: 2-byte stores of a vector take 4-8 us to
    // be acknowledged by memory.
    auto store_rows = [&](half* out, int n, int first) {
        __syncthreads();
        if (tid < n / 8)
            st128<COHERENT>(out, ((blockIdx.x - first) * n + 8 * tid) * 2, *reinterpret_cast<const uint4*>(sh.proj.rows + 8 * tid));
    };
    // The older K/V rows do not depend on the layer before.  They are not carried over from it as the
    // QKV weights are: 64 registers per lane, live in every workgroup through gate/up, make it spill.
    OldRows old;
    if (blockIdx.x < HEADS) load_rows(old, W.keys, W.values, S.capacity, slot, blockIdx.x);
    if (index > 0) await(3, 0, BLOCKS, tag - 1);

    // Every workgroup is done with the slot before this one: reset its sentinels.  It is next used
    // SLOTS - 1 layers from now.
    {
        const int lo = blockIdx.x * 16, hi = lo + 16;
        for (int i = lo + tid; i < hi; i += THREADS) {
            st16<COHERENT>(S.q_buf, (before * HIDDEN + i) * 2, (unsigned short)NAN16);
        }
        const int klo = blockIdx.x * 8, khi = klo + 8;
        for (int i = klo + tid; i < khi; i += THREADS)
            st16<COHERENT>(S.kv_fresh, (before * KV_FRESH + i) * 2, (unsigned short)NAN16);
    }

    // ======================= QKV: 6144 rows, 3 per wave =====================================
    {
        Act<PAGES4> act;
        prepare<HIDDEN, true>(h_in, W.input_norm, S.eps, W.t_qkv, sh.proj.act_q, sh.proj.qsum, sh.proj.ascale,
                                     sh.proj.ss, act);
        float out[3];
        stamp(1);
        qkv.run(act, out);
        stamp(2);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < 3; ++r) sh.proj.rowval[wave * 3 + r] = out[r];
        }
        __syncthreads();
        // RoPE + KV write for this workgroup's 24 output rows (12 pairs), one pair per thread
        if (tid < 12) {
            const half a0 = __float2half(sh.proj.rowval[2 * tid]);
            const half b0 = __float2half(sh.proj.rowval[2 * tid + 1]);
            if (n0 < HIDDEN) {   // query, no residual
                const int h = n0 / DIM, d = (n0 % DIM) / 2;
                const half u = __hsub(mul16(a0, c), mul16(b0, s));
                const half v = __hadd(mul16(b0, c), mul16(a0, s));
                st16<COHERENT>(q_buf, (h * DIM + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(q_buf, (h * DIM + d + 64) * 2, __half_as_ushort(v));
            } else if (n0 < 5120) {   // key: the cache and this launch's fresh row
                const int rel = n0 - 4096, kh = rel / DIM, d = (rel % DIM) / 2;
                const half u = __hsub(mul16(a0, c), mul16(b0, s));
                const half v = __hadd(mul16(b0, c), mul16(a0, s));
                const int base = (kh * S.capacity + slot) * DIM;
                st16<COHERENT>(W.keys, (base + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(W.keys, (base + d + 64) * 2, __half_as_ushort(v));
                const int fb = (kh * 2) * DIM;
                st16<COHERENT>(kv_fresh, (fb + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(kv_fresh, (fb + d + 64) * 2, __half_as_ushort(v));
            } else {   // value
                const int rel = n0 - 5120, kh = rel / DIM, dim = rel % DIM;
                const int base = (kh * S.capacity + slot) * DIM;
                st16<COHERENT>(W.values, (base + dim) * 2, __half_as_ushort(a0));
                st16<COHERENT>(W.values, (base + dim + 1) * 2, __half_as_ushort(b0));
                const int fb = (kh * 2 + 1) * DIM;
                st16<COHERENT>(kv_fresh, (fb + dim) * 2, __half_as_ushort(a0));
                st16<COHERENT>(kv_fresh, (fb + dim + 1) * 2, __half_as_ushort(b0));
            }
        }
    }

    // ======================= attention: one workgroup per head ==============================
    stamp(3);
    if (blockIdx.x < HEADS) {
        attend_body(old, q_buf, kv_fresh, W.keys, W.values, attn_buf, S.capacity, slot, blockIdx.x, sh.attn,
                    stamps);
        arrive(0);
    }

    // ======================= o_proj: 4096 rows, 2 per wave ==================================
    // gate/up is left to the 224 workgroups without an attention head: a CU streams at most twice its
    // share of the bandwidth (bench_cu_rate.hip), so one that attended first would finish last, and
    // 224 CUs saturate HBM.  All their pages load here, behind o's, while the others attend.
    stamp(6);
    const bool feeds = blockIdx.x >= HEADS;
    Rows<GU_ROWS, PAGES4, DEPTH, GU_HELD> gu;
    {
        const int row0 = 2 * g0;
        const unsigned residual = lane == 0 ? ld32<COHERENT>(h_in, row0 * 2) : 0u;
        Act<PAGES4> act;
        Rows<2, PAGES4, 2 * PAGES4> o;
        o.start(W.o_w + (size_t)row0 * 2048, W.o_s + (size_t)row0 * GPROW4);
        if (feeds) {
            const size_t first = (size_t)(g0 - HEADS * WAVES) * GU_ROWS;
            const int own = __builtin_amdgcn_readfirstlane(wave);
            gu.start(W.gu_w + first * 2048, W.gu_s + first * GPROW4, &sh.gu[own][0][0]);
        }
        await(0, 0, HEADS, tag);
        prepare<HIDDEN, false>(attn_buf, nullptr, 0.f, W.t_o, sh.proj.act_q, sh.proj.qsum,
                                     sh.proj.ascale, sh.proj.ss, act);
        float out[2];
        stamp(7);
        o.run(act, out);
        stamp(8);
        if (lane == 0) {
            sh.proj.rows[2 * wave] = __hadd(__float2half(out[0]), h_lo(residual));
            sh.proj.rows[2 * wave + 1] = __hadd(__float2half(out[1]), h_hi(residual));
        }
        store_rows(h2_buf, 2 * WAVES, 0);
        arrive(1);
    }

    // ======================= gate/up: 28672 rows, 16 per wave of 224 workgroups =============
    // down's weights and the next layer's QKV weights load into the registers gate/up's pages free, so
    // that they are in flight during its arithmetic and not during the two hand-offs after it.
    stamp(9);
    Rows<2, PAGESF, 2 * PAGESF> dn;
    dn.point(W.dn_w + (size_t)g0 * 2 * 7168, W.dn_s + (size_t)g0 * 2 * GPROWF);
    qkv.point(N.qkv_w + (size_t)g0 * 3 * 2048, N.qkv_s + (size_t)g0 * 3 * GPROW4);
    constexpr int DN = 2 * PAGESF, QKV = 3 * PAGES4;
    if (feeds) {
        Act<PAGES4> act;
        await(1, 0, BLOCKS, tag);
        prepare<HIDDEN, true>(h2_buf, W.post_norm, S.eps, W.t_gu, sh.proj.act_q, sh.proj.qsum,
                                    sh.proj.ascale, sh.proj.ss, act);
        float out[GU_ROWS];
        stamp(10);
        static_assert(GU_ROWS == 16 && DN + QKV <= GU_ROWS * PAGES4, "fold leaves row (lane >> 1) & 15");
        gu.partial(act, out, [&](int j) {
            if (j < DN) dn.load(j);
            else if (j < DN + QKV) qkv.load(j - DN);
        });
        // 17 shuffles for the 16 rows, then every pair of rows in its own lanes: one SiLU
        fold<GU_ROWS / 2>(out, lane);
        float row = out[0];
        row += __shfl_xor(row, 32, 64);
        row += __shfl_xor(row, 1, 64);
        const half gate = __float2half(row), up = __float2half(__shfl_xor(row, 2, 64));
        const float x = __half2float(gate);
        const half silu = __float2half(x / (1.f + expf(-x)));
        if (lane < 32 && (lane & 3) == 0) sh.proj.rows[GU_ROWS / 2 * wave + (lane >> 2)] = __hmul(silu, up);
        stamp(11);
        store_rows(g_buf, GU_ROWS / 2 * WAVES, HEADS);
        arrive(2);
    } else {
#pragma unroll
        for (int j = 0; j < DN; ++j) dn.load(j);
#pragma unroll
        for (int j = 0; j < QKV; ++j) qkv.load(j);
    }

    // ======================= down: 4096 rows, 2 per wave, 14336 wide ========================
    stamp(12);
    {
        const int row0 = 2 * g0;
        const unsigned residual = lane == 0 ? ld32<COHERENT>(h2_buf, row0 * 2) : 0u;
        Act<PAGESF> act;
        await(2, HEADS, BLOCKS - HEADS, tag);
        prepare<FF, false>(g_buf, nullptr, 0.f, W.t_dn, sh.proj.act_q, sh.proj.qsum, sh.proj.ascale,
                                 sh.proj.ss, act);
        float out[2];
        stamp(13);
        dn.run(act, out);
        stamp(14);
        if (lane == 0) {
            sh.proj.rows[2 * wave] = __hadd(__float2half(out[0]), h_lo(residual));
            sh.proj.rows[2 * wave + 1] = __hadd(__float2half(out[1]), h_hi(residual));
        }
        store_rows(h_out, 2 * WAVES, 0);
        if (!last) arrive(3);
    }
}

__global__ void __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(2)))
stream_layers_kernel(LayerRun S) {
    __shared__ Scratch sh;
    const unsigned e = ld32<COHERENT>(S.epoch, 0);
    QkvRows qkv;
    const LayerArgs& W = S.layers[S.first];
    const int g0 = __builtin_amdgcn_readfirstlane(threadIdx.x / 64) + blockIdx.x * WAVES;
    qkv.start(W.qkv_w + (size_t)g0 * 3 * 2048, W.qkv_s + (size_t)g0 * 3 * GPROW4);
    for (int i = 0; i < S.count; ++i) run_layer(S, i, e + 1 + i, sh, qkv);
    // Workgroup 0 has consumed the last layer's rows of every workgroup (attention's from the first 32,
    // gate/up's from the others), so all of them have read the epoch before it changes.
    if (blockIdx.x == 0 && threadIdx.x == 0) st32<COHERENT>(S.epoch, 0, e + S.count);
}

}  // namespace

// ---- host: the stream page layout ---------------------------------------------------------
// Production pack_weights packs [tile][half][output][split][column][16 bytes].  The ring wants
// [output row][page in row][lane][16 bytes] where lane l of page q is K [2048 q + 32 l, +32).
// A 16-byte unit is one (tile, chunk = half*outputs + output, split, column), so this is a
// permutation of 16-byte units -- the bytes, the nibble order and the scales are untouched.
torch::Tensor stream_pack(torch::Tensor prod, int64_t k) {
    TORCH_CHECK(prod.is_cuda() && prod.scalar_type() == torch::kInt8 && prod.dim() == 6 && prod.is_contiguous(),
                "expected pack_weights' contiguous int8 6-dim tensor");
    const int64_t tiles = prod.size(0), chunks = prod.size(1), splits = prod.size(2), columns = prod.size(3);
    const int64_t outputs = 2 * prod.size(5);
    TORCH_CHECK(splits * 64 == k && k % 2048 == 0, "stream_pack needs k = splits * 64");
    const int64_t pages = k / 2048, rows = tiles * columns * outputs;
    auto opts = prod.options();
    auto u = prod.reshape({tiles * chunks * splits * columns, 16});
    auto r = torch::arange(rows, opts.dtype(torch::kLong)).view({rows, 1, 1});
    auto q = torch::arange(pages, opts.dtype(torch::kLong)).view({1, pages, 1});
    auto l = torch::arange(64, opts.dtype(torch::kLong)).view({1, 1, 64});
    auto tile = torch::floor_divide(r, columns * outputs);
    auto rem = torch::remainder(r, columns * outputs);
    auto column = torch::floor_divide(rem, outputs);
    auto j = torch::remainder(rem, outputs);
    auto half = torch::remainder(l, 2);
    auto s = 32 * q + torch::floor_divide(l, 2);
    auto chunk = half * outputs + j;
    auto index = ((tile * chunks + chunk) * splits + s) * columns + column;
    auto out = u.index_select(0, index.reshape({-1}));
    return out.reshape({rows, pages, 64, 16}).contiguous();
}

// Per-layer table for stream_layers_kernel: stream-packed weights, transposed scales
// ([outputs][k/128] halves, so a page's 16 scales are contiguous), the norms, the caches and
// the TEAL thresholds.
torch::Tensor pack_stream_layers(std::vector<torch::Tensor> qkv_w, std::vector<torch::Tensor> qkv_s,
                                 std::vector<torch::Tensor> o_w, std::vector<torch::Tensor> o_s,
                                 std::vector<torch::Tensor> gu_w, std::vector<torch::Tensor> gu_s,
                                 std::vector<torch::Tensor> dn_w, std::vector<torch::Tensor> dn_s,
                                 std::vector<torch::Tensor> input_norm, std::vector<torch::Tensor> post_norm,
                                 std::vector<torch::Tensor> keys, std::vector<torch::Tensor> values,
                                 torch::Tensor thresholds) {
    const size_t n = qkv_w.size();
    TORCH_CHECK(n > 0 && n <= 32 && qkv_s.size() == n && o_w.size() == n && o_s.size() == n && gu_w.size() == n &&
                    gu_s.size() == n && dn_w.size() == n && dn_s.size() == n && input_norm.size() == n &&
                    post_norm.size() == n && keys.size() == n && values.size() == n,
                "one entry per layer in every list");
    auto t = thresholds.to(torch::kCPU, torch::kFloat).contiguous();
    TORCH_CHECK(t.numel() == (int64_t)n * 4, "expected thresholds [layers, 4]");
    auto half_ptr = [](const torch::Tensor& x) { return reinterpret_cast<half*>(x.data_ptr<at::Half>()); };
    std::vector<LayerArgs> table(n);
    for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK(qkv_w[i].scalar_type() == torch::kInt8 && o_w[i].scalar_type() == torch::kInt8 &&
                        gu_w[i].scalar_type() == torch::kInt8 && dn_w[i].scalar_type() == torch::kInt8 &&
                        qkv_w[i].is_contiguous() && o_w[i].is_contiguous() && gu_w[i].is_contiguous() &&
                        dn_w[i].is_contiguous(),
                    "expected stream_pack'd int8 weights");
        TORCH_CHECK(qkv_w[i].numel() == (int64_t)QKV_N * HIDDEN / 2 && o_w[i].numel() == (int64_t)HIDDEN * HIDDEN / 2 &&
                        gu_w[i].numel() == (int64_t)2 * FF * HIDDEN / 2 && dn_w[i].numel() == (int64_t)HIDDEN * FF / 2,
                    "unexpected stream weight size");
        TORCH_CHECK(qkv_s[i].numel() == (int64_t)QKV_N * HIDDEN / GROUP &&
                        o_s[i].numel() == (int64_t)HIDDEN * HIDDEN / GROUP &&
                        gu_s[i].numel() == (int64_t)2 * FF * HIDDEN / GROUP &&
                        dn_s[i].numel() == (int64_t)HIDDEN * FF / GROUP,
                    "expected transposed scales [outputs][k/128]");
        TORCH_CHECK(keys[i].dim() == 4 && keys[i].size(1) == KV_HEADS && keys[i].size(3) == DIM &&
                        keys[i].is_contiguous() && values[i].sizes() == keys[i].sizes() && values[i].is_contiguous(),
                    "expected static caches [1, 8, capacity, 128]");
        TORCH_CHECK(input_norm[i].numel() == HIDDEN && post_norm[i].numel() == HIDDEN, "expected 4096-wide norms");
        const float* ti = t.data_ptr<float>() + 4 * i;
        table[i] = LayerArgs{reinterpret_cast<const int8_t*>(qkv_w[i].data_ptr()),
                             half_ptr(qkv_s[i]),
                             reinterpret_cast<const int8_t*>(o_w[i].data_ptr()),
                             half_ptr(o_s[i]),
                             reinterpret_cast<const int8_t*>(gu_w[i].data_ptr()),
                             half_ptr(gu_s[i]),
                             reinterpret_cast<const int8_t*>(dn_w[i].data_ptr()),
                             half_ptr(dn_s[i]),
                             half_ptr(input_norm[i]),
                             half_ptr(post_norm[i]),
                             half_ptr(keys[i]),
                             half_ptr(values[i]),
                             ti[0], ti[1], ti[2], ti[3]};
    }
    auto host = torch::from_blob(table.data(), {(int64_t)(n * sizeof(LayerArgs))}, torch::kUInt8);
    return host.to(qkv_w[0].device());
}

// scratch layout (bytes), SLOTS copies each: q 8 KB | new K/V row 4 KB | attention 8 KB | h2 8 KB |
// g 28 KB | h 8 KB; then the flags
constexpr int64_t S_Q = 0, S_KV = S_Q + (int64_t)SLOTS * HIDDEN * 2, S_ATTN = S_KV + (int64_t)SLOTS * KV_FRESH * 2,
                  S_H2 = S_ATTN + (int64_t)SLOTS * HIDDEN * 2, S_G = S_H2 + (int64_t)SLOTS * HIDDEN * 2,
                  S_H = S_G + (int64_t)SLOTS * FF * 2, S_FLAGS = S_H + (int64_t)SLOTS * HIDDEN * 2,
                  S_END = S_FLAGS + 8 * FLAG_STRIDE;

int64_t stream_scratch_bytes() { return S_END; }

// Decoder layers first .. first + count - 1 in one launch.  epoch: one int32, zeroed once and kept;
// scratch: stream_scratch_bytes(), filled with 0xFF bytes once (0xFFFF is an fp16 NaN) and kept.
torch::Tensor stream_layers(torch::Tensor h_in, torch::Tensor table, int64_t first, int64_t count, int64_t capacity,
                            double eps, torch::Tensor cos, torch::Tensor sin, torch::Tensor position,
                            torch::Tensor slot, torch::Tensor scratch, torch::Tensor epoch,
                            std::optional<torch::Tensor> stamps) {
    TORCH_CHECK(h_in.is_cuda() && h_in.scalar_type() == torch::kHalf && h_in.numel() == HIDDEN &&
                    h_in.is_contiguous(), "expected a contiguous fp16 hidden state of 4096");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kUInt8 && table.numel() % sizeof(LayerArgs) == 0,
                "expected a table from pack_stream_layers");
    const int64_t entries = table.numel() / (int64_t)sizeof(LayerArgs);
    TORCH_CHECK(first >= 0 && count >= 1 && count <= MAX_COUNT && first + count <= entries, "layers outside the table");
    TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kInt32 && scratch.numel() * 4 >= stream_scratch_bytes(),
                "scratch smaller than stream_scratch_bytes()");
    TORCH_CHECK(epoch.is_cuda() && epoch.scalar_type() == torch::kInt32 && epoch.numel() >= 1, "epoch: int32[1]");
    TORCH_CHECK(capacity > 0 && capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(h_in.device());
    auto h_out = torch::empty_like(h_in);
    auto base = reinterpret_cast<char*>(scratch.data_ptr());
    LayerRun S;
    S.layers = reinterpret_cast<const LayerArgs*>(table.data_ptr());
    S.first = (int)first;
    S.count = (int)count;
    S.h_in = reinterpret_cast<const half*>(h_in.data_ptr<at::Half>());
    S.h_out = reinterpret_cast<half*>(h_out.data_ptr<at::Half>());
    S.cos = reinterpret_cast<const half*>(cos.data_ptr<at::Half>());
    S.sin = reinterpret_cast<const half*>(sin.data_ptr<at::Half>());
    S.position = position.data_ptr<int64_t>();
    S.slot = slot.data_ptr<int64_t>();
    S.capacity = (int)capacity;
    S.eps = (float)eps;
    S.q_buf = reinterpret_cast<half*>(base + S_Q);
    S.kv_fresh = reinterpret_cast<half*>(base + S_KV);
    S.attn_buf = reinterpret_cast<half*>(base + S_ATTN);
    S.h2_buf = reinterpret_cast<half*>(base + S_H2);
    S.g_buf = reinterpret_cast<half*>(base + S_G);
    S.h_buf = reinterpret_cast<half*>(base + S_H);
    S.epoch = reinterpret_cast<unsigned*>(epoch.data_ptr());
    S.flags = reinterpret_cast<unsigned*>(base + S_FLAGS);
    TORCH_CHECK(!stamps || (stamps->is_cuda() && stamps->scalar_type() == torch::kInt64 &&
                            stamps->numel() >= (int64_t)BLOCKS * 24), "stamps: int64 [24 per workgroup]");
    S.stamps = stamps ? reinterpret_cast<unsigned long long*>(stamps->data_ptr()) : nullptr;
    stream_layers_kernel<<<BLOCKS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stream_pack", &stream_pack, "Permute production pack_weights into the ring's page order",
          pybind11::arg("weights"), pybind11::arg("k"));
    m.def("pack_stream_layers", &pack_stream_layers,
          "Device table of stream-packed per-layer weights, norms, caches and thresholds");
    m.def("stream_scratch_bytes", &stream_scratch_bytes, "Scratch bytes stream_layers needs");
    m.def("stream_layers", &stream_layers, "Consecutive Mistral-7B decoder layers in one launch (W4A8, batch 1)",
          pybind11::arg("h_in"), pybind11::arg("table"), pybind11::arg("first"), pybind11::arg("count"),
          pybind11::arg("capacity"), pybind11::arg("eps"), pybind11::arg("cos"), pybind11::arg("sin"),
          pybind11::arg("position"), pybind11::arg("slot"), pybind11::arg("scratch"), pybind11::arg("epoch"),
          pybind11::arg("stamps") = std::nullopt);
}
