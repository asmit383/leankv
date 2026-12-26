// decode_stream_layer.cu — one Mistral-7B decoder layer per launch, batch 1, W4A8.
//
// The layer is the E1 stream shape of bench_w4a8_stream.hip (32 KB of int4 weights per
// tile, a 16-page (16 KB) LDS ring per wave, 128-bit `buffer_load_lds`, the lane's 64
// activations held in registers, one `ds_read_b128` per page) driven by
// sentinel-in-the-payload hand-offs (bench_sentinel.hip) instead of arrival counters.
//
//   256 workgroups x 8 waves, one workgroup per CU.  Every workgroup runs every phase in
//   the layer's dependency order; a phase's output rows are divided exactly over the 2048
//   waves (QKV 3 rows/wave, o 2, gate/up 14, down 2), so no workgroup is idle in any phase.
//
//   QKV       6144 rows  input RMSNorm + W4A8 + RoPE + the new K/V row
//   attention 32 heads   4 workgroups per head over the visible positions
//   o_proj    4096 rows  W4A8 + residual -> h2
//   gate/up  28672 rows  post-attention RMSNorm + W4A8 + SiLU(gate)*up -> g
//   down      4096 rows  W4A8 over 14336 + residual -> h_out
//
// Hand-offs are values, not flags.  Every buffer a phase writes and a later phase reads is
// filled with the fp16 NaN sentinel; the consumer loads exactly the bytes it will use and
// retries while any of them is still NaN, so it waits only for its own inputs and never for
// a phase.  One layer has four of them, because its dependency chain has four edges:
//
//   QKV -> attention        q_buf, kv_fresh (the new K/V row)
//   attention -> o_proj     attn_buf
//   o_proj -> gate/up       h2_buf
//   gate/up -> down         g_buf
//
// Three is the count for the *cross-layer* wavefront (QKV+gate/up of adjacent layers in one
// group), not for one layer: gate/up needs h2 = h + o(attn), so no schedule can start it
// before attention and o have finished.  This kernel is the body of that wavefront; run it
// once per layer and the layer boundary is a launch, as in the 1400 plan's K1/K2.
//
// The buffers come in two copies and the kernel rotates them on a device-side epoch: a
// launch writes copy `e & 1` and resets copy `(e ^ 1) & 1`, which the *previous* launch
// finished with (launches on one stream are ordered), so no reset is ever on the critical
// path and no reset can race a reader.  The epoch is read by every workgroup in its first
// instructions and advanced by workgroup 0 at the end; workgroup 0 cannot reach the end
// before every other workgroup has produced the values it consumes (its down phase polls
// their gate/up output), so every workgroup has read the epoch before it is advanced.
//
// Deadlock freedom: the grid is exactly the CU count and the block needs 157 KB of LDS, so
// every workgroup is resident from the first cycle; a consumer therefore always has its
// producer resident.  The dependency graph above is acyclic and each workgroup walks it in
// order, so no cycle of waits exists.
//
// Arithmetic is the production W4A8 of sparse_int4_ext_wave64_direct.cu: int4 weights with
// an fp16 scale per 128 inputs, activations quantized to int8 per 64-row split
// (s = max|x| / 127, TEAL threshold first), `v_dot4_i32_i8`, sum((n - 8) q) = acc - 8 sum(q),
// RMSNorm with LlamaRMSNorm's fp16 roundings, RoPE with both products at fp16, residual in
// o_proj/down, SiLU(gate)*up in the gate/up epilogue.
//
// The weight tensor is the production pack_weights layout permuted once at load into the
// page order the ring wants (stream_pack): each 16-byte unit (one output, 32 K values, low
// nibble = the first four, high nibble = the next four) is moved, never rewritten, so the
// quantization, the nibble order and the scales are the production ones.  The permutation is
// checked against the original int4 matrix in test_decode_stream_layer.py's shape table.
//
// Expected: QKV 3.0 + attention 2 + o 2.5 + gate/up 10 + down 6.5 us = 24 us per layer on
// MI350X at the 6.35 TB/s E1 stream rate (109 MB of weights + 3.4 MB of scales + 13 MB of
// re-read activation vectors); 22 us needs the staged vector re-reads and the four ~1.4 us
// hand-offs to be hidden, which is the next measurement.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 ... (build with test_decode_stream_layer.py,
//   which calls ext_build.load_ext("decode_stream_layer")); -DRING=15 if the 157 KB static
//   allocation does not fit.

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
constexpr int WAVE_ITEMS = BLOCKS * WAVES;        // 2048 waves
constexpr int PAGE = 1024;                        // bytes of int4 per ring page (2048 K)
#ifndef RING
#define RING 16                                   // pages per wave (16 KB -> 128 KB per CU)
#endif
#define STREAM_STR_(x) #x
#define STREAM_STR(x) STREAM_STR_(x)
constexpr int PAGES4 = HIDDEN / 2048;             // 2 pages per 4096-wide row
constexpr int PAGESF = FF / 2048;                 // 7 pages per 14336-wide row
static_assert((RING & (RING - 1)) == 0 && RING >= 4, "RING must be a power of two");
static_assert(2 * PAGESF <= RING, "down's whole wave must fit the ring at once");
constexpr int GPROW4 = HIDDEN / GROUP;            // 32 scales per 4096-wide row
constexpr int GPROWF = FF / GROUP;                // 112 scales per 14336-wide row
constexpr unsigned NAN16 = 0x7E00u;               // fp16 NaN, the sentinel
constexpr unsigned NAN32 = 0x7FC00000u;           // fp32 NaN, the sentinel for partials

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

__device__ __forceinline__ bool isnan16(unsigned v) {
    return (v & 0x7C00u) == 0x7C00u && (v & 0x03FFu) != 0u;
}
__device__ __forceinline__ bool anynan(const uint4& r) {
    return isnan16(r.x & 0xFFFFu) || isnan16(r.x >> 16) || isnan16(r.y & 0xFFFFu) || isnan16(r.y >> 16) ||
           isnan16(r.z & 0xFFFFu) || isnan16(r.z >> 16) || isnan16(r.w & 0xFFFFu) || isnan16(r.w >> 16);
}
__device__ __forceinline__ bool nan2(unsigned v) { return isnan16(v & 0xFFFFu) || isnan16(v >> 16); }
__device__ __forceinline__ bool nan32(unsigned v) {
    return (v & 0x7F800000u) == 0x7F800000u && (v & 0x007FFFFFu) != 0u;
}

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

// ---- the per-wave ring --------------------------------------------------------------------
// A wave owns RING pages.  A page is 1 KB of weights (16 B per lane) plus that page's 16
// group scales (32 B, copied by two lanes).  Pages are issued in the order they are consumed,
// so `s_waitcnt vmcnt(n)` with the in-order vector-memory counter is enough: two ops per page.
// The ring arrays live in the kernel (see the issue/prefetch lambdas there) so the direct
// to-LDS copies use the same address-space-3 pointer form as bench_w4a8_stream.hip.
struct Ring {
    __amdgpu_buffer_rsrc_t wd, sd;
    int wave, lane, row0, pages, total, gprow, issued, cur_r, cur_q;

    __device__ __forceinline__ void init(const int8_t* weights, const half* scales, int row0_, int pages_,
                                         int total_, int gprow_, int wave_, int lane_) {
        wd = rsrc(weights); sd = rsrc(scales);
        wave = wave_; lane = lane_; row0 = row0_; pages = pages_; total = total_; gprow = gprow_;
        issued = 0; cur_r = 0; cur_q = 0;
    }
    __device__ __forceinline__ int slot() const { return issued & (RING - 1); }
    __device__ __forceinline__ int woff() const {
        return (int)(((long long)(row0 + cur_r) * pages + cur_q) * PAGE + lane * 16);
    }
    __device__ __forceinline__ int soff() const {
        return (int)(((long long)(row0 + cur_r) * gprow + cur_q * 16) * 2);
    }
    __device__ __forceinline__ void next() {
        ++issued;
        if (++cur_q == pages) { cur_q = 0; ++cur_r; }
    }
    // all issued pages are in the ring (short phases: the whole wave is one round trip)
    __device__ __forceinline__ void drain() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
    // RING-1 pages are in flight; the oldest two ops (one page) are complete
    __device__ __forceinline__ void step() {
        asm volatile("s_waitcnt vmcnt(" STREAM_STR(2 * (RING - 1)) ")" ::: "memory");
    }
};

// ---- staging and int8 quantization of one phase's activation vector -----------------------
// The lane mapping is the ring's: page q of a row is K [2048 q, 2048 q + 2048) and lane l
// owns 16 bytes of it, K [2048 q + 32 l, + 32).  A 64-value split is therefore lanes 2s and
// 2s+1, and a 32-value half-split is one lane -- the same split boundaries, the same
// s = max|x|/127 and the same sum(q) as quantize_split<4> in the production kernel, so the
// int8 values and the -8 sum(q) correction are identical.
template <int K, bool POLLED, bool NORM>
__device__ __forceinline__ void prepare(const half* src, const half* norm, float eps, float threshold, unsigned short* act_half,
                        int8_t* act_q, int* qsum, float* ascale, float* inv_slot, float* ss_slot) {
    static_assert(!NORM || K == HIDDEN, "the fused RMSNorm is 4096 wide");
    constexpr int PASSES = (K + 4095) / 4096;
    const int t = threadIdx.x;
    float ss = 0.f;
    for (int p = 0; p < PASSES; ++p) {
        const int base = p * 4096, n = (K - base < 4096) ? K - base : 4096;
        if (t * 8 < n) {
            const int k = base + t * 8;
            uint4 raw;
            if (POLLED) {
                // the sentinel retry: this thread waits only for the 16 bytes it will read
                do {
                    raw = ld128<POLL>(src, k * 2);
                    if (anynan(raw)) __builtin_amdgcn_s_sleep(2);
                } while (anynan(raw));
            } else {
                // h_in is only read in this launch (the previous layer's output, or the caller's),
                // so a normal cached load is right: the 8 KB stays in the per-XCD L2 for the other
                // workgroups instead of being fetched from HBM 256 times.
                raw = ld128<0>(src, k * 2);
            }
            *reinterpret_cast<uint4*>(act_half + t * 8) = raw;
            if (NORM) {
                const half* h = reinterpret_cast<const half*>(&raw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = __half2float(h[j]);
                    ss += v * v;
                }
            }
        }
        if (NORM) {
            ss = wave_sum(ss);
            if ((t & 63) == 0) ss_slot[t >> 6] = ss;
            __syncthreads();
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < WAVES; ++w) total += ss_slot[w];
            // as PyTorch and the RMSNorm kernel: one fp32 reciprocal square root
            *inv_slot = (float)(1.0 / sqrt((double)(total * (1.f / HIDDEN) + eps)));
            __syncthreads();
        }
        if (t * 8 < n) {
            const int k = base + t * 8;
            uint4 nraw = make_uint4(0, 0, 0, 0);
            if (NORM) nraw = *reinterpret_cast<const uint4*>(norm + k);
            const half* hw = reinterpret_cast<const half*>(&nraw);
            const float inv = NORM ? *inv_slot : 0.f;
            float v[8], m = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = __half2float(__ushort_as_half(act_half[t * 8 + j]));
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
            for (int o = 1; o < 4; o *= 2) sum += __shfl_xor(sum, o, 64);         // this lane's 32
            *reinterpret_cast<int*>(act_q + k) = q0;
            *reinterpret_cast<int*>(act_q + k + 4) = q1;
            if ((t & 3) == 0) qsum[k >> 5] = sum;
            if ((t & 7) == 0) ascale[k >> 6] = scale;
        }
    }
    __syncthreads();
}

// ---- attention: one workgroup per query head, 4 workgroups per head's positions ----------
// The workgroup splits the visible positions over its 8 waves (t = chunk + 4*wave mod 32),
// each wave keeps an online softmax (max, sum, 2 dims of output per lane) and the waves
// combine in shared memory.  Four workgroups per head cover the positions in parallel and
// the chunk-0 workgroup combines the four partials it polls out of the hand-off buffer.
struct AttnShared {
    float q[DIM];
    float kc[DIM], vc[DIM];      // the current position's K and V row
    float part[WAVES][DIM + 2];  // this workgroup's per-wave partials
    float other[3][DIM + 2];     // the other three workgroups' partials (chunk 0)
    float scratch[WAVES];
};

// part_out: this copy's partials [HEADS][4][DIM + 2] floats.  attn_out: this copy's attention
// output [HEADS * DIM] halves, written by the chunk-0 workgroup.
__device__ __forceinline__ void attend_body(const half* q_buf, const half* kv_fresh, const half* keys, const half* values,
                            half* attn_out, int capacity, int current, int head, int chunk, int copy,
                            float* part_out, AttnShared& sh) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int kv = head >> 2;
    const int n = min(current + 1, capacity);
    const half* kc = keys + (size_t)kv * capacity * DIM;
    const half* vc = values + (size_t)kv * capacity * DIM;
    const half* kf = kv_fresh + (size_t)copy * (KV_HEADS * 2 * DIM) + (size_t)kv * 2 * DIM;
    const half* vf = kf + DIM;
    if (wave == 0) {
        unsigned qp, kp, vp;
        do { qp = ld32<POLL>(q_buf, (head * DIM + 2 * lane) * 2); } while (nan2(qp));
        do { kp = ld32<POLL>(kf, (2 * lane) * 2); } while (nan2(kp));
        do { vp = ld32<POLL>(vf, (2 * lane) * 2); } while (nan2(vp));
        sh.q[2 * lane] = __half2float(h_lo(qp));
        sh.q[2 * lane + 1] = __half2float(h_hi(qp));
        sh.kc[2 * lane] = __half2float(h_lo(kp));
        sh.kc[2 * lane + 1] = __half2float(h_hi(kp));
        sh.vc[2 * lane] = __half2float(h_lo(vp));
        sh.vc[2 * lane + 1] = __half2float(h_hi(vp));
    }
    __syncthreads();

    float m = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
    // Eight positions' K and V per round trip, as decode_attention prefetches its rows: the
    // score of one position depends on its row, so without this each position costs a full
    // memory latency.
    for (int base_t = chunk + 4 * wave; base_t < n; base_t += 32 * 8) {
        unsigned kk[8], vv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = base_t + 32 * i;
            if (t < n && t != current) {
                kk[i] = *reinterpret_cast<const unsigned*>(kc + (size_t)t * DIM + 2 * lane);
                vv[i] = *reinterpret_cast<const unsigned*>(vc + (size_t)t * DIM + 2 * lane);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = base_t + 32 * i;
            if (t >= n) continue;
            float k0, k1, v0, v1;
            if (t == current) {
                k0 = sh.kc[2 * lane]; k1 = sh.kc[2 * lane + 1];
                v0 = sh.vc[2 * lane]; v1 = sh.vc[2 * lane + 1];
            } else {
                const float2 kf2 = __half22float2(*reinterpret_cast<const half2*>(&kk[i]));
                const float2 vf2 = __half22float2(*reinterpret_cast<const half2*>(&vv[i]));
                k0 = kf2.x; k1 = kf2.y; v0 = vf2.x; v1 = vf2.y;
            }
            float s = sh.q[2 * lane] * k0 + sh.q[2 * lane + 1] * k1;
            s = wave_sum(s);
            s *= 0.08838834764831845f;   // 1 / sqrt(128)
            const float mn = fmaxf(m, s);
            const float c = __expf(m - mn), e = __expf(s - mn);
            l = l * c + e;
            o0 = o0 * c + e * v0;
            o1 = o1 * c + e * v1;
            m = mn;
        }
    }
    sh.part[wave][2 * lane] = o0;
    sh.part[wave][2 * lane + 1] = o1;
    if (lane == 0) { sh.part[wave][DIM] = m; sh.part[wave][DIM + 1] = l; }
    __syncthreads();

    float M = -INFINITY, den = 0.f, r0 = 0.f, r1 = 0.f;
    if (wave == 0) {
#pragma unroll
        for (int w = 0; w < WAVES; ++w) M = fmaxf(M, sh.part[w][DIM]);
#pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            const float c = (sh.part[w][DIM] == -INFINITY) ? 0.f : __expf(sh.part[w][DIM] - M);
            den += c * sh.part[w][DIM + 1];
            r0 += c * sh.part[w][2 * lane];
            r1 += c * sh.part[w][2 * lane + 1];
        }
        // unnormalized (max, sum, output) of this chunk; the combiner applies the log-sum-exp
        // weights across the four chunks, so the per-chunk normalisation must not be applied here
        float* p = part_out + (size_t)(head * 4 + chunk) * (DIM + 2);
        st32<COHERENT>(p, (2 * lane) * 4, __float_as_uint(r0));
        st32<COHERENT>(p, (2 * lane + 1) * 4, __float_as_uint(r1));
        if (lane == 0) {
            st32<COHERENT>(p, DIM * 4, __float_as_uint(M));
            st32<COHERENT>(p, (DIM + 1) * 4, __float_as_uint(den));
        }
    }
    __syncthreads();

    if (chunk == 0 && wave == 0) {
        // chunk 0 combines the head's four partials
#pragma unroll
        for (int c = 1; c < 4; ++c) {
            const float* p = part_out + (size_t)(head * 4 + c) * (DIM + 2);
            for (int i = lane; i < DIM + 2; i += 64) {
                unsigned v;
                do { v = ld32<POLL>(p, i * 4); } while (nan32(v));
                sh.other[c - 1][i] = __uint_as_float(v);
            }
        }
        __builtin_amdgcn_wave_barrier();
        float big = M;
#pragma unroll
        for (int c = 0; c < 3; ++c) big = fmaxf(big, sh.other[c][DIM]);
        float dsum = (M == -INFINITY) ? 0.f : __expf(M - big) * den;
        float a0 = (M == -INFINITY) ? 0.f : __expf(M - big) * r0;
        float a1 = (M == -INFINITY) ? 0.f : __expf(M - big) * r1;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float cc = (sh.other[c][DIM] == -INFINITY) ? 0.f : __expf(sh.other[c][DIM] - big);
            dsum += cc * sh.other[c][DIM + 1];
            a0 += cc * sh.other[c][2 * lane];
            a1 += cc * sh.other[c][2 * lane + 1];
        }
        const half ha = __float2half(dsum > 0.f ? a0 / dsum : 0.f);
        const half hb = __float2half(dsum > 0.f ? a1 / dsum : 0.f);
        st32<COHERENT>(attn_out, (head * DIM + 2 * lane) * 2, pack_h(ha, hb));
    }
    // the other waves must not start the o_proj phase, which reuses this shared memory,
    // before the combiner has finished reading the partials
    __syncthreads();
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

struct LayerRun {
    const LayerArgs* layers;
    const half* h_in; half* h_out;
    const half* cos; const half* sin; const int64_t* position; const int64_t* slot;
    int capacity; float eps;
    half* q_buf; half* kv_fresh; half* attn_buf; half* h2_buf; half* g_buf;
    float* attn_part;
    unsigned* epoch;
    unsigned long long* stamps;   // optional: 5 per workgroup, the start of each phase (100 MHz)
};

// LDS: 8 waves x 16 pages x 1 KB = 128 KB of weights, 4 KB of page scales, and one 25 KB
// scratch that is the projection staging/quantization during a projection phase and the
// attention state during the attention phase (they never overlap in time).
struct alignas(16) ProjShared {
    unsigned short act_half[HIDDEN];   // the phase's input (fp16 bits), one 4096-value pass at a time
    int8_t act_q[FF];        // the int8 activations the waves read
    int qsum[FF / 32];       // sum(q) per 32-value half-split
    float ascale[FF / 64];   // s = max|x| / 127 per 64-value split
    float inv;
    float ss[WAVES];
    float rowval[24];        // QKV: this workgroup's 24 output rows, for the RoPE epilogue
};
union alignas(16) Scratch {
    ProjShared proj;
    AttnShared attn;
};

static_assert(3 * PAGES4 < RING && 2 * PAGES4 < RING && 2 * PAGESF < RING, "QKV, o_proj and down shares fit the ring");
__global__ void __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(2)))
stream_layer_kernel(LayerRun S, int layer) {
    __shared__ __attribute__((aligned(16))) uint4 ring_all[WAVES][RING][64];
    __shared__ __attribute__((aligned(16))) half sring_all[WAVES][RING][16];
    __shared__ Scratch sh;

    const LayerArgs& W = S.layers[layer];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int g = blockIdx.x * WAVES + wave;   // this wave's index in the 2048-wave grid
    const unsigned e = ld32<COHERENT>(S.epoch, 0);
    const int copy = (int)(e & 1u), other = copy ^ 1;

    // Ring access, in the kernel so the direct-to-LDS copies keep the shared arrays' address
    // space (the form bench_w4a8_stream.hip uses).
    auto issue = [&](Ring& R) {
        if (R.issued >= R.total) return;
        // The pointer is the page's start for every lane: the hardware adds the lane's own 16 bytes.  A
        // pointer that differs per lane makes the compiler issue the load once per lane (64 loads a
        // page), which also breaks the vmcnt arithmetic of Ring::step().
        const int wv = __builtin_amdgcn_readfirstlane(R.wave);
        const int slot = __builtin_amdgcn_readfirstlane(R.slot()), wo = R.woff(), so = R.soff();
        __builtin_amdgcn_raw_ptr_buffer_load_lds(
            R.wd, (__attribute__((address_space(3))) void*)&ring_all[wv][slot][0], 16, (unsigned)wo, 0, 0,
            STREAM);
        if (R.lane < 2)
            __builtin_amdgcn_raw_ptr_buffer_load_lds(
                R.sd, (__attribute__((address_space(3))) void*)&sring_all[wv][slot][0], 16,
                (unsigned)(so + R.lane * 16), 0, 0, STREAM);
        R.next();
    };
    auto prefetch = [&](Ring& R, int n) {
        while (R.issued < n) issue(R);
    };
    auto weight = [&](const Ring& R, int slot) { return ring_all[R.wave][slot][R.lane]; };
    auto wscale = [&](const Ring& R, int slot) { return sring_all[R.wave][slot][R.lane >> 2]; };

    // Rotate: reset the copy the previous launch used.  Launches on one stream are ordered,
    // so its readers are done; this copy is next written a launch from now, so nothing can
    // poll it before it is clean.
    {
        const int lo = blockIdx.x * 16, hi = lo + 16;
        for (int i = lo + tid; i < hi; i += THREADS) {
            st16<COHERENT>(S.q_buf, (other * HIDDEN + i) * 2, (unsigned short)NAN16);
            st16<COHERENT>(S.attn_buf, (other * HIDDEN + i) * 2, (unsigned short)NAN16);
            st16<COHERENT>(S.h2_buf, (other * HIDDEN + i) * 2, (unsigned short)NAN16);
        }
        const int klo = blockIdx.x * 8, khi = klo + 8;
        for (int i = klo + tid; i < khi; i += THREADS)
            st16<COHERENT>(S.kv_fresh, (other * (KV_HEADS * 2 * DIM) + i) * 2, (unsigned short)NAN16);
        const int glo = blockIdx.x * 56, ghi = glo + 56;
        for (int i = glo + tid; i < ghi; i += THREADS)
            st16<COHERENT>(S.g_buf, (other * FF + i) * 2, (unsigned short)NAN16);
        const int plo = blockIdx.x * 65, phi = plo + 65;
        for (int i = plo + tid; i < phi; i += THREADS)
            st32<COHERENT>(S.attn_part, (other * (HEADS * 4 * (DIM + 2)) + i) * 4, NAN32);
    }

    // ======================= QKV: 6144 rows, 3 per wave =====================================
    if (S.stamps && tid == 0) S.stamps[blockIdx.x * 5 + 0] = __builtin_amdgcn_s_memrealtime();
    {
        const int row0 = 3 * g;
        Ring R;
        R.init(W.qkv_w, W.qkv_s, row0, PAGES4, 3 * PAGES4, GPROW4, wave, lane);
        prefetch(R, R.total);   // the phase's whole share (<= RING - 1 pages) in flight across the wait
        prepare<HIDDEN, false, true>(S.h_in, W.input_norm, S.eps, W.t_qkv, sh.proj.act_half, sh.proj.act_q,
                                     sh.proj.qsum, sh.proj.ascale, &sh.proj.inv, sh.proj.ss);
        prefetch(R, R.total);
        R.drain();
        // the lane's 64 activations, 16 dwords, in registers for the whole phase
        int ar[16];
        const int* aq = reinterpret_cast<const int*>(sh.proj.act_q);
#pragma unroll
        for (int q = 0; q < PAGES4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) ar[8 * q + i] = aq[512 * q + 8 * lane + i];
        float out[3];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < PAGES4; ++q) {
                const int slot = (r * PAGES4 + q) & (RING - 1);
                acc += (float)page_dot(weight(R, slot), ar + 8 * q, sh.proj.qsum[64 * q + lane]) *
                       sh.proj.ascale[32 * q + (lane >> 1)] * __half2float(wscale(R, slot));
            }
            out[r] = wave_sum(acc);
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < 3; ++r) sh.proj.rowval[wave * 3 + r] = out[r];
        }
        __syncthreads();
        // RoPE + KV write for this workgroup's 24 output rows (12 pairs), one pair per thread
        if (tid < 12) {
            const int n0 = blockIdx.x * 24 + 2 * tid;
            const int pos = (int)*S.position, slot = (int)*S.slot;
            const half a0 = __float2half(sh.proj.rowval[2 * tid]);
            const half b0 = __float2half(sh.proj.rowval[2 * tid + 1]);
            if (n0 < HIDDEN) {   // query, no residual
                const int h = n0 / DIM, d = (n0 % DIM) / 2;
                const half c = S.cos[pos * DIM + d], s = S.sin[pos * DIM + d];
                const half u = __hsub(mul16(a0, c), mul16(b0, s));
                const half v = __hadd(mul16(b0, c), mul16(a0, s));
                st16<COHERENT>(S.q_buf + copy * HIDDEN, (h * DIM + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(S.q_buf + copy * HIDDEN, (h * DIM + d + 64) * 2, __half_as_ushort(v));
            } else if (n0 < 5120) {   // key: the cache and this launch's fresh row
                const int rel = n0 - 4096, kh = rel / DIM, d = (rel % DIM) / 2;
                const half c = S.cos[pos * DIM + d], s = S.sin[pos * DIM + d];
                const half u = __hsub(mul16(a0, c), mul16(b0, s));
                const half v = __hadd(mul16(b0, c), mul16(a0, s));
                const int base = (kh * S.capacity + slot) * DIM;
                st16<COHERENT>(W.keys, (base + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(W.keys, (base + d + 64) * 2, __half_as_ushort(v));
                const int fb = copy * (KV_HEADS * 2 * DIM) + (kh * 2) * DIM;
                st16<COHERENT>(S.kv_fresh, (fb + d) * 2, __half_as_ushort(u));
                st16<COHERENT>(S.kv_fresh, (fb + d + 64) * 2, __half_as_ushort(v));
            } else {   // value
                const int rel = n0 - 5120, kh = rel / DIM, dim = rel % DIM;
                const int base = (kh * S.capacity + slot) * DIM;
                st16<COHERENT>(W.values, (base + dim) * 2, __half_as_ushort(a0));
                st16<COHERENT>(W.values, (base + dim + 1) * 2, __half_as_ushort(b0));
                const int fb = copy * (KV_HEADS * 2 * DIM) + (kh * 2 + 1) * DIM;
                st16<COHERENT>(S.kv_fresh, (fb + dim) * 2, __half_as_ushort(a0));
                st16<COHERENT>(S.kv_fresh, (fb + dim + 1) * 2, __half_as_ushort(b0));
            }
        }
    }

    // ======================= attention: 4 workgroups per head ===============================
    if (S.stamps && tid == 0) S.stamps[blockIdx.x * 5 + 1] = __builtin_amdgcn_s_memrealtime();
    if (blockIdx.x < 4 * HEADS) {
        const int current = (int)*S.slot;
        attend_body(S.q_buf + copy * HIDDEN, S.kv_fresh, W.keys, W.values, S.attn_buf + copy * HIDDEN,
                    S.capacity, current, blockIdx.x >> 2, blockIdx.x & 3, copy,
                    S.attn_part + (size_t)copy * (HEADS * 4 * (DIM + 2)), sh.attn);
    }

    // ======================= o_proj: 4096 rows, 2 per wave ==================================
    if (S.stamps && tid == 0) S.stamps[blockIdx.x * 5 + 2] = __builtin_amdgcn_s_memrealtime();
    {
        const int row0 = 2 * g;
        Ring R;
        R.init(W.o_w, W.o_s, row0, PAGES4, 2 * PAGES4, GPROW4, wave, lane);
        prefetch(R, R.total);   // the phase's whole share (<= RING - 1 pages) in flight across the wait
        prepare<HIDDEN, true, false>(S.attn_buf + copy * HIDDEN, nullptr, 0.f, W.t_o, sh.proj.act_half,
                                     sh.proj.act_q, sh.proj.qsum, sh.proj.ascale, &sh.proj.inv, sh.proj.ss);
        prefetch(R, R.total);
        R.drain();
        int ar[16];
        const int* aq = reinterpret_cast<const int*>(sh.proj.act_q);
#pragma unroll
        for (int q = 0; q < PAGES4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) ar[8 * q + i] = aq[512 * q + 8 * lane + i];
        float out[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < PAGES4; ++q) {
                const int slot = (r * PAGES4 + q) & (RING - 1);
                acc += (float)page_dot(weight(R, slot), ar + 8 * q, sh.proj.qsum[64 * q + lane]) *
                       sh.proj.ascale[32 * q + (lane >> 1)] * __half2float(wscale(R, slot));
            }
            out[r] = wave_sum(acc);
        }
        if (lane == 0) {
            const unsigned hin = ld32<COHERENT>(S.h_in, row0 * 2);
            const half y0 = __hadd(__float2half(out[0]), h_lo(hin));
            const half y1 = __hadd(__float2half(out[1]), h_hi(hin));
            st32<COHERENT>(S.h2_buf + copy * HIDDEN, row0 * 2, pack_h(y0, y1));
        }
    }

    // ======================= gate/up: 28672 rows, 14 per wave ===============================
    if (S.stamps && tid == 0) S.stamps[blockIdx.x * 5 + 3] = __builtin_amdgcn_s_memrealtime();
    {
        const int row0 = 14 * g;
        Ring R;
        R.init(W.gu_w, W.gu_s, row0, PAGES4, 14 * PAGES4, GPROW4, wave, lane);
        prefetch(R, RING - 1);   // a full ring in flight across the hand-off wait
        prepare<HIDDEN, true, true>(S.h2_buf + copy * HIDDEN, W.post_norm, S.eps, W.t_gu, sh.proj.act_half,
                                    sh.proj.act_q, sh.proj.qsum, sh.proj.ascale, &sh.proj.inv, sh.proj.ss);
        prefetch(R, RING - 1);
        int ar[16];
        const int* aq = reinterpret_cast<const int*>(sh.proj.act_q);
#pragma unroll
        for (int q = 0; q < PAGES4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) ar[8 * q + i] = aq[512 * q + 8 * lane + i];
        float out[14], acc = 0.f;
        auto consume = [&](int j) {
            const int r = j / PAGES4, q = j % PAGES4;
            acc += (float)page_dot(weight(R, j & (RING - 1)), ar + 8 * q, sh.proj.qsum[64 * q + lane]) *
                   sh.proj.ascale[32 * q + (lane >> 1)] * __half2float(wscale(R, j & (RING - 1)));
            if (q == PAGES4 - 1) {
                out[r] = wave_sum(acc);
                acc = 0.f;
            }
        };
        // Pipelined while pages remain to issue; the counter's allowance then guarantees the
        // page being consumed is complete.  The tail drains once and is read from the ring.
        const int pipelined = R.total - (RING - 1);
        for (int j = 0; j < pipelined; ++j) {
            issue(R);
            R.step();
            consume(j);
        }
        R.drain();
        for (int j = pipelined; j < R.total; ++j) consume(j);
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                const half gate = __float2half(out[2 * i]);
                const half up = __float2half(out[2 * i + 1]);
                const float x = __half2float(gate);
                const half act = __float2half(x / (1.f + expf(-x)));
                st16<COHERENT>(S.g_buf + copy * FF, (row0 / 2 + i) * 2, __half_as_ushort(__hmul(act, up)));
            }
        }
    }

    // ======================= down: 4096 rows, 2 per wave, 14336 wide ========================
    if (S.stamps && tid == 0) S.stamps[blockIdx.x * 5 + 4] = __builtin_amdgcn_s_memrealtime();
    {
        const int row0 = 2 * g;
        Ring R;
        R.init(W.dn_w, W.dn_s, row0, PAGESF, 2 * PAGESF, GPROWF, wave, lane);
        prefetch(R, R.total);   // the phase's whole share (<= RING - 1 pages) in flight across the wait
        prepare<FF, true, false>(S.g_buf + copy * FF, nullptr, 0.f, W.t_dn, sh.proj.act_half, sh.proj.act_q,
                                 sh.proj.qsum, sh.proj.ascale, &sh.proj.inv, sh.proj.ss);
        prefetch(R, R.total);
        R.drain();
        float out[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < PAGESF; ++q) {
                const int slot = (r * PAGESF + q) & (RING - 1);
                const int* a = reinterpret_cast<const int*>(sh.proj.act_q + 2048 * q + 32 * lane);
                acc += (float)page_dot(weight(R, slot), a, sh.proj.qsum[64 * q + lane]) *
                       sh.proj.ascale[32 * q + (lane >> 1)] * __half2float(wscale(R, slot));
            }
            out[r] = wave_sum(acc);
        }
        if (lane == 0) {
            const unsigned h2 = ld32<COHERENT>(S.h2_buf + copy * HIDDEN, row0 * 2);
            const half y0 = __hadd(__float2half(out[0]), h_lo(h2));
            const half y1 = __hadd(__float2half(out[1]), h_hi(h2));
            st32<COHERENT>(S.h_out, row0 * 2, pack_h(y0, y1));
        }
    }

    // The epoch advances only after this workgroup has consumed every other workgroup's
    // gate/up and down values, so every workgroup has read it before it changes.
    if (blockIdx.x == 0 && tid == 0) st32<COHERENT>(S.epoch, 0, e + 1);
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

// Per-layer table for stream_layer_kernel: stream-packed weights, transposed scales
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

// scratch layout (bytes): q 2 x 8 KB | kv 2 x 4 KB | attention 2 x 8 KB | h2 2 x 8 KB |
// g 2 x 28 KB | attention partials 2 x 65 KB
constexpr int64_t S_Q = 0, S_KV = 16384, S_ATTN = S_KV + 8192, S_H2 = S_ATTN + 16384, S_G = S_H2 + 16384,
                  S_PART = S_G + 57344, S_END = S_PART + 133120;

int64_t stream_scratch_bytes() { return S_END; }

// One decoder layer in one launch.  epoch: one int32, zeroed once and kept (it is the launch
// number that rotates the hand-off buffers); scratch: stream_scratch_bytes(), filled with
// 0xFF bytes once and kept (0xFFFF is an fp16 NaN and 0xFFFFFFFF an fp32 NaN; 0x7F bytes
// would not do: 0x7F7F7F7F is a finite fp32, so the first launch's attention combine could
// take an unwritten partial as ready).
torch::Tensor stream_layer(torch::Tensor h_in, torch::Tensor table, int64_t layer, int64_t capacity, double eps,
                           torch::Tensor cos, torch::Tensor sin, torch::Tensor position, torch::Tensor slot,
                           torch::Tensor scratch, torch::Tensor epoch,
                           std::optional<torch::Tensor> stamps) {
    TORCH_CHECK(h_in.is_cuda() && h_in.scalar_type() == torch::kHalf && h_in.numel() == HIDDEN &&
                    h_in.is_contiguous(), "expected a contiguous fp16 hidden state of 4096");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kUInt8 && table.numel() % sizeof(LayerArgs) == 0,
                "expected a table from pack_stream_layers");
    const int count = (int)(table.numel() / sizeof(LayerArgs));
    TORCH_CHECK(layer >= 0 && layer < count, "layer outside the table");
    TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kInt32 && scratch.numel() * 4 >= stream_scratch_bytes(),
                "scratch smaller than stream_scratch_bytes()");
    TORCH_CHECK(epoch.is_cuda() && epoch.scalar_type() == torch::kInt32 && epoch.numel() >= 1, "epoch: int32[1]");
    TORCH_CHECK(capacity > 0 && capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(h_in.device());
    auto h_out = torch::empty_like(h_in);
    auto base = reinterpret_cast<char*>(scratch.data_ptr());
    LayerRun S;
    S.layers = reinterpret_cast<const LayerArgs*>(table.data_ptr());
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
    S.attn_part = reinterpret_cast<float*>(base + S_PART);
    S.epoch = reinterpret_cast<unsigned*>(epoch.data_ptr());
    TORCH_CHECK(!stamps || (stamps->is_cuda() && stamps->scalar_type() == torch::kInt64 &&
                            stamps->numel() >= (int64_t)BLOCKS * 5), "stamps: int64 [5 per workgroup]");
    S.stamps = stamps ? reinterpret_cast<unsigned long long*>(stamps->data_ptr()) : nullptr;
    stream_layer_kernel<<<BLOCKS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(S, (int)layer);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stream_pack", &stream_pack, "Permute production pack_weights into the ring's page order",
          pybind11::arg("weights"), pybind11::arg("k"));
    m.def("pack_stream_layers", &pack_stream_layers,
          "Device table of stream-packed per-layer weights, norms, caches and thresholds");
    m.def("stream_scratch_bytes", &stream_scratch_bytes, "Scratch bytes stream_layer needs");
    m.def("stream_layer", &stream_layer, "One Mistral-7B decoder layer in one launch (W4A8, batch 1)",
          pybind11::arg("h_in"), pybind11::arg("table"), pybind11::arg("layer"), pybind11::arg("capacity"),
          pybind11::arg("eps"), pybind11::arg("cos"), pybind11::arg("sin"), pybind11::arg("position"),
          pybind11::arg("slot"), pybind11::arg("scratch"), pybind11::arg("epoch"),
          pybind11::arg("stamps") = std::nullopt);
}
