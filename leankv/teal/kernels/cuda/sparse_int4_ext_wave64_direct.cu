// Single-pass batch-1 int4 projection. A workgroup owns a complete output tile.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <type_traits>

#ifndef BLOCK_K
#define BLOCK_K 64
#endif
static_assert(BLOCK_K >= 16 && 128 % BLOCK_K == 0, "BLOCK_K must be 16, 32, 64 or 128");

namespace {
struct Rotary {
    const half* cos;
    const half* sin;
    const int64_t* position;
    const int64_t* slot;
    half* keys;
    half* values;
    int capacity;
    unsigned* tickets = nullptr;   // qkv_attend: [64] per query head: QKV tiles stored, then chunks finished
    half* attention = nullptr;     // qkv_attend: [32 * 128] attention output
    float* partials = nullptr;     // qkv_attend: [32 heads][4 chunks][132] chunk partials
};

// Data written and read by different workgroups of one launch go through buffer stores and
// loads with sc0 sc1, which bypass the per-XCD L2 (the eight L2s are not coherent).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void store_coherent(half* base, int index, half v) {
    __builtin_amdgcn_raw_buffer_store_b16(__half_as_ushort(v), rsrc(base), index * 2, 0, 1 | 16);
}
__device__ __forceinline__ uint4 load_coherent(const half* base, int index) {
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc(base), index * 2, 0, 1 | 16);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ half mul_round(half x, half y) {
    // Keep both products at fp16 precision before adding, as in _rotate_and_store.
#ifdef __HIP_PLATFORM_AMD__
    unsigned bits = __half_as_ushort(__hmul(x, y));
    asm volatile("" : "+v"(bits));
    return __ushort_as_half(static_cast<unsigned short>(bits));
#else
    return __hmul_rn(x, y);
#endif
}

template<bool Coherent = false>
__device__ void store_rope(half* query, int col, half a, half b, const Rotary& rope) {
    auto put = [](half* base, int index, half v) {
        if constexpr (Coherent) store_coherent(base, index, v);
        else base[index] = v;
    };
    if (col >= 5120) {
        const int v = col - 5120;
        const int index = (v / 128 * rope.capacity + *rope.slot) * 128 + v % 128;
        put(rope.values, index, a);
        put(rope.values, index + 1, b);
        return;
    }
    const bool key = col >= 4096;
    const int relative = key ? col - 4096 : col;
    const int d = (relative % 128) / 2;
    const int frequency = *rope.position * 128 + d;
    const half c = rope.cos[frequency], s = rope.sin[frequency];
    half u = __hsub(mul_round(a, c), mul_round(b, s));
    half v = __hadd(mul_round(b, c), mul_round(a, s));
    half* dest = key ? rope.keys + (relative / 128 * rope.capacity + *rope.slot) * 128 :
                       query + (relative / 128) * 128;
    put(dest, d, u);
    put(dest, d + 64, v);
}

// Single-token attention for qkv_attend: each query head is split over ATTEND_CHUNKS
// workgroups of 128 threads, chunk c covering positions 64 c .. 64 c + 63. A workgroup loads
// every cache row of its chunk from earlier launches into registers first, then waits until
// the head's 48 QKV tiles (16 q, 16 k, 16 v) are stored, reads the query and, if it is in
// the chunk, the current position's K/V row with coherent loads, and leaves its partial
// (max score, sum of exponentials, unnormalized 128-wide output). The chunk that finishes
// last combines the partials with log-sum-exp weights. Positions 0..slot are visible.
#ifndef ATTEND_PROBE
#define ATTEND_PROBE 0   // timing probes: 1 = tiles only, 2 = attention without waiting
#endif
constexpr int ATTEND_THREADS = 128, ATTEND_CHUNKS = 4, CHUNK = 64, QKV_TILES_PER_HEAD = 48;
constexpr int PARTIAL = 132;   // floats per partial: 128 outputs, max, sum, padding
// Counters, each on its own 128-byte line (atomics on one line serialize): q tiles stored per
// head (16), k and v tiles stored per KV group (32), chunks finished per head (4), heads
// finished per KV group (4).
constexpr int LINE = 32, Q_DONE = 0, KV_DONE = 32, CHUNKS_DONE = 40, HEADS_DONE = 72, COUNTERS = 80;
__device__ __forceinline__ unsigned* counter(const Rotary& rope, int index) { return rope.tickets + index * LINE; }
__device__ __forceinline__ unsigned poll(const unsigned* p) {   // sc0 sc1 volatile: never this XCD's stale L2
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc(p), 0, 0, 1 | 16 | (1u << 31));
}
struct AttendShared {
    float q[128];
    float probs[CHUNK];
    float scratch[ATTEND_THREADS / 64];
    float parts[ATTEND_THREADS / 16][128];
    int last;
};
__device__ __forceinline__ void store_coherent_f(float* base, int index, float v) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(v), rsrc(base), index * 4, 0, 1 | 16);
}
__device__ __forceinline__ float load_coherent_f(const float* base, int index) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc(base), index * 4, 0, 1 | 16));
}
__device__ void attend_head(const Rotary& rope, const half* query, int head, int chunk, AttendShared& sh) {
    constexpr int T = ATTEND_THREADS, WAVES = T / 64, GROUPS = T / 16, SCORE_LANES = 4;
    const int tid = threadIdx.x, kv = head / 4, capacity = rope.capacity;
    const int current = (int)*rope.slot, n = min(current + 1, capacity);
    const int lo = chunk * CHUNK, hi = min(lo + CHUNK, n);
    const half* k_head = rope.keys + (size_t)kv * capacity * 128;
    const half* v_head = rope.values + (size_t)kv * capacity * 128;
    // 1. this chunk's rows from earlier launches: four threads per key (32 dimensions each),
    // 16 lanes per value row (8 dimensions each), 8 row groups
    const int sub = tid % SCORE_LANES, kpos = tid / SCORE_LANES, lane = tid % 16, group = tid / 16;
    auto k_at = [&](int t, int c) { return t * 128 + sub * 32 + c * 8; };
    uint4 k_row[CHUNK / 32][4], v_row[CHUNK / GROUPS];
    #pragma unroll
    for (int i = 0; i < CHUNK / 32; ++i) {
        const int t = lo + kpos + 32 * i;
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            k_row[i][c] = t < hi && t != current ? *reinterpret_cast<const uint4*>(k_head + k_at(t, c)) : make_uint4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int i = 0; i < CHUNK / GROUPS; ++i) {
        const int t = lo + group + GROUPS * i;
        v_row[i] = t < hi && t != current ? *reinterpret_cast<const uint4*>(v_head + (size_t)t * 128 + lane * 8)
                                          : make_uint4(0, 0, 0, 0);
    }
    // 2. wait for this head's QKV tiles (sc0 sc1 volatile: a plain load can hit this XCD's L2)
#if ATTEND_PROBE != 2
    if (tid == 0)
        while (poll(counter(rope, Q_DONE + head)) < 16 || poll(counter(rope, KV_DONE + kv)) < 32)
            __builtin_amdgcn_s_sleep(1);
#endif
    __syncthreads();
    if (tid < 16) {
        const uint4 raw = load_coherent(query, head * 128 + tid * 8);
        const half* h = reinterpret_cast<const half*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.q[tid * 8 + j] = __half2float(h[j]);
    }
    #pragma unroll
    for (int i = 0; i < CHUNK / 32; ++i)
        if (lo + kpos + 32 * i == current) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) k_row[i][c] = load_coherent(k_head, k_at(current, c));
        }
    #pragma unroll
    for (int i = 0; i < CHUNK / GROUPS; ++i)
        if (lo + group + GROUPS * i == current) v_row[i] = load_coherent(v_head, current * 128 + lane * 8);
    __syncthreads();
    // 3. scores and the chunk's softmax statistics
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = 0; i < CHUNK / 32; ++i) {
        const int t = lo + kpos + 32 * i;
        float dot = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const half2* h = reinterpret_cast<const half2*>(&k_row[i][c]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                const int d = sub * 32 + c * 8 + 2 * j;
                dot += sh.q[d] * f.x + sh.q[d + 1] * f.y;
            }
        }
        #pragma unroll
        for (int o = 1; o < SCORE_LANES; o *= 2) dot += __shfl_xor(dot, o, 64);
        dot *= 0.08838834764831845f;   // 1 / sqrt(128)
        if (t < hi) {
            if (sub == 0) sh.probs[t - lo] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    auto reduce = [&](float v, bool is_max) {
        #pragma unroll
        for (int o = 32; o > 0; o /= 2) {
            const float other = __shfl_xor(v, o, 64);
            v = is_max ? fmaxf(v, other) : v + other;
        }
        if (tid % 64 == 0) sh.scratch[tid / 64] = v;
        __syncthreads();
        float r = sh.scratch[0];
        #pragma unroll
        for (int w = 1; w < WAVES; ++w) r = is_max ? fmaxf(r, sh.scratch[w]) : r + sh.scratch[w];
        __syncthreads();
        return r;
    };
    const float m = reduce(local_max, true);   // -inf for a chunk past the visible positions
    float local_sum = 0.f;
    if (tid < hi - lo) {
        const float e = __expf(sh.probs[tid] - m);
        sh.probs[tid] = e;
        local_sum = e;
    }
    const float l = reduce(local_sum, false);
    // 4. the chunk's unnormalized output
    float acc[8] = {};
    #pragma unroll
    for (int i = 0; i < CHUNK / GROUPS; ++i) {
        const int t = lo + group + GROUPS * i;
        if (t < hi) {
            const half2* h = reinterpret_cast<const half2*>(&v_row[i]);
            const float p = sh.probs[t - lo];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                acc[2 * j] += p * f.x;
                acc[2 * j + 1] += p * f.y;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sh.parts[group][lane * 8 + j] = acc[j];
    __syncthreads();
    float* partial = rope.partials + (head * ATTEND_CHUNKS + chunk) * PARTIAL;
    {
        float sum = 0.f;
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) sum += sh.parts[g][tid];
        store_coherent_f(partial, tid, sum);
        if (tid == 0) {
            store_coherent_f(partial, 128, m);
            store_coherent_f(partial, 129, l);
        }
    }
    // 5. the last chunk of the head combines the four partials
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0)
        sh.last = __hip_atomic_fetch_add(counter(rope, CHUNKS_DONE + head), 1u, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT) == ATTEND_CHUNKS - 1;
    __syncthreads();
    if (!sh.last) return;
    const float* parts = rope.partials + head * ATTEND_CHUNKS * PARTIAL;
    float ms[ATTEND_CHUNKS], ls[ATTEND_CHUNKS], vs[ATTEND_CHUNKS];
    #pragma unroll
    for (int c = 0; c < ATTEND_CHUNKS; ++c) {
        ms[c] = load_coherent_f(parts, c * PARTIAL + 128);
        ls[c] = load_coherent_f(parts, c * PARTIAL + 129);
        vs[c] = load_coherent_f(parts, c * PARTIAL + tid);
    }
    float big = ms[0];
    #pragma unroll
    for (int c = 1; c < ATTEND_CHUNKS; ++c) big = fmaxf(big, ms[c]);
    float num = 0.f, den = 0.f;
    #pragma unroll
    for (int c = 0; c < ATTEND_CHUNKS; ++c) {
        const float w = ms[c] == -INFINITY ? 0.f : __expf(ms[c] - big);
        num += w * vs[c];
        den += w * ls[c];
    }
    rope.attention[head * 128 + tid] = __float2half(num / den);
    if (tid == 0) {   // every chunk of the head has passed its wait: reset for the next launch
        __hip_atomic_store(counter(rope, Q_DONE + head), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(counter(rope, CHUNKS_DONE + head), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (__hip_atomic_fetch_add(counter(rope, HEADS_DONE + kv), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 3) {
            __hip_atomic_store(counter(rope, KV_DONE + kv), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(counter(rope, HEADS_DONE + kv), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// RMSNorm of the NORM_K inputs into shared memory, done once by every workgroup that
// needs it, so no separate RMSNorm launch: sum of squares, 1 / sqrt(mean + eps)
// rounded to fp32 once (as PyTorch and the RMSNorm kernel do), then
// fp16(fp16(x * inv) * weight) per input, as LlamaRMSNorm rounds it.
constexpr int NORM_K = 4096;
template<int threads>
__device__ void rms_normalize(half* out, const half* x, const half* weight, float eps) {
    constexpr int chunks = NORM_K / 8 / threads;   // 16-byte chunks per thread
    __shared__ float waves[threads / 64];
    uint4 raw[chunks];
    float sum = 0.f;
    #pragma unroll
    for (int c = 0; c < chunks; ++c) {
        raw[c] = reinterpret_cast<const uint4*>(x)[threadIdx.x + c * threads];
        const half2* h = reinterpret_cast<const half2*>(&raw[c]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            sum += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset, 64);
    if (threadIdx.x % 64 == 0) waves[threadIdx.x / 64] = sum;
    __syncthreads();
    sum = 0.f;
    #pragma unroll
    for (int w = 0; w < threads / 64; ++w) sum += waves[w];
    const float inv = static_cast<float>(1.0 / sqrt(static_cast<double>(sum * (1.f / NORM_K) + eps)));
    #pragma unroll
    for (int c = 0; c < chunks; ++c) {
        const uint4 wraw = reinterpret_cast<const uint4*>(weight)[threadIdx.x + c * threads];
        const half* xv = reinterpret_cast<const half*>(&raw[c]);
        const half* wv = reinterpret_cast<const half*>(&wraw);
        uint4 result;
        half* rv = reinterpret_cast<half*>(&result);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scaled = __half2float(xv[j]) * inv;
            asm volatile("" : "+v"(scaled));
            rv[j] = __float2half(__half2float(__float2half(scaled)) * __half2float(wv[j]));
        }
        reinterpret_cast<uint4*>(out)[threadIdx.x + c * threads] = result;
    }
    __syncthreads();
}

// W4A8 activations per 64-row split, without shared memory. The `columns` threads of a
// split (adjacent lanes) hold 64 / columns consecutive values each, agree on
// s = max|x| / 127 (after TEAL's threshold zeroes |x| <= threshold) through lane
// shuffles, quantize q = round(x / s) and gather the split's sixteen int8 words (four
// rows per word). Also returns sum(q) for the weights' -8 offset.
template<int columns>
__device__ __forceinline__ void quantize_split(const float* v, float threshold, int* q, float& scale, int& sum) {
    constexpr int V = 64 / columns, W = V / 4;   // values and int8 words per thread
    float x[V], m = 0.f;
    #pragma unroll
    for (int j = 0; j < V; ++j) {
        x[j] = fabsf(v[j]) <= threshold ? 0.f : v[j];
        m = fmaxf(m, fabsf(x[j]));
    }
    #pragma unroll
    for (int offset = 1; offset < columns; offset *= 2) m = fmaxf(m, __shfl_xor(m, offset, 64));
    const float inv = m > 0.f ? 127.f / m : 0.f;
    int mine[W] = {}, s = 0;
    #pragma unroll
    for (int j = 0; j < V; ++j) {
        const int value = min(127, max(-127, __float2int_rn(x[j] * inv)));
        s += value;
        mine[j / 4] |= (value & 0xFF) << (8 * (j % 4));
    }
    #pragma unroll
    for (int offset = 1; offset < columns; offset *= 2) s += __shfl_xor(s, offset, 64);
    const int first_lane = (threadIdx.x % 64) & ~(columns - 1);
    #pragma unroll
    for (int w = 0; w < 16; ++w) q[w] = __shfl(mine[w % W], first_lane + w / W, 64);
    scale = m / 127.f;
    sum = s;
}

// Norm: x is the un-normalized hidden state (NORM_K wide); each workgroup applies the
// layer's RMSNorm (norm_weight, eps) into shared memory first and reads its inputs there.
template<int Outputs, bool AddResidual = false, bool Gate = false,
         int FixedSplits = 0, int columns = 4, int threads = 256, bool Rotate = false, bool Norm = false>
__global__ void project(half* y, const half* x, const uint8_t* weights,
                        const half* scales, float threshold, int n, int runtime_splits, const half* residual,
                        Rotary rope = {}, const half* norm_weight = nullptr, float eps = 0.f) {
    const int splits = FixedSplits ? FixedSplits : runtime_splits;
    constexpr int pack = 32 / Outputs;  // input rows in one 16-byte load
    constexpr int chunks = BLOCK_K / pack;
    constexpr int rows = threads / columns;
    using Word = typename std::conditional<Outputs == 2, uint8_t, uint16_t>::type;
    struct alignas(16) Chunk { Word words[pack]; };
    struct alignas(16) InputChunk { half values[pack]; };
    const int lane_col = threadIdx.x % columns;
    const int row = threadIdx.x / columns;
    const int col = (blockIdx.x * columns + lane_col) * Outputs;
    extern __shared__ float partials[];

    auto weight_chunk = [&](int split, int chunk) {
        const size_t index = (((size_t)blockIdx.x * chunks + chunk) * splits + split) * columns + lane_col;
        return reinterpret_cast<const Chunk*>(weights)[index];
    };
    auto accumulate = [&](int split, const Chunk* w, const float* scale) {
        float acc[Outputs] = {};
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            InputChunk xs;
            if constexpr (Gate || AddResidual)
                xs = reinterpret_cast<const InputChunk*>(x)[split * chunks + chunk];
            #pragma unroll
            for (int i = 0; i < pack; ++i) {
                float a;
                if constexpr (Gate || AddResidual) a = __half2float(xs.values[i]);
                else a = __half2float(x[split * BLOCK_K + chunk * pack + i]);
                if (fabsf(a) <= threshold) a = 0.f;
                #pragma unroll
                for (int j = 0; j < Outputs; ++j) {
                    const int q = ((w[chunk].words[i] >> (4 * j)) & 15) - 8;
                    acc[j] += a * (q * scale[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            partials[(split * columns + lane_col) * Outputs + j] = acc[j];
    };
    auto load_scales = [&](int split, float* scale) {
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            scale[j] = __half2float(scales[(size_t)(split * BLOCK_K / 128) * n + col + j]);
    };

    if constexpr (Norm) {
        __shared__ __attribute__((aligned(16))) half normalized[NORM_K];
        rms_normalize<threads>(normalized, x, norm_weight, eps);
        x = normalized;
    }
    for (int split = row; split < splits; split += rows) {
        Chunk w[chunks];
        float scale[Outputs];
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) w[chunk] = weight_chunk(split, chunk);
        load_scales(split, scale);
        accumulate(split, w, scale);
    }
    __syncthreads();

    // Preserve the split summation order used by the two-pass wave64 kernel.
    if (row < 8) {
        half activated;
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) {
            float sum = 0.f;
            for (int s = row; s < splits; s += 8)
                sum += partials[(s * columns + lane_col) * Outputs + j];
            #pragma unroll
            for (int offset = 4 * columns; offset >= columns; offset /= 2)
                sum += __shfl_down(sum, offset, 8 * columns);
            if (row == 0) {
                half result = __float2half(sum);
                if (AddResidual) result = __hadd(result, residual[col + j]);
                if constexpr (Rotate) {
                    if (j == 0) activated = result;
                    else store_rope(y, col, activated, result, rope);
                } else if constexpr (Gate) {
                    if (j % 2 == 0) {
                        const float a = __half2float(result);
                        activated = __float2half(a / (1.f + expf(-a)));
                    } else {
                        y[(col + j) / 2] = __hmul(activated, result);
                    }
                } else {
                    y[col + j] = result;
                }
            }
        }
    }
}

// W4A8 projection with `Waves` waves per output tile and Splits / (16 * Waves) splits per
// thread: each thread issues the loads of all its splits up front, reduces the 16 split
// rows of its wave with lane shuffles and the waves meet in a few words of shared memory,
// so the tile needs no partials array and a single barrier.
// Arithmetic (W4A8): each thread's 64 / columns values of a split are quantized to int8
// in registers (quantize_split). Every 32-bit weight word holds eight consecutive rows of
// one output (pack_weights): byte b carries row b in its low nibble and row 4 + b in its
// high nibble, offset-binary. So (u & 0x0F0F0F0F) and ((u >> 4) & 0x0F0F0F0F) are four
// unsigned weights each, and v_dot4_i32_i8 takes them against four int8 activations. Per
// split, exactly in int32: sum((n - 8) q) = acc - 8 sum(q), then * activation scale *
// group scale.
// Norm: RMSNorm over the 4096 inputs inside the kernel; each input is normalized by
// exactly one thread with rms_normalize's roundings, after one barrier for the sum of
// squares. (Quantizing x * norm_weight and scaling outputs by 1 / rms afterwards skips
// that barrier but measured slower, and TEAL thresholds apply to normalized values.)
// Attend (QKV only): the grid has 128 more workgroups after the 768 tiles, four per query
// head, running attend_head. After a tile workgroup stores its tile it counts itself done, per
// head for a q tile, per KV group for a k or v tile. Tile
// workgroups never wait, and the attention workgroups have the highest indices, so the
// launch cannot deadlock however many workgroups fit at once.
template<int Outputs, bool AddResidual = false, bool Gate = false, bool Rotate = false, bool Norm = false,
         int Splits = 64, int Waves = 2, bool Attend = false>
__global__ void __launch_bounds__(Waves * 64) project_waves(half* y, const half* x, const uint8_t* weights,
        const half* scales, float threshold, int n, const half* residual,
        Rotary rope = {}, const half* norm_weight = nullptr, float eps = 0.f) {
    constexpr int columns = 4, rows = Waves * 64 / columns, per = Splits / rows;
    static_assert(Splits % rows == 0, "whole splits per thread");
    if constexpr (Attend) {
        static_assert(Rotate && Outputs == 2 && Waves * 64 == ATTEND_THREADS, "QKV tiles of 8 outputs, 128 threads");
        if (blockIdx.x >= 768) {
            __shared__ AttendShared sh;
            const int item = blockIdx.x - 768;
            attend_head(rope, y, item / ATTEND_CHUNKS, item % ATTEND_CHUNKS, sh);
            return;
        }
    }
    static_assert(!Norm || Splits * BLOCK_K == NORM_K, "the fused RMSNorm is 4096 wide");
    constexpr int chunks = BLOCK_K * Outputs / 32, V = BLOCK_K / columns;
    __shared__ float combine[Waves][columns * Outputs];
    __shared__ float squares[Waves];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int lane_col = threadIdx.x % columns, row = threadIdx.x / columns;
    const int col = (blockIdx.x * columns + lane_col) * Outputs;

    uint4 w[per][chunks];
    float scale[per][Outputs], v[per][V];
    #pragma unroll
    for (int p = 0; p < per; ++p) {
        const int split = row + p * rows;
        #pragma unroll
        for (int c = 0; c < chunks; ++c) {   // nontemporal: weights are read once per token (+13% stream rate, bench_hbm.hip)
            using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
            const u32x4 raw = __builtin_nontemporal_load(
                reinterpret_cast<const u32x4*>(weights) + (((size_t)blockIdx.x * chunks + c) * Splits + split) * columns + lane_col);
            w[p][c] = make_uint4(raw[0], raw[1], raw[2], raw[3]);
        }
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) scale[p][j] = __half2float(scales[(size_t)(split / 2) * n + col + j]);
        #pragma unroll
        for (int u = 0; u < V / 8; ++u) {
            const uint4 raw = reinterpret_cast<const uint4*>(x + split * BLOCK_K + lane_col * V)[u];
            const half* h = reinterpret_cast<const half*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[p][8 * u + j] = __half2float(h[j]);
        }
    }
    if constexpr (Norm) {
        float sum = 0.f;
        #pragma unroll
        for (int p = 0; p < per; ++p) {
            #pragma unroll
            for (int j = 0; j < V; ++j) sum += v[p][j] * v[p][j];
        }
        #pragma unroll
        for (int offset = 32; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset, 64);
        if (lane == 0) squares[wave] = sum;
        __syncthreads();
        sum = 0.f;
        #pragma unroll
        for (int w2 = 0; w2 < Waves; ++w2) sum += squares[w2];
        const float inv = static_cast<float>(1.0 / sqrt(static_cast<double>(sum * (1.f / NORM_K) + eps)));
        #pragma unroll
        for (int p = 0; p < per; ++p) {
            #pragma unroll
            for (int u = 0; u < V / 8; ++u) {
                const uint4 raw = reinterpret_cast<const uint4*>(
                    norm_weight + (row + p * rows) * BLOCK_K + lane_col * V)[u];
                const half* h = reinterpret_cast<const half*>(&raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float scaled = v[p][8 * u + j] * inv;
                    asm volatile("" : "+v"(scaled));
                    v[p][8 * u + j] = __half2float(__float2half(__half2float(__float2half(scaled)) * __half2float(h[j])));
                }
            }
        }
    }
    float out[Outputs] = {};
    #pragma unroll
    for (int p = 0; p < per; ++p) {
        int q[16], q_sum;
        float s;
        quantize_split<columns>(v[p], threshold, q, s, q_sum);
        int acc[Outputs] = {};
        #pragma unroll
        for (int c = 0; c < chunks; ++c) {
            const int half_rows = c / Outputs, j = c % Outputs;
            const uint32_t words[4] = {w[p][c].x, w[p][c].y, w[p][c].z, w[p][c].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int word = half_rows * 8 + 2 * k;
                acc[j] = __builtin_amdgcn_sdot4((int)(words[k] & 0x0F0F0F0Fu), q[word], acc[j], false);
                acc[j] = __builtin_amdgcn_sdot4((int)((words[k] >> 4) & 0x0F0F0F0Fu), q[word + 1], acc[j], false);
            }
        }
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) out[j] += (float)(acc[j] - 8 * q_sum) * s * scale[p][j];
    }
    // the 16 split rows of a wave differ in lane bits 2..5
    #pragma unroll
    for (int j = 0; j < Outputs; ++j) {
        #pragma unroll
        for (int offset = columns; offset < 64; offset *= 2) out[j] += __shfl_xor(out[j], offset, 64);
    }
    if (lane < columns) {
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) combine[wave][lane * Outputs + j] = out[j];
    }
    __syncthreads();
    if (threadIdx.x >= columns) return;
    if (threadIdx.x < columns) {
        half activated;
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) {
            float total = 0.f;
            #pragma unroll
            for (int w2 = 0; w2 < Waves; ++w2) total += combine[w2][lane * Outputs + j];
            half result = __float2half(total);
            if constexpr (AddResidual) result = __hadd(result, residual[col + j]);
            if constexpr (Rotate) {
                if (j == 0) activated = result;
                else store_rope<Attend>(y, col, activated, result, rope);
            } else if constexpr (Gate) {
                if (j % 2 == 0) {
                    const float a = __half2float(result);
                    activated = __float2half(a / (1.f + expf(-a)));
                } else {
                    y[(col + j) / 2] = __hmul(activated, result);
                }
            } else {
                y[col + j] = result;
            }
        }
    }
    if constexpr (Attend) {
        if (threadIdx.x == 0) {   // lanes 0..3 stored the tile: wave 0's stores acknowledged, then count
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            const int tile = blockIdx.x;   // 0..511 q (16 per head), 512..639 k and 640..767 v (16 per KV group)
            const int index = tile < 512 ? Q_DONE + tile / 16 : KV_DONE + ((tile - 512) % 128) / 16;
            __hip_atomic_fetch_add(counter(rope, index), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

torch::Tensor pack_weights(torch::Tensor w) {
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == torch::kUInt8,
                "expected packed uint8 weights [K, N/2] on the GPU");
    const int64_t k = w.size(0), n = w.size(1) * 2;
    TORCH_CHECK(k > 0 && k % 128 == 0 && n > 0 && n % 8 == 0,
                "expected K divisible by 128 and N divisible by 8");
    const int outputs = n == 28672 ? 4 : 2;
    const int pack = 32 / outputs;
    const bool specialized = BLOCK_K == 64 && (k == 4096 || (k == 14336 && n == 4096));
    const int columns = 4;
    if (!specialized) {
        return w.reshape({k / BLOCK_K, BLOCK_K / pack, pack, n / (columns * outputs),
                          columns, outputs / 2}).permute({3, 1, 0, 4, 2, 5}).contiguous();
    }
    // W4A8 layout for the specialized kernel (see project): one byte per (block of eight
    // rows, b, output) with row b in the low nibble and row 4 + b in the high nibble, four
    // bytes per 32-bit word, ordered [tile][half][output in thread][split][column][word][b]
    // so a thread's 16-byte chunk is 32 consecutive rows of one output. int8 marks this
    // layout; uint8 is the plain one.
    auto q = torch::stack({w.bitwise_and(15), w.bitwise_right_shift(4)}, 2).reshape({k, n});
    auto blocks = q.reshape({k / 8, 2, 4, n});
    auto bytes = blocks.select(1, 0).bitwise_or(blocks.select(1, 1).bitwise_left_shift(4));   // [k/8][b][n]
    const int64_t tiles = n / (columns * outputs);
    return bytes.reshape({k / BLOCK_K, 2, 4, 4, tiles, columns, outputs})
                .permute({4, 1, 6, 0, 5, 2, 3}).contiguous()
                // the 6-dim packed shape gemv expects: chunk = half * outputs + output,
                // 16 bytes per (tile, chunk, split, column)
                .view({tiles, BLOCK_K / pack, k / BLOCK_K, columns, pack, outputs / 2})
                .view(at::kChar);
}

template<int Outputs, bool AddResidual = false, bool Gate = false, bool Norm = false>
void launch(int tiles, int splits, int columns, bool specialized, cudaStream_t stream,
            half* dst, const half* src, const uint8_t* weights, const half* scales,
            float threshold, int n, const half* residual, const half* norm = nullptr, float eps = 0.f) {
    const size_t shared = (size_t)splits * columns * Outputs * sizeof(float);
    if (specialized && splits == 224) {
        // down: 14336 inputs, 7 waves per tile, 2 splits per thread
        if constexpr (!Norm) {
            project_waves<Outputs, AddResidual, Gate, false, false, 224, 7><<<tiles, 448, 0, stream>>>(
                dst, src, weights, scales, threshold, n, residual);
        }
    } else if (specialized) {
        project_waves<Outputs, AddResidual, Gate, false, Norm><<<tiles, 128, 0, stream>>>(
            dst, src, weights, scales, threshold, n, residual, {}, norm, eps);
    } else {
        project<Outputs, AddResidual, Gate, 0, 4, 256, false, Norm><<<tiles, 256, shared, stream>>>(
            dst, src, weights, scales, threshold, n, splits, residual, {}, norm, eps);
    }
}

const half* norm_weight(const std::optional<torch::Tensor>& norm, const torch::Tensor& x) {
    if (!norm) return nullptr;
    TORCH_CHECK(norm->device() == x.device() && norm->scalar_type() == torch::kHalf && norm->is_contiguous() &&
                norm->numel() == x.numel() && reinterpret_cast<uintptr_t>(norm->data_ptr()) % 16 == 0,
                "invalid RMSNorm weight");
    return reinterpret_cast<const half*>(norm->data_ptr<at::Half>());
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor weights, torch::Tensor scales, double threshold,
                   std::optional<torch::Tensor> residual = std::nullopt, bool gate = false,
                   std::optional<torch::Tensor> norm = std::nullopt, double eps = 1e-5) {
    TORCH_CHECK(x.is_cuda() && x.device() == weights.device() && x.device() == scales.device(),
                "expected input, packed weights and scales on the same GPU");
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(weights.dim() == 6 && weights.is_contiguous() &&
                (weights.size(5) == 1 || weights.size(5) == 2), "use pack_weights before decode");
    const int outputs = 2 * weights.size(5);
    TORCH_CHECK(weights.size(4) == 32 / outputs && weights.size(1) * weights.size(4) == BLOCK_K,
                "packed weights have an incompatible BLOCK_K");
    const bool specialized = weights.scalar_type() == torch::kInt8;
    const int splits = weights.size(2), columns = weights.size(3);
    TORCH_CHECK(specialized ? BLOCK_K == 64 && columns == 4 && (splits == 64 || (splits == 224 && outputs == 2)) :
                    weights.scalar_type() == torch::kUInt8 && columns == 4, "invalid packed layout");
    const int n = weights.size(0) * columns * outputs;
    const int k = splits * BLOCK_K;
    TORCH_CHECK(k > 0 && n > 0 && k % 128 == 0 && x.numel() == k && scales.dim() == 2 &&
                scales.is_contiguous() && scales.size(0) == k / 128 && scales.size(1) == n,
                "invalid activation or group scales for packed weights");
    const size_t shared = (size_t)splits * columns * outputs * sizeof(float);
    TORCH_CHECK(shared <= 65536, "projection exceeds 64 KiB of workgroup shared memory");
    auto input = x.contiguous();
    // every projection reads its activations as 16-byte vectors
    if (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) input = input.clone();
    const half* nw = norm_weight(norm, input);
    TORCH_CHECK(!nw || (k == NORM_K && !residual && (gate || outputs == 2)),
                "a fused RMSNorm needs a 4096-wide input and a gate/up or plain projection");
    auto y = torch::empty({1, 1, gate ? n/2 : n}, x.options().dtype(torch::kHalf));
    auto dst = reinterpret_cast<half*>(y.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(input.data_ptr<at::Half>());
    auto w = static_cast<const uint8_t*>(weights.const_data_ptr());
    auto sc = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int tiles = weights.size(0);
    if (gate) {
        TORCH_CHECK(outputs == 4 && !residual, "expected interleaved gate/up weights");
        if (nw) launch<4, false, true, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n,
                                             nullptr, nw, (float)eps);
        else launch<4, false, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    } else if (residual) {
        TORCH_CHECK(outputs == 2 && residual->sizes() == y.sizes() && residual->device() == x.device()
                    && residual->is_contiguous(), "invalid residual for output tile");
        launch<2, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n,
            reinterpret_cast<const half*>(residual->data_ptr<at::Half>()));
    } else if (outputs == 2) {
        if (nw) launch<2, false, false, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n,
                                              nullptr, nw, (float)eps);
        else launch<2>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    } else {
        launch<4>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor qkv(torch::Tensor x, torch::Tensor w, torch::Tensor scales, double threshold,
                  torch::Tensor cos, torch::Tensor sin, torch::Tensor position, torch::Tensor slot,
                  torch::Tensor keys, torch::Tensor values,
                  std::optional<torch::Tensor> norm = std::nullopt, double eps = 1e-5) {
    TORCH_CHECK(BLOCK_K == 64 && x.is_cuda() && x.is_contiguous() && x.numel()==4096 &&
        w.sizes()==at::IntArrayRef({768,4,64,4,16,1}) && w.scalar_type()==torch::kInt8 &&
        scales.sizes()==at::IntArrayRef({32,6144}) && keys.dim()==4 && keys.size(0)==1 &&
        keys.size(1)==8 && keys.size(3)==128 && keys.sizes()==values.sizes() &&
        cos.dim()==3 && cos.size(0)==1 && cos.size(2)==128 && cos.sizes()==sin.sizes() &&
        cos.size(1) >= keys.size(2) && position.numel() == 1 && slot.numel() == 1, "invalid QKV decode layout");
    for(const auto& tensor : {w,scales,cos,sin,position,slot,keys,values})
        TORCH_CHECK(tensor.device()==x.device() && tensor.is_contiguous(),"invalid QKV device or strides");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) x = x.clone();   // 16-byte activation loads
    const half* nw = norm_weight(norm, x);
    Rotary rope{reinterpret_cast<const half*>(cos.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(sin.data_ptr<at::Half>()),
                position.data_ptr<int64_t>(),slot.data_ptr<int64_t>(),
                reinterpret_cast<half*>(keys.data_ptr<at::Half>()),
                reinterpret_cast<half*>(values.data_ptr<at::Half>()),static_cast<int>(keys.size(2))};
    auto dst = reinterpret_cast<half*>(y.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto wp = static_cast<const uint8_t*>(w.const_data_ptr());
    auto sp = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (nw) {
        project_waves<2, false, false, true, true><<<768, 128, 0, stream>>>(
            dst, src, wp, sp, threshold, 6144, nullptr, rope, nw, (float)eps);
    } else {
        project_waves<2, false, false, true><<<768, 128, 0, stream>>>(
            dst, src, wp, sp, threshold, 6144, nullptr, rope);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// qkv_rope plus single-token attention in the same launch; returns the attention output
// [1, 1, 4096]. tickets: int32 [80 * 32], zeros before the first call, kept across calls;
// partials: float32 [32 * 4 * 132] scratch.
torch::Tensor qkv_attend(torch::Tensor x, torch::Tensor w, torch::Tensor scales, double threshold,
                         torch::Tensor cos, torch::Tensor sin, torch::Tensor position, torch::Tensor slot,
                         torch::Tensor keys, torch::Tensor values, torch::Tensor tickets, torch::Tensor partials,
                         std::optional<torch::Tensor> norm = std::nullopt, double eps = 1e-5) {
    TORCH_CHECK(BLOCK_K == 64 && x.is_cuda() && x.is_contiguous() && x.numel()==4096 &&
        w.sizes()==at::IntArrayRef({768,4,64,4,16,1}) && w.scalar_type()==torch::kInt8 &&
        scales.sizes()==at::IntArrayRef({32,6144}) && keys.dim()==4 && keys.size(0)==1 &&
        keys.size(1)==8 && keys.size(3)==128 && keys.sizes()==values.sizes() && keys.size(2) <= 8192 &&
        cos.dim()==3 && cos.size(0)==1 && cos.size(2)==128 && cos.sizes()==sin.sizes() &&
        cos.size(1) >= keys.size(2) && position.numel() == 1 && slot.numel() == 1 &&
        keys.size(2) <= ATTEND_CHUNKS * CHUNK && tickets.scalar_type() == torch::kInt32 && tickets.numel() == COUNTERS * LINE &&
        partials.scalar_type() == torch::kFloat && partials.numel() >= 32 * ATTEND_CHUNKS * PARTIAL,
        "invalid QKV attention decode layout (cache capacity at most 256)");
    for(const auto& tensor : {w,scales,cos,sin,position,slot,keys,values,tickets,partials})
        TORCH_CHECK(tensor.device()==x.device() && tensor.is_contiguous(),"invalid QKV device or strides");
    c10::cuda::CUDAGuard guard(x.device());
    auto query = torch::empty_like(x);
    auto out = torch::empty_like(x);
    if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) x = x.clone();
    const half* nw = norm_weight(norm, x);
    Rotary rope{reinterpret_cast<const half*>(cos.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(sin.data_ptr<at::Half>()),
                position.data_ptr<int64_t>(),slot.data_ptr<int64_t>(),
                reinterpret_cast<half*>(keys.data_ptr<at::Half>()),
                reinterpret_cast<half*>(values.data_ptr<at::Half>()),static_cast<int>(keys.size(2)),
                reinterpret_cast<unsigned*>(tickets.data_ptr<int>()),
                reinterpret_cast<half*>(out.data_ptr<at::Half>()), partials.data_ptr<float>()};
    auto dst = reinterpret_cast<half*>(query.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto wp = static_cast<const uint8_t*>(w.const_data_ptr());
    auto sp = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (nw) {
        project_waves<2, false, false, true, true, 64, 2, true><<<768 + (ATTEND_PROBE == 1 ? 0 : 32 * ATTEND_CHUNKS), 128, 0, stream>>>(
            dst, src, wp, sp, threshold, 6144, nullptr, rope, nw, (float)eps);
    } else {
        project_waves<2, false, false, true, false, 64, 2, true><<<768 + (ATTEND_PROBE == 1 ? 0 : 32 * ATTEND_CHUNKS), 128, 0, stream>>>(
            dst, src, wp, sp, threshold, 6144, nullptr, rope);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("fused_mistral_mlp") = true;
    // norm: the layer's RMSNorm weight; x is then the un-normalized hidden state.
    m.attr("fused_rms_norm") = true;
    m.def("qkv_rope", &qkv, pybind11::arg("x"), pybind11::arg("weights"), pybind11::arg("scales"),
          pybind11::arg("threshold"), pybind11::arg("cos"), pybind11::arg("sin"), pybind11::arg("position"),
          pybind11::arg("slot"), pybind11::arg("keys"), pybind11::arg("values"),
          pybind11::arg("norm") = std::nullopt, pybind11::arg("eps") = 1e-5);
    m.def("qkv_attend", &qkv_attend, pybind11::arg("x"), pybind11::arg("weights"), pybind11::arg("scales"),
          pybind11::arg("threshold"), pybind11::arg("cos"), pybind11::arg("sin"), pybind11::arg("position"),
          pybind11::arg("slot"), pybind11::arg("keys"), pybind11::arg("values"), pybind11::arg("tickets"), pybind11::arg("partials"),
          pybind11::arg("norm") = std::nullopt, pybind11::arg("eps") = 1e-5);
    m.def("pack_weights", &pack_weights, "Tile packed int4 weights once before decode");
    m.def("sparse_int4_gemv", &gemv, pybind11::arg("x"), pybind11::arg("weights"),
          pybind11::arg("scales"), pybind11::arg("threshold"), pybind11::arg("residual") = std::nullopt,
          pybind11::arg("gate") = false, pybind11::arg("norm") = std::nullopt, pybind11::arg("eps") = 1e-5);
}
