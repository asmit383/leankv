// decode_layer.cu — every Mistral-7B decoder layer in one launch, batch-1 decode, W4A8,
// ordered by block index instead of by kernel boundaries or grid barriers.
//
// A kernel launch costs about 4.5 us of ramp-up and tail on MI350X beyond the bytes it
// moves, and a decode layer is five launches. Here one ordinary launch holds every phase of
// every layer, laid out block after block:
//
//   QKV       192 blocks  input RMSNorm, W4A8, RoPE; q to q_buf, new K/V row to the cache
//   attention  32 blocks  one head each
//   o_proj    128 blocks  h2 = h + o
//   gate/up   448 blocks  post-attention RMSNorm, SiLU(gate) * up
//   down      896 blocks  512 output tiles x 7 parts of 2048 inputs; the last part of a tile
//                         to finish (atomic ticket) adds the parts in order plus h2
//
// A block is four one-wave work items (attention: one head with all 256 threads). It first
// issues its weight loads, then waits for the previous phase to be complete, stages its input
// vector in shared memory, computes, stores and reports itself done. A block only ever waits
// on blocks with lower indices, which the hardware dispatches first, so the launch cannot
// deadlock however few blocks fit; and every resident block's weights are in flight while
// earlier phases finish, which kernel boundaries prevent.
//
// Completion without a hot spot: a finished block adds 1 to one of 64 sub-counters of its
// phase (each on its own 128-byte line); the block that completes a sub-counter adds 1 to the
// phase's second-level counter; the one that completes that writes the phase's done flag in
// R copies 4 KB apart, and a waiting block polls copy blockIdx % R. Every launch adds exactly
// the same counts, so a counter is complete when it reaches a multiple of its share; flags hold
// the launch number (signal word 0, advanced by the block that finishes the last phase). So
// nothing is reset between tokens and the launch can be replayed from a graph.
//
// Data that one phase writes and another reads goes through buffer loads and stores with
// sc0 sc1, which bypass the per-XCD L2 (the eight XCDs' L2 caches are not coherent with each
// other); a block waits for its stores to be acknowledged before reporting done. Counter
// updates are relaxed: a release would write back the whole L2.
//
// Projection arithmetic is the W4A8 of sparse_int4_ext_wave64_direct.cu: activations
// quantized to int8 per 64-row split (s = max|x| / 127), weights in that file's
// pack_weights layout, v_dot4_i32_i8, sum((n - 8) q) = acc - 8 sum(q).

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int HIDDEN = 4096, FF = 14336, QKV_N = 6144, HEADS = 32, KV_HEADS = 8, DIM = 128;
constexpr int BLOCK_K = 64, COLUMNS = 4, SPLITS = HIDDEN / BLOCK_K;     // 64
constexpr int THREADS = 256, ITEMS = THREADS / 64;                       // four one-wave items
constexpr int QKV_TILES = QKV_N / 8, O_TILES = HIDDEN / 8, GU_TILES = 2 * FF / 16;
constexpr int DN_SPLITS = FF / BLOCK_K, DN_PARTS = 7, DN_PART_SPLITS = DN_SPLITS / DN_PARTS;   // 224, 7, 32
constexpr int DN_TILES = HIDDEN / 8, DN_ITEMS = DN_TILES * DN_PARTS;
constexpr int PHASES = 5;
constexpr int PAIRS = ITEMS / 2;                                        // projection tiles per block
constexpr int BLOCKS[PHASES] = {QKV_TILES / PAIRS, HEADS, O_TILES / PAIRS, GU_TILES / PAIRS, DN_ITEMS / ITEMS};
constexpr int PER_LAYER = BLOCKS[0] + BLOCKS[1] + BLOCKS[2] + BLOCKS[3] + BLOCKS[4];   // 2464
static_assert(DN_TILES % ITEMS == 0, "a down block's items share one part");

// ---- buffer memory access -----------------------------------------------------------------
// COHERENT (sc0 sc1) bypasses the per-XCD L2 for data written within the launch; STREAM (nt)
// marks weights, read once per token.
constexpr int COHERENT = 1 | 16, STREAM = 2, PLAIN = 0;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
template <int AUX = COHERENT>
__device__ __forceinline__ uint4 load16(const void* base, int byte_offset) {
    const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsrc(base), byte_offset, 0, AUX);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint32_t load4(const void* base, int byte_offset) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc(base), byte_offset, 0, COHERENT);
}
template <int AUX>
__device__ __forceinline__ float load_half(const half* base, int index) {
    return __half2float(__ushort_as_half(__builtin_amdgcn_raw_buffer_load_b16(rsrc(base), index * 2, 0, AUX)));
}
__device__ __forceinline__ void store2(void* base, int byte_offset, unsigned short v) {
    __builtin_amdgcn_raw_buffer_store_b16(v, rsrc(base), byte_offset, 0, COHERENT);
}
__device__ __forceinline__ void store4(void* base, int byte_offset, uint32_t v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, rsrc(base), byte_offset, 0, COHERENT);
}
__device__ __forceinline__ uint32_t pack(half a, half b) {
    return (uint32_t)__half_as_ushort(a) | ((uint32_t)__half_as_ushort(b) << 16);
}
__device__ __forceinline__ float as_float(uint32_t v) { return __uint_as_float(v); }

// ---- W4A8 pieces (as in sparse_int4_ext_wave64_direct.cu) --------------------------------
__device__ __forceinline__ void quantize_split(const float* v, float threshold, int* q, float& scale, int& sum) {
    float x[16], m = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        x[j] = fabsf(v[j]) <= threshold ? 0.f : v[j];
        m = fmaxf(m, fabsf(x[j]));
    }
    #pragma unroll
    for (int o = 1; o < COLUMNS; o *= 2) m = fmaxf(m, __shfl_xor(m, o, 64));
    const float inv = m > 0.f ? 127.f / m : 0.f;
    int mine[4] = {}, s = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int value = min(127, max(-127, __float2int_rn(x[j] * inv)));
        s += value;
        mine[j / 4] |= (value & 0xFF) << (8 * (j % 4));
    }
    #pragma unroll
    for (int o = 1; o < COLUMNS; o *= 2) s += __shfl_xor(s, o, 64);
    const int first = __lane_id() & ~(COLUMNS - 1);
    #pragma unroll
    for (int w = 0; w < 16; ++w) q[w] = __shfl(mine[w % 4], first + w / 4, 64);
    scale = m / 127.f;
    sum = s;
}

template <int OUTPUTS>
__device__ __forceinline__ void dot_split(const uint4* w, const int* q, int* acc) {
    #pragma unroll
    for (int c = 0; c < 2 * OUTPUTS; ++c) {
        const int half_rows = c / OUTPUTS, j = c % OUTPUTS;
        const uint32_t words[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int word = half_rows * 8 + 2 * k;
            acc[j] = __builtin_amdgcn_sdot4((int)(words[k] & 0x0F0F0F0Fu), q[word], acc[j], false);
            acc[j] = __builtin_amdgcn_sdot4((int)((words[k] >> 4) & 0x0F0F0F0Fu), q[word + 1], acc[j], false);
        }
    }
}

// A projection tile is two waves, exactly as project_waves<..., Waves = 2> in
// sparse_int4_ext_wave64_direct.cu, so every rounding matches the five-kernel path: thread
// row r = 16 * (wave of the pair) + lane / 4 covers splits r and r + 32; a wave sums its two
// splits, reduces over its 16 rows with lane shuffles, and the pair adds the two waves' totals
// in order. The RMSNorm's sum of squares is combined the same way.
constexpr int PAIR_ROWS = 32, PER = SPLITS / PAIR_ROWS;   // 2 splits per lane

// Weights and group scales of one 4096-wide output tile for one lane of a pair.
struct TileWeights {
    uint4 w[PER][8];
    float scale[PER][4];
    template <int OUTPUTS>
    __device__ void load(const uint4* weights, const half* scales, int n, int tile, int row, int lane_col) {
        const int col = (tile * COLUMNS + lane_col) * OUTPUTS;
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int split = row + PAIR_ROWS * p;
            #pragma unroll
            for (int c = 0; c < 2 * OUTPUTS; ++c)
                w[p][c] = load16<STREAM>(weights, ((((tile * 2 * OUTPUTS + c) * SPLITS + split) * COLUMNS) + lane_col) * 16);
            #pragma unroll
            for (int j = 0; j < OUTPUTS; ++j) scale[p][j] = load_half<STREAM>(scales, (split / 2) * n + col + j);
        }
    }
};

// The 16 inputs of `split` for this lane's column: x[split * 64 + lane_col * 16 ..].
__device__ __forceinline__ void load_split(const half* x, int split, int lane_col, float (&v)[16]) {
    const uint4* src = reinterpret_cast<const uint4*>(x + split * BLOCK_K + lane_col * 16);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint4 raw = src[u];
        const half* h = reinterpret_cast<const half*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[8 * u + j] = __half2float(h[j]);
    }
}

struct PairShared {
    float combine[2][2][16];   // [pair][wave of the pair][column * outputs]
    float squares[2][2];
};

// One pair's 4096-wide projection tile of x (shared memory), with LlamaRMSNorm's roundings
// fp16(fp16(x * inv) * weight) when norm is given. Every wave of the block must call it (it
// synchronizes the block). Lanes 0..3 of the pair's first wave return the totals.
template <int OUTPUTS>
__device__ void project_pair(const TileWeights& tw, const half* x, const half* norm, float eps, float threshold,
                             int pair, int w2, int row, int lane_col, PairShared& sh, float (&out)[OUTPUTS]) {
    const int lane = threadIdx.x % 64;
    float v[PER][16];
    #pragma unroll
    for (int p = 0; p < PER; ++p) load_split(x, row + PAIR_ROWS * p, lane_col, v[p]);
    if (norm) {
        float sum = 0.f;
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) sum += v[p][j] * v[p][j];
        }
        #pragma unroll
        for (int o = 32; o > 0; o /= 2) sum += __shfl_xor(sum, o, 64);
        if (lane == 0) sh.squares[pair][w2] = sum;
        __syncthreads();
        sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) sum += sh.squares[pair][k];
        const float inv = static_cast<float>(1.0 / sqrt(static_cast<double>(sum * (1.f / HIDDEN) + eps)));
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            float w[16];
            load_split(norm, row + PAIR_ROWS * p, lane_col, w);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float scaled = v[p][j] * inv;
                asm volatile("" : "+v"(scaled));
                v[p][j] = __half2float(__float2half(__half2float(__float2half(scaled)) * w[j]));
            }
        }
    }
    float part[OUTPUTS] = {};
    #pragma unroll
    for (int p = 0; p < PER; ++p) {
        int q[16], qs, acc[OUTPUTS] = {};
        float s;
        quantize_split(v[p], threshold, q, s, qs);
        dot_split<OUTPUTS>(tw.w[p], q, acc);
        #pragma unroll
        for (int j = 0; j < OUTPUTS; ++j) part[j] += (float)(acc[j] - 8 * qs) * s * tw.scale[p][j];
    }
    #pragma unroll
    for (int j = 0; j < OUTPUTS; ++j) {
        #pragma unroll
        for (int o = COLUMNS; o < 64; o *= 2) part[j] += __shfl_xor(part[j], o, 64);
    }
    if (lane < COLUMNS) {
        #pragma unroll
        for (int j = 0; j < OUTPUTS; ++j) sh.combine[pair][w2][lane * OUTPUTS + j] = part[j];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < OUTPUTS; ++j) {
        float total = 0.f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) total += sh.combine[pair][k][(lane % COLUMNS) * OUTPUTS + j];
        out[j] = total;
    }
}

// Copies `count` halves into shared memory with 16-byte loads (AUX: COHERENT for data
// written within the launch, PLAIN for read-only data); every thread hits the barrier.
template <int AUX = COHERENT>
__device__ void stage(half* dst, const half* src, int count, int tid) {
    for (int i = tid; i < count / 8; i += THREADS) reinterpret_cast<uint4*>(dst)[i] = load16<AUX>(src, i * 16);
    __syncthreads();
}

// One layer's weights, caches and TEAL thresholds, as pack_layers lays them out on the device.
struct LayerWeights {
    const uint4* qkv_w; const half* qkv_s;
    const uint4* o_w; const half* o_s;
    const uint4* gu_w; const half* gu_s;
    const uint4* dn_w; const half* dn_s;
    const half* input_norm; const half* post_norm;
    half* keys; half* values;   // [8, capacity, 128] each
    float t_qkv, t_o, t_gu, t_dn;   // 0 for dense
};

// ---- phase completion ---------------------------------------------------------------------
constexpr int SUB = 64, R = 16;
constexpr int SUB_REGION = SUB * 32 + 32;   // words per phase: sub-counter lines, then level 2
constexpr int FLAG_STRIDE = 1024;           // words: copies of a done flag sit 4 KB apart
constexpr int MAX_LAYERS = 32;
// signal layout (words), the same for any layer count so one scratch serves every table:
// [0] launch number, then MAX_LAYERS * PHASES counter regions, then the flags
constexpr int64_t FLAG_BASE = 32 + (int64_t)MAX_LAYERS * PHASES * SUB_REGION;
constexpr int64_t SIGNAL_WORDS = FLAG_BASE + (int64_t)MAX_LAYERS * PHASES * R * FLAG_STRIDE;

struct Chain {
    const LayerWeights* layers; int count; int capacity;
    const half* input; half* output;   // [4096] residual stream in and out
    float eps;
    const half* cos; const half* sin; const int64_t* position; const int64_t* slot;
    // scratch, written and read within the launch
    half* h_mid[2]; half* q_buf; half* attn_buf; half* h2_buf; half* g_buf; float* dn_part; unsigned* tickets;
    unsigned* signal;
    unsigned long long* stamps;   // optional: per block start, inputs ready, done (100 MHz clock)
};

__device__ __forceinline__ unsigned* done_flag(const Chain& S, int ph, int copy) {
    return S.signal + FLAG_BASE + ((int64_t)ph * R + copy) * FLAG_STRIDE;
}

// Waits until phase ph of this launch is complete.
__device__ void wait_phase(const Chain& S, int ph, unsigned epoch) {
    if (threadIdx.x == 0) {
        unsigned* flag = done_flag(S, ph, blockIdx.x % R);
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < epoch) __builtin_amdgcn_s_sleep(1);
        if (S.stamps) S.stamps[blockIdx.x * 3 + 1] = __builtin_amdgcn_s_memrealtime();
    }
    __syncthreads();
}

// Reports this block done with phase ph (its index within the phase: k, of `blocks`), after
// every wave's stores are acknowledged. last: this is the launch's final phase.
__device__ void finish_phase(const Chain& S, int ph, int k, int blocks, unsigned epoch, bool last) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        if (S.stamps) S.stamps[blockIdx.x * 3 + 2] = __builtin_amdgcn_s_memrealtime();
        const int sub = k % SUB;
        const unsigned in_sub = blocks / SUB + (sub < blocks % SUB), subs = blocks < SUB ? blocks : SUB;
        unsigned* region = S.signal + 32 + (int64_t)ph * SUB_REGION;
        if ((__hip_atomic_fetch_add(region + sub * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1) % in_sub == 0 &&
            (__hip_atomic_fetch_add(region + SUB * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1) % subs == 0) {
            for (int r = 0; r < R; ++r) __hip_atomic_store(done_flag(S, ph, r), epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            // every block of the launch is done: the next launch counts one higher
            if (last) __hip_atomic_store(S.signal, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---- attention: one head with the whole block ---------------------------------------------
// Rows of earlier positions are loaded before waiting for QKV (they are from earlier tokens);
// the current position's row, written by this launch's QKV, is loaded coherently after.
constexpr int SCORE_LANES = 4, SCORE_PASS = THREADS / SCORE_LANES, K_PREFETCH = 2;   // 128 positions
constexpr int ROW_LANES = DIM / 8, ROW_GROUPS = THREADS / ROW_LANES, V_PREFETCH = 8;     // 128 positions
__device__ void attend_head(const Chain& S, const LayerWeights& W, int head, int ph_qkv, unsigned epoch, float* probs,
                            float* q, float* scratch, float (*parts)[DIM]) {
    constexpr int WAVES = THREADS / 64, KC = DIM / SCORE_LANES / 8;   // 4 chunks of 16 bytes per score lane
    const int tid = threadIdx.x, kv = head / (HEADS / KV_HEADS);
    const int current = (int)*S.slot, n = min(current + 1, S.capacity);
    const half* k_head = W.keys + (size_t)kv * S.capacity * DIM;
    const half* v_head = W.values + (size_t)kv * S.capacity * DIM;
    const int sub = tid % SCORE_LANES, first = tid / SCORE_LANES, lane = tid % ROW_LANES, group = tid / ROW_LANES;
    auto k_offset = [&](int t, int c) { return (t * DIM + sub * (DIM / SCORE_LANES)) * 2 + 16 * c; };
    auto v_offset = [&](int t) { return (t * DIM + lane * 8) * 2; };
    uint4 kp[K_PREFETCH][KC], vp[V_PREFETCH];
    #pragma unroll
    for (int i = 0; i < K_PREFETCH; ++i) {
        const int t = first + i * SCORE_PASS;
        #pragma unroll
        for (int c = 0; c < KC; ++c) kp[i][c] = t < n && t != current ? load16<PLAIN>(k_head, k_offset(t, c)) : make_uint4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i) {
        const int t = group + i * ROW_GROUPS;
        vp[i] = t < n && t != current ? load16<PLAIN>(v_head, v_offset(t)) : make_uint4(0, 0, 0, 0);
    }
    wait_phase(S, ph_qkv, epoch);
    if (tid < DIM / 2) {
        const uint32_t pair = load4(S.q_buf, (head * DIM + 2 * tid) * 2);
        q[2 * tid] = __half2float(__ushort_as_half((unsigned short)(pair & 0xFFFF)));
        q[2 * tid + 1] = __half2float(__ushort_as_half((unsigned short)(pair >> 16)));
    }
    #pragma unroll
    for (int i = 0; i < K_PREFETCH; ++i)
        if (first + i * SCORE_PASS == current) {
            #pragma unroll
            for (int c = 0; c < KC; ++c) kp[i][c] = load16(k_head, k_offset(current, c));
        }
    #pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i)
        if (group + i * ROW_GROUPS == current) vp[i] = load16(v_head, v_offset(current));
    __syncthreads();

    float local_max = -INFINITY;
    auto score = [&](int t, const uint4 (&raw)[KC]) {
        float dot = 0.f;
        #pragma unroll
        for (int c = 0; c < KC; ++c) {
            const half2* h = reinterpret_cast<const half2*>(&raw[c]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                const int d = sub * (DIM / SCORE_LANES) + 8 * c + 2 * j;
                dot += q[d] * f.x + q[d + 1] * f.y;
            }
        }
        #pragma unroll
        for (int o = 1; o < SCORE_LANES; o *= 2) dot += __shfl_xor(dot, o, 64);
        dot *= 0.08838834764831845f;   // 1 / sqrt(128)
        if (sub == 0) probs[t] = dot;
        local_max = fmaxf(local_max, dot);
    };
    #pragma unroll
    for (int i = 0; i < K_PREFETCH; ++i)
        if (first + i * SCORE_PASS < n) score(first + i * SCORE_PASS, kp[i]);
    for (int t = first + K_PREFETCH * SCORE_PASS; t < n; t += SCORE_PASS) {
        uint4 raw[KC];
        #pragma unroll
        for (int c = 0; c < KC; ++c) raw[c] = t == current ? load16(k_head, k_offset(t, c)) : load16<PLAIN>(k_head, k_offset(t, c));
        score(t, raw);
    }
    auto reduce = [&](float v, bool is_max) {
        #pragma unroll
        for (int o = 32; o > 0; o /= 2) {
            const float other = __shfl_xor(v, o, 64);
            v = is_max ? fmaxf(v, other) : v + other;
        }
        if (tid % 64 == 0) scratch[tid / 64] = v;
        __syncthreads();
        float r = scratch[0];
        #pragma unroll
        for (int w = 1; w < WAVES; ++w) r = is_max ? fmaxf(r, scratch[w]) : r + scratch[w];
        __syncthreads();
        return r;
    };
    const float m = reduce(local_max, true);
    float local_sum = 0.f;
    for (int t = tid; t < n; t += THREADS) {
        const float e = __expf(probs[t] - m);
        probs[t] = e;
        local_sum += e;
    }
    const float total = reduce(local_sum, false);
    // values: 16 lanes per row (8 dims each), ROW_GROUPS groups over positions
    float acc[8] = {};
    auto accumulate = [&](int t, const uint4& raw) {
        const half2* h = reinterpret_cast<const half2*>(&raw);
        const float p = probs[t];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            acc[2 * j] += p * f.x;
            acc[2 * j + 1] += p * f.y;
        }
    };
    #pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i)
        if (group + i * ROW_GROUPS < n) accumulate(group + i * ROW_GROUPS, vp[i]);
    for (int t = group + V_PREFETCH * ROW_GROUPS; t < n; t += ROW_GROUPS)
        accumulate(t, t == current ? load16(v_head, v_offset(t)) : load16<PLAIN>(v_head, v_offset(t)));
    #pragma unroll
    for (int j = 0; j < 8; ++j) parts[group][lane * 8 + j] = acc[j];
    __syncthreads();
    if (tid < DIM / 2) {   // two dims per thread, one 32-bit coherent store
        float s0 = 0.f, s1 = 0.f;
        for (int g = 0; g < ROW_GROUPS; ++g) {
            s0 += parts[g][2 * tid];
            s1 += parts[g][2 * tid + 1];
        }
        store4(S.attn_buf, (head * DIM + 2 * tid) * 2, pack(__float2half(s0 / total), __float2half(s1 / total)));
    }
}

// CHAIN_WAVES_PER_EU (test_decode_layer.py --waves-per-eu): ask the compiler for that many
// waves per SIMD, trading registers (and possibly spills) for more resident blocks.
#ifdef CHAIN_WAVES_PER_EU
#define CHAIN_OCCUPANCY __attribute__((amdgpu_waves_per_eu(CHAIN_WAVES_PER_EU)))
#else
#define CHAIN_OCCUPANCY
#endif
__global__ void __launch_bounds__(THREADS) CHAIN_OCCUPANCY decoder_chain(Chain S) {
    extern __shared__ float probs[];   // [capacity]
    __shared__ float att_q[DIM];
    __shared__ float att_scratch[THREADS / 64];
    __shared__ float att_parts[ROW_GROUPS][DIM];
    __shared__ __attribute__((aligned(16))) half staged[HIDDEN];   // the phase's input vector (down: its part)
    __shared__ __attribute__((aligned(16))) half norm[HIDDEN];     // QKV and gate/up: the RMSNorm weight
    __shared__ PairShared pair_sh;

    const int layer = blockIdx.x / PER_LAYER;
    int k = blockIdx.x % PER_LAYER, phase = 0;
    while (k >= BLOCKS[phase]) k -= BLOCKS[phase++];
    const int ph = layer * PHASES + phase;
    const unsigned epoch = load4(S.signal, 0) + 1;
    if (S.stamps && threadIdx.x == 0) S.stamps[blockIdx.x * 3] = __builtin_amdgcn_s_memrealtime();
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int lane_col = lane % COLUMNS;
    const int pair = wave / 2, w2 = wave % 2, row = 16 * w2 + lane / COLUMNS;   // projection pairs
    const bool leads = w2 == 0 && lane < COLUMNS;   // lanes holding a pair's totals
    const LayerWeights& W = S.layers[layer];
    const half* h_in = layer == 0 ? S.input : S.h_mid[(layer - 1) & 1];
    half* h_out = layer == S.count - 1 ? S.output : S.h_mid[layer & 1];
    const bool last = layer == S.count - 1 && phase == PHASES - 1;

    if (phase == 0) {   // ---- QKV + input norm + RoPE ------------------------------------------
        const int tile = k * PAIRS + pair;
        TileWeights tw;
        tw.load<2>(W.qkv_w, W.qkv_s, QKV_N, tile, row, lane_col);
        if (layer > 0) wait_phase(S, ph - 1, epoch);
        stage<PLAIN>(norm, W.input_norm, HIDDEN, tid);
        stage(staged, h_in, HIDDEN, tid);
        float total[2];
        project_pair<2>(tw, staged, norm, S.eps, W.t_qkv, pair, w2, row, lane_col, pair_sh, total);
        if (leads) {
            const int col = (tile * COLUMNS + lane_col) * 2;
            const half a = __float2half(total[0]), b = __float2half(total[1]);
            const int pos = (int)*S.position, cache_slot = (int)*S.slot;
            if (col >= 5120) {   // value: no rotation
                const int vv = col - 5120;
                const int index = ((vv / DIM) * S.capacity + cache_slot) * DIM + vv % DIM;
                store4(W.values, index * 2, pack(a, b));
            } else {
                const bool key = col >= 4096;
                const int relative = key ? col - 4096 : col, d = (relative % DIM) / 2;
                const half c = S.cos[pos * DIM + d], s = S.sin[pos * DIM + d];
                auto mul = [](half x, half y) {   // keep each product at fp16, as the unfused path
                    unsigned bits = __half_as_ushort(__hmul(x, y));
                    asm volatile("" : "+v"(bits));
                    return __ushort_as_half(static_cast<unsigned short>(bits));
                };
                const half u = __hsub(mul(a, c), mul(b, s)), w = __hadd(mul(b, c), mul(a, s));
                const int base = key ? ((relative / DIM) * S.capacity + cache_slot) * DIM : (relative / DIM) * DIM;
                half* dest = key ? W.keys : S.q_buf;
                store2(dest, (base + d) * 2, __half_as_ushort(u));
                store2(dest, (base + d + 64) * 2, __half_as_ushort(w));
            }
        }
    } else if (phase == 1) {   // ---- attention -------------------------------------------------
        attend_head(S, W, k, ph - 1, epoch, probs, att_q, att_scratch, att_parts);
    } else if (phase == 2) {   // ---- o_proj + residual -----------------------------------------
        const int tile = k * PAIRS + pair;
        TileWeights tw;
        tw.load<2>(W.o_w, W.o_s, HIDDEN, tile, row, lane_col);
        wait_phase(S, ph - 1, epoch);
        stage(staged, S.attn_buf, HIDDEN, tid);
        float total[2];
        project_pair<2>(tw, staged, nullptr, 0.f, W.t_o, pair, w2, row, lane_col, pair_sh, total);
        if (leads) {
            const int col = (tile * COLUMNS + lane_col) * 2;
            const uint32_t h = load4(h_in, col * 2);
            const half a = __hadd(__float2half(total[0]), __ushort_as_half((unsigned short)(h & 0xFFFF)));
            const half b = __hadd(__float2half(total[1]), __ushort_as_half((unsigned short)(h >> 16)));
            store4(S.h2_buf, col * 2, pack(a, b));
        }
    } else if (phase == 3) {   // ---- post-attention norm + gate/up + SiLU ----------------------
        const int tile = k * PAIRS + pair;
        TileWeights tw;
        tw.load<4>(W.gu_w, W.gu_s, 2 * FF, tile, row, lane_col);
        wait_phase(S, ph - 1, epoch);
        stage<PLAIN>(norm, W.post_norm, HIDDEN, tid);
        stage(staged, S.h2_buf, HIDDEN, tid);
        float total[4];
        project_pair<4>(tw, staged, norm, S.eps, W.t_gu, pair, w2, row, lane_col, pair_sh, total);
        if (leads) {
            const int col = (tile * COLUMNS + lane_col) * 4;
            half o[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const half g = __float2half(total[2 * j]), u = __float2half(total[2 * j + 1]);
                const float a = __half2float(g);
                o[j] = __hmul(__float2half(a / (1.f + expf(-a))), u);
            }
            store4(S.g_buf, col, pack(o[0], o[1]));   // outputs col / 2 and col / 2 + 1
        }
    } else {   // ---- down: part `part` of 7 for output tile `dtile` ----------------------------------
        // part w is wave w of the down kernel (project_waves<2, ..., 224, 7>): splits 16 w + r
        // and 112 + 16 w + r for r = lane / 4
        const int part = k / (DN_TILES / ITEMS), dtile = (k % (DN_TILES / ITEMS)) * ITEMS + wave, r = lane / COLUMNS;
        const int col = (dtile * COLUMNS + lane_col) * 2;
        constexpr int HALF_SPLITS = DN_SPLITS / 2;   // 112
        uint4 dn_w[2][4];
        float dn_s[2][2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int split = 16 * part + r + HALF_SPLITS * p;
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                dn_w[p][c] = load16<STREAM>(W.dn_w, ((((dtile * 4 + c) * DN_SPLITS + split) * COLUMNS) + lane_col) * 16);
            #pragma unroll
            for (int j = 0; j < 2; ++j) dn_s[p][j] = load_half<STREAM>(W.dn_s, (split / 2) * HIDDEN + col + j);
        }
        wait_phase(S, ph - 1, epoch);
        // staged: splits 16 part .. + 16, then 112 + 16 part .. + 16
        for (int i = tid; i < 2 * 16 * BLOCK_K / 8; i += THREADS) {
            const int p = i / (16 * BLOCK_K / 8), within = i % (16 * BLOCK_K / 8);
            reinterpret_cast<uint4*>(staged)[i] = load16(S.g_buf, ((16 * part + HALF_SPLITS * p) * BLOCK_K + within * 8) * 2);
        }
        __syncthreads();
        float d[2] = {};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float v[16];
            load_split(staged, r + 16 * p, lane_col, v);
            int q[16], qs, acc[2] = {};
            float s;
            quantize_split(v, W.t_dn, q, s, qs);
            dot_split<2>(dn_w[p], q, acc);
            #pragma unroll
            for (int j = 0; j < 2; ++j) d[j] += (float)(acc[j] - 8 * qs) * s * dn_s[p][j];
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int o = COLUMNS; o < 64; o *= 2) d[j] += __shfl_xor(d[j], o, 64);
        }
        if (lane < COLUMNS) {
            store4(S.dn_part, (part * HIDDEN + col) * 4, __float_as_uint(d[0]));
            store4(S.dn_part, (part * HIDDEN + col + 1) * 4, __float_as_uint(d[1]));
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");   // the part stores are acknowledged
            int is_last = 0;
            if (lane == 0)
                is_last = __hip_atomic_fetch_add(&S.tickets[dtile], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) ==
                          DN_PARTS - 1;
            is_last = __shfl(is_last, 0, 64);
            if (is_last) {   // add the parts in order, then the residual h2
                float y0 = 0.f, y1 = 0.f;
                #pragma unroll
                for (int pp = 0; pp < DN_PARTS; ++pp) {
                    y0 += as_float(load4(S.dn_part, (pp * HIDDEN + col) * 4));
                    y1 += as_float(load4(S.dn_part, (pp * HIDDEN + col + 1) * 4));
                }
                const uint32_t h2 = load4(S.h2_buf, col * 2);
                const half a = __hadd(__float2half(y0), __ushort_as_half((unsigned short)(h2 & 0xFFFF)));
                const half b = __hadd(__float2half(y1), __ushort_as_half((unsigned short)(h2 >> 16)));
                store4(h_out, col * 2, pack(a, b));
                if (lane == 0) __hip_atomic_store(&S.tickets[dtile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    finish_phase(S, ph, k, BLOCKS[phase], epoch, last);
}

}  // namespace

// The per-layer weights, norms, KV caches and thresholds of a decoder stack as a device
// table for decoder_chain. Weights: W4A8 packed (sparse_int4_ext_wave64_direct.pack_weights);
// caches: static [1, 8, capacity, 128]; thresholds: [layers, 4] (qkv, o, gate/up, down).
torch::Tensor pack_layers(std::vector<torch::Tensor> qkv_w, std::vector<torch::Tensor> qkv_s,
                          std::vector<torch::Tensor> o_w, std::vector<torch::Tensor> o_s,
                          std::vector<torch::Tensor> gu_w, std::vector<torch::Tensor> gu_s,
                          std::vector<torch::Tensor> dn_w, std::vector<torch::Tensor> dn_s,
                          std::vector<torch::Tensor> input_norm, std::vector<torch::Tensor> post_norm,
                          std::vector<torch::Tensor> keys, std::vector<torch::Tensor> values, torch::Tensor thresholds) {
    const size_t n = qkv_w.size();
    TORCH_CHECK(n > 0 && qkv_s.size() == n && o_w.size() == n && o_s.size() == n && gu_w.size() == n &&
                gu_s.size() == n && dn_w.size() == n && dn_s.size() == n && input_norm.size() == n &&
                post_norm.size() == n && keys.size() == n && values.size() == n, "one entry per layer in every list");
    auto t = thresholds.to(torch::kCPU, torch::kFloat).contiguous();
    TORCH_CHECK(t.numel() == (int64_t)n * 4, "expected thresholds [layers, 4]");
    const int64_t capacity = keys[0].size(2);
    auto half_ptr = [](const torch::Tensor& x) { return reinterpret_cast<half*>(x.data_ptr<at::Half>()); };
    std::vector<LayerWeights> table(n);
    for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK(qkv_w[i].scalar_type() == torch::kInt8 && o_w[i].scalar_type() == torch::kInt8 &&
                    gu_w[i].scalar_type() == torch::kInt8 && dn_w[i].scalar_type() == torch::kInt8 &&
                    qkv_w[i].size(0) == QKV_TILES && o_w[i].size(0) == O_TILES && gu_w[i].size(0) == GU_TILES &&
                    dn_w[i].size(0) == DN_TILES && dn_w[i].size(2) == DN_SPLITS,
                    "expected W4A8 packed weights (sparse_int4_ext_wave64_direct.pack_weights)");
        TORCH_CHECK(keys[i].dim() == 4 && keys[i].size(1) == KV_HEADS && keys[i].size(2) == capacity &&
                    keys[i].size(3) == DIM && keys[i].is_contiguous() && values[i].sizes() == keys[i].sizes() &&
                    values[i].is_contiguous(), "expected static caches [1, 8, capacity, 128] of one capacity");
        TORCH_CHECK(input_norm[i].numel() == HIDDEN && post_norm[i].numel() == HIDDEN, "expected 4096-wide norms");
        const float* ti = t.data_ptr<float>() + 4 * i;
        table[i] = LayerWeights{
            reinterpret_cast<const uint4*>(qkv_w[i].data_ptr()), half_ptr(qkv_s[i]),
            reinterpret_cast<const uint4*>(o_w[i].data_ptr()), half_ptr(o_s[i]),
            reinterpret_cast<const uint4*>(gu_w[i].data_ptr()), half_ptr(gu_s[i]),
            reinterpret_cast<const uint4*>(dn_w[i].data_ptr()), half_ptr(dn_s[i]),
            half_ptr(input_norm[i]), half_ptr(post_norm[i]), half_ptr(keys[i]), half_ptr(values[i]),
            ti[0], ti[1], ti[2], ti[3]};
    }
    auto host = torch::from_blob(table.data(), {(int64_t)(n * sizeof(LayerWeights))}, torch::kUInt8);
    return host.to(qkv_w[0].device());
}

// scratch layout (bytes): tickets 4 KB | q 8 KB | attn 8 KB | h2 8 KB | g 28 KB | parts 112 KB |
// two 8 KB residual buffers | signal words
constexpr int64_t TICKETS = 0, Q = 4096, ATTN = Q + 8192, H2 = ATTN + 8192, G = H2 + 8192, PARTS = G + 28672,
                  MID = PARTS + DN_PARTS * HIDDEN * 4, SIGNAL = MID + 2 * HIDDEN * 2;

// Bytes of int32 scratch decoder_chain needs (any table of up to 32 layers). Zero it once and
// keep it: its counters carry over from launch to launch.
int64_t chain_scratch_bytes() { return SIGNAL + SIGNAL_WORDS * 4; }

// Runs every layer of `table` on h_in in one launch and returns the last layer's output.
// scratch: int32, chain_scratch_bytes() bytes, zeroed once and kept across calls. stamps
// (int64, 3 per block): when given, each block's start, inputs-ready and done times.
torch::Tensor decoder_chain_forward(torch::Tensor h_in, torch::Tensor table, int64_t capacity, double eps,
                                    torch::Tensor cos, torch::Tensor sin, torch::Tensor position,
                                    torch::Tensor cache_slot, torch::Tensor scratch,
                                    std::optional<torch::Tensor> stamps) {
    TORCH_CHECK(h_in.is_cuda() && h_in.scalar_type() == torch::kHalf && h_in.numel() == HIDDEN && h_in.is_contiguous(),
                "expected a contiguous fp16 hidden state of 4096");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kUInt8 && table.numel() % sizeof(LayerWeights) == 0,
                "expected a table from pack_layers");
    const int count = (int)(table.numel() / sizeof(LayerWeights));
    TORCH_CHECK(count <= MAX_LAYERS, "at most 32 layers");
    TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kInt32 &&
                scratch.numel() * 4 >= chain_scratch_bytes(), "scratch smaller than chain_scratch_bytes()");
    TORCH_CHECK(capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(h_in.device());
    auto h_out = torch::empty_like(h_in);
    auto base = reinterpret_cast<char*>(scratch.data_ptr());
    Chain S;
    S.layers = reinterpret_cast<const LayerWeights*>(table.data_ptr());
    S.count = count;
    S.capacity = (int)capacity;
    S.input = reinterpret_cast<const half*>(h_in.data_ptr<at::Half>());
    S.output = reinterpret_cast<half*>(h_out.data_ptr<at::Half>());
    S.eps = (float)eps;
    S.cos = reinterpret_cast<const half*>(cos.data_ptr<at::Half>());
    S.sin = reinterpret_cast<const half*>(sin.data_ptr<at::Half>());
    S.position = position.data_ptr<int64_t>();
    S.slot = cache_slot.data_ptr<int64_t>();
    S.tickets = reinterpret_cast<unsigned*>(base + TICKETS);
    S.q_buf = reinterpret_cast<half*>(base + Q);
    S.attn_buf = reinterpret_cast<half*>(base + ATTN);
    S.h2_buf = reinterpret_cast<half*>(base + H2);
    S.g_buf = reinterpret_cast<half*>(base + G);
    S.dn_part = reinterpret_cast<float*>(base + PARTS);
    S.h_mid[0] = reinterpret_cast<half*>(base + MID);
    S.h_mid[1] = reinterpret_cast<half*>(base + MID + HIDDEN * 2);
    S.signal = reinterpret_cast<unsigned*>(base + SIGNAL);
    TORCH_CHECK(!stamps || stamps->numel() >= (int64_t)count * PER_LAYER * 3, "stamps: int64 [3 per block]");
    S.stamps = stamps ? reinterpret_cast<unsigned long long*>(stamps->data_ptr()) : nullptr;
    decoder_chain<<<count * PER_LAYER, THREADS, capacity * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_layers", &pack_layers, "Device table of per-layer weights, caches and thresholds for decoder_chain");
    m.def("chain_scratch_bytes", &chain_scratch_bytes, "Scratch bytes decoder_chain needs");
    m.def("decoder_chain", &decoder_chain_forward,
          "Mistral-7B decoder layers (W4A8, batch 1, single token) in one launch ordered by block index",
          pybind11::arg("h_in"), pybind11::arg("table"), pybind11::arg("capacity"), pybind11::arg("eps"),
          pybind11::arg("cos"), pybind11::arg("sin"), pybind11::arg("position"), pybind11::arg("cache_slot"),
          pybind11::arg("scratch"), pybind11::arg("stamps") = std::nullopt);
}
