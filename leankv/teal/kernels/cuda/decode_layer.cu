// decode_layer.cu — the Mistral-7B decoder stack in one persistent launch, batch-1 decode,
// W4A8. Experimental: correct, not yet faster than the five-kernel path, and not wired into
// mistral_decode.
//
// A kernel launch costs about 4.5 us of ramp-up and tail on MI350X beyond the bytes it
// moves, and a decode layer is five launches (QKV, attention, o_proj, gate/up, down).
// Here 256 workgroups (one per compute unit) of seven one-wave slots run every layer's
// five phases back to back, separated by grid barriers, and load the weights of the next
// phase before waiting at each barrier.
//
//   P1 QKV      768 tiles   input RMSNorm, W4A8, RoPE; q to q_buf, new K/V row to the cache
//   P2 attention 32 heads   one workgroup per head
//   P3 o_proj   512 tiles   h2 = h + o
//   P4 gate/up 1792 tiles   post-attention RMSNorm, SiLU(gate) * up
//   P5 down    3584 items   512 output tiles x 7 parts of 32 splits; the last part of a
//                           tile to finish (atomic ticket) adds the parts in order plus h2
//
// Work item i of a phase runs on workgroup i % 256, slot i / 256, so every phase spreads
// over all compute units. Data that one phase writes and another reads within the launch
// goes through buffer loads and stores with sc0 sc1 set, which bypass the per-XCD L2 (the
// eight XCDs' L2 caches are not coherent with each other); a wave waits for its stores to
// be acknowledged before arriving at a barrier.
//
// Measured on MI350X (test_decode_layer.py, 32 layers in a graph): 75.7 us per layer vs
// 56.6 for the five kernels. The weights prefetched in registers fill the 256 VGPRs and
// spill; the next step is a shared-memory ring filled with buffer_load_lds.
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
// seven one-wave slots: 2 waves per SIMD, so 256 VGPRs per wave for the prefetched weights
constexpr int SLOTS = 7, THREADS = SLOTS * 64, GRID = 256;
constexpr int ROWS = 64 / COLUMNS, P = SPLITS / ROWS;   // a lane covers splits row + 16 p, p < 4
constexpr int QKV_TILES = QKV_N / 8, O_TILES = HIDDEN / 8, GU_TILES = 2 * FF / 16;
constexpr int DN_SPLITS = FF / BLOCK_K, DN_PARTS = 7, DN_PART_SPLITS = DN_SPLITS / DN_PARTS;   // 224, 7, 32
constexpr int DN_TILES = HIDDEN / 8, DN_ITEMS = DN_TILES * DN_PARTS;
static_assert(GU_TILES == GRID * SLOTS && DN_ITEMS == 2 * GRID * SLOTS, "work per slot");

// ---- buffer memory access -----------------------------------------------------------------
// Everything goes through buffer instructions: pointers read from the layer table are generic,
// and generic (flat) loads also count against lgkmcnt, so every __syncthreads would wait for
// the weight prefetches in flight. COHERENT (sc0 sc1) bypasses the per-XCD L2 for data written
// within the launch; STREAM (nt) marks weights, read once per token.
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

// ---- grid barrier ------------------------------------------------------------------------
// Per-workgroup arrival words; the last workgroup (which never runs attention) polls them
// and raises the flag. gen grows by one per barrier and starts from the flag value at
// kernel entry, which every workgroup reads before any of them can pass this launch's
// first barrier. A wave's vector loads return in order, so the polling wave should be one
// with no prefetch in flight.
struct Barrier {
    unsigned* arrivals;
    unsigned* flag;
    unsigned gen;
    // stored: this wave wrote data the next phase reads; it waits for the stores to be
    // acknowledged (vmcnt counts loads too, so issue prefetches after arrive).
    __device__ void arrive(bool stored) {
        ++gen;
        if (stored) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_store(&arrivals[blockIdx.x], gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __device__ void wait(int poll_wave) {
        const int lane = (int)threadIdx.x - 64 * poll_wave;
        if (lane >= 0 && lane < 64) {
            if (blockIdx.x == GRID - 1) {
                for (unsigned b = lane; b < gridDim.x; b += 64)
                    while (__hip_atomic_load(&arrivals[b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != gen) {}
                if (lane == 0) __hip_atomic_store(flag, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else if (lane == 0) {
                while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != gen) {}
            }
        }
        __syncthreads();
    }
};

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

// Weights and group scales of one 4096-wide output tile for one lane: four splits. Sized
// for 4 outputs per column; a 2-output tile uses the first half of each row.
struct TileWeights {
    uint4 w[P][8];
    float scale[P][4];
    template <int OUTPUTS>
    __device__ void load(const uint4* weights, const half* scales, int n, int tile, int row, int lane_col) {
        const int col = (tile * COLUMNS + lane_col) * OUTPUTS;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const int split = row + ROWS * p;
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

// 1 / RMS of the 4096-vector x; the wave's 64 lanes cover it once.
__device__ float rms_inv(const half* x, int row, int lane_col, float eps) {
    float sum = 0.f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        float v[16];
        load_split(x, row + ROWS * p, lane_col, v);
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum += v[j] * v[j];
    }
    #pragma unroll
    for (int o = 32; o > 0; o /= 2) sum += __shfl_xor(sum, o, 64);
    return static_cast<float>(1.0 / sqrt(static_cast<double>(sum * (1.f / HIDDEN) + eps)));
}

// One wave's 4096-wide projection tile of x, with LlamaRMSNorm's roundings
// fp16(fp16(x * inv) * weight) when norm is given; x and norm in shared memory. Lanes 0..3
// return the totals of their column.
template <int OUTPUTS>
__device__ void project_tile(const TileWeights& tw, const half* x, const half* norm, float inv, float threshold,
                             int row, int lane_col, float (&out)[OUTPUTS]) {
    #pragma unroll
    for (int j = 0; j < OUTPUTS; ++j) out[j] = 0.f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        // one split at a time: hoisting the next splits' shared-memory reads would need
        // registers that hold prefetched weights
        asm volatile("" ::: "memory");
        const int split = row + ROWS * p;
        float v[16];
        load_split(x, split, lane_col, v);
        if (norm) {
            float w[16];
            load_split(norm, split, lane_col, w);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float scaled = v[j] * inv;
                asm volatile("" : "+v"(scaled));
                v[j] = __half2float(__float2half(__half2float(__float2half(scaled)) * w[j]));
            }
        }
        int q[16], qs, acc[OUTPUTS] = {};
        float s;
        quantize_split(v, threshold, q, s, qs);
        dot_split<OUTPUTS>(tw.w[p], q, acc);
        #pragma unroll
        for (int j = 0; j < OUTPUTS; ++j) out[j] += (float)(acc[j] - 8 * qs) * s * tw.scale[p][j];
    }
    #pragma unroll
    for (int j = 0; j < OUTPUTS; ++j) {
        #pragma unroll
        for (int o = COLUMNS; o < 64; o *= 2) out[j] += __shfl_xor(out[j], o, 64);
    }
}

// Copies `count` halves written earlier in this launch into shared memory with
// L2-bypassing 16-byte loads by threads first .. first + copiers - 1 (waves with no
// prefetch in flight return sooner); every thread hits the barrier.
__device__ void stage(half* dst, const half* src, int count, int tid, int first = 0, int copiers = THREADS) {
    const int t = tid - first;
    if (t >= 0 && t < copiers)
        for (int i = t; i < count / 8; i += copiers) reinterpret_cast<uint4*>(dst)[i] = load16(src, i * 16);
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

struct Stack {
    const LayerWeights* layers; int count; int capacity;
    const half* input; half* output;   // [4096] residual stream in and out
    float eps;
    const half* cos; const half* sin; const int64_t* position; const int64_t* slot;
    // scratch, written and read within the launch
    half* h_mid[2]; half* q_buf; half* attn_buf; half* h2_buf; half* g_buf; float* dn_part; unsigned* tickets;
    unsigned* sync;
    unsigned long long* stamps; int stamp_layer;   // optional per-workgroup phase timestamps of one layer
};

// ---- P2: single-token attention of one head with the whole workgroup ---------------------
__device__ void attend_head(const Stack& S, const LayerWeights& W, int head, int tid, float* probs, float* q,
                            float* scratch, float (*parts)[DIM]) {
    constexpr int WAVES = THREADS / 64, SCORE_LANES = 4, ROW_LANES = DIM / 8, ROW_GROUPS = THREADS / ROW_LANES;
    const int kv = head / (HEADS / KV_HEADS);
    const int current = (int)*S.slot, n = min(current + 1, S.capacity);
    if (tid < DIM / 2) {
        const uint32_t pair = load4(S.q_buf, (head * DIM + 2 * tid) * 2);
        q[2 * tid] = __half2float(__ushort_as_half((unsigned short)(pair & 0xFFFF)));
        q[2 * tid + 1] = __half2float(__ushort_as_half((unsigned short)(pair >> 16)));
    }
    __syncthreads();
    const half* k_head = W.keys + (size_t)kv * S.capacity * DIM;
    const half* v_head = W.values + (size_t)kv * S.capacity * DIM;
    // scores: four threads per position; the current position's row was written in P1
    const int sub = tid % SCORE_LANES;
    float local_max = -INFINITY;
    for (int t = tid / SCORE_LANES; t < n; t += THREADS / SCORE_LANES) {
        const int offset = (t * DIM + sub * (DIM / SCORE_LANES)) * 2;
        float dot = 0.f;
        #pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c) {
            const uint4 raw = t == current ? load16(k_head, offset + 16 * c) : load16<PLAIN>(k_head, offset + 16 * c);
            const half2* h = reinterpret_cast<const half2*>(&raw);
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
    const int lane = tid % ROW_LANES, group = tid / ROW_LANES;
    float acc[8] = {};
    for (int t = group; t < n; t += ROW_GROUPS) {
        const int offset = (t * DIM + lane * 8) * 2;
        const uint4 raw = t == current ? load16(v_head, offset) : load16<PLAIN>(v_head, offset);
        const half2* h = reinterpret_cast<const half2*>(&raw);
        const float p = probs[t];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            acc[2 * j] += p * f.x;
            acc[2 * j + 1] += p * f.y;
        }
    }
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

__global__ void __launch_bounds__(THREADS) decoder_stack(Stack S) {
    extern __shared__ float probs[];   // [capacity]
    __shared__ float att_q[DIM];
    __shared__ float att_scratch[THREADS / 64];
    __shared__ float att_parts[THREADS / (DIM / 8)][DIM];
    __shared__ __attribute__((aligned(16))) half staged[FF];   // layer input, attention output, h2 or gate/up output
    // the coming layer's QKV weights of slots 0..2 (the 768 tiles), loaded straight into
    // shared memory during the previous layer's P5: held in registers across the layer
    // loop they were spilled
    constexpr int QKV_SLOTS = QKV_TILES / GRID;
    __shared__ uint4 qkv_lds[QKV_SLOTS][P * 4][64];
    __shared__ __attribute__((aligned(16))) half norms[2][HIDDEN];   // this layer's input and post-attention norms

    Barrier barrier{S.sync, S.sync + 1024, __hip_atomic_load(S.sync + 1024, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)};
    bool record = false;
    int mark = 0;
    auto stamp = [&]() {
        if (record && threadIdx.x == 0) S.stamps[blockIdx.x * 16 + mark] = __builtin_amdgcn_s_memrealtime();
        ++mark;
    };
    static_assert(O_TILES == 2 * GRID, "o_proj tiles live in slots 0..1");
    // this slot's QKV tile of the coming layer, loaded during the previous layer's P5
    float qkv_scale[P][2];
    auto prefetch_qkv = [&](const LayerWeights& lw, int slot, int row, int lane_col, int qkv_tile) {
        const auto weights = rsrc(lw.qkv_w);
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const int split = row + ROWS * p;
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                __builtin_amdgcn_raw_ptr_buffer_load_lds(
                    weights, (__attribute__((address_space(3))) void*)&qkv_lds[slot][p * 4 + c][0], 16,
                    ((((qkv_tile * 4 + c) * SPLITS + split) * COLUMNS) + lane_col) * 16, 0, 0, STREAM);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                qkv_scale[p][j] = load_half<STREAM>(lw.qkv_s, (split / 2) * QKV_N + (qkv_tile * COLUMNS + lane_col) * 2 + j);
        }
    };
    {
        const int slot = threadIdx.x / 64, lane = threadIdx.x % 64, qkv_tile = blockIdx.x + GRID * slot;
        if (qkv_tile < QKV_TILES) prefetch_qkv(S.layers[0], slot, lane / COLUMNS, lane % COLUMNS, qkv_tile);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");   // P1's stage barrier then publishes it

    for (int layer = 0; layer < S.count; ++layer) {
        // thread indices from an opaque copy of the thread id, taken again at every phase:
        // else the compiler computes every index and offset of every phase up front (out of
        // the loop, or at the top of the layer) and spills them
        int tid, lane, lane_col, row;
        auto refresh = [&]() {
            tid = threadIdx.x;
            asm volatile("" : "+v"(tid));
            lane = tid % 64;
            lane_col = lane % COLUMNS;
            row = lane / COLUMNS;
        };
        refresh();
        const int slot = __builtin_amdgcn_readfirstlane(tid / 64);
        auto item = [&](int round) { return (int)blockIdx.x + GRID * (slot + SLOTS * round); };
        const int qkv_tile = item(0);
        const LayerWeights& W = S.layers[layer];
        const half* h_in = layer == 0 ? S.input : S.h_mid[(layer - 1) & 1];
        half* h_out = layer == S.count - 1 ? S.output : S.h_mid[layer & 1];
        record = S.stamps && layer == S.stamp_layer;
        mark = 0;
        stamp();

        // ---- P1: QKV + input norm + RoPE --------------------------------------------------
        stage(norms[0], W.input_norm, HIDDEN, tid);
        stage(norms[1], W.post_norm, HIDDEN, tid);
        stage(staged, h_in, HIDDEN, tid);
        if (qkv_tile < QKV_TILES) {
            const float inv = rms_inv(staged, row, lane_col, S.eps);
            float total[2];
            TileWeights tw;
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) tw.w[p][c] = qkv_lds[slot][p * 4 + c][lane];
                #pragma unroll
                for (int j = 0; j < 2; ++j) tw.scale[p][j] = qkv_scale[p][j];
            }
            project_tile<2>(tw, staged, norms[0], inv, W.t_qkv, row, lane_col, total);
            if (lane < COLUMNS) {
                const int col = (qkv_tile * COLUMNS + lane_col) * 2;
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
        }
        barrier.arrive(qkv_tile < QKV_TILES);
        refresh();
        // prefetch the o_proj (P3) weights of slots 0..1, the 512 tiles. Loading gate/up
        // here as well, to stream during attention, was slower (79.1 vs 75.7 us per layer):
        // the register buffer it holds through attention spills
        TileWeights next;
        if (slot < 2) next.load<2>(W.o_w, W.o_s, HIDDEN, item(0), row, lane_col);
        stamp();
        barrier.wait(0);
        stamp();

        // ---- P2: attention ---------------------------------------------------------------
        refresh();
        if (blockIdx.x < HEADS) attend_head(S, W, blockIdx.x, tid, probs, att_q, att_scratch, att_parts);
        stamp();
        barrier.arrive(blockIdx.x < HEADS);
        barrier.wait(0);
        stamp();

        // ---- P3: o_proj + residual -------------------------------------------------------
        refresh();
        stage(staged, S.attn_buf, HIDDEN, tid, 0, 2 * 64);   // slots 0..1: their o_proj weights have landed
        stamp();
        if (slot < 2) {
            const int tile = item(0);
            float total[2];
            project_tile<2>(next, staged, nullptr, 0.f, W.t_o, row, lane_col, total);
            if (lane < COLUMNS) {
                const int col = (tile * COLUMNS + lane_col) * 2;
                const uint32_t h = load4(h_in, col * 2);
                const half a = __hadd(__float2half(total[0]), __ushort_as_half((unsigned short)(h & 0xFFFF)));
                const half b = __hadd(__float2half(total[1]), __ushort_as_half((unsigned short)(h >> 16)));
                store4(S.h2_buf, col * 2, pack(a, b));
            }
        }
        stamp();
        barrier.arrive(slot < 2);
        refresh();
        // prefetch the gate/up (P4) weights
        next.load<4>(W.gu_w, W.gu_s, 2 * FF, item(0), row, lane_col);
        stamp();
        barrier.wait(0);
        stamp();

        // ---- P4: post-attention norm + gate/up + SiLU ------------------------------------
        refresh();
        stage(staged, S.h2_buf, HIDDEN, tid, 2 * 64, THREADS - 2 * 64);
        stamp();
        {
            const int tile = item(0);
            const float inv = rms_inv(staged, row, lane_col, S.eps);
            float total[4];
            project_tile<4>(next, staged, norms[1], inv, W.t_gu, row, lane_col, total);
            stamp();
            if (lane < COLUMNS) {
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
        }
        barrier.arrive(true);
        refresh();
        // prefetch down (P5) weights, two items per slot and two splits of each per lane,
        // then the next layer's QKV tile
        uint4 dn_w[2][2][4];
        float dn_s[2][2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int it = item(r), dtile = it / DN_PARTS, part = it % DN_PARTS;
            const int col = (dtile * COLUMNS + lane_col) * 2;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int split = part * DN_PART_SPLITS + row + ROWS * p;
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    dn_w[r][p][c] = load16<STREAM>(W.dn_w, ((((dtile * 4 + c) * DN_SPLITS + split) * COLUMNS) + lane_col) * 16);
                #pragma unroll
                for (int j = 0; j < 2; ++j) dn_s[r][p][j] = load_half<STREAM>(W.dn_s, (split / 2) * HIDDEN + col + j);
            }
        }
        if (layer + 1 < S.count && qkv_tile < QKV_TILES)   // waited for at the end-of-layer barrier
            prefetch_qkv(S.layers[layer + 1], slot, row, lane_col, qkv_tile);
        stamp();
        barrier.wait(0);
        stamp();

        // ---- P5: down, 7 parts per output tile; the last part to finish completes the tile
        refresh();
        stage(staged, S.g_buf, FF, tid);
        stamp();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int it = item(r), dtile = it / DN_PARTS, part = it % DN_PARTS;
            const int col = (dtile * COLUMNS + lane_col) * 2;
            float d[2] = {};
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float v[16];
                load_split(staged, part * DN_PART_SPLITS + row + ROWS * p, lane_col, v);
                int q[16], qs, acc[2] = {};
                float s;
                quantize_split(v, W.t_dn, q, s, qs);
                dot_split<2>(dn_w[r][p], q, acc);
                #pragma unroll
                for (int j = 0; j < 2; ++j) d[j] += (float)(acc[j] - 8 * qs) * s * dn_s[r][p][j];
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
                int last = 0;
                if (lane == 0)
                    last = __hip_atomic_fetch_add(&S.tickets[dtile], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                           == DN_PARTS - 1;
                last = __shfl(last, 0, 64);
                if (last) {   // add the parts in order, then the residual h2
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
        stamp();
        if (layer + 1 < S.count) {   // the next layer reads all of h_out
            barrier.arrive(true);
            barrier.wait(0);
        }
    }
}

}  // namespace

// The per-layer weights, norms, KV caches and thresholds of a decoder stack as a device
// table for decoder_stack. Weights: W4A8 packed (sparse_int4_ext_wave64_direct.pack_weights);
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

// Runs every layer of `table` on h_in in one persistent launch and returns the last layer's
// output. scratch (int32, >= 64 Ki elements) holds the barrier words, tickets and
// intermediate vectors; keep it and pass it to every call. stamps (int64 [256 * 16]):
// per-workgroup phase timestamps of layer stamp_layer.
torch::Tensor decoder_stack_forward(torch::Tensor h_in, torch::Tensor table, int64_t capacity, double eps,
                                    torch::Tensor cos, torch::Tensor sin, torch::Tensor position,
                                    torch::Tensor cache_slot, torch::Tensor scratch,
                                    std::optional<torch::Tensor> stamps, int64_t stamp_layer) {
    TORCH_CHECK(h_in.is_cuda() && h_in.scalar_type() == torch::kHalf && h_in.numel() == HIDDEN && h_in.is_contiguous(),
                "expected a contiguous fp16 hidden state of 4096");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kUInt8 && table.numel() % sizeof(LayerWeights) == 0,
                "expected a table from pack_layers");
    // scratch layout (bytes): sync 8 KB | tickets 4 KB | q 8 KB | attn 8 KB | h2 8 KB | g 28 KB |
    // parts 112 KB | two 8 KB residual buffers
    constexpr int64_t PARTS = 65536, MID = PARTS + DN_PARTS * HIDDEN * 4, END = MID + 2 * HIDDEN * 2;
    TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kInt32 && scratch.numel() * 4 >= END,
                "scratch too small");
    const c10::cuda::CUDAGuard guard(h_in.device());
    auto h_out = torch::empty_like(h_in);
    auto base = reinterpret_cast<char*>(scratch.data_ptr());
    Stack S;
    S.layers = reinterpret_cast<const LayerWeights*>(table.data_ptr());
    S.count = (int)(table.numel() / sizeof(LayerWeights));
    S.capacity = (int)capacity;
    S.input = reinterpret_cast<const half*>(h_in.data_ptr<at::Half>());
    S.output = reinterpret_cast<half*>(h_out.data_ptr<at::Half>());
    S.eps = (float)eps;
    S.cos = reinterpret_cast<const half*>(cos.data_ptr<at::Half>());
    S.sin = reinterpret_cast<const half*>(sin.data_ptr<at::Half>());
    S.position = position.data_ptr<int64_t>();
    S.slot = cache_slot.data_ptr<int64_t>();
    S.sync = reinterpret_cast<unsigned*>(base);
    S.tickets = reinterpret_cast<unsigned*>(base + 8192);
    S.q_buf = reinterpret_cast<half*>(base + 12288);
    S.attn_buf = reinterpret_cast<half*>(base + 20480);
    S.h2_buf = reinterpret_cast<half*>(base + 28672);
    S.g_buf = reinterpret_cast<half*>(base + 36864);
    S.dn_part = reinterpret_cast<float*>(base + PARTS);
    S.h_mid[0] = reinterpret_cast<half*>(base + MID);
    S.h_mid[1] = reinterpret_cast<half*>(base + MID + HIDDEN * 2);
    S.stamps = stamps ? reinterpret_cast<unsigned long long*>(stamps->data_ptr()) : nullptr;
    S.stamp_layer = (int)stamp_layer;
    decoder_stack<<<GRID, THREADS, capacity * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_layers", &pack_layers, "Device table of per-layer weights, caches and thresholds for decoder_stack");
    m.def("decoder_stack", &decoder_stack_forward,
          "Mistral-7B decoder layers (W4A8, batch 1, single token) in one persistent launch",
          pybind11::arg("h_in"), pybind11::arg("table"), pybind11::arg("capacity"), pybind11::arg("eps"),
          pybind11::arg("cos"), pybind11::arg("sin"), pybind11::arg("position"), pybind11::arg("cache_slot"),
          pybind11::arg("scratch"), pybind11::arg("stamps") = std::nullopt, pybind11::arg("stamp_layer") = 0);
}
