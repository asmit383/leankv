// decode_attention.cu — single-token GQA attention over a static KV cache (batch 1).
//
// Replaces F.scaled_dot_product_attention in the decode graph, which runs a general
// flash-attention kernel (~20 us per layer on MI350X) for what is 1 query row per head.
// One workgroup of 1024 threads per query head, so each phase is one short pass:
//   1. scores: four threads per cache position, 32 dimensions each (four 16-byte loads),
//      combined with lane shuffles;
//   2. softmax over the n = cache_position + 1 visible positions (wave shuffles, then
//      one shared-memory step across the 16 waves);
//   3. values: 16 lanes cover a value row with 16-byte loads (coalesced), the 64 row
//      groups take every 64th position, and the groups combine in shared memory in two
//      steps (8 x 8).
// The query, the first pass of keys and the first V_PREFETCH passes of values (256
// positions) are all loaded before anything waits, so short caches cost one memory round
// trip instead of three.
// Positions after cache_position are never read: the causal mask of a static cache.
// Output layout matches the query: [heads * head_dim], head h reads KV head h / groups.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int THREADS = 1024;
constexpr int DIM = 128;   // head_dim
#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
__device__ __forceinline__ float wave_down(float v, int offset) { return __shfl_xor(v, offset, WAVE); }
__device__ __forceinline__ float group_down(float v, int offset) { return __shfl_xor(v, offset, WAVE); }
#else
constexpr int WAVE = 32;
__device__ __forceinline__ float wave_down(float v, int offset) { return __shfl_xor_sync(0xffffffffu, v, offset); }
// The score loop's trip count differs between the 4-lane groups of a warp, so a full-warp mask
// would wait for lanes that already left the loop; name only this lane's group.
__device__ __forceinline__ float group_down(float v, int offset) {
    return __shfl_xor_sync(0xFu << (threadIdx.x % WAVE & ~3u), v, offset);
}
#endif
constexpr int WAVES = THREADS / WAVE;
constexpr int SCORE_LANES = 4;                 // threads per cache position in the scores
constexpr int ROW_LANES = DIM / 8;             // lanes per value row, 8 dims (16 bytes) each
constexpr int ROW_GROUPS = THREADS / ROW_LANES;
constexpr int V_PREFETCH = 4;                  // value passes loaded up front: 4 x 64 positions

__device__ __forceinline__ float block_reduce(float v, float *scratch, bool is_max) {
    for (int offset = WAVE / 2; offset > 0; offset /= 2) {
        const float o = wave_down(v, offset);
        v = is_max ? fmaxf(v, o) : v + o;
    }
    if (threadIdx.x % WAVE == 0) scratch[threadIdx.x / WAVE] = v;
    __syncthreads();
    float r = scratch[0];
#pragma unroll
    for (int w = 1; w < WAVES; ++w) r = is_max ? fmaxf(r, scratch[w]) : r + scratch[w];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(THREADS)
attend(half *__restrict__ out, const half *__restrict__ query, const half *__restrict__ keys,
       const half *__restrict__ values, const int64_t *__restrict__ cache_position, int capacity, int groups,
       float scale) {
    extern __shared__ float probs[];          // [capacity]
    __shared__ float q[DIM];
    __shared__ float scratch[WAVES];
    __shared__ float parts[ROW_GROUPS][DIM];

    const int tid = threadIdx.x, head = blockIdx.x, kv = head / groups;
    const int n = min((int)cache_position[0] + 1, capacity);
    const half *k_head = keys + (size_t)kv * capacity * DIM;
    const int sub = tid % SCORE_LANES, lane = tid % ROW_LANES, group = tid / ROW_LANES;
    const half *v_head = values + (size_t)kv * capacity * DIM + lane * 8;
    // every load the first passes need, before any wait
    const int first = tid / SCORE_LANES;
    uint4 k_first[DIM / SCORE_LANES / 8] = {};
    if (first < n) {
        const uint4 *row = reinterpret_cast<const uint4 *>(k_head + (size_t)first * DIM + sub * (DIM / SCORE_LANES));
#pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c) k_first[c] = row[c];
    }
    uint4 v_first[V_PREFETCH] = {};
#pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i) {
        const int t = group + i * ROW_GROUPS;
        if (t < n) v_first[i] = *reinterpret_cast<const uint4 *>(v_head + (size_t)t * DIM);
    }
    if (tid < DIM) q[tid] = __half2float(query[head * DIM + tid]);
    __syncthreads();

    // 1. scores: thread (position, sub) dots dimensions sub * 32 .. + 32
    float local_max = -INFINITY;
    for (int t = first; t < n; t += THREADS / SCORE_LANES) {
        uint4 raw[DIM / SCORE_LANES / 8];
#pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c)
            raw[c] = t == first ? k_first[c]
                                : reinterpret_cast<const uint4 *>(k_head + (size_t)t * DIM + sub * (DIM / SCORE_LANES))[c];
        float dot = 0.f;
#pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c) {
            const half2 *h = reinterpret_cast<const half2 *>(&raw[c]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                const int d = sub * (DIM / SCORE_LANES) + 8 * c + 2 * j;
                dot += q[d] * f.x + q[d + 1] * f.y;
            }
        }
#pragma unroll
        for (int offset = 1; offset < SCORE_LANES; offset *= 2) dot += group_down(dot, offset);
        dot *= scale;
        if (sub == 0) probs[t] = dot;
        local_max = fmaxf(local_max, dot);
    }

    // 2. softmax
    const float m = block_reduce(local_max, scratch, true);
    float local_sum = 0.f;
    for (int t = tid; t < n; t += THREADS) {
        const float e = __expf(probs[t] - m);
        probs[t] = e;
        local_sum += e;
    }
    const float total = block_reduce(local_sum, scratch, false);   // also orders the probs writes

    // 3. values: lanes own 8 dimensions, row groups own every ROW_GROUPS-th position
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto accumulate = [&](const uint4 &raw, int t) {
        const half2 *h = reinterpret_cast<const half2 *>(&raw);
        const float p = probs[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            acc[2 * j] += p * f.x;
            acc[2 * j + 1] += p * f.y;
        }
    };
#pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i) {
        const int t = group + i * ROW_GROUPS;
        if (t < n) accumulate(v_first[i], t);
    }
    for (int t = group + V_PREFETCH * ROW_GROUPS; t < n; t += ROW_GROUPS)
        accumulate(*reinterpret_cast<const uint4 *>(v_head + (size_t)t * DIM), t);
#pragma unroll
    for (int j = 0; j < 8; ++j) parts[group][lane * 8 + j] = acc[j];
    __syncthreads();
    // 64 groups -> 8 -> 1
    {
        const int d = tid % DIM, part = tid / DIM;   // 8 parts of 8 groups each
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < ROW_GROUPS / 8; ++g) s += parts[part * (ROW_GROUPS / 8) + g][d];
        __syncthreads();
        parts[part][d] = s;
    }
    __syncthreads();
    if (tid < DIM) {
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) s += parts[g][tid];
        out[head * DIM + tid] = __float2half(s / total);
    }
}

}  // namespace

torch::Tensor decode_attention(torch::Tensor query, torch::Tensor keys, torch::Tensor values,
                               torch::Tensor cache_position) {
    TORCH_CHECK(query.is_cuda() && keys.device() == query.device() && values.device() == query.device() &&
                cache_position.device() == query.device(), "expected all tensors on one GPU");
    TORCH_CHECK(query.scalar_type() == torch::kHalf && keys.scalar_type() == torch::kHalf &&
                values.scalar_type() == torch::kHalf && cache_position.scalar_type() == torch::kLong,
                "expected fp16 query and cache, int64 cache_position");
    TORCH_CHECK(keys.dim() == 4 && keys.size(0) == 1 && keys.size(3) == DIM && keys.is_contiguous() &&
                values.sizes() == keys.sizes() && values.is_contiguous(),
                "expected contiguous static caches [1, kv_heads, capacity, 128]");
    const int kv_heads = keys.size(1), capacity = keys.size(2);
    TORCH_CHECK(query.is_contiguous() && query.numel() % DIM == 0, "expected contiguous query heads of 128");
    const int heads = query.numel() / DIM;
    TORCH_CHECK(heads % kv_heads == 0, "query heads must be a multiple of KV heads");
    TORCH_CHECK(capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(query.device());
    auto out = torch::empty({1, 1, heads * DIM}, query.options());
    attend<<<heads, THREADS, capacity * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half *>(out.data_ptr<at::Half>()), reinterpret_cast<const half *>(query.data_ptr<at::Half>()),
        reinterpret_cast<const half *>(keys.data_ptr<at::Half>()), reinterpret_cast<const half *>(values.data_ptr<at::Half>()),
        cache_position.data_ptr<int64_t>(), capacity, heads / kv_heads, 1.f / sqrtf((float)DIM));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention", &decode_attention, "single-token GQA attention over a static KV cache");
}
