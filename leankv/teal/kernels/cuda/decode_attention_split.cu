// decode_attention_split.cu — single-token GQA attention split over position chunks.
//
// decode_attention.cu launches one 1024-thread workgroup per query head: 32 blocks on a
// 256-CU GPU, so seven eighths of the machine idles and every block walks the whole cache
// serially. This version launches `splits` workgroups per head, each covering a contiguous
// range of positions, writes (max, sum, unnormalized weighted V), and a tiny second kernel
// combines the splits with the log-sum-exp weights (flash-decoding).
//
// The split workgroup is the decode_attention kernel with [0, n) replaced by [lo, hi) and
// the final normalize replaced by a partial write, so the score/softmax/value code and its
// roundings are the same. `combine_heads` is one block of 128 threads per head.
//
// Peak shared memory is the same as decode_attention (parts[64][128] = 32 KB).

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int THREADS = 1024;
constexpr int DIM = 128;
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
constexpr int SCORE_LANES = 4;
constexpr int ROW_LANES = DIM / 8;
constexpr int ROW_GROUPS = THREADS / ROW_LANES;
constexpr int V_PREFETCH = 4;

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
attend_split(float *__restrict__ partial, float *__restrict__ pmax, float *__restrict__ psum,
             const half *__restrict__ query, const half *__restrict__ keys,
             const half *__restrict__ values, const int64_t *__restrict__ cache_position,
             int capacity, int groups, float scale, int splits) {
    extern __shared__ float probs[];          // [capacity]
    __shared__ float q[DIM];
    __shared__ float scratch[WAVES];
    __shared__ float parts[ROW_GROUPS][DIM];

    const int tid = threadIdx.x;
    const int head = blockIdx.x / splits, split = blockIdx.x % splits;
    const int slot = head * splits + split;
    const int kv = head / groups;
    const int n = min((int)cache_position[0] + 1, capacity);
    const int chunk = (n + splits - 1) / splits;
    const int lo = split * chunk, hi = min(lo + chunk, n);

    if (lo >= hi) {   // this split has no positions
        if (tid == 0) { pmax[slot] = -INFINITY; psum[slot] = 0.f; }
        for (int d = tid; d < DIM; d += THREADS) partial[(size_t)slot * DIM + d] = 0.f;
        return;
    }

    const half *k_head = keys + (size_t)kv * capacity * DIM;
    const int sub = tid % SCORE_LANES, lane = tid % ROW_LANES, group = tid / ROW_LANES;
    const half *v_head = values + (size_t)kv * capacity * DIM + lane * 8;
    const int first = tid / SCORE_LANES;
    uint4 k_first[DIM / SCORE_LANES / 8] = {};
    if (lo + first < hi) {
        const uint4 *row = reinterpret_cast<const uint4 *>(
            k_head + (size_t)(lo + first) * DIM + sub * (DIM / SCORE_LANES));
#pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c) k_first[c] = row[c];
    }
    uint4 v_first[V_PREFETCH] = {};
#pragma unroll
    for (int i = 0; i < V_PREFETCH; ++i) {
        const int t = lo + group + i * ROW_GROUPS;
        if (t < hi) v_first[i] = *reinterpret_cast<const uint4 *>(v_head + (size_t)t * DIM);
    }
    if (tid < DIM) q[tid] = __half2float(query[head * DIM + tid]);
    __syncthreads();

    // 1. scores over this split's positions
    float local_max = -INFINITY;
    for (int t = lo + first; t < hi; t += THREADS / SCORE_LANES) {
        uint4 raw[DIM / SCORE_LANES / 8];
#pragma unroll
        for (int c = 0; c < DIM / SCORE_LANES / 8; ++c)
            raw[c] = t == lo + first
                         ? k_first[c]
                         : reinterpret_cast<const uint4 *>(
                               k_head + (size_t)t * DIM + sub * (DIM / SCORE_LANES))[c];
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

    // 2. softmax over this split
    const float m = block_reduce(local_max, scratch, true);
    float local_sum = 0.f;
    for (int t = lo + tid; t < hi; t += THREADS) {
        const float e = __expf(probs[t] - m);
        probs[t] = e;
        local_sum += e;
    }
    const float total = block_reduce(local_sum, scratch, false);

    // 3. values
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
        const int t = lo + group + i * ROW_GROUPS;
        if (t < hi) accumulate(v_first[i], t);
    }
    for (int t = lo + group + V_PREFETCH * ROW_GROUPS; t < hi; t += ROW_GROUPS)
        accumulate(*reinterpret_cast<const uint4 *>(v_head + (size_t)t * DIM), t);
#pragma unroll
    for (int j = 0; j < 8; ++j) parts[group][lane * 8 + j] = acc[j];
    __syncthreads();
    {
        const int d = tid % DIM, part = tid / DIM;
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
        partial[(size_t)slot * DIM + tid] = s;   // unnormalized, combined later
    }
    if (tid == 0) { pmax[slot] = m; psum[slot] = total; }
}

__global__ void __launch_bounds__(DIM)
combine(half *__restrict__ out, const float *__restrict__ partial, const float *__restrict__ pmax,
        const float *__restrict__ psum, int heads, int splits) {
    const int h = blockIdx.x, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, pmax[h * splits + s]);
    float num = 0.f, denom = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float w = __expf(pmax[h * splits + s] - M);
        denom += w * psum[h * splits + s];
        num += w * partial[(size_t)(h * splits + s) * DIM + d];
    }
    out[h * DIM + d] = __float2half(num / denom);
}

}  // namespace

torch::Tensor decode_attention_split(torch::Tensor query, torch::Tensor keys, torch::Tensor values,
                                     torch::Tensor cache_position, int64_t splits) {
    TORCH_CHECK(query.is_cuda() && keys.device() == query.device() && values.device() == query.device() &&
                cache_position.device() == query.device(), "expected all tensors on one GPU");
    TORCH_CHECK(query.scalar_type() == torch::kHalf && keys.scalar_type() == torch::kHalf &&
                values.scalar_type() == torch::kHalf && cache_position.scalar_type() == torch::kLong,
                "expected fp16 query and cache, int64 cache_position");
    TORCH_CHECK(keys.dim() == 4 && keys.size(0) == 1 && keys.size(3) == DIM && keys.is_contiguous() &&
                values.sizes() == keys.sizes() && values.is_contiguous(),
                "expected contiguous static caches [1, kv_heads, capacity, 128]");
    TORCH_CHECK(query.is_contiguous() && query.numel() % DIM == 0, "expected contiguous query heads of 128");
    TORCH_CHECK(splits >= 1, "splits must be positive");
    const int kv_heads = keys.size(1), capacity = keys.size(2);
    const int heads = query.numel() / DIM;
    TORCH_CHECK(heads % kv_heads == 0, "query heads must be a multiple of KV heads");
    TORCH_CHECK(capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(query.device());
    const auto opts = query.options();
    auto out = torch::empty({1, 1, heads * DIM}, opts);
    auto partial = torch::empty({heads * splits * DIM}, opts.dtype(torch::kFloat));
    auto pmax = torch::empty({heads * splits}, opts.dtype(torch::kFloat));
    auto psum = torch::empty({heads * splits}, opts.dtype(torch::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();
    attend_split<<<heads * (int)splits, THREADS, capacity * sizeof(float), stream>>>(
        partial.data_ptr<float>(), pmax.data_ptr<float>(), psum.data_ptr<float>(),
        reinterpret_cast<const half *>(query.data_ptr<at::Half>()),
        reinterpret_cast<const half *>(keys.data_ptr<at::Half>()),
        reinterpret_cast<const half *>(values.data_ptr<at::Half>()),
        cache_position.data_ptr<int64_t>(), capacity, heads / kv_heads,
        1.f / sqrtf((float)DIM), (int)splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    combine<<<heads, DIM, 0, stream>>>(
        reinterpret_cast<half *>(out.data_ptr<at::Half>()), partial.data_ptr<float>(),
        pmax.data_ptr<float>(), psum.data_ptr<float>(), heads, (int)splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention_split", &decode_attention_split,
          "single-token GQA attention split over position chunks (flash-decoding)");
}