// decode_attention_split.cu — single-token GQA attention split over position chunks.
//
// decode_attention.cu launches one 1024-thread workgroup per query head: 32 blocks on a
// 256-CU GPU, so seven eighths of the machine idles and every block walks the whole cache
// serially. This version launches `splits` workgroups per head (32 * splits blocks, one per
// CU at splits = 8), each covering a contiguous range of positions and writing its
// (max, sum, unnormalized weighted V) partial (flash-decoding).
//
// The splits are combined by the last split workgroup of each head, not by a second
// launch. After a block's partial stores are acknowledged it takes a per-head ticket
// (agent-scope relaxed atomic, the same idiom as decode_layer.cu's down phase); the block
// that completes the ticket sums the splits with the log-sum-exp weights and writes the
// head's 128 outputs. No block ever waits for another block, so the launch cannot deadlock
// at any occupancy. Partials travel through sc0 sc1 buffer stores and loads (COHERENT
// below), which bypass the per-XCD L2: the eight L2s are not coherent with each other, and
// the ticket's relaxed atomic orders the stores without writing back or invalidating an L2
// (the reason sparse_int4_rowskip.cu's last-arrival variant was slow).
//
// The split workgroup is the decode_attention kernel with [0, n) replaced by [lo, hi) and
// the final normalize replaced by a partial write, so the score/softmax/value code and its
// roundings are the same. The combine reproduces the old combine kernel's per-thread
// arithmetic exactly (thread d sums the splits in order), so the output is unchanged.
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
constexpr int MAX_HEADS = 256;
constexpr int TICKET_STRIDE = 32;   // words per head: one ticket per 128-byte line

// ---- partials across XCDs --------------------------------------------------------------
// sc0 sc1 buffer ops bypass the per-XCD L2, so a partial a split block stored is read back
// by the head's combining block even when the two run on different XCDs. Same encoding and
// the same reason as decode_layer.cu.
#ifdef __HIP_PLATFORM_AMD__
constexpr int COHERENT = 1 | 16;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void *base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void store_f32(float *base, size_t index, float v) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(v), rsrc(base), (int)(index * 4), 0, COHERENT);
}
__device__ __forceinline__ float load_f32(const float *base, size_t index) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc(base), (int)(index * 4), 0, COHERENT));
}
// Every wave waits for its own stores; the barrier below covers all waves of the block.
__device__ __forceinline__ void wait_partials() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// sc1 loads read memory, so there is no stale L2 line to invalidate.
__device__ __forceinline__ void acquire_partials() {}
#else
__device__ __forceinline__ void store_f32(float *base, size_t index, float v) { base[index] = v; }
__device__ __forceinline__ float load_f32(const float *base, size_t index) { return base[index]; }
__device__ __forceinline__ void wait_partials() { __threadfence(); }
__device__ __forceinline__ void acquire_partials() { __threadfence(); }
#endif

// One ticket per head, zero at module load; the combining block resets it, so nothing is
// initialized between launches and a graph replay sees the same counts every time. The
// tickets sit 128 bytes apart: heads that shared a cache line serialized their atomics
// (decode_layer.cu's counters were ~20 us/layer slower on one line). Decode is one stream
// at a time, so a head's ticket is never in use by two launches at once.
__device__ unsigned g_tickets[MAX_HEADS * TICKET_STRIDE];

__device__ __forceinline__ unsigned *head_ticket(int head) { return &g_tickets[head * TICKET_STRIDE]; }

__device__ __forceinline__ unsigned ticket_add(unsigned *p) {
#ifdef __HIP_PLATFORM_AMD__
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, 1u);
#endif
}
__device__ __forceinline__ void ticket_reset(unsigned *p) {
#ifdef __HIP_PLATFORM_AMD__
    __hip_atomic_store(p, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    atomicExch(p, 0u);
#endif
}

// The head's last split block combines the splits (one thread per output dimension).
__device__ __forceinline__ void finish_head(half *__restrict__ out, const float *__restrict__ partial,
                                            const float *__restrict__ pmax, const float *__restrict__ psum,
                                            int head, int splits, int *is_last) {
    wait_partials();          // this block's partial stores are in memory
    __syncthreads();
    if (threadIdx.x == 0) is_last[0] = (int)(ticket_add(head_ticket(head)) + 1 == (unsigned)splits);
    __syncthreads();
    if (!is_last[0]) return;
    acquire_partials();
    const int d = threadIdx.x;
    if (d < DIM) {
        const int base = head * splits;
        float M = -INFINITY;
        for (int s = 0; s < splits; ++s) M = fmaxf(M, load_f32(pmax, base + s));
        float num = 0.f, denom = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float w = __expf(load_f32(pmax, base + s) - M);
            denom += w * load_f32(psum, base + s);
            num += w * load_f32(partial, (size_t)(base + s) * DIM + d);
        }
        out[head * DIM + d] = __float2half(num / denom);
    }
    // The ticket is not read again this launch (every split has taken it), so no barrier
    // before the reset; the next launch is ordered after this kernel by the stream.
    if (threadIdx.x == 0) ticket_reset(head_ticket(head));
}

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
attend_split(half *__restrict__ out, float *__restrict__ partial, float *__restrict__ pmax,
             float *__restrict__ psum, const half *__restrict__ query, const half *__restrict__ keys,
             const half *__restrict__ values, const int64_t *__restrict__ cache_position,
             int capacity, int groups, float scale, int splits) {
    extern __shared__ float probs[];          // [capacity]
    __shared__ float q[DIM];
    __shared__ float scratch[WAVES];
    __shared__ float parts[ROW_GROUPS][DIM];
    __shared__ int is_last;

    const int tid = threadIdx.x;
    const int head = blockIdx.x / splits, split = blockIdx.x % splits;
    const int slot = head * splits + split;
    const int kv = head / groups;
    const int n = min((int)cache_position[0] + 1, capacity);
    const int chunk = (n + splits - 1) / splits;
    const int lo = split * chunk, hi = min(lo + chunk, n);

    if (lo >= hi) {   // this split has no positions: an empty partial still joins the ticket
        if (tid == 0) { store_f32(pmax, slot, -INFINITY); store_f32(psum, slot, 0.f); }
        for (int d = tid; d < DIM; d += THREADS) store_f32(partial, (size_t)slot * DIM + d, 0.f);
        finish_head(out, partial, pmax, psum, head, splits, &is_last);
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
        store_f32(partial, (size_t)slot * DIM + tid, s);   // unnormalized, combined below
    }
    if (tid == 0) { store_f32(pmax, slot, m); store_f32(psum, slot, total); }
    finish_head(out, partial, pmax, psum, head, splits, &is_last);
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
    TORCH_CHECK(heads <= MAX_HEADS, "query heads above ", MAX_HEADS);
    TORCH_CHECK(capacity <= 8192, "cache capacity above 8192 positions");
    const c10::cuda::CUDAGuard guard(query.device());
    const auto opts = query.options();
    auto out = torch::empty({1, 1, heads * DIM}, opts);
    auto partial = torch::empty({heads * splits * DIM}, opts.dtype(torch::kFloat));
    auto pmax = torch::empty({heads * splits}, opts.dtype(torch::kFloat));
    auto psum = torch::empty({heads * splits}, opts.dtype(torch::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();
    attend_split<<<heads * (int)splits, THREADS, capacity * sizeof(float), stream>>>(
        reinterpret_cast<half *>(out.data_ptr<at::Half>()), partial.data_ptr<float>(),
        pmax.data_ptr<float>(), psum.data_ptr<float>(),
        reinterpret_cast<const half *>(query.data_ptr<at::Half>()),
        reinterpret_cast<const half *>(keys.data_ptr<at::Half>()),
        reinterpret_cast<const half *>(values.data_ptr<at::Half>()),
        cache_position.data_ptr<int64_t>(), capacity, heads / kv_heads,
        1.f / sqrtf((float)DIM), (int)splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention_split", &decode_attention_split,
          "single-token GQA attention split over position chunks (flash-decoding)");
}