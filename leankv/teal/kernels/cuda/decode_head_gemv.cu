// decode_head_gemv.cu — batch-1 LM head as a streaming GEMV with the final RMSNorm fused in.
//
// The head is 32768 x 4096: 268 MB fp16 or 134 MB int8, read once per token. The stock
// path runs the final RMSNorm as its own kernel and then a generic fp16 matmul at about
// 4 TB/s. This kernel normalizes the 4096-wide hidden state into shared memory once per
// workgroup (reasoning below), streams the head rows with nontemporal 16-byte loads, and
// reduces each row's dot product with lane shuffles. No extra launch, no logits GEMM.
//
// Layout: one workgroup per 128 vocabulary rows, one wave per row per pass. Each lane
// owns 4096/WAVE values of every row it touches (eight halves per 16-byte load), keeps
// the matching normalized input in registers, and the wave reduces the dot in WAVE-1
// shuffle steps. WAVE is 64 on CDNA and 32 on CUDA.
//
// Norm roundings match the projection kernels (rms_normalize): fp32 sum of squares,
// 1/sqrt(mean + eps) rounded to fp32 once, then fp16(fp16(x * inv) * weight).
//
// int8 variant: W8A16, signed weights with one fp16 scale per 128 contiguous inputs
// (group 128), so a chunk of eight values always lies inside one group.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int K = 4096;        // hidden width
constexpr int THREADS = 512;
constexpr int ROWS = 128;      // vocabulary rows per workgroup

#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor(v, m, WAVE); }
#else
constexpr int WAVE = 32;
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
#endif
constexpr int WAVES = THREADS / WAVE;
constexpr int PER_LANE = K / WAVE;    // halves of every row held by one lane
constexpr int LOADS = PER_LANE / 8;   // 16-byte loads per row per lane
static_assert(THREADS * 8 == K, "each thread normalizes exactly one 16-byte chunk");
static_assert(PER_LANE % 8 == 0, "lane slice is whole 16-byte loads");

__device__ __forceinline__ uint4 load_stream4(const uint4* p) {
#ifdef __HIP_PLATFORM_AMD__
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    const u32x4 raw = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(raw[0], raw[1], raw[2], raw[3]);
#else
    return __ldcs(p);
#endif
}

__device__ __forceinline__ uint2 load_stream2(const uint2* p) {
#ifdef __HIP_PLATFORM_AMD__
    using u32x2 = __attribute__((ext_vector_type(2))) unsigned;
    const u32x2 raw = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(raw[0], raw[1]);
#else
    return __ldcs(p);
#endif
}

// Final RMSNorm of one token into shared memory, with the projection kernels' roundings.
__device__ __forceinline__ void normalize_shared(half* out, const half* x, const half* weight,
                                                 float eps, float* wave_sums) {
    const int tid = threadIdx.x;
    const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
    const half* xv = reinterpret_cast<const half*>(&raw);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __half2float(xv[j]);
        sum += v * v;
    }
#pragma unroll
    for (int m = WAVE / 2; m > 0; m /= 2) sum += wave_xor(sum, m);
    if (tid % WAVE == 0) wave_sums[tid / WAVE] = sum;
    __syncthreads();
    sum = 0.f;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) sum += wave_sums[w];
    const float inv = static_cast<float>(1.0 / sqrt(static_cast<double>(sum * (1.f / K) + eps)));

    const uint4 wraw = reinterpret_cast<const uint4*>(weight)[tid];
    const half* wv = reinterpret_cast<const half*>(&wraw);
    uint4 res;
    half* rv = reinterpret_cast<half*>(&res);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float scaled = __half2float(xv[j]) * inv;
#ifdef __HIP_PLATFORM_AMD__
        asm volatile("" : "+v"(scaled));   // force the fp32 product to round, as rms_normalize
#endif
        rv[j] = __float2half(__half2float(__float2half(scaled)) * __half2float(wv[j]));
    }
    reinterpret_cast<uint4*>(out)[tid] = res;
    __syncthreads();
}

__global__ void __launch_bounds__(THREADS)
head_fp16(half* __restrict__ logits, const half* __restrict__ x, const half* __restrict__ weight,
          const half* __restrict__ norm_weight, float eps, int n) {
    __shared__ __align__(16) half xnorm[K];
    __shared__ float wave_sums[WAVES];
    normalize_shared(xnorm, x, norm_weight, eps, wave_sums);

    const int lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    const int first = blockIdx.x * ROWS, last = min(first + ROWS, n);
    half xn[PER_LANE];
#pragma unroll
    for (int c = 0; c < LOADS; ++c) {
        const uint4 t = reinterpret_cast<const uint4*>(xnorm)[lane + c * WAVE];
        const half* h = reinterpret_cast<const half*>(&t);
#pragma unroll
        for (int j = 0; j < 8; ++j) xn[c * 8 + j] = h[j];
    }

    for (int o = first + wave; o < last; o += WAVES) {
        const half* row = weight + (size_t)o * K;
        float acc = 0.f;
#pragma unroll 4
        for (int c = 0; c < LOADS; ++c) {
            const uint4 raw = load_stream4(reinterpret_cast<const uint4*>(row) + lane + c * WAVE);
            const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                const int base = c * 8 + 2 * j;
                acc += __half2float(xn[base]) * f.x + __half2float(xn[base + 1]) * f.y;
            }
        }
#pragma unroll
        for (int m = WAVE / 2; m > 0; m /= 2) acc += wave_xor(acc, m);
        if (lane == 0) logits[o] = __float2half(acc);
    }
}

__global__ void __launch_bounds__(THREADS)
head_int8(half* __restrict__ logits, const half* __restrict__ x, const int8_t* __restrict__ weight,
          const half* __restrict__ scales, const half* __restrict__ norm_weight, float eps, int n,
          int groups) {
    __shared__ __align__(16) half xnorm[K];
    __shared__ float wave_sums[WAVES];
    normalize_shared(xnorm, x, norm_weight, eps, wave_sums);

    const int lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    const int first = blockIdx.x * ROWS, last = min(first + ROWS, n);
    half xn[PER_LANE];
#pragma unroll
    for (int c = 0; c < LOADS; ++c) {
        const uint4 t = reinterpret_cast<const uint4*>(xnorm)[lane + c * WAVE];
        const half* h = reinterpret_cast<const half*>(&t);
#pragma unroll
        for (int j = 0; j < 8; ++j) xn[c * 8 + j] = h[j];
    }

    for (int o = first + wave; o < last; o += WAVES) {
        const int8_t* row = weight + (size_t)o * K;
        const half* sc = scales + (size_t)o * groups;
        float acc = 0.f;
#pragma unroll 4
        for (int c = 0; c < LOADS; ++c) {
            const int pos = lane * 8 + c * WAVE * 8;
            const uint2 raw = load_stream2(reinterpret_cast<const uint2*>(row + pos));
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            float partial = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) partial += static_cast<float>(q[j]) * __half2float(xn[c * 8 + j]);
            acc += partial * __half2float(sc[pos / (K / groups)]);
        }
#pragma unroll
        for (int m = WAVE / 2; m > 0; m /= 2) acc += wave_xor(acc, m);
        if (lane == 0) logits[o] = __float2half(acc);
    }
}

}  // namespace

torch::Tensor head_logits_fp16(torch::Tensor x, torch::Tensor weight, torch::Tensor norm_weight,
                               double eps) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && norm_weight.device() == x.device(),
                "expected all tensors on one GPU");
    TORCH_CHECK(x.scalar_type() == torch::kHalf && weight.scalar_type() == torch::kHalf &&
                norm_weight.scalar_type() == torch::kHalf, "expected fp16 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && norm_weight.is_contiguous(),
                "expected contiguous tensors");
    TORCH_CHECK(x.numel() == K && norm_weight.numel() == K, "expected a 4096-wide token and norm");
    TORCH_CHECK(weight.dim() == 2 && weight.size(1) == K, "expected head weights [n, 4096]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "expected 16-byte aligned token and weights");
    const int n = weight.size(0);
    const c10::cuda::CUDAGuard guard(x.device());
    auto logits = torch::empty({n}, x.options());
    head_fp16<<<(n + ROWS - 1) / ROWS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(logits.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()), static_cast<float>(eps), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

torch::Tensor head_logits_int8(torch::Tensor x, torch::Tensor weight, torch::Tensor scales,
                               torch::Tensor norm_weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && scales.device() == x.device() &&
                norm_weight.device() == x.device(), "expected all tensors on one GPU");
    TORCH_CHECK(x.scalar_type() == torch::kHalf && weight.scalar_type() == torch::kChar &&
                scales.scalar_type() == torch::kHalf && norm_weight.scalar_type() == torch::kHalf,
                "expected fp16 token, norm and scales, int8 weights");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && scales.is_contiguous() &&
                norm_weight.is_contiguous(), "expected contiguous tensors");
    TORCH_CHECK(x.numel() == K && norm_weight.numel() == K, "expected a 4096-wide token and norm");
    TORCH_CHECK(weight.dim() == 2 && weight.size(1) == K, "expected head weights [n, 4096]");
    const int n = weight.size(0);
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == n, "expected scales [n, groups]");
    const int groups = scales.size(1);
    TORCH_CHECK(groups > 0 && K % groups == 0 && (K / groups) % 8 == 0,
                "expected float32 groups that divide 4096 into whole 8-value chunks");
    const c10::cuda::CUDAGuard guard(x.device());
    auto logits = torch::empty({n}, x.options());
    head_int8<<<(n + ROWS - 1) / ROWS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(logits.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const int8_t*>(weight.data_ptr<int8_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()), static_cast<float>(eps), n,
        groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("head_logits_fp16", &head_logits_fp16, "fp16 lm_head GEMV with fused final RMSNorm");
    m.def("head_logits_int8", &head_logits_int8, "int8 W8A16 lm_head GEMV with fused final RMSNorm");
}
