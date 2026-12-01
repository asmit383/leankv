// MI350X split-K decode using one wave per output tile and a wave reduction.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#ifndef BLOCK_K
#define BLOCK_K 128
#endif
static_assert(BLOCK_K > 0 && BLOCK_K <= 128 && 128 % BLOCK_K == 0,
              "Each split must lie inside one 128-weight quantization group");

namespace {
constexpr int lanes = 64;
constexpr int outputs = 4;

__global__ void partial(float* partials, const half* x, const uint16_t* weights,
                        const half* scales, float threshold, int n) {
    const int split = blockIdx.y;
    const int col = (blockIdx.x * lanes + threadIdx.x) * outputs;
    if (col >= n) return;
    const int begin = split * BLOCK_K;
    float scale[outputs], acc[outputs] = {};
    #pragma unroll
    for (int j = 0; j < outputs; ++j)
        scale[j] = __half2float(scales[(size_t)(begin / 128) * n + col + j]);
    #pragma unroll 8
    for (int k = begin; k < begin + BLOCK_K; ++k) {
        const float a = __half2float(x[k]);
        if (fabsf(a) <= threshold) continue;
        const uint16_t packed = weights[((size_t)k * n + col) / outputs];
        #pragma unroll
        for (int j = 0; j < outputs; ++j) {
            const int q = ((packed >> (4 * j)) & 15) - 8;
            acc[j] += a * (q * scale[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < outputs; ++j)
        partials[(size_t)split * n + col + j] = acc[j];
}

// Eight columns and eight split lanes per wave. Each wave owns its output.
__global__ void reduce(half* y, const float* partials, int n, int splits) {
    const int col = blockIdx.x * 8 + threadIdx.x % 8;
    const int row = threadIdx.x / 8;
    float sum = 0.f;
    if (col < n)
        for (int i = row; i < splits; i += 8)
            sum += partials[(size_t)i * n + col];
    #pragma unroll
    for (int offset = 32; offset >= 8; offset /= 2)
        sum += __shfl_down(sum, offset, lanes);
    if (row == 0 && col < n) y[col] = __float2half(sum);
}
}

torch::Tensor sparse_int4_gemv(torch::Tensor x, torch::Tensor Wq, torch::Tensor scales,
                               double threshold) {
    TORCH_CHECK(x.is_cuda() && Wq.device() == x.device() && scales.device() == x.device(),
                "expected tensors on the same GPU");
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(Wq.dim() == 2 && Wq.is_contiguous() && scales.is_contiguous(),
                "expected contiguous packed weights and scales");
    const int k = Wq.size(0), n = Wq.size(1) * 2;
    TORCH_CHECK(k > 0 && n > 0 && k % 128 == 0 && n % outputs == 0 && x.numel() == k,
                "expected one input vector, K divisible by 128 and N divisible by 4");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == k / 128 && scales.size(1) == n,
                "invalid group scales");
    const int splits = k / BLOCK_K;
    auto input = x.contiguous();
    auto partials = torch::empty({splits, n}, x.options().dtype(torch::kFloat32));
    auto y = torch::empty({1, 1, n}, x.options().dtype(torch::kHalf));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((n + lanes * outputs - 1) / (lanes * outputs), splits);
    partial<<<grid, lanes, 0, stream>>>(partials.data_ptr<float>(),
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        reinterpret_cast<const uint16_t*>(Wq.data_ptr<uint8_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()), threshold, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce<<<(n + 7) / 8, lanes, 0, stream>>>(reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        partials.data_ptr<float>(), n, splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sparse_int4_gemv", &sparse_int4_gemv, "wave64 sparse int4 GEMV");
}
