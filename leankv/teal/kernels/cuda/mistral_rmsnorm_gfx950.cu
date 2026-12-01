// RMSNorm for one contiguous fp16 Mistral-7B token on gfx950.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
template<bool AddResidual>
__global__ void rms_kernel(half* y, const half* x, const half* weight, float eps,
                           const half* addend, half* residual) {
    __shared__ float sums[512];
    const int lane = threadIdx.x;
    float first[4], second[4], sum = 0.f;
    // Match the two four-wide loads per lane in the ROCm PyTorch fp32 mean.
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = 4 * lane + j;
        half lo = x[i], hi = x[2048 + i];
        if (AddResidual) {
            lo = __hadd(lo, addend[i]);
            hi = __hadd(hi, addend[2048 + i]);
            residual[i] = lo;
            residual[2048 + i] = hi;
        }
        first[j] = __half2float(lo);
        second[j] = __half2float(hi);
        sum += (first[j] * first[j] + second[j] * second[j]);
    }
    sums[lane] = sum;
    #pragma unroll
    for (int offset = 256; offset >= 64; offset /= 2) {
        __syncthreads();
        if (lane < offset) sums[lane] += sums[lane + offset];
    }
    __syncthreads();
    if (lane < 64) {
        sum = sums[lane];
        #pragma unroll
        for (int offset = 1; offset < 64; offset *= 2)
            sum += __shfl_down(sum, offset, 64);
        if (lane == 0) {
            // Round rsqrt to fp32 once, as in the installed PyTorch operator.
            const float variance_eps = sum * (1.f / 4096) + eps;
            sums[0] = static_cast<float>(1.0 / sqrt(static_cast<double>(variance_eps)));
        }
    }
    __syncthreads();
    const float inv = sums[0];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane * 4 + j;
        float a = first[j] * inv, b = second[j] * inv;
        // Force the fp32 product to round before narrowing to fp16.
        asm volatile("" : "+v"(a), "+v"(b));
        y[i] = __float2half(__half2float(__float2half(a)) * __half2float(weight[i]));
        y[2048 + i] = __float2half(__half2float(__float2half(b)) * __half2float(weight[2048 + i]));
    }
}
}

torch::Tensor rms(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device() && x.is_contiguous() &&
                weight.is_contiguous() && x.numel() == 4096 && weight.numel() == 4096,
                "expected contiguous input and weight with 4096 elements on one GPU");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    rms_kernel<false><<<1, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weight.data_ptr<at::Half>()), eps, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> add_rms(torch::Tensor x, torch::Tensor addend, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && x.device() == addend.device() && x.device() == weight.device() &&
                x.is_contiguous() && addend.is_contiguous() && weight.is_contiguous() &&
                x.numel() == 4096 && addend.sizes() == x.sizes() && weight.numel() == 4096,
                "expected matching contiguous fp16 Mistral residuals and weight");
    c10::cuda::CUDAGuard guard(x.device());
    auto residual = torch::empty_like(x), y = torch::empty_like(x);
    rms_kernel<true><<<1, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weight.data_ptr<at::Half>()), eps,
        reinterpret_cast<const half*>(addend.data_ptr<at::Half>()), reinterpret_cast<half*>(residual.data_ptr<at::Half>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {residual, y};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_rms", &add_rms);
    m.def("rms", &rms, "4096-wide Mistral RMSNorm");
}
