// decode_head.cu — greedy token selection for the batch-1 decode graph in one launch.
//
// Replaces logits.float(), torch.argmax, token.copy_ and pos.add_ (four kernels, about
// 30 us on MI350X) with one workgroup that scans the fp16 logits with 16-byte loads,
// keeps the largest value and its first index (torch.argmax's tie rule), writes the
// token and advances the cache position.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int THREADS = 1024;
#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
template <typename T> __device__ __forceinline__ T wave_xor(T v, int m) { return __shfl_xor(v, m, WAVE); }
#else
constexpr int WAVE = 32;
template <typename T> __device__ __forceinline__ T wave_xor(T v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
#endif

// (value, index) order: larger value wins, equal values keep the smaller index; NaN wins
// like torch.argmax.
__device__ __forceinline__ bool better(float v, int i, float best, int at) {
    if (isnan(v)) return !isnan(best) || i < at;
    if (isnan(best)) return false;
    return v > best || (v == best && i < at);
}

__global__ void __launch_bounds__(THREADS)
argmax_advance(const half *__restrict__ logits, int vocab, int64_t *__restrict__ token, int64_t *__restrict__ pos) {
    __shared__ float values[THREADS / WAVE];
    __shared__ int indices[THREADS / WAVE];
    float best = -INFINITY;
    int at = 0x7fffffff;
    for (int base = threadIdx.x * 8; base < vocab; base += THREADS * 8) {
        if (base + 8 <= vocab) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(logits + base);
            const half *h = reinterpret_cast<const half *>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __half2float(h[j]);
                if (better(v, base + j, best, at)) { best = v; at = base + j; }
            }
        } else {
            for (int j = base; j < vocab; ++j) {
                const float v = __half2float(logits[j]);
                if (better(v, j, best, at)) { best = v; at = j; }
            }
        }
    }
    for (int m = WAVE / 2; m > 0; m /= 2) {
        const float v = wave_xor(best, m);
        const int i = wave_xor(at, m);
        if (better(v, i, best, at)) { best = v; at = i; }
    }
    if (threadIdx.x % WAVE == 0) { values[threadIdx.x / WAVE] = best; indices[threadIdx.x / WAVE] = at; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < THREADS / WAVE; ++w)
            if (better(values[w], indices[w], best, at)) { best = values[w]; at = indices[w]; }
        *token = at;
        *pos += 1;
    }
}

}  // namespace

void greedy_advance(torch::Tensor logits, torch::Tensor token, torch::Tensor pos) {
    TORCH_CHECK(logits.is_cuda() && token.device() == logits.device() && pos.device() == logits.device(),
                "expected all tensors on one GPU");
    TORCH_CHECK(logits.scalar_type() == torch::kHalf && logits.is_contiguous() &&
                reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0, "expected contiguous aligned fp16 logits");
    TORCH_CHECK(token.scalar_type() == torch::kLong && token.numel() == 1 &&
                pos.scalar_type() == torch::kLong && pos.numel() == 1, "expected one int64 token and position");
    const c10::cuda::CUDAGuard guard(logits.device());
    argmax_advance<<<1, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half *>(logits.data_ptr<at::Half>()), (int)logits.numel(),
        token.data_ptr<int64_t>(), pos.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("greedy_advance", &greedy_advance,
          "token = argmax(logits) with torch's first-index tie rule; pos += 1");
}
