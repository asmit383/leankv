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

template<int Outputs, bool AddResidual = false, bool Gate = false,
         int FixedSplits = 0, int columns = 4, int threads = 256>
__global__ void project(half* y, const half* x, const uint8_t* weights,
                        const half* scales, float threshold, int n, int runtime_splits, const half* residual) {
    const int splits = FixedSplits ? FixedSplits : runtime_splits;
    constexpr int pack = 32 / Outputs;  // input rows in one 16-byte load
    using Word = typename std::conditional<Outputs == 2, uint8_t, uint16_t>::type;
    struct alignas(16) Chunk { Word words[pack]; };
    const int lane_col = threadIdx.x % columns;
    const int row = threadIdx.x / columns;
    const int col = (blockIdx.x * columns + lane_col) * Outputs;
    extern __shared__ float partials[];

    for (int split = row; split < splits; split += threads / columns) {
        float scale[Outputs], acc[Outputs] = {};
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            scale[j] = __half2float(scales[(size_t)(split * BLOCK_K / 128) * n + col + j]);
        #pragma unroll
        for (int chunk = 0; chunk < BLOCK_K / pack; ++chunk) {
            size_t index = (((size_t)blockIdx.x * (BLOCK_K / pack) + chunk) * splits + split)
                           * columns + lane_col;
            const Chunk w = reinterpret_cast<const Chunk*>(weights)[index];
            #pragma unroll
            for (int i = 0; i < pack; ++i) {
                float a = __half2float(x[split * BLOCK_K + chunk * pack + i]);
                if (fabsf(a) <= threshold) a = 0.f;
                #pragma unroll
                for (int j = 0; j < Outputs; ++j) {
                    int q;
                    if constexpr (FixedSplits)
                        q = static_cast<int32_t>(uint32_t(w.words[i]) << (28 - 4 * j)) >> 28;
                    else
                        q = ((w.words[i] >> (4 * j)) & 15) - 8;
                    acc[j] += a * (q * scale[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            partials[(split * columns + lane_col) * Outputs + j] = acc[j];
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
                if constexpr (Gate) {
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

torch::Tensor pack_weights(torch::Tensor w) {
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == torch::kUInt8,
                "expected packed uint8 weights [K, N/2] on the GPU");
    const int64_t k = w.size(0), n = w.size(1) * 2;
    TORCH_CHECK(k > 0 && k % 128 == 0 && n > 0 && n % 8 == 0,
                "expected K divisible by 128 and N divisible by 8");
    const int outputs = n == 28672 ? 4 : 2;
    const int pack = 32 / outputs;
    const bool specialized = BLOCK_K == 64 && (k == 4096 || (k == 14336 && n == 4096));
    const int columns = specialized && k == 14336 ? 8 : 4;
    // int8 marks two signed nibbles. uint8 denotes the original offset-binary layout.
    if (specialized) w = w.bitwise_xor(0x88).view(at::kChar);
    return w.reshape({k / BLOCK_K, BLOCK_K / pack, pack, n / (columns * outputs),
                      columns, outputs / 2}).permute({3, 1, 0, 4, 2, 5}).contiguous();
}

template<int Outputs, bool AddResidual = false, bool Gate = false>
void launch(int tiles, int splits, int columns, bool specialized, cudaStream_t stream,
            half* dst, const half* src, const uint8_t* weights, const half* scales,
            float threshold, int n, const half* residual) {
    const size_t shared = (size_t)splits * columns * Outputs * sizeof(float);
    if (specialized && splits == 224) {
        project<Outputs, AddResidual, Gate, 224, 8, 512><<<tiles, 512, shared, stream>>>(
            dst, src, weights, scales, threshold, n, splits, residual);
    } else if (specialized) {
        project<Outputs, AddResidual, Gate, 64><<<tiles, 256, shared, stream>>>(
            dst, src, weights, scales, threshold, n, splits, residual);
    } else {
        project<Outputs, AddResidual, Gate><<<tiles, 256, shared, stream>>>(
            dst, src, weights, scales, threshold, n, splits, residual);
    }
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor weights, torch::Tensor scales, double threshold,
                   std::optional<torch::Tensor> residual = std::nullopt, bool gate = false) {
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
    TORCH_CHECK(specialized ? BLOCK_K == 64 && ((splits == 64 && columns == 4) ||
                    (splits == 224 && columns == 8 && outputs == 2)) :
                    weights.scalar_type() == torch::kUInt8 && columns == 4, "invalid packed layout");
    const int n = weights.size(0) * columns * outputs;
    const int k = splits * BLOCK_K;
    TORCH_CHECK(k > 0 && n > 0 && k % 128 == 0 && x.numel() == k && scales.dim() == 2 &&
                scales.is_contiguous() && scales.size(0) == k / 128 && scales.size(1) == n,
                "invalid activation or group scales for packed weights");
    const size_t shared = (size_t)splits * columns * outputs * sizeof(float);
    TORCH_CHECK(shared <= 65536, "projection exceeds 64 KiB of workgroup shared memory");
    auto input = x.contiguous();
    auto y = torch::empty({1, 1, gate ? n/2 : n}, x.options().dtype(torch::kHalf));
    auto dst = reinterpret_cast<half*>(y.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(input.data_ptr<at::Half>());
    auto w = static_cast<const uint8_t*>(weights.const_data_ptr());
    auto sc = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int tiles = weights.size(0);
    if (gate) {
        TORCH_CHECK(outputs == 4 && !residual, "expected interleaved gate/up weights");
        launch<4, false, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    } else if (residual) {
        TORCH_CHECK(outputs == 2 && residual->sizes() == y.sizes() && residual->device() == x.device()
                    && residual->is_contiguous(), "invalid residual for output tile");
        launch<2, true>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n,
            reinterpret_cast<const half*>(residual->data_ptr<at::Half>()));
    } else if (outputs == 2) {
        launch<2>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    } else {
        launch<4>(tiles, splits, columns, specialized, stream, dst, src, w, sc, threshold, n, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("fused_mistral_mlp") = true;
    m.def("pack_weights", &pack_weights, "Tile packed int4 weights once before decode");
    m.def("sparse_int4_gemv", &gemv, pybind11::arg("x"), pybind11::arg("weights"),
          pybind11::arg("scales"), pybind11::arg("threshold"), pybind11::arg("residual") = std::nullopt,
          pybind11::arg("gate") = false);
}
