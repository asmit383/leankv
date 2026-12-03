// sparse_int4_rowskip.cu — batch-1 int4 GEMV that skips the weight bytes of pruned inputs.
//
// The tiled wave64 kernel packs 8-16 input rows into each 16-byte load, so a pruned
// activation only removes an FMA: the bytes are still read. On Mistral-7B, whole
// 16-row groups are almost never all pruned (0.1% for gate/up and down at a 50%
// target), so that layout cannot skip traffic.
//
// Here weights stay in the plain row-major [K, N/2] layout, so input row k of an
// output tile is one contiguous TILE_BYTES segment. A workgroup owns one output tile
// and one split of K:
//   1. compact: an ordered ballot prefix-sum lists the split's active rows (and their
//      activations) in shared memory;
//   2. stream: 16-byte loads, TILE_BYTES/16 lanes per row, several rows in flight per
//      wave; a pruned row costs no bytes;
//   3. reduce: lanes that share outputs reduce with xor shuffles, waves through shared
//      memory, and the split's partial goes to a persistent fp32 scratch row;
//   4. finish: the last split to arrive for a tile (atomic ticket) sums the partials
//      in split order, converts to fp16 (plus residual, or SiLU(gate)*up) and resets
//      its ticket, so one launch does the whole projection and the result is
//      deterministic and CUDA-graph safe.
// Unpacking: two masks give the low and high nibbles of four bytes each, every byte
// converts to float in one instruction, and the -8 offset is folded in per scale
// group (sum a*(q-8) = sum a*q - 8*sum a), so there is no per-weight subtract.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
__device__ __forceinline__ unsigned long long wave_ballot(bool p) { return __ballot(p); }
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor(v, m, WAVE); }
__device__ __forceinline__ float load_coherent(const float *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
constexpr int WAVE = 32;
__device__ __forceinline__ unsigned long long wave_ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ __forceinline__ float load_coherent(const float *p) { return *(volatile const float *)p; }
#endif

namespace {

constexpr int THREADS = 256;
constexpr int WAVES = THREADS / WAVE;
constexpr int OUT = 32;                 // outputs per lane = one 16-byte load
constexpr int G = 128;                  // scale group along K
constexpr int UNROLL = 4;               // row loads in flight per lane
constexpr int MAX_ROWS = 4096;          // rows per split held in shared memory

enum Epilogue { PLAIN = 0, RESIDUAL = 1, GATE = 2 };

template <int TILE_BYTES, int MODE>
__global__ void __launch_bounds__(THREADS)
rowskip(half *__restrict__ y, const half *__restrict__ x, const uint8_t *__restrict__ Wq,
        const half *__restrict__ scales, float threshold, int N, int rows_per_split,
        float *__restrict__ partials, unsigned *__restrict__ tickets, const half *__restrict__ residual) {
    constexpr int LANES_PER_ROW = TILE_BYTES / 16;
    constexpr int ROWS_PER_WAVE = WAVE / LANES_PER_ROW;
    constexpr int STEP = WAVES * ROWS_PER_WAVE;          // rows per workgroup step
    constexpr int TILE_N = TILE_BYTES * 2;               // outputs per tile

    extern __shared__ unsigned char smem[];
    float *red = reinterpret_cast<float *>(smem);                      // [WAVES][TILE_N]
    float *vals = red + WAVES * TILE_N;                                 // [rows_per_split]
    unsigned short *rows = reinterpret_cast<unsigned short *>(vals + rows_per_split);
    __shared__ int wave_total[WAVES];
    __shared__ bool last;

    const int tid = threadIdx.x, lane = tid % WAVE, wave = tid / WAVE;
    const int tile = blockIdx.x, split = blockIdx.y;
    const int k0 = split * rows_per_split;

    // 1. compact the active rows of this split, in ascending order
    int count = 0;
    for (int r0 = 0; r0 < rows_per_split; r0 += THREADS) {
        const int r = r0 + tid;
        float a = 0.f;
        bool keep = false;
        if (r < rows_per_split) { a = __half2float(x[k0 + r]); keep = fabsf(a) > threshold; }
        const unsigned long long m = wave_ballot(keep);
        const int before = __popcll(m & ((1ull << lane) - 1ull));
        if (lane == 0) wave_total[wave] = __popcll(m);
        __syncthreads();
        int offset = count;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) { offset += w < wave ? wave_total[w] : 0; count += wave_total[w]; }
        if (keep) { rows[offset + before] = (unsigned short)r; vals[offset + before] = a; }
        __syncthreads();
    }

    // 2. stream only the active rows
    const int sub = lane % LANES_PER_ROW;
    const int slot = wave * ROWS_PER_WAVE + lane / LANES_PER_ROW;
    const int n0 = tile * TILE_N + sub * OUT;
    const size_t stride = (size_t)N / 2;
    const uint8_t *base = Wq + (size_t)k0 * stride + (size_t)tile * TILE_BYTES + sub * 16;

    float acc[OUT], part[OUT];
#pragma unroll
    for (int j = 0; j < OUT; ++j) { acc[j] = 0.f; part[j] = 0.f; }
    float asum = 0.f;
    int group = -1;

    auto flush = [&]() {
        const uint4 *s = reinterpret_cast<const uint4 *>(scales + (size_t)group * N + n0);
#pragma unroll
        for (int c = 0; c < OUT / 8; ++c) {
            const uint4 raw = s[c];
            const half *h = reinterpret_cast<const half *>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[8 * c + j] += __half2float(h[j]) * (part[8 * c + j] - 8.f * asum);
                part[8 * c + j] = 0.f;
            }
        }
        asum = 0.f;
    };
    auto fma_row = [&](int r, float a, uint4 w) {
        const int g = (k0 + r) / G;
        if (g != group) { if (group >= 0) flush(); group = g; }
        asum += a;
        const unsigned words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned lo = words[i] & 0x0F0F0F0Fu, hi = (words[i] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                part[8 * i + 2 * b]     += a * (float)((lo >> (8 * b)) & 0xFFu);
                part[8 * i + 2 * b + 1] += a * (float)((hi >> (8 * b)) & 0xFFu);
            }
        }
    };

    int e = slot;
    for (; e + (UNROLL - 1) * STEP < count; e += UNROLL * STEP) {
        int r[UNROLL]; float a[UNROLL]; uint4 w[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            r[u] = rows[e + u * STEP]; a[u] = vals[e + u * STEP];
            w[u] = *reinterpret_cast<const uint4 *>(base + (size_t)r[u] * stride);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) fma_row(r[u], a[u], w[u]);
    }
    for (; e < count; e += STEP)
        fma_row(rows[e], vals[e], *reinterpret_cast<const uint4 *>(base + (size_t)rows[e] * stride));
    if (group >= 0) flush();

    // 3. reduce lanes that share outputs, then waves, into this split's partial row
#pragma unroll
    for (int j = 0; j < OUT; ++j)
        for (int m = LANES_PER_ROW; m < WAVE; m *= 2) acc[j] += wave_xor(acc[j], m);
    if (lane < LANES_PER_ROW) {
#pragma unroll
        for (int j = 0; j < OUT; ++j) red[wave * TILE_N + sub * OUT + j] = acc[j];
    }
    __syncthreads();
    if (tid < TILE_N) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) s += red[w * TILE_N + tid];
        partials[(size_t)split * N + tile * TILE_N + tid] = s;
        __threadfence();
    }
    __syncthreads();

    // 4. the last split of this tile sums the partials in split order and finishes
    if (tid == 0) last = atomicAdd(&tickets[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    auto total = [&](int n) {
        float s = 0.f;
        for (int sp = 0; sp < (int)gridDim.y; ++sp) s += load_coherent(&partials[(size_t)sp * N + n]);
        return s;
    };
    if constexpr (MODE == GATE) {
        // interleaved [g0, u0, g1, u1, ...]: output i = SiLU(g_i) * u_i
        if (tid < TILE_N / 2) {
            const int n = tile * TILE_N + 2 * tid;
            const float g = __half2float(__float2half(total(n)));
            const half act = __float2half(g / (1.f + expf(-g)));
            y[n / 2] = __hmul(act, __float2half(total(n + 1)));
        }
    } else if (tid < TILE_N) {
        const int n = tile * TILE_N + tid;
        half out = __float2half(total(n));
        if constexpr (MODE == RESIDUAL) out = __hadd(out, residual[n]);
        y[n] = out;
    }
    if (tid == 0) tickets[tile] = 0;
}

// One scratch area per device, allocated on first use (before graph capture) and
// never freed: fp32 split partials plus one ticket per output tile.
constexpr size_t SCRATCH_FLOATS = 1 << 20;
constexpr size_t MAX_TILES = 1 << 12;
struct Scratch { float *partials = nullptr; unsigned *tickets = nullptr; int cus = 0; };

Scratch &scratch(int device, cudaStream_t stream) {
    static Scratch per_device[64];
    Scratch &s = per_device[device];
    if (!s.partials) {
        C10_CUDA_CHECK(cudaMalloc(&s.partials, SCRATCH_FLOATS * sizeof(float)));
        C10_CUDA_CHECK(cudaMalloc(&s.tickets, MAX_TILES * sizeof(unsigned)));
        C10_CUDA_CHECK(cudaMemsetAsync(s.tickets, 0, MAX_TILES * sizeof(unsigned), stream));
        s.cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    }
    return s;
}

template <int TILE_BYTES>
void launch(int mode, dim3 grid, size_t shared, cudaStream_t stream, half *y, const half *x,
            const uint8_t *w, const half *sc, float t, int N, int rows, Scratch &s, const half *res) {
    if (mode == GATE)
        rowskip<TILE_BYTES, GATE><<<grid, THREADS, shared, stream>>>(y, x, w, sc, t, N, rows, s.partials, s.tickets, res);
    else if (mode == RESIDUAL)
        rowskip<TILE_BYTES, RESIDUAL><<<grid, THREADS, shared, stream>>>(y, x, w, sc, t, N, rows, s.partials, s.tickets, res);
    else
        rowskip<TILE_BYTES, PLAIN><<<grid, THREADS, shared, stream>>>(y, x, w, sc, t, N, rows, s.partials, s.tickets, res);
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor weights, torch::Tensor scales, double threshold,
                   std::optional<torch::Tensor> residual, bool gate, int64_t split_rows, int64_t tile_bytes) {
    TORCH_CHECK(x.is_cuda() && x.device() == weights.device() && x.device() == scales.device(),
                "expected input, weights and scales on the same GPU");
    TORCH_CHECK(weights.dim() == 2 && weights.scalar_type() == torch::kUInt8 && weights.is_contiguous(),
                "expected row-major packed uint8 weights [K, N/2]");
    TORCH_CHECK(tile_bytes == 64 || tile_bytes == 128, "tile_bytes must be 64 or 128");
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    Scratch &s = scratch(x.get_device(), stream);

    const int K = weights.size(0), N = weights.size(1) * 2, tile_n = 2 * tile_bytes;
    TORCH_CHECK(x.numel() == K && x.scalar_type() == torch::kHalf, "expected fp16 x with K elements");
    TORCH_CHECK(K % G == 0 && N % tile_n == 0, "K must be a multiple of 128, N of the tile");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == K / G && scales.size(1) == N && scales.is_contiguous(),
                "expected group scales [K/128, N]");
    const int tiles = N / tile_n;
    int splits;
    if (split_rows > 0) {
        TORCH_CHECK(K % split_rows == 0, "split_rows must divide K");
        splits = K / split_rows;
    } else {   // enough workgroups for two per compute unit, splits of at least 256 rows
        splits = 1;
        while (tiles * splits < 2 * s.cus && K % (2 * splits) == 0 && K / (2 * splits) >= 256) splits *= 2;
    }
    const int rows = K / splits;
    TORCH_CHECK(rows <= MAX_ROWS && (size_t)splits * N <= SCRATCH_FLOATS && (size_t)tiles <= MAX_TILES,
                "projection too large for the row-skip scratch");
    TORCH_CHECK(!(gate && residual.has_value()), "gate and residual are exclusive");
    if (residual) TORCH_CHECK(residual->numel() == N && residual->is_contiguous() &&
                              residual->scalar_type() == torch::kHalf && residual->device() == x.device(),
                              "invalid residual");

    auto xc = x.reshape({K}).contiguous();
    auto y = torch::empty({1, 1, gate ? N / 2 : N}, x.options().dtype(torch::kHalf));
    const size_t shared = (size_t)WAVES * tile_n * sizeof(float) + (size_t)rows * (sizeof(float) + sizeof(unsigned short));
    const int mode = gate ? GATE : residual ? RESIDUAL : PLAIN;
    auto yp = reinterpret_cast<half *>(y.data_ptr<at::Half>());
    auto xp = reinterpret_cast<const half *>(xc.data_ptr<at::Half>());
    auto sp = reinterpret_cast<const half *>(scales.data_ptr<at::Half>());
    auto rp = residual ? reinterpret_cast<const half *>(residual->data_ptr<at::Half>()) : nullptr;
    const dim3 grid(tiles, splits);
    if (tile_bytes == 64)
        launch<64>(mode, grid, shared, stream, yp, xp, weights.data_ptr<uint8_t>(), sp, (float)threshold, N, rows, s, rp);
    else
        launch<128>(mode, grid, shared, stream, yp, xp, weights.data_ptr<uint8_t>(), sp, (float)threshold, N, rows, s, rp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Drop-in for the fused Mistral MLP (mistral_decode.install_mlp): same call shape
    // as the tiled extension, weights stay in the [K, N/2] layout quantize produces.
    m.attr("fused_mistral_mlp") = true;
    m.def("sparse_int4_gemv", &gemv, "row-skipping sparse int4 GEMV (B=1)",
          pybind11::arg("x"), pybind11::arg("weights"), pybind11::arg("scales"),
          pybind11::arg("threshold"), pybind11::arg("residual") = std::nullopt,
          pybind11::arg("gate") = false, pybind11::arg("split_rows") = 0, pybind11::arg("tile_bytes") = 64);
}
