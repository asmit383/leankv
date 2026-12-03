// sparse_int4_rowskip.cu — batch-1 int4 GEMV that skips the weight bytes of pruned inputs.
//
// The tiled wave64 kernel packs 8-16 input rows into each 16-byte load, so a pruned
// activation only removes an FMA: the bytes are still read. Measured on Mistral-7B,
// whole 16-row groups are almost never all pruned (0.1% for gate/up and down at a 50%
// target), so that layout cannot skip traffic.
//
// Here the weights keep the plain [K, N/2] row-major layout: input row k is one
// contiguous run of N/2 bytes. A workgroup owns TILE outputs and SPLIT input rows:
//   1. compact: every thread tests one activation, an ordered ballot prefix-sum
//      writes the surviving row indices (and their values) to shared memory;
//   2. stream: each wave walks its share of the active rows only, every lane loading
//      8 bytes (16 int4 outputs) of that row, so a pruned row costs zero bytes and
//      every issued load is a full, coalesced TILE/2-byte segment;
//   3. reduce: waves sum in shared memory, the workgroup adds its partial to an fp32
//      output with one atomic per output, and a tiny epilogue converts to fp16
//      (plus SiLU(gate)*up for interleaved gate/up weights).
// Group-wise scales (128 rows) are applied once per group, not per weight.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
__device__ __forceinline__ unsigned long long ballot(bool p) { return __ballot(p); }
__device__ __forceinline__ int popc(unsigned long long m) { return __popcll(m); }
__device__ __forceinline__ void add_out(float *p, float v) { unsafeAtomicAdd(p, v); }
#else
constexpr int WAVE = 32;
__device__ __forceinline__ unsigned long long ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
__device__ __forceinline__ int popc(unsigned long long m) { return __popcll(m); }
__device__ __forceinline__ void add_out(float *p, float v) { atomicAdd(p, v); }
#endif

constexpr int THREADS = 256;
constexpr int WAVES = THREADS / WAVE;
constexpr int PER_LANE = 16;              // int4 outputs per lane = one 8-byte load
constexpr int TILE = WAVE * PER_LANE;     // outputs per workgroup (1024 on AMD)
constexpr int G = 128;                    // scale group along K
constexpr int UNROLL = 4;                 // row loads in flight per wave

template <int SPLIT>
__global__ void __launch_bounds__(THREADS)
rowskip(float *__restrict__ y, const half *__restrict__ x, const uint8_t *__restrict__ Wq,
        const half *__restrict__ scales, float threshold, int N) {
    static_assert(SPLIT <= THREADS && SPLIT % G == 0, "one activation per thread");
    __shared__ int rows[SPLIT];
    __shared__ float vals[SPLIT];
    __shared__ int wave_total[WAVES];
    __shared__ float red[WAVES][TILE];

    const int tid = threadIdx.x, lane = tid % WAVE, wave = tid / WAVE;
    const int k0 = blockIdx.y * SPLIT;

    // 1. compact the active rows of this split, in ascending order
    float a = 0.f;
    bool keep = false;
    if (tid < SPLIT) { a = __half2float(x[k0 + tid]); keep = fabsf(a) > threshold; }
    const unsigned long long m = ballot(keep);
    const int before = popc(m & ((1ull << lane) - 1ull));
    if (lane == 0) wave_total[wave] = popc(m);
    __syncthreads();
    int offset = 0, count = 0;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) { offset += w < wave ? wave_total[w] : 0; count += wave_total[w]; }
    if (keep) { rows[offset + before] = tid; vals[offset + before] = a; }
    __syncthreads();
    if (count == 0) return;   // nothing active: no bytes, no atomics

    // 2. stream only the active rows
    const int n = blockIdx.x * TILE + lane * PER_LANE;
    const size_t stride = (size_t)N / 2;
    const uint8_t *base = Wq + (size_t)k0 * stride + n / 2;
    float acc[PER_LANE], part[PER_LANE], sc[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) { acc[j] = 0.f; part[j] = 0.f; }
    int group = -1;
    auto flush = [&](int g) {
        if (group >= 0) {
#pragma unroll
            for (int j = 0; j < PER_LANE; ++j) { acc[j] += part[j] * sc[j]; part[j] = 0.f; }
        }
        const float4 *s = reinterpret_cast<const float4 *>(scales + (size_t)(k0 / G + g) * N + n);
        const float4 s0 = s[0], s1 = s[1];
        const half *h0 = reinterpret_cast<const half *>(&s0), *h1 = reinterpret_cast<const half *>(&s1);
#pragma unroll
        for (int j = 0; j < 8; ++j) { sc[j] = __half2float(h0[j]); sc[j + 8] = __half2float(h1[j]); }
        group = g;
    };
    auto fma_row = [&](int r, float v, uint2 w) {
        const int g = r / G;
        if (g != group) flush(g);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            part[j]     += v * (float)((int)((w.x >> (4 * j)) & 15u) - 8);
            part[j + 8] += v * (float)((int)((w.y >> (4 * j)) & 15u) - 8);
        }
    };

    int e = wave;
    for (; e + (UNROLL - 1) * WAVES < count; e += UNROLL * WAVES) {
        int r[UNROLL]; float v[UNROLL]; uint2 w[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            r[u] = rows[e + u * WAVES]; v[u] = vals[e + u * WAVES];
            w[u] = *reinterpret_cast<const uint2 *>(base + (size_t)r[u] * stride);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) fma_row(r[u], v[u], w[u]);
    }
    for (; e < count; e += WAVES) {
        const int r = rows[e];
        fma_row(r, vals[e], *reinterpret_cast<const uint2 *>(base + (size_t)r * stride));
    }
    if (group >= 0) {
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) acc[j] += part[j] * sc[j];
    }

    // 3. reduce the waves, then one atomic per output for this split
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) red[wave][lane * PER_LANE + j] = acc[j];
    __syncthreads();
    for (int o = tid; o < TILE; o += THREADS) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) s += red[w][o];
        add_out(&y[blockIdx.x * TILE + o], s);
    }
}

// fp32 partial sums -> fp16, optionally SiLU(gate) * up over interleaved [g0, u0, g1, u1, ...]
__global__ void finish(half *__restrict__ out, const float *__restrict__ y, int n_out, bool gate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    if (gate) {
        const float g = __half2float(__float2half(y[2 * i]));
        const half act = __float2half(g / (1.f + expf(-g)));
        out[i] = __hmul(act, __float2half(y[2 * i + 1]));
    } else {
        out[i] = __float2half(y[i]);
    }
}

torch::Tensor sparse_int4_gemv(torch::Tensor x, torch::Tensor Wq, torch::Tensor scales,
                               double threshold, int64_t split, bool gate) {
    const int K = Wq.size(0), N = Wq.size(1) * 2;
    TORCH_CHECK(x.numel() == K && Wq.scalar_type() == torch::kUInt8 && Wq.is_contiguous(),
                "expected x[K] and row-major packed uint8 weights [K, N/2]");
    TORCH_CHECK(N % TILE == 0 && K % split == 0 && (split == 128 || split == 256),
                "N must be a multiple of the tile, K of the split (128 or 256)");
    TORCH_CHECK(scales.size(0) == K / G && scales.size(1) == N && scales.is_contiguous(),
                "expected group scales [K/128, N]");
    auto xc = x.reshape({K}).contiguous();
    auto y = torch::zeros({N}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(N / TILE, K / split);
    auto xp = reinterpret_cast<const half *>(xc.data_ptr<at::Half>());
    auto sp = reinterpret_cast<const half *>(scales.data_ptr<at::Half>());
    if (split == 128)
        rowskip<128><<<grid, THREADS, 0, stream>>>(y.data_ptr<float>(), xp, Wq.data_ptr<uint8_t>(), sp, (float)threshold, N);
    else
        rowskip<256><<<grid, THREADS, 0, stream>>>(y.data_ptr<float>(), xp, Wq.data_ptr<uint8_t>(), sp, (float)threshold, N);
    const int n_out = gate ? N / 2 : N;
    auto out = torch::empty({1, 1, n_out}, x.options().dtype(torch::kHalf));
    finish<<<(n_out + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<half *>(out.data_ptr<at::Half>()), y.data_ptr<float>(), n_out, gate);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sparse_int4_gemv", &sparse_int4_gemv, "row-skipping sparse int4 GEMV (B=1)",
          pybind11::arg("x"), pybind11::arg("weights"), pybind11::arg("scales"),
          pybind11::arg("threshold"), pybind11::arg("split") = 256, pybind11::arg("gate") = false);
}
