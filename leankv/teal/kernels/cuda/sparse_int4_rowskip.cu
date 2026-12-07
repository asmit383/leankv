// sparse_int4_rowskip.cu — batch-1 int4 GEMV that skips the weight bytes of pruned inputs.
//
// The tiled wave64 kernel packs 8-16 input rows into each 16-byte load, so a pruned
// activation only removes an FMA: the bytes are still read. On Mistral-7B, whole
// 16-row groups are almost never all pruned (0.1% for gate/up and down at a 50%
// target), so that layout cannot skip traffic.
//
// Layout (pack_weights): tile-major [N/(2*TILE), K, TILE] bytes. Output tile t holds,
// for every input row k, the TILE bytes (2*TILE int4 outputs) of that row, so
//   - a pruned row is one TILE-byte segment the kernel never reads, and
//   - with no pruning a workgroup's rows are adjacent: it streams one contiguous
//     block, the same access shape as the tiled kernel.
// The tensor's shape carries TILE, so weights always match the kernel that reads them.
//
// stream_rows: a workgroup owns one tile and one split of K.
//   1. compact: an ordered ballot prefix-sum lists the split's active rows (and their
//      activations) in shared memory;
//   2. stream: TILE/16 lanes per row, one 16-byte load each, SLOTS rows per step and
//      UNROLL steps in flight; a pruned row costs no bytes;
//   3. reduce: lanes that share outputs reduce with xor shuffles, waves through shared
//      memory, and the split's fp32 partial goes to its own scratch row (plain stores).
// finish: one thread per output sums the split partials in split order, converts to
// fp16 and applies the epilogue (residual, or SiLU(gate)*up for interleaved gate/up).
// With a single split the workgroup applies the epilogue itself and finish is skipped.
// Two launches keep the cross-workgroup reduction fully parallel; the kernel boundary
// makes the partials visible across XCDs. (A last-arriving-workgroup reduction needs
// device-scope fences that write back and invalidate L2 on MI350X, and measured 2-5x
// slower.) The result is deterministic and CUDA-graph safe.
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
#else
constexpr int WAVE = 32;
__device__ __forceinline__ unsigned long long wave_ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
#endif

namespace {

constexpr int THREADS = 256;
constexpr int WAVES = THREADS / WAVE;
constexpr int OUT = 32;                 // outputs per lane = one 16-byte load
constexpr int G = 128;                  // scale group along K
constexpr int UNROLL = 4;               // row loads in flight per lane
constexpr int MAX_ROWS = 4096;          // rows per split held in shared memory

enum Epilogue { PLAIN = 0, RESIDUAL = 1, GATE = 2 };

__device__ __forceinline__ float split_sum(const float *__restrict__ partials, int splits, int N, int n) {
    // all loads of a batch issue before any add: the finish kernel is latency-bound
    float s = 0.f;
    int sp = 0;
    for (; sp + 8 <= splits; sp += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = partials[(size_t)(sp + u) * N + n];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += v[u];   // split order kept: deterministic
    }
    for (; sp < splits; ++sp) s += partials[(size_t)sp * N + n];
    return s;
}

// Output i of the projection from its fp32 sum(s): fp16, plus residual, or
// SiLU(g_i) * u_i over interleaved [g0, u0, g1, u1, ...] for gate/up.
template <int MODE>
__device__ __forceinline__ void emit(half *__restrict__ y, const half *__restrict__ residual, int i,
                                     float sum, float up = 0.f) {
    if constexpr (MODE == GATE) {
        const float g = __half2float(__float2half(sum));
        const half act = __float2half(g / (1.f + expf(-g)));
        y[i] = __hmul(act, __float2half(up));
    } else {
        half out = __float2half(sum);
        if constexpr (MODE == RESIDUAL) out = __hadd(out, residual[i]);
        y[i] = out;
    }
}

// DIRECT (one split): the workgroup holds the full sums and writes the outputs itself.
// Otherwise it writes its split's fp32 partial and the finish kernel combines them.
template <int TILE, int MODE, bool DIRECT>
__global__ void __launch_bounds__(THREADS)
stream_rows(float *__restrict__ partials, const half *__restrict__ x, const uint8_t *__restrict__ Wq,
            const half *__restrict__ scales, float threshold, int K, int N, int rows_per_split,
            half *__restrict__ y, const half *__restrict__ residual) {
    constexpr int LANES_PER_ROW = TILE / 16;
    constexpr int SLOTS = THREADS / LANES_PER_ROW;       // rows per workgroup step
    constexpr int TILE_N = TILE * 2;                     // outputs per tile
    static_assert(LANES_PER_ROW <= WAVE && TILE_N <= THREADS * 4, "tile too wide");

    extern __shared__ unsigned char smem[];
    float *red = reinterpret_cast<float *>(smem);                       // [WAVES][TILE_N]
    float *vals = red + WAVES * TILE_N;                                  // [rows_per_split]
    unsigned short *rows = reinterpret_cast<unsigned short *>(vals + rows_per_split);
    __shared__ int wave_total[WAVES];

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

    // 2. stream only the active rows of this tile's contiguous block
    const int sub = tid % LANES_PER_ROW;
    const int slot = tid / LANES_PER_ROW;
    const int n0 = tile * TILE_N + sub * OUT;
    const uint8_t *base = Wq + ((size_t)tile * K + k0) * TILE + sub * 16;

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
    for (; e + (UNROLL - 1) * SLOTS < count; e += UNROLL * SLOTS) {
        int r[UNROLL]; float a[UNROLL]; uint4 w[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            r[u] = rows[e + u * SLOTS]; a[u] = vals[e + u * SLOTS];
            w[u] = *reinterpret_cast<const uint4 *>(base + (size_t)r[u] * TILE);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) fma_row(r[u], a[u], w[u]);
    }
    for (; e < count; e += SLOTS)
        fma_row(rows[e], vals[e], *reinterpret_cast<const uint4 *>(base + (size_t)rows[e] * TILE));
    if (group >= 0) flush();

    // 3. reduce lanes that share outputs, then waves; every (split, output) is written,
    //    zero when the split had no active rows
#pragma unroll
    for (int j = 0; j < OUT; ++j)
        for (int m = LANES_PER_ROW; m < WAVE; m *= 2) acc[j] += wave_xor(acc[j], m);
    if (lane < LANES_PER_ROW) {
#pragma unroll
        for (int j = 0; j < OUT; ++j) red[wave * TILE_N + sub * OUT + j] = acc[j];
    }
    __syncthreads();
    auto total = [&](int o) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) s += red[w * TILE_N + o];
        return s;
    };
    if constexpr (DIRECT) {
        if constexpr (MODE == GATE) {
            for (int o = tid; o < TILE_N / 2; o += THREADS)
                emit<GATE>(y, residual, tile * TILE_N / 2 + o, total(2 * o), total(2 * o + 1));
        } else {
            for (int o = tid; o < TILE_N; o += THREADS) emit<MODE>(y, residual, tile * TILE_N + o, total(o));
        }
    } else {
        for (int o = tid; o < TILE_N; o += THREADS) partials[(size_t)split * N + tile * TILE_N + o] = total(o);
    }
}

template <int MODE>
__global__ void finish(half *__restrict__ y, const float *__restrict__ partials, int splits, int N,
                       const half *__restrict__ residual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (MODE == GATE) {
        if (i < N / 2) emit<GATE>(y, residual, i, split_sum(partials, splits, N, 2 * i),
                                  split_sum(partials, splits, N, 2 * i + 1));
    } else {
        if (i < N) emit<MODE>(y, residual, i, split_sum(partials, splits, N, i));
    }
}

// fp32 split partials, one scratch area per device, allocated on first use (before
// graph capture) and never freed.
constexpr size_t SCRATCH_FLOATS = 1 << 21;
struct Scratch { float *partials = nullptr; int cus = 0; };

Scratch &scratch(int device) {
    static Scratch per_device[64];
    Scratch &s = per_device[device];
    if (!s.partials) {
        C10_CUDA_CHECK(cudaMalloc(&s.partials, SCRATCH_FLOATS * sizeof(float)));
        s.cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    }
    return s;
}

struct Launch {
    dim3 grid; size_t shared; cudaStream_t stream;
    float *partials; const half *x; const uint8_t *w; const half *scales; float threshold;
    int K, N, rows; half *y; const half *residual;
};

template <int TILE, int MODE>
void stream(const Launch &l) {
    if (l.grid.y == 1) {
        stream_rows<TILE, MODE, true><<<l.grid, THREADS, l.shared, l.stream>>>(
            l.partials, l.x, l.w, l.scales, l.threshold, l.K, l.N, l.rows, l.y, l.residual);
    } else {
        stream_rows<TILE, MODE, false><<<l.grid, THREADS, l.shared, l.stream>>>(
            l.partials, l.x, l.w, l.scales, l.threshold, l.K, l.N, l.rows, l.y, l.residual);
    }
}

template <int MODE>
void stream_tile(int tile, const Launch &l) {
    switch (tile) {
        case 64:  stream<64, MODE>(l); break;
        case 128: stream<128, MODE>(l); break;
        case 256: stream<256, MODE>(l); break;
        default:  stream<512, MODE>(l); break;
    }
}

torch::Tensor pack_weights(torch::Tensor w, int64_t tile_bytes) {
    TORCH_CHECK(w.dim() == 2 && w.scalar_type() == torch::kUInt8, "expected packed uint8 weights [K, N/2]");
    TORCH_CHECK(tile_bytes == 64 || tile_bytes == 128 || tile_bytes == 256 || tile_bytes == 512,
                "tile_bytes must be 64, 128, 256 or 512");
    TORCH_CHECK(w.size(1) % tile_bytes == 0, "N/2 must be a multiple of tile_bytes");
    return w.view({w.size(0), w.size(1) / tile_bytes, tile_bytes}).permute({1, 0, 2}).contiguous();
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor weights, torch::Tensor scales, double threshold,
                   std::optional<torch::Tensor> residual, bool gate, int64_t split_rows) {
    TORCH_CHECK(x.is_cuda() && x.device() == weights.device() && x.device() == scales.device(),
                "expected input, weights and scales on the same GPU");
    TORCH_CHECK(weights.dim() == 3 && weights.scalar_type() == torch::kUInt8 && weights.is_contiguous(),
                "expected tile-major weights [tiles, K, tile_bytes]: use pack_weights");
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream_ = at::cuda::getCurrentCUDAStream();
    Scratch &s = scratch(x.get_device());

    const int tiles = weights.size(0), K = weights.size(1), tile = weights.size(2);
    const int N = tiles * tile * 2;
    TORCH_CHECK(tile == 64 || tile == 128 || tile == 256 || tile == 512, "unsupported tile width");
    TORCH_CHECK(x.numel() == K && x.scalar_type() == torch::kHalf, "expected fp16 x with K elements");
    TORCH_CHECK(K % G == 0, "K must be a multiple of 128");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == K / G && scales.size(1) == N && scales.is_contiguous(),
                "expected group scales [K/128, N]");
    int splits;
    if (split_rows > 0) {
        TORCH_CHECK(K % split_rows == 0, "split_rows must divide K");
        splits = K / split_rows;
    } else {   // about four workgroups per compute unit, splits of at least 128 rows
        splits = 1;
        while (tiles * splits < 4 * s.cus && K % (2 * splits) == 0 && K / (2 * splits) >= 128) splits *= 2;
    }
    const int rows = K / splits;
    TORCH_CHECK(rows <= MAX_ROWS && (size_t)splits * N <= SCRATCH_FLOATS,
                "projection too large for the row-skip scratch");
    TORCH_CHECK(!(gate && residual.has_value()), "gate and residual are exclusive");
    if (residual) TORCH_CHECK(residual->numel() == N && residual->is_contiguous() &&
                              residual->scalar_type() == torch::kHalf && residual->device() == x.device(),
                              "invalid residual");

    auto xc = x.reshape({K}).contiguous();
    const int n_out = gate ? N / 2 : N;
    auto y = torch::empty({1, 1, n_out}, x.options().dtype(torch::kHalf));
    const int mode = gate ? GATE : residual ? RESIDUAL : PLAIN;
    const Launch l{dim3(tiles, splits),
                   (size_t)WAVES * tile * 2 * sizeof(float) + (size_t)rows * (sizeof(float) + sizeof(unsigned short)),
                   stream_, s.partials, reinterpret_cast<const half *>(xc.data_ptr<at::Half>()),
                   weights.data_ptr<uint8_t>(), reinterpret_cast<const half *>(scales.data_ptr<at::Half>()),
                   (float)threshold, K, N, rows, reinterpret_cast<half *>(y.data_ptr<at::Half>()),
                   residual ? reinterpret_cast<const half *>(residual->data_ptr<at::Half>()) : nullptr};
    if (mode == GATE) stream_tile<GATE>(tile, l);
    else if (mode == RESIDUAL) stream_tile<RESIDUAL>(tile, l);
    else stream_tile<PLAIN>(tile, l);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        const int blocks = (n_out + 255) / 256;
        if (mode == GATE) {
            finish<GATE><<<blocks, 256, 0, stream_>>>(l.y, s.partials, splits, N, nullptr);
        } else if (mode == RESIDUAL) {
            finish<RESIDUAL><<<blocks, 256, 0, stream_>>>(l.y, s.partials, splits, N, l.residual);
        } else {
            finish<PLAIN><<<blocks, 256, 0, stream_>>>(l.y, s.partials, splits, N, nullptr);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Drop-in for the fused Mistral MLP (mistral_decode.install_mlp): same call shape
    // as the tiled extension; ext_build.prepare_weights calls pack_weights once.
    m.attr("fused_mistral_mlp") = true;
    m.def("pack_weights", &pack_weights, "Tile-major layout for row skipping, once before decode",
          pybind11::arg("weights"), pybind11::arg("tile_bytes") = 128);
    m.def("sparse_int4_gemv", &gemv, "row-skipping sparse int4 GEMV (B=1)",
          pybind11::arg("x"), pybind11::arg("weights"), pybind11::arg("scales"),
          pybind11::arg("threshold"), pybind11::arg("residual") = std::nullopt,
          pybind11::arg("gate") = false, pybind11::arg("split_rows") = 0);
}
