// decode_head_gemv.cu — batch-1 LM head as a streaming GEMV with the final RMSNorm fused in.
//
// The head is 32768 x 4096: 268 MB fp16 or 134 MB int8, read once per token, and the kernel is
// latency-bound rather than bandwidth-bound. What a streaming kernel can sustain follows
// Little's law from the bytes each CU keeps in flight: at ~4 us of HBM latency and 6 TB/s, 256
// CUs need about 100 KB each (30 MB across the device). Registers are the budget those bytes are
// paid from (256 KB of VGPR file per CU), so this kernel is built around how many 16-byte weight
// loads one CU can have outstanding at a time.
//
// Design: one workgroup of 1024 threads (16 waves) per 128 vocabulary rows, one wave per row, so
// a CU keeps sixteen rows in flight. The normalized token lives in 8 KB of shared memory instead
// of registers, so a lane's VGPRs hold nothing but the eight 16-byte weight loads it issues for
// its row: 16 waves x 8 loads x 16 B x 64 lanes = 128 KB in flight per CU (32 MB across the
// device). A lane owns 64 halves of the row (eight 16-byte loads, 1 KB per load across the wave),
// the wave reduces the dot product in six shuffle steps and lane 0 writes the fp16 logit. Keeping
// the token out of registers is what makes 16 waves fit under the 64-VGPR limit that 1024 threads
// imply: the eight uint4 of weights are 32 VGPRs, so addresses, the accumulator and the loop
// state have ~30 to spare.
//
// Norm roundings match the projection kernels (rms_normalize): fp32 sum of squares, one fp32
// rounding of 1/sqrt(mean + eps), then fp16(fp16(x * inv) * weight).
//
// int8 variant: the normalized token is quantized to int8 once per workgroup, one symmetric scale
// per 16 inputs, and each 32-bit weight word (four int8 of a row) is taken against four int8
// activations with v_dot4_i32_i8 — four MACs per instruction, no scalar int8 multiplies — then
// scaled by weight scale * activation scale. Two rows share a lane's activation words, so a lane
// still has eight 16-byte weight loads outstanding. This is W8A8 (the fp16 head is the exact
// path); the weight scale groups are unchanged, so the same [n, groups] scale tensor is used.
//
// Optional argmax: pass `token` and `pos` and the epilogue also reduces the fp16 logits across the
// grid (one 64-bit atomic max per workgroup, the last workgroup decodes it), writes the token with
// torch.argmax's first-index tie rule and advances the cache position, replacing the second launch
// of decode_head.cu. Without those arguments the kernels are exactly as before.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <optional>

// Grid-wide argmax state, reset by the last workgroup of every launch. One launch at a time.
__device__ unsigned long long g_head_best;
__device__ unsigned g_head_done;

namespace {

#ifdef __HIP_PLATFORM_AMD__
constexpr int WAVE = 64;
constexpr int THREADS = 1024;   // 16 waves: sixteen rows in flight per workgroup
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor(v, m, WAVE); }
#else
constexpr int WAVE = 32;
constexpr int THREADS = 512;    // 16 waves of 32: same sixteen rows, and 128 VGPRs per thread
__device__ __forceinline__ float wave_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
#endif
constexpr int K = 4096;         // hidden width
constexpr int ROWS = 128;       // vocabulary rows per workgroup
constexpr int WAVES = THREADS / WAVE;
constexpr int PER_THREAD = K / THREADS;   // halves each thread normalizes
constexpr int WORDS = PER_THREAD / 2;     // 32-bit words per thread
constexpr int PER_LANE = K / WAVE;        // halves of a row one lane owns
constexpr int LOADS = PER_LANE / 8;       // 16-byte weight loads per row per lane
constexpr int QLOADS = PER_LANE / 16;     // 16-byte weight loads per int8 row per lane
constexpr int AGROUP = 16;                // int8 activation quantization group
constexpr int AGROUP_THREADS = AGROUP / PER_THREAD;
static_assert(WAVES == 16, "sixteen rows in flight per workgroup");
static_assert(THREADS * PER_THREAD == K, "each thread normalizes its own slice of the token");
static_assert(PER_THREAD % 2 == 0 && PER_THREAD % 4 == 0, "whole 32-bit words per thread");
static_assert(PER_LANE % 16 == 0 && LOADS >= 8, "at least eight 16-byte weight loads per row");
static_assert(2 * QLOADS >= 8, "at least eight 16-byte weight loads per row pair");
static_assert(AGROUP % PER_THREAD == 0 && AGROUP_THREADS * 2 <= WAVE, "groups inside one wave");

template <int Words> struct WordVector;
template <> struct WordVector<2> { using type = uint2; };
template <> struct WordVector<4> { using type = uint4; };
using Vec = typename WordVector<WORDS>::type;

__device__ __forceinline__ uint4 load_stream4(const uint4* p) {
#ifdef __HIP_PLATFORM_AMD__
    using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
    const u32x4 raw = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(raw[0], raw[1], raw[2], raw[3]);
#else
    return __ldcs(p);
#endif
}

// Four int8 MACs into an int32 accumulator.
__device__ __forceinline__ int dot4(int a, int b, int c) {
#ifdef __HIP_PLATFORM_AMD__
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int sum = c;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        sum += static_cast<int>(static_cast<int8_t>((a >> (8 * k)) & 0xff)) *
               static_cast<int>(static_cast<int8_t>((b >> (8 * k)) & 0xff));
    return sum;
#endif
}

// Sixteen int8 MACs: one 16-byte weight word against one 16-byte activation word.
__device__ __forceinline__ int dot4x4(uint4 w, uint4 a) {
    int d = dot4(static_cast<int>(w.x), static_cast<int>(a.x), 0);
    d = dot4(static_cast<int>(w.y), static_cast<int>(a.y), d);
    d = dot4(static_cast<int>(w.z), static_cast<int>(a.z), d);
    d = dot4(static_cast<int>(w.w), static_cast<int>(a.w), d);
    return d;
}

// Final RMSNorm of one token, with the projection kernels' roundings. The fp16 path leaves the
// normalized token in shared memory for the row loop; the int8 path quantizes it to int8 with one
// symmetric scale per AGROUP inputs and packs four values per 32-bit word.
template <bool Int8>
__device__ __forceinline__ void normalize_token(half* outh, int8_t* outq, float* ascale,
                                                const half* x, const half* weight, float eps,
                                                float* wave_sums) {
    const int tid = threadIdx.x;
    const Vec raw = reinterpret_cast<const Vec*>(x)[tid];
    const Vec wraw = reinterpret_cast<const Vec*>(weight)[tid];
    const half* xv = reinterpret_cast<const half*>(&raw);
    const half* wv = reinterpret_cast<const half*>(&wraw);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < PER_THREAD; ++j) {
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

    half xn[PER_THREAD];
#pragma unroll
    for (int j = 0; j < PER_THREAD; ++j) {
        float scaled = __half2float(xv[j]) * inv;
#ifdef __HIP_PLATFORM_AMD__
        asm volatile("" : "+v"(scaled));   // force the fp32 product to round, as rms_normalize
#endif
        xn[j] = __float2half(__half2float(__float2half(scaled)) * __half2float(wv[j]));
    }
    if constexpr (!Int8) {
        Vec res;
        half* rv = reinterpret_cast<half*>(&res);
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) rv[j] = xn[j];
        reinterpret_cast<Vec*>(outh)[tid] = res;
    } else {
        float mx = 0.f;
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) mx = fmaxf(mx, fabsf(__half2float(xn[j])));
#pragma unroll
        for (int m = AGROUP_THREADS / 2; m > 0; m /= 2) mx = fmaxf(mx, wave_xor(mx, m));
        const float inva = mx > 0.f ? 127.f / mx : 0.f;
#pragma unroll
        for (int k = 0; k < PER_THREAD / 4; ++k) {
            int word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = min(127, max(-127, __float2int_rn(__half2float(xn[4 * k + j]) * inva)));
                word |= (q & 0xff) << (8 * j);
            }
            reinterpret_cast<int*>(outq)[tid * (PER_THREAD / 4) + k] = word;
        }
        if (tid % AGROUP_THREADS == 0) ascale[tid / AGROUP_THREADS] = mx * (1.f / 127.f);
    }
    __syncthreads();
}

// Argmax keys: the float's bits ordered so that unsigned comparison matches float comparison, then
// the complement of the index so that equal values keep the smaller index (torch.argmax's rule).
// NaN sorts above everything, as in torch.argmax and decode_head.cu.
__device__ __forceinline__ unsigned long long head_key(float v, int index) {
    unsigned bits;
    if (isnan(v)) bits = 0xffffffffu;
    else if (v == 0.f) bits = 0x80000000u;   // -0.0 and +0.0 compare equal: keep them together
    else {
        const unsigned u = __float_as_uint(v);
        bits = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    return (static_cast<unsigned long long>(bits) << 32) | (0xffffffffu - static_cast<unsigned>(index));
}

// Reduce the workgroup's per-wave keys, merge them into the grid-wide max, and let the workgroup
// that finishes last write the token and advance the position.
__device__ __forceinline__ void head_epilogue(unsigned long long best,
                                              unsigned long long* wave_best,
                                              int64_t* token, int64_t* pos) {
    if (threadIdx.x % WAVE == 0) wave_best[threadIdx.x / WAVE] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long k = wave_best[0];
#pragma unroll
        for (int w = 1; w < WAVES; ++w) k = wave_best[w] > k ? wave_best[w] : k;
        atomicMax(&g_head_best, k);
        __threadfence();
        if (atomicAdd(&g_head_done, 1u) == gridDim.x - 1) {
            __threadfence();
            const unsigned long long v = *((volatile unsigned long long*)&g_head_best);
            *token = static_cast<int64_t>(0xffffffffu - static_cast<unsigned>(v & 0xffffffffu));
            *pos += 1;
            *((volatile unsigned long long*)&g_head_best) = 0ull;   // leave it clean for the next launch
            *((volatile unsigned*)&g_head_done) = 0u;
        }
    }
}

template <bool Argmax>
__global__ void __launch_bounds__(THREADS)
head_fp16(half* __restrict__ logits, const half* __restrict__ x, const half* __restrict__ weight,
          const half* __restrict__ norm_weight, float eps, int n, int64_t* __restrict__ token,
          int64_t* __restrict__ pos) {
    __shared__ __align__(16) half xnorm[K];
    __shared__ float wave_sums[WAVES];
    __shared__ unsigned long long wave_best[Argmax ? WAVES : 1];
    normalize_token<false>(xnorm, nullptr, nullptr, x, norm_weight, eps, wave_sums);

    const int lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    const int first = blockIdx.x * ROWS, last = min(first + ROWS, n);
    const uint4* xn4 = reinterpret_cast<const uint4*>(xnorm);
    unsigned long long best = 0;

    for (int o = first + wave; o < last; o += WAVES) {
        const uint4* p = reinterpret_cast<const uint4*>(weight + (size_t)o * K) + lane;
        uint4 w[LOADS];   // every load of the row is issued before the first one is consumed
#pragma unroll
        for (int c = 0; c < LOADS; ++c) w[c] = load_stream4(p + c * WAVE);
        asm volatile("" ::: "memory");   // do not sink the loads into their consumers
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < LOADS; ++c) {
            const uint4 a = xn4[lane + c * WAVE];
            const half2* wh = reinterpret_cast<const half2*>(&w[c]);
            const half2* xh = reinterpret_cast<const half2*>(&a);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(wh[j]);
                const float2 g = __half22float2(xh[j]);
                acc += g.x * f.x + g.y * f.y;
            }
        }
#pragma unroll
        for (int m = WAVE / 2; m > 0; m /= 2) acc += wave_xor(acc, m);
        if (lane == 0) {
            const half v = __float2half(acc);
            logits[o] = v;
            if constexpr (Argmax) {
                const unsigned long long k = head_key(__half2float(v), o);
                best = k > best ? k : best;
            }
        }
    }
    if constexpr (Argmax) head_epilogue(best, wave_best, token, pos);
}

template <bool Argmax>
__global__ void __launch_bounds__(THREADS)
head_int8(half* __restrict__ logits, const half* __restrict__ x, const int8_t* __restrict__ weight,
          const half* __restrict__ scales, const half* __restrict__ norm_weight, float eps, int n,
          int groups, int group_shift, int64_t* __restrict__ token, int64_t* __restrict__ pos) {
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float ascale[K / AGROUP];
    __shared__ float wave_sums[WAVES];
    __shared__ unsigned long long wave_best[Argmax ? WAVES : 1];
    normalize_token<true>(nullptr, xq, ascale, x, norm_weight, eps, wave_sums);

    const int lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    const int first = blockIdx.x * ROWS, last = min(first + ROWS, n);
    unsigned long long best = 0;

    // Two rows per pass: they share the lane's activation words, so the lane still issues eight
    // 16-byte weight loads before consuming the first.
    for (int o = first + 2 * wave; o < last; o += 2 * WAVES) {
        const bool has_b = o + 1 < last;
        const int ob = has_b ? o + 1 : o;
        const uint4* pa = reinterpret_cast<const uint4*>(weight + (size_t)o * K) + lane;
        const uint4* pb = reinterpret_cast<const uint4*>(weight + (size_t)ob * K) + lane;
        uint4 wa[QLOADS], wb[QLOADS];
#pragma unroll
        for (int c = 0; c < QLOADS; ++c) wa[c] = load_stream4(pa + c * WAVE);
#pragma unroll
        for (int c = 0; c < QLOADS; ++c) wb[c] = load_stream4(pb + c * WAVE);
        asm volatile("" ::: "memory");   // do not sink the loads into their consumers
        const half* sa = scales + (size_t)o * groups;
        const half* sb = scales + (size_t)ob * groups;
        float acca = 0.f, accb = 0.f;
#pragma unroll
        for (int c = 0; c < QLOADS; ++c) {
            // sixteen columns starting at 16 * (c * WAVE + lane): one activation group (AGROUP is
            // 16) and, because a weight group is a whole number of them, one weight group
            const int chunk = c * WAVE + lane;
            const int g = chunk >> group_shift;
            const float act = ascale[chunk];
            const uint4 xw = *reinterpret_cast<const uint4*>(xq + 16 * chunk);
            acca += static_cast<float>(dot4x4(wa[c], xw)) * (__half2float(sa[g]) * act);
            accb += static_cast<float>(dot4x4(wb[c], xw)) * (__half2float(sb[g]) * act);
        }
#pragma unroll
        for (int m = WAVE / 2; m > 0; m /= 2) {
            acca += wave_xor(acca, m);
            accb += wave_xor(accb, m);
        }
        if (lane == 0) {
            const half va = __float2half(acca);
            logits[o] = va;
            if constexpr (Argmax) {
                const unsigned long long ka = head_key(__half2float(va), o);
                best = ka > best ? ka : best;
            }
            if (has_b) {
                const half vb = __float2half(accb);
                logits[o + 1] = vb;
                if constexpr (Argmax) {
                    const unsigned long long kb = head_key(__half2float(vb), o + 1);
                    best = kb > best ? kb : best;
                }
            }
        }
    }
    if constexpr (Argmax) head_epilogue(best, wave_best, token, pos);
}

struct Greedy {
    int64_t* token = nullptr;
    int64_t* pos = nullptr;
    bool fused() const { return token != nullptr; }
};

Greedy greedy_args(const std::optional<torch::Tensor>& token, const std::optional<torch::Tensor>& pos,
                   const torch::Tensor& like) {
    Greedy g;
    if (!token && !pos) return g;
    TORCH_CHECK(token && pos, "pass both token and pos to fuse the argmax, or neither");
    TORCH_CHECK(token->is_cuda() && token->device() == like.device() && token->scalar_type() == torch::kLong &&
                token->numel() == 1 && token->is_contiguous() && pos->is_cuda() &&
                pos->device() == like.device() && pos->scalar_type() == torch::kLong && pos->numel() == 1 &&
                pos->is_contiguous(), "expected one int64 token and position on the logits' device");
    g.token = token->data_ptr<int64_t>();
    g.pos = pos->data_ptr<int64_t>();
    return g;
}

}  // namespace

torch::Tensor head_logits_fp16(torch::Tensor x, torch::Tensor weight, torch::Tensor norm_weight,
                               double eps, std::optional<torch::Tensor> token,
                               std::optional<torch::Tensor> pos) {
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
    const Greedy g = greedy_args(token, pos, x);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (n + ROWS - 1) / ROWS;
    auto dst = reinterpret_cast<half*>(logits.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto w = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
    auto nw = reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>());
    if (g.fused())
        head_fp16<true><<<blocks, THREADS, 0, stream>>>(dst, src, w, nw, static_cast<float>(eps), n,
                                                        g.token, g.pos);
    else
        head_fp16<false><<<blocks, THREADS, 0, stream>>>(dst, src, w, nw, static_cast<float>(eps), n,
                                                         nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

torch::Tensor head_logits_int8(torch::Tensor x, torch::Tensor weight, torch::Tensor scales,
                               torch::Tensor norm_weight, double eps,
                               std::optional<torch::Tensor> token, std::optional<torch::Tensor> pos) {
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
    TORCH_CHECK(groups > 0 && K % groups == 0, "expected scales that divide 4096 into whole groups");
    const int group_size = K / groups;
    TORCH_CHECK(group_size % 16 == 0, "expected weight groups of at least 16 contiguous inputs");
    int group_shift = 0;   // group_size = 16 << group_shift, so a chunk's group is a shift
    for (int t = group_size / 16; t > 1; t >>= 1) ++group_shift;
    TORCH_CHECK((16 << group_shift) == group_size, "expected power-of-two weight groups");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) % 16 == 0,
                "expected 16-byte aligned token, norm and weights");
    const c10::cuda::CUDAGuard guard(x.device());
    auto logits = torch::empty({n}, x.options());
    const Greedy g = greedy_args(token, pos, x);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (n + ROWS - 1) / ROWS;
    auto dst = reinterpret_cast<half*>(logits.data_ptr<at::Half>());
    auto src = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto w = reinterpret_cast<const int8_t*>(weight.data_ptr<int8_t>());
    auto sc = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto nw = reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>());
    if (g.fused())
        head_int8<true><<<blocks, THREADS, 0, stream>>>(dst, src, w, sc, nw, static_cast<float>(eps), n,
                                                        groups, group_shift, g.token, g.pos);
    else
        head_int8<false><<<blocks, THREADS, 0, stream>>>(dst, src, w, sc, nw, static_cast<float>(eps), n,
                                                         groups, group_shift, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("head_logits_fp16", &head_logits_fp16, "fp16 lm_head GEMV with fused final RMSNorm",
          pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("norm_weight"),
          pybind11::arg("eps"), pybind11::arg("token") = std::nullopt,
          pybind11::arg("pos") = std::nullopt);
    m.def("head_logits_int8", &head_logits_int8, "int8 lm_head GEMV with fused final RMSNorm",
          pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("scales"),
          pybind11::arg("norm_weight"), pybind11::arg("eps"), pybind11::arg("token") = std::nullopt,
          pybind11::arg("pos") = std::nullopt);
}
