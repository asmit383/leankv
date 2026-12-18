// bench_stream_sm90.cu -- how fast can one block per SM stream weights into shared memory?
// The decode_mega.cu ring without the arithmetic: one producer warp, `consumers` warps that
// wait for each slot and free it (touching `touch` bytes of it), every SM streaming its own
// contiguous part of a buffer.
//   mode 0: one TMA bulk copy per slot (one producer thread)
//   mode 1: `split` TMA bulk copies per slot (one producer thread)
//   mode 2: plain 16-byte loads by the consumer warps into registers (no ring, no producer)
// Build: torch.utils.cpp_extension.load(name=..., sources=[this], extra_cuda_cflags=["-arch=sm_90"])
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(saddr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(saddr(b)),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}" ::"r"(saddr(b)) : "memory");
}

__global__ void stream_ring(const uint8_t* src, size_t per_sm, int slot, int ring, int consumers, int split, int touch,
                            unsigned* sink) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + static_cast<size_t>(ring) * slot);
    uint64_t* empty = full + ring;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const uint8_t* base = src + blockIdx.x * per_sm;
    const unsigned chunks = static_cast<unsigned>(per_sm / slot);
    if (t == 0) {
        for (int i = 0; i < ring; ++i) {
            mbar_init(&full[i], 1);
            mbar_init(&empty[i], consumers);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == consumers) {
        if (lane != 0) return;
        uint64_t policy;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        const unsigned part = slot / split;
        for (unsigned c = 0; c < chunks; ++c) {
            const unsigned s = c % ring, k = c / ring;
            if (k > 0) mbar_wait(&empty[s], (k - 1) & 1);
            asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n\t}" ::"r"(saddr(&full[s])),
                         "r"(static_cast<unsigned>(slot))
                         : "memory");
            for (int p = 0; p < split; ++p)
                asm volatile(
                    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
                        saddr(smem + static_cast<size_t>(s) * slot + p * part)),
                    "l"(base + static_cast<size_t>(c) * slot + p * part), "r"(part), "r"(saddr(&full[s])), "l"(policy)
                    : "memory");
        }
        return;
    }
    unsigned acc = 0;
    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned s = c % ring;
        mbar_wait(&full[s], (c / ring) & 1);
        for (int off = (warp * 32 + lane) * 16; off < touch; off += consumers * 32 * 16)
            acc ^= *reinterpret_cast<const unsigned*>(smem + static_cast<size_t>(s) * slot + off);
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

__global__ void stream_ldg(const uint8_t* src, size_t per_sm, int unroll, unsigned* sink) {
    const uint4* p = reinterpret_cast<const uint4*>(src + blockIdx.x * per_sm);
    const size_t n = per_sm / 16;
    unsigned acc = 0;
    for (size_t i = threadIdx.x; i < n; i += static_cast<size_t>(blockDim.x) * 4) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const size_t j = i + static_cast<size_t>(u) * blockDim.x;
            v[u] = j < n ? __ldcs(p + j) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].w;
    }
    if (acc == 0x12345678u) sink[0] = acc;
}
}  // namespace

// seconds for one pass over `src` (uint8, nsm * per_sm bytes)
double bench(torch::Tensor src, int64_t mode, int64_t slot, int64_t ring, int64_t consumers, int64_t split,
             int64_t touch, int64_t threads) {
    int dev = 0, nsm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    const size_t per_sm = (static_cast<size_t>(src.numel()) / nsm) / slot * slot;
    auto sink = torch::zeros({1}, src.options().dtype(torch::kInt32));
    const auto stream = c10::cuda::getCurrentCUDAStream();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const size_t smem = static_cast<size_t>(ring) * slot + 16 * ring;
    if (mode < 2) cudaFuncSetAttribute(stream_ring, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    auto run = [&]() {
        if (mode < 2)
            stream_ring<<<nsm, (consumers + 1) * 32, smem, stream>>>(src.data_ptr<uint8_t>(), per_sm, slot, ring, consumers,
                                                                   mode == 1 ? split : 1, touch,
                                                                   reinterpret_cast<unsigned*>(sink.data_ptr<int>()));
        else
            stream_ldg<<<nsm, threads, 0, stream>>>(src.data_ptr<uint8_t>(), per_sm, 4,
                                                    reinterpret_cast<unsigned*>(sink.data_ptr<int>()));
    };
    run();
    cudaEventRecord(a, stream);
    const int reps = 5;
    for (int i = 0; i < reps; ++i) run();
    cudaEventRecord(b, stream);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch failed");
    return ms / 1e3 / reps * (static_cast<double>(src.numel()) / (per_sm * nsm));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bench", &bench); }
