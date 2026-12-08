// bench_hbm.hip — how fast can MI350X stream our weight layout, and how far is HBM?
//
// The projection weights are 32 KB tiles: one wave reads a whole tile as 32 loads of 1 KB
// (64 lanes x 16 bytes), and tiles go to workgroups round-robin. This measures, on 3.49 GB
// (the int4 weights of Mistral-7B, far larger than the 256 MB Infinity Cache):
//
//   grid-stride   reference: many workgroups, U 16-byte loads in flight per thread
//   tiles, regs   the production pattern: 256 workgroups, each wave loads a tile into
//                 registers, consumes it, loads the next
//   tiles, LDS    each wave keeps P pages of 1 KB in flight in a shared-memory ring with
//                 buffer_load_lds, so loading never stops while it consumes
//   latency       one thread chasing pointers through 1 GB (HBM) and 2 MB (L2)
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_hbm.hip -o bench_hbm && ./bench_hbm
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e = (x);                                                                   \
        if (e != hipSuccess) {                                                                \
            std::printf("HIP error %s at line %d\n", hipGetErrorString(e), __LINE__);         \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

constexpr int TILE_BYTES = 32768, PAGE = 1024, PAGES_PER_TILE = TILE_BYTES / PAGE;
constexpr int TILES = 106496;   // 3.49 GB
constexpr unsigned MAGIC = 0x12345678u;   // never equals the xor of the data; keeps loads alive

using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

// A buffer resource covers 2 GB; each tile gets its own base, which is wave-uniform.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}

template <int U>
__global__ void __launch_bounds__(256) grid_stride(const uint4* __restrict__ p, size_t n16, unsigned* out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * 256;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n16; i += stride * U) {
        uint4 v[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t j = i + u * stride;
            v[u] = j < n16 ? p[j] : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == MAGIC) out[0] = 1;
}

// Wave w of workgroup b reads tiles b + G * (w + W * round).
template <int W, int AUX>
__global__ void __launch_bounds__(W * 64) tiles_reg(const char* buf, unsigned* out) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    unsigned acc = 0;
    for (int t = blockIdx.x + gridDim.x * wave; t < TILES; t += gridDim.x * W) {
        const auto r = rsrc(buf + (size_t)t * TILE_BYTES);
        u32x4 v[PAGES_PER_TILE];
        #pragma unroll
        for (int k = 0; k < PAGES_PER_TILE; ++k) v[k] = __builtin_amdgcn_raw_buffer_load_b128(r, k * PAGE + lane * 16, 0, AUX);
        #pragma unroll
        for (int k = 0; k < PAGES_PER_TILE; ++k) acc ^= v[k][0] ^ v[k][1] ^ v[k][2] ^ v[k][3];
    }
    if (acc == MAGIC) out[0] = 1;
}

// Same tiles; page j of a wave is page j % 32 of its tile j / 32. P pages in flight per wave.
// The shared-memory read is inline asm so the compiler does not add a vmcnt(0) wait in front
// of it for the asynchronous loads into shared memory.
template <int W, int P, int AUX>
__global__ void __launch_bounds__(W * 64) tiles_lds(const char* buf, unsigned* out) {
    static_assert(P >= 2 && P <= 64, "vmcnt holds 63");
    __shared__ uint4 ring[W][P][64];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int first = blockIdx.x + gridDim.x * wave, step = gridDim.x * W;
    const int pages = first < TILES ? ((TILES - first - 1) / step + 1) * PAGES_PER_TILE : 0;
    auto issue = [&](int j) {
        const int t = first + step * (j / PAGES_PER_TILE);
        __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc(buf + (size_t)t * TILE_BYTES),
                                                 (__attribute__((address_space(3))) void*)&ring[wave][j % P][0], 16,
                                                 (j % PAGES_PER_TILE) * PAGE + lane * 16, 0, 0, AUX);
    };
    unsigned acc = 0;
    for (int j = 0; j < P - 1 && j < pages; ++j) issue(j);
    for (int j = 0; j < pages; ++j) {
        if (j + P - 1 < pages) {
            issue(j + P - 1);
            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(P - 1) : "memory");   // page j has landed
        } else {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        const unsigned addr = (unsigned)(uintptr_t)(__attribute__((address_space(3))) uint4*)&ring[wave][j % P][lane];
        u32x4 v;
        asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (acc == MAGIC) out[0] = 1;
}

__global__ void chase(const unsigned* next, int hops, unsigned* out) {
    unsigned i = 0;
    for (int k = 0; k < hops; ++k) i = __builtin_nontemporal_load(next + i);
    out[0] = i;
}

__global__ void link(unsigned* next, const unsigned* order, int slots, int spacing) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < slots) next[order[k] * spacing] = order[(k + 1) % slots] * spacing;
}

template <typename F>
float best_ms(F launch, int runs = 7) {
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    launch();
    CHECK(hipDeviceSynchronize());
    std::vector<float> ms;
    for (int r = 0; r < runs; ++r) {
        CHECK(hipEventRecord(a));
        launch();
        CHECK(hipEventRecord(b));
        CHECK(hipEventSynchronize(b));
        float t;
        CHECK(hipEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[0];
}

double latency_ns(unsigned* next, unsigned* out, size_t bytes, int hops) {
    const int spacing = 64, slots = (int)(bytes / 4 / spacing);   // one pointer per 256 bytes
    std::vector<unsigned> order(slots);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(7));
    unsigned* d_order;
    CHECK(hipMalloc(&d_order, slots * 4));
    CHECK(hipMemcpy(d_order, order.data(), slots * 4, hipMemcpyHostToDevice));
    link<<<(slots + 255) / 256, 256>>>(next, d_order, slots, spacing);
    CHECK(hipDeviceSynchronize());
    CHECK(hipFree(d_order));
    const float ms = best_ms([&] { chase<<<1, 1>>>(next, hops, out); }, 3);
    return ms * 1e6 / hops;
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s, %d CUs\n", prop.gcnArchName, prop.multiProcessorCount);

    const size_t bytes = (size_t)TILES * TILE_BYTES;
    char* buf;
    unsigned* out;
    CHECK(hipMalloc(&buf, bytes));
    CHECK(hipMalloc(&out, 64));
    CHECK(hipMemset(buf, 0x5a, bytes));

    auto report = [&](const char* name, float ms) {
        std::printf("%-34s %8.1f us  %5.2f TB/s\n", name, ms * 1e3, bytes / (ms * 1e-3) / 1e12);
    };
    char name[64];

    const size_t n16 = bytes / 16;
    for (int grid : {1024, 2048, 4096, 8192}) {
        std::snprintf(name, sizeof name, "grid-stride U=4 grid %d", grid);
        report(name, best_ms([&] { grid_stride<4><<<grid, 256>>>((const uint4*)buf, n16, out); }));
        std::snprintf(name, sizeof name, "grid-stride U=8 grid %d", grid);
        report(name, best_ms([&] { grid_stride<8><<<grid, 256>>>((const uint4*)buf, n16, out); }));
    }

#define TILES_REG(W, AUX)                                                                     \
    report("tiles, regs  W=" #W " aux=" #AUX " grid 256",                                     \
           best_ms([&] { tiles_reg<W, AUX><<<256, W * 64>>>(buf, out); }));
    TILES_REG(4, 0) TILES_REG(8, 0) TILES_REG(8, 2)

#define TILES_LDS(W, P, AUX, G)                                                               \
    report("tiles, LDS   W=" #W " P=" #P " aux=" #AUX " grid " #G,                            \
           best_ms([&] { tiles_lds<W, P, AUX><<<G, W * 64>>>(buf, out); }));
    TILES_LDS(8, 4, 0, 256) TILES_LDS(8, 8, 0, 256) TILES_LDS(8, 16, 0, 256) TILES_LDS(8, 16, 2, 256)
    TILES_LDS(4, 16, 0, 256) TILES_LDS(4, 32, 0, 256) TILES_LDS(4, 16, 0, 512) TILES_LDS(2, 32, 0, 256)
    TILES_LDS(2, 63, 0, 256) TILES_LDS(7, 16, 0, 256)

    CHECK(hipFree(buf));
    unsigned* next;
    CHECK(hipMalloc(&next, (size_t)1 << 30));
    std::printf("latency, 1 GB (HBM)   %6.0f ns per dependent load\n", latency_ns(next, out, (size_t)1 << 30, 100000));
    std::printf("latency, 2 MB (L2)    %6.0f ns per dependent load\n", latency_ns(next, out, (size_t)2 << 20, 100000));
    CHECK(hipFree(next));
    return 0;
}
