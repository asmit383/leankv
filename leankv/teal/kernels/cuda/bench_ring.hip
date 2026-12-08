// bench_ring.hip — can a persistent decode kernel stream weights at full rate through 160
// grid barriers per token? Measures the decoupled-loader design before building it.
//
// One workgroup per CU (256). Each CU owns the same tiles as the production layout, per
// layer: QKV 3 x 16 KB, o_proj 2 x 16 KB, gate/up 7 x 32 KB, down 14 x 8 KB (3.49 GB for
// 32 layers). L loader waves stream all of this CU's pages (1 KB each) in consumption
// order into an R-page shared-memory ring with buffer_load_lds, never waiting for
// activations. C compute waves take the tiles of each phase, wait for their pages, read
// them, do ALU operations per page standing in for the W4A8 math, free the slots, and meet
// at a grid barrier after every phase: QKV, attention (no weights), o_proj, gate/up, down,
// so 5 per layer and 160 per token, as in the real dependency chain. The loaders only
// stall when the ring is full. The xor of every word consumed is checked against a plain
// reduction, so a page read twice, skipped or read before it landed shows up.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_ring.hip -o bench_ring && ./bench_ring
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e = (x);                                                                   \
        if (e != hipSuccess) {                                                                \
            std::printf("HIP error %s at line %d\n", hipGetErrorString(e), __LINE__);         \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

constexpr int GRID = 256, LAYERS = 32, PAGE = 1024, NM = 4;
constexpr int TILE_PAGES[NM] = {16, 16, 32, 8};
constexpr int TILES_PER_CU[NM] = {3, 2, 7, 14};
constexpr int FIRST_PAGE[NM] = {0, 48, 80, 304};
constexpr int PAGES_PER_LAYER = 416, TOTAL_PAGES = LAYERS * PAGES_PER_LAYER;
constexpr long long MAT_OFFSET[NM] = {0, 12582912, 20971520, 79691776};
constexpr long long LAYER_BYTES = 109051904, BYTES = LAYERS * LAYER_BYTES;
constexpr int STREAM = 2;   // nt
constexpr int PHASE_MATRIX[5] = {0, -1, 1, 2, 3};   // QKV, attention, o_proj, gate/up, down

using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}

// Page g of this CU's stream: layer g / 416, then the matrices in consumption order. Each
// tile of a matrix is contiguous and tile t belongs to CU t % 256.
__device__ __forceinline__ const char* page_address(const char* buf, int g) {
    const int layer = g / PAGES_PER_LAYER, q = g % PAGES_PER_LAYER;
    const int m = q < FIRST_PAGE[1] ? 0 : q < FIRST_PAGE[2] ? 1 : q < FIRST_PAGE[3] ? 2 : 3;
    const int within = q - FIRST_PAGE[m], tile = within / TILE_PAGES[m], page = within % TILE_PAGES[m];
    return buf + layer * LAYER_BYTES + MAT_OFFSET[m] +
           ((long long)(blockIdx.x + GRID * tile) * TILE_PAGES[m] + page) * PAGE;
}

template <typename T>
__device__ __forceinline__ T lds_load(T* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
template <typename T>
__device__ __forceinline__ void lds_store(T* p, T v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }

// The loader's own flag accesses go through inline asm: the compiler puts s_waitcnt vmcnt(0)
// in front of any shared-memory access it sees after a buffer_load_lds (it may alias the
// asynchronous write), which would leave one page in flight per loader wave.
__device__ __forceinline__ unsigned lds_address(const int* p) {
    return (unsigned)(uintptr_t)(__attribute__((address_space(3))) const int*)p;
}
__device__ __forceinline__ int asm_load(const int* p) {
    int v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(lds_address(p)) : "memory");
    return v;
}
__device__ __forceinline__ void asm_store(int* p, int v) {
    asm volatile("ds_write_b32 %0, %1" ::"v"(lds_address(p)), "v"(v) : "memory");
}

// MODE 0: the design. 1: loaders only, ignoring the ring flags (the stream structure alone).
// 2: compute only, every page reported as landed (the consumer loop alone). 1 and 2 fail
// the data check by construction.
template <int L, int C, int R, int D, int ALU, bool BARRIERS, int MODE = 0, bool FAST = true>
__global__ void __launch_bounds__((L + C) * 64) ring(const char* buf, unsigned* sync, unsigned* out) {
    static_assert(D >= 1 && D <= 63, "vmcnt holds 63");
    __shared__ uint4 pages[R][64];
    __shared__ int done[R];          // the page last consumed from each slot
    __shared__ int landed[L];        // pages of each loader that are in shared memory
    __shared__ unsigned phase_done, phase_go;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    for (int s = threadIdx.x; s < R; s += blockDim.x) done[s] = s - R;
    if (threadIdx.x < L) landed[threadIdx.x] = MODE == 2 ? (1 << 30) : 0;
    if (threadIdx.x == 0) phase_done = phase_go = 0;
    __syncthreads();   // the only workgroup barrier: loaders and compute never meet again

    if (wave < L) {   // ---- loader: pages wave, wave + L, ... -------------------------------
        if (MODE == 2) return;
        int issued = 0, published = 0;
        auto publish = [&](int n) {
            if (n > published) {
                published = n;
                if (lane == 0) asm_store(&landed[wave], n);
            }
        };
        auto issue = [&](int g, const char* page) {
            const int s = g % R;
            if (MODE == 0 && asm_load(&done[s]) != g - R) {   // ring full: publish everything, then wait
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                publish(issued);
                while (asm_load(&done[s]) != g - R) __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc(page), (__attribute__((address_space(3))) void*)&pages[s][0],
                                                     16, lane * 16, 0, 0, STREAM);
            if (++issued > D) {
                asm volatile("s_waitcnt vmcnt(%0)" ::"n"(D) : "memory");
                publish(issued - D);
            }
        };
        if (FAST) {   // pages wave, wave + L, ... walked tile by tile: no division per page
            static_assert(8 % L == 0, "every tile is a multiple of 8 pages");
            for (int layer = 0; layer < LAYERS; ++layer) {
                const char* lbase = buf + layer * LAYER_BYTES;
                #pragma unroll
                for (int m = 0; m < NM; ++m) {
                    for (int t = 0; t < TILES_PER_CU[m]; ++t) {
                        const char* tile = lbase + MAT_OFFSET[m] + (long long)(blockIdx.x + GRID * t) * TILE_PAGES[m] * PAGE;
                        const int g0 = layer * PAGES_PER_LAYER + FIRST_PAGE[m] + t * TILE_PAGES[m];
                        for (int p = wave; p < TILE_PAGES[m]; p += L) issue(g0 + p, tile + p * PAGE);
                    }
                }
            }
        } else {
            for (int g = wave; g < TOTAL_PAGES; g += L) issue(g, page_address(buf, g));
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        publish(issued);
        return;
    }

    // ---- compute --------------------------------------------------------------------------
    const int cw = wave - L;
    if (MODE == 1) return;
    unsigned check = 0, alu = lane, phases = 0;
    unsigned gen = __hip_atomic_load(sync + 1024, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (int layer = 0; layer < LAYERS; ++layer) {
        for (int phase = 0; phase < 5; ++phase) {
            const int m = PHASE_MATRIX[phase];
            if (m >= 0) {
                for (int t = cw; t < TILES_PER_CU[m]; t += C) {
                    const int first = layer * PAGES_PER_LAYER + FIRST_PAGE[m] + t * TILE_PAGES[m];
                    for (int g = first; g < first + TILE_PAGES[m]; ++g) {
                        while (lds_load(&landed[g % L]) <= g / L) __builtin_amdgcn_s_sleep(1);
                        const unsigned addr =
                            (unsigned)(uintptr_t)(__attribute__((address_space(3))) uint4*)&pages[g % R][lane];
                        u32x4 v;
                        asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
                        if (lane == 0) lds_store(&done[g % R], g);
                        check ^= v[0] ^ v[1] ^ v[2] ^ v[3];
                        #pragma unroll
                        for (int k = 0; k < ALU; ++k) alu = alu * 1664525u + (v[k & 3] >> (k & 7));
                    }
                }
            }
            if (!BARRIERS) continue;
            // compute waves of this workgroup, then the grid (compute wave 0 of each)
            ++phases;
            if (lane == 0) __hip_atomic_fetch_add(&phase_done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            if (cw == 0) {
                ++gen;
                if (lane == 0) {
                    while (lds_load(&phase_done) < C * phases) __builtin_amdgcn_s_sleep(1);
                    __hip_atomic_store(&sync[blockIdx.x], gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                if (blockIdx.x == 0) {
                    for (int b = lane; b < GRID; b += 64)
                        while (__hip_atomic_load(&sync[b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != gen) {}
                    if (lane == 0) __hip_atomic_store(sync + 1024, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else if (lane == 0) {
                    while (__hip_atomic_load(sync + 1024, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != gen) {}
                }
                if (lane == 0) lds_store(&phase_go, phases);
            } else if (lane == 0) {
                while (lds_load(&phase_go) < phases) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    check ^= (alu == 0x9e3779b9u) ? 1u : 0u;   // keeps the ALU chain; flips the check only by chance
    if (alu == 0x9e3779b9u) out[1] = 1;
    for (int o = 32; o > 0; o /= 2) check ^= __shfl_xor(check, o, 64);
    if (lane == 0) atomicXor(out, check);
}

__global__ void fill(unsigned* p, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (unsigned)(i * 2654435761u) ^ (unsigned)(i >> 7);
}

__global__ void reference(const unsigned* p, size_t n, unsigned* out) {
    unsigned x = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x ^= p[i];
    for (int o = 32; o > 0; o /= 2) x ^= __shfl_xor(x, o, 64);
    if (threadIdx.x % 64 == 0) atomicXor(out, x);
}

int main() {
    char* buf;
    unsigned *sync, *out;
    CHECK(hipMalloc(&buf, BYTES));
    CHECK(hipMalloc(&sync, 8192));
    CHECK(hipMalloc(&out, 64));
    CHECK(hipMemset(sync, 0, 8192));
    fill<<<4096, 256>>>((unsigned*)buf, BYTES / 4);
    CHECK(hipMemset(out, 0, 64));
    reference<<<4096, 256>>>((const unsigned*)buf, BYTES / 4, out);
    unsigned expect;
    CHECK(hipMemcpy(&expect, out, 4, hipMemcpyDeviceToHost));

    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    auto run = [&](const char* name, auto kernel, int threads) {
        std::vector<float> ms;
        bool ok = true;
        for (int r = 0; r < 8; ++r) {
            CHECK(hipMemset(out, 0, 64));
            CHECK(hipEventRecord(a));
            kernel<<<GRID, threads>>>(buf, sync, out);
            CHECK(hipEventRecord(b));
            CHECK(hipEventSynchronize(b));
            float t;
            CHECK(hipEventElapsedTime(&t, a, b));
            unsigned got;
            CHECK(hipMemcpy(&got, out, 4, hipMemcpyDeviceToHost));
            ok &= got == expect;
            if (r) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%-44s %7.1f us  %5.2f TB/s  %s\n", name, ms[ms.size() / 2] * 1e3,
                    BYTES / (ms[ms.size() / 2] * 1e-3) / 1e12, ok ? "data ok" : "DATA WRONG");
    };
#define RUN(L, C, R, D, ALU, B, M, F)                                                         \
    run("mode " #M " fast " #F " L=" #L " C=" #C " ring " #R " d" #D " alu " #ALU " bar " #B,    \
        ring<L, C, R, D, ALU, B, M, F>, (L + C) * 64);
    // loaders alone: slow vs fast addressing
    RUN(8, 8, 150, 15, 0, false, 1, false)
    RUN(8, 8, 150, 15, 0, false, 1, true)
    RUN(4, 8, 128, 31, 0, false, 1, true)
    RUN(8, 4, 150, 15, 0, false, 1, true)
    // the full design
    RUN(8, 8, 150, 15, 0, false, 0, true)
    RUN(8, 8, 150, 15, 0, true, 0, true)
    RUN(8, 8, 150, 15, 32, true, 0, true)
    RUN(4, 8, 128, 31, 0, true, 0, true)
    return 0;
}
