// bench_w4a8_stream.hip — E1: how fast can the 4-bit layout stream with the W4A8
// inner loop, if nothing else is in the way?
//
// 256 workgroups x 8 waves, 32 KB tiles (16 output rows), a 16-page (1 KB) LDS ring
// per wave filled with 128-bit buffer_load_lds, one descriptor per tile, one
// ds_read_b128 per page. The activation is 64 int8 per lane in registers: the lane's
// K slice is fixed, so it is loaded once for the whole kernel instead of once per
// page. MATH=0 measures the same tiles with no arithmetic.
//
// Row = K/2 = 2048 bytes of int4, 16 rows per 32 KB tile. Page p of a tile is row
// p/2, half p%2. Lane l owns 16 B of every page: K [32l, 32l+32) in half 0 and
// [2048+32l, +32) in half 1. Those are the lane's 64 activations.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_w4a8_stream.hip -o bench_w4a8_stream && ./bench_w4a8_stream

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e = (x);                                                                   \
        if (e != hipSuccess) {                                                                \
            std::printf("HIP error %s at line %d\n", hipGetErrorString(e), __LINE__);         \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

constexpr int W = 8;              // compute waves per workgroup
constexpr int R = 16;             // ring pages per wave (16 KB -> 128 KB per CU)
constexpr int PAGE = 1024;
constexpr int K = 4096;           // hidden width
constexpr int ROW_BYTES = K / 2;  // 2048 bytes of int4 per output row
constexpr int TILE_ROWS = 16;
constexpr int TILE_BYTES = TILE_ROWS * ROW_BYTES;   // 32 KB
constexpr int PAGES_PER_TILE = TILE_BYTES / PAGE;   // 32
constexpr int GROUPS = K / 128;   // 32 scales per row
constexpr int GRID = 256;
constexpr int ROWS = 1703936;     // ~3.49 GB of int4 weights
constexpr int TILES = ROWS / TILE_ROWS;
constexpr int TILES_PER_WAVE = TILES / (GRID * W);  // 52
constexpr int PAGES_PER_WAVE = TILES_PER_WAVE * PAGES_PER_TILE;
constexpr int STREAM = 2;         // nt
constexpr unsigned MAGIC = 0x12345678u;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ unsigned lds(const void* p) {
    return (unsigned)(uintptr_t)((__attribute__((address_space(3))) const void*)p);
}
__device__ __forceinline__ uint4 ds_read128(const void* p) {
    uint4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(lds(p)) : "memory");
    return v;
}

template <bool MATH, bool SCALES = false>
__global__ void __launch_bounds__(W * 64) stream(const char* __restrict__ weights,
                                                 const int8_t* __restrict__ x,
                                                 const __half* __restrict__ scales,
                                                 unsigned* __restrict__ out) {
    __shared__ uint4 ring[W][R][64];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    // the lane's 64 activations: half 0 then half 1, 8 dwords each
    int a[16];
    {
        const int* lo = reinterpret_cast<const int*>(x + 2 * (lane * 16));
        const int* hi = reinterpret_cast<const int*>(x + 2 * (PAGE + lane * 16));
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = lo[i];
#pragma unroll
        for (int i = 0; i < 8; ++i) a[8 + i] = hi[i];
    }

    int gp_issue = 0, cur_tile = -1;
    __amdgpu_buffer_rsrc_t r = rsrc(weights);
    auto issue = [&]() {
        if (gp_issue >= PAGES_PER_WAVE) return;
        const int t = gp_issue / PAGES_PER_TILE, p = gp_issue % PAGES_PER_TILE;
        if (t != cur_tile) {
            const long long tile = blockIdx.x + (long long)GRID * wave + (long long)t * GRID * W;
            r = rsrc(weights + tile * TILE_BYTES);
            cur_tile = t;
        }
        __builtin_amdgcn_raw_ptr_buffer_load_lds(r, (__attribute__((address_space(3))) void*)&ring[wave][gp_issue % R][0],
                                                 16, p * PAGE + lane * 16, 0, 0, STREAM);
        ++gp_issue;
    };

    for (int k = 0; k < R - 1; ++k) issue();

    int acc[8] = {};
    __half sc[TILE_ROWS];   // the tile's 16 scales per lane, one per page p < 16
    // One iteration per 32-page tile, with the page loop fully unrolled so p (and p/2)
    // are compile-time. That keeps sc[] in VGPRs instead of local/scratch, and the 16
    // scale loads are spread one per page: 1..16 pages ahead of their first use, and one
    // extra vmcnt item per wait so each s_waitcnt still retires exactly one ring page.
    for (int ti = 0; ti < TILES_PER_WAVE; ++ti) {
        const int tile = blockIdx.x + GRID * wave + ti * GRID * W;
        const __half* base = scales + (long long)tile * TILE_ROWS * GROUPS;
#pragma unroll
        for (int p = 0; p < PAGES_PER_TILE; ++p) {
            issue();
            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(R - 1) : "memory");
            const uint4 cur = ds_read128(&ring[wave][p % R][lane]);
            if (SCALES && p < TILE_ROWS && lane < 32) sc[p] = base[p * GROUPS + lane];
            const unsigned* w = reinterpret_cast<const unsigned*>(&cur);
            if (MATH) {
                const int* av = a + (p & 1) * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[2 * i] = __builtin_amdgcn_sdot4((int)(w[i] & 0x0F0F0F0Fu), av[2 * i], acc[2 * i], false);
                    acc[2 * i + 1] = __builtin_amdgcn_sdot4((int)((w[i] >> 4) & 0x0F0F0F0Fu), av[2 * i + 1], acc[2 * i + 1], false);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[0] ^= w[i];
            }
            if (SCALES && (p & 1) && lane < 32) acc[0] += (int)__half2float(sc[p / 2]);
        }
    }
    int total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += acc[i];
#pragma unroll
    for (int m = 32; m > 0; m /= 2) total += __shfl_xor(total, m, 64);
    total ^= (int)(total >> 16);
    if (total == (int)MAGIC) out[blockIdx.x] = 1;
}

template <bool MATH, bool SCALES = false>
void run(const char* name, const char* w, const int8_t* x, const __half* s, unsigned* out, size_t bytes) {
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    stream<MATH, SCALES><<<GRID, W * 64>>>(w, x, s, out);
    CHECK(hipDeviceSynchronize());
    std::vector<float> ms;
    for (int r = 0; r < 2000; ++r) {
        CHECK(hipEventRecord(a));
        stream<MATH, SCALES><<<GRID, W * 64>>>(w, x, s, out);
        CHECK(hipEventRecord(b));
        CHECK(hipEventSynchronize(b));
        float t;
        CHECK(hipEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%-34s %8.1f us  %5.2f TB/s\n", name, ms[0] * 1e3, bytes / (ms[0] * 1e-3) / 1e12);
    CHECK(hipEventDestroy(a));
    CHECK(hipEventDestroy(b));
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s, %d CUs\n", prop.gcnArchName, prop.multiProcessorCount);

    const size_t wbytes = (size_t)ROWS * ROW_BYTES;
    char* w;
    int8_t* x;
    __half* s;
    unsigned* out;
    CHECK(hipMalloc(&w, wbytes));
    CHECK(hipMalloc(&x, K));
    CHECK(hipMalloc(&s, (size_t)ROWS * GROUPS * 2));
    CHECK(hipMalloc(&out, GRID * sizeof(unsigned)));
    CHECK(hipMemset(w, 0x5a, wbytes));
    CHECK(hipMemset(x, 3, K));
    CHECK(hipMemset(s, 0, (size_t)ROWS * GROUPS * 2));
    const size_t bytes = wbytes;   // weights only; scales are a separate 3% stream

    const size_t sbytes = (size_t)ROWS * GROUPS * 2;
    run<false, false>("loads only", w, x, s, out, bytes);
    run<true, false>("W4A8, activation in registers", w, x, s, out, bytes);
    run<true, true>("W4A8 + scales (real projection)", w, x, s, out, bytes + sbytes);

    CHECK(hipFree(w));
    CHECK(hipFree(x));
    CHECK(hipFree(s));
    CHECK(hipFree(out));
    return 0;
}
