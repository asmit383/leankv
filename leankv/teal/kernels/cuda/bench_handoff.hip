// bench_handoff.hip -- what one all-to-all hand-off costs inside a persistent MI350X kernel, with
// and without the HBM weight stream running beside it.
//
// 256 resident workgroups run ROUNDS hand-offs of an 8 KB vector (one fp16 hidden state): every
// workgroup publishes its 32 bytes, then one wave (64 lanes, 8 x 16 B each) polls the whole vector
// until no word is the sentinel.  Each round starts from the previous round's data, so
// time / ROUNDS is the latency of a dependent hand-off.  The time is the host's (hipEvent), so no
// device-clock unit is involved; s_memrealtime is also read and its tick length printed.
//
// Buffers rotate over 4 copies.  A workgroup that has read round r resets its words of copy
// (r + 2) & 3: everybody has published round r, so everybody is done reading round r - 2.  The
// reset completes (vmcnt 0) before the workgroup publishes round r + 1, and nobody polls round
// r + 2 before seeing that publication, so a stale value cannot be taken for a new one.
//
// DEPTH > 0 adds 8 waves per workgroup that stream weights through a 16-page LDS ring until the sync
// wave has finished, as in bench_w4a8_stream.hip, with DEPTH pages (1 KB each) in flight per wave.
// The loads in flight are a queue the poll stands behind, so DEPTH trades bandwidth for latency.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_handoff.hip -o bench_handoff && ./bench_handoff

#include <hip/hip_runtime.h>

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

constexpr int GRID = 256, W = 8, R = 16, PAGE = 1024, WORDS = 2048, COPIES = 4;
constexpr int WAVE_PAGES = 1664;   // 1.7 MB per wave, 3.49 GB in all
constexpr int NT = 2, COHERENT = 1 | 16;
constexpr int POLL = COHERENT | (1u << 31);
constexpr unsigned SENTINEL = 0xFFFFFFFFu;
using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ unsigned lds(const void* p) {
    return (unsigned)(uintptr_t)((__attribute__((address_space(3))) const void*)p);
}

template <int DEPTH, int MODE>
__global__ void __launch_bounds__((W + 1) * 64) handoff(unsigned* bufs, const char* weights, int rounds,
                                                        unsigned* errors, unsigned long long* pages,
                                                        unsigned long long* ticks, unsigned* xcds) {
    __shared__ uint4 ring[W][R][64];
    __shared__ unsigned stop;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    if (threadIdx.x == 0) stop = 0;
    __syncthreads();
    if (wave < W) {
        if (DEPTH == 0) return;
        const auto r = rsrc(weights + ((size_t)blockIdx.x * W + wave) * WAVE_PAGES * PAGE);
        unsigned long long n = 0;
        for (bool more = true; more;) {
#pragma unroll
            for (int p = 0; p < R; ++p) {
                __builtin_amdgcn_raw_ptr_buffer_load_lds(r, (__attribute__((address_space(3))) void*)&ring[wave][p][0],
                                                         16, (unsigned)(((n + p) % WAVE_PAGES) * PAGE + lane * 16), 0, 0, NT);
                asm volatile("s_waitcnt vmcnt(%0)" ::"n"(DEPTH > 0 ? DEPTH - 1 : 0) : "memory");
            }
            n += R;
            unsigned s;
            asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(s) : "v"(lds(&stop)) : "memory");
            more = __ballot(s != 0) == 0;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) atomicAdd(&pages[blockIdx.x], n);
        return;
    }
    constexpr bool LOCAL = MODE == 1, LEADER = MODE == 2;
    // LOCAL: the 32 workgroups of one XCD hand an 8 KB vector around through that XCD's own L2.
    // Workgroup b runs on XCD (b + rotation) % 8, so equal b % 8 means the same XCD (xcds[] records it).
    if (lane == 0) xcds[blockIdx.x] = __builtin_amdgcn_s_getreg(20 | (15 << 11)) & 0xF;
    constexpr int OWN = LOCAL ? 64 : 8, ST = LOCAL ? 0 : COHERENT, LD = LOCAL ? int(1 | (1u << 31)) : POLL;
    const int first = (LOCAL ? blockIdx.x / 8 : blockIdx.x) * OWN;
    const auto b = rsrc(bufs + (LOCAL ? (blockIdx.x % 8) * COPIES * WORDS : 0));
    const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    unsigned bad = 0;
    for (int k = 0; k < rounds; ++k) {
        if (lane < OWN / 4) {   // publish this workgroup's words
            const int i = first + lane * 4, off = ((k & 3) * WORDS + i) * 4;
            const u32x4 v = {(unsigned)(k * WORDS + i), (unsigned)(k * WORDS + i + 1), (unsigned)(k * WORDS + i + 2),
                             (unsigned)(k * WORDS + i + 3)};
            __builtin_amdgcn_raw_buffer_store_b128(v, b, off, 0, ST);
        }
        // LEADER: every workgroup publishes to memory; one workgroup per XCD polls memory and mirrors
        // the vector into a buffer the other 31 poll in that XCD's L2.
        const bool follower = LEADER && blockIdx.x >= 8;
        const auto mb = rsrc(bufs + (8 + blockIdx.x % 8) * COPIES * WORDS);
        u32x4 v[8];
        for (bool wait = true; wait;) {   // the whole vector again until no word is the sentinel
            asm volatile("" ::: "memory");   // or clang hoists the loads out of the loop
#pragma unroll
            for (int j = 0; j < 8; ++j)
                v[j] = follower ? __builtin_amdgcn_raw_buffer_load_b128(mb, ((k & 3) * WORDS + 256 * j + 4 * lane) * 4, 0, int(1 | (1u << 31)))
                                : __builtin_amdgcn_raw_buffer_load_b128(b, ((k & 3) * WORDS + 256 * j + 4 * lane) * 4, 0, LD);
            wait = false;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                wait |= v[j][0] == SENTINEL || v[j][1] == SENTINEL || v[j][2] == SENTINEL || v[j][3] == SENTINEL;
        }
        if (LEADER && !follower) {   // mirror round k, and reset the mirror two rounds ahead
            const u32x4 s = {SENTINEL, SENTINEL, SENTINEL, SENTINEL};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __builtin_amdgcn_raw_buffer_store_b128(s, mb, (((k + 2) & 3) * WORDS + 256 * j + 4 * lane) * 4, 0, 0);
                __builtin_amdgcn_raw_buffer_store_b128(v[j], mb, ((k & 3) * WORDS + 256 * j + 4 * lane) * 4, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) bad += v[j][c] != (unsigned)(k * WORDS + 256 * j + 4 * lane + c);
        __builtin_amdgcn_wave_barrier();
        if (lane < OWN / 4) {   // reset this workgroup's words two rounds ahead
            const u32x4 s = {SENTINEL, SENTINEL, SENTINEL, SENTINEL};
            __builtin_amdgcn_raw_buffer_store_b128(s, b, (((k + 2) & 3) * WORDS + first + lane * 4) * 4, 0, ST);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    if (lane == 0) ticks[blockIdx.x] = __builtin_amdgcn_s_memrealtime() - t0;
    if (bad) atomicAdd(errors, bad);
    if (lane == 0) asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" ::"v"(lds(&stop)), "v"(1u) : "memory");
}

template <int DEPTH, int MODE = 0>
void run(const char* name, unsigned* bufs, const char* w, unsigned* errors, unsigned long long* pages,
         unsigned long long* ticks, int rounds, int reps, unsigned* xcds) {
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    std::vector<double> us, tb;
    double tick_ns = 0;
    unsigned bad = 0;
    bool placed = true;
    for (int i = 0; i < reps; ++i) {
        CHECK(hipMemset(bufs, 0xFF, (size_t)16 * COPIES * WORDS * 4));
        CHECK(hipMemset(errors, 0, 4));
        CHECK(hipMemset(pages, 0, GRID * 8));
        CHECK(hipDeviceSynchronize());
        CHECK(hipEventRecord(a));
        handoff<DEPTH, MODE><<<GRID, (W + 1) * 64>>>(bufs, w, rounds, errors, pages, ticks, xcds);
        CHECK(hipEventRecord(b));
        CHECK(hipEventSynchronize(b));
        float ms;
        CHECK(hipEventElapsedTime(&ms, a, b));
        unsigned long long hp[GRID], ht[GRID], total = 0;
        unsigned e;
        CHECK(hipMemcpy(hp, pages, sizeof(hp), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(ht, ticks, sizeof(ht), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(&e, errors, 4, hipMemcpyDeviceToHost));
        unsigned hx[GRID];
        CHECK(hipMemcpy(hx, xcds, sizeof(hx), hipMemcpyDeviceToHost));
        for (int g = 8; g < GRID; ++g) placed &= hx[g] == hx[g % 8];
        for (auto p : hp) total += p;
        bad += e;
        us.push_back(ms * 1e3 / rounds);
        tb.push_back(total * (double)PAGE / (ms * 1e-3) / 1e12);
        tick_ns = ms * 1e6 / *std::max_element(ht, ht + GRID);
    }
    std::sort(us.begin(), us.end());
    std::sort(tb.begin(), tb.end());
    std::printf("%-24s median %6.3f us  best %6.3f us per hand-off   stream median %5.2f TB/s   wrong words %u   tick %.2f ns%s\n",
                name, us[us.size() / 2], us[0], tb[tb.size() / 2], bad, tick_ns, placed ? "" : "   WORKGROUPS NOT PLACED b % 8");
    std::fflush(stdout);
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s, %d CUs\n", prop.gcnArchName, prop.multiProcessorCount);
    std::fflush(stdout);
    unsigned *bufs, *errors;
    char* w;
    unsigned long long *pages, *ticks;
    CHECK(hipMalloc(&bufs, (size_t)16 * COPIES * WORDS * 4));
    unsigned* xcds;
    CHECK(hipMalloc(&xcds, GRID * 4));
    CHECK(hipMalloc(&errors, 4));
    CHECK(hipMalloc(&pages, GRID * 8));
    CHECK(hipMalloc(&ticks, GRID * 8));
    const size_t bytes = (size_t)GRID * W * WAVE_PAGES * PAGE;
    CHECK(hipMalloc(&w, bytes));
    CHECK(hipMemset(w, 0x5a, bytes));
    // a run is ROUNDS dependent hand-offs; the warm-up keeps the clock up (it idles at < 200 MHz)
    const int rounds = 500;
    run<0>("warm-up", bufs, w, errors, pages, ticks, rounds, 200, xcds);
    run<0, 0>("all XCDs, 0 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<1, 0>("all XCDs, 1 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<2, 0>("all XCDs, 2 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<3, 0>("all XCDs, 3 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<4, 0>("all XCDs, 4 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<6, 0>("all XCDs, 6 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<0, 2>("all XCDs, leader, 0 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<1, 2>("all XCDs, leader, 1 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<2, 2>("all XCDs, leader, 2 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<3, 2>("all XCDs, leader, 3 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<4, 2>("all XCDs, leader, 4 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<6, 2>("all XCDs, leader, 6 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<0, 1>("one XCD, 0 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<1, 1>("one XCD, 1 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<2, 1>("one XCD, 2 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<3, 1>("one XCD, 3 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<4, 1>("one XCD, 4 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    run<6, 1>("one XCD, 6 KB", bufs, w, errors, pages, ticks, rounds, 51, xcds);
    return 0;
}
