// bench_barrier.hip — the cost of one grid-wide barrier on MI350X, by design.
//
// A persistent decode kernel needs about 160 barriers per token, so their latency sits on
// the critical path. 256 workgroups of 8 waves run 4,000 barriers back to back; the cost
// per barrier is (time - time of an empty run) / 4,000.
//
// Within a workgroup:
//   syncthreads   s_barrier for all waves
//   lds counter   each wave adds 1 to a shared counter, wave 0 waits for 8, then releases
//                 the others through a shared flag (what compute waves must use when loader
//                 waves in the same workgroup cannot join an s_barrier)
// Across workgroups (done by wave 0):
//   flag array    each workgroup stores its generation; workgroup 0 polls all 256, then
//                 raises one flag that the others poll (three memory hops)
//   counter       each workgroup adds 1 to one device-scope counter and polls it (two hops)
//   xcd counters  workgroup b adds to counter b % 8 (one per XCD); the last of each eight
//                 adds to a global counter that everyone polls
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_barrier.hip -o bench_barrier && ./bench_barrier
#include <hip/hip_runtime.h>

#include <cstdio>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e = (x);                                                                   \
        if (e != hipSuccess) {                                                                \
            std::printf("HIP error %s at line %d\n", hipGetErrorString(e), __LINE__);         \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

constexpr int GRID = 256, WAVES = 8, N = 4000;

__device__ __forceinline__ unsigned gload(unsigned* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void gstore(unsigned* p, unsigned v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned gadd(unsigned* p) {
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned lload(unsigned* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

// sync: [0, 256) arrivals, 1024 flag, 2048 counter, [3072, 3080) XCD counters, 4096 global.
template <int INTRA, int INTER>
__global__ void __launch_bounds__(WAVES * 64) barriers(unsigned* sync, int n) {
    __shared__ unsigned arrived, go;
    if (threadIdx.x == 0) arrived = go = 0;
    __syncthreads();
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    unsigned gen = gload(sync + 1024);
    for (int k = 1; k <= n; ++k) {
        if (INTRA == 0) {
            __syncthreads();
        } else {
            if (lane == 0) __hip_atomic_fetch_add(&arrived, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            if (wave == 0 && lane == 0)
                while (lload(&arrived) < (unsigned)(WAVES * k)) {}
        }
        if (wave == 0) {
            if (INTER == 0) {
                ++gen;
                if (lane == 0) gstore(sync + blockIdx.x, gen);
                if (blockIdx.x == 0) {
                    for (int b = lane; b < GRID; b += 64)
                        while (gload(sync + b) != gen) {}
                    if (lane == 0) gstore(sync + 1024, gen);
                } else if (lane == 0) {
                    while (gload(sync + 1024) != gen) {}
                }
            } else if (INTER == 1) {
                if (lane == 0) {
                    gadd(sync + 2048);
                    while (gload(sync + 2048) < (unsigned)(GRID * k)) {}
                }
            } else if (INTER == 2) {
                if (lane == 0) {
                    const unsigned before = gadd(sync + 3072 + blockIdx.x % 8);
                    if (before == (unsigned)(GRID / 8 * k - 1)) gadd(sync + 4096);
                    while (gload(sync + 4096) < (unsigned)(8 * k)) {}
                }
            } else if (INTER == 3) {   // every workgroup polls all arrival words itself: two
                                       // hops. >= gen: a fast workgroup may be at gen + 1
                ++gen;
                if (lane == 0) gstore(sync + blockIdx.x, gen);
                for (int b = lane; b < GRID; b += 64)
                    while ((int)(gload(sync + b) - gen) < 0) {}
            } else {   // flag array, but workgroup 0 reads all 256 words in one 16-byte
                       // coherent load per lane (sc0 sc1) per poll
                ++gen;
                if (lane == 0) gstore(sync + blockIdx.x, gen);
                if (blockIdx.x == 0) {
                    const auto r = __builtin_amdgcn_make_buffer_rsrc(sync, 0, 0x7fffffff, 0x00020000);
                    for (;;) {   // bit 31 of aux: volatile, so the load is not hoisted out of the loop
                        const auto v = __builtin_amdgcn_raw_buffer_load_b128(r, lane * 16, 0, 1 | 16 | (1u << 31));
                        if (__all(v[0] == gen && v[1] == gen && v[2] == gen && v[3] == gen)) break;
                    }
                    if (lane == 0) gstore(sync + 1024, gen);
                } else if (lane == 0) {
                    while (gload(sync + 1024) != gen) {}
                }
            }
        }
        if (INTRA == 0) {
            __syncthreads();
        } else {
            if (wave == 0 && lane == 0) __hip_atomic_store(&go, (unsigned)k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            else if (lane == 0)
                while (lload(&go) < (unsigned)k) {}
        }
    }
}

// One hop: workgroup 0 and workgroup `peer` take turns incrementing a shared word.
__global__ void pingpong(unsigned* word, int n, int peer) {
    if (threadIdx.x != 0 || (blockIdx.x != 0 && blockIdx.x != (unsigned)peer)) return;
    const unsigned me = blockIdx.x == 0 ? 0 : 1;
    for (int k = 0; k < n; ++k) {
        const unsigned want = 2 * k + me;
        while (gload(word) != want) {}
        gstore(word, want + 1);
    }
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    unsigned* sync;
    CHECK(hipMalloc(&sync, 32768));
    CHECK(hipMemset(sync, 0, 32768));
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    auto time = [&](auto kernel, int n) {
        float best = 1e9f;
        for (int r = 0; r < 5; ++r) {
            CHECK(hipMemset(sync + 2048, 0, 4 * 4096));   // counters restart at 0 every launch
            CHECK(hipEventRecord(a));
            kernel<<<GRID, WAVES * 64>>>(sync, n);
            CHECK(hipEventRecord(b));
            CHECK(hipEventSynchronize(b));
            float t;
            CHECK(hipEventElapsedTime(&t, a, b));
            if (r) best = t < best ? t : best;
        }
        return best;
    };
#define RUN(INTRA, INTER, NAME)                                                               \
    {                                                                                         \
        const float empty = time(barriers<INTRA, INTER>, 0), full = time(barriers<INTRA, INTER>, N); \
        std::printf("%-36s %6.2f us per barrier\n", NAME, (full - empty) * 1e3 / N);          \
    }
    RUN(0, 0, "syncthreads + flag array")
    RUN(0, 4, "syncthreads + flag array, vector poll")
    RUN(0, 3, "syncthreads + all poll")
    RUN(1, 0, "lds counter + flag array")
    RUN(1, 4, "lds counter + flag array, vector poll")
    for (int peer : {1, 8, 255}) {   // workgroups are dealt to the 8 XCDs in turn
        const int hops = 20000;
        CHECK(hipMemset(sync, 0, 4));
        CHECK(hipEventRecord(a));
        pingpong<<<GRID, 64>>>(sync, hops / 2, peer);
        CHECK(hipEventRecord(b));
        CHECK(hipEventSynchronize(b));
        float t;
        CHECK(hipEventElapsedTime(&t, a, b));
        std::printf("one hop, workgroup 0 <-> %3d          %6.2f us\n", peer, t * 1e3 / hops);
    }
    return 0;
}
