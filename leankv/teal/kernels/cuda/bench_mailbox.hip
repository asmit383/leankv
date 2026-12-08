// bench_mailbox.hip — the persistent decode design the research points to, as a probe:
// can it keep HBM at >= 5.5 TB/s through every dependency of 32 Mistral-7B layers?
//
// One workgroup per CU (256), W compute waves plus one sync wave.
//   compute wave  streams its own weight pages (1 KB each) into a private P-page ring in
//                 shared memory with buffer_load_lds, P - 1 pages ahead, never waiting on
//                 activations to issue; before the first page of each phase it waits (in
//                 shared memory, no vmcnt) until the sync wave has staged that phase's input
//                 vector; per page it reads the page and its activations from shared memory
//                 and runs ALU operations standing in for the W4A8 math; per tile it leaves
//                 8 fp16 outputs in shared memory. It issues no other global access, so its
//                 vmcnt only counts its own pages.
//   sync wave     no weights. For each phase: polls the input vector in global memory until
//                 no element is the sentinel 0xFFFF (buffers are reset to it before the
//                 launch; data carries its own validity, so no flags and no grid barrier),
//                 copies it into shared memory, releases the compute waves, waits for them to
//                 finish the phase and publishes the CU's outputs with sc0 sc1 stores.
// Per layer: QKV (in h, out 6144), attention (stand-in: each CU publishes 16 values once it
// has all 6144), o_proj (in 4096, out h2), gate/up (in h2, out 14336), down (in 14336, out h).
// Tile sizes and counts are the production ones: 3.49 GB of weights per token. Every page
// is read exactly once: the xor of all words is checked against a plain reduction.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_mailbox.hip -o bench_mailbox && ./bench_mailbox
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>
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
constexpr int TILE_PAGES[NM] = {16, 16, 32, 8};      // QKV, o_proj, gate/up, down
constexpr int TILES_PER_CU[NM] = {3, 2, 7, 14};
constexpr long long MAT_OFFSET[NM] = {0, 12582912, 20971520, 79691776};
constexpr long long LAYER_BYTES = 109051904, BYTES = LAYERS * LAYER_BYTES;
// hand-off vectors per layer (fp16 elements): QKV out, attention out, h2, g, h
constexpr int V_QKV = 6144, V_ATT = 4096, V_H2 = 4096, V_G = 14336, V_H = 4096;
constexpr int OFF_QKV = 0, OFF_ATT = OFF_QKV + V_QKV, OFF_H2 = OFF_ATT + V_ATT, OFF_G = OFF_H2 + V_H2,
              OFF_H = OFF_G + V_G, LAYER_VEC = OFF_H + V_H;   // 32768
constexpr int INPUT_OF[NM] = {OFF_H, OFF_ATT, OFF_H2, OFF_G};
constexpr int INPUT_SIZE[NM] = {V_H, V_ATT, V_H2, V_G};
constexpr int OUTPUT_OF[NM] = {OFF_QKV, OFF_H2, OFF_G, OFF_H};
constexpr int OUTPUT_SIZE[NM] = {V_QKV, V_H2, V_G, V_H};
#ifndef COH
#define COH (1 | 16)   // sc0 sc1: system scope, past every L2; -DCOH=16 for sc1 alone (device scope)
#endif
constexpr int STREAM = 2, COHERENT = COH;
constexpr unsigned VOLATILE = 1u << 31;
// REP copies of every hand-off vector, COPY fp16 apart (4 KB skew so copies start on other channels)
constexpr int COPY = (LAYERS + 1) * LAYER_VEC + 2048, MAX_REP = 8;
__device__ unsigned long long* g_stamps;   // [256][128 phases][ready, done] when set (100 MHz clock)
__device__ unsigned short* g_xbuf;         // LEADER: per XCD, 256 vectors of V_G fp16, then 8 x 256 u32 flags

using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ unsigned lds(const void* p) {
    return (unsigned)(uintptr_t)(__attribute__((address_space(3))) const void*)p;
}
// Shared-memory accesses of the compute waves are inline asm: the compiler puts
// s_waitcnt vmcnt(0) before any it sees after a buffer_load_lds.
__device__ __forceinline__ int ds_load(const int* p) {
    int v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(lds(p)) : "memory");
    return v;
}
__device__ __forceinline__ u32x4 ds_load16(const void* p) {
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(lds(p)) : "memory");
    return v;
}
__device__ __forceinline__ void ds_store16(void* p, u32x4 v) {
    asm volatile("ds_write_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" ::"v"(lds(p)), "v"(v) : "memory");
}
__device__ __forceinline__ void ds_add(int* p, int v) {
    asm volatile("ds_add_u32 %0, %1\n\ts_waitcnt lgkmcnt(0)" ::"v"(lds(p)), "v"(v) : "memory");
}
__device__ __forceinline__ int lds_relaxed(int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

// NOLOAD: compute waves skip the weight loads, which leaves the hand-offs alone on an idle
// memory system (the page check fails by construction).
template <int W, int P, int ALU, bool SYNC, bool NOLOAD = false, int SLEEP = 0, bool LEADER = false, int REP = 1>
__global__ void __launch_bounds__((W + 1) * 64) mailbox(const char* weights, unsigned short* vec, unsigned* out, unsigned epoch) {
    static_assert(P >= 2 && P <= 63, "vmcnt holds 63");
    __shared__ uint4 ring[W][P][64];
    __shared__ __attribute__((aligned(16))) unsigned short act[2][V_G];
    __shared__ uint4 outs[2][W][16];   // per phase parity and wave: up to 14 tile outputs of 8 fp16
    __shared__ int ready, done[2];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    if (threadIdx.x == 0) ready = -1, done[0] = done[1] = 0;
    __syncthreads();

    if (wave < W) {   // ---- compute wave ----------------------------------------------------
        int total = 0;   // its pages: every tile t of every matrix with t % W == wave
        #pragma unroll
        for (int m = 0; m < NM; ++m) total += (TILES_PER_CU[m] > wave ? (TILES_PER_CU[m] - wave + W - 1) / W : 0) * TILE_PAGES[m];
        total *= LAYERS;
        int c_layer = 0, c_m = 0, c_t = wave, c_p = 0;   // cursor of the next page to issue
        auto settle = [&]() {
            while (c_layer < LAYERS && c_t >= TILES_PER_CU[c_m]) {
                c_t = wave;
                if (++c_m == NM) { c_m = 0; ++c_layer; }
            }
        };
        int issued = 0;
        auto issue = [&]() {
            if (issued >= total) return;
            if (NOLOAD) {
                ++issued;
                if (++c_p == TILE_PAGES[c_m]) { c_p = 0; c_t += W; settle(); }
                return;
            }
            const char* page = weights + c_layer * LAYER_BYTES + MAT_OFFSET[c_m] +
                               ((long long)(blockIdx.x + GRID * c_t) * TILE_PAGES[c_m] + c_p) * PAGE;
            __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc(page), (__attribute__((address_space(3))) void*)&ring[wave][issued % P][0],
                                                     16, lane * 16, 0, 0, STREAM);
            ++issued;
            if (++c_p == TILE_PAGES[c_m]) {
                c_p = 0;
                c_t += W;
                settle();
            }
        };
        settle();
        constexpr int G = 4;   // pages consumed per wait: every tile is a multiple of 4 pages
        static_assert(P % G == 0 && P >= 2 * G, "whole groups in the ring");
        for (int k = 0; k < P - G; ++k) issue();

        unsigned check = 0, alu = lane;
        int j = 0;
        for (int layer = 0; layer < LAYERS; ++layer) {
            #pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int ph = layer * NM + m;
                if (wave < TILES_PER_CU[m]) {
                    if (SYNC)
                        while (ds_load(&ready) < ph) __builtin_amdgcn_s_sleep(1);
                    const unsigned short* x = act[ph & 1];
                    int n_out = 0;
                    for (int t = wave; t < TILES_PER_CU[m]; t += W, ++n_out) {
                        unsigned acc = 0;
                        for (int p = 0; p < TILE_PAGES[m]; p += G, j += G) {
                            #pragma unroll
                            for (int g = 0; g < G; ++g) issue();
                            if (issued == j + P) asm volatile("s_waitcnt vmcnt(%0)" ::"n"(P - G) : "memory");
                            else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                            u32x4 w0, w1, w2, w3, a0, a1, a2, a3;
                            auto at = [&](int g) { return lds(x + (((p + g) * 64 + lane) * 8) % INPUT_SIZE[m]); };
                            asm volatile(
                                "ds_read_b128 %0, %8\n\tds_read_b128 %1, %9\n\tds_read_b128 %2, %10\n\tds_read_b128 %3, %11\n\t"
                                "ds_read_b128 %4, %12\n\tds_read_b128 %5, %13\n\tds_read_b128 %6, %14\n\tds_read_b128 %7, %15\n\t"
                                "s_waitcnt lgkmcnt(0)"
                                : "=&v"(w0), "=&v"(w1), "=&v"(w2), "=&v"(w3), "=&v"(a0), "=&v"(a1), "=&v"(a2), "=&v"(a3)
                                : "v"(lds(&ring[wave][j % P][lane])), "v"(lds(&ring[wave][(j + 1) % P][lane])),
                                  "v"(lds(&ring[wave][(j + 2) % P][lane])), "v"(lds(&ring[wave][(j + 3) % P][lane])),
                                  "v"(at(0)), "v"(at(1)), "v"(at(2)), "v"(at(3))
                                : "memory");
                            const u32x4 ws[G] = {w0, w1, w2, w3};
                            check ^= w0[0] ^ w0[1] ^ w0[2] ^ w0[3] ^ w1[0] ^ w1[1] ^ w1[2] ^ w1[3] ^
                                     w2[0] ^ w2[1] ^ w2[2] ^ w2[3] ^ w3[0] ^ w3[1] ^ w3[2] ^ w3[3];
                            acc ^= a0[0] ^ a1[1] ^ a2[2] ^ a3[3];
                            #pragma unroll
                            for (int q = 0; q < ALU * G; ++q) alu = alu * 1664525u + (ws[q % G][q & 3] >> (q & 7));
                        }
                        // the tile's 8 outputs: 1.0 (0x3C00) with one input bit flipped, never 0xFFFF
                        const unsigned v = 0x3C003C00u ^ (acc & 0x00010001u);
                        if (lane == 0) ds_store16(&outs[ph & 1][wave][n_out], u32x4{v, v, v, v});
                    }
                }
                if (lane == 0) ds_add(&done[ph & 1], 1);
            }
        }
        if (alu == 0x9e3779b9u) out[1] = 1;
        for (int o = 32; o > 0; o /= 2) check ^= __shfl_xor(check, o, 64);
        if (lane == 0) atomicXor(out, check);
        return;
    }

    // ---- sync wave --------------------------------------------------------------------------
    const auto vr = rsrc(vec);
    const auto xr = rsrc(g_xbuf);
    // Polls vec[from, from + COUNT) until no element is 0xFFFF, copying it into dst and, when
    // mirror >= 0, into this XCD's buffer at mirror. Lane l owns 16-byte chunks l, l + 64, ...;
    // every pending chunk is loaded before any is checked, so a poll round costs one round trip.
    auto fetch = [&](int from, auto count, unsigned short* dst, int mirror) {
        constexpr int COUNT = decltype(count)::value, CH = COUNT / 8 / 64;
        static_assert(COUNT % 512 == 0 && CH <= 32, "whole chunks per lane");
        unsigned pending = (1u << CH) - 1;
        while (__any(pending != 0)) {
            u32x4 v[CH];
            #pragma unroll
            for (int i = 0; i < CH; ++i)
                v[i] = (pending >> i & 1)
                           ? __builtin_amdgcn_raw_buffer_load_b128(vr, (from + (lane + 64 * i) * 8) * 2, 0, COHERENT | VOLATILE)
                           : u32x4{0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                if (!(pending >> i & 1)) continue;
                bool ok = true;
                #pragma unroll
                for (int q = 0; q < 4; ++q) ok &= (v[i][q] & 0xFFFFu) != 0xFFFFu && (v[i][q] >> 16) != 0xFFFFu;
                if (ok) {
                    if (dst) *reinterpret_cast<u32x4*>(dst + (lane + 64 * i) * 8) = v[i];
                    if (mirror >= 0) __builtin_amdgcn_raw_buffer_store_b128(v[i], xr, (mirror + (lane + 64 * i) * 8) * 2, 0, 0);
                    pending &= ~(1u << i);
                }
            }
            if (SLEEP && __any(pending != 0)) __builtin_amdgcn_s_sleep(SLEEP);   // back off: polls share the fabric
        }
    };
    // LEADER: the first workgroup on each XCD fetches from memory and republishes into an
    // XCD-private buffer, then raises a tagged flag; the other 31 read the flag and the data
    // through their shared L2 (sc0: past L1 only), so 8 workgroups, not 256, read memory.
    const int xcc = __builtin_amdgcn_s_getreg(20 | (3 << 11)) & 0xF;   // HW_REG_XCC_ID[3:0]
    const bool leader = blockIdx.x < 8;
    if (LEADER && lane == 0 && (int)(blockIdx.x % 8) != xcc) out[2] = 1;   // workgroups not dealt round-robin
    auto input = [&](int from, auto count, unsigned short* dst, int ph) {
        if (!LEADER) {
            fetch(from + (int)(blockIdx.x % REP) * COPY, count, dst, -1);   // this CU's copy
            return;
        }
        constexpr int COUNT = decltype(count)::value, CH = COUNT / 8 / 64;
        const unsigned tag = epoch * 256 + ph + 1;   // ph: 0..127 phase inputs, 128..255 attention stand-in
        const int base = (xcc * 256 + ph) * V_G, flag = 8 * 256 * V_G * 2 + (xcc * 256 + ph) * 4;   // bytes
        if (leader) {
            fetch(from, count, dst, base);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");   // the mirror stores have reached L2
            if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(tag, xr, flag, 0, 0);
        } else {
            // the asm keeps the loop: a loop with no side effect may be assumed to end, and
            // clang deleted it
            while (__builtin_amdgcn_raw_buffer_load_b32(xr, flag, 0, 1 | VOLATILE) != tag) asm volatile("" ::: "memory");
            if (dst) {
                u32x4 v[CH];
                #pragma unroll
                for (int i = 0; i < CH; ++i) v[i] = __builtin_amdgcn_raw_buffer_load_b128(xr, (base + (lane + 64 * i) * 8) * 2, 0, 1 | VOLATILE);
                #pragma unroll
                for (int i = 0; i < CH; ++i) *reinterpret_cast<u32x4*>(dst + (lane + 64 * i) * 8) = v[i];
            }
        }
    };
    auto publish = [&](int at, const uint4& v) {
        #pragma unroll
        for (int c = 0; c < REP; ++c)
            __builtin_amdgcn_raw_buffer_store_b128(u32x4{v.x, v.y, v.z, v.w}, vr, (at + c * COPY) * 2, 0, COHERENT);
    };
    for (int layer = 0; layer < LAYERS; ++layer) {
        #pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int ph = layer * NM + m;
            if (SYNC) {
                if (lane == 0 && ph >= 2)   // act[ph & 1] was last read in phase ph - 2
                    while (lds_relaxed(&done[ph & 1]) < W * (ph / 2)) {}
                __builtin_amdgcn_wave_barrier();
                if (m == 1) {   // attention stand-in: all of QKV out, then this CU's 16 outputs
                    input((layer + 1) * LAYER_VEC + OFF_QKV, std::integral_constant<int, V_QKV>{}, nullptr, 128 + ph);
                    if (lane < 2)
                        publish((layer + 1) * LAYER_VEC + OFF_ATT + blockIdx.x * 16 + lane * 8,
                                make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u));
                }
                const int slot = m == 0 ? layer : layer + 1;   // slot 0 holds the input h
                const int from = slot * LAYER_VEC + INPUT_OF[m];
                if (m == 3) input(from, std::integral_constant<int, V_G>{}, act[ph & 1], ph);
                else input(from, std::integral_constant<int, V_H>{}, act[ph & 1], ph);   // h, attention out and h2: 4096
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
                if (lane == 0) __hip_atomic_store(&ready, ph, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                if (g_stamps && lane == 0) g_stamps[(blockIdx.x * 128 + ph) * 2 + 0] = __builtin_amdgcn_s_memrealtime();
            }
            // every compute wave done with this phase: publish the CU's outputs. Tile t of this
            // CU is global tile blockIdx + 256 t and owns the 8 fp16 at 8 * that
            if (lane == 0)
                while (lds_relaxed(&done[ph & 1]) < W * (ph / 2 + 1)) {}
            __builtin_amdgcn_wave_barrier();
            if (g_stamps && lane == 0) g_stamps[(blockIdx.x * 128 + ph) * 2 + 1] = __builtin_amdgcn_s_memrealtime();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
            const int t = lane;
            if (t < TILES_PER_CU[m]) {
                const int tile = blockIdx.x + GRID * t;
                if (tile * 8 < OUTPUT_SIZE[m])
                    publish((layer + 1) * LAYER_VEC + OUTPUT_OF[m] + tile * 8, outs[ph & 1][t % W][t / W]);
            }
        }
    }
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
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    char* weights;
    unsigned short* vec;
    unsigned* out;
    const size_t vec_bytes = (size_t)MAX_REP * COPY * 2;
    CHECK(hipMalloc(&weights, BYTES));
    CHECK(hipMalloc(&vec, vec_bytes));
    CHECK(hipMalloc(&out, 64));
    unsigned short* xbuf;
    CHECK(hipMalloc(&xbuf, (size_t)8 * 256 * V_G * 2 + 8 * 256 * 4));
    CHECK(hipMemset(xbuf, 0, (size_t)8 * 256 * V_G * 2 + 8 * 256 * 4));
    CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_xbuf), &xbuf, sizeof xbuf));
    unsigned epoch = 0;
    fill<<<4096, 256>>>((unsigned*)weights, BYTES / 4);
    CHECK(hipMemset(out, 0, 64));
    reference<<<4096, 256>>>((const unsigned*)weights, BYTES / 4, out);
    unsigned expect;
    CHECK(hipMemcpy(&expect, out, 4, hipMemcpyDeviceToHost));

    auto reset = [&]() {   // every copy: sentinel, except the input h of slot 0
        CHECK(hipMemsetAsync(vec, 0xFF, vec_bytes));
        for (int c = 0; c < MAX_REP; ++c) CHECK(hipMemsetAsync(vec + (size_t)c * COPY, 0x00, LAYER_VEC * 2));
    };
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    auto run = [&](const char* name, auto kernel, int threads) {
        std::vector<float> ms;
        bool ok = true;
        for (int r = 0; r < 8; ++r) {
            CHECK(hipMemset(out, 0, 64));
            CHECK(hipEventRecord(a));   // the sentinel reset is part of every token
            reset();
            ++epoch;
            kernel<<<GRID, threads>>>(weights, vec, out, epoch);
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
        const float med = ms[ms.size() / 2];
        std::printf("%-30s %7.1f us  %5.2f TB/s  %s\n", name, med * 1e3, BYTES / (med * 1e-3) / 1e12,
                    ok ? "pages ok" : "PAGES WRONG");
    };
    // Where the hand-off time goes: one stamped run, phases of layers 1..30 by matrix.
    auto breakdown = [&](const char* name, auto kernel, int threads) {
        const size_t n = (size_t)GRID * 128 * 2;
        unsigned long long* d;
        CHECK(hipMalloc(&d, n * 8));
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_stamps), &d, sizeof d));
        for (int r = 0; r < 2; ++r) {
            reset();
            kernel<<<GRID, threads>>>(weights, vec, out, ++epoch);
        }
        CHECK(hipDeviceSynchronize());
        std::vector<unsigned long long> s(n);
        CHECK(hipMemcpy(s.data(), d, n * 8, hipMemcpyDeviceToHost));
        unsigned long long* zero = nullptr;
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_stamps), &zero, sizeof zero));
        CHECK(hipFree(d));
        auto at = [&](int cu, int ph, int k) { return (double)s[((size_t)cu * 128 + ph) * 2 + k] * 0.01; };   // us
        const char* names[NM] = {"QKV", "o_proj (after attention)", "gate/up", "down"};
        std::printf("%s\n  %-26s %9s %9s %11s %9s\n", name, "phase", "compute", "wait in", "after last", "skew");
        for (int m = 0; m < NM; ++m) {
            double compute = 0, wait = 0, after = 0, skew = 0;
            int count = 0;
            for (int layer = 1; layer < LAYERS - 1; ++layer, ++count) {
                const int ph = layer * NM + m;
                std::vector<double> c, w, prev_done, rdy;
                for (int cu = 0; cu < GRID; ++cu) {
                    c.push_back(at(cu, ph, 1) - at(cu, ph, 0));
                    w.push_back(at(cu, ph, 0) - at(cu, ph - 1, 1));
                    prev_done.push_back(at(cu, ph - 1, 1));
                    rdy.push_back(at(cu, ph, 0));
                }
                auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
                const double last = *std::max_element(prev_done.begin(), prev_done.end());
                compute += med(c);
                wait += med(w);
                after += med(rdy) - last;
                skew += last - med(prev_done);
            }
            std::printf("  %-26s %7.2f us %7.2f us %9.2f us %7.2f us\n", names[m], compute / count, wait / count,
                        after / count, skew / count);
        }
        {   // the latest CUs at the end of phase 41, against the median
            std::vector<std::pair<double, int>> d;
            for (int cu = 0; cu < GRID; ++cu) d.push_back({at(cu, 41, 1), cu});
            std::sort(d.begin(), d.end());
            const double medd = d[GRID / 2].first;
            std::printf("  phase 41 done, latest CUs:");
            for (int k = GRID - 1; k >= GRID - 4; --k) std::printf(" cu %d +%.2f us", d[k].second, d[k].first - medd);
            std::printf("; earliest cu %d %.2f us\n", d[0].second, d[0].first - medd);
        }
        {   // first phases of CU 0 and CU 8, relative to CU 8's first ready
            const double t0 = at(8, 0, 0);
            for (int cu : {0, 8}) {
                std::printf("  cu %d ready/done:", cu);
                for (int ph = 0; ph < 6; ++ph) std::printf(" %.1f/%.1f", at(cu, ph, 0) - t0, at(cu, ph, 1) - t0);
                std::printf(" ... ph 127 %.1f/%.1f\n", at(cu, 127, 0) - t0, at(cu, 127, 1) - t0);
            }
        }
    };
#define RUN(W, P, ALU, S) run("W=" #W " P=" #P " alu " #ALU " sync " #S, mailbox<W, P, ALU, S>, (W + 1) * 64);
    RUN(8, 12, 0, false)
    RUN(8, 12, 0, true)
    run("no loads, sync false", mailbox<8, 12, 0, false, true>, 9 * 64);
    run("no loads, sync true", mailbox<8, 12, 0, true, true>, 9 * 64);
    breakdown("no loads, sync true", mailbox<8, 12, 0, true, true>, 9 * 64);
    run("no loads, sync, 8 copies", mailbox<8, 12, 0, true, true, 0, false, 8>, 9 * 64);
    breakdown("no loads, sync, 8 copies", mailbox<8, 12, 0, true, true, 0, false, 8>, 9 * 64);
    run("W=8 P=12 sync, 8 copies", mailbox<8, 12, 0, true, false, 0, false, 8>, 9 * 64);
    run("W=8 P=12 alu 16 sync, 8 copies", mailbox<8, 12, 16, true, false, 0, false, 8>, 9 * 64);
    breakdown("W=8 P=12 sync, 8 copies", mailbox<8, 12, 0, true, false, 0, false, 8>, 9 * 64);
    return 0;
}
