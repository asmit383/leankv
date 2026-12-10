// bench_twosync.hip — go/no-go probe for the two-sync decode layout on MI350X.
//
// The layout (docs/1400-tps.md §10): the 256 CUs are 8 XCDs x 32 ranks; XCD x owns KV head x
// and its four query heads. Per layer:
//   A  QKV of the XCD's heads (48 KB of weights per CU), attention, o_proj over the XCD's
//      512 attention outputs (32 KB per CU, rank r owns outputs 128 r .. 128 r + 127);
//      QKV -> attention -> o_proj are two hops inside the XCD (shared L2).
//   G1 rank r adds the eight XCDs' o_proj partials of its 128 outputs to the residual (one
//      cross-XCD hop) and the XCD gathers h2 from its L2 (one hop).
//   B  ranks 0..27 of every XCD (224 CUs, 64 FFN channels each) run gate/up and down on their
//      channels (384 KB per CU) and leave a 4096-wide partial of the down projection.
//   G2 inside the XCD rank r sums the 28 partials of its 128 outputs (one hop), across XCDs
//      adds the eight XCD sums and h2 (one hop), and the XCD gathers h (one hop).
// So two cross-XCD hand-offs per layer instead of five grid-wide ones.
//
// Each workgroup is W compute waves and one sync wave. A compute wave streams its own
// weight pages (1 KB) into a private R-page shared-memory ring with buffer_load_lds, R - 2
// pages ahead, across phase and layer boundaries (weights never wait for activations), and
// consumes two pages at a time with the W4A8 inner loop (masked nibbles, v_dot4) against the
// activation vector in shared memory. It issues no other global access, so its vmcnt only
// counts its pages. The sync wave issues no weight loads, so its polls are not queued behind
// them; it publishes and gathers every hand-off. Hand-off values are multiples of 0.25 small
// enough to be exact in fp32, so the final residual is checked exactly against the host; the
// xor of every weight word consumed is checked against a plain reduction.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_twosync.hip -o bench_twosync && ./bench_twosync
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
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

constexpr int GRID = 256, XCDS = 8, RANKS = 32, MLP_RANKS = 28, LAYERS = 32, PAGE = 1024, HID = 4096;
constexpr int SLICE = HID / RANKS;                    // 128 outputs per rank
constexpr int P_QKV = 48, P_O = 32, P_MLP = 384;      // weight pages (KB) per CU per layer
constexpr long long A_BYTES = (long long)GRID * (P_QKV + P_O) * PAGE;               // 20,971,520
constexpr long long B_BYTES = (long long)XCDS * MLP_RANKS * P_MLP * PAGE;           // 88,080,384
constexpr long long LAYER_BYTES = A_BYTES + B_BYTES, BYTES = LAYERS * LAYER_BYTES;  // 3.49 GB
constexpr int STREAM = 2, GLOBAL = 1 | 16;           // nt; sc0 sc1: past every L2
constexpr unsigned VOLATILE = 1u << 31;
constexpr long long DEADLINE = 200000000;
#ifndef FLAGS_ATOMIC
#define FLAGS_ATOMIC 0
#endif             // 2 s of the 100 MHz clock: give up instead of hanging

// sync buffer layout (32-bit words); flags sit on their own 128-byte lines
constexpr int F_QKV = 0, F_ATT = 1, F_H2 = 2, F_PART = 3, F_H = 4, G_O = 5, G_S = 6, NFLAGS = 7;
constexpr long long FLAGS = 0;                                     // [NFLAGS][GRID] x 32 words
constexpr long long XO = FLAGS + (long long)NFLAGS * GRID * 32;    // o_proj partials [XCDS][HID]
constexpr long long XS = XO + XCDS * HID;                          // XCD sums of the FFN [XCDS][HID]
constexpr long long XH2 = XS + XCDS * HID;                         // per-XCD copy of h2 [XCDS][HID]
constexpr long long XH = XH2 + XCDS * HID;                         // per-XCD copy of h [XCDS][HID]
constexpr long long XPART = XH + XCDS * HID;                       // FFN partials [XCDS][RANKS][HID]
constexpr long long SYNC_WORDS = XPART + (long long)XCDS * RANKS * HID;

using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
__constant__ int g_rot;   // XCD of workgroup 0
__device__ unsigned long long* g_stamps;   // [GRID][LAYERS][16] sync-wave timestamps when set
#define STAMP(k) do { if (g_stamps && lane == 0) g_stamps[((long long)blockIdx.x * LAYERS + layer) * 16 + (k)] = __builtin_amdgcn_s_memrealtime(); } while (0)
using f32x4 = __attribute__((ext_vector_type(4))) float;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ unsigned lds(const void* p) {
    return (unsigned)(uintptr_t)(__attribute__((address_space(3))) const void*)p;
}
// Compute waves touch shared memory only through inline asm: the compiler puts s_waitcnt
// vmcnt(0) before any shared-memory access it sees after a buffer_load_lds.
__device__ __forceinline__ int ds_load(const int* p) {
    int v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(lds(p)) : "memory");
    return v;
}
__device__ __forceinline__ void ds_add(int* p, int v) {
    asm volatile("ds_add_u32 %0, %1\n\ts_waitcnt lgkmcnt(0)" ::"v"(lds(p)), "v"(v) : "memory");
}
__device__ __forceinline__ void ds_store16(void* p, u32x4 v) {
    asm volatile("ds_write_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" ::"v"(lds(p)), "v"(v) : "memory");
}
__device__ __forceinline__ int lds_relaxed(int* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ void lds_set(int* p, int v) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__device__ __forceinline__ bool late(long long start) {
    return (long long)__builtin_amdgcn_s_memrealtime() - start > DEADLINE;
}

// The exact hand-off values (multiples of 0.25) of layer l: XCD y's o_proj partial of output
// i, and FFN rank (x, q)'s down partial of output i. The host repeats them.
__host__ __device__ inline float o_value(int y, int i, int l) { return (float)((y * 131 + i * 7 + l * 3) % 13) * 0.25f; }
__host__ __device__ inline float p_value(int x, int q, int i, int l) { return (float)((x * 29 + q * 11 + i * 5 + l) % 11) * 0.25f; }

struct alignas(16) Shared {
    float act[HID];    // h during A, h2 during B (the compute waves' activations)
    float part[HID];   // this CU's FFN partial
    int go_a, go_o, go_b, done_qkv, done_o, done_b;
};

// LOCAL: cache bits for loads and stores shared inside an XCD (sc1: device scope, served by the
// XCD's L2); the host picks 16 when every workgroup b sits on XCD b % 8, else 17.
template <int W, int R, int ALU, bool WEIGHTS, bool SYNC, bool MATH, int LOCAL>
__global__ void __launch_bounds__(576) twosync(const char* weights, unsigned* sync, float* out,
                                                        unsigned* checks, unsigned epoch) {
#if defined(__HIP_DEVICE_COMPILE__)   // the body uses device-only builtins; the host only needs the stub
    static_assert(R >= 4 && R % 2 == 0 && R <= 62, "whole page pairs; vmcnt holds 63");
    static_assert(P_QKV % (2 * W) == 0 && P_O % (2 * W) == 0 && P_MLP % (2 * W) == 0, "pairs per wave");
    __shared__ uint4 ring[W][R][64];
    __shared__ Shared sh;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    // workgroups are dealt to XCDs round robin, starting at XCD `rot` (measured on the host)
    const int x = (blockIdx.x + g_rot) % XCDS, r = blockIdx.x / XCDS;
    const bool ffn = r < MLP_RANKS;
    const long long start = __builtin_amdgcn_s_memrealtime();
    for (int i = threadIdx.x; i < HID; i += blockDim.x) sh.act[i] = 0.f;
    if (threadIdx.x == 0) {
        sh.go_a = sh.go_o = sh.go_b = SYNC ? 0 : (1 << 30);
        sh.done_qkv = sh.done_o = sh.done_b = 0;
        const int xcc = __builtin_amdgcn_s_getreg(20 | (15 << 11)) & 0xF;   // HW_REG_XCC_ID
        if (xcc != x) atomicOr(checks + 1, 1u);
    }
    __syncthreads();   // the only workgroup barrier

    if (wave < W) {   // ---- compute wave ----------------------------------------------------
        // its pages, per layer: QKV pages wave, wave + W, ..., then o_proj, then (FFN ranks) FFN
        const int n_qkv = P_QKV / W, n_o = P_O / W, n_ffn = ffn ? P_MLP / W : 0, per_layer = n_qkv + n_o + n_ffn;
        const int total = WEIGHTS ? LAYERS * per_layer : 0;
        int c_layer = 0, c_k = 0, issued = 0;   // cursor of the next page to issue
        auto address = [&](int layer, int k) {   // k: this wave's k-th page of the layer
            const char* base = weights + layer * LAYER_BYTES;
            if (k < n_qkv) return base + ((long long)blockIdx.x * (P_QKV + P_O) + wave + W * k) * PAGE;
            if (k < n_qkv + n_o) return base + ((long long)blockIdx.x * (P_QKV + P_O) + P_QKV + wave + W * (k - n_qkv)) * PAGE;
            return base + A_BYTES + ((long long)(x * MLP_RANKS + r) * P_MLP + wave + W * (k - n_qkv - n_o)) * PAGE;
        };
        auto issue = [&]() {
            if (issued >= total) return;
            __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc(address(c_layer, c_k)),
                                                     (__attribute__((address_space(3))) void*)&ring[wave][issued % R][0],
                                                     16, lane * 16, 0, 0, STREAM);
            ++issued;
            if (++c_k == per_layer) { c_k = 0; ++c_layer; }
        };
        for (int k = 0; k < R - 2; ++k) issue();

        unsigned check = 0, alu = lane;
        int acc[8] = {};
        int j = 0;   // pages consumed
        // consume: pairs of pages, software-pipelined: the shared-memory reads of pair p are
        // issued before the arithmetic of pair p - 1, so their latency overlaps it.
        u32x4 cur[4], nxt[4];   // w0, w1, a0, a1
        auto read_pair = [&](int at_page, u32x4 (&r)[4]) {   // issues the reads, no wait
            const int at = ((at_page * 64 + lane) * 4) % HID;
            asm volatile("ds_read_b128 %0, %4\n\tds_read_b128 %1, %5\n\tds_read_b128 %2, %6\n\tds_read_b128 %3, %7"
                         : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3])
                         : "v"(lds(&ring[wave][at_page % R][lane])), "v"(lds(&ring[wave][(at_page + 1) % R][lane])),
                           "v"(lds(&sh.act[at])), "v"(lds(&sh.act[(at + 2048) % HID])) : "memory");
        };
        auto land = [&](u32x4 (&r)[4]) {   // the reads of r have arrived
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r[0]), "+v"(r[1]), "+v"(r[2]), "+v"(r[3]) :: "memory");
        };
        auto math = [&](const u32x4 (&r)[4]) {
            check ^= r[0][0] ^ r[0][1] ^ r[0][2] ^ r[0][3] ^ r[1][0] ^ r[1][1] ^ r[1][2] ^ r[1][3];
            if (MATH) {   // the W4A8 inner loop: two v_dot4 per weight word
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc[2 * k] = __builtin_amdgcn_sdot4((int)(r[h][k] & 0x0F0F0F0Fu), (int)r[2 + h][k], acc[2 * k], false);
                        acc[2 * k + 1] = __builtin_amdgcn_sdot4((int)((r[h][k] >> 4) & 0x0F0F0F0Fu), (int)r[2 + h][(k + 1) & 3],
                                                                acc[2 * k + 1], false);
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < ALU; ++q) alu = alu * 1664525u + (r[0][q & 3] >> (q & 7));
        };
        auto wait_pages = [&]() {   // pages j, j + 1 have landed (after issuing two more)
            issue();
            issue();
            if (issued == j + R) asm volatile("s_waitcnt vmcnt(%0)" ::"n"(R - 2) : "memory");
            else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        };
        auto consume = [&](int pairs) {
            if (pairs == 0) return;
            wait_pages();
            read_pair(j, cur);
            j += 2;
            for (int p = 1; p < pairs; ++p, j += 2) {
                wait_pages();
                read_pair(j, nxt);
                land(cur);   // waits for both; cur's reads were issued earlier
                math(cur);
                #pragma unroll
                for (int k = 0; k < 4; ++k) cur[k] = nxt[k];
            }
            land(cur);
            math(cur);
        };
        auto wait_go = [&](int* flag, int value) {
            while (ds_load(flag) < value) {
                if (late(start)) { atomicOr(checks + 1, 2u); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        };
        for (int layer = 0; layer < LAYERS; ++layer) {
            wait_go(&sh.go_a, layer + 1);
            if (WEIGHTS) consume(n_qkv / 2);
            if (lane == 0) ds_add(&sh.done_qkv, 1);
            wait_go(&sh.go_o, layer + 1);
            if (WEIGHTS) consume(n_o / 2);
            if (lane == 0) ds_add(&sh.done_o, 1);
            if (ffn) {
                wait_go(&sh.go_b, layer + 1);
                if (WEIGHTS) consume(n_ffn / 2);
                // this wave's share of the CU's down partial (values the host repeats; the
                // accumulators only keep the arithmetic alive)
                const float keep = (acc[0] + acc[3] + acc[6] == 0x7fffffff) ? 1.f : 0.f;
                constexpr int SHARE = HID / W;
                for (int i = lane * 4; i < SHARE; i += 256) {
                    const int o = wave * SHARE + i;
                    const u32x4 v = {__float_as_uint(p_value(x, r, o, layer) + keep), __float_as_uint(p_value(x, r, o + 1, layer)),
                                     __float_as_uint(p_value(x, r, o + 2, layer)), __float_as_uint(p_value(x, r, o + 3, layer))};
                    ds_store16(&sh.part[o], v);
                }
                if (lane == 0) ds_add(&sh.done_b, 1);
            }
        }
        if (alu == 0x9e3779b9u) out[HID] = 1.f;
        for (int o = 32; o > 0; o /= 2) check ^= __shfl_xor(check, o, 64);
        if (lane == 0) checks[2 + blockIdx.x * W + wave] = check;
        return;
    }

    // ---- sync wave: every hand-off ----------------------------------------------------------
    if (!SYNC) return;
    const auto sr = rsrc(sync);
    auto flag_word = [](int kind, int cu) { return (int)(FLAGS + ((long long)kind * GRID + cu) * 32); };
    // FLAGS_ATOMIC: flags through relaxed agent-scope atomics (the 0.35 us ping-pong of
    // bench_barrier.hip) and a deadline check every 1024 polls; else sc1 / sc0 sc1 buffer
    // accesses with a deadline check every poll.
    auto set_flag = [&](int kind, unsigned tag, bool global) {   // after this wave's payload stores
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
            if (FLAGS_ATOMIC) __hip_atomic_store(sync + flag_word(kind, blockIdx.x), tag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            else if (global) __builtin_amdgcn_raw_buffer_store_b32(tag, sr, flag_word(kind, blockIdx.x) * 4, 0, GLOBAL);
            else __builtin_amdgcn_raw_buffer_store_b32(tag, sr, flag_word(kind, blockIdx.x) * 4, 0, LOCAL);
        }
    };
    // Waits until flag `kind` of every CU in `cus` (lane l polls cus(l) for l < n) is >= tag.
    auto wait_flags = [&](int kind, unsigned tag, int n, auto cu_of, bool global) {
        bool ok = lane >= n;
        for (int round = 0; !__all(ok); ++round) {
            if (!ok) {
                const int word = flag_word(kind, cu_of(lane));
                unsigned v;
                if (FLAGS_ATOMIC) v = __hip_atomic_load(sync + word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                else v = global ? __builtin_amdgcn_raw_buffer_load_b32(sr, word * 4, 0, GLOBAL | VOLATILE)
                                : __builtin_amdgcn_raw_buffer_load_b32(sr, word * 4, 0, LOCAL | VOLATILE);
                ok = (int)(v - tag) >= 0;
            }
            if ((!FLAGS_ATOMIC || (round & 1023) == 1023) && late(start)) { if (lane == 0) atomicOr(checks + 1, 4u); break; }
            asm volatile("" ::: "memory");
        }
    };
    auto in_xcd = [&](int rank) { return rank * XCDS + (x - g_rot + XCDS) % XCDS; };   // CU of rank `rank` in this XCD
    auto same_rank = [&](int xcd) { return r * XCDS + (xcd - g_rot + XCDS) % XCDS; };  // CU of this rank in XCD `xcd`
    auto load4 = [&](long long word, bool global) {
        return global ? __builtin_amdgcn_raw_buffer_load_b128(sr, (int)(word * 4), 0, GLOBAL | VOLATILE)
                      : __builtin_amdgcn_raw_buffer_load_b128(sr, (int)(word * 4), 0, LOCAL | VOLATILE);
    };
    auto store4 = [&](u32x4 v, long long word, bool global) {
        if (global) __builtin_amdgcn_raw_buffer_store_b128(v, sr, (int)(word * 4), 0, GLOBAL);
        else __builtin_amdgcn_raw_buffer_store_b128(v, sr, (int)(word * 4), 0, LOCAL);
    };
    // XCD-wide gather of a 4096 vector from this XCD's copy at `buffer` into sh.act
    auto gather = [&](long long buffer, int kind, unsigned tag) {
        wait_flags(kind, tag, RANKS, in_xcd, false);
        constexpr int BATCH = 8;   // loads in flight per lane; more spills the kernel at 3 waves per SIMD
        for (int k0 = 0; k0 < HID / 4 / 64; k0 += BATCH) {
            u32x4 v[BATCH];
            #pragma unroll
            for (int k = 0; k < BATCH; ++k) v[k] = load4(buffer + (long long)x * HID + ((k0 + k) * 64 + lane) * 4, false);
            #pragma unroll
            for (int k = 0; k < BATCH; ++k) *reinterpret_cast<u32x4*>(&sh.act[((k0 + k) * 64 + lane) * 4]) = v[k];
        }
    };
    auto wait_done = [&](int* counter, int value) {
        if (lane == 0)
            while (lds_relaxed(counter) < value) {
                if (late(start)) { atomicOr(checks + 1, 8u); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    };
    const int o0 = r * SLICE + lane * 4;   // lanes 0..31: this rank's slice, four outputs each
    for (int layer = 0; layer < LAYERS; ++layer) {
        const unsigned tag = epoch * 64 + layer + 1;
        const float dep = sh.act[(layer * 97) % HID] < -1e30f ? 1.f : 0.f;   // keeps the chain on h
        if (lane == 0) lds_set(&sh.go_a, layer + 1);
        STAMP(0);
        // ---- A: QKV -> attention -> o_proj, two hops inside the XCD
        wait_done(&sh.done_qkv, W * (layer + 1));
        STAMP(1);
        set_flag(F_QKV, tag, false);
        wait_flags(F_QKV, tag, RANKS, in_xcd, false);
        STAMP(2);
        set_flag(F_ATT, tag, false);
        wait_flags(F_ATT, tag, RANKS, in_xcd, false);
        STAMP(3);
        if (lane == 0) lds_set(&sh.go_o, layer + 1);
        wait_done(&sh.done_o, W * (layer + 1));
        STAMP(4);
        // ---- G1: o_proj partial of this XCD for the rank's 128 outputs, then h2
        if (lane < SLICE / 4) {
            const u32x4 v = {__float_as_uint(o_value(x, o0, layer) + dep), __float_as_uint(o_value(x, o0 + 1, layer)),
                             __float_as_uint(o_value(x, o0 + 2, layer)), __float_as_uint(o_value(x, o0 + 3, layer))};
            store4(v, XO + (long long)x * HID + o0, true);
        }
        set_flag(G_O, tag, true);
        wait_flags(G_O, tag, XCDS, same_rank, true);
        STAMP(5);
        if (lane < SLICE / 4) {
            u32x4 v[XCDS];
            #pragma unroll
            for (int y = 0; y < XCDS; ++y) v[y] = load4(XO + (long long)y * HID + o0, true);
            f32x4 h2 = *reinterpret_cast<f32x4*>(&sh.act[o0]);
            f32x4 s = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int y = 0; y < XCDS; ++y) s += __builtin_bit_cast(f32x4, v[y]);
            h2 += s;
            store4(__builtin_bit_cast(u32x4, h2), XH2 + (long long)x * HID + o0, false);
        }
        set_flag(F_H2, tag, false);
        STAMP(6);
        gather(XH2, F_H2, tag);
        STAMP(7);
        // ---- B: the FFN ranks' gate/up and down
        if (ffn) {
            lds_set(&sh.go_b, layer + 1);
            wait_done(&sh.done_b, W * (layer + 1));
            STAMP(8);
            #pragma unroll
            for (int k = 0; k < HID / 4 / 64; ++k)
                store4(*reinterpret_cast<u32x4*>(&sh.part[(k * 64 + lane) * 4]),
                       XPART + ((long long)x * RANKS + r) * HID + (k * 64 + lane) * 4, false);
            set_flag(F_PART, tag, false);
        }
        // ---- G2: the XCD's 28 partials of the rank's outputs, then the eight XCD sums and h2
        wait_flags(F_PART, tag, MLP_RANKS, in_xcd, false);
        STAMP(9);
        if (lane < SLICE / 4) {
            constexpr int BATCH = 7;   // partials in flight per lane, summed in rank order
            f32x4 s = {0.f, 0.f, 0.f, 0.f};
            for (int q0 = 0; q0 < MLP_RANKS; q0 += BATCH) {
                u32x4 v[BATCH];
                #pragma unroll
                for (int q = 0; q < BATCH; ++q) v[q] = load4(XPART + ((long long)x * RANKS + q0 + q) * HID + o0, false);
                #pragma unroll
                for (int q = 0; q < BATCH; ++q) s += __builtin_bit_cast(f32x4, v[q]);
            }
            store4(__builtin_bit_cast(u32x4, s), XS + (long long)x * HID + o0, true);
        }
        set_flag(G_S, tag, true);
        STAMP(10);
        wait_flags(G_S, tag, XCDS, same_rank, true);
        STAMP(11);
        if (lane < SLICE / 4) {
            u32x4 v[XCDS];
            #pragma unroll
            for (int y = 0; y < XCDS; ++y) v[y] = load4(XS + (long long)y * HID + o0, true);
            f32x4 h = *reinterpret_cast<f32x4*>(&sh.act[o0]);   // h2
            f32x4 s = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int y = 0; y < XCDS; ++y) s += __builtin_bit_cast(f32x4, v[y]);
            h += s;
            store4(__builtin_bit_cast(u32x4, h), XH + (long long)x * HID + o0, false);
        }
        set_flag(F_H, tag, false);
        STAMP(12);
        gather(XH, F_H, tag);
        STAMP(13);
    }
    if (blockIdx.x == 0)
        for (int i = lane; i < HID; i += 64) out[i] = sh.act[i];
#endif
}

__global__ void fill(unsigned* p, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (unsigned)(i * 2654435761u) ^ (unsigned)(i >> 7);
}

__global__ void reference(const unsigned* p, size_t n, unsigned* out) {
    unsigned v = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) v ^= p[i];
    for (int o = 32; o > 0; o /= 2) v ^= __shfl_xor(v, o, 64);
    if (threadIdx.x % 64 == 0) atomicXor(out, v);
}

__global__ void where(int* xcc) {
    if (threadIdx.x == 0) xcc[blockIdx.x] = __builtin_amdgcn_s_getreg(20 | (15 << 11)) & 0xF;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s, %d CUs\n", prop.gcnArchName, prop.multiProcessorCount);
    if (prop.multiProcessorCount < GRID) {
        std::printf("needs %d CUs: every workgroup must be resident\n", GRID);
        return 1;
    }
    // is workgroup b on XCD b % 8? Then hand-offs inside an XCD can be served by its L2
    int* d_xcc;
    CHECK(hipMalloc(&d_xcc, GRID * 4));
    bool dealt = true;
    int rot = 0;
    for (int t = 0; t < 5; ++t) {
        where<<<GRID, 9 * 64>>>(d_xcc);
        int h_xcc[GRID];
        CHECK(hipMemcpy(h_xcc, d_xcc, GRID * 4, hipMemcpyDeviceToHost));
        for (int b = 0; b < GRID; ++b) dealt &= h_xcc[b] == (b + h_xcc[0]) % XCDS;
        rot = h_xcc[0];
    }
    CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_rot), &rot, sizeof rot));
    std::printf("workgroup b on XCD (b + %d) %% 8: %s; hand-offs inside an XCD use %s\n", rot, dealt ? "yes" : "NO",
                dealt ? "sc1 (L2)" : "sc0 sc1 (memory)");

    char* weights;
    unsigned *sync, *checks;
    float* out;
    CHECK(hipMalloc(&weights, BYTES));
    CHECK(hipMalloc(&sync, SYNC_WORDS * 4));
    CHECK(hipMemset(sync, 0, SYNC_WORDS * 4));   // once: flags carry the launch number
    CHECK(hipMalloc(&out, (HID + 1) * 4));
    CHECK(hipMalloc(&checks, (2 + GRID * 16) * 4));
    fill<<<4096, 256>>>((unsigned*)weights, BYTES / 4);
    CHECK(hipMemset(checks, 0, 4));
    reference<<<4096, 256>>>((const unsigned*)weights, BYTES / 4, checks);
    unsigned expect_xor;
    CHECK(hipMemcpy(&expect_xor, checks, 4, hipMemcpyDeviceToHost));

    // the residual after 32 layers, exactly
    std::vector<double> h(HID, 0.0);
    for (int l = 0; l < LAYERS; ++l)
        for (int i = 0; i < HID; ++i) {
            for (int y = 0; y < XCDS; ++y) h[i] += o_value(y, i, l);
            for (int y = 0; y < XCDS; ++y)
                for (int q = 0; q < MLP_RANKS; ++q) h[i] += p_value(y, q, i, l);
        }

    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    unsigned epoch = 0;
    auto run = [&](const char* name, auto launch, int waves, bool weights_on, bool sync_on) {
        std::vector<float> ms;
        bool ok = true;
        unsigned errors = 0;
        for (int rep = 0; rep < 6; ++rep) {
            CHECK(hipMemset(checks, 0, (2 + GRID * 16) * 4));
            CHECK(hipEventRecord(a));
            ++epoch;
            launch(dim3(GRID), dim3((waves + 1) * 64), weights, sync, out, checks, epoch);
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(b));
            CHECK(hipEventSynchronize(b));
            float t;
            CHECK(hipEventElapsedTime(&t, a, b));
            std::vector<unsigned> c(2 + GRID * waves);
            CHECK(hipMemcpy(c.data(), checks, c.size() * 4, hipMemcpyDeviceToHost));
            errors |= c[1];
            if (weights_on) {
                unsigned x = 0;
                for (size_t k = 2; k < c.size(); ++k) x ^= c[k];
                ok &= x == expect_xor;
            }
            if (sync_on) {
                std::vector<float> got(HID);
                CHECK(hipMemcpy(got.data(), out, HID * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < HID; ++i) ok &= got[i] == (float)h[i];
            }
            if (rep) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[ms.size() / 2] * 1e3f;
        std::printf("%-44s %7.1f us  %5.1f us/layer  %5.2f TB/s  %s%s%s%s%s\n", name, med, med / LAYERS,
                    weights_on ? BYTES / (med * 1e-6) / 1e12 : 0.0, ok ? "ok" : "WRONG",
                    errors & 1 ? " [workgroup not on XCD b%8]" : "", errors & 2 ? " [compute timed out]" : "",
                    errors & 4 ? " [flag timed out]" : "", errors & 8 ? " [done timed out]" : "");
    };
    run("8 waves, ring 12: hand-offs alone", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 0, false, true, false, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 0, false, true, false, 17><<<g, b>>>(w, sy, o, c, e); }, 8, false, true);
    run("8 waves, ring 12: stream alone", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 0, true, false, false, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 0, true, false, false, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, false);
    run("8 waves, ring 12: stream + W4A8 loop", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 0, true, false, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 0, true, false, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, false);
    run("8 waves, ring 12: stream + W4A8 + alu 16", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 16, true, false, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 16, true, false, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, false);
    run("8 waves, ring 12: the design", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 0, true, true, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 0, true, true, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, true);
    run("8 waves, ring 12: the design, alu 16", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 12, 16, true, true, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 12, 16, true, true, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, true);
    run("8 waves, ring 14: stream alone", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 14, 0, true, false, false, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 14, 0, true, false, false, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, false);
    run("8 waves, ring 14: stream + W4A8 loop", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 14, 0, true, false, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 14, 0, true, false, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, false);
    run("8 waves, ring 14: the design", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<8, 14, 0, true, true, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<8, 14, 0, true, true, true, 17><<<g, b>>>(w, sy, o, c, e); }, 8, true, true);
    run("4 waves, ring 28: 4 waves: stream + W4A8", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<4, 28, 0, true, false, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<4, 28, 0, true, false, true, 17><<<g, b>>>(w, sy, o, c, e); }, 4, true, false);
    run("4 waves, ring 28: 4 waves: the design", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<4, 28, 0, true, true, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<4, 28, 0, true, true, true, 17><<<g, b>>>(w, sy, o, c, e); }, 4, true, true);
    run("4 waves, ring 24: 4 waves: stream + W4A8", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<4, 24, 0, true, false, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<4, 24, 0, true, false, true, 17><<<g, b>>>(w, sy, o, c, e); }, 4, true, false);
    run("4 waves, ring 24: 4 waves: the design", [&](dim3 g, dim3 b, const char* w, unsigned* sy, float* o, unsigned* c, unsigned e) { if (dealt) twosync<4, 24, 0, true, true, true, 16><<<g, b>>>(w, sy, o, c, e); else twosync<4, 24, 0, true, true, true, 17><<<g, b>>>(w, sy, o, c, e); }, 4, true, true);
    {   // where the hand-offs go: median over CUs and layers 1..30 of each step's duration
        unsigned long long* d;
        const size_t n = (size_t)GRID * LAYERS * 16;
        CHECK(hipMalloc(&d, n * 8));
        CHECK(hipMemset(d, 0, n * 8));
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_stamps), &d, sizeof d));
        for (int which = 0; which < 2; ++which) {
            ++epoch;
            if (which == 0) twosync<8, 12, 0, false, true, false, 16><<<GRID, 576>>>(weights, sync, out, checks, epoch);
            else twosync<8, 12, 0, true, true, true, 16><<<GRID, 576>>>(weights, sync, out, checks, epoch);
            CHECK(hipDeviceSynchronize());
            std::vector<unsigned long long> h(n);
            CHECK(hipMemcpy(h.data(), d, n * 8, hipMemcpyDeviceToHost));
            const char* names[14] = {"go A","QKV done","QKV hop","attention hop","o_proj done","G1 cross wait","h2 stored","h2 gathered","FFN done","partials wait","XCD sum stored","G2 cross wait","h stored","h gathered"};
            std::printf("%s, median us per layer by step:\n", which ? "the design" : "hand-offs alone");
            double sum = 0;
            for (int k = 1; k < 14; ++k) {
                std::vector<double> v;
                for (int cu = 0; cu < GRID; ++cu)
                    for (int l = 1; l < LAYERS - 1; ++l) {
                        const unsigned long long* t = &h[((size_t)cu * LAYERS + l) * 16];
                        if (t[k] && t[k - 1]) v.push_back((double)(t[k] - t[k - 1]) * 0.01);
                    }
                if (v.empty()) continue;
                std::sort(v.begin(), v.end());
                sum += v[v.size() / 2];
                std::printf("  %-16s %6.2f   (p90 %6.2f)\n", names[k], v[v.size() / 2], v[v.size() * 9 / 10]);
            }
            std::printf("  sum of medians   %6.2f\n", sum);
        }
        unsigned long long* zero = nullptr;
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_stamps), &zero, sizeof zero));
    }
    return 0;
}
