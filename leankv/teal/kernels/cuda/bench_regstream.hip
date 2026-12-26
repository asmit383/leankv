// bench_regstream.hip -- can weights prefetched into registers hide the hand-offs of a decode layer?
//
// A go/no-go probe for a persistent MI350X decode kernel, not a decode kernel: the weight volume,
// the W4A8 arithmetic and the chain of dependent hand-offs of one Mistral-7B layer, x 32 layers in
// one launch, without the real activations, scales, attention arithmetic, residuals or lm_head.
//
// A CU has 512 KB of vector registers, about one layer's share of the int4 weights (462 KB here).
// 256 workgroups of 8 waves, up to 256 registers each.  Waves 0-6 each own 66 pages of 1 KB per
// layer (7 QKV, 5 o_proj, 54 FFN) and keep the next K of them in registers; page j lives in slot
// j % K.  They refill D pages in flight at a time and look at the hand-off gate every C pages, so
// the stream runs under the hand-offs: the registers QKV and o_proj free take FFN pages, and only
// 66 - K pages are still missing when the FFN starts.  Wave 7 does every hand-off and loads no weight.
// (Separate attention and FFN waves, 2 + 5, took 29.8 us per layer: the FFN phase was 10.6 us, two
// of its waves shared a SIMD and 33 of 77 pages were still to be loaded.)
// Per layer: QKV, local, local, o_proj, cross, FFN, local, cross; local = an 8 KB vector exchanged by
// the 32 workgroups of one XCD through its L2, cross = by all 256 past every L2 (bench_handoff.hip).
//
// Checks: every hand-off word, and the sum of all weight nibbles consumed against a plain kernel.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_regstream.hip -o bench_regstream && ./bench_regstream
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

constexpr int GRID = 256, LAYERS = 32, PAGE = 1024, WORDS = 2048, COPIES = 4;
constexpr int C_WAVES = 7, P_QKV = 7, P_A = P_QKV + 5, P_L = P_A + 54;   // pages per compute wave and layer
constexpr int CU_PAGES = C_WAVES * P_L;   // 462
constexpr size_t LAYER_BYTES = (size_t)GRID * CU_PAGES * PAGE, BYTES = LAYERS * LAYER_BYTES;
constexpr int NT = 2, COHERENT = 1 | 16;
constexpr int POLL_ALL = (int)(COHERENT | (1u << 31)), POLL_XCD = (int)(1 | (1u << 31));
constexpr unsigned SENTINEL = 0xFFFFFFFFu;
constexpr unsigned long long DEADLINE = 100000000;   // 1 s of the 100 MHz clock: give up, do not hang
using u32x4 = __attribute__((ext_vector_type(4))) unsigned;
struct Local { static constexpr bool value = false; };   // hand-off inside an XCD
struct Cross { static constexpr bool value = true; };    // across all eight

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ int lread(int* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
// Low nibbles are offset binary, high nibbles two's complement: masked in place a high nibble is
// 16 x its value as a signed byte, so its sum needs one shift per page instead of one per word.
__device__ __forceinline__ int page_dot(const u32x4& w, const u32x4& a, const u32x4& b) {
    int lo = 0, hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo = __builtin_amdgcn_sdot4((int)(w[k] & 0x0F0F0F0Fu), (int)a[k], lo, false);
        hi = __builtin_amdgcn_sdot4((int)(w[k] & 0xF0F0F0F0u), (int)b[k], hi, false);
    }
    return lo + (hi >> 4);
}

template <int K, int D, int EVERY, bool STREAM, bool HOPS>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2)))
layers(const char* weights, unsigned* bufs, unsigned long long* nibbles, unsigned* errors) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(D >= 1 && D < 40 && K >= P_L - K && K + P_A <= P_L, "every late page reuses a freed register");
    __shared__ __attribute__((aligned(16))) unsigned act[WORDS];
    __shared__ int go, done_a, done_f;
    __shared__ char whole_cu[84 * 1024];   // one workgroup per CU
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    unsigned ones = 0x01010101u;
    asm volatile("" : "+v"(ones));
    for (int i = threadIdx.x; i < WORDS; i += 512) act[i] = ones;
    if (threadIdx.x == 0) {
        go = HOPS ? 0 : (1 << 30);
        done_a = done_f = 0;
        *(volatile char*)&whole_cu[blockIdx.x] = 0;
    }
    __syncthreads();   // the only workgroup barrier
    const unsigned long long start = __builtin_amdgcn_s_memrealtime();
    auto late = [&]() { return __builtin_amdgcn_s_memrealtime() - start > DEADLINE; };
    auto wait_for = [&](int* word, int value) {
        while (lread(word) < value) {
            if (late()) { if (lane == 0) atomicOr(errors + 1, 1u); break; }
        }
    };

    if (wave < C_WAVES) {   // ---- compute waves ----
        unsigned long long total = 0;
        int sum = 0;
        float keep = 0.f;
        u32x4 a[4];
        auto stage = [&]() {   // this lane's activations: two pages' worth
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<const volatile u32x4*>(&act[(4 * lane + 256 * i) % WORDS]);
        };
        auto use = [&](const u32x4& w, int j) {
            const int d = page_dot(w, a[2 * (j & 1)], a[2 * (j & 1) + 1]);
            sum += d;
            keep = fmaf((float)d, 0.5f, keep);
        };
        for (int l = 0; l < LAYERS; ++l) {
            const auto r = rsrc(weights + l * LAYER_BYTES + ((size_t)blockIdx.x * CU_PAGES + wave * P_L) * PAGE);
            auto load = [&](int j) { return __builtin_amdgcn_raw_buffer_load_b128(r, lane * 16, j * PAGE, NT); };
            auto finished = [&](int* counter) {
                // a real kernel publishes results here, so the arithmetic must be over: without this
                // the compiler may move it behind the signal
                asm volatile("" : "+v"(sum), "+v"(keep) :: "memory");
                __builtin_amdgcn_wave_barrier();
                if (lane == 0) __hip_atomic_fetch_add(counter, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            };
            u32x4 w[K];
            int phase = 0;   // of this layer: 0 QKV next, 1 o_proj next, 2 FFN next
            auto qkv = [&]() {
                stage();
                if (STREAM)
#pragma unroll
                    for (int j = 0; j < P_QKV; ++j) use(w[j], j);
                finished(&done_a);
                phase = 1;
            };
            auto o_proj = [&]() {
                stage();
                if (STREAM)
#pragma unroll
                    for (int j = P_QKV; j < P_A; ++j) use(w[j], j);
                finished(&done_a);
                phase = 2;
            };
            if (STREAM)
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(D - 1) : "memory");
                    w[j] = load(j);
                    if (j >= P_A && (j - P_A) % EVERY == 0 && phase < 2) {
                        const int gate = __builtin_amdgcn_readfirstlane(lread(&go));
                        if (phase == 0) { if (gate >= 3 * l + 1) qkv(); }
                        else if (gate >= 3 * l + 2) o_proj();
                    }
                }
            if (phase == 0) { wait_for(&go, 3 * l + 1); qkv(); }
            if (phase == 1) { wait_for(&go, 3 * l + 2); o_proj(); }
            if (STREAM)
#pragma unroll
                for (int j = K; j < K + P_A; ++j) {   // FFN pages into the registers just freed
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(D - 1) : "memory");
                    w[j - K] = load(j);
                }
            wait_for(&go, 3 * l + 3);
            stage();
            if (STREAM)
#pragma unroll
                for (int j = P_A; j < P_L; ++j) {
                    use(w[j % K], j);
                    if (j + K < P_L) w[j % K] = load(j + K);   // the last pages; nobody waits on a hand-off now
                }
            finished(&done_f);
            total += (unsigned long long)(long long)sum;
            sum = 0;
        }
        if (keep == -1.f) total = 0;   // keeps the scaled accumulation alive
        atomicAdd(nibbles, total);
        return;
    }

    // ---- wave 7: the hand-offs ----
    if (!HOPS) return;
    unsigned bad = 0;
    int rounds[2] = {0, 0};
    unsigned segment[16] = {};   // 10 ns ticks per kind of segment: [0, 8) layers 1.., [8, 16) layer 0
    int row = 8;
    unsigned long long last = start;
    auto lap = [&](int k) {
        const unsigned long long now = __builtin_amdgcn_s_memrealtime();
        segment[row + k] += (unsigned)(now - last);
        last = now;
    };
    auto hop = [&](auto cross) {
        constexpr bool C = decltype(cross)::value;
        constexpr int OWN = C ? 8 : 64, ST = C ? COHERENT : 0, LD = C ? POLL_ALL : POLL_XCD;
        const int k = rounds[C]++, mine = (C ? blockIdx.x : blockIdx.x / 8) * OWN;
        const auto b = rsrc(bufs + (C ? 8 : blockIdx.x % 8) * COPIES * WORDS);
        if (lane < OWN / 4) {
            const unsigned i = k * WORDS + mine + lane * 4;
            __builtin_amdgcn_raw_buffer_store_b128(u32x4{i, i + 1, i + 2, i + 3}, b, ((k & 3) * WORDS + mine + lane * 4) * 4, 0, ST);
        }
        u32x4 v[8];
        for (bool wait = true; wait;) {
            asm volatile("" ::: "memory");   // or clang hoists the loads out of the loop
#pragma unroll
            for (int j = 0; j < 8; ++j)
                v[j] = __builtin_amdgcn_raw_buffer_load_b128(b, ((k & 3) * WORDS + 256 * j + 4 * lane) * 4, 0, LD);
            wait = false;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                wait |= v[j][0] == SENTINEL || v[j][1] == SENTINEL || v[j][2] == SENTINEL || v[j][3] == SENTINEL;
            if (wait && late()) { atomicOr(errors + 1, 2u); break; }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) bad += v[j][c] != (unsigned)(k * WORDS + 256 * j + 4 * lane + c);
            *reinterpret_cast<volatile u32x4*>(&act[256 * j + 4 * lane]) = u32x4{ones, ones, ones, ones};   // staging
        }
        __builtin_amdgcn_wave_barrier();
        // everybody has published round k, so everybody is done reading round k - 2
        if (lane < OWN / 4)
            __builtin_amdgcn_raw_buffer_store_b128(u32x4{SENTINEL, SENTINEL, SENTINEL, SENTINEL}, b,
                                                   (((k + 2) & 3) * WORDS + mine + lane * 4) * 4, 0, ST);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };
    auto release = [&](int value) {
        if (lane == 0) __hip_atomic_store(&go, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    };
    for (int l = 0; l < LAYERS; ++l) {
        release(3 * l + 1);
        wait_for(&done_a, C_WAVES * (2 * l + 1));   // QKV
        lap(0);
        hop(Local{});                               // q, k, v
        lap(1);
        hop(Local{});                               // attention output
        lap(2);
        release(3 * l + 2);
        wait_for(&done_a, C_WAVES * (2 * l + 2));   // o_proj
        lap(3);
        hop(Cross{});                               // h after attention
        lap(4);
        release(3 * l + 3);
        wait_for(&done_f, C_WAVES * (l + 1));       // gate/up, down
        lap(5);
        hop(Local{});                               // the XCD's sum of the down partials
        lap(6);
        hop(Cross{});                               // h
        lap(7);
        row = 0;
    }
    if (lane < 16) errors[2 + blockIdx.x * 16 + lane] = segment[lane];
    if (bad) atomicAdd(errors, bad);
#endif
}

__global__ void fill(unsigned* w, size_t words) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
        w[i] = (unsigned)i * 2654435761u ^ (unsigned)(i >> 7);
}
__global__ void count(const unsigned* w, size_t words, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
        for (int n = 0; n < 4; ++n) {
            const int byte = (int)(signed char)(w[i] >> (8 * n));
            s += (unsigned long long)(long long)((byte & 15) + (byte >> 4));   // low unsigned, high signed
        }
    atomicAdd(out, s);
}

unsigned* g_bufs;
char* g_w;
unsigned long long *g_nibbles, g_expected;
unsigned* g_errors;

template <int K, int D, int C, bool STREAM, bool HOPS>
void run(const char* name) {
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    std::vector<double> us;
    unsigned wrong = 0, timeouts = 0;
    bool sums = true;
    for (int i = 0; i < 41; ++i) {
        CHECK(hipMemset(g_bufs, 0xFF, (size_t)9 * COPIES * WORDS * 4));
        CHECK(hipMemset(g_nibbles, 0, 8));
        CHECK(hipMemset(g_errors, 0, 8));
        CHECK(hipEventRecord(a));
        layers<K, D, C, STREAM, HOPS><<<GRID, 512>>>(g_w, g_bufs, g_nibbles, g_errors);
        CHECK(hipEventRecord(b));
        CHECK(hipEventSynchronize(b));
        float ms;
        CHECK(hipEventElapsedTime(&ms, a, b));
        unsigned err[2];
        unsigned long long n;
        CHECK(hipMemcpy(err, g_errors, 8, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(&n, g_nibbles, 8, hipMemcpyDeviceToHost));
        wrong += err[0];
        timeouts |= err[1];
        if (STREAM) sums &= n == g_expected;
        us.push_back(ms * 1e3 / LAYERS);
        if (timeouts) break;
    }
    std::sort(us.begin(), us.end());
    const double m = us[us.size() / 2];
    std::printf("%-22s K %2d D %2d C %2d  median %6.2f us/layer  best %6.2f  %5.2f TB/s   wrong words %u, weight sum %s%s\n", name, K, D, C, m,
                us[0], STREAM ? LAYER_BYTES / (m * 1e-6) / 1e12 : 0.0, wrong, sums ? "ok" : "WRONG", timeouts ? "  TIMED OUT" : "");
    if (HOPS) {
        std::vector<unsigned> t(2 + GRID * 16);
        CHECK(hipMemcpy(t.data(), g_errors, t.size() * 4, hipMemcpyDeviceToHost));
        const char* names[8] = {"QKV", "local", "local", "o_proj", "cross", "FFN", "local", "cross"};
        for (int row = 0; row < 16; row += 8) {   // medians over the workgroups, last run
            double all = 0;
            std::printf("    %s", row ? "layer 0:    " : "other layers:");
            for (int k = 0; k < 8; ++k) {
                std::vector<unsigned> v(GRID);
                for (int g = 0; g < GRID; ++g) v[g] = t[2 + g * 16 + row + k];
                std::nth_element(v.begin(), v.begin() + GRID / 2, v.end());
                const double us_k = v[GRID / 2] * 0.01 / (row ? 1 : LAYERS - 1);
                all += us_k;
                std::printf(" %s %.2f", names[k], us_k);
            }
            std::printf("  = %.2f us\n", all);
        }
    }
    std::fflush(stdout);
}

int main() {
    CHECK(hipMalloc(&g_w, BYTES));
    CHECK(hipMalloc(&g_bufs, (size_t)9 * COPIES * WORDS * 4));   // one ring per XCD, one for all
    CHECK(hipMalloc(&g_nibbles, 8));
    CHECK(hipMalloc(&g_errors, (2 + GRID * 16) * 4));
    fill<<<2048, 256>>>((unsigned*)g_w, BYTES / 4);
    CHECK(hipMemset(g_nibbles, 0, 8));
    count<<<2048, 256>>>((unsigned*)g_w, BYTES / 4, g_nibbles);
    CHECK(hipMemcpy(&g_expected, g_nibbles, 8, hipMemcpyDeviceToHost));
    std::printf("%.2f GB of weights in %d layers\n", BYTES / 1e9, LAYERS);
    // K = 50 spills to scratch (70 us per layer): check private_segment_fixed_size is 0
    run<44, 3, 4, true, false>("warm-up");
    run<44, 3, 4, false, true>("hand-offs alone");
    run<44, 3, 4, true, false>("stream + W4A8 alone");
    run<44, 8, 4, true, false>("stream + W4A8 alone");
    run<36, 3, 4, true, true>("the layer");
    run<40, 3, 4, true, true>("the layer");
    run<44, 2, 4, true, true>("the layer");
    run<44, 3, 4, true, true>("the layer");
    run<44, 4, 4, true, true>("the layer");
    run<44, 6, 4, true, true>("the layer");
    run<44, 3, 2, true, true>("the layer");
    run<44, 3, 8, true, true>("the layer");
    run<46, 3, 4, true, true>("the layer");
    return 0;
}
