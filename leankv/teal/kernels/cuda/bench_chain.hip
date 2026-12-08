// bench_chain.hip — every phase of 32 Mistral-7B layers in ONE ordinary launch, ordered by
// block index instead of by kernel boundaries or grid barriers.
//
// Blocks are laid out phase after phase: per layer QKV (768 tiles of 16 KB), attention (32
// heads), o_proj (512 x 16 KB), gate/up (1792 x 32 KB), down (3584 x 8 KB) = 3.49 GB. A
// block first loads its weight tile into registers (nontemporal), then waits until the
// previous phase's counter says every producer block has finished, reads its input vector
// with coherent loads, computes (stand-in ALU), stores its output and bumps its phase's
// counter. A block only waits on blocks with lower indices, which the hardware dispatches
// first, so the launch cannot deadlock however few blocks fit at once; and the weight loads
// of every resident block are in flight while earlier phases finish, which is what kernel
// boundaries prevent. The xor of every weight word read is checked against a plain reduction.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_chain.hip -o bench_chain && ./bench_chain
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

constexpr int LAYERS = 32, THREADS = 128, PHASES = 5;
// per phase: blocks, weight bytes per block, input fp16 elements read per block
constexpr int BLOCKS[PHASES] = {768, 32, 512, 1792, 3584};
constexpr int TILE[PHASES] = {16384, 0, 16384, 32768, 8192};
constexpr int INPUT[PHASES] = {4096, 6144, 4096, 4096, 2048};
constexpr int PER_LAYER = 768 + 32 + 512 + 1792 + 3584;   // 6688 blocks
constexpr long long W_OFFSET[PHASES] = {0, 12582912, 12582912, 20971520, 79691776};
constexpr long long LAYER_BYTES = 109051904, BYTES = LAYERS * LAYER_BYTES;
constexpr int STREAM = 2, COHERENT = 1 | 16;
constexpr unsigned VOLATILE = 1u << 31;

using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, 0x7fffffff, 0x00020000);
}

// Completion of a phase, without a hot spot: a producer block adds 1 to one of 64
// sub-counters (its tile % 64, each on its own 128-byte line); the producer that completes a
// sub-counter adds 1 to the phase's second-level counter; the one that completes that writes
// the phase's done flag in R copies 4 KB apart; a waiting block polls copy blockIdx % R.
// Counts and flags carry the launch number (epoch), so nothing is reset between tokens.
constexpr int SUB = 64, R = 16;
constexpr int SUB_REGION = SUB * 32 + 32;   // words per phase: sub-counter lines, then level 2
constexpr int FLAG_BASE = LAYERS * PHASES * SUB_REGION, FLAG_STRIDE = 1024;
template <int ALU, bool WAIT, bool READ>
__global__ void __launch_bounds__(THREADS) chain(const char* weights, unsigned* counters, const unsigned short* act,
                                                 unsigned* out, unsigned* checks, unsigned epoch) {
    const int layer = blockIdx.x / PER_LAYER;
    int rest = blockIdx.x % PER_LAYER, phase = 0;
    while (rest >= BLOCKS[phase]) rest -= BLOCKS[phase++];
    const int tile = rest, tid = threadIdx.x;

    // 1. this block's weights, before any wait
    constexpr int MAX_V = 32768 / THREADS / 16;   // 16 x 16 B per thread for a 32 KB tile
    u32x4 w[MAX_V];
    const int nv = TILE[phase] / THREADS / 16;
    const char* base = weights + layer * LAYER_BYTES + W_OFFSET[phase] + (long long)tile * TILE[phase];
    const auto wr = rsrc(base);
    #pragma unroll
    for (int i = 0; i < MAX_V; ++i)
        w[i] = i < nv ? __builtin_amdgcn_raw_buffer_load_b128(wr, (i * THREADS + tid) * 16, 0, STREAM) : u32x4{0, 0, 0, 0};

    // 2. wait for the previous phase's done flag
    if (WAIT && !(layer == 0 && phase == 0)) {
        const int prev = layer * PHASES + phase - 1;   // phase 0 waits for the previous layer's down
        unsigned* flag = counters + FLAG_BASE + (prev * R + blockIdx.x % R) * FLAG_STRIDE;
        if (tid == 0)
            while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < epoch) __builtin_amdgcn_s_sleep(1);
        __syncthreads();
    }
    // 3. the input vector (coherent: written in this launch by other XCDs)
    unsigned x = 0;
    if (READ) {
        const auto ar = rsrc(act);
        for (int c = tid; c < INPUT[phase] / 8; c += THREADS) {
            const auto v = __builtin_amdgcn_raw_buffer_load_b128(ar, c * 16, 0, COHERENT | VOLATILE);
            x ^= v[0] ^ v[3];
        }
    }
    // 4. stand-in arithmetic
    unsigned check = 0, alu = tid ^ x;
    #pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        if (i < nv) {
            check ^= w[i][0] ^ w[i][1] ^ w[i][2] ^ w[i][3];
            #pragma unroll
            for (int q = 0; q < ALU; ++q) alu = alu * 1664525u + (w[i][q & 3] >> (q & 7));
        }
    }
    if (alu == 0x9e3779b9u) out[1] = 1;
    for (int o = 32; o > 0; o /= 2) check ^= __shfl_xor(check, o, 64);
    if (tid % 64 == 0) checks[blockIdx.x * 2 + tid / 64] = check;   // reduced on the host
    // 5. done: every wave's stores are acknowledged, then the two-level count
    __syncthreads();
    if (tid == 0) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        const int me = layer * PHASES + phase, k = tile % SUB, blocks = BLOCKS[phase];
        const unsigned in_sub = blocks / SUB + (k < blocks % SUB), subs = blocks < SUB ? blocks : SUB;
        unsigned* region = counters + me * SUB_REGION;
        // relaxed: a release would write back the whole L2
        if (__hip_atomic_fetch_add(region + k * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1 == epoch * in_sub &&
            __hip_atomic_fetch_add(region + SUB * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1 == epoch * subs) {
            for (int r = 0; r < R; ++r)
                __hip_atomic_store(counters + FLAG_BASE + (me * R + r) * FLAG_STRIDE, epoch, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// One tile per block and nothing else: how fast do many short blocks stream?
template <int NV>
__global__ void __launch_bounds__(THREADS) plain(const char* weights, unsigned* checks) {
    const auto wr = rsrc(weights + (long long)blockIdx.x * NV * THREADS * 16);
    u32x4 w[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) w[i] = __builtin_amdgcn_raw_buffer_load_b128(wr, (i * THREADS + threadIdx.x) * 16, 0, STREAM);
    unsigned check = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i) check ^= w[i][0] ^ w[i][1] ^ w[i][2] ^ w[i][3];
    for (int o = 32; o > 0; o /= 2) check ^= __shfl_xor(check, o, 64);
    if (threadIdx.x % 64 == 0) checks[blockIdx.x * 2 + threadIdx.x / 64] = check;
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
    unsigned *counters, *out;
    unsigned short* act;
    CHECK(hipMalloc(&weights, BYTES));
    const size_t counter_bytes = ((size_t)FLAG_BASE + (size_t)LAYERS * PHASES * R * FLAG_STRIDE) * 4;
    CHECK(hipMalloc(&counters, counter_bytes));
    CHECK(hipMemset(counters, 0, counter_bytes));   // once: counts and flags carry the epoch
    unsigned epoch = 0;
    unsigned* checks;
    CHECK(hipMalloc(&checks, BYTES / (4 * THREADS * 16) * 8));   // two words per block of the smallest plain tile
    std::vector<unsigned> host_checks(LAYERS * PER_LAYER * 2);
    CHECK(hipMalloc(&act, 65536));
    CHECK(hipMemset(act, 0x3c, 65536));
    CHECK(hipMalloc(&out, 64));
    fill<<<4096, 256>>>((unsigned*)weights, BYTES / 4);
    CHECK(hipMemset(out, 0, 64));
    reference<<<4096, 256>>>((const unsigned*)weights, BYTES / 4, out);
    unsigned expect;
    CHECK(hipMemcpy(&expect, out, 4, hipMemcpyDeviceToHost));
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    auto run = [&](const char* name, auto kernel) {
        std::vector<float> ms;
        bool ok = true;
        for (int r = 0; r < 8; ++r) {
            CHECK(hipMemset(out, 0, 64));
            CHECK(hipEventRecord(a));   // the counter reset is part of every token
            kernel<<<LAYERS * PER_LAYER, THREADS>>>(weights, counters, act, out, checks, ++epoch);
            CHECK(hipEventRecord(b));
            CHECK(hipEventSynchronize(b));
            float t;
            CHECK(hipEventElapsedTime(&t, a, b));
            CHECK(hipMemcpy(host_checks.data(), checks, host_checks.size() * 4, hipMemcpyDeviceToHost));
            unsigned got = 0;
            for (unsigned c : host_checks) got ^= c;
            ok &= got == expect;
            if (r) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[ms.size() / 2];
        std::printf("%-34s %7.1f us  %5.2f TB/s  %5.1f us per layer  %s\n", name, med * 1e3, BYTES / (med * 1e-3) / 1e12,
                    med * 1e3 / LAYERS, ok ? "weights ok" : "WEIGHTS WRONG");
    };
    for (int nv : {4, 8, 16}) {
        const int blocks = (int)(BYTES / (nv * THREADS * 16));
        std::vector<float> ms;
        for (int r = 0; r < 6; ++r) {
            CHECK(hipEventRecord(a));
            if (nv == 4) plain<4><<<blocks, THREADS>>>(weights, checks);
            if (nv == 8) plain<8><<<blocks, THREADS>>>(weights, checks);
            if (nv == 16) plain<16><<<blocks, THREADS>>>(weights, checks);
            CHECK(hipEventRecord(b));
            CHECK(hipEventSynchronize(b));
            float t;
            CHECK(hipEventElapsedTime(&t, a, b));
            if (r) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("plain: %6d blocks of %2d KB        %7.1f us  %5.2f TB/s\n", blocks, nv * 2, ms[ms.size() / 2] * 1e3,
                    BYTES / (ms[ms.size() / 2] * 1e-3) / 1e12);
    }
    run("no waits, no reads", chain<0, false, false>);
    run("no waits, reads", chain<0, false, true>);
    run("waits, no reads", chain<0, true, false>);
    run("waits and reads", chain<0, true, true>);
    run("waits and reads, alu 16", chain<16, true, true>);
    run("waits and reads, alu 32", chain<32, true, true>);
    return 0;
}
