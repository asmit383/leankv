// bench_cu_rate.hip -- how fast can one MI350X compute unit stream weights when the others are idle?
//
// If a CU's rate does not rise when fewer CUs stream, a CU that spends time on something else
// (attention) can never catch up on its share of the weights, and shares have to be sized by time.
// N workgroups of 8 waves (one per CU) each read BYTES_CU of their own weights into registers in
// 1 KB pages, D pages in flight per wave, with the nt buffer loads of decode_stream_layer.cu.
// Time is each workgroup's own s_memrealtime (100 MHz), median over workgroups; the xor of all
// words read is compared with a plain kernel's.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_cu_rate.hip -o bench_cu_rate && ./bench_cu_rate
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t err_ = (x);                                                                \
        if (err_ != hipSuccess) {                                                             \
            std::printf("HIP error %s at line %d\n", hipGetErrorString(err_), __LINE__);      \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

constexpr int CUS = 256, WAVES = 8, PAGE = 1024, NT = 2;
constexpr int BURST = 16, BURSTS = 64;                            // pages per wave: 16 x 64 = 1 MB
constexpr size_t BYTES_CU = (size_t)WAVES * BURST * BURSTS * PAGE;   // 8 MB per CU
using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

// one workgroup per CU: more than half of a CU's shared memory
template <int D>
__global__ void __launch_bounds__(WAVES * 64) stream(const char* w, unsigned long long* ticks, unsigned* sums) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ char whole_cu[84 * 1024];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    if (threadIdx.x == 0) *(volatile char*)&whole_cu[blockIdx.x] = 0;
    __syncthreads();
    const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    unsigned x = 0;
    for (int b = 0; b < BURSTS; ++b) {
        const auto r = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<char*>(w + blockIdx.x * BYTES_CU + ((size_t)wave * BURSTS + b) * BURST * PAGE), 0, 0x7fffffff, 0x00020000);
        u32x4 v[BURST];
#pragma unroll
        for (int j = 0; j < BURST; ++j) {
            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(D - 1) : "memory");
            v[j] = __builtin_amdgcn_raw_buffer_load_b128(r, lane * 16, j * PAGE, NT);
        }
#pragma unroll
        for (int j = 0; j < BURST; ++j) x ^= v[j][0] ^ v[j][1] ^ v[j][2] ^ v[j][3];
    }
    asm volatile("" : "+v"(x) :: "memory");
    __syncthreads();
    if (threadIdx.x == 0) ticks[blockIdx.x] = __builtin_amdgcn_s_memrealtime() - t0;
    atomicXor(sums, x);
#endif
}
__global__ void fill(unsigned* w, size_t words) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
        w[i] = (unsigned)i * 2654435761u ^ (unsigned)(i >> 7);
}
__global__ void fold(const unsigned* w, size_t words, unsigned* out) {
    unsigned x = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) x ^= w[i];
    atomicXor(out, x);
}

template <int D>
void run(const char* w, unsigned long long* ticks, unsigned* sums, int cus) {
    CHECK(hipMemset(sums, 0, 4));
    fold<<<2048, 256>>>((const unsigned*)w, cus * BYTES_CU / 4, sums);
    unsigned want, got;
    CHECK(hipMemcpy(&want, sums, 4, hipMemcpyDeviceToHost));
    std::vector<double> us;
    bool ok = true;
    for (int i = 0; i < 31; ++i) {
        CHECK(hipMemset(sums, 0, 4));
        stream<D><<<cus, WAVES * 64>>>(w, ticks, sums);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(&got, sums, 4, hipMemcpyDeviceToHost));
        ok &= got == want;
        std::vector<unsigned long long> t(cus);
        CHECK(hipMemcpy(t.data(), ticks, cus * 8, hipMemcpyDeviceToHost));
        std::nth_element(t.begin(), t.begin() + cus / 2, t.end());
        us.push_back(t[cus / 2] * 0.01);
    }
    std::sort(us.begin(), us.end());
    const double m = us[us.size() / 2];
    std::printf("%4d CUs, %2d pages in flight per wave: %6.1f GB/s per CU, %5.2f TB/s in all   data %s\n", cus, D,
                BYTES_CU / m / 1e3, cus * BYTES_CU / m / 1e6, ok ? "ok" : "WRONG");
    std::fflush(stdout);
}

int main() {
    char* w;
    unsigned long long* ticks;
    unsigned* sums;
    CHECK(hipMalloc(&w, CUS * BYTES_CU));
    CHECK(hipMalloc(&ticks, CUS * 8));
    CHECK(hipMalloc(&sums, 4));
    fill<<<2048, 256>>>((unsigned*)w, CUS * BYTES_CU / 4);
    for (int i = 0; i < 3; ++i) run<4>(w, ticks, sums, 256);   // warm-up
    std::printf("---\n");
    for (int cus : {8, 32, 64, 128, 224, 256}) {
        run<2>(w, ticks, sums, cus);
        run<4>(w, ticks, sums, cus);
        run<16>(w, ticks, sums, cus);
    }
    return 0;
}
