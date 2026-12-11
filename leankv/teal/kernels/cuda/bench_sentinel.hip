// bench_sentinel.hip — hand-off latency on MI350X: counter+threadfence vs
// sentinel-in-the-payload, in the shape Kog used (256 CUs, 2 KB published).
//
// Each of 256 workgroups publishes 8 bytes into a 2 KB buffer and then reads the
// whole buffer. The sentinel variant initializes the buffer to NaN and polls the
// data itself with device-scope atomics, so there is no separate flag and no
// __threadfence(). The counter variant is the naive arrival counter + fence.
//
// Reports max(end) - max(start) across the 256 workgroups, median over 200
// iterations, in microseconds. Also a "read only" baseline: every workgroup reads
// the buffer once, no publish and no poll.
//
//   hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_sentinel.hip -o bench_sentinel && ./bench_sentinel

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

constexpr int GRID = 256, THREADS = 64, WORDS = 512;
constexpr int SENTINEL = 0x7fc00000;   // NaN

// plain device-scope load/store (sc1), the primitive Kog uses for the sentinel
__device__ __forceinline__ int ld_sc1(const int* p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ void st_sc1(int* p, int v) { __builtin_nontemporal_store(v, p); }

__global__ void reset(int* buf, int* counter) {
    for (int i = threadIdx.x; i < WORDS; i += blockDim.x) buf[i] = SENTINEL;
    if (threadIdx.x == 0) *counter = 0;
}

__global__ void sentinel(int* buf, long long* start, long long* end) {
    if (threadIdx.x != 0) return;
    start[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    const int v = blockIdx.x + 1;
    st_sc1(&buf[blockIdx.x * 2], v);
    st_sc1(&buf[blockIdx.x * 2 + 1], v);
    int sum = 0;
    for (int i = 0; i < WORDS; ++i) {
        int x;
        do {
            x = ld_sc1(&buf[i]);
        } while (x == SENTINEL);
        sum += x;
    }
    end[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    if (sum == -1) buf[0] = 1;
}

__global__ void counter(int* buf, int* arrivals, long long* start, long long* end) {
    if (threadIdx.x != 0) return;
    start[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    const int v = blockIdx.x + 1;
    st_sc1(&buf[blockIdx.x * 2], v);
    st_sc1(&buf[blockIdx.x * 2 + 1], v);
    __threadfence();
    atomicAdd(arrivals, 1);
    while (atomicAdd(arrivals, 0) < GRID) {}
    int sum = 0;
    for (int i = 0; i < WORDS; ++i)
        sum += ld_sc1(&buf[i]);
    end[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    if (sum == -1) buf[0] = 1;
}

__global__ void read_only(int* buf, long long* start, long long* end) {
    if (threadIdx.x != 0) return;
    start[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    int sum = 0;
    for (int i = 0; i < WORDS; ++i)
        sum += ld_sc1(&buf[i]);
    end[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
    if (sum == -1) buf[0] = 1;
}

static double median_us(std::vector<long long>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2] * 1e-3;   // s_memrealtime is 100 MHz -> 10 ns ticks
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s, %d CUs\n", prop.gcnArchName, prop.multiProcessorCount);

    int *buf, *counter_buf;
    long long *start, *end;
    CHECK(hipMalloc(&buf, WORDS * sizeof(int)));
    CHECK(hipMalloc(&counter_buf, sizeof(int)));
    CHECK(hipMalloc(&start, GRID * sizeof(long long)));
    CHECK(hipMalloc(&end, GRID * sizeof(long long)));

    std::vector<long long> sv, cv, rv;
    long long hstart[GRID], hend[GRID];
    const int iters = 200;

    for (int it = 0; it < iters; ++it) {
        reset<<<1, 256>>>(buf, counter_buf);
        sentinel<<<GRID, THREADS>>>(buf, start, end);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(hstart, start, sizeof(hstart), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hend, end, sizeof(hend), hipMemcpyDeviceToHost));
        sv.push_back(*std::max_element(hend, hend + GRID) - *std::max_element(hstart, hstart + GRID));
    }
    for (int it = 0; it < iters; ++it) {
        reset<<<1, 256>>>(buf, counter_buf);
        counter<<<GRID, THREADS>>>(buf, counter_buf, start, end);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(hstart, start, sizeof(hstart), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hend, end, sizeof(hend), hipMemcpyDeviceToHost));
        cv.push_back(*std::max_element(hend, hend + GRID) - *std::max_element(hstart, hstart + GRID));
    }
    for (int it = 0; it < iters; ++it) {
        reset<<<1, 256>>>(buf, counter_buf);
        read_only<<<GRID, THREADS>>>(buf, start, end);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(hstart, start, sizeof(hstart), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hend, end, sizeof(hend), hipMemcpyDeviceToHost));
        rv.push_back(*std::max_element(hend, hend + GRID) - *std::max_element(hstart, hstart + GRID));
    }

    std::printf("read only, 256 CUs x 2 KB          %6.3f us\n", median_us(rv));
    std::printf("counter + threadfence              %6.3f us\n", median_us(cv));
    std::printf("sentinel in the payload (device)   %6.3f us\n", median_us(sv));

    CHECK(hipFree(buf));
    CHECK(hipFree(counter_buf));
    CHECK(hipFree(start));
    CHECK(hipFree(end));
    return 0;
}
