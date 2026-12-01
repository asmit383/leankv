#!/usr/bin/env bash
# One-shot AMD Instinct run (MI300X = gfx942, MI350X = gfx950): build every
# standalone kernel for the GPU in this box and run its benchmark + correctness
# check. The CUDA sources are translated with hipify-perl at build time, so the
# .cu files stay the single source; sparse_gemv_hip.cpp is the native HIP port.
#
# The int4 / fused benchmarks print "% bw" against the L4's 300 GB/s — ignore
# that column here and read time/call and GB/s.
set -e
cd "$(dirname "$0")"
ROCM=${ROCM_PATH:-/opt/rocm}

if ! command -v hipcc >/dev/null; then
  echo "hipcc not found — this box needs ROCm."
  exit 1
fi
ARCH=${ARCH:-$("$ROCM/bin/offload-arch")}

echo "=== GPU ==="
rocm-smi --showproductname 2>/dev/null | grep -i "card series" || true
echo "offload arch: $ARCH"

mkdir -p build
build_cu() {   # build_cu <name>: hipify <name>.cu and compile it for $ARCH
  "$ROCM/bin/hipify-perl" "$1.cu" > "build/$1.hip.cpp" 2>/dev/null
  hipcc -O3 -w --offload-arch="$ARCH" "build/$1.hip.cpp" -o "build/$1"
}

echo -e "\n=== build ==="
hipcc -O3 -w --offload-arch="$ARCH" sparse_gemv_hip.cpp -o build/sparse_gemv_hip
for k in sparse_gemv sparse_gemv_v2 fused_gate_up sparse_int4_gemv sparse_int4_gemv_lop3; do
  build_cu "$k"
done
echo "built"

echo -e "\n=== fp16, native HIP port: bandwidth ceiling (16384x16384) ==="
for s in 0.0 0.4 0.6; do ./build/sparse_gemv_hip --sparsity "$s"; echo; done

echo "=== fp16, Mistral MLP shape (14336x4096) ==="
for s in 0.0 0.4; do ./build/sparse_gemv --sparsity "$s"; echo; done

echo "=== fp16 VEC=16 variant (16384x16384, 40%) ==="
./build/sparse_gemv_v2 --N 16384 --K 16384 --sparsity 0.4

echo -e "\n=== fused gate+up (SwiGLU) ==="
./build/fused_gate_up

echo -e "\n=== fused sparse-int4 (14336x4096) ==="
for s in 0.0 0.4 0.6; do ./build/sparse_int4_gemv --sparsity "$s"; echo; done

echo "=== int4 unpack: naive vs bit-trick ==="
./build/sparse_int4_gemv_lop3

echo -e "\nDone. Terminate the instance when finished — it bills until deleted."
