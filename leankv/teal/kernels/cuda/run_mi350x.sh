#!/usr/bin/env bash
# Everything one MI350X session measures, in one go, after setup_amd.sh: correctness of
# every decode kernel on gfx950, per-operator times, the one-launch layer kernel, then
# end-to-end tok/s, graph-vs-eager token match and 16-window perplexity for the production
# path and each candidate (split attention, GEMV heads). Full logs in logs_mi350x/, the
# result lines on stdout.
#
#   . "${VENV:-/root/venv}/bin/activate" && ./run_mi350x.sh
cd "$(dirname "$0")"
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/ext_run}
mkdir -p logs_mi350x

step() {   # step <name> <result-line regex> <command...>
  local name=$1 pattern=$2
  shift 2
  echo "=== $name: $*"
  "$@" > "logs_mi350x/$name.log" 2>&1 || echo "FAILED (exit $?), see logs_mi350x/$name.log"
  grep -E "$pattern" "logs_mi350x/$name.log" | cut -c1-240
}

TEST='ok |BAD|ALL OK|FAIL|PASS|worst|argmax|tokens|per layer'
step w4a8            "$TEST" python test_w4a8.py
step attention       "$TEST" python test_decode_attention.py
step attention_split "$TEST" python test_attention_split.py
step greedy_head     "$TEST" python test_decode_head.py
step head_gemv       "$TEST" python test_head_gemv.py --model mistralai/Mistral-7B-v0.3
step decode_layer    "$TEST" python test_decode_layer.py
step decode_layer_w4 "$TEST" python test_decode_layer.py --waves-per-eu 4
step ops             ' us ' python bench_decode_ops.py
step twosync         'TB/s|XCD|CUs' bash -c "hipcc -O3 --offload-arch=gfx950 -std=c++17 bench_twosync.hip -o build_twosync && ./build_twosync"

E2E='"latency"|"quality"|diverged|Error'
bench() { step "$1" "$E2E" python bench_sparsity_ablation.py --windows 16 --repeats 3 --modes int4 "${@:2}"; }
bench e2e_base
bench e2e_split4  --attention-splits 4
bench e2e_split8  --attention-splits 8
bench e2e_head16  --head fp16
bench e2e_head8   --head int8
bench e2e_both    --attention-splits 8 --head fp16
echo "Done. Terminate the instance: it bills until deleted."
