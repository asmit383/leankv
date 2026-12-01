#!/usr/bin/env bash
# End-to-end Mistral-7B batch-1 decode on an AMD Instinct box — the same ladder as
# the L4 runs (dense -> int4 unfused -> fused -> split-K -> graph -> calibrated
# sparsity), then perplexity, the in-model correctness check and one chat turn.
# Run setup_amd.sh first and activate its venv. One log per step in ./logs_amd/.
#
#   BLOCKK=64 ./run_amd_e2e.sh     # split-K tile for the graph runs (default 128, the L4 setting)
cd "$(dirname "$0")"
M=${MODEL:-mistralai/Mistral-7B-v0.3}
MI=${MODEL_INSTRUCT:-mistralai/Mistral-7B-Instruct-v0.3}
BK=${BLOCKK:-128}
mkdir -p logs_amd

step() {   # step <name> <command...>: run, keep the full log, print the result lines
  local n=$1; shift
  echo "=== $n: $*"
  "$@" > "logs_amd/$n.log" 2>&1 || echo "FAILED (exit $?) — see logs_amd/$n.log"
  grep -E "tok/s|speedup|correctness|text:|^dense:|^fused:|fp16|int4|cos|argmax|saved|range" "logs_amd/$n.log" | cut -c1-200
}

step int4_unfused      python bench_int4_forward.py --model "$M" --ntok 128
step fused_bk512       python bench_int4_fused.py --model "$M"
step fused_lop3_bk128  python bench_int4_fused.py --model "$M" --ext sparse_int4_ext_lop3 --blockk 128
step graph_bk$BK       python bench_int4_fused_graph.py --model "$M" --blockk "$BK"
step graph_bk${BK}_s40 python bench_int4_fused_graph.py --model "$M" --blockk "$BK" --thresholds thresholds.json
step graph_bk${BK}_s50 python bench_int4_fused_graph.py --model "$M" --blockk "$BK" --thresholds thresholds50.json

step ppl_s40           python ppl.py --model "$M" --thresholds thresholds.json
step ppl_s50           python ppl.py --model "$M" --thresholds thresholds50.json
step calib_instruct    python calibrate_simple.py --model "$MI" --sparsity 0.40 --out logs_amd/thresholds_instruct.json
step ppl_instruct_s40  python ppl.py --model "$MI" --thresholds logs_amd/thresholds_instruct.json

step forward_test      python forward_test.py
step chat_once         bash -c "echo 'Explain in three sentences why batch-1 LLM decode is memory-bound.' | python chat.py --once --blockk $BK --thresholds logs_amd/thresholds_instruct.json"
tail -4 logs_amd/chat_once.log | cut -c1-400
