#!/usr/bin/env bash
# End-to-end W4A8 decode on one MI350X (gfx950): a sustained warm-up, then the
# production harness, with the GPU clock sampled during the timed phase. The same
# script runs the baseline and every candidate:
#
#   ./run_e2e.sh                       # production baseline (int4)
#   ATTN_SPLITS=8 ./run_e2e.sh         # split attention
#   HEAD=fp16 ./run_e2e.sh             # GEMV lm_head, final RMSNorm fused
#   HEAD=int8 ./run_e2e.sh             # int8 GEMV lm_head
#   MONOKERNEL=1 ./run_e2e.sh          # attention inside the QKV launch
#
# Protocol: docs/e2e-protocol.md.  Results template: docs/e2e-results-template.md.
#
# Env:
#   ATTN_SPLITS   workgroups per attention head (default 1)
#   HEAD          fp16 | int8 | int4, empty = stock lm_head (default empty)
#   MONOKERNEL    1 = --fused-attention (requires ATTN_SPLITS=1)
#   WARMUP_S      sustained warm-up seconds (default 1.5, must be >= 1)
#   WINDOWS       16-window WikiText-2 ppl (default 16)
#   REPEATS       trials per prompt (default 3; median is reported)
#   MODES         harness modes (default int4)
#   CHECK         1 = run the token-match + ppl correctness gate (default 1)
#   CHECK_STEPS   greedy tokens compared per prompt (default 128)
#   PPL_MAX       ppl gate (default 10.617, the production reference)
#   MIN_CLOCK_MHZ fail below this median sclk (default 1500; 0 disables)
#   VENV          virtualenv to activate (default /root/venv)
#   TORCH_EXTENSIONS_DIR  extension build cache (default /root/ext_run)
set -euo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-/root/venv}
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "$VENV/bin/activate"
fi
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/ext_run}

WARMUP_S=${WARMUP_S:-1.5}
WINDOWS=${WINDOWS:-16}
REPEATS=${REPEATS:-3}
MODES=${MODES:-int4}
CHECK=${CHECK:-1}
CHECK_STEPS=${CHECK_STEPS:-128}
ATTN_SPLITS=${ATTN_SPLITS:-1}
HEAD=${HEAD:-}
MONOKERNEL=${MONOKERNEL:-0}
STREAM=${STREAM:-0}   # 1 = every layer as one decode_stream_layer.cu launch (--stream-layers)
PPL_MAX=${PPL_MAX:-10.617}
MIN_CLOCK_MHZ=${MIN_CLOCK_MHZ:-1500}

case "$MONOKERNEL" in
  1|true|TRUE|yes|on) MONO=1 ;;
  0|false|FALSE|no|off|"") MONO=0 ;;
  *) echo "MONOKERNEL must be 0/1 (got '$MONOKERNEL')" >&2; exit 2 ;;
esac
if [ "$MONO" = 1 ] && [ "$ATTN_SPLITS" != 1 ]; then
  echo "MONOKERNEL=1 requires ATTN_SPLITS=1: --fused-attention is only installed at one split" >&2
  exit 2
fi
if [ "$REPEATS" -lt 3 ] || [ "$WINDOWS" -lt 16 ]; then
  echo "WARNING: the protocol is 16 windows x >=3 repeats; this run is diagnostic only" >&2
fi
case "$MODES" in
  *" "*) echo "WARNING: multiple MODES; the clock median spans mode setup and is not a single-config measurement" >&2 ;;
esac

candidate_flags=()
if [ "$ATTN_SPLITS" != 1 ]; then candidate_flags+=(--attention-splits "$ATTN_SPLITS"); fi
case "$HEAD" in
  "") ;;
  fp16|int8) candidate_flags+=(--head "$HEAD") ;;
  int4) candidate_flags+=(--int4-head) ;;
  *) echo "HEAD must be fp16, int8, int4, or empty (got '$HEAD')" >&2; exit 2 ;;
esac
if [ "$MONO" = 1 ]; then candidate_flags+=(--fused-attention); fi
if [ "$STREAM" = 1 ]; then candidate_flags+=(--stream-layers); fi

tag="base"
if [ "$ATTN_SPLITS" != 1 ]; then tag="split${ATTN_SPLITS}"; fi
if [ -n "$HEAD" ]; then tag="${tag}_head${HEAD}"; fi
if [ "$MONO" = 1 ]; then tag="${tag}_mono"; fi
if [ "$STREAM" = 1 ]; then tag="${tag}_stream"; fi

mkdir -p logs_e2e
log="logs_e2e/${tag}.bench.log"
clock_log="logs_e2e/${tag}.clock.jsonl"
: > "$log"
: > "$clock_log"

clock_json() { rocm-smi --showclocks --json 2>/dev/null || true; }
sclk_of() { sed -n 's/.*sclk clock speed[^(]*(\([0-9][0-9]*\)Mhz).*/\1/p' | head -1; }

echo "=== MI350X end-to-end W4A8 decode"
echo "config      : $tag  (ATTN_SPLITS=$ATTN_SPLITS HEAD=${HEAD:-stock} MONOKERNEL=$MONO)"
idle_sclk=$(clock_json | sclk_of)
if [ -n "$idle_sclk" ]; then
  echo "idle clock  : ${idle_sclk} MHz (before warm-up; not a measurement)"
else
  echo "idle clock  : unavailable (rocm-smi --showclocks --json failed)"
fi

# Gate first: never spend a timing run on a config that does not reproduce the
# production tokens and perplexity.  The gate computes the 16-window ppl itself.
if [ "$CHECK" = "1" ]; then
  echo "=== correctness gate (before timing): ${CHECK_STEPS}-token graph vs eager match, ppl <= $PPL_MAX"
  check_flags=(--steps "$CHECK_STEPS" --windows "$WINDOWS" --ppl-max "$PPL_MAX")
  if [ "$ATTN_SPLITS" != 1 ]; then check_flags+=(--attention-splits "$ATTN_SPLITS"); fi
  case "$HEAD" in
    "") ;;
    fp16|int8) check_flags+=(--head "$HEAD") ;;
    int4) check_flags+=(--int4-head) ;;
  esac
  if [ "$MONO" = 1 ]; then check_flags+=(--fused-attention); fi
  if [ "$STREAM" = 1 ]; then check_flags+=(--stream-layers); fi
  if ! python -u check_e2e.py "${check_flags[@]}" 2>&1 | tee "logs_e2e/${tag}.check.log"; then
    echo "FAIL: correctness gate failed; no latency was measured for $tag" >&2
    exit 1
  fi
else
  echo "WARNING: CHECK=0; correctness gate skipped, the result is not reportable" >&2
fi

echo "=== warm-up: ${WARMUP_S}s sustained HBM copy + 2048^2 fp16 GEMM"
python -u - "$WARMUP_S" <<'PY'
import sys
import time

import torch

seconds = float(sys.argv[1])
if seconds < 1.0:
    raise SystemExit("warm-up must be at least 1 s: a short probe understates the clock")
if not torch.cuda.is_available():
    raise SystemExit("no ROCm/CUDA device visible")

a = torch.empty(1 << 28, dtype=torch.float16, device="cuda")   # 512 MiB
b = torch.empty_like(a)
w = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
x = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
torch.cuda.synchronize()
start = time.perf_counter()
iterations = 0
while time.perf_counter() - start < seconds:
    b.copy_(a)          # HBM-bound stream, like decode
    torch.mm(w, x)      # keep the compute clock up too
    iterations += 1
torch.cuda.synchronize()
print(f"warm-up: {time.perf_counter() - start:.2f}s, {iterations} iterations")
PY

sample_clock() {
  local timestamp payload
  timestamp=$(date +%s.%N)
  payload=$(clock_json | tr -d '\n')
  if [ -n "$payload" ]; then
    printf '{"t": %s, "rocm_smi": %s}\n' "$timestamp" "$payload" >> "$clock_log"
  fi
}

# Sample only after the harness prints its "ready" event: model loading and graph
# capture are not the timed phase, and their idle clock would skew the median.
(
  while ! grep -q '"event": "ready"' "$log" 2>/dev/null; do
    sleep 0.2
  done
  while :; do
    sample_clock
    sleep 0.5
  done
) &
clock_pid=$!
cleanup() {
  kill "$clock_pid" 2>/dev/null || true
  wait "$clock_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "=== bench: python -u bench_sparsity_ablation.py --windows $WINDOWS --repeats $REPEATS --modes $MODES ${candidate_flags[*]-}"
set +e
python -u bench_sparsity_ablation.py --windows "$WINDOWS" --repeats "$REPEATS" \
  --modes "$MODES" "${candidate_flags[@]+"${candidate_flags[@]}"}" 2>&1 | tee "$log"
bench_status=${PIPESTATUS[0]}
set -e
cleanup
trap - EXIT INT TERM

if [ "$bench_status" -ne 0 ]; then
  echo "FAIL: benchmark exited $bench_status; see $log" >&2
  exit "$bench_status"
fi

echo "=== summary"
python - "$log" "$clock_log" "$tag" "$MIN_CLOCK_MHZ" "$CHECK" "$PPL_MAX" <<'PY'
import json
import os
import re
import statistics
import sys

log_path, clock_path, tag, min_clock, verified, ppl_max = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]),
    sys.argv[5] == "1", float(sys.argv[6]))

latency = quality = None
with open(log_path, errors="replace") as handle:
    for line in handle:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "latency" and record.get("mode") == "int4":
            latency = record
        elif record.get("event") == "quality" and record.get("mode") == "int4":
            quality = record

if latency is None or quality is None:
    print("FAIL: the bench log has no int4 latency/quality JSON line", file=sys.stderr)
    raise SystemExit(1)
if quality["ppl"] > ppl_max:
    print(f"FAIL: bench ppl {quality['ppl']:.4f} exceeds {ppl_max:.4f}", file=sys.stderr)
    raise SystemExit(1)

clocks = []
with open(clock_path, errors="replace") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        smi = record.get("rocm_smi")
        if not isinstance(smi, dict):
            continue
        for fields in smi.values():
            if not isinstance(fields, dict):
                continue
            value = fields.get("sclk clock speed:")
            match = re.search(r"(\d+)", str(value)) if value else None
            if match:
                clocks.append(int(match.group(1)))
                break

print("latency:", json.dumps(latency))
print("quality:", json.dumps(quality))
if not clocks:
    print("FAIL: no rocm-smi clock samples during the timed phase; "
          "the result is not reportable", file=sys.stderr)
    raise SystemExit(1)
clock_median = statistics.median(clocks)
clock_min, clock_max = min(clocks), max(clocks)
print(f"clock      : median {clock_median:.0f} MHz, min {clock_min}, "
      f"max {clock_max}, n={len(clocks)}")

if clock_median < min_clock:
    print(f"INVALID config={tag}  tok/s={latency['tok_s']:.1f}  "
          f"ms/token={latency['median_ms']:.3f}  ppl={quality['ppl']:.4f}  "
          f"clock={clock_median:.0f} MHz", file=sys.stderr)
    print(f"FAIL: median sclk {clock_median:.0f} MHz < {min_clock} MHz; the part "
          f"did not boost. Do not report this number; rerun.", file=sys.stderr)
    raise SystemExit(1)

label = "RESULT" if verified else "UNVERIFIED"
print(f"{label}  config={tag}  tok/s={latency['tok_s']:.1f}  "
      f"ms/token={latency['median_ms']:.3f}  ppl={quality['ppl']:.4f}  "
      f"clock={clock_median:.0f} MHz")
print(f"{label}  | {tag} | {latency['tok_s']:.1f} | {latency['median_ms']:.3f} | "
      f"{quality['ppl']:.4f} | {clock_median:.0f} | auto |")

os.makedirs("logs_e2e", exist_ok=True)
with open("logs_e2e/summary.jsonl", "a") as handle:
    handle.write(json.dumps({
        "config": tag,
        "tok_s": latency["tok_s"],
        "ms_per_token": latency["median_ms"],
        "ppl": quality["ppl"],
        "clock_mhz": clock_median,
        "clock_min_mhz": clock_min,
        "clock_max_mhz": clock_max,
        "clock_samples": len(clocks),
        "verified": verified,
        "latency": latency,
        "quality": quality,
    }) + "\n")
PY

echo "=== done: $tag"
