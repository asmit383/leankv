# MI350X end-to-end measurement protocol (W4A8 decode)

Scope: batch-1 Mistral-7B W4A8 decode on the MI350X VF (gfx950, ROCm 7.2).
Production reference: **565 tok/s, 1.77 ms/token, 16-window ppl 10.617**.
Target: **1400 tok/s end-to-end** (714 µs/token) at ppl ≤ 10.617, with no
speculative decoding and no sparsity.

## Why the clock is part of the result

The VF idles at **145 MHz**. A short probe runs at ~1.3 GHz and understates the
hardware: the same W4A8 stream measured **5.33 TB/s cold and 6.35 TB/s** after a
sustained warm-up boosted the part to **2.0–2.15 GHz** (`docs/1400-mi350x.md` §8).
A tok/s number without the sampled clock is not a measurement.

## Rules

1. **Warm up for at least 1 s of sustained HBM-bound work before timing.**
   `run_e2e.sh` runs 1.5 s of 512 MiB device copies plus 2048² fp16 GEMMs
   (`WARMUP_S`). A short warm-up leaves the clock low.
2. **Time at least 3 trials and report the median.** Never the best trial and
   never the mean. The harness uses `--repeats 3` over two prompts, i.e. six
   timed samples.
3. **Sample `rocm-smi --showclocks --json` during the timed phase.** Sampling
   starts when the harness prints its `ready` event, not during model load, and
   records sclk every 0.5 s. The median, min, max and sample count are printed.
4. **Reject a run whose median sclk is below 1500 MHz** (`MIN_CLOCK_MHZ`). The
   part did not boost; rerun. 1500 is a floor, not the target: sustained is
   2.0–2.15 GHz.
5. **Never report a short-run number.** A run is only reportable when it has
   ≥1 s warm-up, 16 windows, ≥3 trials, a boosted clock, and a passing
   correctness gate. Anything else is a diagnostic.
6. **Gate on correctness before recording a number.** `check_e2e.py` must pass:
   graph replay equals eager static-cache decode for 128 tokens on both prompts,
   and 16-window ppl is ≤ 10.617. It exits 1 and prints the first differing
   token if they diverge.
7. **Record the exact config** (`ATTN_SPLITS`, `HEAD`, `MONOKERNEL`, plus any
   other flag). Rows without a config are not comparable.

## What is timed

`bench_sparsity_ablation.py --windows 16 --repeats 3 --modes int4`:

- 128 sequential greedy graph replays per trial after prefill, median over six
  trials;
- then teacher-forced 16-window WikiText-2 perplexity on the same decode kernels.

The harness emits `{"event": "latency", ...}` and `{"event": "quality", ...}`.
`run_e2e.sh` runs the correctness gate first, then warms up and times; a failing
gate exits before any latency is measured. On success it captures both JSON
lines, prints the median tok/s, ms/token, ppl and the clock, and appends one row
to `logs_e2e/summary.jsonl`.

## Running

```bash
cd /root/leankv/leankv/teal/kernels/cuda
. /root/venv/bin/activate

./run_e2e.sh                         # production baseline
ATTN_SPLITS=8 ./run_e2e.sh           # split attention
HEAD=fp16 ./run_e2e.sh               # fp16 GEMV lm_head, final norm fused
HEAD=int8 ./run_e2e.sh               # int8 GEMV lm_head
MONOKERNEL=1 ./run_e2e.sh            # attention inside the QKV launch (ATTN_SPLITS=1)
ATTN_SPLITS=8 HEAD=fp16 ./run_e2e.sh # combined candidate

python -u check_e2e.py --steps 128   # standalone gate; computes ppl itself
```

`MONOKERNEL=1` requires `ATTN_SPLITS=1`; the fused-attention path is only
installed at one split. `HEAD=int4` maps to `--int4-head`.

## Results

Fill `docs/e2e-results-template.md` (or the local `results/e2e_mi350x.csv`) from
`logs_e2e/summary.jsonl`. Leave a row blank until its correctness gate has
passed. The production reference above is the number to reproduce, not a row to
copy into a new run.
