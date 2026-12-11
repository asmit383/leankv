# MI350X W4A8 end-to-end results (template)

One row per configuration. Fill only from `logs_e2e/summary.jsonl`, and only
after `check_e2e.py` has passed for that configuration.

Protocol: `docs/e2e-protocol.md`. All rows are 16 windows, median of 3 trials
(6 timed samples), 128-step graph replay, clock sampled during the timed phase.

Recorded on this VF with this harness (12 Dec, `docs/1400-mi350x.md` §9), for
comparison only — do not re-enter it as a new run:
**563.1 tok/s, 1.776 ms/token, ppl 10.6166, clock median 2,090 MHz**.
The repo-wide production reference is 565 tok/s, 1.77 ms/token, ppl 10.617.

| config | tok/s | ms/token | ppl | clock (MHz) | notes |
|---|---:|---:|---:|---:|---|
| base (ATTN_SPLITS=1, stock head, no mono) | TBD | TBD | TBD | TBD | production path; correctness gate must pass |
| split4 (ATTN_SPLITS=4) | TBD | TBD | TBD | TBD | |
| split8 (ATTN_SPLITS=8) | TBD | TBD | TBD | TBD | |
| head_fp16 (HEAD=fp16) | TBD | TBD | TBD | TBD | GEMV lm_head, final RMSNorm fused |
| head_int8 (HEAD=int8) | TBD | TBD | TBD | TBD | int8 GEMV lm_head |
| mono (MONOKERNEL=1) | TBD | TBD | TBD | TBD | attention inside the QKV launch; ATTN_SPLITS=1 |
| mono_head_fp16 | TBD | TBD | TBD | TBD | |
| integrated path (candidate) | TBD | TBD | TBD | TBD | describe the exact flags |

Rules for a row:

- `tok/s` and `ms/token` come from the harness `latency` line (`tok_s`,
  `median_ms`); `ppl` from the `quality` line.
- `clock` is the median sclk sampled during the timed phase. A row without a
  clock is invalid; a median below 1500 MHz means the part did not boost.
- `notes` must name the exact flags and any deviation from the protocol.
- If the correctness gate fails, leave the row blank and note the failure; do
  not record the latency.

Machine-readable copy: `results/e2e_mi350x.csv` (ignored by git, local fill-in).
