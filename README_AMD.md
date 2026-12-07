# LeanKV on AMD Instinct MI350X

On one MI350X, Mistral-7B-v0.3 reached **299.4 and 306.0 tokens/s** on two short prompts at batch size one, with int4 projection weights and a 50% activation sparsity target. The original dense PyTorch FP16 runs measured **52.9–60.1 tokens/s**. Those are end-to-end implementation baselines. The optimized path also changes fusion, caching and graph execution. On the same graph and static cache, FP16 runs at **93.5 tokens/s** and unpruned int4 at **334.1**, so the like-for-like speedup is 3.57x and none of it comes from sparsity ([details](#comparing-sparsity-with-graphed-fp16)). A single-token attention kernel and RMSNorm fused into the projections then took unpruned int4 to **415.8 tokens/s** on the same harness ([details](#decode-beyond-the-projections)). W4A8 projections with wave-reduced tiles and a wider attention kernel then reached **546.0 tokens/s** at a 16-window perplexity of 10.617 against 10.613 ([details](#w4a8-projections-and-wave-reduced-tiles)). Mistral-7B-Instruct-v0.3 originally streamed a 128-token reply at 297.1 tokens/s. The revised chat path measured **325.7 tokens/s** with a fresh 40% calibration.

## What was timed

- One gfx950 GPU, 256 compute units, 64-lane waves, PyTorch 2.9.1 on ROCm 7.2 and Transformers 4.44.2. Hugging Face owns the model, prefill and cache. Custom kernels handle single-token decode.
- Graph rates time 128 sequential greedy decode replays after prefill, warmup and graph capture, with synchronization around the loop. Dense eager rates time a call to generate and include its prefill. A graph rate applies to the tested prompt and cache capacity. It excludes model loading and time to first token.
- The final two prompts were “Explain memory-bound GPU kernels in detail:” and “List the planets in order from the sun.” The paired test used a static cache sized to prompt length plus 136. The Instruct chat test requested 20 everyday uses of computers, used a 256-slot graph and included text decoding and streaming. Chat capacity grows to fit the prompt and reply budget.
- Groups of 128 input weights share an FP16 scale. Four independently calibrated thresholds per layer cover QKV, attention output, gate/up and down. The percentage is a calibration target. At token 30 of one base run, measured fractions below threshold averaged 47.9%, 42.1%, 47.9% and 50.3% respectively. The retained kernel streams packed weights and masks activations during accumulation.

## Optimization ladder

Early dense readings varied between runs. The int4 entries below are absolute rates. Entries from the two-pass and atomic implementations use different reduction kernels.

| Base model decode configuration | Tokens/s | Measurement |
|---|---:|---|
| Dense PyTorch FP16 | 52.9, 55.3, 60.1 | Eager baselines in the unfused, LOP3 and original fused runs |
| Unfused int4 | 14.0 | Threshold zero. Uniform thresholds 0.1 and 0.2 gave 20.2 and 18.7 |
| Fused QKV and gate/up, split-K 512 | 22.7 | Eager, threshold zero |
| LOP3-style unpack, split-K 128 | 53.5 | Eager, threshold zero, against 55.3 dense in the same run |
| Two-pass graph, split-K 128 | 41.1 / 47.5 / 49.1 | No pruning / 40% / 50% |
| Two-pass graph, split-K 64 | 51.9 / 57.3 / 59.1 | Same three settings |
| Wave64 tiles and parallel reduction | 73.3 | 50% target. Paired baseline in the next experiment was 73.7 |
| Fused rotary embedding and KV writes | 91.7–94.1 | 50%. Eager HIP kernel launch count per step fell from 1,582 to 1,006 |
| One-pass tiled int4 projection | 163.8 | Paired baseline 93.5. Offline weight packing and an in-workgroup reduction removed the intermediate global write |
| Fused RMSNorm with PyTorch rounding | 219–221 | 50%. Matched over 5.12 million sampled FP16 output elements |
| Grouped attention over shared KV views | 249.1 | 50%. Removed repeated KV copies. Eager profile counted 359 HIP launches |
| Fused gate/up activation, down-projection residual and residual plus RMSNorm | 269.8 / 275.5 | Paired older path 241.1 / 242.7 on the same prompts |
| Signed-nibble packing and specialized projection tiles | **306.0 / 299.4** | Same two prompts, same 50% thresholds and same 128 tokens per prompt |

For the one-pass projection experiment we replayed 32 distinct weight matrices per shape to limit cache reuse. QKV went from 36.7 to 9.9 µs, attention output from 31.5 to 8.1 µs, gate/up from 60.3 to 27.1 µs and down from 59.5 to 20.9 µs. These were projection microbenchmarks with synthetic activations. Later layout sweeps used activations captured from the running model.

## Quality and correctness

WikiText-2 raw test split, 1,024-token windows, stride 512. The evaluator dequantizes projection weights and applies the calibrated activation masks in a full-sequence PyTorch forward. It measures the quality of the quantization and masking configuration separately from decode kernel throughput. Lower perplexity is better. [Evaluator](leankv/teal/kernels/cuda/ppl.py)

| Model | Dense FP16 | Int4, no pruning | Int4, 40% target | Int4, 50% target |
|---|---:|---:|---:|---:|
| Mistral-7B-v0.3 | 5.051 | 5.263 | 5.918 | **6.545** |
| Mistral-7B-Instruct-v0.3 | 5.220 | 5.402 | **5.654** | Unmeasured |

For the base model, 50% raised perplexity by **1.494** versus FP16 (+29.6%) and **1.282** versus unpruned int4 (+24.4%). The Instruct chat result uses 40%, which raised perplexity by 0.434 versus FP16 (+8.3%).

The final fused and tuned paths each matched the previous static-cache graph on **128/128 tokens for each of two prompts**. A separate 12-step teacher-forced comparison produced bitwise-identical logits, keys and values. These checks establish parity with the existing sparse static-cache implementation on those inputs. They measure a different property from perplexity.

The default dynamic-cache generation path can diverge. At split-K 128, graph/eager token matches were 128/128 with zero pruning, 128/128 at 40%, and 39/128 at 50%. At split-K 64 the counts were 128, 4 and 20. Later the grouped static-cache graph matched static-cache eager generation 128/128 and default dynamic-cache generation 10/128 on the benchmark prompt. The traced dynamic path selected Flash Attention and the static path selected memory-efficient attention. Their logits already differed during prefill, and the first greedy-token disagreement appeared at index 9. The benchmark prints both comparisons.

## Experiments that shaped the implementation

| Experiment | What happened and what we kept |
|---|---|
| Port the L4 settings directly | The original split-K 512 fusion lost to FP16 on MI350X. Sweeping 512, 128, 64, 32 and 16 across both two-pass and atomic kernels showed different tradeoffs per projection. Smaller split sizes created more partials and particularly hurt the long down projection. A 4,096-wide output at split-K 128 originally launched only 64 workgroups. |
| Build for the whole ROCm target list | Ten extension builds took most of the sweep time. Reusing compiled variants made the timing pass take seconds. Set the ROCm target explicitly when reproducing on gfx950. |
| Move token readback off the hot loop | At the wave64 stage there was no repeatable gain. Bypassing all 128 quantized projections with synthetic zero outputs still took 6.5–6.9 ms/token, versus 13.5–14.0 ms for full decode. This motivated profiling the remaining PyTorch operations. |
| Fuse RMSNorm aggressively | Rotary and cache fusion alone preserved 128/128 tokens. A Triton RMSNorm pushed the rate to 112 but preserved only 38/128. Partial fusions retaining native mean or inverse also diverged. Matching the FP32 reduction order, reciprocal-square-root rounding and FP32-to-FP16 boundary fixed the tested differences. |
| Repack weights without changing the reduction | An early tile-packed run gave 108.2 tok/s on the experimental RMSNorm path versus roughly 112 before repacking. Moving the entire reduction into one workgroup subsequently gave the larger gain. |
| Sweep wave layout and vector loads | Tested two, four and eight outputs per lane, row/column mappings, 64–1,024 threads, branchless accumulation and skip branches. Signed nibbles and a wider 512-thread mapping for down won on later-token activations. The signed int8 storage type still carries two four-bit weights per byte. |
| Use a fixed 2,048-slot graph in chat | Instruct streamed 136–137 tok/s versus 244–245 with 256 slots on the same reply. Suppressing text rendering gave 139–140 and 255–256 respectively. Chat now lazily captures and reuses 256, 512, 1,024 or 2,048 slots. The first deployed bucketed run gave 245.4, then 297.1 after the projection and MLP changes. |
| Compact active rows before loading weights | Gate/up looked promising on the first decode input, 14.1 versus 28.1 µs. On token 30, at 47.9% observed gate/up sparsity, it took **53.7 versus 28.3 µs**. QKV, output and down also slowed. This first-token result would have picked the wrong kernel. |
| Use ballot-based or shared-memory row skipping | Software prefetch improved some ballot variants; several unrolled variants changed output elements. Cooperative gathering into shared memory preserved the tested outputs but gate/up took about 29.7 versus 24.1 µs and down took about 25.0 versus 16.9 µs. Kept contiguous packed reads. |
| Expand integer codes through FP8 or byte lookups | Both unpacking schemes were tried on captured activations. Neither established an end-to-end advantage. Some microbenchmark runs had overlapping GPU work and unsuitable timing variance. |
| Fuse QKV projection, rotation and cache stores again | A prototype reached 309–313 tok/s but matched only 13/128 and 31/128 reference tokens. Kept the validated rotary path. Variable-length Flash Attention prototypes also diverged from default generation despite matching several isolated attention inputs. |
| Prefetch the next layer on a second GPU stream | Tried one or two layers ahead, 64/128/256-byte strides, and MLP-only reads. Outputs matched, but rates fell to **210–221** from **303–307 tok/s** with prefetch disabled. |

A 4 GiB streaming-read test reached **6.47 TB/s**. The current layout implies about 3.49 GB of packed projection weights, 0.109 GB of scales and a 0.268 GB FP16 vocabulary head per token before attention and intermediate traffic. At 600 tok/s the full budget is 1.67 ms/token. Sustained graph decode at that rate remains an optimization target.

## Follow-up on a freshly deployed MI350X

Using Mistral-7B-Instruct-v0.3 and a fresh 40% calibration, the original streamed reply reached **298.4 tok/s**. Replaying the same 128 steps with token IDs held on the GPU reached **316.1 tok/s**, including a device-side copy to record each ID. Both passes produced identical IDs. Token readback and rendering accounted for approximately 0.19 ms/step in that comparison.

| Chat change | Result |
|---|---|
| Submit the next decode before rendering the current token | 312.8–313.4 tok/s across three repeats on each of two long replies in the paired kernel test |
| Fuse QKV projection, rotary embedding and KV writes, rounding both rotary products to FP16 | 325.7–326.4 tok/s in the same test |
| Add vectorized activation reads for the fused MLP | 328.2–328.6 tok/s in the paired test. The integrated chat command measured 325.7 tok/s streamed and 330.0 with device-resident IDs. |
| Capture 2, 4 or 8 tokens per graph | No consistent long-reply gain. An eight-step graph fell to about 78 tok/s on a two-token answer because it continued decoding past EOS. |
| Replace the projection with row-major Triton reductions or matrix-core tiles | The candidates changed the order of accumulation. The row-major gate/up kernel needed at least 32 µs versus about 28 µs for the existing projection in the synthetic sweep. Both prototypes stayed experimental. |

The three chat configurations in the paired kernel test produced the same token sequences for a 128-token reply, a 125-token reply, and a two-token reply that stopped at EOS. An isolated GPU check covering 128 positions found zero differing elements in the projection, rotated queries, keys or values. The throughput measurements exclude prefill. The perplexities above are from the original calibration. [Instruct thresholds used for the follow-up](leankv/teal/kernels/cuda/thresholds_instruct40.json)

The integrated base-model graph at the original 50% target measured **315.7 and 315.3 tok/s**. Both prompts matched static-cache eager generation for 128/128 tokens. Default dynamic-cache generation matched 10/128 and 32/128 respectively. A separate comparison against the unfused rotary/cache operation also matched 128/128 on each prompt.

## Reproduce on an MI350X

Run from the repository root on a machine with ROCm 7.2 and Python 3.12. The setup script installs the pinned environment and downloads both Mistral checkpoints. On the Runcrate image that pins PyTorch 2.11 through system pip configuration, run `PIP_CONFIG_FILE=/dev/null ./setup_amd.sh` for the pinned environment. Set `VENV` if the default `/root/venv` is unsuitable.

```bash
cd leankv/teal/kernels/cuda
./setup_amd.sh
. "${VENV:-/root/venv}/bin/activate"
export PYTORCH_ROCM_ARCH=gfx950

python bench_int4_forward.py --model mistralai/Mistral-7B-v0.3 --ntok 128
python bench_int4_fused_graph.py --model mistralai/Mistral-7B-v0.3 \
  --ext sparse_int4_ext_wave64_direct --blockk 64 --thresholds thresholds50.json --fused-decode
python ppl.py --model mistralai/Mistral-7B-v0.3 --thresholds thresholds50.json
```

Add `--profile-decode` for the eager static-cache operator profile recorded after the timed graph loop. Use `--prompt` for the second prompt above. The earlier comparison scripts write per-step logs under `logs_amd/`.

```bash
./run_amd.sh
./run_amd_e2e.sh
mkdir -p logs_amd
python calibrate_simple.py --model mistralai/Mistral-7B-Instruct-v0.3 \
  --sparsity 0.40 --out logs_amd/thresholds_instruct.json
python chat.py --model mistralai/Mistral-7B-Instruct-v0.3 \
  --ext sparse_int4_ext_wave64_direct --blockk 64 --fused-decode \
  --thresholds logs_amd/thresholds_instruct.json
```

Use `--once --maxtok 128` with a prompt on standard input to reproduce streaming timing. The measured prompt was “List 20 everyday uses of computers and explain each one in a full sentence.” Run comparisons sequentially on an idle GPU and retain output tokens alongside timings.

Use the checked-in `thresholds_instruct40.json` to reproduce the follow-up. Add `--profile-replay` to chat to compare the streamed turn against GPU-resident outputs, or `--once --trace-replay trace.json` to also trace up to eight graph steps.

## Comparing sparsity with graphed FP16

Run the four-condition comparison from the kernel directory on one idle MI350X in the pinned environment.

```bash
set -o pipefail
cd leankv/teal/kernels/cuda
mkdir -p logs_amd
PYTORCH_ROCM_ARCH=gfx950 python -u bench_sparsity_ablation.py | tee logs_amd/sparsity_ablation.jsonl
```

All four configurations use Mistral-7B-v0.3, FP16 activations, batch size one, SDPA, a 256-slot static cache, and graph replay. The dense baseline uses stock Transformers FP16 operators. The three int4 configurations use the same packed weights, single-pass projection, fused decode operators and block size of 64. Only their thresholds change. Comparing FP16 to unpruned int4 measures the combined effect of the int4 implementation and its operator fusions. Comparing unpruned int4 to 40% or 50% isolates the effect of masking on that implementation.

Latency is the wall time for 128 autoregressive decode steps, synchronized at both ends, after graph warmup and prompt prefill. Each step selects its next token on-device. The two prompts and decode lengths are fixed across configurations. Generated continuations can differ. The harness rotates configuration order across eight repeats and records every trial along with the median in milliseconds per token and its reciprocal in tokens per second.

Perplexity is teacher-forced through the single-token kernels themselves. All four runs use the same tokenized WikiText-2 raw validation split, split into disjoint windows of up to 256 tokens. Each window starts with an empty cache, and every token after the first is scored once. The output includes the number of scored targets, summed negative log-likelihood and perplexity. This protocol differs from the earlier full-sequence test-split evaluator. The validation split avoids reusing text available to the test-split calibration script. For a shorter exploratory run, `--windows 64` selects evenly spaced windows. The default covers the full split.

### Result (3 December, 128 windows)

Run with `--windows 128 --repeats 4`: 128 evenly spaced windows, 32,515 scored tokens out of the 292,995-token validation split, identical for all four configurations. Latency is the median of 8 trials per configuration (4 repeats × 2 prompts). The spread between minimum and maximum was under 0.03 ms in every configuration.

| Configuration | ms/token | tok/s | vs FP16 | Perplexity | vs unpruned int4 |
|---|---:|---:|---:|---:|---:|
| FP16, graphed | 10.69 | 93.5 | 1.00x | 8.927 | |
| Int4, no pruning | 2.99 | 334.1 | 3.57x | 9.869 | |
| Int4, 40% target | 2.99 | 334.2 | 3.57x | 11.419 | +15.7% |
| Int4, 50% target | 3.01 | 332.4 | 3.56x | 13.648 | +38.3% |

With FP16 on the same graph and static cache, the int4 implementation and its fusions account for the full 3.57x. Activation sparsity adds nothing to speed on this kernel: 40% is within 0.02% of unpruned and 50% is 0.5% slower. It still costs quality: perplexity rises 15.7% at 40% and 38.3% at 50% over unpruned int4. Perplexities here are higher than the full-sequence table above because every 256-token window starts from an empty cache. An earlier full-split run of the same script gave the same latencies (93.8, 335.0, 332.9 and 332.7 tok/s) before it was stopped.

## Making sparsity skip weight bytes

The tiled kernel reads every packed weight and zeroes pruned activations afterwards, so sparsity only removes multiply-adds. Each 16-byte load covers 8 or 16 consecutive input rows, and a load could only be skipped if all of them were pruned. On 2,048 WikiText-2 validation tokens such groups are rare, and sorting channels offline by how often they are pruned (fitted on train text) does not cluster them, because which channels fall below the threshold changes from token to token:

| 50% target | Activations pruned | All-pruned 16-row groups | After channel sorting |
|---|---:|---:|---:|
| QKV | 48.7% | 0.1% | 2.3% |
| Attention output | 46.6% | 6.1% | 2.5% |
| Gate/up | 48.8% | 0.1% | 0.1% |
| Down | 49.5% | 0.1% | 0.1% |

The first row-skip prototype (commit `51f6537`) kept the row-major `[K, N/2]` layout, so each input row is one contiguous 512-byte segment per 1,024-output tile. A workgroup first compacts the active rows of its input split with an ordered ballot, then streams only those rows. A pruned row costs no bytes. Split partials were summed with one floating-point atomic per output, followed by a separate FP16 conversion kernel (and SiLU(gate)·up for gate/up). `bench_rowskip.py` times the kernels on the real weights of all 32 layers inside one graph (1.9 GB of gate/up, more than the Infinity Cache), with decode-position activations at tokens 40, 200 and 450 and the calibrated thresholds:

| µs per layer | No pruning | 40% | 50% |
|---|---:|---:|---:|
| Gate/up, tiled | 25.6 | 25.3 | 25.3 |
| Gate/up, row-skip, 128-row split | 36.8 | 28.0 | **25.1** |
| Gate/up, row-skip, 256-row split | 39.3 | 31.4 | 27.7 |
| Down, tiled | **17.4** | 17.3 | 17.5 |
| Down, row-skip, 128-row split | 25.5 | 21.4 | 19.8 |
| Down, row-skip, 256-row split | 31.7 | 25.1 | 23.5 |

Row skipping does convert sparsity into time: at 50% the 128-row variant is 32% faster than itself unpruned on gate/up and 22% faster on down. Both kernels matched an FP32 reference to the same error (8.8e-4 gate/up, 2.7e-4 down). The prototype is still slower overall because its unpruned path streams at 1.6 TB/s on gate/up against 2.3 TB/s for the tiled kernel, and pays for the zero fill, atomics and a separate finishing kernel. It only ties the tiled kernel at 50% on gate/up. Sparsity becomes a net speedup once the row-skip path matches the tiled kernel's dense bandwidth: wider 16-byte loads per lane, more rows in flight per wave, and the finish step fused into the next operator.

### Second version: one launch, wider loads

`sparse_int4_rowskip.cu` now addresses each overhead the first prototype measured:

| First prototype | Second version |
|---|---|
| Three launches per projection: zero fill, row-skip, finish | One launch. Each split writes its fp32 partial to a persistent scratch row; the last split to arrive for a tile (atomic ticket) sums the partials in split order, applies the FP16 epilogue and resets the ticket. Results are deterministic and CUDA-graph safe |
| 8-byte loads, 512-byte row segments, one row per wave per step | 16-byte loads, 64- or 128-byte row segments (4 or 8 lanes per row), 16 or 8 rows per wave per step, four steps in flight |
| ~1,000 floating-point atomics per workgroup | One ticket atomic per workgroup |
| Offset subtracted from every weight | Two masks unpack eight nibbles into bytes, each byte converts to float in one instruction, and the −8 offset is applied once per scale group as `scale · (Σ a·q − 8·Σ a)` |
| Separate SiLU(gate)·up and residual kernels | Same epilogues as the tiled kernel, in the finishing workgroup, so it drops into `install_mlp` unchanged |

`test_rowskip.py` checks it against an FP32 reference on the Mistral MLP shapes: both tile widths, automatic and explicit splits, plain, residual and SiLU-gate epilogues, thresholds from none to everything pruned, three repeated calls (bitwise identical, so the tickets reset) and graph replay with new inputs. All 75 cases passed the 3e-3 relative-error bound on CUDA (RTX 4090, PyTorch 2.12); reported errors ranged from 2.6e-4 to 1.1e-3.

On MI350X it is a regression. Measured with the same `bench_rowskip.py` on the real 32-layer Mistral weights (MI350X VF, ROCm 7.2, `gfx950`):

| µs per layer-projection | Tiled | Row-skip 64B | Row-skip 128B |
|---|---:|---:|---:|
| Gate/up, no pruning | 25.3 | 118.0 | 143.9 |
| Gate/up, 50% | 25.0 | 92.2 | 112.6 |
| Down, no pruning | 17.0 | 53.9 | 65.5 |
| Down, 50% | 17.0 | 45.4 | 55.7 |

End-to-end on the same graph (batch 1, 128-token prompts), v2 reaches **141.1 tokens/s** unpruned and **168.5** at 50%, against **334.3** and **334.6** for the tiled kernel.

The 64- and 128-byte row segments only reach ~0.5 TB/s against ~2.3 TB/s for the tiled kernel, so the wider 16-byte loads did not recover the first prototype's 512-byte segment efficiency. The last-arrival ticket also hurts: the final split of each output tile sums every partial serially, and that cost grows with the split count. With a 512-byte tile, 8 splits take 77.5 µs, 16 take 102.8 and 32 take 172.4, whereas the v1 prototype's separate finish kernel (one thread per output) stays at 36.8–40.2 µs. v2's best wide-tile configuration is still about 2x v1 and 3x tiled.

### Third version: tile-major weights, parallel finish

v3 changes the weight layout instead of the load width. `pack_weights` stores each output tile tile-major (`[N/(2·TILE), K, TILE]` bytes), so a workgroup's rows for its tile are adjacent. With no pruning it streams one contiguous block, the same access shape as the tiled kernel; with pruning each skipped row is one TILE-byte segment it never reads. Split partials are plain stores, and a separate finish kernel (one thread per output, partial loads batched eight at a time, split order kept) applies the FP16 epilogue. With a single split the workgroup applies the epilogue itself and finish is skipped.

`test_rowskip.py` passes on MI350X for all four tile widths (64–512 bytes), explicit and automatic splits, a single split, all three epilogues, repeated calls (bitwise identical) and graph replay. `bench_rowskip.py` on the real 32-layer weights and decode-position activations:

| µs per layer-projection | No pruning | 40% | 50% |
|---|---:|---:|---:|
| Gate/up, tiled | 25.5 | 25.2 | 25.2 |
| Gate/up, v2 (64B) | 118.0 | 108.4 | 92.2 |
| Gate/up, v3 256B tile, 512-row split | 32.8 | 27.5 | 25.6 |
| Down, tiled | 17.0 | 17.0 | 17.0 |
| Down, v2 (64B) | 53.9 | 46.9 | 45.4 |
| Down, v3 128B tile, 256-row split | 24.4 | 20.8 | 20.8 |

v3 is 3.6x faster than v2 on gate/up and 2.2x on down, and pruning now turns into time (gate/up 32.8 → 25.6 µs at 50%). It still does not beat the tiled kernel: it ties on gate/up at 50% and is 3.8 µs behind on down. On synthetic weights with exactly 50% of rows active at random, the 256B tile with 256-row splits measured 23.9 µs on gate/up and 19.0 µs on down.

The rest of the gap is fixed cost, not bytes. With every row pruned, so no weight is read, v3 still takes about 10 µs on gate/up and 11–14 µs on down. A trace of one gate/up call puts the finish kernel at 4.7 µs and the row-streaming kernel at 6.8 µs with nothing to stream; an empty kernel inside a graph costs about 3 µs on this GPU. Two alternatives were measured and dropped:

- **Last-arriving-workgroup reduction** (one launch): it needs device-scope release/acquire fences around the ticket so partials written on other XCDs are visible, and measured 2–5x slower than the separate finish kernel (gate/up 69.5 vs 31.6 µs with a 256B tile).
- **A single split** (no finish kernel): too few workgroups to fill 256 compute units (gate/up 56.8 µs with a 64B tile, 122 µs with 256B).

```bash
cd leankv/teal/kernels/cuda
export PYTORCH_ROCM_ARCH=gfx950
python test_rowskip.py
python bench_rowskip.py --variants 128:256 256:256 256:512
python -u bench_sparsity_ablation.py --windows 128 --repeats 4 \
  --modes int4 int4_40 int4_50 rowskip rowskip_40 rowskip_50 | tee logs_amd/rowskip_ablation.jsonl
```

The `rowskip*` modes run gate/up and down on the row-skip kernel and everything else on the tiled kernel, with the same thresholds, so perplexity should match the tiled modes and only latency should move.

## Decode beyond the projections

A kernel trace of one unpruned int4 decode token (rocprofv3, 15 graph replays) showed 235 kernels per token and 3.03 ms of kernel time, of which the projections were 1.85 ms. Two non-projection costs stood out: `F.scaled_dot_product_attention` ran a general flash-attention kernel at 20.4 µs per layer for one query row, and 65 RMSNorm launches cost 6.1 µs each, almost all of it launch overhead.

- **`decode_attention.cu`**: one workgroup per query head over the static cache. Each thread scores whole key rows with 16-byte loads, the softmax uses wave shuffles, and 32 lanes cover each value row with 8-byte loads. Only positions up to `cache_position` are read, which is the static cache's causal mask. `test_decode_attention.py` matches FP32 SDPA to 9.6e-4 at every position from 0 to 255 and under graph replay; in a graph it takes 7.4 µs per call against 18.0 µs for SDPA.
- **RMSNorm inside the projections**: the QKV-with-rotary and gate/up kernels take the un-normalized hidden state and the norm weight. Each workgroup computes the sum of squares and writes the normalized 4096 inputs into shared memory once, with the same roundings as the RMSNorm kernel, and `o_proj` adds the attention residual in its epilogue. A layer now launches no norm kernel. An earlier version recomputed the normalization per loaded input in registers, and every gate/up workgroup's extra arithmetic made the token slower (362.1 tokens/s).

Measured with `bench_sparsity_ablation.py --windows 16 --repeats 3` on the same two prompts (median of 6 trials, spread under 0.01 ms). Each run checks that graph decode produces the same tokens as eager static-cache decode.

| Decode path | Int4 tok/s | Int4 + 50% tok/s |
|---|---:|---:|
| Tiled projections, SDPA, RMSNorm kernels | 334.3 | 334.6 |
| + `decode_attention` | 379.2 | 380.2 |
| + RMSNorm in QKV and gate/up, residual in `o_proj` | **415.8** | **416.3** |

That is 2.405 ms per token, 24% faster than 334.3. The trace now shows 171 kernels and 2.40 ms of kernel time per token: gate/up 838 µs, down 574, QKV 375, `o_proj` 249, attention 235, `lm_head` 62 and argmax 18. Perplexity on these 16 validation windows (3,955 scored tokens) is 10.613 unpruned and 12.239 at 50%; the fused-norm path moved them by less than 0.02 from the attention-only path (10.614 and 12.252). They are not comparable to the 128-window table above, which scores a different set of windows.

## W4A8 projections and wave-reduced tiles

Measured on 7–8 December with `bench_sparsity_ablation.py --windows 16 --repeats 3 --modes int4` (median of 6 trials, spread under 0.01 ms; the harness checks that graph decode produces the same tokens as eager static-cache decode). Per-operator times come from `bench_decode_ops.py`, which replays each operator for 32 layers' worth of distinct weights in one graph.

| Step | tok/s | 16-window perplexity |
|---|---:|---:|
| Start of 7 December | 415.8 | 10.613 |
| Group-scale offset folded out of the inner loop, argmax and position advance in one kernel (`decode_head.cu`) | 468.0 | 10.614 |
| Dequant masks held in registers so the compiler emits `v_and_or_b32` | 476.4 | 10.614 |
| W4A8: activations quantized to int8 per 64-row split, `v_dot4_i32_i8` | 494.5 | 10.615 |
| Two waves per output tile for QKV, o_proj and gate/up; lane-shuffle reduction | 521.5 | 10.614 |
| Down projection with seven waves per tile | 533.7 | 10.612 |
| Attention with 1024 threads per head | **546.0** | **10.617** |

**Why W4A8.** A 1.88 GB grid-stride stream (gate/up of 32 layers) reads at 5.3 TB/s with loads only. Adding the FP16 dequant and `v_dot2` arithmetic drops it to 4.4 TB/s even with `v_and_or_b32`; the arithmetic alone takes 170–220 µs and does not hide under the loads. With int8 activations, each 32-bit weight word holds eight consecutive rows of one output, two masks give eight unsigned weights and two `v_dot4_i32_i8` consume them: the arithmetic alone takes 99 µs and the stream with it runs at 375 µs against 361 µs for loads only. Simulated int8 activations (round to nearest per group, symmetric scale) moved the 16-window perplexity from 10.614 to 10.621 with groups of 32 and 10.635 with groups of 128; the kernels use groups of 64, one per split.

**Why fewer, deeper threads per tile.** One thread per 64-row split and a shared-memory partials array with a 256-thread barrier cost about 3 µs per gate/up call on top of the loads. Two waves per tile, each thread holding two splits with all its loads issued up front, reduce the 16 split rows of a wave with lane shuffles and meet once in a few words of shared memory: gate/up went from 19.3 to 16.5 µs in isolation.

**Measured and dropped.**

| Attempt | Result |
|---|---|
| Software-pipelined tiles (next tile's weights loaded before the current tile's arithmetic) in a persistent loop | Register use rose above the default 128-VGPR cap and spilled, then 200+ VGPRs cut occupancy to 2 waves per SIMD; every grid size was slower than one tile per workgroup |
| Next tile's weights staged in shared memory with `global_load_lds` | Bitwise identical output, 23.4 µs against 19.3 µs |
| int4 `lm_head` with the final RMSNorm fused | +11 tok/s, perplexity +0.11: off by default (`--int4-head`) |
| RMSNorm deferred to the epilogue (quantize `x * norm_weight`, scale outputs by `1 / rms`) | Slower (507 against 521 tok/s) and wrong under TEAL thresholds, which apply to normalized values |
| Persistent kernel with a grid barrier | Best barrier design measured 1.5 µs (per-workgroup arrival words, one polling workgroup, workgroup-scope fences only); an empty kernel in a graph costs 1.7 µs, so a megakernel saves time only through cross-phase weight prefetch |

**Where a token goes now** (rocprofv3 kernel trace): 164 kernels, 1.82 ms of kernel time against 1.83 ms per token, so launch gaps are negligible. Projections take 1,538 µs (84%) at an average 2.3 TB/s, attention 192 µs, `lm_head` 66 µs, argmax, embedding and final norm 24 µs. At the 5.3 TB/s a long stream reaches, the projections would take about 680 µs; the difference is per-kernel ramp-up and tail, which only a persistent kernel that prefetches the next phase's weights can remove.

## Repository config sweep

`scripts/sweep.py --config configs/mistral7b.yaml` applies TEAL through forward hooks on the stock Hugging Face model and times `generate`, prefill included. The hooks zero activations before a dense matmul, so this path measures masking overhead, not kernel savings. With Transformers 4.44.2 every TurboQuant configuration fails in `generate` (`TurboQuantCache` raises `IndexError: Layer 0 not in cache` from `_get_initial_cache_position`), so the 3 December run used the TEAL levels only, batch sizes 1 and 8, two timed runs each (`--num-runs 2`):

| Hook-based TEAL | Batch 1 tok/s | Batch 8 tok/s |
|---|---:|---:|
| None | 53.8 | 445.4 |
| 30% | 30.4 | 228.4 |
| 40% | 30.1 | 228.1 |
| 50% | 29.8 | 241.3 |

Hook-based sparsity roughly halves throughput, which is the cost of the extra masking operations. Peak memory was 14.6 GB at batch 1 and 14.74 GB at batch 8 in every configuration.
