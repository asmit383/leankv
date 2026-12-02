# LeanKV on AMD Instinct MI350X

On one MI350X, Mistral-7B-v0.3 reached **299.4 and 306.0 tokens/s** on two short prompts at batch size one, with int4 projection weights and a 50% activation sparsity target. The original dense PyTorch FP16 runs measured **52.9–60.1 tokens/s**. Those are end-to-end implementation baselines. The optimized path also changes fusion, caching and graph execution. Mistral-7B-Instruct-v0.3 originally streamed a 128-token reply at 297.1 tokens/s. The revised chat path measured **325.7 tokens/s** with a fresh 40% calibration.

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
