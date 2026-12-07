# Activation sparsity on MI350X

TEAL zeroes small activations so a GEMV can skip the weight rows they multiply. On
MI350X the fast tiled int4 kernel still reads every weight, so sparsity cost quality
without saving time; a row-skip kernel that does skip bytes is slower than the tiled
kernel so far. Measured on Mistral-7B-v0.3, batch 1, one MI350X (gfx950, ROCm 7.2).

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

With FP16 on the same graph and static cache, the int4 implementation and its fusions account for the full 3.57x. Activation sparsity adds nothing to speed on this kernel: 40% is within 0.02% of unpruned and 50% is 0.5% slower. It still costs quality: perplexity rises 15.7% at 40% and 38.3% at 50% over unpruned int4. Perplexities here are higher than the [full-sequence table](mi350x.md#quality-and-correctness) because every 256-token window starts from an empty cache. An earlier full-split run of the same script gave the same latencies (93.8, 335.0, 332.9 and 332.7 tok/s) before it was stopped.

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

## Repository config sweep

`scripts/sweep.py --config configs/mistral7b.yaml` applies TEAL through forward hooks on the stock Hugging Face model and times `generate`, prefill included. The hooks zero activations before a dense matmul, so this path measures masking overhead, not kernel savings. With Transformers 4.44.2 every TurboQuant configuration fails in `generate` (`TurboQuantCache` raises `IndexError: Layer 0 not in cache` from `_get_initial_cache_position`), so the 3 December run used the TEAL levels only, batch sizes 1 and 8, two timed runs each (`--num-runs 2`):

| Hook-based TEAL | Batch 1 tok/s | Batch 8 tok/s |
|---|---:|---:|
| None | 53.8 | 445.4 |
| 30% | 30.4 | 228.4 |
| 40% | 30.1 | 228.1 |
| 50% | 29.8 | 241.3 |

Hook-based sparsity roughly halves throughput, which is the cost of the extra masking operations. Peak memory was 14.6 GB at batch 1 and 14.74 GB at batch 8 in every configuration.
