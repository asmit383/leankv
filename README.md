# LeanKV

**Hand-written HIP kernels for batch-1 LLM decode on AMD Instinct.**

Mistral-7B on one MI350X, one user, greedy decode: **565.4 tokens/s**. int4 weights, int8 activations, no speculative decoding, and graph decode token-identical to eager decode.

| Mistral-7B-v0.3, 1× MI350X, batch 1 | tokens/s | vs FP16 |
|---|---:|---:|
| PyTorch FP16, HIP graph and static cache | 93.5 | 1.0× |
| int4 projections, fused decode operators | 334.1 | 3.6× |
| + single-token attention, RMSNorm inside the projections | 415.8 | 4.4× |
| + W4A8, wave-reduced tiles, 1024-thread attention | 550.7 | 5.9× |
| + nontemporal weight loads (second MI350X: 547.6 before, same box) | **565.4** | **6.0×** |

Same harness for every row: 128 greedy decode steps replayed in a HIP graph after prefill, median of repeated trials, and a check that graph decode produces the same tokens as eager static-cache decode. int4 weights cost about 4% perplexity against FP16 (WikiText-2, 5.263 against 5.051). The kernel work since costs almost nothing: 16-window perplexity is 10.617 against 10.613 for the first int4 path.

## How

Batch-1 decode is a stream of matrix-vector products, so speed is bytes moved per token. A token reads 3.87 GB: 3.49 GB of packed int4 weights, 0.11 GB of group scales and a 0.27 GB FP16 vocabulary head.

- **W4A8 projections.** Weights are int4 with an FP16 scale per 128 inputs. Activations are quantized to int8 per 64-row split on the fly, and `v_dot4_i32_i8` consumes eight weights per instruction. FP16 dequantization could not hide under the loads (a 1.88 GB stream fell from 5.3 to 4.4 TB/s); W4A8 arithmetic does (375 µs against 361 µs for loads alone).
- **Everything fused into the projections.** RMSNorm and RoPE plus the KV-cache write go into QKV. RMSNorm and SiLU(gate)·up go into gate/up, and the residual adds go into o_proj and down. Argmax and the position advance share one kernel. A token is 164 kernels, all in one HIP graph.
- **Wave-reduced tiles.** Two waves per output tile (seven for down) hold all their loads in flight and reduce with lane shuffles instead of a shared-memory barrier.
- **Single-token attention.** One 1024-thread workgroup per head over the static cache, 7.5 µs per layer at 200 positions.
- **Same tokens in graph and eager.** Fused RMSNorm and RoPE keep PyTorch's rounding order, and every benchmark run checks graph decode against eager static-cache decode token by token.

## Where a token goes

| Per layer | µs | Effective bandwidth |
|---|---:|---:|
| QKV + RMSNorm + RoPE | 8.9 | 1.5 TB/s |
| Attention, 200 positions | 7.5 | |
| o_proj + residual | 6.6 | 1.3 TB/s |
| gate/up + RMSNorm + SiLU | 19.4 | 3.1 TB/s |
| down + residual | 12.4 | 2.4 TB/s |

The FP16 head takes 66 µs per token (4.0 TB/s) and argmax 11 µs. The long kernels stream fast. The short ones lose most of their time to ramp-up and tail, and a whole token averages 2.1 TB/s against the 5.3 TB/s a long stream reaches on this GPU. Closing that gap is the road to 1,000 tokens/s: one persistent launch for all 32 layers that loads the next phase's weights while the current one finishes. It is built and correct, but not yet faster ([writeup](docs/persistent-kernel.md)).

## Run it

```bash
cd leankv/teal/kernels/cuda
./setup_amd.sh && . "${VENV:-/root/venv}/bin/activate"   # ROCm 7.2, Python 3.12
export PYTORCH_ROCM_ARCH=gfx950

python bench_sparsity_ablation.py --windows 16 --repeats 3 --modes int4   # tok/s, token match, perplexity
python test_w4a8.py && python test_decode_attention.py && python test_decode_head.py
./run_mi350x.sh   # every test, per-operator times and the end-to-end candidates in one go
```

| File | What |
|---|---|
| `sparse_int4_ext_wave64_direct.cu` | W4A8 projections and their fused epilogues, weight packing |
| `decode_attention.cu`, `decode_head.cu` | Single-token attention; argmax and position advance |
| `decode_attention_split.cu`, `decode_head_gemv.cu` | Candidates, timed on MI350X and slower end to end (531/514 tok/s for split attention, 553/541 for the FP16/int8 GEMV head, against 561): attention split over 2–8 workgroups per head; lm_head GEMV with the final norm fused (`--attention-splits`, `--head`) |
| `mistral_decode.py` | Installs the kernels into Hugging Face Mistral and captures the graph |
| `decode_layer.cu` | Experimental persistent kernel, all layers in one launch |
| `bench_sparsity_ablation.py`, `bench_decode_ops.py` | End-to-end and per-operator benchmarks |

## Writeups

- [The full MI350X log](docs/mi350x.md): every measured step from 14 to 565.4 tokens/s, and what was tried and dropped.
- [One launch for all 32 layers](docs/persistent-kernel.md): the persistent decoder kernel and why it is not faster yet.
- [The 1400 tokens/s budget](docs/1400-tps.md): the bandwidth arithmetic without speculative decoding, the four levers, and a staged plan with go/no-go gates.
- [From 890 to 1400](docs/1400-path.md): why the two-hand-off design stopped at 890, the sentinel sync and 3-bit research, and the three experiments that decide 1400.
- [Complete research](docs/1400-research.md): MI350X hardware limits, the 7.06 → 5.23 TB/s loss taxonomy, every production AMD megakernel, and the 10 software changes to reach 5.5 TB/s with 4-bit.
- [MI350X-only plan](docs/1400-mi350x.md): why the 350X bottleneck is LDS issue rate (160 KB / 64 banks / `ds_read_b128` 16 cycles), the 2-IOD layout, and the 350X-specific experiments.
- [Activation sparsity on MI350X](docs/activation-sparsity.md): TEAL thresholds and three row-skip kernels, measured against the tiled kernel.
- [Where it started](docs/nvidia-l4.md): CUDA against Triton on an NVIDIA L4, and the original TEAL and TurboQuant research.
