# Plan: Qwen4-35B-A3B on one MI350X, batch 1

Working plan, not a result. Every number here is from the published config and model card
(read 10 Dec 2026) or arithmetic on them; nothing has been run. What survives measurement
goes into the MI350X write-up.

> **Status 10 Dec:** the Mistral two-hand-off probe this plan reuses
> (`bench_twosync.hip`) measured **16.7 µs/layer for the hand-offs alone** and
> **35 µs/layer whole** (~890 tok/s on Mistral), against a ≤4 µs gate. The
> 1,400–2,850 numbers below assume ~2.16 µs per hand-off and are therefore not
> reachable with the current layout. Re-derive them after the hand-off cost is
> fixed, or after the layout changes.

Goal: batch-1 greedy decode of Qwen4-35B-A3B (Apache-2.0, released 3 Dec 2026) on one
MI350X with the recipe from the Mistral work (persistent kernel, per-CU weight ring,
nontemporal loads, W4A8, two cross-XCD hand-offs per layer), no speculative decoding (the
model's MTP module stays unused), greedy tokens equal to the reference implementation.

## The model

| | |
|---|---|
| Layers | 40: 10 × (3 × Gated DeltaNet → MoE, then 1 × Qwen Sparse Attention → MoE) |
| Hidden | 2048, residual as 4 hyper-connection streams (`hc_count` 4, low-rank 256) |
| Gated DeltaNet | 16 QK heads and 32 V heads of 128, conv kernel 4, fp32 recurrent state |
| Sparse attention | 16 Q heads, 2 KV heads of 256, partial RoPE (25%), sigmoid output gate, indexer (4 heads of 128, budget 2048 positions) |
| MoE | 256 experts of width 512, 8 routed + 1 shared per token |
| Vocabulary | 248,320, untied head |
| Extras | 20B n-gram embedding (bi/trigrams, read at layer 2), 2B MTP, vision encoder |
| Total stored | 56.8B parameters (bf16 114 GB; int4 main weights + int8 n-gram ≈ 40 GB, fits the 288 GB) |

## Bytes per token

Projections and experts int4 with group-128 scales (~0.515 B per parameter), router bf16,
head int8:

| Per token | Parameters | Bytes |
|---|---:|---:|
| MoE experts, 40 layers × 9 experts × 3 × 2048 × 512 | 1.13 B | 583 MB |
| routers, 40 × 2048 × 256 (bf16) | 21 M | 42 MB |
| Gated DeltaNet projections, 30 layers × ~33.6 M | 1.01 B | 519 MB |
| sparse attention projections, 10 layers × ~28.6 M | 0.29 B | 147 MB |
| DeltaNet state, 30 layers × 32 heads × 128 × 128 fp32, read and written | — | 126 MB |
| hyper-connection mixing, KV and indexer reads (256 positions) | — | ~25 MB |
| head, 248,320 × 2048 (int8; bf16 doubles it) | 0.51 B | 509 MB |
| **total** | **~3.0 B active** (card: 3B) | **~1.95 GB** |

Projection sizes of the DeltaNet and attention layers are estimated from the head counts
(Qwen3-Next-style projections); ±20%.

At 6.2 TB/s the 1.95 GB take 315 µs, plus ~24 µs of argmax, embedding and norms: the stream
alone would allow ~2,950 tok/s. A layer is only 31–37 MB (5–6 µs at 6.2 TB/s), so fixed
per-layer latency decides the result, not bandwidth.

| Case | Per layer | 40 layers + head + misc | tok/s |
|---|---|---:|---:|
| Nothing hidden: stream + 2 hand-offs × 2.16 µs + 5 µs cold start of the expert stream | ~15.2 µs | ~714 µs | ~1,400 |
| Hand-offs and expert start hidden behind the next layer's weights | ~6–8 µs | ~350–430 µs | ~2,300–2,850 |

Target: ≥ 2,000 tok/s, at least 1,400 in the worst case.

## Mapping onto the 8 XCDs

- **Gated DeltaNet layer:** the state update is per head, so heads split across XCDs: 4 V
  heads and 2 QK heads per XCD. In-projections from the full residual, conv, gating, the
  delta-rule state update and the output gate stay inside the XCD; the out-projection over
  the XCD's 512 values gives a partial of all outputs → **hand-off 1** (cross-XCD sum, then
  gather inside the XCD), as in the Mistral layout.
- **Sparse attention layer:** 2 Q heads per XCD; each XCD computes its KV head's K and V
  itself (1 M parameters, cheaper than a hand-off). With ≤ 2048 positions the indexer's
  budget covers every position, so the indexer can be skipped exactly (to verify against
  the reference). Out-projection partial → **hand-off 1**.
- **MoE:** every CU computes the router itself (1 MB, served from L2) and picks the same
  top-8. Routed expert i runs on XCD i; the shared expert is split over all 8 XCDs, 64
  channels each. Inside an XCD, gate/up rows are split over its 32 CUs, g is gathered
  through the L2 (one local hop), down is split by output rows (64 per CU over all 512
  inputs), so every int8 activation group of 64 stays inside one CU, as in production.
  Weighted partials → **hand-off 2**.
- **Hyper-connections:** the residual is 4 × 2048; every CU holds it and does the low-rank
  mixing locally, so hand-off payloads are 4× Mistral's (32 KB fp32 per gather).
- **Weight ring:** ~68 KB of DeltaNet/attention weights and ~57 KB of experts per CU per
  layer. Expert weights cannot be fetched before the router, so the ring must hold the next
  **two** layers' non-expert weights (~136 KB) to keep HBM busy for the ~5 µs the expert
  stream needs to start.

## New kernels

1. Gated DeltaNet decode, fused: conv-state update, gates, delta-rule update of the fp32
   state, output with the sigmoid/RMS gate. No public fused decode kernel exists on AMD.
2. Sparse attention decode with partial RoPE and output gate (from the split attention).
3. Hyper-connection mixing (small, local).
4. n-gram embedding and per-layer embedding at layer 2 (lookups).
5. Int8 head over 248k rows with argmax (from `decode_head_gemv.cu`).
6. MoE with in-CU routing, expert-per-XCD placement and weighted partials.

## Stages and gates

| Stage | Work | Gate |
|---|---|---|
| 0 | Reference: transformers 5.26.0.dev (the model needs it; our harness pins 4.44.2) on an H200, greedy tokens and 16-window perplexity | reference tokens and perplexity recorded |
| 1 | A decode harness for Qwen4 on that reference: static cache, DeltaNet state, graph capture | graph == eager, tokens equal the reference |
| 2 | Per-op HIP kernels (DeltaNet, sparse attention, MoE, head) installed one at a time | tokens equal the reference after each; per-op µs on MI350X |
| 3 | int4/W4A8 weights, int8 head | perplexity within an agreed bound of bf16 |
| 4 | The persistent two-hand-off kernel from the Mistral work, with the expert-per-XCD MoE | ≥ 1,400 tok/s, then ≥ 2,000 |

## Open questions

- Is skipping the indexer exact when positions ≤ budget? Check the reference code.
- DeltaNet state in fp32 is 126 MB of traffic per token; bf16 state halves it but changes
  numerics.
- 64-channel activation groups for the experts: the mapping above keeps them inside a CU;
  confirm with the reference that the production quantization grouping holds for 512-wide
  experts.
- The Mistral go/no-go (`bench_twosync.hip`) has to pass first; this plan reuses its
  hand-offs.
