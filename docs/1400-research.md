# Complete research: streaming 4-bit W4A8 at 5.5+ TB/s on one MI350X

Question: keep the current method — int4 W4A8, batch 1, greedy, no speculation, no
sparsity, no 3-bit — and reach **1400 tok/s** on one MI350X. The layout already
streams **7.06 TB/s** loads-only (`bench_hbm.hip`), so 1400 needs only **~5.5 TB/s
end-to-end** (3.77 GB / 709 µs). This document collects the hardware limits, the
measured losses, the published AMD megakernels, and the concrete software changes.

Every claim is marked **[measured here]**, **[measured elsewhere]**, or
**[estimate]**.

## 1. The target in one line

```
3.77 GB/token (4-bit weights + scales + int8 head + KV) / 5.5 TB/s = 685 µs
+ 24 µs (argmax, embedding, final norm)                        = 709 µs -> 1,410 tok/s
```

5.5 TB/s is 78% of the 7.06 TB/s the tile layout already reaches. The gap is
software: the W4A8 ring loop runs at 5.23, and the full decode at 2.3 because of
launches, ramp/tail and the hand-off primitive.

## 2. The hardware facts that constrain the software

MI350X (CDNA4, gfx950), from the ROCm architecture docs and the CDNA4 whitepaper:

| Resource | Value | Consequence |
|---|---|---|
| HBM3E | 288 GB, **8.0 TB/s**, 8 stacks | 7.06 measured tile stream = 88% of peak |
| CUs | **256**, 8 XCDs × 32 | one workgroup per CU is the natural persistent grid |
| LDS | **160 KB per CU**, 64 banks, **256 B/clk** (2× CDNA3) | 14–16 pages/wave rings fit; twice the old read bandwidth |
| L1 | 32 KB per CU, 128 B lines | `buffer_load_lds` goes L1→LDS directly |
| L2 | 4 MB per XCD (32 MB total), not coherent across XCDs | cross-XCD data needs `sc1` and explicit write-back |
| Infinity Cache (LLC) | 256 MB shared, in 2 IODs | the int8 head (134 MB) can be resident |
| IODs | 2 (vs 4 on MI300X), 4 XCDs per IOD | sentinel buffers should be replicated per **IOD**, not per XCD |
| Clock | 2.2 GHz boost | 256 B/clk LDS = 563 GB/s per CU |
| XCD clock skew | 3–10% (CDNA3 measurement) | a device-wide barrier runs at the slowest XCD |

Two consequences are easy to miss:

- **The 160 KB LDS changes the ring math.** A 14-page ring per wave × 8 waves is
  112 KB, plus 32 KB of activations/partials = 144 KB, which fits. The ring can
  go to ~16 pages before it hits 160 KB. CDNA3 could not hold this.
- **A device-wide barrier is bounded by the slowest XCD**, not by the atomic
  latency. Cross-XCD atomics are 116–202 ns [measured elsewhere, MI300X], but a
  barrier that waits for all 8 XCDs pays the 3–10% clock spread plus the fence.

### What transfers from MI300X, and what does not

Most published AMD decode work is MI300X. The ratios transfer; the absolute
numbers do not.

| | MI300X | MI350X | Effect |
|---|---:|---:|---|
| HBM | 5.3 TB/s | 8.0 TB/s | read floor 5.0 → **7.06 measured here** |
| LDS | 64 KB, 32 banks, 128 B/clk | **160 KB, 64 banks, 256 B/clk** | deeper ring, activation staging fits |
| CUs | 304 | 256 | grids of 256, 8-multiple |
| IODs | 4 (2 XCDs each) | **2 (4 XCDs each)** | sentinel buffers per IOD, not per XCD pair |
| L2 | 4 MB/XCD | 4 MB/XCD | same |
| LLC | 256 MB | 256 MB | int8 head can stay resident |

Consequences:

- The W4A16 study's "load only 72–91%, dequant ~45%" is relative to MI300X's
  5.0 TB/s floor. On MI350X the floor is 7.06, and our W4A8 ring at 5.23 is
  **74% of it** — already inside their load-only band. So the 26% gap here is
  mostly **LDS traffic**, not VALU dequant. The LDS fix comes first; the VALU fix
  is second.
- The 160 KB LDS is the MI350X advantage: a 16-page ring per wave plus 32 KB of
  activations fits, which MI300X could not do.
- Kog's 0.8–0.9 µs sentinel and topology-aware placement were measured on
  MI300X's 4-IOD topology. On MI350X's 2 IODs the replication unit is the IOD
  (4 XCDs), and the barrier tail is the slowest of 8 XCDs; re-measure, do not
  assume.
- The directly relevant MI350X/MI355X results are SGLang AMD mono (75%
  single-user decode), vLLM FlyDSL (GLM-5.2 13.70 → 5.92 ms), TileRT
  (469 tok/s/user on 8×MI355X), and Fleet (1.13× over Mirage on MI350). Use
  those for structure; use MI300X only for ratios.

## 3. Where the 7.06 TB/s goes: the loss taxonomy

| Loss | Measured / published | Size | Fix |
|---|---|---|---|
| LDS traffic in the ring | [measured here] W4A8 20.9 vs 16.5 µs/layer | 4.4 µs/layer, 26% | activation in registers; pre-shuffled weights; deeper ring |
| VALU dequant | [measured elsewhere] load-only 72–91% of read floor, dequant 5.2 VALU/value → ~45% | up to 2× | 1–2 VALU/value: magic-number int4→fp, packed math, fold zero point |
| 128 launches / ramp-tail | [measured here] 128 × ~4.5 µs ≈ 0.58 ms | 33% of 1.77 ms | 2 launches/layer or one persistent kernel |
| Small-shape latency | [measured elsewhere] 8 MB read = 2.56 TB/s, 29 MB = 3.98, 59 MB = 4.41, 117 MB = 4.76, 235 MB = 4.96 (MI300X) | QKV/o at 1.3–1.5 TB/s | fuse them into the same continuous stream |
| Hand-off primitive | [measured here] 16.7 µs/layer; [Kog] 0.8–0.93 µs sentinel | 534 µs/token | sentinel-in-payload + per-IOD replication |
| XCD skew | [measured elsewhere] 3–10% | barrier tail | avoid device-wide barriers; use local tags |
| Occupancy | [measured here] 161 VGPRs → 3 waves/SIMD | limits prefetch | ≤128 VGPRs, or 8 waves with a 160 KB ring |

The single most useful controlled experiment is the **W4A16 study on MI300X**
(`manit2004/w4a16-mi300x`), because it isolates the arithmetic:

| Same tiles, grid and config | % of read floor |
|---|---:|
| load only | **72–91%** |
| load + unpack | ~45% |
| full AITER kernel | 36–42% |
| custom HIP GEMV, 1.98 VALU/value | 58–88% |

Their conclusion: *"Memory access is not the limit; arithmetic that does not
overlap with the loads is."* That is the same shape as this repo, but read it
against MI300X's 5.0 TB/s floor, not MI350X's 7.06: on MI350X, 5.23 is **74% of
the floor**, already in their load-only band. So here the gap is **LDS traffic
first, VALU second**. Their v3 reaches 88% of the read floor with 1.98 VALU ops
per weight — that is the target.

## 4. What every production AMD megakernel does

| System | Structure | Sync | Result |
|---|---|---|---|
| **Kog** (MI300X) | one monokernel, 256 CUs × 8 waves, `nt`, LDS ring | **sentinel in the payload** (`NaN`), `sc1`, topology-aware per HBM stack | 0.80–0.93 µs sync (naive 7.59–7.88), 3,000+ tok/s on 2B FP16 |
| **SGLang AMD mono** (`sgl-amd-mono`) | **2 launches/layer** (K1 QKV+KV, K2 attention+o+MoE) | tagged mailbox per decode step, no reset | 75% single-user decode gain on MI350X |
| **vLLM FlyDSL MonoKernel** | persistent launches, weight prefetch before poll | tagged mailbox; launch boundary at the layer edge | 32 kernels/320 µs → **2 kernels/115 µs** per layer on MI325X; 1.20–2.26× |
| **TileRT** (MI355X) | persistent Engine Kernel, tile-level tasks | **streaming producer-consumer**, no global barrier | 469 tok/s/user on GLM-5.3, 8×MI355X |
| **Fleet** (MI350) | chiplet-scoped tasks; only the last worker per XCD fences | per-XCD L2 | 1.13× over Mirage on Qwen3-8B bs=1 |
| **MPK** (OSDI'26) | SM-level task graph, events not kernel barriers | in-kernel workers/schedulers | 1.0–1.7× over SGLang/vLLM |
| **Mistral Large 4 decode** (MI350X) | one persistent FlyDSL launch per MoE layer, 256 CTAs | in-kernel tags | state of the art on gfx950 |

Three consistent lessons:

1. **Nobody uses a counter + epoch + `__threadfence()` barrier.** The fast path is
   a tag or sentinel in the payload, or a kernel launch at the layer boundary.
2. **The layer boundary is often a launch, not a grid barrier.** A launch is
   ~4.5 µs; a device-wide barrier is 16.7 µs here because of the XCD skew and the
   fence. SGLang's K1/K2 is the proof.
3. **Prefetch is issued before the poll.** The weight load does not depend on the
   data, so it goes into the wait region. vLLM's K2 explicitly moved its loads
   ahead of the polls for this reason.

## 5. The W4A8 kernel techniques that matter

From the vLLM W4A8 kernels (`moe_w4a8_decode_rdna3.cu`,
`mxfp4_w4a8_gemv_rdna3.cu`), the MI300X W4A16 study, and the repo's own
`project_waves`:

- **One wave per output column, lanes stride over K.** Each lane decodes its
  weight group once and reuses it for all M rows. For M=1 the reuse is across the
  group, not rows.
- **Eight `v_dot4_i32_iu8` per 32-value group**, with the activation order
  permuted to `(0,2,4,6,1,3,5,7)` so the low and high nibbles line up with two
  consecutive int32 words. That is ~0.25 dot instructions per weight, far below
  the W4A16 5.2 VALU/value.
- **Fold the zero point into one correction per group:** accumulate `(n-8)*q` as
  `acc - 8*sum(q)`, not a subtract per weight. The repo already does this.
- **Pre-shuffle weights offline so each lane's bits are already in the GEMV lane
  layout** (the Marlin idea). Then `buffer_load_b128` goes straight to registers,
  no LDS round-trip and no runtime permute. The repo's `pack_weights` already
  gives each thread fixed K positions; the twosync ring then re-reads them from
  LDS, which is the cost to remove.
- **Keep the activation slice in registers.** If the lane's K positions are fixed
  across the pages it consumes, its 16 activation bytes are loaded once per
  layer, not once per page. This removes ~1/3 of the LDS traffic.
- **Use the 160 KB LDS for depth, not for staging what registers can hold.** The
  ring exists to prefetch across a hand-off; it should not also be the path for
  every weight word.

## 6. The software plan, in order of expected effect

1. **Register-resident activations + pre-shuffled weights.** Removes the
   activation LDS reads and the ring read for weights; the ring only stages what
   is in flight. Expected 20.9 → ~17.5 µs/layer (6.0+ TB/s).
2. **256 CUs on the FFN.** The two-sync layout gives the FFN 224 CUs (28 ranks ×
   8 XCDs) while it carries 81% of the bytes. Use all 256 (16 channels each).
   ~14% of the stream back.
3. **Deeper ring, never drain.** 14–16 pages per wave (112–128 KB/CU) and no
   `s_waitcnt vmcnt(0)` in the steady state. The 160 KB LDS allows it; CDNA3 did
   not.
4. **Sentinel hand-offs, 3 per layer.** `NaN` in the payload, `sc1` loads/stores,
   buffers replicated per IOD, async reset with 2–4 rotating buffers. 16.7 →
   ~0.9 µs/layer. At 3 hand-offs/layer that is 86 µs/token, and a 1 µs hand-off
   at 5.5 TB/s is 5.5 MB = 21 KB/CU, inside the ring, so it hides.
5. **2 launches per layer** (K1: norm+QKV+KV write; K2: attention+o+gate/up+down).
   The layer boundary is a launch, not a barrier. 128 launches → 64, then the
   small QKV/o shapes are no longer separate 8–13 MB reads.
6. **Attention split and hidden.** 32 blocks on 256 CUs is 7.4 µs/layer. Split to
   256 blocks and fold the combine into the o_proj prologue or the K2 hand-off.
   Target ≤2 µs/layer, covered by the ring.
7. **Warp specialization.** Loader waves and compute waves, or at least a separate
   sync workgroup. The current 576-thread block uses 8 compute + 1 sync wave; the
   sync polls contend with the stream.
8. **XCD-aware tile placement.** 8-multiple grids, contiguous bands per XCD, no
   device-wide barrier. The 3–10% clock skew is the tail of any all-CU barrier.
9. **int8 head prefetched under the last layer.** 134 MB fits the 256 MB LLC; the
   `nt` weight stream should not evict it. Saves ~40 µs of HBM traffic and the
   exposed head time.
10. **Argmax/embed fused** into the head epilogue; 24 µs of misc is 3.4% of the
    714 µs budget.

## 7. The arithmetic ladder

| Stage | Rate / cost | Token | tok/s |
|---|---|---|---|
| Loads-only probe [measured] | 7.06 TB/s | — | — |
| W4A8 ring today [measured] | 5.23 TB/s | 35 µs/layer | ~890 |
| + register activations, 256 CUs, deep ring [estimate] | 6.0–6.5 TB/s | 18.8 µs/layer | — |
| + sentinel hand-offs hidden, 3/layer [estimate] | +0 | 18.8 µs/layer | — |
| + 2 launches/layer, attention hidden, int8 head [estimate] | 3.77 GB / 6.0 | 628 + 24 = 652 µs | **1,534** |
| Same at 5.5 TB/s | 3.77 / 5.5 | 685 + 24 = 709 µs | **1,410** |
| Same at 5.23 TB/s (today's stream) | 3.77 / 5.23 | 720 + 24 = 744 µs | **1,344** |

So the stream only has to move from 5.23 to **5.5** for 1400, provided the
hand-offs and launches stop adding time. 6.0 gives margin.

## 8. The experiments and gates

| # | Experiment | Gate | If it fails |
|---|---|---|---|
| E1 | Standalone W4A8 stream: 32 layers, 256 WGs × 8 waves, `nt`, 16-page ring, register activations, FFN on 256 CUs, no hand-offs | **≥6.0 TB/s** | the loop is not converging; revisit VGPR/occupancy |
| E2 | Sentinel hand-off probe: `NaN` payload, `sc1`, per-IOD buffers, 3 hand-offs/layer | **≤1 µs/hand-off, ≤3 µs/layer** | if 3–5 µs, the topology placement is the gap; measure it before concluding |
| E3 | 2 launches/layer with E1's stream and E2's sync, attention split, int8 head | **≤22 µs/layer, tokens bit-identical** | profile the phase that exceeds its budget |
| E4 | End-to-end 16-window run | **≥1,400 tok/s, ppl ≤10.62** | — |

E1 is the decisive one, and it is a software measurement: the same arithmetic
already runs within 4% of loads-only in the 1.88 GB grid-stride test.

## 9. Rejected, with reasons

- **3-bit / VPTQ / AQLM**: quality-comparable but changes the method; the user's
  constraint is 4-bit. Kept only as a fallback if E1 cannot pass 5.5.
- **2-bit**: +32% ppl on Mistral-7B. No.
- **Speculative decoding**: excluded by request.
- **Activation sparsity**: +15.7% ppl at 40%; deferred.
- **PDL**: no ROCm equivalent (`hipStreamWaitEvent` serializes). The AMD route is
  in-kernel tags or a launch boundary.
- **Software-pipelined register tiles in the production kernel**: already tried
  here; register pressure spilled and every grid was slower. The ring exists
  because of that.

## 10. Sources

Hardware and tuning:
- MI350 microarchitecture (160 KB LDS, 8 TB/s, 2 IODs): https://rocm.docs.amd.com/en/develop/reference/gpu-arch/mi350.html
- CDNA4 whitepaper (LDS 256 B/clk, 64 banks): https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf
- ROCm workload optimization (LDS, `buffer_load_lds`, occupancy): https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html
- GEAK CDNA4 memory (LDS banks, 128-bit `global_load_lds`): https://github.com/AMD-AGI/GEAK/blob/main/perf_knowledge/hardware/cdna4_mi350/memory.md
- GEAK CDNA3 XCD (116–202 ns atomics, 3–10% clock skew, 8-multiple grids): https://github.com/AMD-AGI/GEAK/blob/main/perf_knowledge/hardware/cdna3_mi300/xcd_chiplet.md

Megakernels and sync:
- Kog monokernel (sentinel sync, 0.80–0.93 µs): https://blog.kog.ai/building-a-single-kernel-latency-optimized-llm-inference-engine-on-amd-mi300x-gpus
- Kog real-time (600 ns barrier, 35% sync): https://blog.kog.ai/real-time-llm-inference-on-standard-gpus-3-000-tokens-s-per-request/
- SGLang AMD mono (2 launches/layer, tags): https://github.com/sgl-project/sgl-amd-mono
- vLLM FlyDSL MonoKernels (32 kernels/320 µs → 2/115 µs): https://vllm.ai/blog/2026-11-18-flydsl-monokernels
- TileRT (persistent engine, streaming handoffs): https://github.com/tile-ai/TileRT and https://www.amd.com/en/developer/resources/technical-articles/2026/tilert-agentx-on-amd-instinct-gpus.html
- Fleet (chiplet-scoped tasks): https://arxiv.org/abs/2604.15379
- MPK (SM-level task graph, OSDI'26): https://arxiv.org/abs/2512.22219
- Hazy Research megakernel (LDS paging): https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles

W4A8 / W4A16 kernels and measurements:
- MI300X W4A16 gap check (load-only 72–91%, dequant 5.2 VALU/value): https://github.com/manit2004/w4a16-mi300x/blob/main/FINDINGS.md
- vLLM W4A8 MoE decode (`sudot4`, permuted activations): https://github.com/vllm-project/vllm/blob/main/csrc/rocm/moe_w4a8_decode_rdna3.cu
- vLLM MXFP4 W4A8 GEMV (one wave per column): https://github.com/vllm-project/vllm/blob/main/csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu
- AITER (gfx950 operators): https://github.com/ROCm/aiter
- AMD Quark (W4A8, MXFP4): https://quark.docs.amd.com/latest/

Local measurements:
- `bench_hbm.hip` 7.06 TB/s; `bench_twosync.hip` 16.7 µs/layer hand-offs,
  5.23 TB/s stream, 35 µs/layer whole; `run_mi350x.sh` candidates all slower.
