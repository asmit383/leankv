# One launch for all 32 layers: the persistent decoder kernel

Status: **the third version is faster.** [`decode_stream_layer.cu`](../leankv/teal/kernels/cuda/decode_stream_layer.cu) runs all 32 layers in one launch at 44.2 µs per layer against 54.3 for five kernels, and takes decode from 563.1 to **663.6 tokens/s** ([results](mi350x.md#all-32-layers-in-one-launch-26-december)).

This page records the two versions before it. Neither was faster than five kernels per layer, so neither is wired into decode. Code of the second: [`decode_layer.cu`](../leankv/teal/kernels/cuda/decode_layer.cu), test and timing: [`test_decode_layer.py`](../leankv/teal/kernels/cuda/test_decode_layer.py).

## Second version: one launch ordered by block index

58.6 µs per layer against 57.6 µs for the five-kernel path on the same box.

Blocks are laid out phase after phase, layer after layer (QKV 384, attention 32, o_proj 256, gate/up 896, down 896 per layer). A block issues its weight loads, then waits until the previous phase is complete, and only ever waits on lower-indexed blocks, which the hardware dispatches first, so there is no grid barrier and no deadlock. Completion is a two-level counter (64 sub-counters on separate lines, then one) whose finisher writes 16 copies of a done flag 4 KB apart; nothing is reset between tokens.

- Probe with the same tiles and dependencies but no arithmetic ([`bench_chain.hip`](../leankv/teal/kernels/cuda/bench_chain.hip)): 30.2 µs per layer, 3.6 TB/s. Two traps on the way: one counter for all producers (16.9 ms per token), and release atomics, which write back the whole L2 (9.3 ms).
- Real kernel: one layer is bit-identical to the five-kernel path (projections use the same two-wave split and summation order; down uses the down kernel's seven wave parts). 32 layers in one launch equal 32 one-layer launches bit for bit; against the five-kernel chain they differ by 1.4e-2 relative after 32 layers, from attention's different summation order.
- Where the 58.6 µs go, from the last block of one phase to the end of the next: QKV 8.1, attention 11.0, o_proj 5.5, gate/up 20.2, down 13.5. Each hand-off itself is 1.1 to 2.9 µs. The kernel uses 161 VGPRs (3 waves per SIMD), so too few later blocks are resident to have their weights in flight when a phase starts; gate/up and down then stream at 3 and 2.2 TB/s.
- Next: fewer registers (more resident blocks), and attention split over more blocks.

## First version: persistent workgroups with grid barriers

## Why

At 550.7 tokens/s a token is 164 kernels and 1.82 ms of kernel time. The projections take 84% of it and average 2.3 TB/s, while a long stream on the same GPU reads at 5.3 TB/s. The gap is per-kernel ramp-up and tail: every launch costs about 4.5 µs beyond the bytes it moves, and five launches per layer is 160 per token. A kernel that never ends can load the next phase's weights while the current phase finishes, so HBM never goes idle.

## Design

256 workgroups (one per compute unit) of seven one-wave slots loop over the layers. Each layer runs five phases separated by grid barriers:

| Phase | Work | Items |
|---|---|---:|
| P1 | input RMSNorm, QKV (W4A8), RoPE, new K/V row into the cache | 768 tiles |
| P2 | single-token attention, one workgroup per head | 32 heads |
| P3 | o_proj plus residual | 512 tiles |
| P4 | post-attention RMSNorm, gate/up, SiLU(gate)·up | 1,792 tiles |
| P5 | down, 7 parts per output tile; the last part to finish adds the parts in order plus the residual | 3,584 items |

- **Barrier:** per-workgroup arrival words, one polling workgroup raises a flag. 1.52 µs measured, against 1.72 µs for an empty kernel in a graph.
- **Cross-XCD data:** MI350X's eight L2 caches are not coherent with each other, so everything one phase writes and another reads goes through buffer loads and stores with `sc0 sc1` set. No device-scope fences are needed.
- **Prefetch:** each slot issues the next phase's weight loads after arriving at a barrier and before waiting at it. The next layer's QKV weights go straight into shared memory with `buffer_load_lds`.

## Measured (MI350X, 32 layers in one graph)

| Version | µs per layer | Scratch (spill) per lane |
|---|---:|---:|
| Five kernels per layer (production) | **56.6** | — |
| First single launch | 103.9 | 872 B |
| Lane index made opaque per layer: the compiler had hoisted every offset of every phase out of the layer loop | 98.6 | 644 B |
| Buffer loads instead of flat loads; next layer's QKV weights prefetched into shared memory | 92.6 | 488 B |
| Thread indices recomputed per layer and per phase; RMSNorm weights in shared memory | 79.1 | 296 B |
| No gate/up prefetch during attention | **75.7** | 52 B |

Correctness: one layer matches the five-kernel path (output relative error 2.4e-5, new K/V rows exact, other cache rows untouched). 32 layers in one launch equal 32 one-layer launches bit for bit. Still open: 32 chained layers differ from the five-kernel chain (relative error 6.5e-2); since the single launch equals 32 separate launches, the difference is not a race inside the launch.

## Why it is slower

Prefetching a phase into registers fills all 256 VGPRs and the compiler spills. The likely cost, read from the ISA rather than a profiler: a spill reload waits behind every weight load issued before it, because vector loads return in order, so the prefetch delays the very instruction that needs it.

## What the third version did about it

- Prefetched weights stay in registers, but only 16 of gate/up's 28 pages per wave are loaded ahead. That leaves three spilled registers per lane.
- Grid barriers became flags, so a consumer waits only for the inputs it reads.
- Its own 32-layer chain also differs from the five-kernel chain, and there the cause is rounding: changing the five-kernel path's attention output by ±1 fp16 step moves its layer output by 1.2e-2 with the test's random weights. On the real model the perplexity difference is 0.006. The 6.5e-2 mismatch of the first version was not traced separately.
