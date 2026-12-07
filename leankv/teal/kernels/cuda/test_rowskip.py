"""Correctness of sparse_int4_rowskip.cu on synthetic data, any GPU (CUDA or ROCm).

Covers the Mistral MLP shapes, all four tile widths (64-512 bytes), automatic and
explicit splits, the plain / residual / SiLU-gate epilogues, thresholds from 0 to
everything-pruned, repeated calls (bitwise identical) and CUDA-graph replay.

    python test_rowskip.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

GS = 128
torch.manual_seed(0)
ext = load_ext("sparse_int4_rowskip")


def quantize(W):
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous(), scale.squeeze(2).t().contiguous().half()


def reference(x, packed, scale, t, residual, gate):
    lo, hi = (packed & 15).float() - 8, (packed >> 4).float() - 8
    w = torch.stack((lo, hi), -1).flatten(1) * scale.float().repeat_interleave(GS, 0)
    xf = x.float().flatten()
    y = (xf * (xf.abs() > t)) @ w
    if gate:
        return F.silu(y[0::2]) * y[1::2]
    return y + residual.float().flatten() if residual is not None else y


failures = 0
for K, N, gate, res in ((4096, 28672, True, False), (14336, 4096, False, True), (4096, 4096, False, False)):
    packed, scale = quantize(torch.randn(N, K, device="cuda") * 0.02)
    x = (torch.randn(1, 1, K, device="cuda") * 0.5).half()
    residual = torch.randn(1, 1, N, device="cuda").half() if res else None
    for tile in (64, 128, 256, 512):
        tiled = ext.pack_weights(packed, tile)
        for split in (0, 512, K // 4 if K // 4 <= 4096 else 2048) + ((K,) if K <= 4096 else ()):
            for t in (0.0, 0.3, 0.67, 10.0):
                ref = reference(x, packed, scale, t, residual, gate)
                outs = [ext.sparse_int4_gemv(x, tiled, scale, t, residual, gate, split).float().flatten()
                        for _ in range(3)]
                err = ((outs[0] - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
                same = all(torch.equal(outs[0], o) for o in outs[1:])
                ok = (err < 3e-3 or ref.abs().max() == 0) and same
                failures += not ok
                print(f"{'ok ' if ok else 'BAD'} K={K:5} N={N:5} gate={gate:d} res={res:d} tile={tile:3} "
                      f"split={split:4} t={t:5}: rel err {err:.1e}, repeatable {same}")

# graph replay: capture once, change x in place, replay
raw, scale = quantize(torch.randn(28672, 4096, device="cuda") * 0.02)
packed = ext.pack_weights(raw)
x = (torch.randn(1, 1, 4096, device="cuda") * 0.5).half()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ext.sparse_int4_gemv(x, packed, scale, 0.3, None, True)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = ext.sparse_int4_gemv(x, packed, scale, 0.3, None, True)
for _ in range(3):
    x.copy_((torch.randn(1, 1, 4096, device="cuda") * 0.5).half())
    g.replay()
    torch.cuda.synchronize()
    ref = reference(x, raw, scale, 0.3, None, True)
    err = ((y.float().flatten() - ref).abs().max() / ref.abs().max()).item()
    failures += err >= 3e-3
    print(f"{'ok ' if err < 3e-3 else 'BAD'} graph replay: rel err {err:.1e}")

print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
