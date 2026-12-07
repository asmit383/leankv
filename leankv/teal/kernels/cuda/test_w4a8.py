"""W4A8 projections of sparse_int4_ext_wave64_direct.cu against a float reference.

The reference applies the kernel's activation quantization (int8 per 64-row split,
s = max|x| / 127, round half to even, TEAL threshold first) and the int4 group-128
weights in fp32, so only fp16 output rounding separates them. Covers the Mistral shapes:
o_proj and down with the residual, gate/up with SiLU, gate/up with the fused RMSNorm,
thresholds 0 and 0.3, repeated calls and graph replay.

    python test_w4a8.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

GS = 128
torch.manual_seed(0)
ext = load_ext("sparse_int4_ext_wave64_direct", 64)


def quantize(W):
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous(), scale.squeeze(2).t().contiguous().half()


def dequant(packed, scale):
    lo, hi = (packed & 15).float() - 8, (packed >> 4).float() - 8
    return torch.stack((lo, hi), -1).flatten(1) * scale.float().repeat_interleave(GS, 0)   # [K, N]


def quantize_activations(x, threshold):
    v = x.float().flatten()
    v = torch.where(v.abs() <= threshold, torch.zeros_like(v), v).reshape(-1, 64)
    m = v.abs().amax(1, keepdim=True)
    inv = torch.where(m > 0, 127 / m, torch.zeros_like(m))
    q = torch.round(v * inv).clamp(-127, 127)
    return (q * (m / 127)).flatten()


def rms(x, weight, eps=1e-5):
    xf = x.float().flatten()
    inv = torch.rsqrt(xf.pow(2).mean() + eps)
    return ((xf * inv).half().float() * weight.float()).half()


failures = 0
res = torch.randn(1, 1, 4096, device="cuda").half()
norm = (torch.rand(4096, device="cuda") + 0.5).half()
for K, N, kind in ((4096, 4096, "o_proj"), (4096, 28672, "gate"), (4096, 28672, "gate_norm"), (14336, 4096, "down")):
    packed, scale = quantize(torch.randn(N, K, device="cuda") * 0.02)
    tiled = ext.pack_weights(packed)
    W = dequant(packed, scale)
    x = (torch.randn(1, 1, K, device="cuda") * 0.7).half()
    for t in (0.0, 0.3):
        if kind == "gate_norm":
            xin = rms(x, norm)
            out = [ext.sparse_int4_gemv(x, tiled, scale, t, None, True, norm) for _ in range(3)]
        elif kind == "gate":
            xin = x
            out = [ext.sparse_int4_gemv(x, tiled, scale, t, None, True) for _ in range(3)]
        else:
            xin = x
            out = [ext.sparse_int4_gemv(x, tiled, scale, t, res) for _ in range(3)]
        y = quantize_activations(xin, t) @ W
        if kind.startswith("gate"):
            ref = F.silu(y[0::2].half().float()) * y[1::2].half().float()
        else:
            ref = y.half().float() + res.float().flatten()
        got = out[0].float().flatten()
        err = ((got - ref).abs().max() / ref.abs().max()).item()
        same = all(torch.equal(out[0], o) for o in out[1:])
        ok = err < 3e-3 and same
        failures += not ok
        print(f"{'ok ' if ok else 'BAD'} {kind:9} K={K:5} N={N:5} t={t}: rel err {err:.2e}, repeatable {same}")

# graph replay with a new input each time
packed, scale = quantize(torch.randn(4096, 14336, device="cuda") * 0.02)
tiled, W = ext.pack_weights(packed), dequant(packed, scale)
x = torch.zeros(1, 1, 14336, device="cuda").half()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ext.sparse_int4_gemv(x, tiled, scale, 0.0, res)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = ext.sparse_int4_gemv(x, tiled, scale, 0.0, res)
for step in range(3):
    x.copy_((torch.randn(1, 1, 14336, device="cuda") * 0.7).half())
    g.replay()
    torch.cuda.synchronize()
    ref = (quantize_activations(x, 0.0) @ W).half().float() + res.float().flatten()
    err = ((y.float().flatten() - ref).abs().max() / ref.abs().max()).item()
    failures += err >= 3e-3
    print(f"{'ok ' if err < 3e-3 else 'BAD'} graph replay {step}: rel err {err:.2e}")

print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
