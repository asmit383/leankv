"""qkv_attend (QKV, RoPE and single-token attention in one launch) against qkv_rope followed by
decode_attention, at Mistral's shapes with random int4 weights, at several cache positions,
eagerly and from a replayed graph; then both are timed for 32 layers in a graph.

    python test_qkv_attend.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

torch.manual_seed(0)
direct = load_ext("sparse_int4_ext_wave64_direct", 64)
attention = load_ext("decode_attention")
CAP, L = 256, 32


def quantize(weight, group=128):   # symmetric int4 per group of 128 inputs, as test_decode_layer.py
    n, k = weight.shape
    grouped = weight.float().reshape(n, k // group, group)
    scale = (grouped.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (grouped / scale).round().clamp(-8, 7).reshape(n, k)
    u = (q + 8).to(torch.uint8).t().contiguous()
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return direct.pack_weights(packed), scale.squeeze(2).t().contiguous().half()


w, s = quantize(torch.randn(6144, 4096, device="cuda") * 0.02)
norm = (torch.rand(4096, device="cuda") + 0.5).half()
theta = 1e6 ** (-torch.arange(0, 128, 2, device="cuda").float() / 128)
angles = torch.arange(CAP, device="cuda").float()[:, None] * theta[None]
emb = torch.cat((angles, angles), -1)
cos, sin = emb.cos().half()[None].contiguous(), emb.sin().half()[None].contiguous()
keys0 = (torch.randn(1, 8, CAP, 128, device="cuda") * 0.5).half()
values0 = (torch.randn(1, 8, CAP, 128, device="cuda") * 0.5).half()
tickets = torch.zeros(80 * 32, dtype=torch.int32, device="cuda")
partials = torch.empty(32 * 4 * 132, device="cuda")
failures = 0

for pos in (0, 1, 63, 128, 200, 255):
    h = torch.randn(1, 1, 4096, device="cuda").half()
    p = torch.tensor([pos], device="cuda")
    kr, vr, kf, vf = keys0.clone(), values0.clone(), keys0.clone(), values0.clone()
    q = direct.qkv_rope(h, w, s, 0.0, cos, sin, p, p, kr, vr, norm=norm)
    ref = attention.decode_attention(q.contiguous(), kr, vr, p).float().flatten()
    for attempt in range(2):   # the tickets must be back at zero after a launch
        out = direct.qkv_attend(h, w, s, 0.0, cos, sin, p, p, kf, vf, tickets, partials, norm=norm).float().flatten()
        torch.cuda.synchronize()
        err = ((out - ref).abs().max() / ref.abs().max()).item()
        ok = err < 2e-3 and torch.equal(kf, kr) and torch.equal(vf, vr) and int(tickets.abs().sum()) == 0
        failures += not ok
        print(f"{'ok ' if ok else 'BAD'} position {pos:3d} launch {attempt}: rel err {err:.2e}, caches equal "
              f"{torch.equal(kf, kr) and torch.equal(vf, vr)}, tickets reset {int(tickets.abs().sum()) == 0}")

# graph replay, 32 layers each with its own cache, against the two-kernel path
pos = torch.tensor([200], device="cuda")
h = torch.randn(1, 1, 4096, device="cuda").half()
caches = [(keys0.clone(), values0.clone()) for _ in range(L)]
layer_tickets = [torch.zeros(80 * 32, dtype=torch.int32, device="cuda") for _ in range(L)]


def fused():
    return [direct.qkv_attend(h, w, s, 0.0, cos, sin, pos, pos, k, v, t, partials, norm=norm)
            for (k, v), t in zip(caches, layer_tickets)]


def two_kernels():
    return [attention.decode_attention(direct.qkv_rope(h, w, s, 0.0, cos, sin, pos, pos, k, v, norm=norm).contiguous(),
                                       k, v, pos) for k, v in caches]


def timed(fn, label):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    for _ in range(3):
        graph.replay()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(20):
        graph.replay()
    b.record()
    torch.cuda.synchronize()
    print(f"{label:34} {a.elapsed_time(b) * 1000 / 20 / L:6.2f} us per layer")
    return result


ref = timed(two_kernels, "qkv_rope + decode_attention")
out = timed(fused, "qkv_attend")
err = max(((o.float() - r.float()).abs().max() / r.float().abs().max()).item() for o, r in zip(out, ref))
ok = err < 2e-3
failures += not ok
print(f"{'ok ' if ok else 'BAD'} graph replay, 32 layers: rel err {err:.2e}")
print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
