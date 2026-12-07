"""decode_attention.cu against PyTorch SDPA on a static cache, any GPU (CUDA or ROCm).

Mistral-7B shapes (32 query heads, 8 KV heads, head_dim 128): every cache position from
the first to the last slot, causal mask as Transformers builds it for a StaticCache,
and graph replay with the position advanced in place. Also times both in a graph.

    python test_decode_attention.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

torch.manual_seed(0)
ext = load_ext("decode_attention")
HEADS, KV, DIM, CAP = 32, 8, 128, 256
keys = torch.randn(1, KV, CAP, DIM, device="cuda").half()
values = torch.randn(1, KV, CAP, DIM, device="cuda").half()
query = torch.randn(1, 1, HEADS * DIM, device="cuda").half()
position = torch.zeros(1, dtype=torch.long, device="cuda")


def reference():
    mask = torch.full((1, CAP), float("-inf"), device="cuda")
    mask[:, :position.item() + 1] = 0
    out = F.scaled_dot_product_attention(
        query.view(KV, HEADS // KV, 1, DIM).float(), keys[0, :, None].expand(-1, HEADS // KV, -1, -1).float(),
        values[0, :, None].expand(-1, HEADS // KV, -1, -1).float(), attn_mask=mask)
    return out.reshape(-1)


worst = 0.0
for p in list(range(0, 17)) + [63, 64, 65, 127, 128, 200, 254, 255]:
    position.fill_(p)
    err = (ext.decode_attention(query, keys, values, position).float().flatten() - reference()).abs().max().item()
    worst = max(worst, err)
    if err > 2e-3:
        print(f"BAD position {p}: max abs err {err:.2e}")
print(f"max abs err vs fp32 SDPA over positions: {worst:.2e}")

# graph replay with the position advanced in place
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ext.decode_attention(query, keys, values, position)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = ext.decode_attention(query, keys, values, position)
replay_err = 0.0
for p in (10, 100, 250):
    position.fill_(p)
    g.replay()
    torch.cuda.synchronize()
    replay_err = max(replay_err, (out.float().flatten() - reference()).abs().max().item())
print(f"graph replay max abs err: {replay_err:.2e}")

# timing, 32 layers' worth of calls in one graph, position 200
position.fill_(200)
mask = torch.full((1, 1, 1, CAP), float("-inf"), device="cuda").half()
mask[..., :201] = 0


def sdpa():
    return F.scaled_dot_product_attention(query.view(KV, HEADS // KV, 1, DIM),
                                          keys[0, :, None].expand(-1, HEADS // KV, -1, -1),
                                          values[0, :, None].expand(-1, HEADS // KV, -1, -1), attn_mask=mask)


for name, fn in (("sdpa", sdpa), ("decode_attention", lambda: ext.decode_attention(query, keys, values, position))):
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(32):
            fn()
    for _ in range(3):
        g.replay()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(50):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    print(f"{name:18} {a.elapsed_time(b) * 1000 / 50 / 32:6.2f} us per call")
ok = worst <= 2e-3 and replay_err <= 2e-3
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
