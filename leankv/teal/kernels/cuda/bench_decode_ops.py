"""Time every per-layer decode operator of the Mistral-7B int4 path on its own.

Synthetic weights with the real shapes, 32 copies of each (one per layer, so the
weights stream from HBM, not cache), replayed in one graph. Prints µs per call and
the effective bandwidth over the bytes each operator must read.

    python bench_decode_ops.py [--blockk 64] [--position 200]
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext, quantize_head_int8  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blockk", type=int, default=64)
ap.add_argument("--position", type=int, default=200)
ap.add_argument("--replays", type=int, default=50)
args = ap.parse_args()
L, CAP, GS = 32, 256, 128
torch.manual_seed(0)
ext = load_ext("sparse_int4_ext_wave64_direct", args.blockk)
attn = load_ext("decode_attention")
attn_split = load_ext("decode_attention_split")
head_gemv = load_ext("decode_head_gemv")


def packed(K, N):
    raw = torch.randint(0, 256, (K, N // 2), dtype=torch.uint8, device="cuda")
    scales = (torch.rand(K // GS, N, device="cuda") * 0.01).half()
    return ext.pack_weights(raw), scales


def timed(fn, label, nbytes):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(args.replays):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    us = a.elapsed_time(b) * 1000 / args.replays / L
    print(f"{label:34} {us:7.2f} us  {nbytes / 1e6:7.1f} MB  {nbytes / us / 1e6:6.2f} TB/s", flush=True)
    return us


x = (torch.randn(1, 1, 4096, device="cuda") * 0.5).half()
x14 = (torch.randn(1, 1, 14336, device="cuda") * 0.5).half()
res = torch.randn(1, 1, 4096, device="cuda").half()
norm_w = torch.rand(4096, device="cuda").half()
pos = torch.full((1,), args.position, dtype=torch.long, device="cuda")
cos = torch.rand(1, CAP, 128, device="cuda").half()
sin = torch.rand(1, CAP, 128, device="cuda").half()
total = 0.0

qkv = [packed(4096, 6144) for _ in range(L)]
keys = [torch.randn(1, 8, CAP, 128, device="cuda").half() for _ in range(L)]
vals = [torch.randn(1, 8, CAP, 128, device="cuda").half() for _ in range(L)]
qkv_bytes = qkv[0][0].numel() + qkv[0][1].numel() * 2
total += timed(lambda: [ext.qkv_rope(x, w, s, 0.0, cos, sin, pos, pos, keys[i], vals[i], norm=norm_w)
                        for i, (w, s) in enumerate(qkv)], "QKV + RoPE + norm", qkv_bytes)
timed(lambda: [ext.qkv_rope(x, w, s, 0.0, cos, sin, pos, pos, keys[i], vals[i])
               for i, (w, s) in enumerate(qkv)], "  (QKV + RoPE, no norm)", qkv_bytes)

q = (torch.randn(1, 1, 4096, device="cuda") * 0.5).half()
kv_bytes = 2 * 8 * (args.position + 1) * 128 * 2
total += timed(lambda: [attn.decode_attention(q, keys[i], vals[i], pos) for i in range(L)],
               f"attention @ {args.position}", kv_bytes)
for splits in (2, 4, 8):
    timed(lambda: [attn_split.decode_attention_split(q, keys[i], vals[i], pos, splits) for i in range(L)],
          f"  (attention, {splits} splits per head)", kv_bytes)

o = [packed(4096, 4096) for _ in range(L)]
o_bytes = o[0][0].numel() + o[0][1].numel() * 2
total += timed(lambda: [ext.sparse_int4_gemv(x, w, s, 0.0, res) for w, s in o], "o_proj + residual", o_bytes)

gu = [packed(4096, 28672) for _ in range(L)]
gu_bytes = gu[0][0].numel() + gu[0][1].numel() * 2
total += timed(lambda: [ext.sparse_int4_gemv(x, w, s, 0.0, None, True, norm_w) for w, s in gu],
               "gate/up + SiLU + norm", gu_bytes)
timed(lambda: [ext.sparse_int4_gemv(x, w, s, 0.0, None, True) for w, s in gu], "  (gate/up + SiLU, no norm)", gu_bytes)

dn = [packed(14336, 4096) for _ in range(L)]
dn_bytes = dn[0][0].numel() + dn[0][1].numel() * 2
total += timed(lambda: [ext.sparse_int4_gemv(x14, w, s, 0.0, res) for w, s in dn], "down + residual", dn_bytes)
print(f"{'per layer':34} {total:7.2f} us  -> {total * 32:7.1f} us per token for the 32 layers")

head = torch.randn(32768, 4096, device="cuda").half()
token = torch.zeros(1, 1, dtype=torch.long, device="cuda")


def lm_head():
    token.copy_(F.linear(x, head).argmax(-1))


L = 1   # one head, timed per call
timed(lambda: F.linear(x, head), "lm_head fp16 (hipBLASLt)", head.numel() * 2)
timed(lm_head, "lm_head fp16 + argmax + copy", head.numel() * 2)
head_q, head_s = quantize_head_int8(head)
timed(lambda: head_gemv.head_logits_fp16(x, head, norm_w, 1e-5), "lm_head fp16 GEMV + final norm", head.numel() * 2)
timed(lambda: head_gemv.head_logits_int8(x, head_q, head_s, norm_w, 1e-5), "lm_head int8 GEMV + final norm",
      head_q.numel() + head_s.numel() * 2)
