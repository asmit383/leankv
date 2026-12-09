"""Correctness of decode_attention_split.cu against a float32 reference.

    python test_attention_split.py

Checks every split count against the same kernel's splits=1 output and against a
float32 softmax reference, at short and full cache positions.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext  # noqa: E402

DIM = 128
HEADS, KV_HEADS, CAP = 32, 8, 256


def reference(q, K, V, pos, groups):
    p = int(pos.item()) + 1
    qh = q.view(HEADS, DIM).float()
    out = torch.zeros(HEADS, DIM, device=q.device, dtype=torch.float32)
    scale = 1.0 / (DIM ** 0.5)
    for h in range(HEADS):
        kv = h // groups
        s = (qh[h] @ K[0, kv, :p].float().t()) * scale
        w = torch.softmax(s, dim=0)
        out[h] = w @ V[0, kv, :p].float()
    return out


def main():
    torch.manual_seed(0)
    groups = HEADS // KV_HEADS
    q = (torch.randn(HEADS * DIM, device="cuda", dtype=torch.float16) * 0.2)
    K = (torch.randn(1, KV_HEADS, CAP, DIM, device="cuda", dtype=torch.float16) * 0.2)
    V = (torch.randn(1, KV_HEADS, CAP, DIM, device="cuda", dtype=torch.float16) * 0.2)

    ext = load_ext("decode_attention_split")
    base = load_ext("decode_attention")

    worst = 0.0
    for p in (0, 1, 17, 128, 254):
        pos = torch.tensor([p], device="cuda", dtype=torch.long)
        ref = reference(q, K, V, pos, groups)
        one = base.decode_attention(q, K, V, pos).view(HEADS, DIM).float()
        err1 = (one - ref).abs().max().item()
        worst = max(worst, err1)
        print(f"positions {p + 1:3d}  decode_attention   max abs {err1:.3e}")
        for splits in (1, 2, 4, 8):
            out = ext.decode_attention_split(q, K, V, pos, splits).view(HEADS, DIM).float()
            err = (out - ref).abs().max().item()
            worst = max(worst, err)
            print(f"              splits {splits}        max abs {err:.3e}")
    print(f"worst {worst:.3e}  {'PASS' if worst < 3e-3 else 'FAIL'}")
    sys.exit(0 if worst < 3e-3 else 1)


if __name__ == "__main__":
    main()