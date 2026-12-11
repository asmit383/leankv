"""Correctness of decode_attention_split.cu against a float32 reference.

    python test_attention_split.py

Sweeps every cache position 1..256 (cache_position 0..255) at splits 1, 2, 4 and 8, and
checks each output against a float32 softmax reference. Then replays the same call twice
per split count: the last-arriving block resets the head's ticket, so a replay must be
bit-identical (a ticket left set would make the wrong block combine, or none).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext  # noqa: E402

DIM = 128
HEADS, KV_HEADS, CAP = 32, 8, 256
TOL = 3e-3


def reference(q, K, V, pos, groups):
    p = int(pos.item()) + 1
    qh = q.view(HEADS, DIM).float()
    out = torch.zeros(HEADS, DIM, device=q.device, dtype=torch.float32)
    scale = 1.0 / (DIM ** 0.5)
    for kv in range(KV_HEADS):
        hs = slice(kv * groups, (kv + 1) * groups)
        s = (qh[hs] @ K[0, kv, :p].float().t()) * scale   # [groups, p]
        out[hs] = torch.softmax(s, dim=-1) @ V[0, kv, :p].float()
    return out


def main():
    torch.manual_seed(0)
    groups = HEADS // KV_HEADS
    q = (torch.randn(HEADS * DIM, device="cuda", dtype=torch.float16) * 0.2)
    K = (torch.randn(1, KV_HEADS, CAP, DIM, device="cuda", dtype=torch.float16) * 0.2)
    V = (torch.randn(1, KV_HEADS, CAP, DIM, device="cuda", dtype=torch.float16) * 0.2)

    ext = load_ext("decode_attention_split")
    base = load_ext("decode_attention")

    splits_list = (1, 2, 4, 8)
    worst = {s: 0.0 for s in splits_list}
    worst_one = 0.0
    bad = []
    for p in range(CAP):
        pos = torch.tensor([p], device="cuda", dtype=torch.long)
        ref = reference(q, K, V, pos, groups)
        err1 = (base.decode_attention(q, K, V, pos).view(HEADS, DIM).float() - ref).abs().max().item()
        worst_one = max(worst_one, err1)
        for splits in splits_list:
            out = ext.decode_attention_split(q, K, V, pos, splits).view(HEADS, DIM).float()
            err = (out - ref).abs().max().item()
            worst[splits] = max(worst[splits], err)
            if err > TOL:
                bad.append((p + 1, splits, err))

    print(f"decode_attention                worst max abs {worst_one:.3e}")
    for splits in splits_list:
        print(f"decode_attention_split {splits} splits  worst max abs {worst[splits]:.3e}")

    pos = torch.tensor([200], device="cuda", dtype=torch.long)
    for splits in (2, 4, 8):
        a = ext.decode_attention_split(q, K, V, pos, splits)
        b = ext.decode_attention_split(q, K, V, pos, splits)
        same = torch.equal(a, b)
        if not same:
            bad.append(("repeat", splits, (a - b).abs().max().item()))
        print(f"repeat splits {splits}            {'identical' if same else 'DIFFERENT'}")

    if bad:
        for item in bad[:10]:
            print("FAIL", item)
        sys.exit(1)
    worst_all = max(worst_one, *worst.values())
    print(f"worst {worst_all:.3e}  {'PASS' if worst_all < TOL else 'FAIL'}")
    sys.exit(0 if worst_all < TOL else 1)


if __name__ == "__main__":
    main()
