"""decode_head.cu greedy_advance against torch.argmax, any GPU (CUDA or ROCm).

Random logits, a planted maximum at the first and last index, exact ties (torch picks
the first), a vocabulary that is not a multiple of 8, and graph replay with the logits
changed in place.

    python test_decode_head.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

torch.manual_seed(0)
ext = load_ext("decode_head")
failures = 0


def check(logits, label):
    global failures
    token = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    pos = torch.full((1,), 7, dtype=torch.long, device="cuda")
    ext.greedy_advance(logits, token, pos)
    want = logits.float().argmax(-1).item()
    ok = token.item() == want and pos.item() == 8
    failures += not ok
    print(f"{'ok ' if ok else 'BAD'} {label}: got {token.item()}, torch {want}, pos {pos.item()}")


for vocab in (32768, 32000, 32771):
    logits = torch.randn(1, 1, vocab, device="cuda").half()
    check(logits, f"random, vocab {vocab}")
    logits[..., 0] = 60000
    check(logits, f"max at index 0, vocab {vocab}")
    logits[..., 0] = 0
    logits[..., -1] = 60000
    check(logits, f"max at last index, vocab {vocab}")
    logits.fill_(1.0)
    logits[..., 5000] = 2.0
    logits[..., 9000] = 2.0
    logits[..., 31000] = 2.0
    check(logits, f"three-way tie, vocab {vocab}")

# graph replay
logits = torch.randn(1, 1, 32768, device="cuda").half()
token = torch.zeros(1, 1, dtype=torch.long, device="cuda")
pos = torch.zeros(1, dtype=torch.long, device="cuda")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ext.greedy_advance(logits, token, pos)
torch.cuda.current_stream().wait_stream(s)
pos.zero_()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    ext.greedy_advance(logits, token, pos)
for step in range(3):
    logits.copy_(torch.randn(1, 1, 32768, device="cuda").half())
    g.replay()
    torch.cuda.synchronize()
    ok = token.item() == logits.float().argmax(-1).item() and pos.item() == step + 1
    failures += not ok
    print(f"{'ok ' if ok else 'BAD'} graph replay {step}: token {token.item()}, pos {pos.item()}")

print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
