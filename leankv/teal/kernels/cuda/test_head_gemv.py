"""Correctness of decode_head_gemv.cu on any CUDA or ROCm GPU.

Checks the fused-RMSNorm fp16 head GEMV and the W8A16 int8 variant against a
float64 reference of the same roundings the kernel uses, then checks that the
greedy token is unchanged.

    python test_head_gemv.py               # synthetic 32768 x 4096 head
    python test_head_gemv.py --n 4096      # faster, smaller vocabulary
    python test_head_gemv.py --model mistralai/Mistral-7B-v0.3
                                           # real head weights + a real hidden state
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext  # noqa: E402

K = 4096
EPS = 1e-5
GROUP = 128


def norm_roundings(x, nw, eps=EPS):
    """The kernel's normalization: fp32 sum, fp32 rsqrt, then two fp16 roundings."""
    xf = x.double().reshape(-1)
    inv = (1.0 / torch.sqrt((xf * xf).mean() + eps)).float()
    xn = (xf.float() * inv).half()
    xn = (xn.float() * nw.float()).half()
    return xn


def quantize_int8(W, group=GROUP):
    n, k = W.shape
    Wg = W.float().reshape(n, k // group, group)
    scale = (Wg.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-127, 127).reshape(n, k)
    return q.to(torch.int8), scale.squeeze(-1).half()


def report(name, got, ref):
    got = got.float().double()
    ref = ref.double()
    err = (got - ref).abs()
    rel = (err / ref.abs().clamp_min(1e-6)).max().item()
    cos = torch.nn.functional.cosine_similarity(got.view(1, -1), ref.view(1, -1)).item()
    top1 = (got.argmax().item() == ref.argmax().item())
    top10 = set(got.topk(10).indices.tolist()) == set(ref.topk(10).indices.tolist())
    print(f"  {name:24s} max abs {err.max().item():.4e}  max rel {rel:.4e}  "
          f"cos {cos:.8f}  argmax {'ok' if top1 else 'DIFF'}  top10 {'ok' if top10 else 'DIFF'}")
    return top1, top10


def synthetic(ext, n):
    torch.manual_seed(0)
    x = torch.randn(1, 1, K, device="cuda", dtype=torch.float16)
    nw = (torch.rand(K, device="cuda", dtype=torch.float16) * 0.5 + 0.5)
    W = (torch.randn(n, K, device="cuda", dtype=torch.float32) * 0.02).half()

    xn = norm_roundings(x, nw)
    ref = xn.double() @ W.double().t()

    print(f"synthetic head {n} x {K}")
    logits = ext.head_logits_fp16(x, W, nw, EPS)
    report("fp16", logits, ref)

    Wq, scales = quantize_int8(W)
    deq = Wq.float() * scales.float().repeat_interleave(GROUP, dim=1)
    ref8 = xn.double() @ deq.double().t()
    logits8 = ext.head_logits_int8(x, Wq.to(torch.int8), scales, nw, EPS)
    report("int8 W8A16", logits8, ref8)

    # int8 vs the fp16 head: the actual deployment comparison
    agree = (logits8.argmax().item() == logits.argmax().item())
    print(f"  int8 argmax vs fp16 head: {'ok' if agree else 'DIFF'}")

    for label, fn, nbytes in (("fp16", lambda: ext.head_logits_fp16(x, W, nw, EPS), n * K * 2),
                              ("int8", lambda: ext.head_logits_int8(x, Wq, scales, nw, EPS), n * K)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 20 * 1e3
        print(f"  {label} stream: {ms:7.3f} ms  {nbytes / ms * 1e-6:6.1f} GB/s (this GPU's HBM)")
    return agree


def pre_norm(model):
    """Capture the input to the final RMSNorm (what the fused head actually consumes)."""
    box = {}
    handle = model.model.norm.register_forward_pre_hook(lambda m, inp: box.__setitem__("x", inp[0]))
    return box, handle


def real_model(ext, name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading {name}")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda")
    W = model.lm_head.weight.detach()
    nw = model.model.norm.weight.detach()
    eps = model.model.norm.variance_epsilon
    ids = tok("Explain memory-bound GPU kernels in detail:", return_tensors="pt").input_ids.cuda()

    box, handle = pre_norm(model)
    with torch.no_grad():
        out = model(ids)
    handle.remove()
    h = box["x"][:, -1].reshape(-1)          # un-normalized final hidden state
    ref = out.logits[:, -1].float()

    ref64 = norm_roundings(h, nw).double() @ W.double().t()
    logits = ext.head_logits_fp16(h, W, nw, eps)
    print(f"real head, last prompt token (norm weight rms {nw.float().pow(2).mean().sqrt():.3f})")
    report("fp16", logits, ref64)
    stock_top1 = ref.argmax(-1).item()
    ours = logits.argmax().item()
    print(f"  stock argmax {stock_top1}, ours {ours}, {'ok' if stock_top1 == ours else 'DIFF'}")

    # W8A16 head against the same logits
    Wq, scales = quantize_int8(W)
    logits8 = ext.head_logits_int8(h, Wq, scales, nw, eps)
    report("int8 W8A16", logits8, ref64)
    print(f"  int8 argmax vs stock: {'ok' if logits8.argmax().item() == stock_top1 else 'DIFF'}")

    # full-model token check across a short greedy continuation
    steps = 16
    a, b = ids.clone(), ids.clone()
    with torch.no_grad():
        for _ in range(steps):
            box, handle = pre_norm(model)
            out = model(a)
            handle.remove()
            la = out.logits[:, -1].argmax(-1, keepdim=True)
            x = box["x"][:, -1].reshape(-1)
            lb = ext.head_logits_fp16(x, W, nw, eps).argmax().view(1, 1)
            a = torch.cat([a, la], dim=1)
            b = torch.cat([b, lb], dim=1)
    same = torch.equal(a, b)
    print(f"  {steps} greedy tokens vs stock: {'identical' if same else 'DIFFER'}")
    if not same:
        print("   stock:", a[0, ids.shape[1]:].tolist())
        print("   ours :", b[0, ids.shape[1]:].tolist())
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    ext = load_ext("decode_head_gemv")
    ok = synthetic(ext, args.n)
    if args.model:
        ok = real_model(ext, args.model) and ok
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
