"""Correctness of decode_mega.cu on Mistral-7B (any sm_80+ GPU with room for the fp16 model).

G0  one-step logits and the new K/V row against a PyTorch W4A8 reference built from the same
    quantization (teacher-forced over --steps positions after a prompt)
G1  greedy: eager launches == CUDA graph replays == argmax of the logits mode, 128 tokens
G2  --replays graph replays of one logits step from the same state: every logits vector
    bit-identical

    python test_decode_mega.py [--steps 16] [--replays 1000]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
MODEL = "mistralai/Mistral-7B-v0.3"
PROMPT = "Explain memory-bound GPU kernels in detail:"
CAPACITY = 256


def rmsnorm16(x, w, eps):
    """LlamaRMSNorm at fp16: fp16(fp16(x * inv) * w), inv one fp32 value."""
    xf = x.float()
    inv = (1.0 / torch.sqrt((xf * xf).sum().double() / xf.numel() + eps)).float()
    return ((xf * inv).half() * w)


def quant_act(x):
    """int8 per 64 inputs, s = max|x| / 127 (as decode_mega.cu / the production kernel)."""
    v = x.float().view(-1, 64)
    m = v.abs().amax(1, keepdim=True)
    iv = torch.where(m > 0, 127.0 / m, torch.zeros_like(m))
    q = torch.round(v * iv).clamp(-127, 127)
    return (q * (m / 127.0)).view(-1)


class Reference:
    """W4A8 decode step in PyTorch (fp32 dot products of the int4 x int8 terms, no TF32).
    The weights are quantized again per call, so it holds no second copy of the model."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def w4a8(W, x):
        from mistral_mega import quantize
        u, s = quantize(W)
        n, k = u.shape
        w = (u.float() - 8).view(n, k // 128, 128) * s.float().unsqueeze(2)
        return w.view(n, k) @ quant_act(x)

    @torch.no_grad()
    def step(self, token, pos, cache, cos, sin):
        m = self.model
        eps = m.config.rms_norm_eps
        h = m.model.embed_tokens.weight[token]
        kv = []
        for l, layer in enumerate(m.model.layers):
            at, mlp = layer.self_attn, layer.mlp
            x = rmsnorm16(h, layer.input_layernorm.weight, eps)
            qkv = self.w4a8(torch.cat((at.q_proj.weight, at.k_proj.weight, at.v_proj.weight)), x).half()
            q, k, v = qkv[:4096].view(32, 128), qkv[4096:5120].view(8, 128), qkv[5120:].view(8, 128)
            c, s_ = cos[pos], sin[pos]

            def rope(t):
                rot = torch.cat((-t[:, 64:], t[:, :64]), 1)
                return t * c + rot * s_
            q, k = rope(q), rope(k)
            kv.append((k.clone(), v.clone()))
            keys = cache.key_cache[l][0, :, :pos + 1].float().clone()
            vals = cache.value_cache[l][0, :, :pos + 1].float().clone()
            keys[:, pos] = k.float()
            vals[:, pos] = v.float()
            kk = keys.repeat_interleave(4, 0)
            vv = vals.repeat_interleave(4, 0)
            scores = torch.einsum("hd,htd->ht", q.float(), kk) / math.sqrt(128)
            attn = torch.einsum("ht,htd->hd", scores.softmax(-1), vv).half().reshape(-1)
            h1 = h + self.w4a8(at.o_proj.weight, attn).half()
            x2 = rmsnorm16(h1, layer.post_attention_layernorm.weight, eps)
            gu = self.w4a8(torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight)), x2).half()
            act = torch.nn.functional.silu(gu[:14336]) * gu[14336:]
            h = h1 + self.w4a8(mlp.down_proj.weight, act).half()
        xf = rmsnorm16(h, m.model.norm.weight, eps)
        logits = m.lm_head.weight.float() @ xf.float()
        return logits, kv


def roof():
    """Best read of 2 GiB (a float sum), in TB/s: the floor for a kernel that only reads weights."""
    n = 2 * 1024 ** 3
    a = torch.zeros(n // 4, dtype=torch.float32, device="cuda")
    best = 0.0
    for _ in range(10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        a.sum()
        torch.cuda.synchronize()
        best = max(best, n / (time.perf_counter() - t0))
    del a
    torch.cuda.empty_cache()
    return best / 1e12


def trace_report(mega):
    """Where the last step's time went (MEGA_TRACE build): per phase the median and the latest SM,
    measured from each layer's first start; and the producer's slot waits (HBM idle on that SM)."""
    nsm = mega.sched_sm.shape[0]
    from mistral_mega import TRACE_STRIDE
    EV, HEAD, STALL, PEND, WAIT, BUSY = 13, 13 * 32, 420, 460, 461, 466   # decode_mega.cu TR_*
    tr = mega.trace.view(nsm, TRACE_STRIDE).cpu().double()
    names = ["layer start", "QKV can start", "QKV rows done", "attn can start", "attn done", "o can start",
             "o rows done", "gu can start", "gu rows done", "down can start", "down rows done",
             "o released"]
    groups = mega.sched_sm[:, 0].cpu()
    start = tr[:, 0].min()
    end = tr[:, PEND].max()
    print(f"trace: step {(tr[:, HEAD + 1].max() - start) / 1e3:.1f} us to the last head row, producer end "
          f"{(end - start) / 1e3:.1f} us", flush=True)
    layers = range(4, 28)
    rows = []
    for e, name in enumerate(names):
        rel = []
        for l in layers:
            col = tr[:, l * EV + e]
            base = tr[:, l * EV].min()
            if e in (1, 2):
                col = col[groups >= 0]
            if e in (3, 4):
                col = col[col >= base]   # attending SMs only: the others keep older steps' stamps
                if len(col) == 0:
                    continue
            rel.append(((col - base).median().item(), (col - base).max().item()))
        if rel:
            med = sum(r[0] for r in rel) / len(rel) / 1e3
            mx = sum(r[1] for r in rel) / len(rel) / 1e3
            rows.append(f"  {name:16s} median {med:7.2f} us  latest {mx:7.2f} us")
    layer_us = (tr[:, 27 * EV].min() - tr[:, 4 * EV].min()).item() / 23 / 1e3
    print(f"trace: layers 4-27, {layer_us:.2f} us per layer; events from the layer's first start:", flush=True)
    print("\n".join(rows), flush=True)
    stall = tr[:, STALL:STALL + 33].sum(1) / 1e3
    print(f"trace: producer slot waits per SM per step: median {stall.median().item():.1f} us, "
          f"max {stall.max().item():.1f} us, min {stall.min().item():.1f} us", flush=True)
    kinds = ["QKV", "o", "gate/up", "down", "head"]
    print("trace: consumer (warp 0) per step, median over SMs: " + ", ".join(
        f"{k} wait {tr[:, WAIT + i].median().item() / 1e3:.1f} / compute {tr[:, BUSY + i].median().item() / 1e3:.1f} us"
        for i, k in enumerate(kinds)), flush=True)


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
    from mistral_mega import install_mega

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--replays", type=int, default=1000)
    parser.add_argument("--greedy-steps", type=int, default=128)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--trace", action="store_true",
                        help="MEGA_TRACE build: print where one step's time goes (skips G0)")
    parser.add_argument("--nowait", action="store_true",
                        help="MEGA_NOWAIT build (wrong results): time the weight stream and arithmetic alone")
    parser.add_argument("--cwarps", type=int, default=8, help="consumer warps per block (4, 8, 12 or 16)")
    parser.add_argument("--ring", type=int, help="ring slots (default: as many as fit)")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    gpu = torch.cuda.get_device_properties(0)
    t0 = time.time()
    mega = install_mega(model, CAPACITY, trace=args.trace, nowait=args.nowait, cwarps=args.cwarps, ring=args.ring)
    print(f"gpu {gpu.name} sms {gpu.multi_processor_count} ring {mega.ext.mega_ring()} slots "
          f"smem {mega.ext.mega_smem_bytes()} B group {mega.gsize} stream {mega.stream.numel() / 1e9:.3f} GB "
          f"packed in {time.time() - t0:.1f} s", flush=True)
    cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=CAPACITY, device="cuda",
                        dtype=torch.float16)
    prompt = tok(PROMPT, return_tensors="pt").input_ids.cuda()
    failures = []

    def prefill():
        cache.reset()
        positions = torch.arange(prompt.shape[1], device="cuda")
        out = model(prompt, position_ids=positions.view(1, -1), cache_position=positions, past_key_values=cache,
                    use_cache=True).logits[:, -1]
        return out.argmax(-1, keepdim=True), prompt.shape[1]

    if args.nowait:
        # logits mode: the token and position stay as given (the no-wait results are garbage and
        # their argmax could be any value)
        t, p = prefill()
        tok_dev = t.clone()
        pos_dev = torch.tensor([p], device="cuda")
        for _ in range(5):
            mega.logits_step(tok_dev, pos_dev, cache)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 64
        for _ in range(n):
            mega.logits_step(tok_dev, pos_dev, cache)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / n
        floor_tb = roof()
        print(f"nowait: {us:.1f} us/step ({mega.stream.numel() / us / 1e6:.2f} TB/s); read roof {floor_tb:.3f} TB/s "
              f"-> floor {mega.stream.numel() / floor_tb / 1e6:.1f} us", flush=True)
        if args.trace:
            trace_report(mega)
        return
    # ---- G0: logits and K/V against the PyTorch W4A8 reference ----
    if not args.skip_reference and not args.trace:
        ref = Reference(model)
        token, start = prefill()
        worst, agree = 0.0, 0
        for step in range(args.steps):
            pos = start + step
            pos_t = torch.tensor([pos], device="cuda")
            r_logits, r_kv = ref.step(int(token), pos, cache, mega.cos, mega.sin)
            m_logits = mega.logits_step(token, pos_t, cache).clone()
            diff = (m_logits - r_logits).abs().max().item()
            kdiff = max(max((cache.key_cache[l][0, :, pos].float() - r_kv[l][0].float()).abs().max().item(),
                            (cache.value_cache[l][0, :, pos].float() - r_kv[l][1].float()).abs().max().item())
                        for l in range(32))
            same = int(m_logits.argmax()) == int(r_logits.argmax())
            agree += same
            worst = max(worst, diff)
            print(f"G0 pos {pos}: max|dlogit| {diff:.4f} (logit range {r_logits.abs().max().item():.1f}) "
                  f"max|dKV| {kdiff:.4f} top1 {'same' if same else 'DIFFERENT'}", flush=True)
            token = r_logits.argmax().view(1, 1)
        print(f"G0: top-1 equal {agree}/{args.steps}, worst max|dlogit| {worst:.4f}", flush=True)
        if agree < args.steps - 1 or worst > 0.5:
            failures.append("G0")
        del ref
        torch.cuda.empty_cache()

    # ---- G1: eager == graph == logits-mode argmax ----
    pos_dev = torch.zeros(1, dtype=torch.long, device="cuda")
    tok_dev = torch.zeros((1, 1), dtype=torch.long, device="cuda")

    def run(stepper):
        t, p = prefill()
        tok_dev.copy_(t)
        pos_dev.fill_(p)
        ids = []
        for _ in range(args.greedy_steps):
            stepper()
            ids.append(int(tok_dev))
        return ids

    def logits_greedy():
        tok_dev.copy_(mega.logits_step(tok_dev, pos_dev, cache).argmax().view(1, 1))
        pos_dev.add_(1)

    eager = run(lambda: mega.greedy(tok_dev, pos_dev, cache))
    by_logits = run(logits_greedy)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    prefill()
    with torch.cuda.stream(side):
        for _ in range(3):
            mega.greedy(tok_dev, pos_dev, cache)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mega.greedy(tok_dev, pos_dev, cache)
    replayed = run(graph.replay)
    first = next((i for i, (a, b) in enumerate(zip(eager, replayed)) if a != b), None)
    print(f"G1: eager vs graph {'identical' if eager == replayed else f'differ at {first}'}; "
          f"eager vs logits-mode argmax {'identical' if eager == by_logits else 'differ'}", flush=True)
    print("G1 text:", repr(tok.decode(eager[:48])), flush=True)
    if eager != replayed or eager != by_logits:
        failures.append("G1")

    # ---- timing (diagnostic on a non-target GPU) ----
    t, p = prefill()
    tok_dev.copy_(t)
    pos_dev.fill_(p)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = min(args.greedy_steps, CAPACITY - prompt.shape[1] - 4)
    for _ in range(n):
        graph.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / n
    floor_tb = roof()
    floor_us = mega.stream.numel() / floor_tb / 1e6
    print(f"timing: {ms * 1000:.1f} us/token, {1000 / ms:.1f} tok/s, stream {mega.stream.numel() / ms / 1e9:.2f} TB/s; "
          f"roof {floor_tb:.3f} TB/s -> floor {floor_us:.1f} us, overhead {ms * 1000 - floor_us:.1f} us/token",
          flush=True)
    if args.trace:
        t, p = prefill()
        tok_dev.copy_(t)
        pos_dev.fill_(p)
        for _ in range(40):
            mega.greedy(tok_dev, pos_dev, cache)
        torch.cuda.synchronize()
        trace_report(mega)

    # ---- G2: bit-identical replays of one logits step ----
    t, p = prefill()
    tok_dev.copy_(t)
    pos_dev.fill_(p)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            mega.logits_step(tok_dev, pos_dev, cache)
    torch.cuda.current_stream().wait_stream(side)
    lgraph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(lgraph):
        mega.logits_step(tok_dev, pos_dev, cache)
    lgraph.replay()
    reference = mega.logits.clone()
    mismatches = 0
    for _ in range(args.replays):
        lgraph.replay()
        mismatches += int(not torch.equal(mega.logits, reference))
    torch.cuda.synchronize()
    print(f"G2: {args.replays - mismatches}/{args.replays} replays bit-identical", flush=True)
    if mismatches:
        failures.append("G2")

    print("FAIL " + " ".join(failures) if failures else "PASS", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
