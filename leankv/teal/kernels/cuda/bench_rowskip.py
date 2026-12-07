"""Row-skipping int4 GEMV vs the tiled wave64 kernel on Mistral-7B's MLP.

Real weights from all 32 layers, real decode-position activations (inputs of
gate_proj and down_proj at later tokens of a WikiText-2 validation chunk), the
calibrated per-layer thresholds. Each timing is one graph replaying the projection
for all 32 layers with their own weights (1.9 GB of gate/up, more than the
Infinity Cache), so it measures HBM traffic, not cache hits. Gate/up runs with the
fused SiLU*up epilogue and down with the residual add, as in the decode path.

    python bench_rowskip.py [--variants 128:0 256:0 128:512] [--tokens 40 200 450]

A variant is tile_bytes:split_rows (split_rows 0 = automatic). Row-skip weights are
packed tile-major once per tile width.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext, prepare_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
ap.add_argument("--variants", nargs="+", default=["128:0", "256:0"])
ap.add_argument("--tokens", type=int, nargs="+", default=[40, 200, 450])
ap.add_argument("--replays", type=int, default=30)
args = ap.parse_args()
GS = 128
LEVELS = ("0%", "40%", "50%")


@torch.no_grad()
def quantize(W):
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous(), scale.squeeze(2).t().contiguous().half()


@torch.no_grad()
def dequant(packed, scale):
    lo, hi = (packed & 15).float() - 8, (packed >> 4).float() - 8
    q = torch.stack((lo, hi), -1).flatten(1)                       # [K, N]
    return q * scale.float().repeat_interleave(GS, 0)              # [K, N]


def main():
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").cuda().eval()
    L = model.config.num_hidden_layers
    seen = {}
    for i, layer in enumerate(model.model.layers):
        for kind, mod in (("gateup", layer.mlp.gate_proj), ("down", layer.mlp.down_proj)):
            mod.register_forward_pre_hook(lambda m, a, key=(i, kind): seen.__setitem__(key, a[0][0]))
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, 5000:5000 + max(args.tokens) + 1].cuda()
    with torch.no_grad():
        model(ids)
    acts = {key: v[args.tokens].clone() for key, v in seen.items()}   # [T, K] per (layer, kind)

    tiled = load_ext("sparse_int4_ext_wave64_direct", 64)
    rowskip = load_ext("sparse_int4_rowskip")
    variants = [("tiled", None)] + [("rowskip", tuple(int(v) for v in s.split(":"))) for s in args.variants]
    tile_widths = sorted({cfg[0] for kernel, cfg in variants if cfg})
    W = []
    for layer in model.model.layers:
        mlp = layer.mlp
        entry = {}
        for kind, weight in (("gateup", torch.stack((mlp.gate_proj.weight, mlp.up_proj.weight), 1).flatten(0, 1)),
                             ("down", mlp.down_proj.weight)):
            raw, scale = quantize(weight)
            raw, scale = raw.cuda(), scale.cuda()
            entry[kind] = (raw, prepare_weights(tiled, raw), scale,
                           {tile: rowskip.pack_weights(raw, tile) for tile in tile_widths})
        W.append(entry)
    del model
    torch.cuda.empty_cache()
    residual = torch.randn(1, 1, 4096, device="cuda").half()

    TH = {"0%": None, "40%": json.load(open(os.path.join(HERE, "thresholds.json"))),
          "50%": json.load(open(os.path.join(HERE, "thresholds50.json")))}

    def thr(level, i, kind):
        return 0.0 if TH[level] is None else TH[level][f"{i}_{kind}"]

    def call(kernel, cfg, kind, i, x, t):
        _, packed, s, rows = W[i][kind]
        gate = kind == "gateup"
        res = None if gate else residual
        if kernel == "tiled":
            return tiled.sparse_int4_gemv(x, packed, s, t, res, gate)
        return rowskip.sparse_int4_gemv(x, rows[cfg[0]], s, t, res, gate, cfg[1])

    def name(kernel, cfg):
        return kernel if cfg is None else f"rowskip {cfg[0]}B/{cfg[1] or 'auto'}"

    # correctness: every kernel vs an fp32 reference on the same masked input
    print("max rel err vs fp32 reference (50% thresholds, layers 0/15/31):")
    for kind in ("gateup", "down"):
        for kernel, cfg in variants:
            worst = 0.0
            for i in (0, 15, 31):
                x = acts[(i, kind)][1].view(1, 1, -1).contiguous()
                t = thr("50%", i, kind)
                raw, _, s, _ = W[i][kind]
                ref = (x.float().flatten() * (x.float().abs().flatten() > t)) @ dequant(raw, s)
                ref = F.silu(ref[0::2]) * ref[1::2] if kind == "gateup" else ref + residual.float().flatten()
                out = call(kernel, cfg, kind, i, x, t).float().flatten()
                worst = max(worst, ((out - ref).abs().max() / ref.abs().max()).item())
            print(f"  {kind:6} {name(kernel, cfg):22} {worst:.2e}")

    # timing: one graph = the projection for all 32 layers, each with its own weights
    def timed(kernel, cfg, kind, level, token):
        xs = [acts[(i, kind)][token].view(1, 1, -1).contiguous() for i in range(L)]
        ts = [thr(level, i, kind) for i in range(L)]

        def run():
            for i in range(L):
                call(kernel, cfg, kind, i, xs[i], ts[i])
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for _ in range(5):
            g.replay()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(args.replays):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) * 1000 / args.replays / L    # µs per layer

    print("\nµs per layer-projection, mean over tokens", args.tokens, "(lower is better);")
    print("GB/s counts the bytes each kernel must read (row-skip: active rows only)")
    for kind in ("gateup", "down"):
        n_bytes = W[0][kind][0].numel()
        print(f"\n{kind}  ({n_bytes / 1e6:.1f} MB int4 per layer)")
        print(f"  {'kernel':22}" + "".join(f"{lvl:>18}" for lvl in LEVELS))
        for kernel, cfg in variants:
            cells = []
            for level in LEVELS:
                us = sum(timed(kernel, cfg, kind, level, t) for t in range(len(args.tokens))) / len(args.tokens)
                active = 1.0 if level == "0%" else sum(
                    (acts[(i, kind)].float().abs() > thr(level, i, kind)).float().mean().item()
                    for i in range(L)) / L
                read = n_bytes * (active if kernel == "rowskip" else 1.0)
                cells.append(f"{us:6.1f} ({read / us / 1e3:5.0f} GB/s)")
            print(f"  {name(kernel, cfg):22}" + "".join(f"{c:>18}" for c in cells))


if __name__ == "__main__":
    main()
