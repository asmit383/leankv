"""Row-skipping int4 GEMV vs the tiled wave64 kernel on Mistral-7B's MLP.

Real weights from all 32 layers, real decode-position activations (inputs of
gate_proj and down_proj at later tokens of a WikiText-2 validation chunk), the
calibrated per-layer thresholds. Each timing is one graph replaying the projection
for all 32 layers with their own weights (1.9 GB of gate/up, more than the
Infinity Cache), so it measures HBM traffic, not cache hits.

    python bench_rowskip.py [--splits 128 256] [--tokens 40 200 450]
"""
import argparse, json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ext_build import load_ext, prepare_weights

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
ap.add_argument("--splits", type=int, nargs="+", default=[128, 256])
ap.add_argument("--tokens", type=int, nargs="+", default=[40, 200, 450])
ap.add_argument("--replays", type=int, default=30)
args = ap.parse_args()
GS = 128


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
    W = []
    for layer in model.model.layers:
        mlp = layer.mlp
        gu, gu_s = quantize(torch.stack((mlp.gate_proj.weight, mlp.up_proj.weight), 1).flatten(0, 1))
        dn, dn_s = quantize(mlp.down_proj.weight)
        W.append({"gateup": (gu, prepare_weights(tiled, gu), gu_s), "down": (dn, prepare_weights(tiled, dn), dn_s)})
    del model
    torch.cuda.empty_cache()

    TH = {"0%": None, "40%": json.load(open(os.path.join(HERE, "thresholds.json"))),
          "50%": json.load(open(os.path.join(HERE, "thresholds50.json")))}
    def thr(level, i, kind): return 0.0 if TH[level] is None else TH[level][f"{i}_{kind}"]

    def call(kernel, kind, i, x, t, split=None):
        raw, packed, s = W[i][kind]
        gate = kind == "gateup"
        if kernel == "tiled":
            return tiled.sparse_int4_gemv(x, packed, s, t, gate=gate)
        return rowskip.sparse_int4_gemv(x, raw, s, t, split, gate)

    # correctness: both kernels vs an fp32 reference on the same masked input
    worst = {}
    for kind in ("gateup", "down"):
        for i in (0, 15, 31):
            x = acts[(i, kind)][1].view(1, 1, -1).contiguous()
            t = thr("50%", i, kind)
            raw, _, s = W[i][kind]
            ref = (x.float().flatten() * (x.float().abs().flatten() > t)) @ dequant(raw, s)
            if kind == "gateup":
                ref = F.silu(ref[0::2]) * ref[1::2]
            for name, out in (("tiled", call("tiled", kind, i, x, t)),
                              *[(f"rowskip/{sp}", call("rowskip", kind, i, x, t, sp)) for sp in args.splits]):
                err = ((out.float().flatten() - ref).abs().max() / ref.abs().max()).item()
                worst[(kind, name)] = max(worst.get((kind, name), 0.0), err)
    print("max rel err vs fp32 reference (50% thresholds, layers 0/15/31):")
    for (kind, name), err in worst.items():
        print(f"  {kind:6} {name:12} {err:.2e}")

    # timing: one graph = the projection for all 32 layers, each with its own weights
    def timed(kernel, kind, level, token, split=None):
        xs = [acts[(i, kind)][token].view(1, 1, -1).contiguous() for i in range(L)]
        ts = [thr(level, i, kind) for i in range(L)]
        run = lambda: [call(kernel, kind, i, xs[i], ts[i], split) for i in range(L)]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for _ in range(5): g.replay()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(args.replays): g.replay()
        b.record(); torch.cuda.synchronize()
        return a.elapsed_time(b) * 1000 / args.replays / L    # µs per layer

    variants = [("tiled", None)] + [("rowskip", sp) for sp in args.splits]
    print("\nµs per layer-projection, mean over tokens", args.tokens, "(lower is better)")
    for kind in ("gateup", "down"):
        n_bytes = W[0][kind][0].numel()
        print(f"\n{kind}  ({n_bytes / 1e6:.1f} MB int4 per layer)")
        print(f"  {'kernel':14}" + "".join(f"{lvl:>16}" for lvl in TH))
        for kernel, sp in variants:
            cells = []
            for level in TH:
                us = sum(timed(kernel, kind, level, t, sp) for t in range(len(args.tokens))) / len(args.tokens)
                active = 1.0 if level == "0%" else sum(
                    (acts[(i, kind)].float().abs() > thr(level, i, kind)).float().mean().item()
                    for i in range(L)) / L
                read = n_bytes * (active if kernel == "rowskip" else 1.0)
                cells.append(f"{us:6.1f} ({read / us / 1e3:5.0f} GB/s)")
            print(f"  {kernel + (f'/{sp}' if sp else ''):14}" + "".join(f"{c:>16}" for c in cells))


if __name__ == "__main__":
    main()
