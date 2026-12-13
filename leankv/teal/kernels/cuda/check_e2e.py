"""Correctness gate for the MI350X W4A8 decode path.

Run this before a latency number is reported. It checks the exact configuration
the benchmark timed:

  * graph-replayed greedy decode matches eager static-cache decode token for
    token (default 128 steps on both harness prompts);
  * the fused eager decode matches the same reference (the graph is a capture of
    it, so a mismatch there explains a graph mismatch);
  * 16-window WikiText-2 perplexity is at or below the production reference,
    10.617. The value is either computed here or read from a bench log with
    --quality-json (the harness's own "quality" line).

Any mismatch prints the first differing step and exits 1.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx950")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/root/ext_run")

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REFERENCE_PPL = 10.617  # production W4A8, 16 windows, MI350X (12 Dec 2026)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=128,
                        help="greedy tokens compared per prompt")
    parser.add_argument("--windows", type=int, default=16,
                        help="WikiText-2 windows for the perplexity gate")
    parser.add_argument("--ppl-max", type=float, default=REFERENCE_PPL,
                        help=f"fail if ppl exceeds this (default {REFERENCE_PPL})")
    parser.add_argument("--quality-json", type=Path,
                        help="bench log containing the harness's quality JSON line; "
                             "skip recomputing perplexity")
    parser.add_argument("--attention-splits", type=int, default=1)
    parser.add_argument("--fused-attention", action="store_true")
    parser.add_argument("--stream-layers", action="store_true")
    parser.add_argument("--head", choices=["fp16", "int8"])
    parser.add_argument("--int4-head", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.windows < 1:
        parser.error("steps and windows must be positive")
    if args.head and args.int4_head:
        parser.error("--head and --int4-head both replace lm_head")
    return args


def build_model(args):
    from transformers import AutoModelForCausalLM

    from ext_build import load_ext
    from mistral_decode import install_decode_ops
    from mistral_int4 import install_int4

    import bench_sparsity_ablation as bench

    model = AutoModelForCausalLM.from_pretrained(
        bench.MODEL, torch_dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    ext = load_ext("sparse_int4_ext_wave64_direct", 64)
    install_int4(model, ext, lambda layer, kind: 0.0, 64, True,
                 head=args.int4_head)
    install_decode_ops(model, bench.CAPACITY, attention_splits=args.attention_splits,
                       head=args.head, fused_attention=args.fused_attention)
    if args.stream_layers:
        from mistral_decode import install_stream_layers
        install_stream_layers(model)
    return model


@torch.inference_mode()
def trajectory(decode, step, prompt, steps):
    """Prefill, then run `steps` greedy steps; return the token IDs."""
    decode.prefill(prompt)
    tokens = []
    for _ in range(steps):
        step()
        tokens.append(decode.token.item())
    return tokens


def compare(name, got, reference):
    """Return a failure string, or None when the trajectories are identical."""
    if got == reference:
        return None
    limit = min(len(got), len(reference))
    for index in range(limit):
        if got[index] != reference[index]:
            low, high = max(0, index - 3), min(limit, index + 4)
            return (f"{name}: first mismatch at token {index}: "
                    f"got {got[low:high]}, reference {reference[low:high]}")
    return f"{name}: length mismatch ({len(got)} vs {len(reference)} tokens)"


def read_ppl(path):
    found = None
    with open(path, errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event") == "quality" and record.get("mode") == "int4":
                found = record
    if found is None:
        raise SystemExit(f"FAIL: no int4 quality line in {path}")
    return float(found["ppl"])


def compute_ppl(decode, windows):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    import bench_sparsity_ablation as bench

    tokenizer = AutoTokenizer.from_pretrained(bench.MODEL)
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                           split="validation")
    ids = tokenizer("\n\n".join(dataset["text"]),
                    return_tensors="pt").input_ids.flatten()
    starts = bench.window_starts(len(ids), windows)

    captured = {}
    original = bench.emit

    def capture(event, **fields):
        original(event, **fields)
        if event == "quality":
            captured.update(fields)

    bench.emit = capture
    try:
        decode.perplexity(ids, starts, "int4")
    finally:
        bench.emit = original
    if "ppl" not in captured:
        raise SystemExit("FAIL: perplexity run produced no quality record")
    return float(captured["ppl"])


@torch.inference_mode()
def main():
    args = parse_args()

    import bench_sparsity_ablation as bench
    from transformers import AutoTokenizer

    gpu = torch.cuda.get_device_properties(0)
    if not torch.version.hip or "gfx950" not in gpu.gcnArchName:
        raise SystemExit(
            f"this gate is for a gfx950 ROCm device, not {gpu.gcnArchName!r}")

    tokenizer = AutoTokenizer.from_pretrained(bench.MODEL)
    prompts = [tokenizer(text, return_tensors="pt").input_ids.cuda()
               for text in bench.PROMPTS]
    for index, prompt in enumerate(prompts):
        if prompt.shape[1] + args.steps > bench.CAPACITY:
            raise SystemExit(
                f"prompt {index} + {args.steps} steps exceeds "
                f"CAPACITY={bench.CAPACITY}")

    model = build_model(args)
    decode = bench.Decode(model)
    graph = decode.capture(decode.greedy)

    failures = []
    for index, prompt in enumerate(prompts):
        reference = trajectory(decode, decode.reference_greedy, prompt, args.steps)
        fused = trajectory(decode, decode.greedy, prompt, args.steps)
        replay = trajectory(decode, graph.replay, prompt, args.steps)
        for name, got in (("fused eager", fused), ("graph replay", replay)):
            problem = compare(f"prompt {index} {name}", got, reference)
            if problem:
                failures.append(problem)
            else:
                print(f"PASS token match: prompt {index} {name} "
                      f"{len(reference)}/{len(reference)} tokens")

    if args.quality_json is not None:
        ppl = read_ppl(args.quality_json)
        source = str(args.quality_json)
    else:
        ppl = compute_ppl(decode, args.windows)
        source = f"{args.windows}-window run"

    print(f"ppl        : {ppl:.4f} (source: {source}; "
          f"reference {REFERENCE_PPL:.3f}; limit {args.ppl_max:.4f})")
    if not math.isfinite(ppl):
        failures.append(f"ppl is not finite: {ppl}")
    elif ppl > args.ppl_max:
        failures.append(f"ppl {ppl:.4f} exceeds {args.ppl_max:.4f} "
                        f"(production {REFERENCE_PPL:.3f})")
    else:
        print(f"PASS ppl: {ppl:.4f} <= {args.ppl_max:.4f}")

    if failures:
        print(f"FAIL: {len(failures)} correctness check(s) failed", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)

    print(f"PASS: graph decode matches eager static-cache decode for "
          f"{args.steps} tokens on {len(prompts)} prompts; "
          f"ppl {ppl:.4f} <= {args.ppl_max:.4f}")


if __name__ == "__main__":
    main()
