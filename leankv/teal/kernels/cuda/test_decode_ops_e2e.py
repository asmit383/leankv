"""install_decode_ops end to end on the fp16 model, on any CUDA or ROCm GPU.

Each configuration (attention splits, lm_head kernel) is installed on a fresh copy of the
model and must give the same greedy tokens eagerly and from a captured graph. With the
stock or fp16 head its tokens must also equal those of the first configuration, the
production path (one workgroup per head, stock head); the int8 head is a quantization, so
its tokens are only reported. Tokens against the stock model are reported for all.
--windows N adds the WikiText-2 perplexity of every configuration on N evenly spaced
256-token windows (the bench_sparsity_ablation.py windows).

    python test_decode_ops_e2e.py
    python test_decode_ops_e2e.py --windows 128
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_sparsity_ablation import CAPACITY, MODEL, PROMPTS, Decode, window_starts  # noqa: E402

STEPS = 64
CONFIGS = [(1, None), (8, None), (8, "fp16"), (4, "fp16"), (8, "int8")]   # (attention splits, head)


def load():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                                attn_implementation="sdpa").to("cuda").eval()


def tokens(decode, step, prompt):
    decode.prefill(prompt)
    out = [decode.token.item()]
    for _ in range(STEPS):
        step()
        out.append(decode.token.item())
    return out


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer
    from mistral_decode import install_decode_ops

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=int, default=0, help="perplexity windows per configuration (0 = none)")
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompts = [tokenizer(p, return_tensors="pt").input_ids.cuda() for p in PROMPTS]
    assert all(p.shape[1] + STEPS < CAPACITY for p in prompts)
    if args.windows:
        from datasets import load_dataset
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
        ids = tokenizer(text, return_tensors="pt").input_ids.flatten()
        starts = window_starts(len(ids), args.windows)

    model = load()
    decode = Decode(model)
    stock = [tokens(decode, decode.reference_greedy, p) for p in prompts]
    print(f"{torch.cuda.get_device_name()}: stock greedy, {len(prompts)} prompts x {STEPS} steps", flush=True)
    if args.windows:
        decode.perplexity(ids, starts, "stock")
    del model, decode

    failures, reference = 0, None
    for splits, head in CONFIGS:
        torch.cuda.empty_cache()
        model = load()
        install_decode_ops(model, CAPACITY, attention_splits=splits, head=head)
        decode = Decode(model)
        graph = decode.capture(decode.greedy)
        label = f"splits {splits}, head {head or 'stock'}"
        eager = [tokens(decode, decode.greedy, p) for p in prompts]
        replay = [tokens(decode, graph.replay, p) for p in prompts]
        reference = reference or eager
        same = lambda a, b: sum(x == y for p, q in zip(a, b) for x, y in zip(p, q))
        total = sum(len(t) for t in stock)
        exact = head != "int8"
        ok = eager == replay and (eager == reference or not exact)
        failures += not ok
        print(f"{'ok ' if ok else 'BAD'} {label:24} graph == eager {eager == replay}, "
              f"tokens equal to the production path {same(eager, reference)}/{total}"
              f"{'' if exact else ' (quantized head: reported)'}, to stock {same(eager, stock)}/{total}", flush=True)
        if args.windows:
            decode.perplexity(ids, starts, label)
        del model, decode, graph
    print("ALL OK" if failures == 0 else f"{failures} FAILURES")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
