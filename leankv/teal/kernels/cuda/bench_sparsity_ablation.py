"""Batch-one Mistral latency and teacher-forced perplexity on the same decode kernels."""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-v0.3"
# mode -> (MLP kernel, threshold file); None kernel = stock FP16
MODES = {
    "fp16": (None, None),
    "int4": ("tiled", None),
    "int4_40": ("tiled", "thresholds.json"),
    "int4_50": ("tiled", "thresholds50.json"),
    "rowskip": ("rowskip", None),
    "rowskip_40": ("rowskip", "thresholds.json"),
    "rowskip_50": ("rowskip", "thresholds50.json"),
}
PROMPTS = ("Explain memory-bound GPU kernels in detail:", "List the planets in order from the sun.")
CAPACITY = 256
STEPS = 128


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def thresholds(mode, layers):
    name = MODES[mode][1]
    if name is None:
        return {}
    path = HERE / name
    data = json.loads(path.read_text())
    keys = {f"{layer}_{kind}" for layer in range(layers) for kind in ("qkv", "o", "gateup", "down")}
    if data.keys() != keys or any(not math.isfinite(v) or v < 0 for v in data.values()):
        raise ValueError(f"Invalid calibration in {path}")
    emit("thresholds", mode=mode, file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return data


def window_starts(length, limit):
    starts = list(range(0, length - 1, CAPACITY))
    if limit == 1:
        return starts[:1]
    if limit == 0 or limit >= len(starts):
        return starts
    return [starts[i * (len(starts) - 1) // (limit - 1)] for i in range(limit)]


class Decode:
    def __init__(self, model):
        from transformers import StaticCache
        self.model = model
        self.cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=CAPACITY,
                                 device=model.device, dtype=torch.float16)
        self.pos = torch.zeros(1, device=model.device, dtype=torch.long)
        self.token = torch.ones((1, 1), device=model.device, dtype=torch.long)
        # fused decode: one kernel picks the token and advances the position
        self.advance = getattr(model, "_leankv_greedy_advance", None)
        # decode_mega.cu: the whole step, token and position included, in one launch
        self.mega = getattr(model, "_leankv_mega_greedy", None)

    def logits(self, ids, positions):
        return self.model(ids, position_ids=positions.view(1, -1), cache_position=positions,
                          past_key_values=self.cache, use_cache=True).logits[:, -1]

    def capture(self, operation):
        self.cache.reset()
        self.pos.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                operation()
        torch.cuda.current_stream().wait_stream(stream)
        self.pos.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        return graph

    def greedy(self):
        if self.mega is not None:
            return self.mega(self.token, self.pos, self.cache)
        if self.advance is None:
            return self.reference_greedy()
        hidden = self.model.model(self.token, position_ids=self.pos.view(1, -1), cache_position=self.pos,
                                  past_key_values=self.cache, use_cache=True)[0]
        self.advance(self.model.lm_head(hidden), self.token, self.pos)

    def reference_greedy(self):
        self.token.copy_(self.logits(self.token, self.pos).argmax(-1, keepdim=True))
        self.pos.add_(1)

    def prefill(self, prompt):
        self.cache.reset()
        positions = torch.arange(prompt.shape[1], device=prompt.device)
        self.token.copy_(self.logits(prompt, positions).argmax(-1, keepdim=True))
        self.pos.fill_(prompt.shape[1])

    def check(self, graph, prompt):
        def trajectory(step):
            self.prefill(prompt)
            ids = []
            for _ in range(8):
                step()
                ids.append(self.token.item())
            return ids
        reference = trajectory(self.reference_greedy)
        if trajectory(self.greedy) != reference or trajectory(graph.replay) != reference:
            raise RuntimeError("Captured greedy decode diverged from eager static-cache decode")

    def time_decode(self, graph, prompt):
        self.prefill(prompt)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(STEPS):
            graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000 / STEPS

    def perplexity(self, ids, starts, mode):
        block = torch.zeros(CAPACITY, device=self.token.device, dtype=torch.long)
        losses = torch.zeros(CAPACITY, device=block.device)

        def score():
            source = block.index_select(0, self.pos).view(1, 1)
            logits = self.logits(source, self.pos).float()
            label = block.index_select(0, self.pos + 1)
            loss = logits.logsumexp(-1) - logits.gather(1, label.view(1, 1)).flatten()
            losses.index_copy_(0, self.pos, loss)
            self.pos.add_(1)

        graph = self.capture(score)
        total_nll = 0.
        n = 0
        for index, start in enumerate(starts):
            window = ids[start:start + CAPACITY]
            size = len(window) - 1
            block[:len(window)].copy_(window)
            if index == 0:
                self.cache.reset()
                self.pos.zero_()
                check_n = min(8, size)
                for _ in range(check_n):
                    score()
                reference = losses[:check_n].clone()
            self.cache.reset()
            self.pos.zero_()
            for _ in range(size):
                graph.replay()
            if index == 0:
                torch.testing.assert_close(losses[:check_n], reference, rtol=1e-5, atol=1e-5)
            total_nll += losses[:size].double().sum().item()
            n += size
            if (index + 1) % 100 == 0:
                emit("quality_progress", mode=mode, windows=index + 1, targets=n)
        emit("quality", mode=mode, windows=len(starts), targets=n, nll=total_nll, ppl=math.exp(total_nll/n))


@torch.inference_mode()
def main():
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version
    from ext_build import load_ext
    from mistral_decode import install_decode_ops
    from mistral_int4 import install_int4

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=0, help="evenly spaced validation windows (0 = full split)")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=["fp16", "int4", "int4_40", "int4_50"],
                        help="rowskip* modes run gate/up and down on sparse_int4_rowskip.cu")
    parser.add_argument("--int4-head", action="store_true",
                        help="int4 modes also quantize lm_head, with the final RMSNorm fused into it")
    parser.add_argument("--attention-splits", type=int, default=1,
                        help="int4 modes: workgroups per attention head (decode_attention_split.cu when > 1)")
    parser.add_argument("--stream-layers", action="store_true",
                        help="int4 modes: every decoder layer as one decode_stream_layer.cu launch")
    parser.add_argument("--fused-attention", action="store_true",
                        help="int4 modes: attention inside the QKV launch (qkv_attend)")
    parser.add_argument("--head", choices=["fp16", "int8"],
                        help="int4 modes: lm_head on decode_head_gemv.cu with the final RMSNorm fused in")
    parser.add_argument("--mega", action="store_true",
                        help="int4 mode: the whole decode step as one decode_mega.cu launch (any sm_80+ GPU)")
    args = parser.parse_args()
    if args.windows < 0 or args.repeats < 1 or args.attention_splits < 1:
        parser.error("windows must be nonnegative, repeats and attention splits positive")
    if args.head and args.int4_head:
        parser.error("--head and --int4-head both replace lm_head")
    if args.mega and (set(args.modes) - {"fp16", "int4"} or args.head or args.int4_head or args.stream_layers
                      or args.fused_attention or args.attention_splits != 1):
        parser.error("--mega replaces every int4 decode kernel; use it alone with --modes int4")
    gpu = torch.cuda.get_device_properties(0)
    if not args.mega and (not torch.version.hip or "gfx950" not in gpu.gcnArchName):
        raise RuntimeError("The MI350X comparison requires a gfx950 ROCm device")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids.flatten()
    starts = window_starts(len(ids), args.windows)
    prompts = [tokenizer(p, return_tensors="pt").input_ids.cuda() for p in PROMPTS]
    assert all(p.shape[1] + STEPS <= CAPACITY for p in prompts)
    emit("settings", model=MODEL, gpu=gpu.name, torch=torch.__version__, rocm=torch.version.hip,
         transformers=transformers_version, capacity=CAPACITY, steps=STEPS, prompts=PROMPTS,
         repeats=args.repeats, modes=args.modes, split="validation", corpus_tokens=len(ids), windows=len(starts),
         attention_splits=args.attention_splits, fused_attention=args.fused_attention, stream_layers=args.stream_layers,
         mega=args.mega, head=args.head or ("int4" if args.int4_head else "stock"),
         token_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    ext = None if args.mega else load_ext("sparse_int4_ext_wave64_direct", 64)
    rowskip = load_ext("sparse_int4_rowskip") if any(MODES[m][0] == "rowskip" for m in args.modes) else None
    runs = {}
    for mode in args.modes:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                                     attn_implementation="sdpa").to("cuda").eval()
        if mode != "fp16" and args.mega:
            from mistral_mega import install_mega
            install_mega(model, CAPACITY)
        elif mode != "fp16":
            data = thresholds(mode, model.config.num_hidden_layers)
            install_int4(model, ext, lambda i, kind: data.get(f"{i}_{kind}", 0.), 64, True,
                         mlp_ext=rowskip if MODES[mode][0] == "rowskip" else None, head=args.int4_head)
            install_decode_ops(model, CAPACITY, attention_splits=args.attention_splits, head=args.head,
                               fused_attention=args.fused_attention)
            if args.stream_layers:
                from mistral_decode import install_stream_layers
                install_stream_layers(model, lambda i, kind: data.get(f"{i}_{kind}", 0.))
        decode = Decode(model)
        graph = decode.capture(decode.greedy)
        for prompt in prompts:
            decode.check(graph, prompt)
            decode.time_decode(graph, prompt)
        runs[mode] = decode, graph
        emit("ready", mode=mode, model_revision=model.config._commit_hash)
    samples = {mode: [] for mode in args.modes}
    for repeat in range(args.repeats):
        for i, prompt in enumerate(prompts):
            for j in range(len(args.modes)):
                mode = args.modes[(repeat + i + j) % len(args.modes)]
                decode, graph = runs[mode]
                latency = decode.time_decode(graph, prompt)
                samples[mode].append(latency)
                emit("trial", mode=mode, prompt=i, repeat=repeat, ms_per_token=latency)
    for mode, times in samples.items():
        median = statistics.median(times)
        emit("latency", mode=mode, median_ms=median, tok_s=1000/median,
             minimum_ms=min(times), maximum_ms=max(times))
    for mode, (decode, _) in runs.items():
        decode.perplexity(ids, starts, mode)


if __name__ == "__main__":
    main()
