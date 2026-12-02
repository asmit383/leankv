"""Streaming chat/completion on the fused-int4 + CUDA-graph fast path.

Feel the speed: fused sparse-int4 GEMV (calibrated per-layer thresholds), decode
captured as a CUDA graph and replayed per token, streamed live to the terminal.

Usage:
  python3 chat.py --thresholds thresholds.json          # interactive
  echo "Once upon a time" | python3 chat.py --thresholds thresholds.json --once
"""
import warnings, os, logging, sys, time, json, argparse
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
import transformers; transformers.logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)
from ext_build import load_ext, prepare_weights
from mistral_qkv import install_qkv

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
ap.add_argument("--thresholds", default="thresholds_uniform.json")
ap.add_argument("--blockk", type=int, default=128)
ap.add_argument("--maxtok", type=int, default=200)
ap.add_argument("--once", action="store_true", help="read one prompt from stdin and exit")
ap.add_argument("--profile-replay", action="store_true",
                help="repeat each streamed turn with GPU-resident tokens and check every output ID")
ap.add_argument("--trace-replay", metavar="PATH",
                help="also export a PyTorch CPU/GPU trace of a separate replay pass (requires --once)")
ap.add_argument("--ext", default="sparse_int4_ext_gs", help="GEMV extension source")
ap.add_argument("--fused-decode", action="store_true", help="fuse Mistral RoPE and cache writes on ROCm, plus RMSNorm on MI350X")
args = ap.parse_args()
if args.trace_replay and not args.once:
    ap.error("--trace-replay requires --once so later turns cannot overwrite the trace")
DEV, GS, MAXLEN = "cuda", 128, 2048

TH = json.load(open(args.thresholds)) if os.path.exists(args.thresholds) else {}
def tget(i, k): return TH.get(f"{i}_{k}", 0.0)

print("loading model + int4 kernel ...", file=sys.stderr)
ext = load_ext(args.ext, args.blockk)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(DEV).eval()
def dec(x): return x.shape[0] == 1 and x.shape[1] == 1

@torch.no_grad()
def quantize_int4(W):
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    sc = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / sc).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return prepare_weights(ext, packed.to(DEV)), sc.squeeze(2).t().contiguous().half().to(DEV)

@torch.no_grad()
def single(mod, tv):
    Wp, Sc = quantize_int4(mod.weight); w = mod.weight.data
    mod.forward = lambda x, Wp=Wp, Sc=Sc, w=w, tv=tv: ext.sparse_int4_gemv(x, Wp, Sc, tv) if dec(x) else F.linear(x, w)

@torch.no_grad()
def install(model):
    for i, L in enumerate(model.model.layers):
        at, mlp = L.self_attn, L.mlp
        install_qkv(at, quantize_int4, ext, tget(i, "qkv"), args.fused_decode and args.blockk == 64)
        single(at.o_proj, tget(i, "o"))
        if args.fused_decode:
            from mistral_decode import install_mlp
            if install_mlp(mlp, quantize_int4, ext, tget(i, "gateup"), tget(i, "down")):
                continue
        Wp2, Sc2 = quantize_int4(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0))
        gt = {"W": Wp2, "S": Sc2, "ng": mlp.gate_proj.out_features, "u": None,
              "t": tget(i, "gateup"), "wg": mlp.gate_proj.weight.data, "wu": mlp.up_proj.weight.data}
        def gf(x, gt=gt):
            if dec(x):
                y = ext.sparse_int4_gemv(x, gt["W"], gt["S"], gt["t"]); ng = gt["ng"]
                gt["u"] = y[..., ng:].contiguous(); return y[..., :ng].contiguous()
            return F.linear(x, gt["wg"])
        mlp.gate_proj.forward = gf
        mlp.up_proj.forward = (lambda x, gt=gt: gt["u"] if dec(x) else F.linear(x, gt["wu"]))
        single(mlp.down_proj, tget(i, "down"))

install(model)
cfg = model.config
if args.fused_decode:
    from mistral_decode import install_decode_ops
    install_decode_ops(model, MAXLEN)

graphs = {}


@torch.no_grad()
def graph_for_turn(required):
    capacity = next(size for size in (256, 512, 1024, MAXLEN) if required <= size)
    if capacity in graphs:
        return graphs[capacity]

    print(f"Capturing {capacity}-token decode graph ...", file=sys.stderr)
    cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=capacity,
                        device=DEV, dtype=torch.float16)
    token = torch.ones((1, 1), dtype=torch.long, device=DEV)
    slot = torch.zeros((1,), dtype=torch.long, device=DEV)

    def step():
        logits = model(token, position_ids=slot.view(1, 1), cache_position=slot,
                       past_key_values=cache, use_cache=True).logits
        return logits[:, -1].argmax(-1, keepdim=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(3):
            slot.fill_(i)
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        next_token = step()
    graphs[capacity] = cache, token, slot, graph, next_token
    return graphs[capacity]


messages = []  # conversation history (multi-turn)

@torch.no_grad()
def generate(user_msg):
    messages.append({"role": "user", "content": user_msg})
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(DEV)
    if ids.shape[1] >= MAXLEN - args.maxtok:      # conversation too long → start fresh
        del messages[:-1]
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(DEV)
    if ids.shape[1] + args.maxtok > MAXLEN:
        messages.pop()
        print(f"Prompt plus requested output exceeds the {MAXLEN}-token cache.", file=sys.stderr)
        return
    P = ids.shape[1]
    cache, token, slot, graph, next_token = graph_for_turn(P + args.maxtok)
    ar = torch.arange(P, device=DEV)

    def prefill():
        cache.reset()
        return model(ids, position_ids=ar.unsqueeze(0), cache_position=ar,
                     past_key_values=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)

    nxt = prefill()
    out, printed = [], 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(args.maxtok):
        tid = nxt.item()
        if tid == tok.eos_token_id:
            break
        # Let the GPU decode the next token while the CPU renders this one.
        token.copy_(nxt)
        slot.fill_(P + i)
        graph.replay()
        nxt = next_token
        out.append(tid)
        txt = tok.decode(out)
        sys.stdout.write(txt[printed:]); sys.stdout.flush(); printed = len(txt)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    messages.append({"role": "assistant", "content": tok.decode(out, skip_special_tokens=True)})
    print(f"\nDecode speed: {len(out)/dt:.1f} tok/s ({len(out)} output tokens in {dt:.3f} s)", flush=True)
    if (args.profile_replay or args.trace_replay) and out:
        # Capture the terminal prediction as well, including EOS or the unused
        # prediction after the output cap. Both paths perform len(out) replays.
        expected = out + [nxt.item()]
        history = torch.empty(len(expected), device=DEV, dtype=token.dtype)

        def replay(first, steps):
            current = first
            for i in range(steps):
                history[i].copy_(current.view(()))
                token.copy_(current)
                slot.fill_(P + i)
                graph.replay()
                current = next_token
            history[steps].copy_(current.view(()))

        first = prefill()
        torch.cuda.synchronize()
        start = time.perf_counter()
        replay(first, len(out))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if history.tolist() != expected:
            raise RuntimeError("Device-resident replay diverged from the streamed reply")
        print(f"GPU-resident output: {len(out)/elapsed:.1f} tok/s "
              f"({elapsed*1000/len(out):.3f} ms/step, all token IDs matched)", flush=True)
        if args.trace_replay:
            first = prefill()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as profile:
                replay(first, min(8, len(out)))
                torch.cuda.synchronize()
            profile.export_chrome_trace(args.trace_replay)

if args.once:
    generate(sys.stdin.read().strip()); sys.exit(0)

print(f"\n{args.model.split('/')[-1]} · fused int4 + CUDA graph. Chat away (Ctrl-C to quit).\n")
while True:
    try:
        p = input("\033[1m>>> \033[0m")
    except (EOFError, KeyboardInterrupt):
        print(); break
    if p.strip():
        generate(p)
        print()
