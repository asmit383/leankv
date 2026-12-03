"""Fused int4 + CUDA graph: the combined push.

Fuses q/k/v and gate/up into single graph-safe int4 GEMVs (tunable split-K), then
captures the decode step as a CUDA graph and replays it. Now that fusion + BLOCK_K
tuning made decode launch/overhead-bound (not weight-bound), graphs should pay off.
"""
import warnings, os, logging, time
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
import transformers; transformers.logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)
from ext_build import load_ext
from mistral_int4 import install_int4

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
ap.add_argument("--ntok", type=int, default=128)
ap.add_argument("--thr", type=float, default=0.0)
ap.add_argument("--blockk", type=int, default=128)
ap.add_argument("--thresholds", default="", help="calibrated thresholds.json (per-layer)")
ap.add_argument("--ext", default="sparse_int4_ext_gs", help="ext source (gs=two-pass safe, lop3=atomic)")
ap.add_argument("--prompt", default="Explain memory-bound GPU kernels in detail:")
ap.add_argument("--profile-decode", action="store_true", help="profile one eager static-cache decode step after timing graph replay")
ap.add_argument("--fused-decode", action="store_true", help="fuse Mistral RoPE and cache writes on ROCm, plus RMSNorm on MI350X")
args = ap.parse_args()
DEV = "cuda"
import json
TH = json.load(open(args.thresholds)) if args.thresholds else {}
def tget(i, kind): return TH.get(f"{i}_{kind}", args.thr)

ext = load_ext(args.ext, args.blockk)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(DEV).eval()
thr = args.thr
install_int4(model, ext, tget, args.blockk, args.fused_decode)
cfg = model.config
prompt_ids = tok(args.prompt, return_tensors="pt").input_ids.to(DEV)
P = prompt_ids.shape[1]; MAXLEN = P + args.ntok + 8

if args.fused_decode:
    from mistral_decode import install_decode_ops
    install_decode_ops(model, MAXLEN)

@torch.no_grad()
def eager():
    ids = tok(args.prompt, return_tensors="pt").to(DEV)
    model.generate(**ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize(); t = time.time()
    out = model.generate(**ids, max_new_tokens=args.ntok, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    elapsed = time.time() - t
    tokens = out[0][P:].tolist()
    return len(tokens) / elapsed, tokens

@torch.no_grad()
def graphed():
    cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=MAXLEN, device=DEV, dtype=torch.float16)
    pos = torch.arange(P, device=DEV)
    cur = model(prompt_ids, position_ids=pos.unsqueeze(0), cache_position=pos,
                past_key_values=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    si = torch.zeros((1, 1), dtype=torch.long, device=DEV)
    sp = torch.zeros((1,), dtype=torch.long, device=DEV)
    pid = torch.zeros((1, 1), dtype=torch.long, device=DEV)
    def step():
        return model(si, position_ids=pid, cache_position=sp, past_key_values=cache, use_cache=True).logits
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            si.copy_(cur); sp.fill_(P + i); pid.fill_(P + i); step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    si.copy_(cur); sp.fill_(P); pid.fill_(P)
    with torch.cuda.graph(g):
        so = step()
    cache.reset()
    cur = model(prompt_ids, position_ids=pos.unsqueeze(0), cache_position=pos,
                past_key_values=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize(); t = time.time()
    toks = [cur.item()]; nxt = cur
    for i in range(args.ntok):
        si.copy_(nxt); sp.fill_(P + i); pid.fill_(P + i); g.replay()
        nxt = so[:, -1].argmax(-1, keepdim=True); toks.append(nxt.item())
    torch.cuda.synchronize()
    rate = args.ntok / (time.time() - t)
    if args.profile_decode:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            step()
            torch.cuda.synchronize()
        print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))
    return rate, toks[:args.ntok]

print(f"model: {args.model}  fused int4  BLOCK_K={args.blockk}  thr={thr}  ntok={args.ntok}\n")
e, et = eager();   print(f"eager   : {e:6.1f} tok/s")
gr, gt = graphed(); print(f"graphed : {gr:6.1f} tok/s   ({gr/e:.2f}x)")
print(f"\ncorrectness: {sum(a == b for a, b in zip(et, gt))}/{len(et)} tokens match default eager generate")
if args.fused_decode:
    with torch.no_grad():
        reference_cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=MAXLEN,
                                      device=DEV, dtype=torch.float16)
        inputs = tok(args.prompt, return_tensors="pt").to(DEV)
        reference = model.generate(**inputs, past_key_values=reference_cache, max_new_tokens=args.ntok,
                                   do_sample=False, pad_token_id=tok.eos_token_id)[0, P:].tolist()
    print(f"correctness: {sum(a == b for a, b in zip(reference, gt))}/{len(reference)} tokens match static-cache eager generate")
print(f"graphed text: {tok.decode(gt[:36])!r}")
