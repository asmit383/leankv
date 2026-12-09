"""decode_layer.cu against the per-kernel decode path, Mistral-7B-shaped layers.

Random weights at Mistral's shapes, int4 group-128 quantization as mistral_int4 does it,
the same packed layouts, RoPE tables with theta 1e6 and a 256-slot cache filled up to
position 200. The reference runs the five existing kernels (qkv_rope, decode_attention,
o_proj, gate/up, down) per layer; decoder_chain must match its output and new K/V rows,
for one layer and for 32 layers chained in one launch. Then both are timed in a graph.

    python test_decode_layer.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--waves-per-eu", type=int, default=0,
                help="build decoder_chain for this many waves per SIMD (0 = compiler's choice)")
args = ap.parse_args()
GS, CAP, POS, L = 128, 256, 200, 32
torch.manual_seed(0)
direct = load_ext("sparse_int4_ext_wave64_direct", 64)
attention = load_ext("decode_attention")
layer_ext = load_ext("decode_layer", defines={"CHAIN_WAVES_PER_EU": args.waves_per_eu} if args.waves_per_eu else None)


def quantize(W):
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return direct.pack_weights(packed), scale.squeeze(2).t().contiguous().half()


def pair_rows(w):   # mistral_qkv: RoPE's two channels in adjacent outputs
    return w.reshape(-1, 2, 64, 4096).transpose(1, 2).reshape(-1, 4096)


def make_layer():
    r = lambda *s: torch.randn(*s, device="cuda") * 0.02
    q, k, v, o = r(4096, 4096), r(1024, 4096), r(1024, 4096), r(4096, 4096)
    g, u, d = r(14336, 4096), r(14336, 4096), r(4096, 14336)
    return dict(qkv=quantize(torch.cat((pair_rows(q), pair_rows(k), v))), o=quantize(o),
                gu=quantize(torch.stack((g, u), 1).flatten(0, 1)), dn=quantize(d),
                n1=(torch.rand(4096, device="cuda") + 0.5).half(), n2=(torch.rand(4096, device="cuda") + 0.5).half())


inv_freq = 1.0 / (1e6 ** (torch.arange(0, 128, 2, device="cuda").float() / 128))
freqs = torch.outer(torch.arange(CAP, device="cuda").float(), inv_freq)
emb = torch.cat((freqs, freqs), -1)
cos, sin = emb.cos().half()[None].contiguous(), emb.sin().half()[None].contiguous()
position = torch.full((1,), POS, dtype=torch.long, device="cuda")
slot = position.clone()
keys0 = torch.randn(1, 8, CAP, 128, device="cuda").half()
values0 = torch.randn(1, 8, CAP, 128, device="cuda").half()
scratch = torch.zeros(layer_ext.chain_scratch_bytes() // 4, dtype=torch.int32, device="cuda")


def reference(h, w, keys, values):
    query = direct.qkv_rope(h, *w["qkv"], 0.0, cos, sin, position, slot, keys, values, norm=w["n1"], eps=1e-5)
    a = attention.decode_attention(query.contiguous(), keys, values, slot)
    h2 = direct.sparse_int4_gemv(a.view(1, 1, -1), *w["o"], 0.0, h)
    g = direct.sparse_int4_gemv(h2, *w["gu"], 0.0, None, True, w["n2"], 1e-5)
    return direct.sparse_int4_gemv(g, *w["dn"], 0.0, h2)


def table(ws, caches):
    zero = torch.zeros(len(ws), 4)
    return layer_ext.pack_layers(*[[w[k][i] for w in ws] for k in ("qkv", "o", "gu", "dn") for i in (0, 1)],
                                 [w["n1"] for w in ws], [w["n2"] for w in ws],
                                 [c[0] for c in caches], [c[1] for c in caches], zero)


def stack(h, tab):
    return layer_ext.decoder_chain(h, tab, CAP, 1e-5, cos, sin, position, slot, scratch)


def compare(label, out, ref, caches_f, caches_r):
    err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    k_err = max((kf[0, :, POS].float() - kr[0, :, POS].float()).abs().max().item()
                for (kf, _), (kr, _) in zip(caches_f, caches_r))
    v_err = max((vf[0, :, POS].float() - vr[0, :, POS].float()).abs().max().item()
                for (_, vf), (_, vr) in zip(caches_f, caches_r))
    untouched = all(torch.equal(torch.cat((f[0, :, :POS], f[0, :, POS + 1:]), 1), torch.cat((r[0, :, :POS], r[0, :, POS + 1:]), 1))
                    for cf, cr in zip(caches_f, caches_r) for f, r in zip(cf, cr))
    ok = err < 3e-3 and k_err < 1e-2 and v_err < 1e-2 and untouched and torch.isfinite(out).all().item()
    print(f"{'ok ' if ok else 'BAD'} {label}: h_out rel err {err:.2e}, new K rows max err {k_err:.2e}, "
          f"new V rows max err {v_err:.2e}, other cache rows untouched {untouched}")
    return not ok


failures = 0
h = torch.randn(1, 1, 4096, device="cuda").half()
layers = [make_layer() for _ in range(L)]
fresh = lambda n: [(keys0.clone(), values0.clone()) for _ in range(n)]

# one layer, launched three times: launch numbers and tickets carry over
cr, cf = fresh(1), fresh(1)
ref = reference(h, layers[0], *cr[0])
t1 = table(layers[:1], cf)
for attempt in range(3):
    out = stack(h, t1)
    torch.cuda.synchronize()
    failures += compare(f"1 layer, launch {attempt}", out, ref, cf, cr)

# 32 layers in one launch against the five-kernel chain
cr, cf = fresh(L), fresh(L)
ref = h
for lw, c in zip(layers, cr):
    ref = reference(ref, lw, *c)
tL = table(layers, cf)
out = stack(h, tL)
torch.cuda.synchronize()
failures += compare(f"{L} layers in one launch", out, ref, cf, cr)
# the same layers as 32 one-layer launches: any difference from the single launch is a
# cross-layer race, not arithmetic
cs = fresh(L)
x = h
for lw, c in zip(layers, cs):
    x = stack(x, table([lw], [c]))
torch.cuda.synchronize()
same = torch.equal(x, out) and all(torch.equal(a, b) for ca, cb in zip(cs, cf) for a, b in zip(ca, cb))
failures += not same
print(f"{'ok ' if same else 'BAD'} {L} layers in one launch equal {L} one-layer launches: {same} "
      f"(max diff {(x.float() - out.float()).abs().max().item():.2e})")


def timed(fn, label):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    print(f"{label:28} {a.elapsed_time(b) * 1000 / 20 / L:6.2f} us per layer", flush=True)


def chain():
    x = h
    for lw, c in zip(layers, cr):
        x = reference(x, lw, *c)


timed(chain, "five kernels per layer")
timed(lambda: stack(h, tL), f"{L} layers in one launch")

# where the 32-layer launch spends its time: per phase, medians over layers 1..30 of the
# time from the previous phase's last block to this phase's first and last done
stamps = torch.zeros(L * 2464 * 3, dtype=torch.int64, device="cuda")
layer_ext.decoder_chain(h, tL, CAP, 1e-5, cos, sin, position, slot, scratch, stamps)
torch.cuda.synchronize()
st = stamps.view(L, 2464, 3).double().cpu() * 0.01   # us
bounds = [0, 384, 416, 672, 1568, 2464]
names = ["QKV", "attention", "o_proj", "gate/up", "down"]
for i, name in enumerate(names):
    lag, span, start = [], [], []
    for layer in range(1, L - 1):
        blocks = st[layer, bounds[i]:bounds[i + 1]]
        prev = st[layer, bounds[i - 1]:bounds[i]] if i else st[layer - 1, bounds[4]:bounds[5]]
        prev_done = prev[:, 2].max()
        lag.append((blocks[:, 1].min() - prev_done).item())    # last producer done -> first consumer sees it
        span.append((blocks[:, 2].max() - prev_done).item())   # -> this phase complete
        start.append((prev_done - blocks[:, 0].min()).item())   # how early its first block was resident
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"{name:10} signal {med(lag):6.2f} us   phase done {med(span):6.2f} us after the previous   "
          f"first block resident {med(start):7.2f} us before")

print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
