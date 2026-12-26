"""decode_stream_layer.cu against the five-kernel decode path, Mistral-7B-shaped layers.

Random weights at Mistral's shapes, int4 group-128 quantization as mistral_int4 does it,
the production pack_weights layout (permuted once by stream_pack into page order), RoPE
tables with theta 1e6 and a 256-slot cache filled up to position 200.  The reference runs
the five existing kernels (qkv_rope, decode_attention, o_proj, gate/up, down) per layer.
stream_layers must match its output and new K/V rows for one layer; 32 layers in one launch
must equal 32 launches of one layer bit for bit, eagerly and replayed from a CUDA graph.

    python test_decode_stream_layer.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_build import load_ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=32)
ap.add_argument("--replays", type=int, default=20)
ap.add_argument("--depth", type=int, default=0, help="pages in flight per wave (0 = the kernel's default)")
ap.add_argument("--nowait", action="store_true", help="skip every hand-off wait (wrong results, stream time only)")
args = ap.parse_args()
GS, CAP, POS, L = 128, 256, 200, args.layers
torch.manual_seed(0)
direct = load_ext("sparse_int4_ext_wave64_direct", 64)
attention = load_ext("decode_attention")
stream_ext = load_ext("decode_stream_layer", defines={"DEPTH": args.depth or 16, "NOWAIT": int(args.nowait)})


def quantize(W):
    """The production int4 quantization: group-128 scale = max|w| / 7, offset binary."""
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // GS, GS)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
    u = (q + 8).to(torch.uint8).t().contiguous()
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return direct.pack_weights(packed), scale.squeeze(2).t().contiguous().half()   # production layout, [K/128, N]


def pair_rows(w):   # mistral_qkv: RoPE's two channels in adjacent outputs
    return w.reshape(-1, 2, 64, 4096).transpose(1, 2).reshape(-1, 4096)


def make_layer():
    r = lambda *s: torch.randn(*s, device="cuda") * 0.02
    q, k, v, o = r(4096, 4096), r(1024, 4096), r(1024, 4096), r(4096, 4096)
    g, u, d = r(14336, 4096), r(14336, 4096), r(4096, 14336)
    return dict(qkv=quantize(torch.cat((pair_rows(q), pair_rows(k), v))), o=quantize(o),
                gu=quantize(torch.stack((g, u), 1).flatten(0, 1)), dn=quantize(d),
                n1=(torch.rand(4096, device="cuda") + 0.5).half(), n2=(torch.rand(4096, device="cuda") + 0.5).half())


def streamed(w, k):
    """Production packed weights -> the ring's page order, and the scales as [N, K/128]."""
    return stream_ext.stream_pack(w[0], k), w[1].t().contiguous()


inv_freq = 1.0 / (1e6 ** (torch.arange(0, 128, 2, device="cuda").float() / 128))
freqs = torch.outer(torch.arange(CAP, device="cuda").float(), inv_freq)
emb = torch.cat((freqs, freqs), -1)
cos, sin = emb.cos().half()[None].contiguous(), emb.sin().half()[None].contiguous()
position = torch.full((1,), POS, dtype=torch.long, device="cuda")
slot = position.clone()
keys0 = torch.randn(1, 8, CAP, 128, device="cuda").half()
values0 = torch.randn(1, 8, CAP, 128, device="cuda").half()
# 0xFF bytes: NaN as fp16 and as fp32 (the attention partials); 0x7F7F7F7F is a finite fp32
scratch = torch.full((stream_ext.stream_scratch_bytes() // 4,), -1, dtype=torch.int32, device="cuda")
epoch = torch.zeros(1, dtype=torch.int32, device="cuda")


def reference(h, w, keys, values):
    query = direct.qkv_rope(h, *w["qkv"], 0.0, cos, sin, position, slot, keys, values, norm=w["n1"], eps=1e-5)
    a = attention.decode_attention(query.contiguous(), keys, values, slot)
    h2 = direct.sparse_int4_gemv(a.view(1, 1, -1), *w["o"], 0.0, h)
    g = direct.sparse_int4_gemv(h2, *w["gu"], 0.0, None, True, w["n2"], 1e-5)
    return direct.sparse_int4_gemv(g, *w["dn"], 0.0, h2)


alive = []   # the table holds raw pointers, so the packed weights must outlive it


def table(ws, caches):
    zero = torch.zeros(len(ws), 4)
    qkv = [streamed(w["qkv"], 4096) for w in ws]
    o = [streamed(w["o"], 4096) for w in ws]
    gu = [streamed(w["gu"], 4096) for w in ws]
    dn = [streamed(w["dn"], 14336) for w in ws]
    alive.append((qkv, o, gu, dn))
    return stream_ext.pack_stream_layers(
        [x[0] for x in qkv], [x[1] for x in qkv], [x[0] for x in o], [x[1] for x in o],
        [x[0] for x in gu], [x[1] for x in gu], [x[0] for x in dn], [x[1] for x in dn],
        [w["n1"] for w in ws], [w["n2"] for w in ws],
        [c[0] for c in caches], [c[1] for c in caches], zero)


def run(h, tab, first, count, stamps=None):
    return stream_ext.stream_layers(h, tab, first, count, CAP, 1e-5, cos, sin, position, slot, scratch, epoch,
                                    stamps=stamps)


# The two paths differ by one fp16 ulp in some attention outputs, and int8 activation rounding
# amplifies that: +-1 ulp on the attention output moves the five-kernel path's own layer output by
# 1.2e-2 with these random weights (measured), so a tighter bound would test the rounding.
def compare(label, out, ref, caches_s, caches_r, tol=2e-2, kv_tol=1e-2):
    err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    k_err = max((ks[0, :, POS].float() - kr[0, :, POS].float()).abs().max().item()
                for (ks, _), (kr, _) in zip(caches_s, caches_r))
    v_err = max((vs[0, :, POS].float() - vr[0, :, POS].float()).abs().max().item()
                for (_, vs), (_, vr) in zip(caches_s, caches_r))
    untouched = all(torch.equal(torch.cat((s[0, :, :POS], s[0, :, POS + 1:]), 1),
                                torch.cat((r[0, :, :POS], r[0, :, POS + 1:]), 1))
                    for cs, cr in zip(caches_s, caches_r) for s, r in zip(cs, cr))
    ok = err < tol and k_err < kv_tol and v_err < kv_tol and untouched and torch.isfinite(out).all().item()
    print(f"{'ok ' if ok else 'BAD'} {label}: h_out rel err {err:.2e}, new K rows max err {k_err:.2e}, "
          f"new V rows max err {v_err:.2e}, other cache rows untouched {untouched}")
    return not ok


failures = 0
h = torch.randn(1, 1, 4096, device="cuda").half()
layers = [make_layer() for _ in range(L)]
fresh = lambda n: [(keys0.clone(), values0.clone()) for _ in range(n)]

# one layer, launched three times: the epoch, and so the hand-off copies, rotate
cr, cs = fresh(1), fresh(1)
ref = reference(h, layers[0], *cr[0])
t1 = table(layers[:1], cs)
outs = []
for attempt in range(3):
    out = run(h, t1, 0, 1)
    torch.cuda.synchronize()
    outs.append(out.clone())
    failures += compare(f"1 layer, launch {attempt}", out, ref, cs, cr)
same = all(torch.equal(outs[0], o) for o in outs[1:])
print(f"{'ok ' if same else 'BAD'} 1 layer repeatable across launches: {same}")
failures += not same

# 32 layers, one launch each, against the five-kernel chain: the rounding accumulates, so the bound
# only catches gross errors; the bit-exact comparisons below and the model's perplexity test the chain.
cr, cs = fresh(L), fresh(L)
c_init = [(k.clone(), v.clone()) for k, v in cs]
ref = h
for lw, c in zip(layers, cr):
    ref = reference(ref, lw, *c)
tL = table(layers, cs)
x = h
for i, (lw, c) in enumerate(zip(layers, cs)):
    x = run(x, tL, i, 1)
torch.cuda.synchronize()
failures += compare(f"{L} layers chained", x, ref, cs, cr, tol=2e-1, kv_tol=1.0)

# all layers in one launch, from the same inputs and caches
saved_x = x.clone()
saved_c = [(k.clone(), v.clone()) for k, v in cs]
for (k, v), (k0, v0) in zip(cs, c_init):
    k.copy_(k0)
    v.copy_(v0)
x2 = run(h, tL, 0, L)
torch.cuda.synchronize()
same = torch.equal(x2, saved_x) and all(torch.equal(a, b) for ca, cb in zip(cs, saved_c) for a, b in zip(ca, cb))
print(f"{'ok ' if same else 'BAD'} {L} layers in one launch equal {L} launches bit for bit: {same}")
failures += not same

# graph replay: capture the whole chain, check it replays bit-identically, then time it
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2):
        y = run(h, tL, 0, L)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = run(h, tL, 0, L)
g.replay()
torch.cuda.synchronize()
first = y.clone()
replay_same = True
for _ in range(1000):
    g.replay()
    replay_same &= torch.equal(first, y)
replay_same &= torch.equal(first, saved_x)
print(f"{'ok ' if replay_same else 'BAD'} 1000 graph replays bit-identical to the launches: {replay_same}")
failures += not replay_same

a, b = torch.cuda.Event(True), torch.cuda.Event(True)
for _ in range(3):
    g.replay()
a.record()
for _ in range(args.replays):
    g.replay()
b.record()
torch.cuda.synchronize()
per_layer = a.elapsed_time(b) * 1000 / args.replays / L
print(f"{L} layers, one launch, in a graph:       {per_layer:6.2f} us per layer "
      f"({1e6 / per_layer / 32:.0f} tok/s if the head and misc are free)")


def ref_chain():
    y = h
    for lw, c in zip(layers, cr):
        y = reference(y, lw, *c)


s2 = torch.cuda.Stream()
s2.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s2):
    for _ in range(2):
        ref_chain()
torch.cuda.current_stream().wait_stream(s2)
g2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g2):
    ref_chain()
for _ in range(3):
    g2.replay()
a.record()
for _ in range(args.replays):
    g2.replay()
b.record()
torch.cuda.synchronize()
print(f"{L} layers, five kernels per layer:      {a.elapsed_time(b) * 1000 / args.replays / L:6.2f} us per layer")

# where the layer's time goes: one stamped launch right behind a second of sustained load
stamps = torch.zeros(256 * 24, dtype=torch.int64, device="cuda")
run(h, tL, 0, L, stamps=stamps)
for _ in range(400):
    g.replay()
run(h, tL, 0, L, stamps=stamps)
torch.cuda.synchronize()
st = stamps.view(256, 24).double().cpu() * 0.01   # s_memrealtime is 100 MHz -> 10 ns ticks
st -= st[:, 0].min()
at = st[:32]
print(f"attention (32 workgroups, med/max): start {at[:, 3].median():.2f}/{at[:, 3].max():.2f}, q k v arrived "
      f"{at[:, 4].median():.2f}/{at[:, 4].max():.2f}, scanned {at[:, 5].median():.2f}/{at[:, 5].max():.2f}, "
      f"stored {at[:, 19].median():.2f}/{at[:, 19].max():.2f}")
for kind, (name, staged) in enumerate((("attention -> o", 7), ("o -> gate/up", 10), ("gate/up -> down", 13))):
    made = (at if kind == 0 else st)[:, 19 + kind].max()   # the last producer's rows are in memory
    users = st[32:] if kind == 1 else st   # the attention workgroups take no gate/up rows
    seen, ready = users[:, 15 + kind], users[:, staged]
    print(f"{name:16s} last rows in memory {made:6.2f}, flags seen +{(seen - made).median():.2f}/+{(seen - made).max():.2f}, "
          f"input staged +{(ready - seen).median():.2f}/+{(ready - seen).max():.2f}")
names, mb = ["QKV", "attention", "o_proj", "gate/up", "down"], [13.0, 0, 8.7, 60.6, 30.3]
print("phase      start med/max   staged med/max   rows done med/max   stream")
for i, n in enumerate(names):
    rows = st[:32] if n == "attention" else st[32:] if n == "gate/up" else st
    c = [rows[:, 3 * i + k] for k in range(3)]
    if n == "attention":
        print(f"{n:9s} {c[0].median():6.2f} {c[0].max():6.2f}")
        continue
    rate = mb[i] / (c[2] - c[1]).median().item()
    print(f"{n:9s} {c[0].median():6.2f} {c[0].max():6.2f}   {c[1].median():6.2f} {c[1].max():6.2f}   "
          f"{c[2].median():6.2f} {c[2].max():6.2f}   {rate:5.2f} TB/s")
a.record()
for _ in range(100):
    g.replay()
b.record()
torch.cuda.synchronize()
print(f"sustained: {a.elapsed_time(b) * 1000 / 100 / L:6.2f} us per layer")

print("ALL OK" if failures == 0 else f"{failures} FAILURES")
sys.exit(1 if failures else 0)
