"""Install batch-one int4 projections used by the Mistral graph benchmarks."""
import torch
import torch.nn.functional as F

from ext_build import prepare_weights
from mistral_qkv import install_qkv


@torch.no_grad()
def install_int4(model, ext, tget, blockk, fused_decode, mlp_ext=None, head=False):
    """`mlp_ext` (fused decode only) runs gate/up and down on a different extension,
    e.g. the row-skipping kernel, with weights prepared for that extension.
    `head` also quantizes lm_head; with a fused-norm extension, install_decode_ops then
    applies the final RMSNorm inside it."""
    device = model.device
    group_size = 128

    def dec(x): return x.shape[0] == 1 and x.shape[1] == 1

    @torch.no_grad()
    def quantize_int4(W, target=ext):
        out, inn = W.shape
        Wg = W.float().reshape(out, inn // group_size, group_size)
        scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
        q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
        u = (q + 8).to(torch.uint8).t().contiguous()
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
        return prepare_weights(target, packed.to(device)), scale.squeeze(2).t().contiguous().half().to(device)

    @torch.no_grad()
    def install_single(mod, tv):
        Wp, Sc = quantize_int4(mod.weight); w = mod.weight.data
        mod.forward = lambda x, Wp=Wp, Sc=Sc, w=w, tv=tv: ext.sparse_int4_gemv(x, Wp, Sc, tv) if dec(x) else F.linear(x, w)
        # decode only: projection plus residual, added in the kernel epilogue
        mod._leankv_residual = lambda x, residual, Wp=Wp, Sc=Sc, tv=tv: ext.sparse_int4_gemv(x, Wp, Sc, tv, residual)

    for i, layer in enumerate(model.model.layers):
        at, mlp = layer.self_attn, layer.mlp
        install_qkv(at, quantize_int4, ext, tget(i, "qkv"), fused_decode and blockk == 64)
        install_single(at.o_proj, tget(i, "o"))
        if fused_decode:
            from mistral_decode import install_mlp
            mx = mlp_ext or ext
            if install_mlp(mlp, lambda W, mx=mx: quantize_int4(W, mx), mx, tget(i, "gateup"), tget(i, "down")):
                continue
        Wp2, Sc2 = quantize_int4(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0))
        gt = {"W": Wp2, "S": Sc2, "ng": mlp.gate_proj.out_features, "u": None,
              "t": tget(i, "gateup"), "wg": mlp.gate_proj.weight.data, "wu": mlp.up_proj.weight.data}
        def gate_fwd(x, gt=gt):
            if dec(x):
                y = ext.sparse_int4_gemv(x, gt["W"], gt["S"], gt["t"]); ng = gt["ng"]
                gt["u"] = y[..., ng:].contiguous(); return y[..., :ng].contiguous()
            return F.linear(x, gt["wg"])
        mlp.gate_proj.forward = gate_fwd
        mlp.up_proj.forward = (lambda x, gt=gt: gt["u"] if dec(x) else F.linear(x, gt["wu"]))
        install_single(mlp.down_proj, tget(i, "down"))

    if head:
        Wh, Sh = quantize_int4(model.lm_head.weight)
        wh = model.lm_head.weight.data
        model.lm_head.forward = lambda x: ext.sparse_int4_gemv(x, Wh, Sh, 0.0) if dec(x) else F.linear(x, wh)
        if getattr(ext, "fused_rms_norm", False):
            # decode only: x is the un-normalized final hidden state
            model.lm_head._leankv_norm_head = lambda x, norm: ext.sparse_int4_gemv(
                x, Wh, Sh, 0.0, None, False, norm.weight, norm.variance_epsilon)
