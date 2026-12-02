"""Fused single-token operators for the ROCm Mistral graph harness (Transformers 4.44)."""
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import StaticCache
from transformers.models.mistral.modeling_mistral import MistralSdpaAttention


@triton.jit
def _rotate_and_store(Q, K, V, Q_OUT, K_CACHE, V_CACHE, COS, SIN, POS, SLOT,
                      HEADS: tl.constexpr, WIDTH: tl.constexpr, CAPACITY: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, WIDTH)
    position = tl.load(POS)
    slot = tl.load(SLOT)
    if head < HEADS:
        src = Q + head * WIDTH
    else:
        src = K + (head - HEADS) * WIDTH
    x = tl.load(src + d)
    other = tl.load(src + (d + WIDTH // 2) % WIDTH)
    rotated = tl.where(d < WIDTH // 2, -other, other)
    # The Transformers path rounds both products to fp16 before the sum.
    a = (x * tl.load(COS + position * WIDTH + d)).to(tl.float16)
    b = (rotated * tl.load(SIN + position * WIDTH + d)).to(tl.float16)
    if head < HEADS:
        tl.store(Q_OUT + head * WIDTH + d, a + b)
    else:
        kv_head = head - HEADS
        dst = (kv_head * CAPACITY + slot) * WIDTH + d
        tl.store(K_CACHE + dst, a + b)
        tl.store(V_CACHE + dst, tl.load(V + kv_head * WIDTH + d))


def _wrap_attention(attn, cos, sin):
    original = attn.forward

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False,
                cache_position=None, **kwargs):
        static = type(past_key_value) is StaticCache
        keys = past_key_value.key_cache[self.layer_idx] if static else None
        if (hidden_states.shape[:2] != (1, 1) or not static
                or keys.shape[0] != 1 or keys.size(2) > cos.size(1) or not keys.is_contiguous()
                or (attention_mask is not None and attention_mask.shape[1] != 1)
                or output_attentions or position_ids is None or cache_position is None):
            return original(hidden_states, attention_mask, position_ids, past_key_value,
                            output_attentions, use_cache, cache_position, **kwargs)
        values = past_key_value.value_cache[self.layer_idx]
        if hasattr(self, "_leankv_qkv"):
            query = self._leankv_qkv(hidden_states, cos, sin, position_ids, cache_position, keys, values)
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            query = torch.empty_like(q)
            _rotate_and_store[(self.num_heads + self.num_key_value_heads,)](
                q, k, v, query, keys, values, cos, sin, position_ids, cache_position,
                self.num_heads, self.head_dim, keys.size(2), num_warps=1, enable_fp_fusion=False)
        mask = attention_mask[..., :keys.size(2)] if attention_mask is not None else None
        # Give each KV head its own batch entry so the query groups can share
        # the cache through zero-stride views during single-token attention.
        groups = self.num_key_value_groups
        output = F.scaled_dot_product_attention(
            query.view(self.num_key_value_heads, groups, 1, self.head_dim),
            keys[0, :, None].expand(-1, groups, -1, -1),
            values[0, :, None].expand(-1, groups, -1, -1), attn_mask=mask)
        return self.o_proj(output.reshape(1, 1, -1)), None, past_key_value

    attn.forward = MethodType(forward, attn)


def install_mlp(mlp, quantize, ext, gate_threshold, down_threshold):
    if (not getattr(ext, "fused_mistral_mlp", False) or not isinstance(mlp.act_fn, torch.nn.SiLU)
            or mlp.gate_proj.weight.shape != (14336, 4096)):
        return False
    paired = torch.stack((mlp.gate_proj.weight, mlp.up_proj.weight), dim=1).flatten(0, 1)
    gate, gate_scale = quantize(paired)
    down, down_scale = quantize(mlp.down_proj.weight)
    original = mlp.forward

    def decode(x, residual=None):
        activated = ext.sparse_int4_gemv(x, gate, gate_scale, gate_threshold, gate=True)
        return ext.sparse_int4_gemv(activated, down, down_scale, down_threshold, residual)

    def forward(x):
        return decode(x) if x.shape == (1, 1, 4096) else original(x)

    mlp.forward = forward
    mlp._leankv_decode = decode
    return True


def _wrap_layer(layer, add_rms):
    original = layer.forward
    norm = layer.post_attention_layernorm

    def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, **kwargs):
        if hidden_states.shape != (1, 1, 4096) or type(past_key_value) is not StaticCache or output_attentions:
            return original(hidden_states, attention_mask, position_ids, past_key_value,
                            output_attentions, use_cache, cache_position, **kwargs)
        attn, _, cache = layer.self_attn(
            layer.input_layernorm(hidden_states), attention_mask=attention_mask, position_ids=position_ids,
            past_key_value=past_key_value, use_cache=use_cache, cache_position=cache_position, **kwargs)
        residual, normalized = add_rms(hidden_states, attn, norm.weight, norm.variance_epsilon)
        output = layer.mlp._leankv_decode(normalized, residual)
        return (output, cache) if use_cache else (output,)

    layer.forward = forward


def _wrap_norm(norm, kernel):
    original = norm.forward

    def forward(x):
        if x.shape == (1, 1, 4096) and x.is_contiguous() and x.dtype == torch.float16:
            return kernel(x, norm.weight, norm.variance_epsilon)
        return original(x)

    norm.forward = forward


@torch.no_grad()
def install_decode_ops(model, capacity):
    layers = model.model.layers
    first = layers[0].self_attn
    weight = model.model.norm.weight
    if (not torch.version.hip or weight.dtype != torch.float16 or model.training
            or any(type(layer.self_attn) is not MistralSdpaAttention for layer in layers)
            or triton.next_power_of_2(first.head_dim) != first.head_dim):
        raise ValueError("Fused decode requires fp16 ROCm Mistral SDPA with power-of-two head width")
    positions = torch.arange(capacity, device=weight.device).unsqueeze(0)
    cos, sin = first.rotary_emb(weight, positions)
    cos, sin = cos.contiguous(), sin.contiguous()
    for layer in layers:
        _wrap_attention(layer.self_attn, cos, sin)
    # The fp32 reduction order in this kernel matches the ROCm 2.9.1 torch build.
    arch = torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
    if arch == "gfx950" and weight.numel() == 4096 and torch.__version__.split("+")[0] == "2.9.1":
        from ext_build import load_ext
        norm_ext = load_ext("mistral_rmsnorm_gfx950")
        rms = norm_ext.rms
        for layer in layers:
            if hasattr(layer.mlp, "_leankv_decode"):
                _wrap_layer(layer, norm_ext.add_rms)
            _wrap_norm(layer.input_layernorm, rms)
            _wrap_norm(layer.post_attention_layernorm, rms)
        _wrap_norm(model.model.norm, rms)
