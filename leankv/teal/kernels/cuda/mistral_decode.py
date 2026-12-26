"""Fused single-token operators for the Mistral graph harness (Transformers 4.44).

The fused norms and int4 projections are ROCm gfx950 only; the attention, lm_head and greedy
kernels also build for NVIDIA, so the decode path can be checked on a cheap CUDA GPU."""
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


def _wrap_attention(attn, cos, sin, decode_attention=None, fused_attention=False):
    original = attn.forward

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False,
                cache_position=None, **kwargs):
        # leankv_norm: hidden_states is un-normalized; the QKV projection applies this
        # RMSNorm and the returned output already includes the residual hidden_states.
        fused_norm = kwargs.pop("leankv_norm", None)
        static = type(past_key_value) is StaticCache
        keys = past_key_value.key_cache[self.layer_idx] if static else None
        if (hidden_states.shape[:2] != (1, 1) or not static
                or keys.shape[0] != 1 or keys.size(2) > cos.size(1) or not keys.is_contiguous()
                or (attention_mask is not None and attention_mask.shape[1] != 1)
                or output_attentions or position_ids is None or cache_position is None):
            if fused_norm is None:
                return original(hidden_states, attention_mask, position_ids, past_key_value,
                                output_attentions, use_cache, cache_position, **kwargs)
            out = original(fused_norm(hidden_states), attention_mask, position_ids, past_key_value,
                           output_attentions, use_cache, cache_position, **kwargs)
            return (out[0] + hidden_states,) + tuple(out[1:])
        values = past_key_value.value_cache[self.layer_idx]
        if fused_attention and decode_attention is not None and attention_mask is not None \
                and hasattr(self, "_leankv_qkv_attend"):
            output = self._leankv_qkv_attend(hidden_states, cos, sin, position_ids, cache_position, keys, values,
                                             norm=fused_norm)
            if fused_norm is not None:
                return self.o_proj._leankv_residual(output.reshape(1, 1, -1), hidden_states), None, past_key_value
            return self.o_proj(output.reshape(1, 1, -1)), None, past_key_value
        if fused_norm is not None:
            query = self._leankv_qkv(hidden_states, cos, sin, position_ids, cache_position, keys, values,
                                     norm=fused_norm)
        elif hasattr(self, "_leankv_qkv"):
            query = self._leankv_qkv(hidden_states, cos, sin, position_ids, cache_position, keys, values)
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            query = torch.empty_like(q)
            _rotate_and_store[(self.num_heads + self.num_key_value_heads,)](
                q, k, v, query, keys, values, cos, sin, position_ids, cache_position,
                self.num_heads, self.head_dim, keys.size(2), num_warps=1, enable_fp_fusion=False)
        if decode_attention is not None and attention_mask is not None:
            # Static-cache causal mask: positions 0..cache_position are visible.
            output = decode_attention(query.contiguous(), keys, values, cache_position)
        else:
            mask = attention_mask[..., :keys.size(2)] if attention_mask is not None else None
            # Give each KV head its own batch entry so the query groups can share
            # the cache through zero-stride views during single-token attention.
            groups = self.num_key_value_groups
            output = F.scaled_dot_product_attention(
                query.view(self.num_key_value_heads, groups, 1, self.head_dim),
                keys[0, :, None].expand(-1, groups, -1, -1),
                values[0, :, None].expand(-1, groups, -1, -1), attn_mask=mask)
        if fused_norm is not None:
            return self.o_proj._leankv_residual(output.reshape(1, 1, -1), hidden_states), None, past_key_value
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

    def decode(x, residual=None, norm=None):
        # norm: x is un-normalized and the gate/up kernel applies this RMSNorm itself
        extra = {"norm": norm.weight, "eps": norm.variance_epsilon} if norm is not None else {}
        activated = ext.sparse_int4_gemv(x, gate, gate_scale, gate_threshold, gate=True, **extra)
        return ext.sparse_int4_gemv(activated, down, down_scale, down_threshold, residual)

    def forward(x):
        return decode(x) if x.shape == (1, 1, 4096) else original(x)

    mlp.forward = forward
    mlp._leankv_decode = decode
    mlp._leankv_fused_norm = getattr(ext, "fused_rms_norm", False)
    return True


def _wrap_layer(layer, add_rms, fused_norms):
    """fused_norms: both RMSNorms run inside the following projections (QKV, gate/up),
    and o_proj adds the residual, so the layer launches no separate norm kernel."""
    original = layer.forward
    norm = layer.post_attention_layernorm

    def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, **kwargs):
        if hidden_states.shape != (1, 1, 4096) or type(past_key_value) is not StaticCache or output_attentions:
            return original(hidden_states, attention_mask, position_ids, past_key_value,
                            output_attentions, use_cache, cache_position, **kwargs)
        if fused_norms:
            residual, _, cache = layer.self_attn(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=past_key_value, use_cache=use_cache, cache_position=cache_position,
                leankv_norm=layer.input_layernorm, **kwargs)
            output = layer.mlp._leankv_decode(residual, residual, norm=norm)
            return (output, cache) if use_cache else (output,)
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
def install_decode_ops(model, capacity, fuse_norms=True, attention_splits=1, head=None, fused_attention=False):
    """attention_splits > 1: decode_attention_split.cu with that many workgroups per head.
    head: None keeps the stock lm_head (or the int4 head from install_int4); "fp16" or "int8"
    runs decode_head_gemv.cu with the final RMSNorm fused in. fused_attention: single-token
    attention runs inside the QKV launch (qkv_attend) where the int4 QKV path is installed."""
    layers = model.model.layers
    first = layers[0].self_attn
    weight = model.model.norm.weight
    if (weight.dtype != torch.float16 or model.training
            or any(type(layer.self_attn) is not MistralSdpaAttention for layer in layers)
            or triton.next_power_of_2(first.head_dim) != first.head_dim):
        raise ValueError("Fused decode requires fp16 Mistral SDPA with power-of-two head width")
    if attention_splits < 1:
        raise ValueError("attention_splits must be positive")
    if head is not None and hasattr(model.lm_head, "_leankv_norm_head"):
        raise ValueError("head replaces the stock lm_head; this model already has the int4 head")
    positions = torch.arange(capacity, device=weight.device).unsqueeze(0)
    cos, sin = first.rotary_emb(weight, positions)
    cos, sin = cos.contiguous(), sin.contiguous()
    from ext_build import load_ext
    attend = None
    if first.head_dim == 128:
        if attention_splits == 1:
            attend = load_ext("decode_attention").decode_attention
        else:
            split = load_ext("decode_attention_split").decode_attention_split
            attend = lambda query, keys, values, position: split(query, keys, values, position, attention_splits)
    for layer in layers:
        _wrap_attention(layer.self_attn, cos, sin, attend, fused_attention and attention_splits == 1)
    norm_head = _gemv_head(model, head) if head is not None else None
    # The fp32 reduction order in this kernel matches the ROCm 2.9.1 torch build.
    arch = torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0] if torch.version.hip else ""
    if arch == "gfx950" and weight.numel() == 4096 and torch.__version__.split("+")[0] == "2.9.1":
        norm_ext = load_ext("mistral_rmsnorm_gfx950")
        rms = norm_ext.rms
        for layer in layers:
            if hasattr(layer.mlp, "_leankv_decode"):
                attn = layer.self_attn
                fused = (fuse_norms and getattr(attn, "_leankv_qkv_norm", False)
                         and hasattr(attn.o_proj, "_leankv_residual") and layer.mlp._leankv_fused_norm)
                _wrap_layer(layer, norm_ext.add_rms, fused)
            _wrap_norm(layer.input_layernorm, rms)
            _wrap_norm(layer.post_attention_layernorm, rms)
        if norm_head is None and fuse_norms:
            norm_head = getattr(model.lm_head, "_leankv_norm_head", None)
        if norm_head is None:
            _wrap_norm(model.model.norm, rms)
    if norm_head is not None:
        _fuse_final_norm(model, norm_head)
    if attend is not None:
        _skip_decode_mask(model.model)
    model._leankv_greedy_advance = load_ext("decode_head").greedy_advance


@torch.no_grad()
def install_stream_layers(model, threshold=lambda layer, kind: 0.0):
    """Decode only, gfx950: all decoder layers run in one stream_layers launch
    (decode_stream_layer.cu) on W4A8 weights quantized as install_int4 does them: the
    production pack_weights layout, permuted once into page order. Layer 0's forward launches
    all of them and the other layers pass the result through. Prefill and every non-decode call
    keep the layers' existing forwards. Call after install_int4 and install_decode_ops; the
    final norm and lm_head are untouched."""
    from ext_build import load_ext
    direct = load_ext("sparse_int4_ext_wave64_direct", 64)
    stream = load_ext("decode_stream_layer")
    layers = model.model.layers
    device = model.model.norm.weight.device
    first = layers[0].self_attn
    if (first.num_heads, first.num_key_value_heads, first.head_dim, first.hidden_size) != (32, 8, 128, 4096):
        raise ValueError("stream layers need Mistral-7B shapes")

    def quantize(W):   # install_int4's int4: group-128 scale max|w| / 7, offset binary
        out, inn = W.shape
        Wg = W.float().reshape(out, inn // 128, 128)
        scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
        q = (Wg / scale).round().clamp(-8, 7).reshape(out, inn)
        u = (q + 8).to(torch.uint8).t().contiguous()
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
        return (stream.stream_pack(direct.pack_weights(packed.to(device)), inn),
                scale.squeeze(2).contiguous().half().to(device))   # scales [N, K / 128]

    def pair_rows(w):   # mistral_qkv: RoPE's two channels in adjacent outputs
        return w.reshape(-1, 2, 64, 4096).transpose(1, 2).reshape(-1, 4096)

    weights = []
    for layer in layers:
        at, mlp = layer.self_attn, layer.mlp
        weights.append(dict(
            qkv=quantize(torch.cat((pair_rows(at.q_proj.weight), pair_rows(at.k_proj.weight), at.v_proj.weight))),
            o=quantize(at.o_proj.weight),
            gu=quantize(torch.stack((mlp.gate_proj.weight, mlp.up_proj.weight), 1).flatten(0, 1)),
            dn=quantize(mlp.down_proj.weight)))
    thresholds = torch.tensor([[threshold(i, kind) for kind in ("qkv", "o", "gateup", "down")]
                               for i in range(len(layers))], dtype=torch.float32)
    state = {"keys": None, "table": None}
    scratch = torch.full((stream.stream_scratch_bytes() // 4,), -1, dtype=torch.int32, device=device)   # NaN sentinels
    epoch = torch.zeros(1, dtype=torch.int32, device=device)
    eps = layers[0].input_layernorm.variance_epsilon

    def table(cache):
        # the table holds the cache pointers; StaticCache.reset() zeroes in place, so one table per cache
        if state["keys"] != cache.key_cache[0].data_ptr():
            w = weights
            state["table"] = stream.pack_stream_layers(
                [x["qkv"][0] for x in w], [x["qkv"][1] for x in w], [x["o"][0] for x in w], [x["o"][1] for x in w],
                [x["gu"][0] for x in w], [x["gu"][1] for x in w], [x["dn"][0] for x in w], [x["dn"][1] for x in w],
                [l.input_layernorm.weight for l in layers], [l.post_attention_layernorm.weight for l in layers],
                list(cache.key_cache), list(cache.value_cache), thresholds)
            state["keys"] = cache.key_cache[0].data_ptr()
        return state["table"]

    rope = {}

    def rotary(capacity):
        if capacity not in rope:
            positions = torch.arange(capacity, device=device).unsqueeze(0)
            cos, sin = first.rotary_emb(model.model.norm.weight, positions)
            rope[capacity] = (cos.contiguous(), sin.contiguous())
        return rope[capacity]

    for index, layer in enumerate(layers):
        original = layer.forward

        def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                    output_attentions=False, use_cache=False, cache_position=None, index=index, original=original,
                    **kwargs):
            if (hidden_states.shape != (1, 1, 4096) or type(past_key_value) is not StaticCache
                    or output_attentions or not hidden_states.is_contiguous()):
                return original(hidden_states, attention_mask, position_ids, past_key_value,
                                output_attentions, use_cache, cache_position, **kwargs)
            output = hidden_states
            if index == 0:   # the whole stack; the later layers hand it on
                capacity = past_key_value.key_cache[0].size(2)
                cos, sin = rotary(capacity)
                output = stream.stream_layers(hidden_states, table(past_key_value), 0, len(layers), capacity, eps,
                                              cos, sin, position_ids.reshape(-1).contiguous(),
                                              cache_position.contiguous(), scratch, epoch)
            return (output, past_key_value) if use_cache else (output,)

        layer.forward = forward


def _gemv_head(model, kind):
    """Decode-only lm_head on decode_head_gemv.cu: a streaming GEMV over fp16 weights, or W8A16
    int8 weights with one scale per row and 128 inputs, with the final RMSNorm fused in."""
    from ext_build import load_ext, quantize_head_int8
    ext = load_ext("decode_head_gemv")
    norm = model.model.norm
    weight = model.lm_head.weight.detach().contiguous()
    eps = norm.variance_epsilon
    if kind == "fp16":
        return lambda x, _norm: ext.head_logits_fp16(x, weight, norm.weight, eps).view(1, 1, -1)
    if kind == "int8":
        q, scales = quantize_head_int8(weight)
        return lambda x, _norm: ext.head_logits_int8(x, q, scales, norm.weight, eps).view(1, 1, -1)
    raise ValueError(f"head must be None, 'fp16' or 'int8', not {kind!r}")


def _fuse_final_norm(model, head):
    """Decode only: the final RMSNorm runs inside the lm_head kernel."""
    norm, lm_head = model.model.norm, model.lm_head
    norm_forward, head_forward = norm.forward, lm_head.forward
    decode = lambda x: x.shape == (1, 1, 4096) and x.is_contiguous() and x.dtype == torch.float16
    norm.forward = lambda x: x if decode(x) else norm_forward(x)
    lm_head.forward = lambda x: head(x, norm) if decode(x) else head_forward(x)


def _skip_decode_mask(mistral):
    """decode_attention reads only positions up to cache_position, so a single-token
    static-cache step does not need the causal mask Transformers builds every step.
    Prefill and every other call still get the real mask."""
    original = mistral._update_causal_mask
    placeholder = {}

    def update(attention_mask, input_tensor, cache_position, past_key_values, *args, **kwargs):
        if (input_tensor.shape[:2] == (1, 1) and type(past_key_values) is StaticCache
                and attention_mask is None):
            key = (input_tensor.device, past_key_values.get_max_length())
            if key not in placeholder:
                placeholder[key] = torch.zeros(1, 1, 1, key[1], device=key[0], dtype=input_tensor.dtype)
            return placeholder[key]
        return original(attention_mask, input_tensor, cache_position, past_key_values, *args, **kwargs)

    mistral._update_causal_mask = update
