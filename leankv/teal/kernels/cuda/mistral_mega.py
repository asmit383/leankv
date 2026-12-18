"""Decode-only Mistral-7B on decode_mega.cu: the whole step (32 layers, final norm, lm_head,
argmax) in one persistent launch, W4A8 with the production int4 quantization.

Prefill and every non-decode call keep the model's own forward (fp16), so the KV cache the
kernel reads is the Hugging Face StaticCache.  `install_mega` replaces model.forward for
single-token calls with a StaticCache (logits mode, as Decode.logits and the perplexity loop
call it) and adds model._leankv_mega_greedy(token, pos, cache): one launch that writes the next
token and advances the position on the device (what a CUDA graph replays).

The weights are re-laid once into arrays of fixed-size chunks per phase and layer, which the
SMs claim at run time; decode_mega.cu explains the chunk formats."""
import torch

NLAYER, HID, FF, KVH, HD = 32, 4096, 14336, 8, 128
CH_A, CH_D, CH_H, SLOT = 16896, 14784, 16384, 16896
QKV_CHUNKS, O_CHUNKS, GU_CHUNKS, D_CHUNKS = 96, 512, 3584, 2048
MAX_RING = 12
TRACE_STRIDE = 480   # decode_mega.cu MEGA_TRACE words per SM


def quantize(W):
    """install_int4's int4: per 128 inputs scale = max|w| / 7, q = round(w / scale) in [-8, 7],
    stored offset binary (q + 8). Returns (uint8 [n, k] in 0..15, fp16 scales [n, k / 128])."""
    n, k = W.shape
    Wg = W.float().reshape(n, k // 128, 128)
    scale = (Wg.abs().amax(2, keepdim=True) / 7).clamp_min(1e-8)
    q = (Wg / scale).round().clamp(-8, 7).reshape(n, k)
    return (q + 8).to(torch.uint8), scale.squeeze(2).half()


def pack_nibbles(u):
    """[n, k] 4-bit values -> [n, k / 2] bytes; word i covers K [8 i, 8 i + 8): byte b holds
    K 8i+b in its low nibble and K 8i+4+b in its high nibble (the production order)."""
    n, k = u.shape
    v = u.view(n, k // 8, 2, 4)
    return (v[:, :, 0] | (v[:, :, 1] << 4)).reshape(n, k // 2)


# a 4096-wide row's 32 scales in the order lane l / 4, then unit i (group l / 4 + 8 i), so a lane's
# four scales are adjacent: slot j holds group (j % 4) * 8 + j // 4
SCALE_ORDER = torch.tensor([(j % 4) * 8 + j // 4 for j in range(32)])


def chunks_a(u, s):
    """8 rows x 4096 per chunk: int4 rows, then each row's scales in SCALE_ORDER (fp16)."""
    c = u.shape[0] // 8
    w = pack_nibbles(u).reshape(c, 16384)
    sc = s[:, SCALE_ORDER.to(s.device)].contiguous().view(torch.uint8).reshape(c, 512)
    return torch.cat((w, sc), 1)


def chunks_d(u, s):
    """2 rows x 14336 per chunk: int4 rows, then scales as [2 rows][112 groups] fp16."""
    c = u.shape[0] // 2
    w = pack_nibbles(u).reshape(c, 14336)
    sc = s.contiguous().view(torch.uint8).reshape(c, 448)
    return torch.cat((w, sc), 1)


def qkv_rows(g):
    """KV head g's 768 rows of cat(q, k, v) in chunk order: q heads 4g..4g+3, k, v."""
    rows = []
    for base in [(4 * g + i) * HD for i in range(4)] + [HID + g * HD, HID + KVH * HD + g * HD]:
        rows += range(base, base + HD)
    return rows


def gu_rows():
    """cat(gate, up) rows in chunk order: gate c, up c for c = 4 i .. 4 i + 3 (warps 2j, 2j+1)."""
    idx = torch.arange(FF)
    return torch.stack((idx, idx + FF), 1).flatten()


def groups(nsm, max_group):
    """Groups of S = nsm // 8 SMs (one per KV head, at most max_group); spare SMs outside them.
    Returns (S, sched_sm [nsm][8]: group or -1, index in group)."""
    S = min(nsm // KVH, max_group)
    if S < 1:
        raise ValueError(f"{nsm} SMs is fewer than one per KV head")
    sched_sm = torch.zeros(nsm, 8, dtype=torch.int32)
    for i in range(nsm):
        g = i // S if i < KVH * S else -1
        sched_sm[i, 0] = g
        sched_sm[i, 1] = i % S if g >= 0 else 0
    return S, sched_sm


def ring_slots(device):
    optin = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    fixed = 24576 + 512
    return max(2, min(MAX_RING, (optin - fixed) // (SLOT + 16)))


class Mega:
    @torch.no_grad()
    def __init__(self, model, capacity, trace=False, nowait=False, cwarps=8, ring=None):
        from ext_build import load_ext
        cfg = model.config
        if (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                cfg.num_key_value_heads) != (HID, FF, NLAYER, 32, KVH):
            raise ValueError("decode_mega needs Mistral-7B shapes")
        device = model.model.norm.weight.device
        # cwarps consumer warps: each holds one ring slot while it computes, so fewer warps leave
        # more of the ring for copies in flight
        defines = {"RING": ring or ring_slots(device), "MEGA_CWARPS": cwarps}
        if trace:   # globaltimer per phase and the producer's slot waits (decode_mega.cu, MEGA_TRACE)
            defines["MEGA_TRACE"] = 1
        if nowait:   # diagnostic: no hand-off waits, wrong results, stream + arithmetic time only
            defines["MEGA_NOWAIT"] = 1
        self.ext = load_ext("decode_mega", defines=defines)
        ext = self.ext
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        vocab = model.lm_head.weight.shape[0]
        self.capacity, self.eps = capacity, cfg.rms_norm_eps
        self.gsize, sched_sm = groups(nsm, ext.mega_max_group())
        w_qkv, w_o, w_gu, w_d, w_h, total = ext.mega_layout(vocab)
        self.stream = torch.empty(total, dtype=torch.uint8, device=device)
        # the chunk arrays: [layer][group][96] QKV, [layer][512] o, [layer][3584] gate/up, [layer][2048] down
        qkv_all = self.stream[w_qkv:w_o].view(NLAYER, KVH, QKV_CHUNKS, CH_A)
        o_all = self.stream[w_o:w_gu].view(NLAYER, O_CHUNKS, CH_A)
        gu_all = self.stream[w_gu:w_d].view(NLAYER, GU_CHUNKS, CH_A)
        d_all = self.stream[w_d:w_h].view(NLAYER, D_CHUNKS, CH_D)
        layers = model.model.layers
        group_rows = [torch.tensor(qkv_rows(g), device=device) for g in range(KVH)]
        gu_order = gu_rows().to(device)
        for l, layer in enumerate(layers):
            at, mlp = layer.self_attn, layer.mlp
            u, s = quantize(torch.cat((at.q_proj.weight, at.k_proj.weight, at.v_proj.weight)))
            for g, rows in enumerate(group_rows):
                qkv_all[l, g] = chunks_a(u[rows], s[rows])
            o_all[l] = chunks_a(*quantize(at.o_proj.weight))
            u, s = quantize(torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight)))
            gu_all[l] = chunks_a(u[gu_order], s[gu_order])
            d_all[l] = chunks_d(*quantize(mlp.down_proj.weight))
            del u, s
        self.stream[w_h:total].view(vocab // 2, CH_H).copy_(
            model.lm_head.weight.contiguous().view(torch.uint8).view(vocab // 2, CH_H))

        self.sched_sm = sched_sm.to(device)
        self.embed = model.model.embed_tokens.weight
        self.norm1 = torch.stack([l.input_layernorm.weight for l in layers]).contiguous()
        self.norm2 = torch.stack([l.post_attention_layernorm.weight for l in layers]).contiguous()
        self.normf = model.model.norm.weight
        positions = torch.arange(capacity, device=device).unsqueeze(0)
        cos, sin = layers[0].self_attn.rotary_emb(self.normf, positions)
        self.cos, self.sin = cos.reshape(capacity, HD).contiguous(), sin.reshape(capacity, HD).contiguous()
        half = dict(dtype=torch.float16, device=device)
        self.h0, self.h1 = torch.zeros(HID, **half), torch.zeros(HID, **half)
        self.qkv, self.attn = torch.zeros(KVH * 6 * HD, **half), torch.zeros(HID, **half)
        self.act = torch.zeros(FF, **half)
        self.part = torch.zeros(ext.mega_part_floats(), dtype=torch.float32, device=device)
        self.logits = torch.zeros(vocab, dtype=torch.float32, device=device)
        self.argval = torch.zeros(nsm, dtype=torch.float32, device=device)
        self.argidx = torch.zeros(nsm, dtype=torch.int32, device=device)
        self.ctr = torch.zeros(ext.mega_counters(), dtype=torch.int32, device=device)
        self.none = torch.empty(0, dtype=torch.long, device=device)
        self.trace = torch.zeros(nsm * TRACE_STRIDE, dtype=torch.long, device=device) if trace else self.none
        self.tables = {}

    def kv_table(self, cache):
        key = cache.key_cache[0].data_ptr()
        if key not in self.tables:
            for t in list(cache.key_cache) + list(cache.value_cache):
                if t.shape != (1, KVH, self.capacity, HD) or t.dtype != torch.float16 or not t.is_contiguous():
                    raise ValueError(f"unexpected KV cache tensor {tuple(t.shape)} {t.dtype}")
            device = self.h0.device
            self.tables[key] = (torch.tensor([t.data_ptr() for t in cache.key_cache], dtype=torch.long, device=device),
                                torch.tensor([t.data_ptr() for t in cache.value_cache], dtype=torch.long, device=device))
        return self.tables[key]

    def _launch(self, token, pos, cache, token_out, pos_out, write_logits):
        kptr, vptr = self.kv_table(cache)
        self.ext.mega_step(self.stream, self.sched_sm, self.embed, self.norm1, self.norm2,
                           self.normf, self.cos, self.sin, kptr, vptr, self.h0, self.h1, self.qkv, self.attn,
                           self.act, self.part, self.logits, self.argval, self.argidx, self.ctr, token, pos,
                           token_out, pos_out, self.trace, self.gsize, self.capacity, self.eps, write_logits)

    def logits_step(self, token, pos, cache):
        """Logits [vocab] (fp32, a buffer the next call overwrites) for `token` at `pos`."""
        self._launch(token.reshape(1), pos.reshape(1), cache, self.none, self.none, True)
        return self.logits

    def greedy(self, token, pos, cache):
        """token <- argmax, pos <- pos + 1, on the device."""
        self._launch(token.view(1), pos.view(1), cache, token.view(1), pos.view(1), False)


def install_mega(model, capacity, trace=False, nowait=False, cwarps=8, ring=None):
    from transformers import StaticCache
    from transformers.modeling_outputs import CausalLMOutputWithPast
    mega = Mega(model, capacity, trace, nowait, cwarps, ring)
    original = model.forward

    def forward(input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None,
                cache_position=None, **kwargs):
        if (input_ids is not None and tuple(input_ids.shape) == (1, 1) and type(past_key_values) is StaticCache
                and cache_position is not None and cache_position.numel() == 1 and labels is None
                and not output_attentions and not output_hidden_states):
            logits = mega.logits_step(input_ids, cache_position, past_key_values)
            return CausalLMOutputWithPast(logits=logits.view(1, 1, -1), past_key_values=past_key_values)
        return original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                        use_cache=use_cache, output_attentions=output_attentions,
                        output_hidden_states=output_hidden_states, return_dict=return_dict,
                        cache_position=cache_position, **kwargs)

    model.forward = forward
    model._leankv_mega_greedy = mega.greedy
    model._leankv_mega = mega
    return mega
