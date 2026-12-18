"""Decode-only Mistral-7B on decode_mega.cu: the whole step (32 layers, final norm, lm_head,
argmax) in one persistent launch, W4A8 with the production int4 quantization.

Prefill and every non-decode call keep the model's own forward (fp16), so the KV cache the
kernel reads is the Hugging Face StaticCache.  `install_mega` replaces model.forward for
single-token calls with a StaticCache (logits mode, as Decode.logits and the perplexity loop
call it) and adds model._leankv_mega_greedy(token, pos, cache): one launch that writes the next
token and advances the position on the device (what a CUDA graph replays).

The weights are re-laid once into one stream per SM, in the order that SM consumes them
(schedule() decides the rows of every phase per SM and layer); decode_mega.cu explains the
chunk formats."""
import torch

NLAYER, HID, FF, KVH, HD = 32, 4096, 14336, 8, 128
CH_A, CH_D, CH_H, SLOT = 16896, 14784, 16384, 16896
QKV_CHUNKS, O_CHUNKS, GU_CHUNKS, D_CHUNKS = 96, 512, 3584, 2048
MAX_RING = 12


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


def chunks_a(u, s):
    """8 rows x 4096 per chunk: int4 rows, then scales as [32 groups][8 rows] fp16."""
    c = u.shape[0] // 8
    w = pack_nibbles(u).reshape(c, 16384)
    sc = s.reshape(c, 8, 32).transpose(1, 2).contiguous().view(torch.uint8).reshape(c, 512)
    return torch.cat((w, sc), 1)


def chunks_d(u, s):
    """2 rows x 14336 per chunk: int4 rows, then scales as [2 rows][112 groups] fp16."""
    c = u.shape[0] // 2
    w = pack_nibbles(u).reshape(c, 14336)
    sc = s.contiguous().view(torch.uint8).reshape(c, 448)
    return torch.cat((w, sc), 1)


def qkv_rows(g):
    """KV head g's 768 rows of cat(q, k, v) in chunk order: 4 q heads, k, v; within a head the
    RoPE pairs (d, d + 64) side by side, 4 pairs per chunk."""
    rows = []
    for base in [(4 * g + i) * HD for i in range(4)] + [HID + g * HD, HID + KVH * HD + g * HD]:
        for c in range(16):
            for j in range(4):
                d = 4 * c + j
                rows += [base + d, base + d + 64]
    return rows


def gu_rows():
    """cat(gate, up) rows in chunk order: gate 4c..4c+3, then up 4c..4c+3."""
    idx = torch.arange(FF).view(-1, 4)
    return torch.cat((idx, idx + FF), 1).flatten()


def _balance(cum, members, total, size):
    """Split `total` chunks of `size` bytes over `members` so their cumulative byte counts end
    as equal as possible; returns {member: count}."""
    target = (sum(cum[m] for m in members) + total * size) / len(members)
    want = {m: max(0.0, (target - cum[m]) / size) for m in members}
    n = {m: int(want[m]) for m in members}
    rem = total - sum(n.values())
    order = sorted(members, key=lambda m: (-(want[m] - n[m]), m))
    i = 0
    while rem > 0:
        n[order[i % len(order)]] += 1
        rem -= 1
        i += 1
    order = sorted(members, key=lambda m: (want[m] - n[m], m))
    i = 0
    while rem < 0:
        m = order[i % len(order)]
        if n[m] > 0:
            n[m] -= 1
            rem += 1
        i += 1
    return n


def schedule(nsm, max_group, head_chunks):
    """Groups of S = nsm // 8 SMs (one per KV head, at most max_group), spare SMs outside them.
    Returns (group size, sched_layer [NLAYER][nsm][8], sched_sm [nsm][8] without offsets, bytes
    per SM). Phase shares keep every SM's cumulative bytes level across all layers."""
    S = min(nsm // KVH, max_group)
    if S < 1:
        raise ValueError(f"{nsm} SMs is fewer than one per KV head")
    group = [i // S if i < KVH * S else -1 for i in range(nsm)]
    sched_layer = torch.zeros(NLAYER, nsm, 8, dtype=torch.int32)
    sched_sm = torch.zeros(nsm, 8, dtype=torch.int32)
    cum = [0] * nsm
    everyone = list(range(nsm))
    for l in range(NLAYER):
        for g in range(KVH):
            members = [i for i in everyone if group[i] == g]
            n = _balance(cum, members, QKV_CHUNKS, CH_A)
            start = 0
            for i in members:
                sched_layer[l, i, 0], sched_layer[l, i, 1] = start, n[i]
                start += n[i]
                cum[i] += n[i] * CH_A
        for col, total, size in ((2, O_CHUNKS, CH_A), (4, GU_CHUNKS, CH_A), (6, D_CHUNKS, CH_D)):
            n = _balance(cum, everyone, total, size)
            start = 0
            for i in everyone:
                sched_layer[l, i, col], sched_layer[l, i, col + 1] = start, n[i]
                start += n[i]
                cum[i] += n[i] * size
    n = _balance(cum, everyone, head_chunks, CH_H)
    start = 0
    for i in everyone:
        g = group[i]
        sched_sm[i, 0] = g
        sched_sm[i, 1] = i % S if g >= 0 else 0
        sched_sm[i, 2], sched_sm[i, 3] = start, n[i]
        start += n[i]
        cum[i] += n[i] * CH_H
    return S, sched_layer, sched_sm, cum


def ring_slots(device):
    optin = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    fixed = 16896 + 512 + 256
    return max(2, min(MAX_RING, (optin - fixed) // (SLOT + 16)))


class Mega:
    @torch.no_grad()
    def __init__(self, model, capacity):
        from ext_build import load_ext
        cfg = model.config
        if (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                cfg.num_key_value_heads) != (HID, FF, NLAYER, 32, KVH):
            raise ValueError("decode_mega needs Mistral-7B shapes")
        device = model.model.norm.weight.device
        self.ext = load_ext("decode_mega", defines={"RING": ring_slots(device)})
        ext = self.ext
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        vocab = model.lm_head.weight.shape[0]
        self.capacity, self.eps = capacity, cfg.rms_norm_eps
        S, sched_layer, sched_sm, per_sm = schedule(nsm, ext.mega_max_group(), vocab // 2)
        self.gsize = S
        offsets = [0]
        for b in per_sm:
            offsets.append(offsets[-1] + b)
        # the byte offset as two int32 words (low word reinterpreted as signed)
        lo = torch.tensor([o & 0xFFFFFFFF for o in offsets[:-1]], dtype=torch.int64)
        sched_sm[:, 4] = torch.where(lo >= 2 ** 31, lo - 2 ** 32, lo).to(torch.int32)
        sched_sm[:, 5] = torch.tensor([o >> 32 for o in offsets[:-1]], dtype=torch.int32)
        self.stream = torch.empty(offsets[-1], dtype=torch.uint8, device=device)
        cursor = list(offsets[:-1])

        def put(i, chunk_rows):
            data = chunk_rows.reshape(-1)
            self.stream[cursor[i]:cursor[i] + data.numel()].copy_(data)
            cursor[i] += data.numel()

        layers = model.model.layers
        group_rows = [torch.tensor(qkv_rows(g), device=device) for g in range(KVH)]
        gu_order = gu_rows().to(device)
        for l, layer in enumerate(layers):
            at, mlp = layer.self_attn, layer.mlp
            u, s = quantize(torch.cat((at.q_proj.weight, at.k_proj.weight, at.v_proj.weight)))
            qkv = [chunks_a(u[r], s[r]) for r in group_rows]
            del u, s
            o = chunks_a(*quantize(at.o_proj.weight))
            u, s = quantize(torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight)))
            gu = chunks_a(u[gu_order], s[gu_order])
            del u, s
            dn = chunks_d(*quantize(mlp.down_proj.weight))
            for i in range(nsm):
                row = sched_layer[l, i].tolist()
                g = int(sched_sm[i, 0])
                if g >= 0 and row[1]:
                    put(i, qkv[g][row[0]:row[0] + row[1]])
                if row[3]:
                    put(i, o[row[2]:row[2] + row[3]])
                if row[5]:
                    put(i, gu[row[4]:row[4] + row[5]])
                if row[7]:
                    put(i, dn[row[6]:row[6] + row[7]])
            del qkv, o, gu, dn
        head = model.lm_head.weight.contiguous().view(torch.uint8).view(vocab // 2, CH_H)
        for i in range(nsm):
            start, n = int(sched_sm[i, 2]), int(sched_sm[i, 3])
            if n:
                put(i, head[start:start + n])
        if cursor != offsets[1:]:
            raise RuntimeError("weight stream layout does not match the schedule")

        self.sched_layer = sched_layer.to(device)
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
        self.qbuf, self.attn = torch.zeros(KVH * 4 * HD, **half), torch.zeros(HID, **half)
        self.act = torch.zeros(FF, **half)
        self.part = torch.zeros(ext.mega_part_floats(), dtype=torch.float32, device=device)
        self.logits = torch.zeros(vocab, dtype=torch.float32, device=device)
        self.argval = torch.zeros(nsm, dtype=torch.float32, device=device)
        self.argidx = torch.zeros(nsm, dtype=torch.int32, device=device)
        self.ctr = torch.zeros(ext.mega_counters(), dtype=torch.int32, device=device)
        self.none = torch.empty(0, dtype=torch.long, device=device)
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
        self.ext.mega_step(self.stream, self.sched_layer, self.sched_sm, self.embed, self.norm1, self.norm2,
                           self.normf, self.cos, self.sin, kptr, vptr, self.h0, self.h1, self.qbuf, self.attn,
                           self.act, self.part, self.logits, self.argval, self.argidx, self.ctr, token, pos,
                           token_out, pos_out, self.gsize, self.capacity, self.eps, write_logits)

    def logits_step(self, token, pos, cache):
        """Logits [vocab] (fp32, a buffer the next call overwrites) for `token` at `pos`."""
        self._launch(token.reshape(1), pos.reshape(1), cache, self.none, self.none, True)
        return self.logits

    def greedy(self, token, pos, cache):
        """token <- argmax, pos <- pos + 1, on the device."""
        self._launch(token.view(1), pos.view(1), cache, token.view(1), pos.view(1), False)


def install_mega(model, capacity):
    from transformers import StaticCache
    from transformers.modeling_outputs import CausalLMOutputWithPast
    mega = Mega(model, capacity)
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
