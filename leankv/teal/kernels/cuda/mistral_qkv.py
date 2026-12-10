"""Share one int4 projection across Mistral query, key and value heads."""
import torch


def install_qkv(attn, quantize, ext, threshold, fuse_rotary=False):
    q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
    fuse_rotary = (fuse_rotary and hasattr(ext, "qkv_rope")
                   and (attn.num_heads, attn.num_key_value_heads, attn.head_dim) == (32, 8, 128)
                   and q.in_features == 4096)

    def pair_rows(weight):
        # Store the two channels mixed by RoPE in adjacent output nibbles.
        return weight.reshape(-1, 2, 64, 4096).transpose(1, 2).reshape(-1, 4096)

    qw, kw = (pair_rows(q.weight), pair_rows(k.weight)) if fuse_rotary else (q.weight, k.weight)
    weights, scales = quantize(torch.cat((qw, kw, v.weight)))
    if fuse_rotary:
        def rotate(x, cos, sin, positions, slots, keys, values, norm=None):
            # norm: the layer's input RMSNorm, applied inside the projection to un-normalized x
            extra = {"norm": norm.weight, "eps": norm.variance_epsilon} if norm is not None else {}
            return ext.qkv_rope(x, weights, scales, threshold, cos, sin, positions, slots, keys, values, **extra)
        attn._leankv_qkv = rotate
        attn._leankv_qkv_norm = getattr(ext, "fused_rms_norm", False)
        if hasattr(ext, "qkv_attend"):
            tickets = torch.zeros(80 * 32, dtype=torch.int32, device=weights.device)   # the kernel resets them
            partials = torch.empty(32 * 4 * 132, dtype=torch.float32, device=weights.device)

            def rotate_attend(x, cos, sin, positions, slots, keys, values, norm=None):
                # qkv_rope and single-token attention in one launch; returns the attention output
                extra = {"norm": norm.weight, "eps": norm.variance_epsilon} if norm is not None else {}
                return ext.qkv_attend(x, weights, scales, threshold, cos, sin, positions, slots, keys, values,
                                      tickets, partials, **extra)
            attn._leankv_qkv_attend = rotate_attend

    q_original, k_original, v_original = q.forward, k.forward, v.forward
    sizes = (q.out_features, k.out_features, v.out_features)
    keys = values = None

    def query(x):
        nonlocal keys, values
        if x.shape[:2] != (1, 1):
            return q_original(x)
        projected = ext.sparse_int4_gemv(x, weights, scales, threshold)
        queries, keys, values = projected.split(sizes, dim=-1)
        if fuse_rotary:
            # The dynamic-cache path applies RoPE itself in the original channel order.
            queries = queries.reshape(-1, 64, 2).transpose(1, 2).reshape(1, 1, -1)
            keys = keys.reshape(-1, 64, 2).transpose(1, 2).reshape(1, 1, -1)
        return queries

    q.forward = query
    k.forward = lambda x: keys if x.shape[:2] == (1, 1) else k_original(x)
    v.forward = lambda x: values if x.shape[:2] == (1, 1) else v_original(x)
