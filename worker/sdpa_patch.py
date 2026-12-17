"""Ascend 910A compatibility patch for scaled_dot_product_attention.

On the tested CANN 9.1 / torch_npu 2.7.1 environment, SDPA can fail with
"can not cast format when output is input" and may materialize very large
attention matrices.  NPU tensors are routed to a chunked implementation;
tensors on other devices (notably CPU VAE work) keep the original PyTorch
SDPA behavior.  This is intentionally limited to evaluation (no dropout).
"""
import torch

_ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


def _repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, scale=None, enable_gqa=False, **kwargs):
    """Chunked SDPA with native-like mask/causal/GQA and output-shape handling."""
    if dropout_p not in (0.0, None):
        raise RuntimeError(f"chunked_sdpa does not support dropout_p={dropout_p}")
    if query.dim() != 4:
        raise RuntimeError(f"expected 4-D q, got {tuple(query.shape)}")

    q_heads, kv_heads = query.shape[1], key.shape[1]
    if q_heads != kv_heads:
        if enable_gqa:
            if kv_heads == 0 or q_heads % kv_heads:
                raise RuntimeError(
                    f"query heads ({q_heads}) must be divisible by key/value heads ({kv_heads}) with enable_gqa=True"
                )
            n_rep = q_heads // kv_heads
            key = _repeat_kv(key, n_rep)
            value = _repeat_kv(value, n_rep)
        elif kv_heads == 1:
            key = _repeat_kv(key, q_heads)
            value = _repeat_kv(value, q_heads)
        else:
            raise RuntimeError(
                "head count mismatch requires enable_gqa=True (or a 1-head key/value broadcast)"
            )

    if scale is None:
        scale = query.shape[-1] ** -0.5
    q_len, s_len = query.shape[2], key.shape[2]
    out_dtype = torch.promote_types(query.dtype, value.dtype)
    out = torch.empty((*query.shape[:-1], value.shape[-1]), dtype=out_dtype, device=query.device)
    key_t = key.transpose(-1, -2).to(torch.float32)

    for start in range(0, q_len, 1024):
        stop = min(start + 1024, q_len)
        # Compute scores in fp32 to avoid fp16 dot-product overflow before scaling.
        scores = torch.matmul(query[:, :, start:stop].to(torch.float32), key_t) * scale
        mask_used = False

        if attn_mask is not None:
            mask_used = True
            m = attn_mask
            while m.dim() < scores.dim():
                m = m.unsqueeze(0)
            if m.shape[-2] == q_len:
                m = m[..., start:stop, :]
            if m.dtype == torch.bool:
                scores = scores.masked_fill(~m, float("-inf"))
            else:
                scores = scores + m.to(scores.dtype)

        if is_causal:
            mask_used = True
            qpos = torch.arange(start, stop, device=query.device)[:, None]
            kpos = torch.arange(s_len, device=query.device)[None, :]
            scores = scores.masked_fill(kpos > qpos, float("-inf"))

        if mask_used:
            # Native SDPA returns zeros for rows whose mask disallows every key.
            # Replace fully masked rows before softmax to avoid NaN, then zero them.
            valid = torch.isfinite(scores).any(dim=-1, keepdim=True)
            scores = torch.where(valid, scores, torch.zeros_like(scores))
            probs = torch.softmax(scores, dim=-1)
            probs = torch.where(valid, probs, torch.zeros_like(probs))
        else:
            probs = torch.softmax(scores, dim=-1)
        probs = probs.to(out_dtype)
        out[:, :, start:stop] = torch.matmul(probs, value.to(out_dtype)).to(out_dtype)

    return out


def _chunked_sdpa_dispatch(query, key, value, attn_mask=None, dropout_p=0.0,
                           is_causal=False, scale=None, enable_gqa=False, **kwargs):
    if query.device.type != "npu":
        return _ORIGINAL_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)
    return chunked_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)


def patch_chunked_sdpa():
    """Install the NPU-only chunked SDPA dispatch if it is not installed yet."""
    if getattr(torch.nn.functional.scaled_dot_product_attention, "_qwen_910a_chunked", False):
        return
    _chunked_sdpa_dispatch._qwen_910a_chunked = True
    torch.nn.functional.scaled_dot_product_attention = _chunked_sdpa_dispatch
