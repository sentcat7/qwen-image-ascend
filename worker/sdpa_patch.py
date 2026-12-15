"""Ascend 910A compatibility patch for scaled_dot_product_attention.

On the tested CANN 9.1 / torch_npu 2.7.1 environment, SDPA can fail with
"can not cast format when output is input" and may materialize very large
attention matrices.  Replace the Python SDPA entry point with a chunked
real-arithmetic implementation.  This is intentionally limited to evaluation
(no dropout) and matches the attention semantics used by the Qwen3-VL text
encoder.
"""
import torch


def patch_chunked_sdpa():
    """Install the chunked SDPA implementation if it is not installed yet."""
    if getattr(torch.nn.functional.scaled_dot_product_attention, "_qwen_910a_chunked", False):
        return

    def _repeat_kv(x, n_rep):
        if n_rep == 1:
            return x
        b, h, s, d = x.shape
        return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)

    def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                     is_causal=False, scale=None, enable_gqa=False, **kwargs):
        if dropout_p not in (0.0, None):
            raise RuntimeError(f"chunked_sdpa does not support dropout_p={dropout_p}")
        if query.dim() != 4:
            raise RuntimeError(f"expected 4-D q, got {tuple(query.shape)}")
        if query.shape[1] != key.shape[1]:
            key = _repeat_kv(key, query.shape[1] // key.shape[1])
            value = _repeat_kv(value, query.shape[1] // value.shape[1])
        if scale is None:
            scale = query.shape[-1] ** -0.5
        q_len, s_len = query.shape[2], key.shape[2]
        out = torch.empty_like(query)
        finfo_min = torch.finfo(query.dtype).min
        for start in range(0, q_len, 1024):
            stop = min(start + 1024, q_len)
            scores = torch.matmul(query[:, :, start:stop], key.transpose(-1, -2)) * scale
            if attn_mask is not None:
                m = attn_mask
                while m.dim() < scores.dim():
                    m = m.unsqueeze(0)
                if m.shape[-2] == q_len:
                    m = m[..., start:stop, :]
                if m.dtype == torch.bool:
                    scores = scores.masked_fill(~m, finfo_min)
                else:
                    scores = scores + m
            elif is_causal:
                qpos = torch.arange(start, stop, device=query.device)[:, None]
                kpos = torch.arange(s_len, device=query.device)[None, :]
                scores = scores.masked_fill(kpos > qpos, finfo_min)
            probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
            out[:, :, start:stop] = torch.matmul(probs, value)
        return out

    chunked_sdpa._qwen_910a_chunked = True
    torch.nn.functional.scaled_dot_product_attention = chunked_sdpa
