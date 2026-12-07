"""Qwen-Image 2.1 RoPE patch for Ascend NPU.

diffusers implements Qwen-Image 2.1's rotary embedding with torch.complex64
tensors. Ascend has no complex dtype, so the stock forward dies at the first
RoPE call. This module replaces two things in
`diffusers.models.transformers.transformer_qwenimage21`:

  * `QwenImage21Rope.forward`        -> builds cos/sin floats instead of complex
  * `apply_rotary_emb_qwen`          -> rotates with real arithmetic

The result is mathematically equivalent: cos(theta) and sin(theta) of the
complex factor are flattened into a real rotation, which is exactly what the
complex multiply does, only without the complex dtype.

Import and call `patch_real_rope()` once, before building the pipeline.
Only the diffusers version that ships `transformer_qwenimage21` is supported.
"""
import torch

PATCHED = False


def patch_real_rope():
    """Replace the complex RoPE with an equivalent real cos/sin rotation."""
    global PATCHED
    if PATCHED:
        return
    import diffusers.models.transformers.transformer_qwenimage21 as tq

    def rope_forward(self, img_shapes, image_pad_mask, device):
        if not hasattr(self, "_real_cos_sin"):
            cos_list, sin_list = [], []
            for f in self.freqs:
                cos_list.append(f.real.repeat_interleave(2, dim=-1))
                sin_list.append(f.imag.repeat_interleave(2, dim=-1))
            self._real_cos_sin = (cos_list, sin_list)
        frame_index, height_index, width_index = [], [], []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_image_token = image_pad_mask.tolist()
        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len
            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)
            image_height_index.extend(
                [h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            image_width_index.extend(
                [w for _ in range(height) for w in range(-(width - width // 2), width // 2)])
        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))
        frame_index = torch.tensor(frame_index, dtype=torch.long, device=device)
        height_index = frame_index.clone()
        width_index = frame_index.clone()
        height_index[image_pad_mask] = torch.tensor(image_height_index, dtype=torch.long, device=device)
        width_index[image_pad_mask] = torch.tensor(image_width_index, dtype=torch.long, device=device)
        freqs = self._real_cos_sin
        cx = [t.to(device) for t in freqs[0]]
        sx = [t.to(device) for t in freqs[1]]
        cos = torch.cat([cx[0][frame_index], cx[1][height_index], cx[2][width_index]], dim=-1)
        sin = torch.cat([sx[0][frame_index], sx[1][height_index], sx[2][width_index]], dim=-1)
        return torch.cat([cos, sin], dim=-1)

    def apply_rotary_real(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
        d = x.shape[-1]
        cos, sin = freqs_cis[..., :d], freqs_cis[..., d:]
        cos = cos.to(x.device).view(1, cos.shape[0], 1, d)
        sin = sin.to(x.device).view(1, sin.shape[0], 1, d)
        x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    tq.QwenImage21Rope.forward = rope_forward
    tq.apply_rotary_emb_qwen = apply_rotary_real
    PATCHED = True
