#!/usr/bin/env python3
"""First end-to-end Qwen-Image-2.1 generation on legacy Ascend 910.

Strategy:
- explicit chunked attention replaces SDPA (SDPA is broken on this CANN);
- complex RoPE replaced with real cos/sin (NPU has no complex dtype);
- text encoder on NPU 2, then offloaded to CPU;
- transformer + VAE on NPU 3.
"""
import json
import os
import time
from pathlib import Path

import torch
import torch_npu
import torch.nn.functional as F

ROOT = Path('/data/image-gen')
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
LOG = ROOT / 'logs' / 'qwen-first-image.log'


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open('a') as f:
        f.write(line + '\n')


def _repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, scale=None, enable_gqa=False, **kwargs):
    if dropout_p not in (0.0, None):
        raise RuntimeError(f'chunked_sdpa does not support dropout_p={dropout_p}')
    if query.dim() != 4:
        raise RuntimeError(f'expected 4-D q, got {tuple(query.shape)}')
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
            if m.dtype == torch.bool:
                while m.dim() < scores.dim():
                    m = m.unsqueeze(0)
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


F.scaled_dot_product_attention = chunked_sdpa
torch.nn.functional.scaled_dot_product_attention = chunked_sdpa
log('SDPA replaced with explicit chunked attention')


def patch_real_rope():
    """Replace Qwen-Image 2.1 complex RoPE with equivalent real rotations."""
    import diffusers.models.transformers.transformer_qwenimage21 as tq

    def rope_forward(self, img_shapes, image_pad_mask, device):
        if not hasattr(self, '_real_cos_sin'):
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
        cos = torch.cat([cx[0][frame_index], cx[1][height_index],
                         cx[2][width_index]], dim=-1)
        sin = torch.cat([sx[0][frame_index], sx[1][height_index],
                         sx[2][width_index]], dim=-1)
        return torch.cat([cos, sin], dim=-1)

    def apply_rotary_real(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
        d = x.shape[-1]
        cos, sin = freqs_cis[..., :d], freqs_cis[..., d:]
        # x is [B, S, H, D] here; place S on dim 1 and broadcast over heads.
        cos = cos.to(x.device).view(1, cos.shape[0], 1, d)
        sin = sin.to(x.device).view(1, sin.shape[0], 1, d)
        x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    tq.QwenImage21Rope.forward = rope_forward
    tq.apply_rotary_emb_qwen = apply_rotary_real
    log('complex RoPE replaced with real cos/sin')


def main():
    torch.npu.set_device(3)
    patch_real_rope()
    model = str(ROOT / 'models' / 'Qwen-Image-2.1')
    prompt = ('A photorealistic portrait of an astronaut standing in a lush jungle, '
              'cold color palette, muted colors, detailed, 8k')
    log(f'loading pipeline from {model}')
    from diffusers import QwenImage21Pipeline
    dtype = torch.float16 if os.environ.get('QWEN_DTYPE', 'fp16') == 'fp16' else torch.bfloat16
    log(f'pipeline dtype {dtype}')
    pipe = QwenImage21Pipeline.from_pretrained(
        model, torch_dtype=dtype, local_files_only=True)
    log('pipeline loaded on CPU')

    tag = os.environ.get('QWEN_TAG', 'qwen_first')
    prompt = os.environ.get('QWEN_PROMPT') or (
        'A photorealistic portrait of an astronaut standing in a lush jungle, '
        'cold color palette, muted colors, detailed, 8k')
    seed = int(os.environ.get('QWEN_SEED', '42'))
    size = int(os.environ.get('QWEN_SIZE', '1024'))
    use_kv_cache = os.environ.get('QWEN_KV_CACHE', '0') == '1'
    log(f'tag={tag} seed={seed} size={size} kv_cache={use_kv_cache}')
    log(f'prompt: {prompt}')

    text_device = torch.device('npu:2')
    gen_device = torch.device('npu:3')
    log('moving text encoder to npu:2')
    pipe.text_encoder.to(text_device)
    pipe.text_encoder.eval()
    log('encoding prompt')
    with torch.no_grad():
        emb, emb_mask, img_mask = pipe.encode_prompt(prompt=prompt, device=text_device)
    emb = emb.cpu()
    emb_mask = None if emb_mask is None else emb_mask.cpu()
    log(f'prompt embeds {tuple(emb.shape)} mask {None if emb_mask is None else tuple(emb_mask.shape)}')
    pipe.text_encoder.to('cpu')
    del pipe.text_encoder
    torch.npu.empty_cache()
    log('text encoder offloaded')

    log('moving transformer and vae to npu:3')
    pipe.transformer.to(gen_device)
    pipe.vae.to(gen_device)
    emb = emb.to(gen_device)
    if emb_mask is not None:
        emb_mask = emb_mask.to(gen_device)

    h = w = size
    steps = int(os.environ.get('QWEN_STEPS', '8'))
    log(f'generating {w}x{h}, {steps} steps')
    started = time.time()
    with torch.no_grad():
        result = pipe(
            prompt_embeds=emb,
            prompt_embeds_mask=emb_mask,
            height=h,
            width=w,
            num_inference_steps=steps,
            generator=torch.Generator('cpu').manual_seed(seed),
            output_type='latent',
            use_kv_cache=use_kv_cache,
        )
    elapsed = time.time() - started
    latents = result.images
    torch.save(latents.cpu(), OUT / f'{tag}_latents.pt')
    log(f'denoise DONE in {elapsed:.1f}s, latents {tuple(latents.shape)} saved')

    def decode_on(device, dtype):
        pipe.vae.to(device, dtype=dtype)
        lt = latents.to(device, dtype=dtype)
        lt = pipe._unpack_latents(lt, h, w, pipe.vae_scale_factor)
        mean = torch.tensor(pipe.vae.config.latents_mean).view(
            1, pipe.vae.config.z_dim, 1, 1, 1).to(device, dtype)
        std = torch.tensor(pipe.vae.config.latents_std).view(
            1, pipe.vae.config.z_dim, 1, 1, 1).to(device, dtype)
        lt = lt * std + mean
        with torch.no_grad():
            image = pipe.vae.decode(lt, return_dict=False)[0][:, :, 0]
        return pipe.image_processor.postprocess(image, output_type='pil')

    log('decoding VAE on CPU (fp32)')
    images = decode_on('cpu', torch.float32)
    path = OUT / f'{tag}.png'
    images[0].save(path)
    peak = torch.npu.max_memory_allocated(gen_device) / 1024**3
    log(f'DONE {path} elapsed_denoise={elapsed:.1f}s peak_npu3={peak:.2f}GiB')
    (ROOT / 'logs' / f'{tag}.json').write_text(json.dumps({
        'image': str(path), 'elapsed_s': elapsed, 'steps': steps,
        'size': [w, h], 'peak_gib_npu3': peak, 'prompt': prompt,
        'seed': seed, 'kv_cache': use_kv_cache,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
