"""Qwen-Image 2.1 text-to-image and reference editing on Ascend.
Set QWEN_GPU_TE to a distinct NPU for fp16 text/vision encoding; leave it
unset for the legacy fp32 CPU encoder. VAE remains fp32 on CPU.
No authentication: bind loopback or use your own trusted proxy.
"""
import base64
import io
import os
import sys
import threading
import time

import torch
import torch_npu
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rope_patch import patch_real_rope  # noqa: E402
from sdpa_patch import patch_chunked_sdpa  # noqa: E402

NPU = int(os.environ.get("QWEN_GPU", "0"))
_TE_GPU = os.environ.get("QWEN_GPU_TE", "").strip()
PORT = int(os.environ.get("QWEN_PORT", "18700"))
BUCKETS = [int(b) for b in os.environ.get("QWEN_BUCKETS", "32,64,96,128").split(",") if b]
PREWARM = os.environ.get("QWEN_PREWARM", "1") == "1"
EDIT_WARM = os.environ.get("QWEN_EDIT_WARM", "1") == "1"
DEFAULT_STEPS = int(os.environ.get("QWEN_STEPS", "40"))
MODEL = os.environ.get("QWEN_MODEL", "Qwen-Image-2.1")
NTHREADS = int(os.environ.get("QWEN_CPU_THREADS", 48))
CACHE = os.environ.get("QWEN_CACHE", "taylorseer").strip().lower()
CACHE_INTERVAL = int(os.environ.get("QWEN_CACHE_INTERVAL", "5"))
CACHE_SKIP_BEFORE = int(os.environ.get("QWEN_CACHE_SKIP_BEFORE", "3"))
CACHE_ORDER = int(os.environ.get("QWEN_CACHE_ORDER", "1"))

torch.set_num_threads(NTHREADS)
torch.npu.set_device(NPU)
patch_real_rope()
patch_chunked_sdpa()
from diffusers import QwenImage21Pipeline  # noqa: E402

dev = torch.device(f"npu:{NPU}")
cpu = torch.device("cpu")
te_dev = torch.device(f"npu:{int(_TE_GPU)}") if _TE_GPU else cpu

pipe = QwenImage21Pipeline.from_pretrained(
    MODEL, torch_dtype=torch.float16, local_files_only=True
)
if _TE_GPU:
    pipe.text_encoder.to(te_dev, dtype=torch.float16).eval()
else:
    pipe.text_encoder.to("cpu", dtype=torch.float32).eval()
pipe.vae.to("cpu", dtype=torch.float32).eval()
pipe.transformer.to(dev).eval()

if CACHE in ("taylorseer", "taylor"):
    from diffusers import TaylorSeerCacheConfig
    pipe.transformer.enable_cache(TaylorSeerCacheConfig(
        cache_interval=CACHE_INTERVAL,
        disable_cache_before_step=CACHE_SKIP_BEFORE,
        max_order=CACHE_ORDER,
        taylor_factors_dtype=torch.float32,
    ))
    CACHE_DESC = f"taylorseer(interval={CACHE_INTERVAL},skip_before={CACHE_SKIP_BEFORE},order={CACHE_ORDER})"
else:
    CACHE_DESC = "off"

# Device bridges
type(pipe)._execution_device = property(lambda self: dev)

_orig_get_embeds = pipe._get_qwen_prompt_embeds


def _get_embeds(prompt=None, image=None, device=None):
    return _orig_get_embeds(prompt=prompt, image=image, device=te_dev)


pipe._get_qwen_prompt_embeds = _get_embeds

_orig_encode_prompt = pipe.encode_prompt


def _encode_prompt_then_move(prompt, image=None, device=None, num_images_per_prompt=1,
                             prompt_embeds=None, prompt_embeds_mask=None,
                             image_pad_mask=None):
    pe, pm, ipm = _orig_encode_prompt(
        prompt=prompt, image=image, device=te_dev,
        num_images_per_prompt=num_images_per_prompt, prompt_embeds=prompt_embeds,
        prompt_embeds_mask=prompt_embeds_mask, image_pad_mask=image_pad_mask)
    tdt = pipe.transformer.dtype
    return (pe.to(dev, dtype=tdt),
            None if pm is None else pm.to(dev),
            None if ipm is None else ipm.to(dev))


pipe.encode_prompt = _encode_prompt_then_move

_orig_vae_image = pipe._encode_vae_image


def _vae_image_on_cpu(image, generator):
    out = _orig_vae_image(image.to(device="cpu", dtype=torch.float32), generator)
    return out.to(device=image.device, dtype=image.dtype)


pipe._encode_vae_image = _vae_image_on_cpu

_orig_vae_decode = pipe.vae.decode


def _vae_decode_on_cpu(z, *a, **k):
    return _orig_vae_decode(z.to(device="cpu", dtype=torch.float32), *a, **k)


pipe.vae.decode = _vae_decode_on_cpu

mode_str = f"Dual-Card (DiT npu:{NPU}, TE npu:{_TE_GPU})" if _TE_GPU else f"Single-Card (DiT npu:{NPU}, TE CPU)"
print(f"[{mode_str}] VAE fp32 cpu, threads={NTHREADS}, buckets={BUCKETS}, cache={CACHE_DESC}", flush=True)

_gate = threading.Lock()
_ready = False
_warm_error = None


def bucket_for(n_tokens):
    for b in BUCKETS:
        if n_tokens <= b:
            return b
    return None


def encode(prompt, bucket):
    prompts = [pipe.prompt_template_t2i.format(prompt)]
    if bucket is None:
        mi = pipe.processor(
            text=prompts, padding=True, padding_side="left", return_tensors="pt"
        ).to(te_dev)
    else:
        mi = pipe.processor(
            text=prompts, padding="max_length", max_length=bucket,
            padding_side="right", return_tensors="pt",
        ).to(te_dev)
    n = int(mi.attention_mask.sum())
    if bucket is not None and n > bucket:
        raise ValueError(f"prompt needs {n} tokens, bucket is {bucket}")
    tm = getattr(pipe.text_encoder.model, "language_model", pipe.text_encoder.model)
    handle = tm.norm.register_forward_hook(lambda m, a, o: a[0])
    try:
        out = pipe.text_encoder(
            input_ids=mi.input_ids, attention_mask=mi.attention_mask,
            output_hidden_states=True,
        )
    finally:
        handle.remove()
    hidden = out.hidden_states[-1][:, pipe._drop_idx:]
    mask = mi.attention_mask[:, pipe._drop_idx:]
    return hidden, (mask if bucket is not None else None), n


def denoise(emb, mask, width, height, steps, seed):
    torch.npu.set_device(NPU)
    torch.npu.reset_peak_memory_stats(dev)
    with torch.no_grad():
        result = pipe(
            prompt_embeds=emb, prompt_embeds_mask=mask,
            height=height, width=width, num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="latent", use_kv_cache=False,
        )
    diag = {
        "max_alloc_mb": round(torch.npu.max_memory_allocated(dev) / 1024 ** 2, 1),
        "max_reserved_mb": round(torch.npu.max_memory_reserved(dev) / 1024 ** 2, 1),
    }
    peak_mb = diag["max_alloc_mb"] or diag["max_reserved_mb"]
    return result.images.cpu(), peak_mb, diag


def decode(latents, width, height):
    lt = pipe._unpack_latents(latents.float(), height, width, pipe.vae_scale_factor)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).float()
    std = torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).float()
    with torch.no_grad():
        image = pipe.vae.decode(lt * std + mean, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(image.float(), output_type="pil")[0]


def generate(prompt, width, height, steps, seed):
    t_start = time.time()
    with torch.no_grad():
        probe = pipe.processor(
            text=[pipe.prompt_template_t2i.format(prompt)],
            padding=True, padding_side="left", return_tensors="pt",
        )
    n_tokens = int(probe.attention_mask.sum())
    bucket = bucket_for(n_tokens)
    t_probe = time.time()

    with torch.no_grad():
        emb, mask, _ = encode(prompt, bucket)
    t_encode = time.time()
    emb = emb.to(dev, dtype=torch.float16)
    mask = None if mask is None else mask.to(dev)
    t_cast = time.time()

    latents, peak_mb, mem_diag = denoise(emb, mask, width, height, steps, seed)
    t_denoise = time.time()
    pil = decode(latents, width, height)
    t_decode = time.time()

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return {
        "b64": base64.b64encode(buf.getvalue()).decode(),
        "inference_time_s": round(time.time() - t_start, 2),
        "peak_memory_mb": round(peak_mb, 1),
        "mem_diag": mem_diag,
        "tokens": n_tokens,
        "bucket": bucket,
        "phase_s": {
            "probe": round(t_probe - t_start, 2),
            "encode": round(t_encode - t_probe, 2),
            "cast": round(t_cast - t_encode, 2),
            "denoise": round(t_denoise - t_cast, 2),
            "decode": round(t_decode - t_denoise, 2),
        },
    }


def generate_edit(prompt, images, width, height, steps, seed, condition_resolution):
    t_start = time.time()
    torch.npu.set_device(NPU)
    torch.npu.reset_peak_memory_stats(dev)
    if _TE_GPU:
        torch.npu.reset_peak_memory_stats(te_dev)

    with torch.no_grad():
        result = pipe(
            prompt=prompt,
            image=images if len(images) > 1 else images[0],
            height=height, width=width,
            output_resolution=condition_resolution,
            num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
        )
    t_end = time.time()
    pil = result.images[0]

    diag = {
        "max_alloc_mb": round(torch.npu.max_memory_allocated(dev) / 1024 ** 2, 1),
        "max_reserved_mb": round(torch.npu.max_memory_reserved(dev) / 1024 ** 2, 1),
    }
    peak_mb = diag["max_alloc_mb"] or diag["max_reserved_mb"]

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return {
        "b64": base64.b64encode(buf.getvalue()).decode(),
        "inference_time_s": round(t_end - t_start, 2),
        "peak_memory_mb": round(peak_mb, 1),
        "mem_diag": diag,
        "tokens": None,
        "bucket": None,
        "condition_resolution": condition_resolution,
        "phase_s": {"edit": round(t_end - t_start, 2)},
    }


def _decode_image_field(raw):
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("data:"):
            s = s.split(",", 1)[-1]
        try:
            data = base64.b64decode(s, validate=False)
            im = Image.open(io.BytesIO(data))
            return im.convert("RGB")
        except Exception as e:
            raise ValueError(f"image is not decodable base64: {type(e).__name__}: {e}")
    raise ValueError(f"image entries must be base64 strings, got {type(raw).__name__}")


class Req(BaseModel):
    prompt: str
    size: str = "1024x1024"
    num_inference_steps: int = Field(default=DEFAULT_STEPS, ge=1, le=100)
    seed: int | None = None
    n: int = 1
    response_format: str = "b64_json"
    image: str | list[str] | None = None
    output_resolution: int | None = None
    condition_resolution: int | None = None


app = FastAPI()


@app.get("/health")
def health():
    if _warm_error:
        return {"ready": False, "error": _warm_error}
    return {
        "ready": _ready,
        "mode": "dual_card" if _TE_GPU else "single_card",
        "dit_npu": NPU,
        "te_npu": _TE_GPU or "cpu",
        "edit_support": True,
        "max_reference_images": 5,
        "supported_condition_resolutions": [512, 1024],
    }


@app.post("/v1/images/generations")
def images(req: Req):
    if not _ready:
        raise HTTPException(status_code=503, detail="worker still warming up")
    try:
        w, h = (int(v) for v in req.size.lower().split("x"))
    except ValueError:
        raise HTTPException(status_code=400, detail=f"bad size {req.size!r}")
    if req.n != 1:
        raise HTTPException(status_code=400, detail="n must be 1")
    if min(w, h) < 32 or w % 32 or h % 32:
        raise HTTPException(status_code=400, detail="width and height must be positive multiples of 32")

    seed = req.seed if req.seed is not None else int(time.time() * 1000) % (2 ** 31)

    if req.image is not None:
        raws = req.image if isinstance(req.image, list) else [req.image]
        if not raws:
            raise HTTPException(status_code=400, detail="image list is empty")
        if len(raws) > 5:
            raise HTTPException(status_code=400, detail="At most 5 reference images are supported.")

        # Determine condition resolution:
        # User specified takes priority (condition_resolution or output_resolution).
        # Otherwise: default 1024 for 1 image, default 512 for 2+ images.
        cond_res = req.condition_resolution or req.output_resolution
        if cond_res is None:
            cond_res = 1024 if len(raws) == 1 else 512

        if cond_res not in (512, 1024):
            raise HTTPException(status_code=400, detail="condition_resolution must be 512 or 1024")

        if cond_res > 512 and len(raws) > 1:
            raise HTTPException(
                status_code=400,
                detail=f"Condition resolution {cond_res} supports only 1 reference image due to 32GB NPU memory limits. Set condition_resolution=512 to input {len(raws)} reference images."
            )

        try:
            pil_images = [_decode_image_field(r) for r in raws]
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        with _gate:
            try:
                out = generate_edit(req.prompt, pil_images, w, h,
                                    req.num_inference_steps, seed, cond_res)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        return {
            "data": [{"b64_json": out["b64"]}],
            "inference_time_s": out["inference_time_s"],
            "peak_memory_mb": out["peak_memory_mb"],
            "mem_diag": out.get("mem_diag"),
            "phase_s": out.get("phase_s"),
            "mode": "edit",
            "condition_images": len(pil_images),
            "condition_resolution": cond_res,
        }

    with _gate:
        try:
            out = generate(req.prompt, w, h, req.num_inference_steps, seed)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {
        "data": [{"b64_json": out["b64"]}],
        "inference_time_s": out["inference_time_s"],
        "peak_memory_mb": out["peak_memory_mb"],
        "mem_diag": out.get("mem_diag"),
        "phase_s": out.get("phase_s"),
        "text_tokens": out["tokens"],
        "text_bucket": out["bucket"],
        "mode": "t2i",
    }


def warm_bucket(prompt, bucket, width, height):
    with torch.no_grad():
        emb, mask, _ = encode(prompt, bucket)
    emb = emb.to(dev, dtype=torch.float16)
    mask = None if mask is None else mask.to(dev)
    denoise(emb, mask, width, height, 2, 1)


def warm_edit(width, height):
    canvas = Image.new("RGB", (width, height), (128, 128, 128))
    with torch.no_grad():
        pipe(prompt="change the colour", image=canvas,
             height=height, width=width, output_resolution=max(width, height),
             num_inference_steps=2, generator=torch.Generator("cpu").manual_seed(1))


def prewarm():
    global _ready, _warm_error
    prompt = "an apple"
    try:
        for b in BUCKETS:
            t0 = time.time()
            with _gate:
                warm_bucket(prompt, b, 1024, 1024)
            print(f"[warm] bucket {b}: {time.time() - t0:.1f}s", flush=True)
        t0 = time.time()
        with _gate:
            decode(torch.zeros(1, 4096, 64), 1024, 1024)
        print(f"[warm] vae decode: {time.time() - t0:.1f}s", flush=True)
        if EDIT_WARM:
            t0 = time.time()
            with _gate:
                warm_edit(1024, 1024)
            print(f"[warm] edit graph: {time.time() - t0:.1f}s", flush=True)
        _ready = True
        print(f"[warm] {mode_str} ready", flush=True)
    except Exception as e:
        _warm_error = f"{type(e).__name__}: {e}"
        print(f"[warm] FAILED {_warm_error}", flush=True)


if __name__ == "__main__":
    if PREWARM:
        threading.Thread(target=prewarm, daemon=True).start()
    else:
        _ready = True
    uvicorn.run(app, host=os.environ.get("QWEN_BIND", "127.0.0.1"), port=PORT, log_level="warning")
