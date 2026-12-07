"""Qwen-Image Diffusers worker: one NPU per process, one HTTP port per process.

HTTP contract:
  GET  /health                     -> {"ready": bool, "error": str|None}
  POST /v1/images/generations      -> {"data": [{"b64_json": ...}],
                                       "inference_time_s": float,
                                       "peak_memory_mb": float,
                                       "phase_s": {...}, "text_tokens": int,
                                       "text_bucket": int}

Placement (measured on 8 x Ascend 910A, 32 GB per card):

* Text encoder fp32 on the host CPU. The encoder is 13 GB in fp16, so putting it
  on the card next to a 20 GB DiT does not fit; keeping it in host RAM also
  removes a ~13 s move in each direction per request.
* DiT fp16 on the NPU, alone. Peak ~15.4 GB.
* VAE fp32 on the host CPU. An NPU decode is not an option here:
  aclnnUpsampleNearestExact2d has no binary on this CANN (error 561000), so the
  decode must stay on the CPU. It is the largest fixed cost in a request, so the
  thread count is pinned to every core.

Text length bucketing: every distinct text length costs a one-time op-graph
compilation on this NPU. Prompts are right-padded to a small set of fixed
lengths so the number of shapes is bounded, and /health reports ready only after
every bucket has been compiled. Right padding, not left, keeps the causal text
attention and the RoPE positions of the real tokens identical to the unpadded
case; only the target block's frame position moves.

Config via environment:
  QWEN_GPU            NPU index (default 0)
  QWEN_PORT           listen port (default 18607)
  QWEN_BIND           listen address (default 0.0.0.0; set 127.0.0.1 behind a proxy)
  QWEN_BUCKETS        comma separated text lengths (default 32,64,96,128)
  QWEN_PREWARM        1 to compile every bucket at startup (default 1)
  QWEN_STEPS          default inference steps (default 40)
  QWEN_CPU_THREADS    VAE/encode threads (default: all cores)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rope_patch import patch_real_rope  # noqa: E402

NPU = int(os.environ.get("QWEN_GPU", "0"))
PORT = int(os.environ.get("QWEN_PORT", "18607"))
BIND = os.environ.get("QWEN_BIND", "0.0.0.0")
BUCKETS = [int(b) for b in os.environ.get("QWEN_BUCKETS", "32,64,96,128").split(",") if b]
PREWARM = os.environ.get("QWEN_PREWARM", "1") == "1"
DEFAULT_STEPS = int(os.environ.get("QWEN_STEPS", "40"))
MODEL = os.environ.get("QWEN_MODEL", "Qwen-Image-2.1")
NTHREADS = int(os.environ.get("QWEN_CPU_THREADS", os.cpu_count() or 32))
CACHE = os.environ.get("QWEN_CACHE", "off").strip().lower()
CACHE_THRESHOLD = float(os.environ.get("QWEN_CACHE_THRESHOLD", "0.05"))
CACHE_INTERVAL = int(os.environ.get("QWEN_CACHE_INTERVAL", "5"))
CACHE_SKIP_BEFORE = int(os.environ.get("QWEN_CACHE_SKIP_BEFORE", "3"))
CACHE_ORDER = int(os.environ.get("QWEN_CACHE_ORDER", "1"))

torch.set_num_threads(NTHREADS)
torch.npu.set_device(NPU)
patch_real_rope()
from diffusers import QwenImage21Pipeline  # noqa: E402

dev = torch.device(f"npu:{NPU}")
cpu = torch.device("cpu")

pipe = QwenImage21Pipeline.from_pretrained(
    MODEL, torch_dtype=torch.float16, local_files_only=True
)
pipe.text_encoder.to("cpu", dtype=torch.float32).eval()
pipe.vae.to("cpu", dtype=torch.float32).eval()
pipe.transformer.to(dev).eval()
if CACHE in ("taylorseer", "taylor"):
    from diffusers import TaylorSeerCacheConfig
    # First Block Cache was the intended scheme, but diffusers 0.43 never
    # registered QwenImage21TransformerBlock in TransformerBlockRegistry, and the
    # 2.1 block is not the double-stream block v1 was (it takes `modulation` and
    # has no encoder_hidden_states). Hand-supplying a registration would be
    # guessing which element of the return tuple is the residual - a guess that
    # yields plausible images while quietly corrupting the denoising. TaylorSeer
    # needs no block registry, so it is the supported DiT cache here.
    pipe.transformer.enable_cache(TaylorSeerCacheConfig(
        cache_interval=CACHE_INTERVAL,
        disable_cache_before_step=CACHE_SKIP_BEFORE,
        max_order=CACHE_ORDER,
        # the default for the Taylor factors is bf16, which this 910A cannot do
        taylor_factors_dtype=torch.float32,
    ))
elif CACHE in ("first_block", "firstblock", "fbc"):
    raise SystemExit(
        "QWEN_CACHE=first_block is unavailable on this model: diffusers 0.43 "
        "does not register QwenImage21TransformerBlock in TransformerBlockRegistry")
elif CACHE not in ("off", "none", ""):
    raise SystemExit(f"unknown QWEN_CACHE={CACHE!r}")
if CACHE in ("taylorseer", "taylor"):
    CACHE_DESC = (f"taylorseer(interval={CACHE_INTERVAL},"
                  f"skip_before={CACHE_SKIP_BEFORE},order={CACHE_ORDER})")
else:
    CACHE_DESC = "off"
print(f"placement: TE fp32 cpu, DiT fp16 npu:{NPU}, VAE fp32 cpu, "
      f"threads={NTHREADS}, buckets={BUCKETS}, cache={CACHE_DESC}", flush=True)

# one request at a time per card: the gateway already treats a worker as a
# single slot, and a second stream would only thrash HBM
_gate = threading.Lock()
_ready = False
_warm_error = None


def bucket_for(n_tokens):
    for b in BUCKETS:
        if n_tokens <= b:
            return b
    return None  # longer than every bucket: run unpadded and pay one compile


def encode(prompt, bucket):
    """Encode with right padding to `bucket`; unpadded when bucket is None."""
    prompts = [pipe.prompt_template_t2i.format(prompt)]
    if bucket is None:
        mi = pipe.processor(
            text=prompts, padding=True, padding_side="left", return_tensors="pt"
        ).to(cpu)
    else:
        mi = pipe.processor(
            text=prompts, padding="max_length", max_length=bucket,
            padding_side="right", return_tensors="pt",
        ).to(cpu)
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
    # with no padding the mask carries no information, and a mask that says
    # nothing is rejected by some attention backends, so drop it
    return hidden, (mask if bucket is not None else None), n


def denoise(emb, mask, width, height, steps, seed):
    # Set the device in THIS thread, and pass it explicitly below. uvicorn
    # serves requests from a worker thread, and torch_npu resolves the current
    # device per thread: the module-level set_device() does not carry over. That
    # is why every memory counter read 0.0 inside a request while the identical
    # calls returned real numbers from a standalone main thread.
    torch.npu.set_device(NPU)
    torch.npu.reset_peak_memory_stats(dev)
    with torch.no_grad():
        result = pipe(
            prompt_embeds=emb, prompt_embeds_mask=mask,
            height=height, width=width, num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="latent", use_kv_cache=False,
        )
    # Read the counters before moving the latents off the card. On this CANN
    # max_allocated reports 0.0 once the reserved pool is warm, so the whole set
    # is captured rather than trusting one number: the reserved high-water mark
    # is what tracks a request that actually needs new blocks.
    diag = {
        "max_alloc_mb": round(torch.npu.max_memory_allocated(dev) / 1024 ** 2, 1),
        "max_reserved_mb": round(torch.npu.max_memory_reserved(dev) / 1024 ** 2, 1),
        "alloc_mb": round(torch.npu.memory_allocated(dev) / 1024 ** 2, 1),
        "reserved_mb": round(torch.npu.memory_reserved(dev) / 1024 ** 2, 1),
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
    # the transformer is fp16; fp32 text embeddings must be cast or they mismatch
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
        # Per-stage timings. The total alone cannot say why eight concurrent
        # requests take 247 s when one takes 139 s: the answer is which stage
        # inflates, and that is invisible without splitting it.
        "phase_s": {
            "probe": round(t_probe - t_start, 2),
            "encode": round(t_encode - t_probe, 2),
            "cast": round(t_cast - t_encode, 2),
            "denoise": round(t_denoise - t_cast, 2),
            "decode": round(t_decode - t_denoise, 2),
        },
    }


class Req(BaseModel):
    prompt: str
    size: str = "1024x1024"
    num_inference_steps: int = Field(default=DEFAULT_STEPS, ge=1, le=100)
    seed: int | None = None
    n: int = 1
    response_format: str = "b64_json"


app = FastAPI()


@app.get("/health")
def health():
    if _warm_error:
        return {"ready": False, "error": _warm_error}
    return {"ready": _ready}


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
    if w % 16 or h % 16:
        raise HTTPException(status_code=400, detail="width and height must be multiples of 16")

    seed = req.seed if req.seed is not None else int(time.time() * 1000) % (2 ** 31)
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
        # assembled field by field, so anything not listed here is dropped: the
        # stage timings vanish silently if this line is missing
        "phase_s": out.get("phase_s"),
        "text_tokens": out["tokens"],
        "text_bucket": out["bucket"],
    }


def warm_bucket(prompt, bucket, width, height):
    """Compile the text encoder and DiT graphs for one text length."""
    with torch.no_grad():
        emb, mask, _ = encode(prompt, bucket)
    emb = emb.to(dev, dtype=torch.float16)
    mask = None if mask is None else mask.to(dev)
    # two steps are enough to build the graph; the decode graph does not depend
    # on the text length
    denoise(emb, mask, width, height, 2, 1)


def prewarm():
    """Compile every bucket so no request ever pays the first-use cost."""
    global _ready, _warm_error
    # must fit the smallest bucket: prewarm pads up to each bucket anyway, so a
    # short prompt exercises every shape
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
        _ready = True
        print("[warm] ready", flush=True)
    except Exception as e:  # noqa: BLE001
        _warm_error = f"{type(e).__name__}: {e}"
        print(f"[warm] FAILED {_warm_error}", flush=True)


if __name__ == "__main__":
    if PREWARM:
        threading.Thread(target=prewarm, daemon=True).start()
    else:
        _ready = True
    uvicorn.run(app, host=BIND, port=PORT, log_level="warning")

