# Clean-room acceptance — 2026-12-16

This records a fresh-environment installation and end-to-end test of the public
worker on an **8-card Ascend 910A host (32 GiB HBM/card)**, using a dual-card
instance, CANN 9.1.0. It is a single-session functional check, not a
multi-user benchmark or an SLA.

## Clean environment

- New virtual environment created **without** system site packages
  (`include-system-site-packages = false`).
- Installed the Ascend vendor PyTorch pair explicitly, then the repository
  requirements:
  ```bash
  python -m pip install torch==2.7.1 torch_npu==2.7.1.post8
  python -m pip install -r requirements.txt
  ```
- Versions: Python 3.11.16, torch 2.7.1, torch_npu 2.7.1.post8,
  diffusers 0.43.0, transformers 5.17.0, numpy 1.26.4, scipy 1.17.1,
  torchvision 0.22.1, attrs 26.1.0, decorator 5.3.1, psutil 7.2.2.
- `python tools/verify_dependencies.py`: verified the three diffusers Qwen21
  pipeline/transformer/VAE files against the pinned SHA256 values.
- `python -m unittest discover -s tests -v`: **14 tests passed** (contract tests
  and the CPU chunked-SDPA comparisons).
- Tested public source: commit `7a37338` (which includes the runtime
  dependency pins from `31de150` and the SDPA patch below).

## Worker configuration

The worker process was launched from the public repository with a dual-card
instance on the 8-card host: `QWEN_GPU=6`, `QWEN_GPU_TE=7` (1 card DiT + 1 card
text/vision encoder; VAE on CPU), `QWEN_PORT=18780`, `QWEN_BIND=127.0.0.1`,
`QWEN_BUCKETS=32,64,96,128`, `QWEN_PREWARM=1`, `QWEN_EDIT_WARM=1`,
`QWEN_CPU_THREADS=48`, `QWEN_CACHE=taylorseer`,
`ACL_OP_COMPILER_CACHE_MODE=enable`.
`QWEN_MODEL` pointed to pre-existing local Qwen-Image 2.1 weights, not downloaded
or distributed by this repository.

Prewarm completed and `/health` returned `ready: true`. Observed prewarm
durations: bucket 32 = 61.4 s, bucket 64 = 48.4 s, bucket 96 = 46.4 s,
bucket 128 = 47.3 s, VAE decode = 70.0 s.

## End-to-end requests

1. **Text-to-image**: prompt `A red ceramic mug on a wooden table, soft
   daylight`, `1024x1024`, 40 steps, seed 42, n=1 → HTTP 200.
   - model-reported inference_time_s: **105.37**, wall time: 105.39 s
   - actual PNG: **1024×1024**, 1,371,284 bytes,
     SHA256 `0a81c5e01fe15af6d31def86eb204a94c204b930946b5711bb8a81076b17b192`
   - phase breakdown: denoise 42.13 s, VAE decode 62.30 s; peak 19,538.3 MB.

2. **Reference-image edit**: synthetic 1024×768 reference image (SHA256
   `95c2d907e847f681f2df4595e21f6c1958e68e9f34f4491be4bd36757f945b02`) plus
   prompt, `768x768`, `condition_resolution=512`, 40 steps, seed 42, n=1 →
   HTTP 200.
   - model-reported inference_time_s: **741.82**, wall time: 742.13 s
   - actual PNG: **768×768**, 468,688 bytes,
     SHA256 `7cab745c9e2c20cf6ff13fc4036e8969445dd47352f85d42be3206fea07a2523`
   - peak 17,838.0 MB. The edit request paid a cold first-step shape compile
     (about 4 min 26 s in the worker log); this is not a stable latency sample.

The full machine-readable result is `docs/verification-2026-12-16.json`.

## Gaps found and fixed by this acceptance run

- A truly isolated environment needs explicit runtime pins for
  attrs/decorator/numpy/psutil/scipy/torchvision; without them `torch.npu.set_device`
  failed during initialization. They are now pinned in `requirements.txt`.
- On CANN 9.1 the stock NPU SDPA call failed at
  `torch.nn.functional.scaled_dot_product_attention` with
  "can not cast format when output is input". `worker/sdpa_patch.py`
  installs the chunked attention workaround before the model is loaded.
  Production had an internal equivalent; it was missing from the public tree.
- The unused `QWEN_CACHE_THRESHOLD` option was removed in commit `214e347`.

## Scope and limitations

Only this dual-card configuration (DiT on one NPU, text/vision encoder on a
second NPU, VAE on CPU) was re-tested. The single-card CPU-encoder fallback was
not re-run here, and no visual-quality review was performed. The run was
conducted while other NPU workers were active on the host, so timings are not
production capacity guarantees.

After the initial acceptance, `worker/sdpa_patch.py` was hardened for edge
semantics (CPU dispatch preserved, all-masked rows, causal+mask combination,
GQA/head mismatch, differing value dimension, fp32 score accumulation) with
additional CPU tests in `tests/test_sdpa_patch.py`.
