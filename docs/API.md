# Worker API

一个 worker 可用单卡（TE CPU）或双卡（独立TE NPU），串行处理请求。默认监听 `127.0.0.1`（`QWEN_BIND` 可改），
**没有鉴权**，不要直接暴露到公网；前面套 nginx 或自己的网关。

## GET /health

```json
{"ready": true}
```

`ready` 只有在所有文本桶（`QWEN_BUCKETS`）都完成算子图编译后才是 true。
启动后第一次可能要等几分钟；期间请求会失败或排队，脚本里应先轮询这里。

## POST /v1/images/generations

```bash
curl -s -X POST http://127.0.0.1:18700/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"雨后街道，霓虹灯倒影，写实摄影",
       "size":"1024x1024",
       "num_inference_steps":40,
       "seed":1234,
       "n":1}'
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `prompt` | string | 必填 |
| `size` | string | `"{宽}x{高}"`，宽高**必须是正的 32 的倍数**，否则 400；未传时默认 1024x1024 |
| `num_inference_steps` | int | 未传时用 `QWEN_STEPS`（默认 40） |
| `seed` | int | 可选；不传则每次随机 |
| `n` | int | 只支持 1（每个 worker 串行，批量靠多进程） |

响应：

```json
{
  "data": [{"b64_json": "iVBORw0KGgo..."}],
  "inference_time_s": 179.0,
  "peak_memory_mb": 15400.0,
  "phase_s": {"encode": 6.1, "denoise": 90.4, "decode": 72.3},
  "text_tokens": 18,
  "text_bucket": 32
}
```

- `b64_json` 是 PNG 的 base64，不是 URL；没有任务队列，请求返回即完成。
- `peak_memory_mb` 来自 NPU 侧采样，个别尺寸会是 0.0，用 `npu-smi` 复核。

## 参考图编辑

同一个生成端点增加 `image`（base64字符串或1–5项数组）和可选 `condition_resolution`。单参考默认1024，多参考默认512；仅512/1024合法，多参考1024返回400。`output_resolution`是兼容旧调用方的条件尺寸别名，不是输出size。输出仍由size指定。

响应增加mode=edit、condition_images、condition_resolution；phase_s.edit仅整段耗时，没有TE/VAE细分。参考图会转RGB且按面积预算缩放，不能保证原始高分辨率细节。裸worker没有网站层的完整上传保护，不可信输入需调用方限制字节/像素/动画并做EXIF转正。

## 错误

统一 `{"detail": "..."}`，HTTP 4xx/5xx：

| 状态 | 场景 |
|---|---|
| 400 | 参数非法（size 格式、steps ≤ 0） |
| 503 | 模型未就绪（桶还在编译） |
| 500 | 生成失败，`detail` 带原始异常 |

## 尺寸建议

| 尺寸 | 备注 |
|---|---|
| 1024×1024 | 默认，最稳 |
| 1344×768 | 16:9 |
| 768×1344 | 9:16 |
| 1536×1536 | 接近 32 GB HBM 上限，单请求约 1000 秒，不建议 |
| 2048×2048 | 极易 OOM，不要在生产开 |

比例由调用方自己算成 `宽x高`；worker 不认"16:9"这种比例字符串。
