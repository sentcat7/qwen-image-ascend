# Qwen-Image 2.1 on Ascend 910A

已部署到在线测试站：[infra.starblooming.cn](https://infra.starblooming.cn/)，**试用至 2026 年 12 月 31 日**。访问需登录；测试服务的可用能力与限制以网站说明为准，在线部署配置可能与本仓库不同。

## 写在前面

之前主要做 NVIDIA 上的推理优化，最近也开始折腾国产卡。机缘巧合接触到一批 910A 老轱辘棒子机器，能用就尽量用起来，总比闲着吃灰强。陆续部署了 Qwen-Image 和 MiniMax-H3，踩过的坑也顺手记下来，给有需要的朋友参考。

不限 910A，有其他国产卡，或者有适配、部署方面的需求，也欢迎来聊。

- 微信：`ff593391`（备注 GitHub 或国产卡交流）
- 邮箱：[sentcat@163.com](mailto:sentcat@163.com)
- 使用问题和 Bug 可以直接提 Issue，记得附上环境信息和脱敏日志，不要上传密码、密钥或客户素材。

---

本仓库整理 Qwen-Image 2.1 在昇腾 910A 上的文生图适配与运行方法，基于 diffusers 的 `QwenImage21Pipeline`，重点记录精度选择、算子兼容、显存占用和编译缓存等问题。

以下是这条适配路径的主要处理：

- **文本编码器放 CPU（fp32）**。fp16 权重 13 GB，和 20 GB 的 DiT 挤不进 32 GB HBM；
  放主机内存还省掉每次请求 13 GB 的来回搬运。
- **VAE 解码放 CPU（fp32）**。CANN 9.1 上 `aclnnUpsampleNearestExact2d` 没有二进制
  （错误码 561000），NPU 解码不可用。解码是固定成本里最大的一块，线程数拉满。
- **DiT 放 NPU（fp16）**。910A 的 `is_bf16_supported()` 是 False，fp16 是唯一正确选择。
- **文本长度分桶（32/64/96/128）**。每种新文本长度都要重新编译一次算子图，
  不分桶就会出现"同一个请求，第一次 220 秒、后面 34 秒"的假象。
- **RoPE 用实数 cos/sin 重写**。diffusers 用 complex64 实现 Qwen-Image 2.1 的
  旋转位置编码，昇腾没有 complex dtype，原始实现第一步就挂。见 `worker/rope_patch.py`。

## 硬件与软件

| 项 | 要求 |
|---|---|
| 卡 | 8 × Ascend 910A，单卡 32 GB HBM（`npu-smi` 会显示 `Ascend910B`，那是驱动族串，不是型号） |
| 驱动/CANN | CANN 9.1.0（`/usr/local/Ascend/cann-9.1.0/set_env.sh`） |
| Python | 3.10，PyTorch 2.8 + torch_npu 2.8 |
| diffusers | 提供 `QwenImage21Pipeline` 与 `transformer_qwenimage21` 的版本（开发时 0.43） |
| 主机内存 | ≥ 512 GB 更稳，8 个 worker 的 TE+VAE 都在内存里 |
| 权重 | Qwen-Image 2.1，**本仓库不分发**，见下文获取方式 |

## 快速开始

```bash
# 1) 准备权重（任选其一；worker 用 local_files_only 加载，运行时不会联网下载）
#    huggingface-cli download Qwen/Qwen-Image-2.1 --local-dir ./Qwen-Image-2.1
#    modelscope download --model Qwen/Qwen-Image-2.1 --local_dir ./Qwen-Image-2.1

# 2) 装依赖
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
source /usr/local/Ascend/cann-9.1.0/set_env.sh

# 3) 起一个 worker（NPU 0，端口 18700）
QWEN_GPU=0 QWEN_PORT_BASE=18700 QWEN_MODEL=./Qwen-Image-2.1 \
  ./worker/serve-qwen-diffworker.sh

# 4) 试一下
curl -s http://127.0.0.1:18700/health
curl -s -X POST http://127.0.0.1:18700/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"一只橘猫趴在窗台上，午后阳光，浅景深","size":"1024x1024","num_inference_steps":40,"n":1}' \
  | python3 -c 'import json,sys,base64;d=json.load(sys.stdin);open("out.png","wb").write(base64.b64decode(d["data"][0]["b64_json"]))'
```

8 卡一起起：

```bash
sudo ./deploy/install.sh            # 装 systemd 模板，按 NPU 数生成 worker@N
sudo systemctl enable --now qwen-diffworker@{0..7}
```

或者用 `deploy/start-all.sh` 前台/后台拉起 N 个进程（不装 systemd 也能跑）。

## 服务接口

每个 worker 一个端口（默认 `QWEN_PORT_BASE + NPU*10`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{"ready": true}`，所有文本桶编译完才返回 ready |
| POST | `/v1/images/generations` | `{prompt, size, num_inference_steps, seed, n}` → `{data:[{b64_json}], inference_time_s, peak_memory_mb}` |

细节见 [`docs/API.md`](docs/API.md)。**没有鉴权**，默认监听 `0.0.0.0`（用 `QWEN_BIND=127.0.0.1`
可只开本机）；对外请在前面加 nginx 或自己的网关（`deploy/nginx-workers.conf.example`）。

## 性能（910A，8 卡）

| 尺寸 / 步数 | 单请求耗时 | 峰值 HBM |
|---|---|---|
| 1024×1024 / 40 | 179 s | 15.4 GB |
| 1536×1536 / 40 | 1005 s | ~26.4 GB（接近 32 GB 上限，不推荐） |
| 8 并发 × 1024² / 40 | 平均 241 s | — |

更多数据（CPU 线程调优、缓存策略、5 小时压测）见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

## 已知限制

- **图像编辑不可用**。worker 有 `/v1/images/edits` 的方法名，但 910A + CANN 9.1 上
  VAE 编码条件图会触发 `Conv2D / TransData bfloat16` 算子编译失败；改 fp32/fp16 会挂住。
  文生图不受影响。
- 宽高**必须是 16 的倍数**，否则请求直接 400（没有自动对齐）；2K 尺寸极慢且接近显存上限。
- 首次请求某个文本长度会编译算子图（几百毫秒到几分钟），`/health` 的 ready 只保证桶已编译。
- 单个 worker 是单线程串行执行的，并发要靠多个 worker 进程。

## 目录

```
worker/qwen_diffusers_worker.py   # HTTP 服务 + 模型加载 + 分桶预热
worker/rope_patch.py              # complex RoPE -> 实数 cos/sin
worker/serve-qwen-diffworker.sh   # 单卡启动脚本
deploy/                           # systemd 模板、批量启动、nginx 示例
docs/API.md                       # 请求/响应字段
docs/BENCHMARKS.md                # 实测数据与调参记录
```

## 常见问题

**启动就退出，日志里是 `OSError` / 找不到 `model_index.json`**
权重路径不对。`QWEN_MODEL` 必须是本地目录（加载用 `local_files_only=True`），
不接受仓库 id 现场下载。先 `ls $QWEN_MODEL/model_index.json` 确认。

**`/health` 一直 `{"ready": false}`**
桶还在编译，首次启动每个文本桶都要编译一次；`error` 字段（如果有）是失败原因。

**请求 400：width and height must be multiples of 16**
尺寸是严格校验的，不会自动对齐。1024x1024、1344x768、768x1344 都可以。

**8 卡同时跑很慢**
检查 `QWEN_CPU_THREADS`：8 个 worker 各开 192 线程会把 192 核压满，
48 是实测的折中值（见 `docs/BENCHMARKS.md`）。

**重启后第一个请求特别慢**
算子编译缓存没了。确认 `ACL_OP_COMPILER_CACHE_MODE=enable` 且缓存目录可写。

## 许可

本项目是第三方部署集成，与阿里云/通义千问官方无关。

自有代码 Apache-2.0，见 `LICENSE`。上游 diffusers（Apache-2.0）、PyTorch/torch_npu、
CANN（华为专有，需自行安装）、Qwen-Image 权重各自遵循其许可，见 `NOTICE`。
