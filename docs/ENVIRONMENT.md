# 可复现算法依赖

本次只读核验Python3.11.16、torch2.7.1、torch_npu2.7.1.post8、CANN9.1.0。Ascend驱动/torch vendor wheels需按硬件自行安装，本仓库不分发驱动或权重。`requirements.txt`除模型库外也固定了 Ascend/CANN 运行时需要的 attrs、decorator、numpy、psutil、scipy 和 torchvision（干净虚拟环境缺少这些会在 `torch.npu.set_device` 时初始化失败）。

requirements.txt锁定核验环境的Python包版本。diffusers==0.43.0发行wheel SHA256：8afb8ff1b09d693854de0412d8bdc94fc9e6e6e4efefb2386c616f64a4dc9ac6。核验时安装树所有有RECORD哈希的py均匹配，重新下载wheel内pipeline/transformer/VAE三个文件也一致，无需复制私人fork源码。精确文件SHA由tools/verify_dependencies.py列出并校验。

安装后运行：

```bash
python -m pip install -r requirements.txt
python tools/verify_dependencies.py
python -m unittest discover -s tests -v
```

若发行源没有此wheel或文件hash不符，应停止而不是拿其他diffusers版本冒充兼容。校验脚本不导入torch、不加载权重、不触发NPU。依赖校验不等于新机器加载与生成验收。

可选双卡：QWEN_GPU=0 QWEN_GPU_TE=1；单卡回退：QWEN_GPU=0且unset QWEN_GPU_TE。两卡不能相同。每个双卡实例占一对，不要再同时启动占重叠卡的单卡实例；start-all.sh与旧systemd模板默认仍是单卡方案，不能不加规划直接用于双卡部署。