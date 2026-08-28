# Qwen3-32B W3 OmniQuant 正式复现实验报告

## 实验目的

在与本文 Qwen3-32B 主结果相同的 W3A16/G128 逻辑部署预算下，复现公开 LightCompress/LLMC OmniQuant，实现同模型、同评测集、同平均位宽的强基线比较。实验用于检验 DPRQ 是否在 32B 规模超过公开优化基线，而不是用名义 W3 混淆真实部署负载。

## 实验原理

OmniQuant 在全精度权重冻结的条件下，逐块学习量化截断参数。本实验采用非对称 3-bit、group size 128、learnable weight clipping（LWC）和 20 epochs。LightCompress 保存的是 BF16 fake-dequantized 中间检查点，因此文件大小不代表最终部署成本；平均位宽按照 3-bit code、16-bit group scale、3-bit zero-point 与未量化 BF16 参数统一折算。

## 实验配置

- 模型：`/data01/datasets/Qwen3-32B`
- 模型身份：Qwen3，64 层，32,762,123,264 参数；safetensors 参数量检查通过
- 方法：LightCompress OmniQuant，upstream commit `86f564ddb1d6548b228c67a10509a4ed7264345c`
- 权重量化：W3A16，非对称，group size 128
- 校准集：WikiText-2，128 条序列，每条长度 2048
- 优化：逐块 LWC，20 epochs，固定 seed=2；本文不做种子消融
- PPL：WikiText-2 raw test，sequence length 2048
- 准确率工具：lm-eval
- 准确率任务：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande
- 运行设备：单张物理 GPU 4；运行时仅暴露 1 张 GPU
- 配置：`code/public_baselines/lightcompress_omniquant_qwen3_32b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_omniquant_qwen3_32b_w3_20260828.sh`
- 结果目录：`code/public_baselines/results/lightcompress_omniquant_qwen3_32b_w3_official_20260828/`

## 实验步骤

1. 读取配置与 safetensors 元数据，核验模型家族、层数和参数规模。
2. 用 WikiText-2 的 128×2048 校准样本逐块训练 LWC 参数，共 20 epochs。
3. 部署并保存 fake-dequantized Hugging Face 检查点，随后从保存结果重新加载评测。
4. 计算 WikiText-2 test PPL，sequence length 固定为 2048。
5. 用 lm-eval 完整评测六项任务，计算未加权宏平均。
6. 按统一公式审计端到端等价平均位宽，并保存运行 provenance。
7. 核验所有 JSON、日志和来源记录后，删除可重建的 fake checkpoint 释放空间。

## 实验结果

### 总体结果

| 方法 | 平均 bit/parameter | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| GPTQModel-v7 | 3.7627 | 8.9821 | 71.0292% |
| AutoRound | 3.7590 | 8.5700 | **73.7174%** |
| DPRQ | 3.7590 | 8.5722 | 73.6897% |
| **OmniQuant** | 3.7590 | **8.2222** | 73.4863% |

OmniQuant 相对 AutoRound 将 PPL 降低 4.0579%，但六任务宏平均低 0.2311 个百分点；相对 DPRQ 将 PPL 降低 4.0827%，宏平均低 0.2033 个百分点。它同时显著优于 GPTQModel-v7：PPL 降低 8.4601%，宏平均提高 2.4571 个百分点。

因此，这一结果不是 DPRQ 在 32B 上超过 OmniQuant的证据。准确表述是：在相同 3.7590 平均位宽下，OmniQuant 刷新当前已运行方法的 PPL 最优，AutoRound 刷新宏平均最优；DPRQ 位于 AutoRound 邻域，但不支配 OmniQuant。PPL 与任务平均形成真实 Pareto 取舍。

### 六任务明细

| 任务 | 分数 |
|---|---:|
| ARC-Challenge (`acc_norm`) | 58.7031% |
| ARC-Easy (`acc_norm`) | 81.4815% |
| HellaSwag (`acc_norm`) | 79.4165% |
| LAMBADA (`acc`) | 69.3577% |
| PIQA (`acc`) | 79.9782% |
| WinoGrande (`acc`) | 71.9811% |
| 宏平均 | 73.4863% |

### 位宽与资源

- 量化参数：31,205,621,760，占总参数 95.2491%
- 未量化参数：1,556,501,504，按 BF16 计
- 等价平均位宽：3.759004654 bit/parameter
- 理论 packed 大小：14.3369 GiB
- 相对 BF16 压缩率：4.2564×
- 量化与保存阶段：72,933.30 秒，即 20.26 GPU-hours
- PPL 评测：97.89 秒
- 六任务累计评测：2,741.29 秒，约 0.76 小时

## 产物与清理

完整指标、配置、模型身份、有效位宽和运行 provenance 均已保存在结果目录。原 fake checkpoint 为 BF16 反量化中间文件，不是部署产物；核验正式指标后已删除：

`/var/tmp/perblock_lightcompress_checkpoints/omniquant_qwen3_32b_w3_official_20260828`

共释放 66,511,193,307 bytes（61.94 GiB）。删除不可直接恢复，但可由保留的配置、脚本和上游版本重新生成；原始 Qwen3-32B 模型、日志和全部结果 JSON 未删除。

## 结论

Qwen3-32B 的强基线结论改变了论文的强弱边界：DPRQ 在 4B/8B/14B 上超过 OmniQuant，但在 32B 上没有超过。32B 的 OmniQuant 获得最低 PPL，却以约 0.2 个百分点的任务均值代价换取该收益；AutoRound、DPRQ 与 OmniQuant共同构成质量—存储预算下的多指标 Pareto，而非单一方法全面领先。这一负面边界应进入摘要、主表、讨论和局限性，不能隐藏。
