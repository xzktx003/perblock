# Qwen3-14B W3 TesseraQ 正式复现实验报告

## 实验目的

在与本文 Qwen3-14B 主结果相同的 W3A16/G128 平均位宽下复现强块重构方法 TesseraQ，并检验原 DPRQ 是否仍处于已运行方法的质量前沿。该实验同时为后续“以强 TesseraQ 为锚点的风险认证”提供候选资产。

## 实验原理

TesseraQ 先初始化 clipping 与量化范围，再学习软硬舍入变量和 group scale。十个 threshold 阶段逐步固定离散舍入状态，每阶段 250 次更新，即每块总计 2500 次更新。全精度基础权重在训练阶段冻结；最终保存非对称 W3/G128 fake-dequantized checkpoint，不增加推理适配器。

## 实验配置

- 模型：`/data01/datasets/Qwen3-14B`
- 身份：Qwen3，40 层，14,768,307,200 参数；身份门禁通过
- 上游：LightCompress commit `86f564ddb1d6548b228c67a10509a4ed7264345c`
- 方法：TesseraQ
- 量化：非对称 W3A16/G128
- 校准：C4，256 条，每条 2048 token，`c4_gptq`
- 优化：10 个 threshold 阶段，每阶段 250 次，每块 2500 次；batch size 2
- PPL：WikiText-2 raw test，sequence length 2048
- 准确率：lm-eval；ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande
- 设备：单张 A100 80GB，物理 GPU 0
- 配置：`code/public_baselines/lightcompress_tesseraq_qwen3_14b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_tesseraq_qwen3_14b_w3_20260829.sh`
- 成功结果：`code/public_baselines/results/lightcompress_tesseraq_qwen3_14b_w3_official_retry3_20260829/`

## Qwen3 兼容修复

原 TesseraQ 实现针对返回 tuple 的旧 decoder 接口，并在训练前向中只传 `attention_mask`。当前 Qwen3 接口有两个差异：

1. decoder block 必须接收父模型预计算的 `position_embeddings`；
2. Qwen3 block 直接返回张量，不能无条件取 `[0]`。

首次运行在缺少 `position_embeddings` 时退出；第二次运行越过该点后因 `[0]` 删除 batch 维而退出。两次均发生在第 0 块训练初始化前，没有生成量化结果。最终补丁只透传已捕获的 rotary embeddings，并同时兼容 tensor/tuple 返回；没有改变 TesseraQ 损失、数据、threshold 或迭代预算。补丁保存在：

`code/public_baselines/patches/lightcompress_tesseraq_qwen3_position_embeddings.patch`

补丁通过 Python 编译、反向 `git apply --check`、tensor/tuple 返回和 rotary kwargs 最小测试。两次失败日志分别保存在原始结果目录，空 checkpoint 目录已删除。

## 实验步骤

1. 核验模型家族、层数、参数量和单 GPU 可见性。
2. 完成 C4 256×2048 校准数据预处理。
3. 逐块执行 clipping、10 阶段渐进硬化和 scale 优化。
4. 保存并重新加载 fake-dequantized checkpoint。
5. 完整计算 WikiText-2 PPL-2048 与六项下游任务。
6. 按统一逻辑格式折算端到端平均位宽并保存 provenance。

## 实验结果

### 同平均位宽总表

| 方法 | 平均 bit/parameter | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| GPTQModel-v7 | 4.5069 | 9.9896 | 69.2982% |
| OmniQuant | 4.5027 | 9.9267 | 71.3284% |
| AutoRound | 4.5027 | 9.6736 | 72.1452% |
| 原 DPRQ | 4.5027 | 9.6636 | 72.2729% |
| **TesseraQ** | 4.5027 | **9.5643** | **72.5423%** |

TesseraQ 同时刷新当前 Qwen3-14B 已运行方法的两项指标。相对原 DPRQ，PPL 降低 1.0283%，宏平均提高 0.2694 个百分点；相对 AutoRound，PPL 降低 1.1303%，宏平均提高 0.3972 个百分点。原 DPRQ 因此不再是 14B 当前最优方法，论文必须相应收缩结论。

### 六任务明细

| 任务 | 分数 |
|---|---:|
| ARC-Challenge (`acc_norm`) | 57.9352% |
| ARC-Easy (`acc_norm`) | 81.4394% |
| HellaSwag (`acc_norm`) | 76.8871% |
| LAMBADA (`acc`) | 66.9319% |
| PIQA (`acc`) | 79.0533% |
| WinoGrande (`acc`) | 73.0071% |
| 宏平均 | 72.5423% |

### 平均位宽与资源

- 等价平均位宽：4.502705036 bit/parameter
- 理论 packed 大小：7.7413 GiB
- 相对 BF16 压缩率：3.5534×
- 量化与保存：14,453.04 秒，即 4.0147 GPU-hours
- PPL 评测：44.93 秒
- fake checkpoint：30,156,180,056 bytes

六任务各项耗时记录在 `six_tasks_full.json`。当前 checkpoint 暂时保留，因为要作为更强锚点/候选开展风险认证；后续组合实验与正式评测完成后再删除。

## 结论

TesseraQ 已在 Qwen3-14B 的相同平均位宽赛道上超过原 DPRQ。该结果支持两点：第一，候选生成器确实决定量化质量上限；第二，DPRQ 的价值不能建立在弱候选对照上，必须检验风险认证能否围绕 TesseraQ 这一更强锚点继续产生增益。下一步应先解决 packed AutoRound/QDQ 与 TesseraQ fake-dequantized 拓扑差异，再做合法的条件块组合；不能直接拼接不兼容模块。
