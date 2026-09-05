# D²Quant Qwen3-0.6B W3 最小烟测成功报告

## 实验目的

在正式复现 Qwen3-4B-Instruct-2507 之前，确认 D²Quant 官方 W3/G128 数值路径、Qwen3 兼容补丁、校准数据加载和本仓库结果门禁能够在单 GPU 上完整执行。该烟测只证明链路可运行，不作为论文精度结果。

## 实验原理

D²Quant 先对模型进行 QuaRot-style group-wise Hadamard 旋转，再以 GPTAQ 逐层量化 W3 权重，并加入 DSQ 与 DAC。烟测保留这些方法组成，只把 WikiText-2 校准样本缩减为 2、DSQ 迭代缩减为 1，并跳过 PPL 和任务评测，以最低成本检查每层量化和附加参数的结构完整性。

## 实验配置

- 模型：`/data01/datasets/Qwen3-0.6B`
- 官方仓库/提交：`XIANGLONGYAN/D2Quant@3dd04ae89c966163ad6d8338dfac812e4390b4ed`
- 权重位宽/组大小：W3/G128，非对称量化
- 旋转：QuaRot-style group-wise Hadamard
- 后端与模块：GPTAQ + DSQ + DAC
- 校准：WikiText-2 raw v1 train，2 条样本，`seqlength=2048`
- DSQ 迭代：1
- 固定种子：42（不做种子消融）
- 单 GPU：物理 GPU 2
- 软件：PyTorch 2.4.0、Transformers 4.52.4、Datasets 4.0.0、lm-eval 0.4.4
- PPL/下游任务：本次跳过

## 实验步骤

1. 固定 D²Quant 官方提交并应用可审计兼容补丁。
2. 加载 Qwen3-0.6B，禁用当前单 GPU 实验不使用的 TP plan。
3. 执行层归一化融合与 group-wise Hadamard 旋转。
4. 使用 2 × 2048 WikiText-2 样本逐层运行 W3/G128、GPTAQ、DSQ、DAC。
5. 核验量化器数量与 DAC bias 数量，写入结构化摘要；不保存 checkpoint。

## 实验结果

- 运行状态：成功
- 模型层数：28
- 量化器数量：196
- DAC bias 数量：29，等于 28 个 block bias 加最终 norm bias
- 加载耗时：0.2574 秒
- 旋转耗时：5.0065 秒
- 量化耗时：338.3355 秒
- 总耗时：358.8336 秒
- checkpoint：未保存
- PPL/六任务：未运行，因此不能由本烟测判断方法精度

烟测通过说明正式 Qwen3-4B 实验所需的官方方法路径已经连通，且兼容修复没有绕过 DSQ、DAC 或逐层量化。正式运行将恢复论文级配置：WikiText-2 128 × 2048 校准、DSQ 15 次迭代、WikiText-2 PPL 和六项零样本任务。

## 产物

- 摘要：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry2_20260905/run/summary.json`
- 协议：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry2_20260905/run/run_protocol.json`
- 日志：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry2_20260905/runner.log`
- 兼容补丁：`code/public_baselines/patches/d2quant_qwen3_transformers452.patch`

## 正式实验门禁

正式实验仅在以下条件下启动：使用全新结果目录；单 GPU；不存在本项目并行实验；固定 W3/G128 与 128 × 2048、15 次迭代；PPL 使用 `seqlength=2048`；PPL 通过阈值后再评测 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；以等效平均位宽明确标注，不能冒充官方 packed checkpoint 的实测磁盘位宽。
