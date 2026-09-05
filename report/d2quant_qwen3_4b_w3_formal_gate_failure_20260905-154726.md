# D²Quant Qwen3-4B W3 正式复现结果报告

## 实验目的

在 Qwen3-4B-Instruct-2507、W3/G128 和接近本文主表的等效平均位宽下，复现 2026 年 D²Quant 的公开 W3 代码路径，检验其能否构成同 checkpoint 的近期强基线。

## 实验原理

D²Quant 将 group-wise Hadamard 旋转、GPTAQ、三基二值展开 DSQ 与偏差校正 DAC 组合。原始 W3 代码会在秩亏的 3 × 3 DSQ 法方程上终止；本次使用最小数值稳定补丁：满秩系统仍直接求解，仅对 `solve_ex` 标记秩亏的系统使用 Moore--Penrose 最小范数解。该补丁不改变未正则化最小二乘目标、模型参数量或位宽。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 方法来源：`XIANGLONGYAN/D2Quant`
- 固定提交：`3dd04ae89c966163ad6d8338dfac812e4390b4ed`
- 实现标注：官方 W3 目标与 pipeline + Qwen3/Transformers 兼容补丁 + 秩亏最小范数补丁
- 位宽：W3/G128，非对称量化
- 旋转：QuaRot-style group-wise Hadamard
- 量化后端：GPTAQ
- 模块：DSQ、DAC
- 校准：WikiText-2 raw v1 train，128 × 2048
- DSQ 迭代：15
- 固定种子：42（不做种子消融）
- GPU：单卡物理 GPU 2
- PPL：WikiText-2 raw v1 test，`seqlength=2048`
- PPL 门禁：100；超过则跳过下游任务，避免浪费算力
- 任务协议：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande，batch size 8
- 软件：PyTorch 2.4.0、Transformers 4.52.4、Datasets 4.0.0、lm-eval 0.4.4

## 实验步骤

1. 从固定提交准备官方源码并应用可审计补丁。
2. 加载 Qwen3-4B-Instruct-2507，完成 36 层 group-wise Hadamard 旋转。
3. 使用 128 × 2048 校准样本完成 36 层 GPTAQ、DSQ 与 DAC。
4. 验证 252 个量化器和 37 个 DAC bias 均存在。
5. 在内存量化模型上评测完整 WikiText-2 PPL。
6. 根据 PPL 门禁决定是否运行六任务。
7. 按量化码、scale、zero point、BF16 残留参数和 DAC bias 计算等效平均位宽。

## 实验结果

| 指标 | 结果 |
|---|---:|
| 运行状态 | 完整结束 |
| WikiText-2 segments / tokens | 146 / 298,862 |
| mean NLL | 14.774554 |
| WikiText-2 PPL | **2,609,200.4713** |
| PPL 门禁 | 未通过 |
| 六任务宏平均 | 未运行 |
| 等效平均位宽 | **4.392134 bits/parameter** |
| 理论模型大小 | 2.056735 GiB |
| 相对 BF16 压缩率 | 3.642876× |
| 量化矩阵/量化参数 | 252 / 3,633,315,840 |
| DAC bias 元素 | 94,720（37 × 2,560） |
| checkpoint | 未保存 |
| 量化耗时 | 1,827.676 秒 |
| 总耗时 | 1,920.932 秒 |

PPL 远高于门禁 100，说明该公开 W3 路径在本文同一 instruct checkpoint 上发生灾难性退化，不能构成强基线；六任务按预注册协议跳过。其等效位宽 4.392134 与本文/AutoRound 约 4.392 bits 的工作点接近，因此失败不能用“预算更低”解释。

## 结论与论文使用边界

该结果应作为“近期方法跨 checkpoint/模型域迁移失败”的负对照放在附录或复现审计，不进入主结果表中的竞争性排名。不能把 D²Quant 论文的 W2 base-model 公开数字与本文 W3 instruct-model 结果混排，也不能把本次带最小数值补丁的结果称为官方原样复现。

本次失败进一步支持本文的核心问题设定：低比特算法在目标 checkpoint 上必须经过可观测的前置门禁，不能根据其他模型族或 bit-width 的论文数字直接假设有效。下一步应优先寻找已经公开 Qwen3 W3 checkpoint/配置的强基线；若不存在，则在统一 checkpoint 上复现更成熟的 W3 方法，并严格报告等效/实际平均位宽。

## 产物

- 总结：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/final_summary.json`
- PPL：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/run/wikitext2_ppl_full.json`
- 运行协议：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/run/run_protocol.json`
- 位宽审计：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/effective_bitwidth.json`
- 调试日志：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/run/quantize_debug.log`
- 控制台日志：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/runner.log`
