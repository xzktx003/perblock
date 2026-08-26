# W4 六任务混合结果报告（2026-08-22 20:25）

## 实验目的

检验 W4 配方兼容候选在 validation/test PPL 改善后，是否同步超过仓库 AutoRound MSE 的六项规定准确率；若不同步，定位下一轮方法应解决的行为缺口。

## 实验原理

PPL 是所有 next-token 对数损失的平均值，并不保证 FP teacher 的 top-1 决策边界被保留。当前末块 Band-RKL/FKL 主要优化概率分布重叠；它可能降低总体 NLL，却在少数低熵或小 margin token 上发生 argmax 翻转。ARC/LAMBADA 等 accuracy 指标会放大这种决策翻转。因此需要将 PPL 与六任务成对报告，而不能用 PPL 代替行为证据。

## 实验配置

- 模型：Qwen3-4B-Instruct-2507
- 量化：W4A16，group size 128
- 校准：Pile-10k，128×512×200，batch size 8，seed 42
- 基线：AutoRound MSE，`alg_ext=false`
- 候选：LOQ+QDQ(weight, δ=0.10)，`alg_ext=false`
- 任务：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande
- 指标：ARC-C/ARC-E/HellaSwag acc_norm；其余 acc
- 工具：lm-evaluation-harness，native preloaded Transformers checkpoint path
- batch size：8
- GPU：两张 A100 80GB 并行评测

## 实验步骤

1. 冻结通过 validation PPL 门槛的 W4 候选，不再调整半径。
2. 用 native preloaded model evaluator 避免本机缺失的 Marlin kernel，分别评测基线与候选。
3. 逐任务保存可恢复 JSON，并由统一 summarizer 重新选择协议指标。
4. 计算六任务 macro 与成对胜/平/负。

## 实验结果

| 方法 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| AutoRound MSE | 57.00 | 81.14 | 67.65 | 61.83 | 75.95 | 68.11 | 68.61 |
| LOQ+QDQ | 57.76 | 81.02 | 67.96 | 60.31 | 76.17 | 67.40 | 68.44 |
| 候选−基线 | +0.77 | -0.13 | +0.32 | -1.51 | +0.22 | -0.71 | -0.17 |

候选 3/0/3 胜/平/负，宏平均低 0.174 个百分点。与此同时，候选 validation PPL 改善 1.90%，test PPL 改善 1.99%。因此 W4 呈现明确的“平均似然改善、离散决策混合”现象。

## 诊断

1. QDQ 在 W4 仅 2/50,400 次触发，不能通过继续缩小半径改变结果；三个半径已经产生字节级相同 checkpoint。
2. 主要损失来自 LAMBADA 和 WinoGrande，而 ARC-C、HellaSwag、PIQA 改善，说明不是全局能力坍塌。
3. 当前 terminal Band-RKL/FKL 没有直接约束 teacher top-1 margin。平均 KL/NLL 可改善，但靠近决策边界的 token 仍可能翻转。
4. 下一候选应加入 teacher-decision margin preservation，只对脆弱 token 强化，并用独立 validation top-1 agreement/margin violation 选择；不能根据六项 test 结果调权重。

## 结论

当前 W4 候选不能声称六任务超过仓库原方法。安全交付仍保留仓库 MSE 作为 W4 accuracy 默认 checkpoint；LOQ+QDQ checkpoint仅能声明 PPL 改善和 3/6 任务改善。该负结果形成下一项方法创新的直接动机：将 QDQ 部署态信赖域与 token decision-margin certificate 联合，而不是继续做普通学习率或 KL 权重调优。

## 原始证据

- `code/research_propagation/results/six_task_qwen3_4b_w4_s42_20260822/paired_summary.json`
- `code/research_propagation/results/six_task_qwen3_4b_w4_s42_20260822/mse_standard_w4_s42.json`
- `code/research_propagation/results/six_task_qwen3_4b_w4_s42_20260822/loq_qdq_w4_s42.json`
- `report/w4_recipe_compatible_qdq_validation_20260822-2003.md`

## 剩余风险

- 单 seed，且任务差值多数小于单任务标准误。
- 当前未直接测量 FP/quantized top-1 agreement 与 margin violation，决策边界解释仍是待验证机制假设。
- 增加 margin loss 后必须重新验证 PPL，避免从一个单指标优化转成另一个单指标优化。
