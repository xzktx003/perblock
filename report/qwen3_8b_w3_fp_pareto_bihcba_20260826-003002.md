# Qwen3-8B W3 教师决策 Pareto 双锚投影完整实验报告

时间：2026-08-26 00:30:02 CST

## 1. 实验目的

检验 FP 教师决策约束能否修复 NLL-only 双锚条件块投影在 Qwen3-8B 上“PPL 提升、任务准确率回退”的问题。本实验不扫描阈值、不做种子消融，也不利用测试集选择方法；它将此前的工程式单目标选块改写为一个无权重标量化的 Pareto 可行域：候选块必须同时改善 held-out NLL、不得恶化 FP 教师平均决策边界违约、不得增加 FP 高置信翻转数。

实验以完整预算 AutoRound 为锚点、完整预算 QDQ 为候选。前向和反向方向仅依据 WikiText-2 validation 风险冻结，随后才运行 test PPL 与六项完整 lm-eval。

## 2. 实验原理

设当前混合量化模型为 $q_S$，待替换一个候选块后的模型为 $q'_S$，全精度教师为 $q_T$。每个块只有同时满足以下三个条件才被接收：

1. 语言建模风险单调下降：
   $$\mathcal L_{\mathrm{NLL}}(q'_S)\leq\mathcal L_{\mathrm{NLL}}(q_S)-10^{-5};$$
2. 教师决策边界违约不增加：
   $$\mathcal V_{\mathrm{margin}}(q'_S,q_T)\leq\mathcal V_{\mathrm{margin}}(q_S,q_T);$$
3. 教师高置信 token 的 top-1 翻转数不增加：
   $$C_{\mathrm{flip}}(q'_S,q_T)\leq C_{\mathrm{flip}}(q_S,q_T).$$

其中，教师边界违约衡量学生对教师 top-1 与 top-2 logit 间隔的侵蚀；高置信翻转只统计教师决策边界足够清晰但量化学生改变 top-1 的 token。三个条件采用可行性相交而非经验加权和，因此没有需要按任务调节的损失权重。前向与反向均执行相同约束，最终选择 validation NLL 最低的安全方向。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-8B |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 锚点 | 完整预算 AutoRound：128×2048、200 iterations |
| 候选 | 完整预算 QDQ：128×2048、200 iterations、LOQ + alg-ext |
| FP 教师 | Qwen3-8B BF16 |
| 选择集 | WikiText-2 raw validation，32×2048，65,504 prediction tokens |
| 选择目标 | NLL + teacher margin violation + confident flip Pareto gate |
| NLL 阈值 | improvement $\geq 10^{-5}$ |
| 风险容差 | margin regression $\leq 0$；confident-flip increase $\leq 0$ |
| PPL 测试 | WikiText-2 raw test，seqlength 2048，146 segments |
| 准确率测试 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，A100-SXM4-80GB；严格单卡顺序 |
| 训练参数 | 0；不更新权重、scale 或 clipping 参数 |
| 推理额外参数/开销 | 0；仅离线选择最终量化块 |

## 4. 实验步骤

1. 载入完整预算 AutoRound 锚点、完整预算 QDQ 候选与 BF16 教师。
2. 预计算 validation token 上教师 top-1、top-2 与决策间隔。
3. 分别按 0→35 和 35→0 顺序逐块提出反事实替换。
4. 仅在三个 Pareto 条件同时成立时接收候选块。
5. 在不查看 test 与下游任务指标的前提下，冻结 validation NLL 更低的方向。
6. 对冻结模型运行完整 WikiText-2 test PPL 与六项 lm-eval。

## 5. 选择结果

前向和反向都只接收第 33 个块，说明该块的改进对扫描顺序不敏感；两个方向最终模型完全一致。

| 指标 | AutoRound 锚点 | Pareto 投影 | 变化 |
|---|---:|---:|---:|
| validation NLL↓ | 2.362786 | **2.357849** | -0.004937 |
| validation 相对 PPL↓ | — | **-0.4925%** | 改善 |
| FP top-1 agreement↑ | 83.6117% | **83.6560%** | +0.0443 pp |
| FP confident flips↓ | 3465 | **3423** | -42 |
| confident-flip rate↓ | 7.1213% | **7.0350%** | -0.0863 pp |
| mean margin violation↓ | 0.624127 | **0.622091** | -0.002036 |

第 33 块同时改善 NLL、教师高置信翻转和平均边界风险，符合预注册的零容差 Pareto 接收条件。

## 6. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| 完整 QDQ 候选 | 11.5489 | 68.1979% |
| 完整 AutoRound 锚点 | 11.1840 | **68.9843%** |
| NLL-only 双锚投影 | **10.9489** | 68.8008% |
| **FP 决策 Pareto 双锚投影** | 11.1429 | 68.9333% |

Pareto 投影相对 AutoRound 将 test PPL 从 11.1840 降至 11.1429，改善 0.368%；宏平均仅下降 0.051 个百分点。与 NLL-only 版本相比，它牺牲部分 PPL 收益，但把任务回退从 0.184 个百分点压缩到 0.051 个百分点，恢复了约 72.3% 的宏平均损失。

| 任务 | AutoRound | Pareto 投影 | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | 55.63% | 55.63% | 0.00 |
| ARC-Easy | **81.31%** | 80.68% | -0.63 |
| HellaSwag | **70.97%** | 70.92% | -0.05 |
| LAMBADA | 61.98% | **62.27%** | +0.29 |
| PIQA | 75.73% | **75.90%** | +0.16 |
| WinoGrande | **68.27%** | 68.19% | -0.08 |
| **宏平均** | **68.9843%** | 68.9333% | **-0.0510** |

## 7. 结论与论文定位

本实验支持两个结论：

1. **教师决策约束有效修复单目标选块的任务退化。** 在相同双锚点下，Pareto 版本显著减少被替换块数，并把宏平均回退压缩约 72.3%，同时保持 test PPL 优于完整预算 AutoRound。
2. **当前结果还不是严格 SOTA 胜出。** 宏平均仍比 AutoRound 低 0.051 个百分点，尽管该差距远小于各任务的标准误，不应把“统计上未显著变差”表述成“准确率超过”。现阶段可诚实声称：在零训练、零推理开销下获得更低 PPL，并维持与强 AutoRound 基本持平的下游准确率。

因此，该实验可作为方法修订的关键消融与安全性证据，但尚不足以单独支撑“全面超过 AutoRound”的主表结论。下一步应保持同一零容差规则，在不同架构上做冻结验证；若跨架构仍出现 PPL 改善且任务基本无损，论文主张应定位为“决策安全的反事实量化组合”，而不是逐任务 SOTA。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_pareto_bihcba_model_20260825.sh`
- 方法实现：`code/research_propagation/select_counterfactual_blocks.py`
- 单元测试：`code/research_propagation/tests/test_select_counterfactual_blocks.py`
- 结果目录：`code/research_propagation/results/qwen3_8b_w3_full_budget_pareto_bihcba_20260825/`
- 前向/反向选择：`conditional_forward_selection.json`、`conditional_reverse_selection.json`
- 冻结方向：`frozen_direction_choice.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

实验终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
