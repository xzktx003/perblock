# Llama-3.1-8B W3 双锚教师对齐诊断报告

时间：2026-08-26 03:49:23 CST

## 1. 实验目的

检验能否仅依据通用 held-out 文本上的 FP 教师决策对齐，在完整预算 AutoRound 与 QDQ 之间自动选择更适合作为下游行为锚点的父模型。该诊断不训练模型、不使用任务标签，也不做种子消融。

## 2. 实验原理

在 WikiText-2 validation 的相同 token prefix 上，同时查询 BF16 教师与 W3 学生，比较 top-1 agreement、教师低间隔 token 上的 fragile agreement、教师高置信 top-1 翻转率和平均教师边界违约。若这些通用教师指标与下游能力一致，则可用于任务无关的锚点选择；若不一致，则说明教师对齐只能作为局部安全约束，不能替代方法自身的行为目标。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型/教师 | Meta-Llama-3.1-8B-Instruct W3 学生 / BF16 教师 |
| 学生 | 完整预算 AutoRound、完整预算 QDQ |
| 数据 | WikiText-2 raw validation |
| 规模 | 32×2048，65,504 prediction tokens |
| temperature | 0.65 |
| margin cap | 4.0 |
| fragile threshold | 1.0 |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB，顺序执行 |

## 4. 实验步骤

1. 加载 BF16 教师与 AutoRound 学生，计算完整对齐指标。
2. 释放模型后加载同一教师与 QDQ 学生，计算相同指标。
3. 汇总 QDQ 相对 AutoRound 的变化，不使用下游测试结果参与计算。

## 5. 实验结果

| 指标 | AutoRound | QDQ | QDQ−AutoRound |
|---|---:|---:|---:|
| top-1 agreement↑ | **81.6149%** | 80.7722% | -0.8427 pp |
| fragile agreement↑ | **57.4029%** | 56.0741% | -1.3288 pp |
| confident flip rate↓ | **6.8422%** | 7.4532% | +0.6110 pp |
| confident flips↓ | **3035** | 3306 | +271 |
| mean margin violation↓ | **0.608160** | 0.638418 | +0.030259 |

AutoRound 在所有通用教师对齐指标上均优于 QDQ。然而同一批冻结模型的六任务宏平均分别是 62.7005% 与 66.0910%，QDQ 反而高 3.3905 个百分点。

## 6. 结论

结果否定了“用通用 WikiText 教师对齐直接选择下游行为锚点”的假设。通用 token 决策保持与 ARC/PIQA 等任务能力并不等价：AutoRound 更贴近 BF16 教师的局部语言建模决策，QDQ 却在四项下游任务上明显更强。

因此，FP 决策风险的合理角色是**反事实替换的局部安全门**，而不是全局父模型优劣的唯一排序器。论文方法必须保留仓库原有行为风险目标作为独立信息源，并明确区分：

- 通用重构/教师保持：保护语言模型分布与 PPL；
- 行为风险优化：恢复跨任务决策能力；
- 反事实 Pareto 门：限制组合过程中的局部破坏。

这项负结果是方法设计的重要边界，不应被隐藏或表述成支持自动锚点选择。

## 7. 执行异常与修复

两次 GPU 测量均成功完成。首轮汇总因脚本错误地读取评估器未输出的顶层 `mean_nll` 与 `confident_flips` 字段而退出；随后修复为从 `raw_counts.confident_flips` 读取并复用既有 JSON，未重跑 GPU 计算。修复后的汇总终端返回码为 0。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_teacher_alignment_dual_anchor_model_20260826.sh`
- 结果目录：`code/research_propagation/results/llama31_8b_w3_dual_anchor_teacher_alignment_20260826/`
- AutoRound 对齐：`autoround_full.json`
- QDQ 对齐：`qdq_full.json`
- 汇总：`comparison.json`
