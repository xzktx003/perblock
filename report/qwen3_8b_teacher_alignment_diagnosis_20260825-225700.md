# Qwen3-8B 双锚组合教师决策对齐诊断报告

时间：2026-08-25 22:57:00 CST

## 1. 实验目的

解释 NLL-only 双锚组合为何降低 WikiText-2 test PPL，却使六任务宏平均相对完整 AutoRound 回退。分析不访问新的任务标签，而是在相同 WikiText-2 validation 前缀上测量 FP Qwen3-8B 的 token 决策保持。

## 2. 实验原理

对每个 token 记录 FP teacher 的 top-1 与 top-2 logits。学生统计：top-1 agreement、低 margin token agreement、FP 高置信 token 的翻转率，以及学生对 FP 决策边际的 hinge violation。若 NLL 组合虽然拟合真实 next token 更好，却破坏更多 FP 高置信决策，则可解释其 PPL 与通用任务能力分离。

## 3. 实验配置

- Teacher：`/data01/datasets/Qwen3-8B`（BF16）
- Students：完整 AutoRound、完整 QDQ、NLL 前向组合、NLL 反向组合
- 数据：WikiText-2 raw validation，16×2048，共 32,752 prediction token
- temperature：0.65
- teacher margin cap：4.0
- fragile threshold：1.0
- GPU：物理 GPU 0，单卡顺序

## 4. 实验步骤

1. 对每个 student 重新加载同一 FP teacher。
2. 在完全相同 16 个 validation segments 上计算四类对齐指标。
3. 以完整 AutoRound 为锚点计算差值。

## 5. 实验结果

| 模型 | Top-1 agreement↑ | Fragile agreement↑ | Confident flip↓ | Margin violation↓ |
|---|---:|---:|---:|---:|
| **完整 AutoRound** | **83.9033%** | **57.3772%** | **6.8410%** | **0.60127** |
| 完整 QDQ | 82.3675% | 54.5680% | 7.9325% | 0.69739 |
| NLL 前向组合 | 83.0606% | 55.8074% | 7.4300% | 0.65407 |
| NLL 反向组合 | 83.1735% | 56.0788% | 7.3723% | 0.64730 |

反向组合相对 AutoRound：top-1 agreement 下降 0.73 个百分点，fragile agreement 下降 1.30 个百分点，confident flip 增加 0.53 个百分点，mean margin violation 增加 0.0460。四个指标一致指向决策保持退化，与 ARC-C/ARC-E 和宏平均回退同向。

## 6. 结论

NLL-only HCBA 的缺陷不是方向选择误差：反向方向在 NLL 和教师对齐上都优于前向，但仍不如 AutoRound 锚点。问题在于接收规则只要求 next-token NLL 改善，没有限制 FP 决策边界。

据此新增 Pareto 接收规则：候选块必须同时满足 NLL 下降、mean teacher-margin violation 不增加、FP confident flip 数不增加。该规则没有可调标量加权，不需要把三项异质量纲手工加权；它把行为候选限制在两个验证风险下降锥的交集中。

## 7. 证据位置

- 运行脚本：`code/research_propagation/run_teacher_alignment_qwen3_8b_bihcba_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_8b_w3_teacher_alignment_analysis_20260825/`
- 汇总：`comparison.json`
- 单模型原始统计：`autoround_full.json`、`qdq_full.json`、`bihcba_forward.json`、`bihcba_reverse.json`

终端返回码为 0，四个模型均完整评估 32,752 token。
