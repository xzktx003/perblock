# Qwen3-8B W3 双锚条件块投影完整实验报告

时间：2026-08-25 22:53:22 CST

## 1. 实验目的

检验 Qwen3-4B 上同时超过完整预算 AutoRound PPL 与六任务宏平均的双锚条件块投影能否迁移到 Qwen3-8B。实验以完整预算 AutoRound 为重构锚点、完整预算 QDQ 为行为候选，只依据 WikiText-2 validation NLL 执行前向和反向条件选择；方向冻结后再打开 test 与六任务。

本实验不重新训练、不做种子消融，固定已有 seed-42 父模型；所有选择与评测单卡顺序运行。

## 2. 实验原理

逐块将 QDQ 候选替换到当前 AutoRound 锚点中，只有完整模型 validation NLL 改善至少 $10^{-5}$ 时接收。前向与反向分别形成确定性组合，选择 validation final NLL 较低的方向。该准则能保证选择目标上的单调下降，但不直接约束 FP 教师决策边界。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-8B |
| 格式 | symmetric integer W3A16，group size 128 |
| 锚点 | 完整预算 AutoRound，PPL 11.1840，宏平均 68.9843% |
| 候选 | 完整预算 QDQ，PPL 11.5489，宏平均 68.1979% |
| 选择集 | WikiText-2 raw validation，32×2048，65,504 prediction token |
| 接收阈值 | NLL improvement $\ge 10^{-5}$ |
| 方向 | conditional forward / reverse |
| PPL | WikiText-2 raw test，seqlength 2048 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，A100-SXM4-80GB；严格单卡顺序 |

## 4. 实验步骤

1. 从同一 AutoRound 锚点分别执行前向、反向条件选择。
2. 比较两个方向的 validation final NLL，冻结反向方向。
3. 冻结后运行完整 WikiText-2 test PPL。
4. 运行六项完整 lm-eval 任务，并与强锚点逐项比较。

## 5. 选择结果

初始 validation NLL 为 2.362786。

| 方向 | 最终 NLL↓ | validation PPL 改善↑ | 接受块数 | 耗时 |
|---|---:|---:|---:|---:|
| 前向 | 2.334849 | 2.7550% | 15 | 683.93 秒 |
| **反向** | **2.334312** | **2.8073%** | 14 | 680.97 秒 |

反向接受块：

```text
[35, 33, 32, 29, 28, 25, 24, 19, 18, 14, 13, 8, 7, 4]
```

## 6. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| 完整 QDQ 候选 | 11.5489 | 68.1979% |
| **完整 AutoRound 锚点** | 11.1840 | **68.9843%** |
| NLL 双锚条件组合 | **10.9489** | 68.8008% |

组合相对强锚点把 PPL 降低 2.10%，说明 validation NLL 的条件选择能够跨到 test；但六任务宏平均下降 0.18 个百分点，因此没有复现 4B 的双指标同时改善。

| 任务 | AutoRound | 条件组合 | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | **55.63%** | 54.44% | -1.19 |
| ARC-Easy | **81.31%** | 79.29% | -2.02 |
| HellaSwag | **70.97%** | 70.87% | -0.10 |
| LAMBADA | 61.98% | **64.12%** | +2.13 |
| PIQA | **75.73%** | 75.73% | 0.00 |
| WinoGrande | 68.27% | **68.35%** | +0.08 |
| **宏平均** | **68.98%** | 68.80% | **-0.18** |

## 7. 结论与方法修订

该结果证明 NLL-only 双锚条件投影具有稳定的同目标泛化：4B 和 8B 都显著降低 test PPL。但它不具备通用能力安全性；8B 的 ARC-C、ARC-E 回退抵消 LAMBADA 收益。由于相同边界此前也在小预算 Qwen3-8B 和 Llama3-8B 上出现，问题不是偶然噪声，而是**选择风险定义不足**。

因此不能把当前 NLL-only 版本写成“普遍提升任务能力”的主方法。下一步应进行方法级修订：在每个块的反事实接收中同时要求 held-out NLL 改善与 FP 教师决策保持，即把 top-1 agreement、confident flip 和 margin violation 纳入可行性约束。该修订直接响应现有负结果，不是阈值扫描或种子消融。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_full_budget_bihcba_model_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_8b_w3_full_budget_bihcba_20260825/`
- 前向/反向选择：`conditional_*_selection.json`
- 冻结规则：`frozen_direction_choice.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
