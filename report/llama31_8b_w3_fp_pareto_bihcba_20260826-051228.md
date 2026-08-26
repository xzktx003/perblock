# Llama-3.1-8B W3 教师决策 Pareto 双锚投影完整实验报告

时间：2026-08-26 05:12:28 CST

## 1. 实验目的

在 Llama-3.1-8B 上冻结验证 Qwen3-8B 阶段提出的 FP 教师决策 Pareto 双锚投影：能否从 PPL 更优的完整预算 AutoRound 锚点和任务能力更优的完整预算 QDQ 候选中，无任务标签地选择少量行为块，同时改善语言建模风险并保持教师决策安全。

本实验不做种子消融、不扫描阈值、不使用 test PPL 或六任务结果选择块。接收条件和全部风险超参数在运行前固定，与 Qwen3-8B 完全一致。

## 2. 实验原理

设当前混合学生为 $q_S$，将第 $l$ 个 AutoRound 块替换为对应 QDQ 块后的反事实模型为 $q'_S$，BF16 教师为 $q_T$。候选块仅在三个 held-out 条件同时成立时接收：

$$
\begin{aligned}
\mathcal L_{\mathrm{NLL}}(q'_S)&\leq \mathcal L_{\mathrm{NLL}}(q_S)-10^{-5},\\
\mathcal V_{\mathrm{margin}}(q'_S,q_T)&\leq \mathcal V_{\mathrm{margin}}(q_S,q_T),\\
C_{\mathrm{flip}}(q'_S,q_T)&\leq C_{\mathrm{flip}}(q_S,q_T).
\end{aligned}
$$

第一项要求完整模型 validation NLL 单调下降；第二项限制学生侵蚀教师 top-1/top-2 决策间隔；第三项禁止增加教师高置信 token 的 top-1 翻转数。三项采用 Pareto 可行域相交，没有经验加权系数。为减少扫描顺序偏置，分别执行 0→31 与 31→0 两个方向，再仅按 validation final NLL 冻结方向。

该方法不训练新的模型参数，而是从两个已部署格式兼容的量化父模型中选择块级量化状态；最终仍是标准 W3A16/G128 模型，额外推理参数与计算均为零。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 锚点 | 完整预算 AutoRound：128×2048、200 iterations |
| 候选 | 完整预算 QDQ：128×2048、200 iterations、LOQ + alg-ext |
| FP 教师 | Meta-Llama-3.1-8B-Instruct BF16 |
| 选择集 | WikiText-2 raw validation，32×2048，65,504 prediction tokens |
| NLL 接收阈值 | improvement $\geq 10^{-5}$ |
| 教师风险容差 | margin regression $\leq0$；confident-flip increase $\leq0$ |
| temperature / margin cap | 0.65 / 4.0 |
| fragile threshold | 1.0 |
| PPL 测试 | WikiText-2 raw test，seqlength 2048，141 segments |
| 准确率测试 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB，严格顺序运行 |
| 新增训练参数 | 0 |
| 推理额外参数/开销 | 0 |

## 4. 实验步骤

1. 加载完整预算 AutoRound 锚点、QDQ 候选和 BF16 教师。
2. 在 WikiText-2 validation 上预计算教师 top-1、top-2 与决策间隔。
3. 前向逐块提出 QDQ 替换，仅接受三个 Pareto 条件同时满足的块。
4. 从同一 AutoRound 锚点反向重复选择。
5. 在不查看测试指标的前提下，选择 validation NLL 更低的安全方向。
6. 冻结模型后运行完整 test PPL 与六项 lm-eval。

## 5. 选择与安全性结果

| 方向 | 接受块 | Validation NLL↓ | 相对 validation PPL 改善↑ | 时间 |
|---|---|---:|---:|---:|
| **前向** | **[0, 1, 2, 3]** | **2.083832** | **2.0496%** | 599.69 秒 |
| 反向 | [4, 2, 1, 0] | 2.084308 | 2.0030% | 597.96 秒 |

前向被提前冻结；test 与任务指标未参与方向选择。两个方向都集中选择网络最前部的四个块，说明 Llama 上 QDQ 的有效行为校正主要发生在早期表征形成阶段，而不是遍布全网络。

| 教师风险指标 | AutoRound 锚点 | 最终组合 | 变化 |
|---|---:|---:|---:|
| top-1 agreement↑ | 81.6149% | **82.4453%** | +0.8305 pp |
| fragile agreement↑ | 57.4029% | **58.6230%** | +1.2200 pp |
| confident flips↓ | 3035 | **2749** | -286 |
| confident-flip rate↓ | 6.8422% | **6.1974%** | -0.6448 pp |
| mean margin violation↓ | 0.608160 | **0.567666** | -0.040493 |

最终组合在所有教师对齐指标上都优于锚点；这些指标只用于 held-out 安全门，没有使用下游答案标签。

## 6. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| 完整预算 AutoRound | 8.683538 | 62.7005% |
| 完整预算 QDQ | 8.728217 | **66.0910%** |
| **FP 决策 Pareto 双锚投影** | **8.524114** | 65.7535% |

最终组合相对 AutoRound：

- PPL 改善 **1.8359%**；
- 六任务宏平均提高 **3.0530 个百分点**。

相对 QDQ：

- PPL 改善 **2.3384%**；
- 六任务宏平均仅下降 0.3375 个百分点，保留约 90.0% 的 QDQ-vs-AutoRound 宏平均增益。

因此组合并非普通插值折中：它在 PPL 上同时严格优于两个父模型，并在准确率上保留绝大多数行为候选收益。

| 任务 | AutoRound | QDQ | Pareto 组合 | 组合−AutoRound（pp） |
|---|---:|---:|---:|---:|
| ARC-Challenge | 34.22% | **42.15%** | 39.08% | +4.86 |
| ARC-Easy | 57.62% | **66.29%** | 65.28% | +7.66 |
| HellaSwag | 73.67% | 74.88% | **74.94%** | +1.26 |
| LAMBADA | 69.09% | 68.27% | **69.12%** | +0.04 |
| PIQA | 70.18% | **75.19%** | 74.76% | +4.57 |
| WinoGrande | **71.43%** | 69.77% | 71.35% | -0.08 |
| **宏平均** | 62.70% | **66.09%** | 65.75% | **+3.05** |

组合相对 AutoRound 在五项任务上提升，仅 WinoGrande 下降 0.079 个百分点；同时，它在 HellaSwag 和 LAMBADA 上超过两个父模型，显示块级组合产生了非平凡协同而非简单继承。

## 7. 结论与论文定位

该实验首次在冻结的跨架构设置中给出强双指标结果：零新增训练参数、零额外推理开销的四块反事实组合，同时把强完整预算 AutoRound 的 PPL 降低 1.84%，并把六任务宏平均提高 3.05 个百分点。它还将完整 QDQ 的 PPL降低 2.34%，仅牺牲 0.34 个百分点宏平均。

这支持论文的核心机制链：

1. 重构锚点与行为候选携带互补量化状态；
2. 逐块反事实评估能识别非加性的跨层协同；
3. NLL 单调性与 FP 决策边界约束的 Pareto 交集可以防止无任务标签组合破坏；
4. 最终投影仍落在标准硬件量化模型集合内。

但该结果尚不能单独称为整个 W3A16 领域 SOTA：还需在相同模型和评测协议下补齐 GPTQ、AWQ、OmniQuant、TesseraQ 等直接基线，并在更大模型上验证。当前可以严格声称“在 Llama-3.1-8B 的完整预算 AutoRound 强基线上实现双指标支配”。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_pareto_bihcba_model_20260825.sh`
- 方法实现：`code/research_propagation/select_counterfactual_blocks.py`
- 结果目录：`code/research_propagation/results/llama31_8b_w3_full_budget_pareto_bihcba_20260825/`
- 前向/反向轨迹：`conditional_forward_selection.json`、`conditional_reverse_selection.json`
- 冻结规则：`frozen_direction_choice.json`
- Test PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

实验终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
