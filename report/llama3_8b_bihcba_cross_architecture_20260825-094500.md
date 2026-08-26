# Meta-Llama-3-8B W3 Bi-HCBA 跨架构完整验证报告

时间：2026-08-25 09:45:00 CST

## 1 实验目的

Qwen3-4B 上，双向反事实块认证（Bi-HCBA）能够在测试集打开前依据 WikiText-2 validation NLL 选择反向遍历，并同时改善 test PPL、六任务宏平均和 GSM8K flexible exact match。Qwen3-8B 的复现实验则出现不同结论：Bi-HCBA 降低 PPL，但六任务宏平均回退。本实验在 Meta-Llama-3-8B 上执行相同的候选生成、双向选择和冻结评测，用于判断该现象是 Qwen 系列的规模效应，还是语言建模风险与任务能力之间更普遍的目标错位。

本实验不做种子消融。所有方向和 checkpoint 均在 test 与六任务评测前冻结。

## 2 实验原理

锚点为已有的 Meta-Llama-3-8B QDQ-Trust W3 checkpoint。消费者候选沿用正式配方，只更新 rounding、clipping 与 scale，全部全精度权重保持冻结。前向 HCBA 按浅层到深层遍历，反向 HCBA 按深层到浅层遍历。每次提议只替换一个候选块，并在当前完整模型上计算 held-out NLL；只有 NLL 改善超过固定阈值时才接受。

在 Qwen3-8B 结果已知后、Llama test 评测开始前，预先登记了一个跨域方向一致性检查：若 WikiText-2 selection 与 C4 validation 对前向、反向给出相同排序，则选择共同偏好的方向；若排序冲突，则回退 QDQ-Trust 锚点。Llama 上两个文本域都选择反向模型，因此先冻结反向 checkpoint，再运行 WikiText-2 test PPL 与六任务。该规则只用于方向选择，不能被解释为任务准确率保证。

## 3 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B` |
| 量化格式 | integer W3A16，group size 128，对称量化 |
| QDQ 锚点 | `llama3_8b_base_w3_s42_cross_arch_20260822-2054/loq_qdq_weight_d010` |
| 校准数据 | Pile-10k，16×512，共 8,192 token |
| 量化训练 | 每块 30 iterations，batch size 2，SignSGD，cosine scheduler |
| 可训练范围 | rounding、clipping、scale；全精度权重冻结 |
| QDQ 约束 | anchor-normalized post-QDQ weight displacement，budget 0.10 |
| 消费者候选 | middle consumer projection，32 positions，anchor strength 0.05 |
| 选择数据 | WikiText-2 raw validation，32×2048，共 65,504 token |
| 跨域检查 | C4 validation 固定前 32×2048，共 65,504 token |
| PPL | WikiText-2 raw test，sequence length 2048，141 段 |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 测试工具 | lm-eval-harness；PPL 使用仓库 `evaluate_ppl.py` |
| 计算资源 | 单张 NVIDIA A100 80GB，所有实验顺序运行 |

消费者候选训练耗时 299.69 秒，峰值显存 7.77GB，峰值内存 14.63GB。前向和反向选择分别耗时 582.52 秒和 579.87 秒。

## 4 实验步骤

1. 复用既有 QDQ-Trust checkpoint 作为可靠锚点。
2. 按与 Qwen3-4B/8B 相同的正式预算训练完整消费者候选。
3. 在同一 WikiText-2 validation 子集上分别运行前向和反向 HCBA。
4. 在不访问 test 和六任务标签的条件下，比较两个方向的 WikiText-2 selection NLL 与 C4 PPL。
5. 两个文本域一致选择反向模型，冻结该 checkpoint。
6. 运行完整 WikiText-2 test PPL。
7. PPL 改善后，运行规定的六项完整 lm-eval 评测。
8. 将结果与同一 QDQ-Trust 锚点逐项比较，不把差异很小的宏平均写成能力提升。

## 5 双向选择结果

锚点的 selection NLL 为 2.036183。

| 方向 | 最终 selection NLL ↓ | 相对 selection PPL 改善 ↑ | 接受块数 | 接受集合 |
|---|---:|---:|---:|---|
| 前向 | 2.032018 | 0.4156% | 3 | [21, 28, 31] |
| **反向** | **2.031141** | **0.5029%** | 4 | [22, 28, 30, 31] |

两个方向只共享块 28 与 31。反向遍历接受块 22、30，却拒绝前向接受的块 21，说明条件集合与 Qwen3-4B/8B 均不同，Bi-HCBA 没有退化为固定层号规则。

## 6 跨域方向检查

| 模型 | WikiText-2 selection NLL ↓ | C4 validation PPL ↓ |
|---|---:|---:|
| QDQ-Trust 锚点 | 2.036183 | 12.6695 |
| 前向 HCBA | 2.032018 | 12.6630 |
| **反向 HCBA** | **2.031141** | **12.6445** |

WikiText-2 与 C4 均偏好反向方向，因此按照预先登记的规则选择反向 checkpoint。该一致性与 Qwen3-4B 相同，与 Qwen3-8B 的跨域方向冲突不同。

## 7 WikiText-2 test PPL

| 模型 | Test PPL ↓ | 相对 QDQ-Trust |
|---|---:|---:|
| QDQ-Trust 锚点 | 8.1407 | 基准 |
| **反向 Bi-HCBA** | **8.1076** | **-0.407%** |

选择集、C4 与 WikiText-2 test 三个语言建模指标方向一致。Bi-HCBA 的 PPL 改善能够跨到 Llama 架构，但幅度小于 Qwen3-8B。

## 8 六任务完整结果

| 任务 | QDQ-Trust 锚点 | 反向 Bi-HCBA | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | 47.53% | 47.53% | 0.00 |
| ARC-Easy | 73.65% | **74.41%** | +0.76 |
| HellaSwag | 73.91% | **74.11%** | +0.20 |
| LAMBADA | **69.03%** | 67.30% | -1.73 |
| PIQA | 77.53% | **77.91%** | +0.38 |
| WinoGrande | 70.72% | 70.72% | 0.00 |
| **宏平均** | **68.7274%** | 68.6625% | **-0.0649** |

反向模型三项提高、两项不变、一项下降。LAMBADA 的 1.73 个百分点回退抵消了其余收益，使宏平均下降 0.0649 个百分点。该差异很小，但方向仍为负，因此不能写成跨架构任务能力正结果。

## 9 跨模型汇总

| 模型 | Bi-HCBA 相对锚点的 Test PPL | 六任务宏平均变化 | 结论 |
|---|---:|---:|---|
| Qwen3-4B | -2.46% | +0.19 个百分点 | PPL 与任务平均同向改善 |
| Qwen3-8B | -2.72% | -0.47 个百分点 | PPL 改善，任务平均回退 |
| Meta-Llama-3-8B | -0.41% | -0.06 个百分点 | PPL 改善，任务平均近似持平但略降 |

Bi-HCBA 在三个模型上都降低 WikiText-2 test PPL，说明 held-out NLL 的块级条件选择具有稳定的同目标泛化。六任务只在 Qwen3-4B 上提高。跨模型证据不支持“Bi-HCBA 普遍改善通用任务能力”的表述。

## 10 结论

Meta-Llama-3-8B 结果补上了 Bi-HCBA 的跨架构验证，也改变了论文应采用的主张。第二阶段的可靠结论是：在三个 W3A16 模型上，双向完整模型反事实认证都能从整体较差的消费者候选中提取降低语言建模风险的块组合。它不是通用能力安全门。若部署目标是零样本任务平均准确率，必须使用任务匹配的独立验证风险，或者保留 QDQ-Trust 锚点；WikiText-2、C4 方向一致也不能保证六任务非退化。

因此后续论文应把 QDQ-Trust 作为跨模型主方法，把 Bi-HCBA 定位为目标条件化的组合优化器。Qwen3-4B 的完整正结果可以保留，Qwen3-8B 与 Llama 的混合结果必须进入主文，而非只放附录。

## 11 结果文件

- QDQ-Trust 锚点：`code/research_propagation/results/llama3_8b_base_w3_s42_cross_arch_20260822-2054/loq_qdq_weight_d010/`
- 消费者候选：`code/research_propagation/results/frontier_llama3_8b_w3_20260825/hierarchical_lens_qdq_d010/`
- 前向选择：`code/research_propagation/results/frontier_llama3_8b_w3_20260825/conditional_forward_selection.json`
- 反向选择：`code/research_propagation/results/frontier_llama3_8b_w3_20260825/conditional_reverse_selection.json`
- 反向 test PPL：`code/research_propagation/results/frontier_llama3_8b_w3_20260825/conditional_reverse_test_ppl.json`
- 六任务锚点：`code/research_propagation/results/six_task_llama3_8b_w3_cross_arch_s42_20260822/loq_qdq_alg_ext_llama3_8b_w3_s42.json`
- 六任务反向模型：`code/research_propagation/results/six_task_20260825_llama3_8b_bihcba/llama3_8b_bihcba.json`
- C4 指标：对应 checkpoint 下的 `ppl_c4_validation_32x2048.json`
