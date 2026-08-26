# Per-Block LALR 实验收敛报告 2026-07-14

## 1. 报告结论

本轮按照 `docs/experiment_data_and_plan.md` 的安排，从 P0 到 P5 逐步执行并复核了 LALW / LALR 相关实验。最终结论是：

**LALR 机制有效，但当前版本不能作为论文主方法。**

原因很直接：P1 证明 LALR 确实能改变 checkpoint，P4-e 也在 smoke3 上找到一个局部有效配置；但 P5 补齐 BBH 和 TruthfulQA 后，完整 7-task 均值低于 ALS 和 LALW+ALS，P5 gate 失败。因此当前不应继续把 LALR 扩展为 ICLR 主贡献，也不应进入 P6 多 seed / 多模型 / 强 baseline 的主线扩展。

推荐写法：

- LALR 可以作为对原 LALW loss-scalar no-op 问题的机制修正。
- LALR 可以作为 negative result / appendix 消融，说明“层难度调 lr”在局部任务上有效，但跨任务不稳定。
- 论文主线应回到更稳定的 ALS / LOQ / Band-RKL，或另起新实验重新设计带任务约束、层级约束的新 LALR。

## 2. 关键背景

原论文思路里包含 LALW：用 layer difficulty 产生每层权重，再把中间层 hidden alignment loss 乘以该权重。问题在于当前 AutoRound 默认优化器近似 SignSGD，且 LALW 的 `alpha_weight` 是正标量。

在 SignSGD 下：

```text
sign(alpha * grad) = sign(grad), alpha > 0
```

所以正标量 loss weighting 不改变梯度方向，也不会改变无 momentum / 无 weight decay 的 SignSGD 更新轨迹。P0 通过源码审计、toy SignSGD 复现和真实 tiny checkpoint diff 共同确认：当前 loss-scalar LALW 是 no-op。

因此后续实验改为 LALR：不再把 layer difficulty 乘到 loss 上，而是把它作用到每层中间层优化 learning rate 上，让 SignSGD 的步长发生真实变化。

## 3. 实验路线概览

| 阶段 | 目的 | 结果 | 决策 |
|---|---|---|---|
| P0 | 验证原 LALW loss-scalar 是否有效 | no-op 成立 | 原 LALW 不能作为核心贡献 |
| P1 | 实现 LALR 并验证是否改变 checkpoint | tiny diff 非零 | LALR 机制有效，进入正式实验 |
| P2 | 单独跑 `lalr_arabic` | smoke3 均值 0.5782 | 低于 ALS / LALW+ALS，不足 |
| P3 | 跑 `lalr_als_arabic` 默认 clip `[0.25,4.0]` | smoke3 均值 0.5826 | 仍不足，需缩放消融 |
| P4 | 扫 LALR 缩放策略 | P4-e rho_mix 0.5 最好，smoke3 0.5899 | 通过 smoke gate，进入 P5 |
| P5 | 完整 7-task 验证 P4-e | 7-task 均值 0.6404，低于 ALS / LALW+ALS | P5 gate 失败，不进入 P6 |

## 4. P0：原 LALW no-op 结论

### 4.1 审计对象

核心路径：

| 文件 | 作用 |
|---|---|
| `code/research_rkd/research_0612/scripts/quantize_adaptive.py` | LALW / ALS / LALR 实验脚本 |
| `code/auto_round/` | AutoRound 本地源码 |
| `code/research_rkd/research_0612/results/weight_distribution_analysis.json` | layer difficulty 与 `alpha_weight` 来源 |

### 4.2 证据

toy SignSGD 显示，`alpha=1.0` 与 `alpha=7.0` 在无 weight decay、无 momentum 的 SignSGD 下更新轨迹一致。

真实 tiny checkpoint diff 结果：

| 对比 | 结果 |
|---|---:|
| tensors total | 903 |
| tensors equal | 903 |
| max abs diff | 0.0 |
| total different elements | 0 |

### 4.3 P0 决策

原 LALW loss-scalar 不能作为论文主贡献。即使历史 `lalw_als_arabic` 数值看起来不错，也不能把收益叙事归因到 loss-scalar LALW；更可能来自 ALS 或其它实现差异。

## 5. P1：LALR 机制验证

LALR 把 `alpha_weight` 从 loss scalar 改成 learning-rate scalar。实现后做 tiny checkpoint diff：

| 对比 | 结果 |
|---|---:|
| tensors total | 903 |
| tensors equal | 791 |
| tensors different | 112 |
| total different elements | 164,072,128 |

P1 说明 LALR 不再是 no-op，它能真实改变优化轨迹和 checkpoint。

同时新增/验证的代码与测试：

| 类型 | 路径 |
|---|---|
| LALR 实现 | `code/research_rkd/research_0612/scripts/quantize_adaptive.py` |
| LALR 单测 | `code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py` |

验证：

```text
5 passed, 2 warnings
```

## 6. P2-P4：LALR smoke3 搜索

smoke3 任务为：

```text
mmlu,arc_challenge,mathqa
```

### 6.1 主要 smoke3 结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 mean |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| raw `[0.25,2.0]` | - | - | - | 0.5820 |
| sqrt `[0.5,2.0]` | - | - | - | 0.5824 |
| rho_mix 0.25 `[0.5,2.0]` | 0.7174 | 0.5555 | 0.4744 | 0.5824 |
| rho_mix 0.5 `[0.5,2.0]` | 0.7196 | 0.5751 | 0.4750 | 0.5899 |

### 6.2 P4-e 候选

P4-e 配置：

```text
mode = lalr_als
scale_mode = rho_mix
rho = 0.5
clip = [0.5, 2.0]
actual scale range = [0.75, 1.50]
calibration = Arabic
```

P4-e 是唯一通过 smoke gate 的 LALR 配置：

| 对比 | delta |
|---|---:|
| vs `als_arabic` smoke3 | +0.0011 |
| vs `lalw_als_arabic` smoke3 | +0.0046 |

但这个收益主要来自 ARC-C，MathQA 仍偏弱。因此 P4-e 只能进入 P5，不足以直接支持主 claim。

## 7. P5：完整 7-task 验证

完整任务：

```text
agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa
```

### 7.1 评测环境修复

P5 过程中遇到两个环境问题：

| 问题 | 处理 |
|---|---|
| BBH 卡在 Hugging Face xet/CAS 下载 | 使用 `HF_HUB_DISABLE_XET=1`、`HF_HUB_ENABLE_HF_TRANSFER=0` 和独立 cache 目录重跑 |
| TruthfulQA `truthful_qa` URI 失效 | 新增 repo-local lm-eval override，将数据源改为 `truthfulqa/truthful_qa` |

新增评测支持：

| 文件 | 作用 |
|---|---|
| `code/research_rkd/research_0518/scripts/evaluate_full_tasks.py` | 新增 `--lm-eval-include-path` |
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/truthfulqa_mc1.yaml` | repo-local TruthfulQA mc1 override |
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/truthfulqa_mc2.yaml` | repo-local TruthfulQA mc2 override |
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/utils.py` | `process_results_mc2` |

### 7.2 P5 单项结果

| 任务 | score |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| BBH | 0.7431 |
| TruthfulQA | 0.5431 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 7-task mean | 0.6404 |

### 7.3 完整 7-task 对比

| 方法 | 7-task mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6544 | -0.0141 |
| W4-MSE Arabic | 0.6384 | +0.0020 |
| LOQ Arabic | 0.6336 | +0.0067 |
| LALW Arabic | 0.6384 | +0.0020 |
| ALS Arabic | 0.6428 | -0.0025 |
| LALW+ALS Arabic | 0.6450 | -0.0046 |
| LALR+ALS rho_mix 0.5 | 0.6404 | 0.0000 |

### 7.4 关键负项

BBH：

| 方法 | BBH |
|---|---:|
| FP | 0.7963 |
| W4-MSE Arabic | 0.7692 |
| LOQ Arabic | 0.7564 |
| LALW Arabic | 0.7667 |
| ALS Arabic | 0.7669 |
| LALW+ALS Arabic | 0.7784 |
| LALR+ALS rho_mix 0.5 | 0.7431 |

TruthfulQA：

| 方法 | TruthfulQA |
|---|---:|
| FP | 0.5442 |
| W4-MSE Arabic | 0.5435 |
| LOQ Arabic | 0.5364 |
| LALW Arabic | 0.5325 |
| ALS Arabic | 0.5461 |
| LALW+ALS Arabic | 0.5465 |
| LALR+ALS rho_mix 0.5 | 0.5431 |

BBH 是最主要负项。TruthfulQA 也弱于 ALS / LALW+ALS。P4 smoke3 没覆盖这两个负向任务，所以 smoke3 过关不能外推为完整任务集稳定收益。

## 8. P5 Gate 决策

P5 gate 失败。

| 判断项 | 结果 |
|---|---|
| 是否超过 ALS | 否，低 0.0025 |
| 是否超过 LALW+ALS | 否，低 0.0046 |
| 是否超过 W4-MSE / LOQ / LALW | 是，但幅度不足 |
| 是否进入 P6 多 seed / 多模型扩展 | 否 |
| 是否适合作为 ICLR 主方法 | 否 |

失败原因：

1. P4-e 的收益主要来自 ARC-C，任务覆盖不充分。
2. 补入 TruthfulQA 后优势已接近消失。
3. 补入 BBH 后完整 7-task 低于 ALS 和 LALW+ALS。
4. LALR 虽然机制有效，但当前缩放规则没有稳定提升跨任务能力。

## 9. 论文层面的判断

### 9.1 不能这样写

不建议把当前 LALR 写成主方法，例如：

```text
We propose LALR as the main contribution and show consistent improvements over ALS / LALW+ALS.
```

这个说法与 P5 完整结果冲突。

### 9.2 可以这样写

更稳妥的写法是：

```text
We identify that the original loss-scalar LALW is ineffective under SignSGD-style optimization. We then test a learning-rate based correction, LALR, which is mechanistically effective and improves selected smoke tasks, but does not consistently improve the full evaluation suite. This negative result motivates more constrained or task-aware layer adaptation.
```

中文表述：

```text
我们发现原始 loss-scalar LALW 在 SignSGD 优化路径下实际不会改变更新方向。为修正这一点，我们实现并验证了 learning-rate 形式的 LALR。LALR 能真实改变 checkpoint，并在部分任务上带来收益，但完整 7-task 结果显示其跨任务稳定性不足，因此当前不作为主方法，而作为机制分析与负结果保留。
```

## 10. 后续建议

### 10.1 短期

论文当前不应围绕 LALR 主线继续扩展。建议把 LALR 降级为：

- Motivation 里的一段机制诊断；
- Appendix 里的 no-op 审计与 LALR 修正消融；
- Negative result，说明 naive layer-difficulty-to-lr 并不稳定。

### 10.2 中期

如果继续做方法，应优先考虑：

| 方向 | 理由 |
|---|---|
| ALS / LOQ / Band-RKL 主线 | 当前比 LALR 更稳定，更容易形成可 defend 的论文叙事 |
| 任务感知 LALR | 当前 LALR 对 ARC-C 有收益，但 BBH/TruthfulQA 下降，说明可能需要任务或能力维度约束 |
| layer group constrained LALR | 避免所有层都按同一 difficulty scalar 变化，减少对推理任务的破坏 |
| LALR 作为 calibration-aware ablation | 用来解释哪些 calibration 信号会过拟合 smoke3 |

### 10.3 是否继续 P6

本轮不建议继续原计划 P6。P6 是多 seed / 多模型 / 强 baseline 扩展，前提是 P5 完整 7-task 通过 gate。当前 P5 已失败，继续 P6 会消耗大量算力但大概率无法支持主 claim。

如果要启动新的 P6，应先定义新方法或新约束，而不是直接扩大当前 LALR。

## 11. 主要产物

| 产物 | 路径 |
|---|---|
| 完整执行日志 | `docs/experiment_execution_log.md` |
| 实验总记录 | `docs/ALL_EXPERIMENTS_COMPLETE.md` |
| 实验计划与状态 | `docs/experiment_data_and_plan.md` |
| idea 状态 | `docs/ideas_log.md` |
| 功能清单 | `docs/func_list.md` |
| TruthfulQA bug 修复记录 | `docs/debug_list.md` |
| 6-task no-TruthfulQA eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.6task_no_truthfulqa.json` |
| 6-task no-TruthfulQA comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_6task_no_truthfulqa_comparison.json` |
| 7-task merged eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.7task_merged.json` |
| 7-task merged comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_7task_merged_comparison.json` |

## 12. 最终判断

本轮 P0-P5 已经完成闭环。

最终判断：

```text
LALR is mechanistically valid but experimentally insufficient as the main ICLR contribution in the current form.
```

对应中文：

```text
LALR 机制上成立，但当前实验结果不足以支撑其作为 ICLR 主贡献。
```

下一步应停止当前 LALR 主线扩展，把已有结果整理为机制诊断与负结果，并把论文主方法转向更稳定的 ALS / LOQ / Band-RKL 组合，或重新提出带约束的新 LALR 再另行设计实验。
