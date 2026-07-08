# 稳定化 RKL 与 BBH 专项 Loss — 实验报告

## 实验设置

| 项 | 值 |
|---|---|
| 环境 | calib_bench |
| GPU | 0：Qwen3-8B 评测（优先 MSE+CH / MSE+RCA）；Qwen3.5-9B 暂缓 |
| 校准 | pile-10k；W4A16；iters=200；τ=0.65；top-K=64 |
| W4-MSE | 与历史实验相同 checkpoint（symlink）；**十任务评测复用，不重复跑** |

## 量化 checkpoint 状态

### qwen3_8b


| 校准方法 | checkpoint |
|---|---|
| W4-MSE | ✓ |
| T-RKL | ✓ |
| CH-RKL | ✓ |
| MSE+CH | ✓ |
| MSE+RCA | ✓ |

## 实验进度与缺口

**评测全量完成**：否（见下表）。详细清单见 [GAPS.md](./GAPS.md)。

| 方法 | 完成度 | 状态 | 待跑任务 |
|---|---|---|---|
| W4-MSE | 10/10 | 完成（复用 exp2） | — |
| MSE+CH | 3/10 | 进行中 | bbh、truthfulqa_mc2、arc_challenge、winogrande、hellaswag、piqa、mathqa |
| MSE+RCA | 3/10 | 进行中 | bbh、truthfulqa_mc2、arc_challenge、winogrande、hellaswag、piqa、mathqa |
| CH-RKL | 3/10 | 进行中 | bbh、truthfulqa_mc2、arc_challenge、winogrande、hellaswag、piqa、mathqa |
| T-RKL | 1/10 | 进行中 | mmlu、gsm8k、bbh、truthfulqa_mc2、arc_challenge、winogrande、hellaswag、piqa、mathqa |
| Naive-RKL | 10/10 | 完成（复用 exp2） | — |

**说明**：MSE+CH / MSE+RCA / CH-RKL 均停在 BBH 前（已完成 agieval、mmlu、gsm8k）。续跑：`MAX_PARALLEL=2 CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval_parallel_gpu.sh 0 qwen3_8b`。

> **注意**：CH-RKL 当前 partial 中 GSM8K=0，全量跑完后需核对是否为评测异常。


## 实验方法与对照说明

下表「方法」列均为 **W4A16 权重量化目标**（校准 pile-10k，iters=200，τ=0.65，top-K=64）。
除特别标注外，均为本轮重新量化；评测为相同十项 lm-eval 任务。

| 表中名称 | 校准损失 / 含义 | 角色 |
|---|---|---|
| **FP** | 无量化 | 精度上界 |
| **W4-MSE** | 纯 MSE（hidden 对齐） | **主基线**；checkpoint 与历史实验相同（symlink），**复用**既有完整 lm-eval，本轮不再评测 |
| **Naive-RKL** | 朴素 top-K RKL：$\sum_i q_i\log(q_i/p_i)$，top-K **未**重归一化、无 tail bucket、$p$ 硬 clip、**无** MSE 项 | **失败对照**（历史实验已验证崩溃） |
| **T-RKL** | Truncated Renormalized RKL：top-K + tail 重归一化后在单纯形上算 KL | 纯分布目标（稳定化 RKL v1） |
| **CH-RKL** | Capped Hallucination RKL：仅 $q_i>p_i$ 惩罚，$\log(q/p')$ 截断至 4，$p'=\max(p,\eta p_{\max})$ | 纯分布目标（有界幻觉惩罚） |
| **MSE+CH** | $L_{\mathrm{MSE}} + 0.05\,L_{\mathrm{CH}}$ | 混合：MSE 锚定 + 小权重 CH |
| **MSE+RCA** | $L_{\mathrm{MSE}} + 0.08\,L_{\mathrm{RCA}}$（后部 ramp + FP 熵加权的 band overlap） | 混合：**面向 BBH/长链推理** |

公式与动机见 [THEORY.md](./THEORY.md)。

### qwen3_8b 评测进度

| 方法 | 完成度 | 状态 |
|---|---|---|
| W4-MSE | 10/10 | 完成 |
| MSE+CH | 3/10 | 进行中 |
| MSE+RCA | 3/10 | 进行中 |
| CH-RKL | 3/10 | 进行中 |
| T-RKL | 1/10 | 进行中 |
| Naive-RKL | 10/10 | 完成 |

## qwen3_8b 评测

| 方法 | 完成度 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | winogrande | hellaswag | piqa | mathqa | **均值†** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP | 10/10 | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.6811 | 0.7496 | 0.7644 | 0.4948 | **0.6776** |
| W4-MSE | 10/10‡ | 0.5455 | 0.7230 | 0.8848 | 0.7807 | 0.5401 | 0.5623 | 0.6985 | 0.7378 | 0.7633 | 0.4821 | **0.6718** |
| T-RKL | 1/10 | 0.5370 | — | — | — | — | — | — | — | — | — | *0.5370* |
| CH-RKL | 3/10 | 0.2500 | 0.2564 | 0.0000 | — | — | — | — | — | — | — | *0.1688* |
| MSE+CH | 3/10 | 0.5460 | 0.7178 | 0.8628 | — | — | — | — | — | — | — | *0.7088* |
| MSE+RCA | 3/10 | 0.5489 | 0.7185 | 0.8817 | — | — | — | — | — | — | — | *0.7164* |
| Naive-RKL | 10/10‡ | 0.3463 | 0.6016 | 0.0227 | 0.0003 | 0.4971 | 0.4002 | 0.6148 | 0.5018 | 0.6719 | 0.3481 | **0.4005** |

† 均值仅对**已完成**任务算术平均。带 * 的行为部分任务均值。 ‡ **W4-MSE**（symlink 同权重）与 **Naive-RKL** 复用既有十任务完整评测，本轮不重复跑。
### 相对 W4-MSE（已完成任务）

| 方法 | Δ mean | BBH | GSM8K | 备注 |
|---|---|---|---|---|
| T-RKL | -0.1348 | +nan | +nan | 仅 1/10 任务 |
| CH-RKL | -0.5030 | +nan | -0.8848 | 仅 3/10 任务 |
| MSE+CH | +0.0370 | +nan | -0.0220 | 仅 3/10 任务 |
| MSE+RCA | +0.0446 | +nan | -0.0030 | 仅 3/10 任务 |
| Naive-RKL | -0.2713 | -0.7804 | -0.8620 | 全任务 |

## Naive-RKL 失效分析（Qwen3-8B）

本节基于 **exp2 全量十任务 lm-eval**（与本轮 **W4-MSE** / **Naive-RKL** 复用同一 checkpoint），说明朴素 top-K RKL 在校准阶段看似在优化分布，却在下游出现**量级悬殊**的精度坍塌。
理论动机与四类结构性缺陷见 [THEORY.md §1](./THEORY.md#1-0601-朴素-rkl-失败的根本原因)。

### 现象：十任务均值与推理类任务近乎归零

| 指标 | FP | W4-MSE | Naive-RKL | Naive-RKL − W4-MSE |
|---|---|---|---|---|
| **十任务均值** | 0.6776 | **0.6718** | **0.4005** | **-0.2713** |
| 相对 W4-MSE | — | 基线 | — | **−40%**（均值） |

- **多步推理**：BBH **0.0003**（W4-MSE **0.7807**，Δ **-0.7804**）— CoT 子任务几乎全军覆没。
- **数学生成**：GSM8K **0.0227**（W4-MSE **0.8848**，Δ **-0.8620**）。
- **知识/常识**：MMLU、HellaSwag 等亦明显低于 MSE，与 $q\gg p$ 的分布错位一致（见下文 $p$/$q$ 图）。

跌幅最大的四项任务（Naive-RKL − W4-MSE）：

| 任务 | W4-MSE | Naive-RKL | Δ |
|---|---|---|---|
| GSM8K | 0.8848 | 0.0227 | **-0.8620** |
| BBH | 0.7807 | 0.0003 | **-0.7804** |
| HellaSwag | 0.7378 | 0.5018 | **-0.2360** |
| AGIEval | 0.5455 | 0.3463 | **-0.1992** |

### 图表：FP 教师 $p$ 与量化学生 $q$ 的差异（非 benchmark 柱状图）

在 **τ=0.65、top-K=64**（与本轮校准一致）下，对 probe prompt 取**下一 token** 分布：按 FP 概率排序取 top-K，比较 **W4-MSE** 与 **Naive-RKL** 量化权重的 $q_i$ 相对 $p_i$。数据来自 exp2 同款 checkpoint 的前向探测（`plot_rkl_qp_analysis.py`）。

**图 1** — 同一 prompt 上 FP 排序的 $p$ 与 $q$ 曲线（对数纵轴）：RKL 在 FP 尾部 rank 上抬高 $q$，形成「幻觉质量」

![p vs q by rank](figures/qwen3_8b_qp_rank_curves.png)

**图 2** — 逐 rank 的 $\log(q/p)$（朴素 RKL 使用 $p\geq 10^{-8}$ clip）：RKL 在多个 rank 上远超 CH 上限 4，对应无界梯度区

![log ratio by rank](figures/qwen3_8b_qp_log_ratio_by_rank.png)

**图 3** — 所有 probe 上 $q>p$ 的 top-K 点：RKL 更远离对角线（$q\gg p$）

![scatter p q](figures/qwen3_8b_qp_scatter_hallucination.png)

**图 4** — top-K **未重归一化**：$\sum_{i\in K}p_i$ 与 $\sum_{i\in K}q_i$ 及 tail 质量；朴素 RKL 不在单纯形上算 KL

![topk tail mass](figures/qwen3_8b_qp_topk_tail_mass.png)

**图 5** — 仅 $q_i>p_i$ 的 $\log(q/p)$ 分布：RKL 的长尾更极端

![hallucination log ratio hist](figures/qwen3_8b_qp_halluc_logratio_hist.png)

**图 6** — 最差幻觉 token：真实 $p_i\sim 10^{-12}$ 时 clip 把 $\log(q/p)$ 抬到 $\mathcal{O}(10)$ 量级

![worst token clip](figures/qwen3_8b_qp_worst_hallucination.png)

探测汇总（prompt=reasoning_chain）：

- Naive-RKL 最大 $\log(q/p)$ ≈ **10.1**；W4-MSE ≈ **3.4**
- 同一 top-K 上朴素 RKL 目标贡献 $\sum q\log(q/p)$：RKL 量化 **-0.22** vs MSE **0.00**
- $q>p$ 超额质量（幻觉）：RKL **0.0023** vs MSE **0.0024**

### 机制：校准目标与下游指标的错配

朴素 RKL 在实现上等价于对 **未重归一化的 top-K 质量** 做 $\sum_i q_i\log(q_i/p_i)$，且 $p_i$ 硬 clip、无 tail bucket、**无 MSE 锚定**。这会在优化中产生四类可观测后果：

| 校准阶段问题 | 与下游现象的对应 |
|---|---|
| top-K 上和 $\ll 1$，不是单纯形上的 KL | 梯度语义偏离「整体分布对齐」，不同层可学到相互矛盾的缩放 |
| 忽略 tail / overlap 约束的质量 | 长尾 token 上量化可「幻觉」高概率，破坏长链条件分布 |
| $p_i\to 10^{-8}$ clip 导致无界 $\log(q/p)$ | 优化倾向于压制极端比率而非对齐 FP 流形；BBH/GSM8K 对误差累积最敏感 |
| 纯分布、无 hidden MSE | hidden 几何整体偏离 FP，常识题（MMLU/HellaSwag）同步变差 |

因此：**训练 loss 可下降，但十任务均值从 ~0.67 崩到 ~0.40 是目标函数设计问题，而非评测偶然波动。**
本轮 **T-RKL / CH-RKL / MSE+CH / MSE+RCA** 即针对上述缺陷做重归一化、有界幻觉惩罚与 MSE 锚定（见方法表）。

> 说明：新 loss 的十任务全量对比待评测完成后写入「结论与讨论」最终排序；本节仅固化 **Naive-RKL 失败对照** 的定量证据。

## qwen35_9b

本轮实验暂缓。


## 结论与讨论

> **实验尚未结束**：本轮新 loss（MSE+CH / MSE+RCA / CH-RKL / T-RKL）的十任务 lm-eval 未全部完成，下文含可确认的阶段性结论，**不能**作为最终方法排序依据。

### 1. Naive-RKL 失败对照得到验证

- **Naive-RKL** 十任务均值 **0.4005**，相对 **W4-MSE** **0.6718**（Δ -0.2713）。
- BBH **0.0003**，GSM8K **0.0227** — 多步推理近乎失效。
- 分任务曲线与机制拆解见上文 **[Naive-RKL 失效分析](#naive-rkl-失效分析qwen3-8b)**。

### 2. 新 loss 的量化训练稳定性


| 目标 | Qwen3-8B 量化 | 训练日志特征 |
|---|---|---|

| T-RKL / CH-RKL | 已完成 | 各 block loss 收敛至 ~0.03–0.2，无爆炸 |

| MSE+CH / MSE+RCA | 已完成 | 深层偶发初值 >10，迭代后回落；末层 total loss 略高 |


### 3. 下游评测（进行中 / 部分结果）


- **MSE+CH**：已完成 **3/10** 项（部分均值 *0.7088*，不可与全量基线直接比）。

- **MSE+RCA**：已完成 **3/10** 项（部分均值 *0.7164*，不可与全量基线直接比）。

- **CH-RKL**：已完成 **3/10** 项（部分均值 *0.1688*，不可与全量基线直接比）。

- **T-RKL**：已完成 **1/10** 项（部分均值 *0.5370*，不可与全量基线直接比）。

### 4. 待全量评测后判定


| 判据 | 预期 |
|---|---|

| 稳定性 | 新 loss 训练无 NaN；下游 mean ≥ MSE − 0.02 |

| vs Naive-RKL | 显著优于 ~0.40 崩溃线 |

| BBH（RCA 专项） | MSE+RCA 的 BBH Δ 优于 W4-MSE |

| 最佳方法 | 预期 **MSE+CH** 或 **W4-MSE** |


### 5. Qwen3.5-9B

本轮暂缓，未纳入下表结论。


## 复现命令

```bash
cd /data01/home/chenzx/project/auto-round
# Qwen3-8B 并行续评（单卡多进程，默认留 15GB 显存）
CUDA_VISIBLE_DEVICES=0 bash research_rkd/research_0602/scripts/run_eval_parallel_gpu.sh 0 qwen3_8b
# 单进程顺序（显存紧时）：run_eval_sequential.sh
# 或
bash research_rkd/research_0602/scripts/run_resume_all.sh
```

