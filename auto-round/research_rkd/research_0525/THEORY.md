# 2026-05-25 理论推导：温度 tau 与 Dual-tau Rank-weighted Loss

## 1. 背景与动机

0519 在 Qwen3-8B W4 上得到：

| 指标 | MSE | Overlap+Head+Peak |
| --- | --- | --- |
| Probe overlap (tau=0.5) | 0.8768 | 0.9269 (+0.0501) |
| 六任务 lm-eval 均值 | 0.6744 | 0.6554 (-0.0190) |

Probe 重叠面积显著提升，但下游任务反而下降。根因之一是 **训练/评估/辅助项使用了不一致的温度**：

- 主 overlap：tau = 0.5
- head-focus / abnormal-peak：tau_h = tau_p = 0.35
- lm-eval 解码：等价于 tau -> 1 的 greedy/teacher-forced 行为

当 tau 变小时，softmax 更尖锐，overlap metric 对 top rank 更敏感，优化器会更 aggressively 地消除头部波峰；但这可能牺牲 tail 结构，并在更接近真实解码的温度下无法保持优势。

## 2. 重叠面积 metric 与温度的关系

设 FP 与量化 logits 为 z, z'，温度 tau 下的概率为：

$$p_i(\tau) = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}$$

FP 排序 pi 下，top-K + tail bucket 重叠面积：

$$O_K(\tau) = \sum_{i=1}^{K} \min(p_{\pi_i}(\tau), q_{\pi_i}(\tau)) + \min(tail_p(\tau), tail_q(\tau))$$

**命题（单调方向，直觉）**：在 q 固定、p 为 sharp 分布时，减小 tau 会降低 O_K，因为 head 质量更集中、min 操作对 rank 错位更 punishing。反之增大 tau 会 smooth 分布，tail bucket 贡献上升。

0519 预实验（Qwen3-8B，固定 checkpoint，扫描评估 tau）：

| 评估 tau | MSE overlap | 0519 overlap | 0519 - MSE |
| --- | --- | --- | --- |
| 0.25 | 0.9162 | 0.9498 | +0.0336 |
| 0.35 | 0.9015 | 0.9410 | +0.0395 |
| **0.50** | **0.8768** | **0.9269** | **+0.0501** |
| 0.65 | 0.8665 | 0.9119 | +0.0454 |
| 0.80 | 0.8671 | 0.9001 | +0.0330 |
| 1.00 | 0.8810 | 0.8902 | +0.0092 |

观察：

1. 0519 方法在所有 tau 上均高于 MSE，但 **优势在 tau=0.5 最大**，向 tau=1 收敛时差距缩小至 +0.009。
2. MSE 在 tau=0.25 最高，说明 MSE 量化模型的分布本身更“尖”；0519 进一步 sharpen 后在低 tau 评估时 overlap 更高，但可能已过拟合 metric。

因此，**仅调整训练 tau 到 0.65 并统一辅助项温度**，是有希望在不损失 probe 的前提下改善 downstream 的。

## 3. 0525 Loss 重设计

### 3.1 双温度带 overlap (Dual-band Overlap, DBO)

单温度无法同时强调 head fidelity 与 tail 稳定。引入 sharp / smooth 两带：

$$L_{DBO} = \beta \big(1 - O_K(\tau_s)\big) + (1-\beta) \big(1 - O_K(\tau_l)\big)$$

本轮：tau_s = 0.35，tau_l = 0.75，beta = 0.55。

- sharp 带：对齐 rank-1 邻域，继承 0519 head-focus 的作用但不再单独 re-normalize。
- smooth 带：约束 tail bucket，避免优化器只盯头部。

### 3.2 Rank-weighted overlap (RWO)

0519 对 top-K 各 rank 等权求 min，低概率 rank 的噪声与 head rank 等权。改为 FP 质量加权：

$$w_i = \frac{p_{\pi_i}}{\sum_{j=1}^{K} p_{\pi_j}}, \quad O_K^{RWO} = \sum_{i=1}^{K} w_i \min(p_{\pi_i}, q_{\pi_i}) + \min(tail_p, tail_q)$$

梯度集中在 FP 真正占质量的 token，减少长尾 rank 对 loss 的干扰。

### 3.3 辅助项温度对齐与降权

0519：gamma = eta = 0.2，tau_h = tau_p = 0.35。

0525 DTRW：gamma = 0.08，eta = 0.12，tau_h = tau_p = tau_s = 0.35，与 sharp 带一致，避免三温度梯度冲突。

### 3.4 完整目标

$$L = w_l \cdot \Big[ L_{DBO+RWO} + \gamma L_{head}(\tau_s) + \eta A_l(\tau_s) \Big]$$

w_l 仍来自 MSE baseline blockwise overlap 缺口；不使用 MSE regularization。

## 4. 实验对照

| 代号 | 描述 |
| --- | --- |
| MSE | 原始 hidden-state MSE（复用 0519 checkpoint） |
| overlap_0519 | tau=0.5, head=0.2, peak=0.2（复用 0519） |
| overlap_tau065 | tau=0.65 全项对齐，head=peak=0.1 |
| overlap_dual_tau_rw | DBO + RWO，0525 主方法 |

评估：probe overlap 固定 tau=0.5 / topk=64（与 0519 可比）；下游六任务同 0519。

## 5. 实现位置

- `auto_round/compressors/base.py`：`_compute_output_distribution_band_overlap`，支持 dual-tau 与 rank-weighted。
- `research_rkd/research_0518/scripts/quantize_with_objective.py`：CLI 参数
  `--output-distribution-secondary-temperature`
  `--output-distribution-dual-tau-weight`
  `--output-distribution-rank-weighted-overlap`
