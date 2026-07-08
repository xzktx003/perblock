# 2026-05-25 温度系数 tau 调整与 Loss 重设计实验报告

## 核心结论

0519 实验表明：在 tau=0.5 下，Overlap+Head+Peak 目标能在 probe 上显著抬高重叠面积（Qwen3-8B +0.0501），但六任务 lm-eval 均值反而低于 MSE（-0.0190）。这说明**训练温度、辅助项温度与评估 metric 温度之间存在错配**：主 overlap 在 tau=0.5 时尚未充分聚焦头部，而 head-focus / abnormal-peak 又在 tau_h=0.35 上施加更尖锐梯度，导致优化方向与最终 metric 不完全一致。

本轮做两件事：

1. **tau 敏感性分析**：在固定 checkpoint 上扫描评估温度，找出 overlap metric 对 tau 的响应曲线；
2. **Loss 重设计（Dual-tau + Rank-weighted, DTRW）**：主 overlap 改为双温度带加权，并引入 rank-weighted 重叠，使前排 token 贡献与 FP 质量成正比。

对照组包括：MSE、0519 基线（tau=0.5）、单温度 tau=0.65（辅助项温度对齐）、以及新 DTRW 目标。

## 0519 问题回顾与 tau 的作用

温度 tau 控制 softmax 的锐度。对 logits z，有

$$p_i(tau) = \frac{e^{z_i/tau}}{\sum_j e^{z_j/tau}}$$

当 tau 减小时，分布更尖锐，overlap metric 对 top-1/top-k 的 rank 变化更敏感；当 tau 增大时，tail bucket 质量上升，metric 对长尾更宽容。
0519 使用 tau=0.5 作为主温度，但 head-focus 与 abnormal-peak 使用 tau_h=tau_p=0.35，形成**三温度梯度场**：

- 主 overlap 在 tau=0.5 上优化整体面积；
- head-focus 在 tau=0.35 上重新归一化前排 token，放大头部错位；
- peak 惩罚在 tau=0.35 上扫描量化尖峰。

这解释了 Qwen3-8B 上 probe overlap 提升但 downstream 下降的现象：模型被推向在更尖锐温度下匹配 FP，而 lm-eval 使用的是更接近 tau→1 的隐式解码行为。

## 0525 Loss 重设计

### 1. 双温度带 overlap（Dual-band Overlap, DBO）

引入两个训练温度 tau_s < tau_l，分别捕捉头部 fidelity 与尾部稳定性：

$$O_l(tau) = \sum_{i=1}^{K} min(p_{l,\pi_i}(tau), q_{l,\pi_i}(tau)) + min(tail_p(tau), tail_q(tau))$$

$$L_{DBO} = \beta \cdot (1 - O_l(tau_s)) + (1-\beta) \cdot (1 - O_l(tau_l))$$

本轮取 tau_s=0.35，tau_l=0.75，beta=0.55。直观上，sharp band 负责 rank-1 邻域，smooth band 防止 tail bucket 被忽视。

### 2. Rank-weighted overlap（RWO）

0519 的 min 求和对每个 rank 等权，尾部 rank 的微小波动与头部 rank 贡献相同。RWO 用 FP top-k 质量作权重：

$$w_i = \frac{p_{l,\pi_i}}{\sum_{j=1}^{K} p_{l,\pi_j}}, \quad O_l^{RWO} = \sum_{i=1}^{K} w_i \cdot min(p_{l,\pi_i}, q_{l,\pi_i}) + min(tail_p, tail_q)$$

这使梯度更集中在 FP 真正占质量的 token 上，减少低概率 rank 的噪声干扰。

### 3. 温度对齐的辅助项

DTRW 配置下，head-focus 与 abnormal-peak 的温度均对齐到 tau_s=0.35，权重降为 gamma=0.08、eta=0.12（0519 为 0.2/0.2），避免辅助项压倒主 DBO 项。

### 4. 单温度对照 tau=0.65

作为消融，将所有项统一到 tau=0.65，检验**仅提高主温度并弱化辅助冲突**是否就能改善 metric，而不引入 DBO/RWO。

### 最终目标函数

$$L = w_l \cdot \Big[ L_{DBO+RWO} + \gamma L_{head}(tau_s) + \eta A_l(tau_s) \Big]$$

其中 w_l 仍来自 MSE baseline 的 blockwise overlap 缺口加权；不使用 MSE regularization。

## 实验设置

- 环境：calib_bench，GPU 0
- 模型：/data01/datasets/Qwen3-8B；/data01/datasets/Qwen3.5-9B
- bit：W4
- 下游任务（同 0519）：AGIEval, MMLU, GSM8K, BBH, TruthfulQA MC2, ARC Challenge
- AutoRound：group_size=128，seqlen=512，nsamples=128，iters=200，batch_size=8
- 评估 metric 温度：tau=0.5，topk=64（与 0519 对齐，保证 probe 可比）
- tau 扫描网格：[0.25, 0.35, 0.5, 0.65, 0.8, 1.0]

### 各目标配置

| 目标 | 主 tau | 次 tau | Rank-weighted | head-focus | abnormal-peak |
| --- | --- | --- | --- | --- | --- |
| MSE | mse | - | - | - | - |
| Overlap+Head+Peak (0519) | tau=0.5 | tau2=- | RWO=N | head=0.2 | peak=0.2 |
| Overlap tau=0.65 | tau=0.65 | tau2=- | RWO=N | head=0.1 | peak=0.1 |
| Dual-tau + Rank-weighted | tau=0.35 | tau2=0.75 | RWO=Y | head=0.08 | peak=0.12 |
## 实验进度（快照）

- 更新时间：2026-05-25T19:45:00+08:00
- 状态：**running**
- 主日志：`research_rkd/research_0525/logs/qwen3_8b_w4_20260525_094241.log`
- 备份包：`backup/snapshot_20260525_1945.tar.gz`

| 模型 | 量化 | Probe | tau 扫描 | lm-eval 进度 |
| --- | --- | --- | --- | --- |
| Qwen3-8B | 完成 | 完成 | 完成 | fp 6/6；mse 6/6；overlap_0519 0/6；overlap_tau065 0/6；overlap_dual_tau_rw 0/6 |
| Qwen3.5-9B | 待补 | 待补 | 待补 | 待补 |

说明：Qwen3-8B 仍在 eval；0519 方法 BBH generate 约 45%。完成后还有 tau065、DTRW 两列 + Qwen3.5-9B 全流程。粗估总剩余 ~20-25h。


## 图表分析

### Qwen3-8B

#### tau 敏感性曲线

![Qwen3-8B tau sensitivity](results/qwen3_8b/bit4/tau_sensitivity.png)

该图在**固定 checkpoint** 上扫描评估温度，不重新训练。曲线峰值对应的 tau 即为 metric 意义下最匹配该模型的温度。
若 MSE 曲线在 tau=0.5 已接近饱和，而 overlap 方法在更高 tau 才达到峰值，说明 0519 训练温度偏低。

#### 平均 overlap 对比（tau=0.5 评估）

![Qwen3-8B average overlap](figures/qwen3_8b/bit4/average_overlap.png)

![Qwen3-8B objective summary](figures/qwen3_8b/bit4/objective_overlap_summary.png)

| 方法 | tau=0.25 | tau=0.35 | tau=0.5 | tau=0.65 | tau=0.8 | tau=1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| w4_mse | 0.9162 | 0.9015 | 0.8768 | 0.8665 | 0.8671 | 0.8810 |
| w4_overlap_0519 | 0.9498 | 0.9410 | 0.9269 | 0.9119 | 0.9001 | 0.8902 |
| w4_overlap_tau065 | 0.9598 | 0.9476 | 0.9228 | 0.9060 | 0.8987 | 0.8973 |
| w4_overlap_dual_tau_rw | 0.9175 | 0.8862 | 0.8570 | 0.8484 | 0.8482 | 0.8495 |

### Qwen3.5-9B：实验进行中

## Probe overlap 摘要（评估 tau=0.5）

| 模型 | MSE | 0519 | tau=0.65 | DTRW | 最佳Δ vs MSE |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.8768 | 0.9269 | 0.9228 | 0.8570 | 0.0501 |

## 下游任务结果

### Qwen3-8B W4

| 数据集 | FP | MSE | 0519 | tau=0.65 | DTRW |
| --- | --- | --- | --- | --- | --- |
| AGIEval | 0.5682 | 0.5573 | 待补 | 待补 | 待补 |
| MMLU | 0.7295 | 0.7213 | 待补 | 待补 | 待补 |
| GSM8K | 0.8764 | 0.8749 | 待补 | 待补 | 待补 |
| BBH | 0.7968 | 0.7805 | 待补 | 待补 | 待补 |
| TruthfulQA MC2 | 0.5441 | 0.5419 | 待补 | 待补 | 待补 |
| ARC Challenge | 0.5640 | 0.5734 | 待补 | 待补 | 待补 |

六任务平均：MSE 0.6749，Overlap+Head+Peak (0519) 待补，Overlap tau=0.65 待补，Dual-tau + Rank-weighted 待补。

### Qwen3.5-9B W4

实验进行中。

## 分析与结论

### Qwen3-8B

- Probe overlap (tau=0.5)：MSE 0.8768；0519 0.9269；tau=0.65 0.9228；DTRW 0.8570。
- tau=0.65 训练在 probe 上相对 0519 -0.0041，相对 MSE +0.0460。
- 评估 tau=1.0 时：MSE 0.8810；0519 0.8902 (Δ +0.0092)；tau=0.65 0.8973 (Δ +0.0163)。
- 下游 0519：评测未完成。
- 下游 tau=0.65：评测未完成。
- 下游 DTRW：评测未完成。

### 跨模型总结

1. **tau 对齐假设**：若 tau=0.65 在高评估温度 (tau=1.0) 下相对 MSE 的优势大于 0519，且 downstream 相对 MSE 的均值差优于 0519 的 -0.019，则单温度提高是有效方向。
2. **DTRW**：若 probe 低于 MSE 且 downstream 无改善，说明当前 beta=0.55 + RWO 组合过约束，应降低 rank-weight 强度或只做 DBO 不做 RWO。
3. **Probe vs Downstream**：probe overlap 提升不自动转化为 lm-eval 收益；应以六任务均值 + 相对 MSE 胜负作为最终判据。

