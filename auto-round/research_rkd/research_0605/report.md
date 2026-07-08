# 0605: 正确 Band-RKL 蒸馏实验报告

> 更新：2026-06-08。详见 [GAPS.md](./GAPS.md)、[THEORY.md](./THEORY.md)。

## 1. 实验进度总览

| 阶段 | 状态 |
|---|---|
| 量化（5 目标 + 基线） | **完成** |
| 训练 loss 诊断 | **完成** |
| 下游 lm-eval | **完成**（6 方法 × 10 task） |


## 2. 方法原理（Band-RKL 系列）

本节说明 0605 各蒸馏目标的定义、修正动机及变体差异。完整推导见 [THEORY.md](./THEORY.md)。

### 2.1 问题设定与分布投影

AutoRound 对第 $b$ 个 transformer block 做 **per-block** 量化微调：仅优化该 block 内 rounding 参数 $\theta_b$，其余权重固定。
记 block 输出 hidden 为 $h_b(x)$（FP 教师）与 $\hat{h}_b(x)$（量化学生），$x$ 来自校准集。

为在**词表空间**比较下一 token 分布，定义共享投影（与 0518/0525 一致）：

$$\pi(h) = \mathrm{softmax}\!\left(\frac{W_{\mathrm{head}}\,\mathrm{Norm}(h)}{\tau}\right) \in \Delta^{V-1}$$

其中 $\mathrm{Norm}$ 为模型**最终** RMSNorm，$W_{\mathrm{head}}$ 为 LM head，$\tau=0.65$ 为温度。
对每个 block、每个采样位置，令 $p=\pi(h_b)$，$q=\pi(\hat{h}_b)$，优化分布散度 $\mathcal{D}(q\|p)$ 或其与 MSE 的混合。

**为何每层都接 Norm+Head**：中间层 hidden 不在词表空间；不接 head 则无法定义「下一 token 条件分布」，只能回退到 hidden MSE。
投影 $\pi$ 是把 block 输出映射到与 FP 教师**同一可观测空间**的最小假设。

### 2.2 Naive-RKL 的缺陷（对照基线）

0601/0602 实现（FP 排序 top-$K$ 上）：

$$L_{\mathrm{naive}} = \sum_{i\in\mathcal{K}} q_i \log\frac{q_i}{\max(p_i,\varepsilon)}, \quad \varepsilon=10^{-8}$$

其中 $\mathcal{K}$ 为 top-$K$ 索引集，**未**对 $\{q_i\}_{i\in\mathcal{K}}$ 重归一化。
因此 $L_{\mathrm{naive}}$ **不是**单纯形上的 KL，可为负；绝对 clip 在 $p_i\ll\varepsilon$ 时还会制造虚假梯度。
0605 实测全部 block 末 loss 为负（mean **−0.170**），详见 §5。

### 2.3 Band-RKL：合法截断 KL

对 FP 概率 $p$，取 top-$K$ 索引 $\pi_1,\ldots,\pi_K$，构造 **$(K{+}1)$ 维 band 分布**：

$$\tilde{p}_i = p_{\pi_i}\;(i=1,\ldots,K), \quad \tilde{p}_{K+1} = 1-\sum_{i=1}^{K} p_{\pi_i}$$

$$\tilde{q}_i = q_{\pi_i}\;(i=1,\ldots,K), \quad \tilde{q}_{K+1} = 1-\sum_{i=1}^{K} q_{\pi_i}$$

再归一化 $\tilde{p},\tilde{q}$ 落入 $\Delta^{K}$。**Band-RKL**：

$$L_{\mathrm{band}} = \mathrm{KL}(\tilde{q}\|\tilde{p}) = \sum_{i=1}^{K+1} \tilde{q}_i \log\frac{\tilde{q}_i}{\tilde{p}_i} \ge 0$$

这是对全词表 KL 的**一致截断**：保留 FP 排序下头部质量 + 尾部总质量（tail bucket），梯度语义明确，满足 KL 非负性。

### 2.4 变体说明

| 方法 | 目标 | 学习率 | 说明 |
|---|---|---|---|
| **Band-RKL** | $L_{\mathrm{band}}$ | $1/\mathrm{iters}$ | 基线合法 RKL；默认 iters=200，lr=0.005 |
| **Band-RKL (lr×0.25)** | 同上 | $0.25/\mathrm{iters}$ | 分布梯度经 Norm+Head 反传幅度大于 MSE；缩小 lr 使深层收敛更平，训练末 loss 最优 |
| **Band-RKL (rel-p)** | 同上 + 相对 $p$ 下界 | $1/\mathrm{iters}$ | $\tilde{p}'_i=\max(\tilde{p}_i,\eta\max_j\tilde{p}_j)$，$\eta=10^{-3}$，再归一化；避免 $p_i$ 极小时比率爆炸 |
| **MSE+Band-RKL** | $L_{\mathrm{MSE}}+0.05\,L_{\mathrm{band}}$ | $1/\mathrm{iters}$ | MSE 锚定 hidden 流形，Band 项做分布修正；深层 $L_{\mathrm{band}}$ 可主导总 loss |

**MSE 锚定动机**：纯分布目标存在退化解——hidden 偏离 FP 流形后 $\pi(\hat{h})$ 可趋于退化，分布 loss 极小但下游崩溃。
混合目标 $L=\|\hat{h}_b-h_b\|^2+0.05\,\mathrm{KL}(\tilde{q}\|\tilde{p})$ 在 MSE 可行域附近做分布修正。

**梯度路径**：$\partial L/\partial\theta_b$ 经 $\partial q/\partial\hat{h}_b$ 反传，路径经过 Norm + $W_{\mathrm{head}}$（$V\times d$，$V\sim10^5$），
幅度通常大于 hidden MSE 直连路径；对 RKL 有 $\partial\mathrm{KL}/\partial q_i=\log(q_i/p_i)+1$（mode-seeking：惩罚学生在教师低概率处的质量）。

### 2.5 判据

| 类型 | 判据 |
|---|---|
| 训练 | Band 系列 loss $\ge 0$、无 NaN、无全局塌缩 |
| 下游 | 十任务 mean $\ge 0.65$，且相对 W4-MSE $\ge -0.02$ |

0605 核心修正**只有一条**：在合法 band 支撑集上计算 RKL。lr 缩放与相对 $p$ 下界是数值稳定与优化动力学的自然推论，不是独立 trick。

## 3. 训练 loss 收敛性（已完成）

| 方法 | init mean | final mean | 负 loss | 塌缩 | L0 final | 深层(20–35) mean |
|---|---|---|---|---|---|---|
| Naive-RKL | -0.0292 | -0.1696 | 36/36 | 0/36 | -0.1877 | -0.1728 |
| Band-RKL | 0.3760 | 0.1086 | 0/36 | 0/36 | 0.0321 | 0.0771 |
| Band-RKL (lr×0.25) | 0.2203 | 0.0435 | 0/36 | 0/36 | 0.0150 | 0.0308 |
| Band-RKL (rel-p) | 0.3419 | 0.1332 | 0/36 | 0/36 | 0.0308 | 0.1206 |
| MSE+Band-RKL | 2.3097 | 0.4482 | 0/36 | 0/36 | 0.0019 | 0.9965 |

**训练结论**：Naive 35/35 block 末 loss 为负 → 目标非法；Band 系列全程非负。
lr×0.25 末 loss 最优（0.044）；MSE+Band 深层分布项放大（深层 mean≈1.0）。

## 4. 下游评测

### 4.1 主表

| 方法 | 完成度 | 均值† | gsm8k | bbh | Δ vs MSE | 来源 |
|---|---|---|---|---|---|---|
| W4-MSE | 10/10 | 0.6718 | 0.8848 | 0.7807 | — | 0605/exp2 复用 |
| Naive-RKL | 10/10 | 0.4005 | 0.0227 | 0.0003 | -0.2713 | exp2 全量 (w4_rkl，同 checkpoint) |
| Band-RKL | 10/10 | 0.6625 | 0.8848 | 0.7521 | -0.0093 | 0605 |
| Band-RKL (lr×0.25) | 10/10 | 0.6627 | 0.8764 | 0.7481 | -0.0091 | 0605 |
| Band-RKL (rel-p) | 10/10 | 0.6636 | 0.8779 | 0.7655 | -0.0082 | 0605 |
| MSE+Band-RKL | 10/10 | 0.6658 | 0.8643 | 0.7710 | -0.0060 | 0605 |

### 4.2 本轮 Naive 部分复现（中断前，3/10）

| 任务 | 本轮 | exp2 全量 |
|---|---|---|
| agieval | 0.3455 | 0.3463 |
| mmlu | 0.5996 | 0.6016 |
| gsm8k | 0.0212 | 0.0227 |

本轮前 3 项与 exp2 一致，验证 Naive 失败可复现。

### 4.3 分任务明细（MSE vs Naive）

| 任务 | W4-MSE | Naive-RKL | Δ |
|---|---|---|---|
| agieval | 0.5455 | 0.3463 | -0.1992 |
| mmlu | 0.7230 | 0.6016 | -0.1214 |
| gsm8k | 0.8848 | 0.0227 | -0.8620 |
| bbh | 0.7807 | 0.0003 | -0.7804 |
| truthfulqa_mc2 | 0.5401 | 0.4971 | -0.0430 |
| arc_challenge | 0.5623 | 0.4002 | -0.1621 |
| winogrande | 0.6985 | 0.6148 | -0.0837 |
| hellaswag | 0.7378 | 0.5018 | -0.2360 |
| piqa | 0.7633 | 0.6719 | -0.0914 |
| mathqa | 0.4821 | 0.3481 | -0.1340 |

### 4.4 Band 系列 vs MSE（分任务）

| 任务 | W4-MSE | Band-RKL | lr×0.25 | rel-p | MSE+Band | 最优 Band |
|---|---|---|---|---|---|---|
| agieval | 0.5455 | 0.5341 | 0.5504 | 0.5388 | 0.5440 | lr×0.25 |
| mmlu | 0.7230 | 0.7121 | 0.7181 | 0.7082 | 0.7164 | lr×0.25 |
| gsm8k | 0.8848 | 0.8848 | 0.8764 | 0.8779 | 0.8643 | Band-RKL |
| bbh | 0.7807 | 0.7521 | 0.7481 | 0.7655 | 0.7710 | MSE+Band |
| truthfulqa_mc2 | 0.5401 | 0.5382 | 0.5403 | 0.5433 | 0.5382 | rel-p |
| arc_challenge | 0.5623 | 0.5512 | 0.5375 | 0.5410 | 0.5563 | MSE+Band |
| winogrande | 0.6985 | 0.6811 | 0.6867 | 0.6961 | 0.6890 | rel-p |
| hellaswag | 0.7378 | 0.7285 | 0.7372 | 0.7260 | 0.7342 | lr×0.25 |
| piqa | 0.7633 | 0.7709 | 0.7579 | 0.7671 | 0.7633 | Band-RKL |
| mathqa | 0.4821 | 0.4720 | 0.4747 | 0.4724 | 0.4811 | MSE+Band |

## 5. Naive-RKL 异常值分析

> 数据来源：`loss_dynamics.json`（训练）、`eval.json`（下游）· Qwen3-8B W4 per-block 蒸馏

**核心异常**：Naive-RKL 在 35/35 个 transformer block 上产生**负训练 loss**（mean = −0.170），违反 KL 散度非负性；下游 GSM8K 跌至 2.3%、BBH 跌至 0.03%，相对 W4-MSE 分别下降 86.2 与 78.0 个百分点。

| 指标 | Naive-RKL | Band-RKL（对照） |
|---|---|---|
| 末 loss mean | -0.1696 | 0.1086 |
| 负 loss block | 36/36 | 0/36 |
| 下游十任务均值 | 0.4005 | 0.6625 |
| Δ vs W4-MSE | -0.2713 | -0.0093 |

### 5.1 训练侧：非法负 loss

![逐层最终训练 loss](results/figures/naive_layer_loss.png)

*图 5-1 · 横轴：层索引 L0–L34；纵轴：per-block 最终 loss。Naive 全线位于 0 以下（非法 KL），Band-RKL 全程非负（0.015–0.19）。*

Naive-RKL 直接最小化 D_KL(P_fp ‖ P_quant)。W4 粗粒度下 P_quant 可在部分 token 上超过 P_fp，使 KL 项为负；优化器将此负值当作「奖励」持续压低，36 个 block 全部收敛到 −0.13 ~ −0.24。这不是量化精度极限，而是**目标函数定义错误**。

![分段 loss 漂移](results/figures/naive_segment_drift.png)

*图 5-2 · 四段 layer 的初始 vs 最终 loss 均值。所有区段最终 loss 均比初始更负；初始负 loss block：26/36，最终：36/36。*

### 5.2 下游侧：异常传导与任务崩塌

![下游任务得分对比](results/figures/naive_downstream_compare.png)

*图 5-3 · 纵轴：lm-eval primary_score（0–1）。GSM8K 与 BBH 为最严重异常点；Band-RKL 修复后恢复至接近 MSE。*

![相对 MSE 跌幅](results/figures/naive_delta_vs_mse.png)

*图 5-4 · 横轴：|Naive − MSE| 绝对跌幅。深色柱为 GSM8K/BBH 推理崩塌（>0.78）；知识类（MMLU −0.12）降幅相对温和。*

负 loss 驱使量化权重破坏 logits 校准。推理密集型任务（GSM8K 多步链式推理、BBH 复杂指令遵循）对分布尾部极其敏感，故出现近零分；Band-RKL 用 band 投影保证 KL ≥ 0 后，GSM8K/BBH 分别恢复至 0.8848/0.7521。

### 5.3 异常任务明细

| 任务 | W4-MSE | Naive-RKL | Δ | 严重度 |
|---|---|---|---|---|
| agieval | 0.5455 | 0.3463 | -0.1992 | 显著下降 |
| mmlu | 0.7230 | 0.6016 | -0.1214 | 中等下降 |
| gsm8k | 0.8848 | 0.0227 | -0.8620 | 推理崩塌 |
| bbh | 0.7807 | 0.0003 | -0.7804 | 推理崩塌 |
| truthfulqa_mc2 | 0.5401 | 0.4971 | -0.0430 | 中等下降 |
| arc_challenge | 0.5623 | 0.4002 | -0.1621 | 显著下降 |
| winogrande | 0.6985 | 0.6148 | -0.0837 | 中等下降 |
| hellaswag | 0.7378 | 0.5018 | -0.2360 | 显著下降 |
| piqa | 0.7633 | 0.6719 | -0.0914 | 中等下降 |
| mathqa | 0.4821 | 0.3481 | -0.1340 | 中等下降 |

### 5.4 因果链小结

1. **训练侧**：全层负 loss（D_KL 非法）→ 量化 checkpoint 主动破坏 FP 分布。
2. **下游侧**：异常非均匀——GSM8K（Δ=−0.862）与 BBH（Δ=−0.780）构成双极崩塌，将十任务均值从 0.6718 拉至 0.4005。深层(L20–34) Naive 末 loss mean = -0.1728，与全层趋势一致。
3. **修复验证**：Band-RKL 消除负 loss 后下游均值回升至 0.6625（Δmse 仅 -0.0093），证实异常源于 loss 定义而非 W4 位宽本身。


## 6. 缺口与续跑

**无待评缺口**（Band 四方法 10/10 已完成，2026-06-08）。


## 7. 结论

### 已确认

1. **Naive-RKL 失败源于 loss 非法**（负 loss），非 rounding 极限；下游 mean **0.4005**（Δmse **-0.2713**），GSM8K/BBH 近乎归零。
2. **Band-RKL 训练合法稳定**（非负、无塌缩）；lr×0.25 训练收敛最佳（final mean 0.044）。
3. **Band 四方法下游全量完成**：mean **0.662–0.666**，均满足 mean≥0.65 且 Δmse≥-0.02；**MSE+Band-RKL** 下游最优（mean **0.6658**，Δmse **-0.0060**）。
4. **MSE+Band-RKL** 在 BBH 上略优于纯 Band（0.771 vs 0.748–0.765），GSM8K 略低于 MSE；MSE 锚定改善了推理类任务，代价是数学任务小幅回落。

### 判定

✓ Band-RKL 修复 Naive 失败（+0.26 vs Naive），相对 MSE 仅 **-0.006 ~ -0.009**，可作为 W4 蒸馏可行方案。
✓ 推荐下游首选：**MSE+Band-RKL**；训练收敛首选：**Band-RKL (lr×0.25)**。

## 8. 复现

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0605
python3 scripts/merge_eval_partials.py
python3 scripts/build_report.py  # 含方法原理 + Naive 异常图
```

