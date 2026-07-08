# Research Report: Output Distribution Loss Variants for W4A16 Quantization

## 1. Background & Motivation

AutoRound 的默认量化目标是 MSE（最小化量化前后 hidden states 的均方误差）。我们探索了两种基于输出分布的替代损失函数：

1. **Overlap + Head Focus**（exp1）：计算 FP 模型和量化模型在 top-K token 上的概率分布重叠面积，并加入 head focus 正则化
2. **Reverse KL Divergence**（exp2）：用 RKL = Σ q_i · log(q_i / p_i) 替代 overlap，其中 q=量化模型，p=FP 模型

核心问题：
- Exp1：当校准数据严重偏斜（纯数学、纯阿拉伯语）时，overlap+head_focus 能否恢复下游性能？
- Exp2：RKL 作为 mode-seeking divergence，是否比 overlap 更适合量化场景？

## 2. Theoretical Analysis

### 2.1 MSE vs. Distribution-Based Objectives

| 属性 | MSE | Overlap | RKL |
|------|-----|---------|-----|
| 优化目标 | 隐藏状态逐元素误差 | top-K 概率重叠面积 | q·log(q/p) |
| 信号来源 | 中间层 hidden states | 最终 logits → softmax | 最终 logits → softmax |
| 梯度特性 | 直接、稳定 | 通过 lm_head 反传，间接 | 通过 lm_head 反传，间接 |
| 对 calibration 的依赖 | 低（只需激活统计） | 高（需要有意义的 token 预测） | 高（需要有意义的 token 预测） |

**关键洞察**：Distribution-based objectives 的梯度需要经过 lm_head（通常是最大的矩阵）反传到被量化的层。这条梯度路径更长、更间接，且对 calibration 数据的语义内容更敏感。

### 2.2 Reverse KL 的理论特性

Forward KL: KL(p||q) = Σ p_i · log(p_i / q_i) — **mean-seeking**，q 试图覆盖 p 的所有模式
Reverse KL: KL(q||p) = Σ q_i · log(q_i / p_i) — **mode-seeking**，q 集中在 p 的某个模式上

在量化场景中：
- p = FP 模型（teacher），分布固定
- q = 量化模型（student），通过 rounding 参数优化

RKL 的 mode-seeking 特性意味着：当 q_i > 0 但 p_i ≈ 0 时，惩罚极大（log(q/p) → ∞）。这会强烈惩罚量化模型在 FP 模型认为不可能的 token 上分配概率。

**理论预期**：RKL 应该让量化模型更"保守"，避免产生 FP 模型不会生成的 token。

### 2.3 Overlap Area 的计算方式

```
overlap = Σ_i min(p_i, q_i)  (over top-K tokens by FP ranking)
```

Overlap 是一个有界指标 [0, 1]，当两个分布完全一致时为 1。作为损失函数使用时取 `1 - overlap`。

Head Focus 正则化（γ=0.15）：额外关注 attention head 输出的分布一致性，试图保持模型的注意力模式不变。

## 3. Experimental Setup

### 3.1 Common Configuration

| 参数 | 值 |
|------|-----|
| 量化方案 | W4A16, sym, group_size=128 |
| 优化轮数 | 200 iters |
| 序列长度 | 512 |
| 样本数 | 128 (exp1), 128 (exp2) |
| Batch size | 8 |
| Top-K | 64 |
| Num positions | 32 |
| 模型 | Qwen3-8B, Qwen3.5-9B |

### 3.2 Exp1: Biased Calibration

校准数据集：
- **pile10k**：NeelNanda/pile-10k（通用英文，baseline）
- **gsm8k_math**：从 GSM8K 训练集提取的纯数学题（领域偏斜）
- **arabic**：纯阿拉伯语文本（语言偏斜）

每种校准集 × 两种目标（MSE, overlap+head_focus），共 6 个量化模型/模型。

### 3.3 Exp2: Reverse KL

- 校准数据：pile-10k（通用）
- 目标函数：MSE（baseline）vs RKL
- RKL 参数：topk=64, temperature=1.0, clip_min=1e-8
- 通过 monkey-patch `BaseCompressor._get_loss` 实现

## 4. Results

### 4.1 Exp2: RKL Loss（已完成）

#### Qwen3-8B

| Model | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | wino | hella | piqa | mathqa | **Mean** |
|-------|---------|------|-------|-----|------------|-------|------|-------|------|--------|----------|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.6811 | 0.7496 | 0.7644 | 0.4948 | **0.6776** |
| W4 MSE | 0.5455 | 0.7230 | 0.8848 | 0.7807 | 0.5401 | 0.5623 | 0.6985 | 0.7378 | 0.7633 | 0.4821 | **0.6718** |
| W4 RKL | 0.3463 | 0.6016 | 0.0227 | 0.0003 | 0.4971 | 0.4002 | 0.6148 | 0.5018 | 0.6719 | 0.3481 | **0.4005** |

**RKL 对 Qwen3-8B 造成灾难性崩溃**：mean 从 0.6718 降至 0.4005（-0.2713）。GSM8K 和 BBH 几乎归零，说明模型的推理能力被完全破坏。

#### Qwen3.5-9B

| Model | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | wino | hella | piqa | mathqa | **Mean** |
|-------|---------|------|-------|-----|------------|-------|------|-------|------|--------|----------|
| FP | 0.4930 | 0.7870 | 0.8681 | 0.7716 | 0.5369 | 0.5572 | 0.7253 | 0.7807 | 0.7949 | 0.4620 | **0.6777** |
| W4 MSE | 0.4929 | 0.7502 | 0.7763 | 0.7392 | 0.5406 | 0.5452 | 0.7040 | 0.7655 | 0.7835 | 0.4332 | **0.6531** |
| W4 RKL | 0.4926 | 0.7502 | 0.7771 | 0.7400 | 0.5406 | 0.5452 | 0.7040 | 0.7655 | 0.7835 | 0.4332 | **0.6532** |

**RKL 对 Qwen3.5-9B 几乎无影响**：MSE 和 RKL 的结果几乎完全一致（差异 < 0.001）。这强烈暗示 RKL 的梯度信号在 Qwen3.5-9B 上未能有效传播，或者优化收敛到了与 MSE 相同的解。

#### Exp2 分析

RKL 的极端不稳定性源于其梯度特性：
- 当 q_i 较大但 p_i 很小时，∂RKL/∂q_i = log(q_i/p_i) + 1 → 极大值
- 这种梯度爆炸会导致 rounding 参数被推向极端值
- Qwen3-8B 可能因为其 logit 分布更尖锐（entropy 更低），更容易触发这种不稳定性
- Qwen3.5-9B 的结果一致性暗示 RKL 梯度可能被 clip 或 softmax 的饱和区域吸收了

### 4.2 Exp1: Biased Calibration（qwen3_8b 已完成，qwen35_9b 进行中）

#### Qwen3-8B

| Model | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | wino | hella | piqa | mathqa | **Mean** | **Δ vs FP** |
|-------|---------|------|-------|-----|------------|-------|------|-------|------|--------|----------|-------------|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.6811 | 0.7496 | 0.7644 | 0.4948 | **0.6776** | — |
| pile10k + MSE | 0.5462 | 0.7194 | 0.8855 | 0.7830 | 0.5399 | 0.5768 | 0.6930 | 0.7381 | 0.7590 | 0.4864 | **0.6727** | -0.0049 |
| pile10k + overlap | 0.5487 | 0.7135 | 0.8726 | 0.7340 | 0.5338 | 0.5520 | 0.6906 | 0.7272 | 0.7628 | 0.4693 | **0.6605** | -0.0171 |
| gsm8k + MSE | 0.5514 | 0.7159 | 0.8810 | 0.7882 | 0.5353 | 0.5657 | 0.6906 | 0.7344 | 0.7655 | 0.4727 | **0.6701** | -0.0075 |
| gsm8k + overlap | 0.5538 | 0.7146 | 0.8643 | 0.7421 | 0.5404 | 0.5674 | 0.6890 | 0.7275 | 0.7601 | 0.4938 | **0.6653** | -0.0123 |
| arabic + MSE | 0.5450 | 0.7180 | 0.8810 | 0.7692 | 0.5435 | 0.5418 | 0.6717 | 0.7428 | 0.7633 | 0.4700 | **0.6646** | -0.0130 |
| arabic + overlap | 0.5450 | 0.7100 | 0.8711 | 0.7260 | 0.5329 | 0.5529 | 0.6882 | 0.7380 | 0.7671 | 0.4794 | **0.6611** | -0.0165 |

#### Qwen3.5-9B（部分结果，评估进行中）

| Model | agieval | mmlu | gsm8k | bbh | 已完成 |
|-------|---------|------|-------|-----|--------|
| FP | 0.4930 | 0.7870 | 0.8681 | 0.7716 | 10/10 |
| pile10k + MSE | 0.4927 | 0.7502 | 0.7756 | 0.7378 | 4/10 |
| pile10k + overlap | 0.4929 | 0.7502 | 0.7817 | 0.7392 | 4/10 |
| gsm8k + MSE | 0.4927 | 0.7502 | 0.7718 | 0.7372 | 4/10 |
| gsm8k + overlap | 0.4931 | 0.7502 | 0.7771 | 0.7401 | 4/10 |
| arabic + MSE | 0.4927 | 0.7502 | 0.7756 | — | 3/10 |
| arabic + overlap | 0.4932 | 0.7502 | 0.7748 | — | 3/10 |

#### Exp1 分析（基于 qwen3_8b 完整结果）

**核心发现：Overlap+Head Focus 在所有条件下均劣于 MSE。**

| 校准集 | MSE mean | Overlap mean | Δ (overlap - MSE) |
|--------|----------|--------------|---------------------|
| pile10k | 0.6727 | 0.6605 | **-0.0122** |
| gsm8k_math | 0.6701 | 0.6653 | **-0.0048** |
| arabic | 0.6646 | 0.6611 | **-0.0035** |

Overlap 目标在每种校准集上都比 MSE 差。差距在 pile10k（通用数据）上最大（-0.0122），在偏斜数据上反而缩小。

**BBH 是 overlap 的主要失分点**：
- pile10k: MSE 0.7830 vs overlap 0.7340（-0.049）
- gsm8k: MSE 0.7882 vs overlap 0.7421（-0.046）
- arabic: MSE 0.7692 vs overlap 0.7260（-0.043）

BBH 是 chain-of-thought 推理任务，overlap 目标似乎损害了模型的长链推理能力。

**校准数据偏斜的影响**：
- MSE 对偏斜相对鲁棒：pile10k 0.6727 → gsm8k 0.6701 → arabic 0.6646
- Overlap 同样受偏斜影响：pile10k 0.6605 → gsm8k 0.6653 → arabic 0.6611
- 有趣的是，gsm8k 偏斜数据 + overlap 反而比 pile10k + overlap 好（0.6653 > 0.6605），但仍不如 gsm8k + MSE

## 5. Key Conclusions（初步）

### 5.1 Overlap + Head Focus 不是有效的量化目标

在 Qwen3-8B 上的完整实验表明：
1. Overlap 在所有校准条件下均劣于 MSE（-0.004 到 -0.012）
2. 主要损失集中在 BBH（推理任务），差距约 -0.04 到 -0.05
3. Overlap 未能实现"在偏斜校准下恢复性能"的预期目标
4. Head focus 正则化（γ=0.15）未能弥补 overlap 的不足

### 5.2 RKL 不适合直接用于量化优化

1. 对 Qwen3-8B 造成灾难性崩溃（-0.27），推理能力完全丧失
2. 对 Qwen3.5-9B 无效果（与 MSE 结果一致），暗示梯度未有效传播
3. RKL 的 mode-seeking 特性在量化场景中表现为不稳定的梯度爆炸

### 5.3 MSE 仍然是最稳健的量化目标

- 对校准数据偏斜相对鲁棒（pile10k vs arabic 仅差 0.008）
- 梯度信号直接、稳定
- 不依赖 lm_head 的反传路径

## 6. Implications for Future Work

1. **Distribution-based objectives 的根本问题**：通过 lm_head 反传的梯度路径太长、太间接，容易导致优化不稳定或无效
2. **如果要使用分布损失**：可能需要更温和的形式（如 JS divergence），或作为 MSE 的辅助项而非替代
3. **校准数据偏斜的缓解**：MSE 本身对偏斜已有一定鲁棒性，更好的方向可能是改进数据采样策略而非更换损失函数
4. **模型差异**：Qwen3-8B 和 Qwen3.5-9B 对 RKL 的反应截然不同，暗示模型架构/训练方式对量化损失的选择有重要影响

---

*注：Qwen3.5-9B 的 Exp1 评估仍在进行中，完成后将更新本报告。*
