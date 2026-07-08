# Exp1 理论推导：有偏校准集下的 Overlap 分布对齐

## 1. 问题定义

AutoRound 量化训练中，校准集 $\mathcal{D}$ 用于提供 block-wise tuning 的输入激活。
当 $\mathcal{D}$ 与模型实际推理分布 $P_{\text{deploy}}$ 存在显著偏离时：

$$D_{\text{KL}}(P_{\mathcal{D}} \| P_{\text{deploy}}) \gg 0$$

MSE 目标（hidden-state L2）在偏离校准集上训练后，量化模型在通用任务上的表现会下降。

**核心假设**：Overlap 面积 metric 直接约束输出概率分布的形状对齐，即使校准集有偏，
只要 overlap loss 能让量化模型在每个 token position 上的 top-K 分布贴近 FP 模型，
那么这种「分布形状保持」能力应该具有一定的迁移性——即在偏离数据上学到的分布对齐，
能部分迁移到通用任务上。

## 2. Overlap 面积（简化版，无温度缩放）

本实验不使用温度缩放（τ=1.0），直接在原始 softmax 概率上计算：

$$p_i = \text{softmax}(z)_i, \quad q_i = \text{softmax}(z')_i$$

取 FP 分布 top-K 的 token 索引 $\pi_1, \ldots, \pi_K$：

$$O_K = \sum_{i=1}^{K} \min(p_{\pi_i}, q_{\pi_i}) + \min(p_{\text{tail}}, q_{\text{tail}})$$

其中 $p_{\text{tail}} = 1 - \sum_{i=1}^K p_{\pi_i}$。

**Loss**：$L_{\text{overlap}} = 1 - O_K$

## 3. Head Focus 正则项

在 top-K 内进一步强调头部 token 的对齐：

$$L_{\text{head}} = 1 - \sum_{i=1}^{K_h} \min(\hat{p}_{\pi_i}, \hat{q}_{\pi_i})$$

其中 $\hat{p}, \hat{q}$ 是在 top-$K_h$ 内重新归一化的概率。

**完整目标**：

$$L = L_{\text{overlap}} + \gamma \cdot L_{\text{head}}, \quad \gamma = 0.15$$

## 4. 实验设计

### 校准集选择

| 校准集 | 偏离类型 | 预期效果 |
|--------|----------|----------|
| pile-10k | 通用（基线） | MSE 和 Overlap 均正常 |
| GSM8K math | 领域偏离（纯数学推理） | MSE 在非数学任务上退化 |
| Arabic Wikipedia | 语言偏离（纯阿拉伯语） | MSE 在英文任务上严重退化 |

### 对照组

对每个校准集，分别用 MSE 和 Overlap+HF 训练，共 3×2=6 个量化模型/每个 base model。

### 评估

10 个下游任务（lm-eval），覆盖推理、知识、数学、常识等多个维度。

## 5. 预期与判据

**成功判据**：在有偏校准集（gsm8k_math, arabic）上，Overlap+HF 的下游均值显著高于同校准集的 MSE。

**理想结果**：
- pile10k: Overlap+HF ≈ MSE（通用数据上两者差距不大）
- gsm8k_math: Overlap+HF > MSE（数学偏离时 overlap 能保护非数学任务）
- arabic: Overlap+HF >> MSE（语言偏离时 overlap 的分布对齐优势最大）

**失败判据**：如果 Overlap+HF 在有偏集上也无法超过 MSE，说明 overlap metric 的迁移性不足，
分布对齐在激活空间严重偏离时无法有效工作。
