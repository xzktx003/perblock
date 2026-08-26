# 面向校准域偏移鲁棒性的逐块量化损失设计

**匿名作者**

**ICLR 风格中文论文草稿 v0.1**

> 说明：本文是根据当前飞书文档、`code/` 目录中的 AutoRound 研究代码、`research_rkd/research_0605`、`research_rkd/research_0612`、`research_rkd/research_0626` 等实验报告整理的中文 ICLR 风格论文草稿。本文不是最终可投版本；其中关于 LALW 的机制审计、实验局限和后续修订建议已经如实写入正文与附录，避免把当前证据包装成过强结论。

## 摘要

大语言模型的后训练低比特量化通常依赖少量校准样本，通过逐块重建将浮点模型的中间隐藏态对齐到量化模型。然而，在校准数据与真实测试分布存在语言、任务或推理形态偏移时，传统逐块 MSE 重建目标会暴露两个问题：第一，它只约束连续隐藏空间的几何距离，并不直接约束最终自回归预测所依赖的词表分布；第二，它对所有 Transformer block 使用统一损失与统一优化强度，忽略了层间功能差异和权重 heavy-tail 程度差异。本文系统研究逐块量化中的损失函数设计，围绕三个问题展开：分布对齐损失为什么直接使用会崩溃，哪些层适合使用词表分布监督，以及如何利用层级统计信息缓解校准域偏移。

我们首先发现，朴素 top-K reverse KL 目标并不是定义在概率单纯形上的合法 KL，训练中会出现负 loss，并导致 GSM8K、BBH 等推理任务近乎崩溃。为此，我们构造 Band-RKL：将浮点模型 top-K token 与 tail bucket 组合成 K+1 维 band distribution，归一化后计算 `KL(q||p)`，从而恢复 KL 非负性和稳定梯度语义。随后，我们提出分层输出感知量化目标 LOQ：中间层继续使用 hidden-state 对齐，末层使用 Band-RKL 与小权重 forward KL 直接对齐 token 分布。进一步地，我们研究基于层级权重分布的自适应机制，包括基于 kurtosis 的 Adaptive Loss Selection (ALS)，以及基于量化难度的 Layer-Adaptive Loss Weighting (LALW)。在 Qwen3-8B、W4A16、group size 128、128 个校准样本、200 轮逐块优化的设置下，LALW+ALS 在 Arabic 跨语言校准下 7 任务均值从 W4-MSE 的 0.6383 提升到 0.6450；在 HumanEval Plus 上，W4-MSE 相对 FP 退化 7% 到 14%，而 LALW+ALS 在三个校准 setting 下达到或超过 FP；在 Arabic 校准的 DROP 上，W4-MSE gap 为 21.7%，LALW+ALS 将其降至 6.6%。

同时，我们诚实指出一个关键机制风险：当前 LALW 实现将正标量权重乘到单个 block loss 上，而 AutoRound 默认使用 momentum=0 的 SignSGD；在这种优化器下，正标量 loss 权重理论上不改变梯度符号，也可能不改变更新轨迹。因此，当前结果支持“接口感知分布对齐与 heavy-tail-aware loss selection 是有价值方向”，但尚不足以支撑“loss-scalar 版 LALW 是独立有效机制”的强结论。本文最后给出正式投稿前的必要修订：将 LALW 改为 layer-wise learning rate 或其他 optimizer-effective adaptation，并补充多模型、多 seed、强 baseline 对比。

## 1 引言

低比特权重量化是部署大语言模型的重要路径。对于拥有数十亿到数百亿参数的 Transformer 模型，W4A16 或更低比特的权重量化可以显著降低显存占用和推理带宽压力，使模型更容易部署到端侧设备、边缘加速器或高吞吐服务端系统。后训练量化尤其有吸引力，因为它不需要重新训练大模型，只需利用少量校准样本调整量化参数。

以 AutoRound、OmniQuant 等方法为代表的逐块量化范式通常采用贪心策略：每次只优化一个 Transformer block 的量化参数，其余模块保持固定；完成当前 block 后，将其量化输出级联到后续 block，逐层推进。这一范式收敛快、工程实现稳定，并且可以用有限校准样本获得较好的 W4 结果。传统逐块目标通常使用 hidden-state MSE：

$$
\mathcal{L}_{\mathrm{MSE}}^{(l)} =
\left\|\hat{h}_l - h_l\right\|_2^2,
$$

其中 $h_l$ 是浮点 block 输出，$\hat{h}_l$ 是量化 block 输出。这个目标的直觉是：如果每层量化后的 hidden state 都接近浮点 hidden state，那么最终模型输出也应接近浮点模型。

本文的出发点是：这个直觉在校准分布与测试分布一致时通常足够稳健，但在校准域偏移下并不充分。LLM 的最终任务目标并不是 hidden-state 几何距离，而是自回归 token 分布。MSE 目标存在至少三类局限。

第一，hidden-state 几何对齐不等价于词表分布对齐。一个小的隐藏态扰动经过 RMSNorm、LM head 和 softmax 后可能在高概率 token 排序上被放大；反过来，一个较大的 hidden-state 差异也可能对最终 token 分布影响很小。逐层 MSE 没有直接约束最终预测分布。

第二，不同层的功能不同。早中层更多负责局部表示转换、注意力混合和特征抽取；深层与末层更接近输出语义空间。将词表分布 KL 强行施加到所有中间层会把中间层当成“可直接预测下一 token 的接口”，这是一种反事实监督，可能破坏真实逐层级联推理路径。

第三，不同层的量化难度不同。Qwen3-8B 的 36 个 Transformer block 中，权重 kurtosis 从 29.03 到 34,771.66，跨越三个数量级；首尾层存在极端 heavy-tail 权重。统一 MSE 与统一优化强度无法区分这些瓶颈层。

围绕这些问题，本文提出并评估一条逐步改进路线：

1. **Band-RKL**：修复朴素 top-K RKL 的非法概率支撑问题，将 top-K token 与 tail bucket 组成合法 K+1 维分布后计算 reverse KL。
2. **LOQ**：采用分层损失，中间层使用 hidden-state 对齐，末层使用 Band-RKL + forward KL 进行输出分布对齐。
3. **ALS**：根据每层权重 kurtosis 自动选择 MSE 或 Huber，缓解 heavy-tail 层中 outlier 对梯度的主导。
4. **LALW / 修订版 LALR**：利用层级量化难度分配优化强度。当前实验中的 LALW 使用 loss scalar，正式投稿前建议改为 layer-adaptive learning rate (LALR)，使其在 SignSGD 下真实生效。

本文的实证发现如下：

- 朴素 RKL 会造成严重崩溃：Qwen3-8B W4 量化后 10 任务均值从 W4-MSE 的 0.6718 降到 0.4005，GSM8K 从 0.8848 降到 0.0227，BBH 从 0.7807 降到 0.0003。
- Band-RKL 恢复合法 KL 语义后，10 任务均值达到 0.6625，接近 W4-MSE。
- 在 Arabic 跨语言校准下，LALW+ALS 7 任务均值为 0.6450，高于 W4-MSE 的 0.6383 和 LOQ 的 0.6336。
- 在困难任务上，HumanEval Plus 与 DROP 对损失设计更敏感；LALW+ALS 在 HumanEval Plus 上达到或超过 FP，在 Arabic 校准的 DROP 上将 W4-MSE 的 21.7% gap 降到 6.6%。
- 后续 SimSelect-LOQ 实验显示，继续扩大词表分布监督到相似深层并非稳定收益，说明 distribution alignment 的层选择需要谨慎。

本文也明确给出局限：当前主要实验证据来自 Qwen3-8B 单模型、单 seed；LALW loss-scalar 机制在默认 SignSGD 下可能不生效；与强外部 baseline 的系统比较仍不足。因此，本文更适合作为 ICLR 论文的完整草稿和实验路线图，而非最终提交版。

## 2 相关工作

### 2.1 大语言模型后训练量化

后训练量化旨在不重新训练完整模型的前提下降低权重或激活精度。GPTQ 将权重量化视为近似二阶误差补偿问题，利用 Hessian 近似逐列量化权重；AWQ 强调 activation-aware 的通道重要性，通过保护少量关键通道缓解低比特误差；OmniQuant 引入可学习 clipping、scale、zero-point 等参数，对权重和激活进行校准；AutoRound 使用 sign-gradient descent 优化 rounding 参数，在 W4、W3、W2 等 setting 下获得强实用效果。

这些方法大多依赖校准样本估计量化误差，并且通常假设校准样本能够代表推理时的数据分布。本文关注的是一个补充问题：当校准集与测试集存在语言或任务偏移时，逐块损失函数本身是否足够鲁棒。

### 2.2 逐块重建与 hidden-state 对齐

逐块重建将大模型量化拆分成多个局部优化问题。对第 $l$ 个 block，给定输入 $x_l$，浮点 block 输出为 $h_l=f_l(x_l;W_l)$，量化 block 输出为 $\hat{h}_l=f_l(x_l;\hat{W}_l)$。经典目标是最小化：

$$
\left\|\hat{h}_l-h_l\right\|_2^2.
$$

这个目标的优势是稳定、低开销、易于实现；缺点是它只看隐藏表示的欧氏距离，并不直接关注 token distribution。对于 LLM 而言，下游任务精度最终由自回归条件分布 $p(y_t|y_{<t})$ 决定。因此，如何在不破坏中间层表示结构的前提下引入输出分布信息，是本文的核心问题。

### 2.3 知识蒸馏与分布对齐

知识蒸馏常用 KL divergence 对齐 teacher 和 student 的 logits 或 softmax 分布。对于语言模型，分布蒸馏天然贴近 token prediction objective。但在逐块量化中直接将中间层 hidden state 投影到 LM head 再做 KL 存在风险：中间层不是最终输出接口，过强分布监督可能诱导中间表示向“假输出层”靠拢，破坏真实层间传递。

本文并不否认分布对齐的价值，而是强调“接口感知”：末层或接近输出接口的层可以使用分布对齐；早中层更适合 hidden-state 对齐或鲁棒 hidden loss。

### 2.4 Heavy-tail 权重与鲁棒损失

Transformer 权重常呈现 heavy-tail 和 outlier 现象。MSE 对大误差平方放大，在 outlier 层中可能让少数异常值主导优化方向。Huber loss 在小误差区域近似二次，在大误差区域转为线性，是经典鲁棒回归损失：

$$
\mathrm{Huber}_\delta(e)=
\begin{cases}
\frac{1}{2}e^2, & |e|\le \delta,\\
\delta(|e|-\frac{1}{2}\delta), & |e|>\delta.
\end{cases}
$$

本文使用每层权重 kurtosis 衡量 heavy-tail 程度，并据此选择 MSE 或 Huber。

## 3 背景与问题定义

### 3.1 逐块量化设置

考虑一个由 $L$ 个 Transformer block 组成的自回归模型：

$$
F(x)=g\circ f_L\circ f_{L-1}\circ \cdots \circ f_1(x),
$$

其中 $g$ 包含最终 normalization、LM head 和 softmax。逐块量化按层优化 $\hat{W}_l$ 或 rounding 参数 $\theta_l$，并保持其他层固定。对于第 $l$ 个 block，浮点输出为：

$$
h_l=f_l(x_l;W_l),
$$

量化输出为：

$$
\hat{h}_l=f_l(x_l;\hat{W}_l(\theta_l)).
$$

传统目标为：

$$
\min_{\theta_l}\mathcal{L}_l
=
\min_{\theta_l}
\left\|\hat{h}_l-h_l\right\|_2^2.
$$

在真实逐块级联中，第 $l+1$ 层的输入来自前一层量化输出，这可以写成：

$$
\hat{x}_{l+1}=\hat{h}_l.
$$

因此，一个层的量化误差会向后传播并累积。鲁棒损失不仅要让局部 hidden state 接近浮点输出，还要避免在输出分布上产生不可恢复的偏移。

### 3.2 为什么 hidden MSE 不等于输出分布对齐

最终 token 分布为：

$$
p(y_t|y_{<t})=
\mathrm{softmax}(W_{\mathrm{head}}\cdot \mathrm{Norm}(h_L)).
$$

令浮点模型分布为 $p$，量化模型分布为 $q$。MSE 最小化的是 $\|\hat{h}_l-h_l\|_2^2$，而下游任务更接近优化某种分布差异，例如：

$$
D_{\mathrm{KL}}(q\|p)
=\sum_i q_i \log \frac{q_i}{p_i}.
$$

由于 normalization、LM head 和 softmax 是非线性映射，小 hidden error 不保证小 distribution error。特别是在 top token 排序边界附近，轻微 hidden perturbation 可能改变 beam、贪心解码或 pass@1 的关键 token。

### 3.3 校准域偏移

本文关注三类校准 setting：

1. **Pile-10k**：英文通用文本，与多数英文测试任务更接近。
2. **Arabic**：阿拉伯语校准，测试仍以英文标准任务为主，模拟跨语言校准偏移。
3. **GSM8K**：数学推理校准，测试包括通用知识、推理、阅读理解和代码，模拟任务域偏移。

目标不是证明某个校准集一定优于另一个校准集，而是观察同一量化方法在不同 calibration distribution 下的稳定性。

## 4 方法

本文方法从一个失败基线开始，逐步修复目标函数与层级分派。

### 4.1 失败基线：朴素 top-K RKL

给定浮点分布 $p$ 和量化分布 $q$，朴素 top-K RKL 在 FP top-K token 集合 $\mathcal{K}$ 上计算：

$$
\mathcal{L}_{\mathrm{naive}}
=
\sum_{i\in\mathcal{K}}
q_i\log\frac{q_i}{\max(p_i,\epsilon)}.
$$

问题在于，$\{p_i\}_{i\in\mathcal{K}}$ 与 $\{q_i\}_{i\in\mathcal{K}}$ 没有归一化到同一个 probability simplex。top-K 之外的 tail mass 被忽略，导致该目标不再是合法 KL。因此它可能出现负值，优化器会把负 loss 当作奖励继续压低，从而诱导错误分布。

实验中，Naive-RKL 在全部 36 个 block 上产生负训练 loss，最终下游严重崩溃。这说明直接把 logits KL 局部套到逐块量化并不可靠。

### 4.2 Band-RKL：合法化截断分布对齐

为修复上述问题，我们构造 band distribution。对浮点分布 $p$ 取 top-K 索引 $\pi_1,\ldots,\pi_K$，定义：

$$
\tilde{p}_i=p_{\pi_i}, \quad i=1,\ldots,K,
$$

$$
\tilde{p}_{K+1}=1-\sum_{i=1}^K p_{\pi_i}.
$$

对量化分布 $q$ 使用相同 token 索引：

$$
\tilde{q}_i=q_{\pi_i}, \quad i=1,\ldots,K,
$$

$$
\tilde{q}_{K+1}=1-\sum_{i=1}^K q_{\pi_i}.
$$

然后对 $\tilde{p}$ 与 $\tilde{q}$ 重新归一化，使其位于 $\Delta^K$ 上。Band-RKL 定义为：

$$
\mathcal{L}_{\mathrm{BandRKL}}
=
\sum_{i=1}^{K+1}
\tilde{q}_i
\log\frac{\tilde{q}_i}{\tilde{p}_i}.
$$

这个目标有三个优点：

1. **合法性**：定义在同一 K+1 维概率单纯形上，因此 KL 非负。
2. **效率**：只显式保留 FP top-K token，并用一个 tail bucket 概括低概率区域。
3. **语义清晰**：既对齐高概率 token 排序，又约束 tail mass。

在当前实验中，$K=64$，temperature $\tau=0.65$。

### 4.3 为什么不能对所有中间层使用 Band-RKL

要在第 $l$ 层上计算输出分布，需要把中间 hidden state 经过最终 RMSNorm 与 LM head：

$$
\pi(h_l)=
\mathrm{softmax}
\left(
\frac{W_{\mathrm{head}}\mathrm{Norm}(h_l)}{\tau}
\right).
$$

这个投影可以作为诊断工具，但它并不是模型真实前向路径中的输出接口。早中层 hidden state 原本还要经过后续多个 Transformer block。如果对所有中间层强行施加 Band-RKL，相当于要求每个中间层都直接像最终层一样预测 token，这会造成接口错位。

因此，本文采用分层策略：

- 中间层保留 hidden alignment。
- 末层使用 Band-RKL，因为末层后接最终 Norm 与 LM head，是真实输出接口。

### 4.4 LOQ：分层输出感知量化目标

我们将上述设计称为 LOQ，即 Layerwise Output-aware Quantization。对 $L$ 层模型：

$$
\mathcal{L}_l=
\begin{cases}
\mathcal{L}_{\mathrm{hidden}}(h_l,\hat{h}_l), & l < L,\\
\mathcal{L}_{\mathrm{BandRKL}}(p_L,q_L)
+\lambda_{\mathrm{fwd}}\mathcal{L}_{\mathrm{BandFKL}}(p_L,q_L), & l=L.
\end{cases}
$$

其中 $\lambda_{\mathrm{fwd}}=0.1$。forward KL 用于补充 mode-covering 约束：

$$
\mathcal{L}_{\mathrm{BandFKL}}
=
\sum_i \tilde{p}_i\log\frac{\tilde{p}_i}{\tilde{q}_i}.
$$

中间层 hidden loss 可选择 MSE 或 Huber。LOQ 的核心思想是：末层直接对齐 token distribution，早中层保持表示流形稳定。

### 4.5 ALS：基于 heavy-tail 程度的自适应损失选择

对第 $l$ 层，将该 block 内所有 weight tensor 展平拼接为向量 $\mathbf{w}_l$，计算 Pearson kurtosis：

$$
\kappa_l =
\frac{
\frac{1}{N}\sum_{i=1}^{N}(w_i-\mu_l)^4
}{
\sigma_l^4+\epsilon
}.
$$

同时计算 outlier ratio：

$$
r_l=
\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\{|w_i|>3\sigma_l\}.
$$

在 Qwen3-8B 上，$\kappa_l$ 范围为 29.03 到 34,771.66，首尾层显著更 heavy-tailed。ALS 使用 kurtosis 中位数作为阈值：

$$
\mathcal{L}_{\mathrm{hidden}}^{(l)}=
\begin{cases}
\mathrm{Huber}_\delta(\hat{h}_l-h_l), & \kappa_l>\mathrm{median}(\kappa),\\
\mathrm{MSE}(\hat{h}_l,h_l), & \kappa_l\le \mathrm{median}(\kappa).
\end{cases}
$$

当前 Qwen3-8B 中位数阈值为 84.52，对应 18 层使用 Huber、18 层使用 MSE。

ALS 的动机是：高 kurtosis 层包含少量极端权重，MSE 的平方惩罚容易被 outlier 主导；Huber 在大误差区域采用线性增长，更适合 heavy-tail 层。低 kurtosis 层则保留 MSE，以维持精细几何对齐。

### 4.6 LALW 与修订建议：从 loss scalar 到 optimizer-effective adaptation

当前研究报告中的 LALW 使用层级难度分数：

$$
d_l=
\frac{\kappa_l}{\bar{\kappa}}
\left(
1+\beta\frac{r_l}{\bar{r}}
\right),
$$

并归一化为：

$$
\alpha_l=
\frac{d_l}{\frac{1}{L}\sum_j d_j}.
$$

当前实验实现将 $\alpha_l$ 乘到中间层 hidden loss 上：

$$
\mathcal{L}_l^{\mathrm{LALW}}
=
\alpha_l\mathcal{L}_{\mathrm{hidden}}^{(l)}.
$$

这个设计的直觉是：量化难度高的层应获得更大优化权重，避免瓶颈层误差在级联路径中持续放大。

然而，代码审计发现当前实现存在重要机制风险。AutoRound 默认优化器为 SignSGD，且默认 momentum 为 0。SignSGD 更新形式为：

$$
\theta \leftarrow \theta - \eta \cdot \mathrm{sign}(\nabla_\theta \mathcal{L}).
$$

若 $\alpha_l>0$，则：

$$
\mathrm{sign}(\nabla_\theta(\alpha_l\mathcal{L}))
=
\mathrm{sign}(\alpha_l\nabla_\theta\mathcal{L})
=
\mathrm{sign}(\nabla_\theta\mathcal{L}).
$$

因此，单纯把正标量乘到单个 block loss 上，理论上不改变 SignSGD 的更新方向。除非启用 momentum、Adam、梯度裁剪、动态停止或其他幅值敏感机制，否则 loss-scalar LALW 可能不改变优化轨迹。

为使 LALW 的思想在 SignSGD 下真实生效，正式投稿版应改成 layer-adaptive learning rate，记为 LALR：

$$
\eta_l=\eta_0\cdot \phi(\alpha_l),
$$

例如：

$$
\phi(\alpha_l)=
\mathrm{clip}(\alpha_l^\rho,\eta_{\min},\eta_{\max}).
$$

此时即使使用 SignSGD，更新步长也会按层变化：

$$
\theta_l \leftarrow
\theta_l-\eta_l\cdot\mathrm{sign}(\nabla_{\theta_l}\mathcal{L}_l).
$$

本文实验表仍报告当前 `LALW+ALS` 结果，因为这是已有完整评测；但方法讨论与附录明确要求投稿前补充 LALW no-op sanity check 和 LALR 重跑结果。

### 4.7 最终方法族

本文讨论的方法族如下：

| 方法 | 中间层 | 末层 | 自适应信息 |
|---|---|---|---|
| W4-MSE | MSE | MSE | 无 |
| Naive-RKL | top-K 非法 RKL | top-K 非法 RKL | 无 |
| Band-RKL | Band-RKL | Band-RKL | 无 |
| LOQ | Huber 或 MSE | Band-RKL + FKL | 层功能分派 |
| ALS | MSE/Huber 自动选择 | Band-RKL + FKL | kurtosis |
| LALW+ALS | loss-scalar LALW + ALS | Band-RKL + FKL | kurtosis + outlier ratio |
| 建议投稿版 LALR+ALS | layer-wise LR + ALS | Band-RKL + FKL | optimizer-effective 层自适应 |

## 5 实验设置

### 5.1 模型与量化配置

主要实验使用 Qwen3-8B。量化配置为：

| 项 | 值 |
|---|---|
| 权重量化 | W4A16 |
| group size | 128 |
| 校准样本数 | 128 |
| 序列长度 | 512 |
| 逐块优化轮数 | 200 |
| batch size | 8 |
| Band-RKL top-K | 64 |
| temperature | 0.65 |
| forward KL 权重 | 0.1 |
| 中间层 lr | 0.005 |
| 末层 lr | 0.0025 |
| lr scheduler | cosine, eta_min=5% |

### 5.2 校准集

我们使用三类校准集：

1. **Pile-10k**：通用英文文本，作为域内校准。
2. **Arabic**：阿拉伯语数据，作为跨语言校准偏移。
3. **GSM8K**：数学推理数据，作为任务域偏移。

所有方法在相同校准集、相同样本数和相同量化配置下比较。

### 5.3 评测任务

标准评测包括 7 个任务：

- AGIEval
- MMLU
- GSM8K
- BBH
- TruthfulQA MC2
- ARC Challenge
- MathQA

困难任务包括：

- DROP：阅读理解与离散推理。
- IFEval：指令遵循，格式敏感。
- HumanEval Plus：代码生成，pass@1。

报告中 “gap” 表示相对 FP 的退化比例；负 gap 表示量化模型分数超过该次 FP 评测值。

## 6 实验结果

### 6.1 Naive-RKL 崩溃与 Band-RKL 修复

首先比较 W4-MSE、Naive-RKL 和 Band-RKL。结果如下：

| 方法 | 完成度 | 10 任务均值 | GSM8K | BBH | 相对 W4-MSE |
|---|---:|---:|---:|---:|---:|
| W4-MSE | 10/10 | 0.6718 | 0.8848 | 0.7807 | 0.0000 |
| Naive-RKL | 10/10 | 0.4005 | 0.0227 | 0.0003 | -0.2713 |
| Band-RKL | 10/10 | 0.6625 | 0.8848 | 0.7521 | -0.0093 |
| Band-RKL lr x0.25 | 10/10 | 0.6627 | 0.8764 | 0.7481 | -0.0091 |
| Band-RKL rel-p | 10/10 | 0.6636 | 0.8779 | 0.7655 | -0.0082 |
| MSE+Band-RKL | 10/10 | 0.6658 | 0.8643 | 0.7710 | -0.0060 |

Naive-RKL 的失败非常明显。它并不是小幅退化，而是在 GSM8K 和 BBH 上接近崩溃。这验证了第一个判断：分布对齐损失必须先保证概率支撑合法。Band-RKL 修复后，10 任务均值恢复到 0.6625，说明目标合法性是必要条件。

不过，Band-RKL 仍略低于 W4-MSE。这说明“分布对齐”不是越多越好。单纯用分布目标替代所有 hidden alignment，可能会破坏中间层表示流形。因此，需要 LOQ 的接口分层策略。

### 6.2 标准任务：三种校准 setting 下的 LALW+ALS

#### Pile-10k 校准

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5501 | 0.7215 | 0.8757 | 0.7853 | 0.5402 | 0.5580 | 0.4891 | 0.6457 | +0.87% |
| LOQ | 0.5521 | 0.7213 | 0.8757 | 0.7767 | 0.5395 | 0.5520 | 0.4670 | 0.6406 | +1.38% |
| LALW | 0.5526 | 0.7185 | 0.8810 | 0.7765 | 0.5335 | 0.5725 | 0.4747 | 0.6442 | +1.02% |
| ALS | 0.5530 | 0.7213 | 0.8764 | 0.7873 | 0.5434 | 0.5572 | 0.4670 | 0.6437 | +1.08% |
| LALW+ALS | 0.5512 | 0.7198 | 0.8795 | 0.7795 | 0.5388 | 0.5648 | 0.4891 | 0.6461 | +0.83% |

Pile-10k 下，LALW+ALS 均值 0.6461，略高于 W4-MSE 的 0.6457，但差距很小。这个 setting 说明自适应方法不会明显破坏域内性能，但不能单独构成强证据。

#### Arabic 跨语言校准

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5450 | 0.7180 | 0.8810 | 0.7692 | 0.5435 | 0.5418 | 0.4700 | 0.6383 | +1.61% |
| LOQ | 0.5489 | 0.7166 | 0.8704 | 0.7564 | 0.5364 | 0.5452 | 0.4616 | 0.6336 | +2.08% |
| LALW | 0.5564 | 0.7203 | 0.8688 | 0.7667 | 0.5325 | 0.5461 | 0.4777 | 0.6383 | +1.61% |
| ALS | 0.5455 | 0.7202 | 0.8749 | 0.7669 | 0.5461 | 0.5614 | 0.4848 | 0.6428 | +1.16% |
| LALW+ALS | 0.5472 | 0.7160 | 0.8870 | 0.7784 | 0.5465 | 0.5580 | 0.4817 | 0.6450 | +0.94% |

Arabic 是最支持本文假设的标准 setting。W4-MSE 均值为 0.6383，LALW+ALS 提升到 0.6450，接近 Pile 域内量化水平。特别是 ARC Challenge 从 0.5418 提升到 0.5580，BBH 从 0.7692 提升到 0.7784。

#### GSM8K 跨任务校准

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5514 | 0.7159 | 0.8810 | 0.7882 | 0.5353 | 0.5657 | 0.4727 | 0.6443 | +1.01% |
| LOQ | 0.5502 | 0.7173 | 0.8817 | 0.7785 | 0.5480 | 0.5776 | 0.4824 | 0.6480 | +0.64% |
| LALW | 0.5578 | 0.7177 | 0.8704 | 0.7902 | 0.5455 | 0.5614 | 0.4744 | 0.6453 | +0.91% |
| LALW+ALS | 0.5461 | 0.7162 | 0.8817 | 0.7851 | 0.5433 | 0.5614 | 0.4921 | 0.6466 | +0.78% |

GSM8K setting 下，LOQ 均值 0.6480，高于 LALW+ALS 的 0.6466。这个结果提醒我们：自适应方法不是全场景最优，且 LALW+ALS 的收益依赖校准域与任务组合。论文应避免宣称“最终方案全面胜出”。

### 6.3 困难任务：HumanEval Plus 与 DROP 的鲁棒性信号

#### Pile-10k 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.1039 | 0.1100 | 0.1301 | +6.0% | -17.6% |
| IFEval | 0.2311 | 0.1941 | 0.2107 | 0.1922 | +16.0% | +16.8% |
| HumanEval Plus | 0.5976 | 0.5122 | 0.6159 | 0.6037 | +14.3% | -1.0% |

#### Arabic 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.0866 | 0.0883 | 0.1033 | +21.7% | +6.6% |
| IFEval | 0.2311 | 0.2495 | 0.2403 | 0.2348 | -8.0% | -1.6% |
| HumanEval Plus | 0.5976 | 0.5305 | 0.6220 | 0.6220 | +11.2% | -4.1% |

#### GSM8K 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.0948 | 0.1076 | 0.1013 | +14.3% | +8.4% |
| IFEval | 0.2311 | 0.1922 | 0.2218 | 0.1922 | +16.8% | +16.8% |
| HumanEval Plus | 0.5976 | 0.5549 | 0.5915 | 0.6159 | +7.1% | -3.1% |

困难任务提供了比标准均值更强的信号。HumanEval Plus 对 top-1 token 预测极其敏感，W4-MSE 在三种校准集上都有 7% 到 14% 的 gap，而 LALW+ALS 达到或超过 FP。DROP 在 Arabic 校准下也显示明显偏移敏感性：W4-MSE gap 为 21.7%，LALW+ALS 降到 6.6%。

IFEval 的表现不稳定，部分量化模型反超 FP。由于 IFEval 更依赖格式遵循和解析细节，它不宜作为本文主结论的核心依据。

### 6.4 后续 SimSelect-LOQ 结果

0626 后续实验尝试基于 hidden-state 相似度选择接近末层的中间层加入 Band-RKL。结果并非稳定优于 LALW+ALS：

| 校准集 | LALW+ALS 7 任务均值 | SimSelect-LOQ 7 任务均值 |
|---|---:|---:|
| Pile | 0.6461 | 0.6447 |
| Arabic | 0.6450 | 0.6426 |
| GSM8K | 0.6466 | 0.6474 |

这说明：虽然深层 hidden-state 与末层更接近，但将 Band-RKL 扩展到中间层仍可能伤害 BBH 等多步推理任务。接口感知分布对齐需要更精细的层选择，而不是简单扩大 distribution loss 范围。

## 7 分析与讨论

### 7.1 为什么 Band-RKL 修复有效但不是最终答案

Band-RKL 解决的是“损失定义是否合法”的问题。它把 top-K 与 tail mass 放到统一概率单纯形上，使 reverse KL 恢复非负性。这能避免 Naive-RKL 的负 loss 和崩溃。

但 Band-RKL 本身并不保证优于 MSE。对中间层而言，词表分布投影是人为诊断接口，而不是模型真实输出接口。若过度使用分布对齐，可能迫使中间 hidden state 提前承担 token prediction 功能，从而损害后续层需要的表示结构。因此，Band-RKL 是必要组件，但必须配合层级分派。

### 7.2 为什么 LOQ 的分层思想重要

LOQ 的核心不是“用 KL 替代 MSE”，而是“在正确接口处用正确目标”。中间层对齐表示流形，末层对齐 token distribution。这符合 Transformer 的功能分层，也避免了所有层共享一个损失函数的粗暴假设。

从结果看，LOQ 在 GSM8K 校准下标准任务均值最高，说明固定分层策略本身已经有价值。但 LOQ 在 Arabic setting 下表现较差，说明固定中间层 Huber 并不足以适应所有 domain shift。

### 7.3 ALS 为什么比纯 LALW 更可信

ALS 改变的是损失函数形式。高 kurtosis 层使用 Huber，低 kurtosis 层使用 MSE。这会改变梯度方向和误差响应曲线，因此即使使用 SignSGD 也可能影响更新轨迹。

相比之下，当前 loss-scalar LALW 在 SignSGD 下可能不改变梯度符号。因而，在当前证据中，ALS 是更可信的自适应机制。LALW 的思想仍有价值，但实现必须改为 optimizer-effective 形式。

### 7.4 当前结果如何支撑论文 claim

本文当前可以支撑的 claim 是：

1. 逐块量化中的分布损失不能直接以未归一化 top-K KL 形式使用。
2. Band-RKL 能修复 Naive-RKL 的合法性问题，并避免严重崩溃。
3. 末层分布对齐与中间层 hidden alignment 的分层设计是合理的。
4. 基于权重 heavy-tail 的自适应损失选择在 calibration shift 下有潜力。
5. 在 Qwen3-8B 的 Arabic shift 和困难任务上，LALW+ALS 实验版本显示了鲁棒性改善。

当前不应强行支撑的 claim 是：

1. LALW loss-scalar 是独立有效机制。
2. LALW+ALS 全场景最优。
3. 结果已经足够证明跨模型泛化。
4. 当前版本已经达到 ICLR main 实验充分性标准。

## 8 局限性

### 8.1 单模型与单 seed

主要完整结果来自 Qwen3-8B。缺少 Qwen3-4B、Qwen3-14B、LLaMA/Mistral 等模型族验证。当前实验也主要是单 seed，无法估计 calibration sampling variance。

### 8.2 LALW 机制风险

当前 LALW 将正标量乘到单 block loss 上，但默认优化器为 momentum=0 的 SignSGD，理论上不会改变梯度符号。因此，需要补充：

- `alpha=1` 与 current alpha 的 checkpoint 对比。
- layer-wise LR 版本重跑。
- Adam 或 momentum setting 下的对照。

### 8.3 Baseline 不足

当前主要对比内部 MSE、LOQ、Band-RKL 和自适应变体。正式投稿需要补充 GPTQ、AWQ、OmniQuant、AutoRound official recipe 等强 baseline。

### 8.4 任务与指标波动

HumanEval Plus、DROP、IFEval 等任务对解码、评测脚本和样本方差敏感。尤其 IFEval 出现量化模型反超 FP 的情况，需要谨慎解释。

### 8.5 Domain shift taxonomy 不完整

当前只覆盖 Pile、Arabic、GSM8K 三类校准。更完整研究应覆盖代码校准、指令校准、长文本校准、多语言混合校准和对话校准。

## 9 结论

本文研究了大语言模型逐块量化中的损失函数设计，重点关注 calibration domain shift 下的鲁棒性。我们发现，朴素 top-K RKL 因未定义在合法概率单纯形上，会产生负 loss 并导致下游严重崩溃。Band-RKL 通过 top-K + tail bucket 的合法化截断分布修复了这一问题。进一步地，LOQ 将中间层 hidden alignment 与末层 output distribution alignment 分开，避免了对中间层施加反事实词表监督。基于层级 kurtosis 的 ALS 则为 heavy-tail 层选择更鲁棒的 Huber loss。

当前实验显示，在 Qwen3-8B W4A16 设置下，LALW+ALS 在 Arabic 跨语言校准和 HumanEval Plus、DROP 等困难任务上具有明显鲁棒性信号。但由于 LALW loss-scalar 在 SignSGD 下可能不生效，且当前实验仍缺少多模型、多 seed、强 baseline 对比，本文不把当前结果包装为最终可投 ICLR 结论。更稳妥的下一步是将 LALW 改为 layer-wise learning rate 或其他 optimizer-effective adaptation，并围绕 Band-RKL、LOQ、ALS 构建更系统的跨模型证据。

## 可复现性声明

当前实验基于仓库 `code/` 中的 AutoRound 代码与 `research_rkd/` 研究脚本。主要配置如下：

- 模型：`/data01/datasets/Qwen3-8B`
- 量化：W4A16，group size 128
- 校准：128 samples，sequence length 512
- 迭代：200 iters
- Band-RKL：top-K 64，temperature 0.65
- 末层 forward KL 权重：0.1
- 中间层 learning rate：0.005
- 末层 learning rate：0.0025
- scheduler：cosine，eta_min=5%

关键代码位置：

- Band-RKL loss：`code/research_rkd/research_0605/scripts/loss_functions.py`
- LOQ hidden losses：`code/research_rkd/research_0609/scripts/hidden_losses.py`
- LALW/ALS 实验实现：`code/research_rkd/research_0612/scripts/quantize_adaptive.py`
- 权重分布分析：`code/research_rkd/research_0612/scripts/analyze_weight_distribution.py`
- SignSGD 实现：`code/auto_round/sign_sgd.py`

正式投稿前建议将研究脚本整理成统一入口，并提供固定配置文件与结果收集脚本。

## 伦理声明

本文研究目标是降低大语言模型部署成本，提高量化模型在校准域偏移下的稳定性。该技术可能降低模型部署门槛，同时也可能让能力更强的模型更容易被大规模部署。本文不引入新的数据收集，也不涉及用户隐私数据。潜在风险主要来自被量化模型本身的生成能力与部署场景，应由模型提供方和应用方继续遵守安全评估、内容治理和合规要求。

## 参考文献

1. Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.
2. Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.
3. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Xingyu Dang, Song Han. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.
4. Shao et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models.
5. Guangxuan Xiao et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.
6. AutoRound / SignRound project documentation and local research reports in `code/research_rkd/`.

# 附录 A：算法伪代码

## A.1 Band-RKL

```text
Input:
  ref_hidden h
  quant_hidden h_hat
  final norm Norm
  LM head W_head
  temperature tau
  top-K K

1. p = softmax(W_head Norm(h) / tau)
2. q = softmax(W_head Norm(h_hat) / tau)
3. idx = topK(p, K)
4. p_top = gather(p, idx)
5. q_top = gather(q, idx)
6. p_tail = 1 - sum(p_top)
7. q_tail = 1 - sum(q_top)
8. p_band = normalize(concat(p_top, p_tail))
9. q_band = normalize(concat(q_top, q_tail))
10. loss = sum_i q_band_i log(q_band_i / p_band_i)
Output:
  Band-RKL loss
```

## A.2 LOQ

```text
For block l = 0 ... L-1:
  if l < L-1:
      optimize hidden loss:
          MSE or Huber between quant hidden and FP hidden
  else:
      optimize output distribution loss:
          Band-RKL(q || p) + lambda * Band-FKL(p || q)
```

## A.3 ALS

```text
Input:
  FP model weights
  transformer layers 0 ... L-1

1. For each layer l:
      flatten all weight tensors inside block l
      compute kurtosis kappa_l
      compute outlier ratio r_l
2. threshold = median({kappa_l})
3. For each layer l:
      if kappa_l > threshold:
          hidden loss = Huber
      else:
          hidden loss = MSE
```

## A.4 建议修订版 LALR

```text
Input:
  base learning rate eta_0
  layer difficulty alpha_l
  exponent rho
  lr bounds eta_min, eta_max

For each layer l:
  eta_l = eta_0 * clip(alpha_l^rho, eta_min, eta_max)
  run SignSGD update:
      theta_l = theta_l - eta_l * sign(grad_l)
```

# 附录 B：关键实现审计

## B.1 当前 LALW 代码路径

当前 `quantize_adaptive.py` 中，LALW 作用于 hidden loss：

```python
loss_weight = 1.0
if not is_last and adaptive_mode in ("lalw", "lalw_als"):
    layer_info = lalw_weights.get(block_name, {})
    loss_weight = layer_info.get("alpha_weight", 1.0)

return hidden_loss * loss_weight
```

## B.2 默认优化器

AutoRound base compressor 默认返回 SignSGD：

```python
def _get_optimizer(self, optimizer):
    return SignSGD
```

SignSGD 更新为：

```python
param.add_(torch.sign(d_p), alpha=-lr)
```

CLI 默认 momentum 为 0：

```python
--momentum default=0
```

因此，若不启用 momentum 或 Adam，单纯 loss scalar 不改变 sign update。

# 附录 C：建议补充实验

## C.1 LALW no-op sanity check

必须补以下实验：

| 实验 | 目的 |
|---|---|
| LOQ baseline | 固定 Huber + 末层 Band-RKL |
| LALW alpha=1 | 验证 LALW 代码路径是否引入其他差异 |
| LALW current alpha | 检查 alpha 是否真的改变 checkpoint |
| LALR current alpha | 检查 layer-wise LR 是否产生稳定收益 |

若 `alpha=1` 与 current alpha checkpoint 完全相同或指标只在噪声内波动，则不能声称 loss-scalar LALW 有效。

## C.2 多模型矩阵

建议最小补充：

| 模型 | 目的 |
|---|---|
| Qwen3-4B | 快速验证趋势 |
| Qwen3-8B | 主模型，补 seed |
| Qwen3-14B | 扩大规模 |
| LLaMA/Mistral 7B 或 8B | 验证非 Qwen 泛化 |

## C.3 多 seed

建议每个关键 setting 至少 3 个 calibration seed：

- Pile
- Arabic
- GSM8K
- W4-MSE
- LOQ
- ALS
- LALR+ALS

报告 mean/std，并对主要提升做 paired comparison。

## C.4 强 baseline

建议补：

- AutoRound official recipe
- GPTQ
- AWQ
- OmniQuant

统一：

- calibration sample count
- group size
- bit width
- eval harness
- model checkpoint

# 附录 D：当前结果适合如何包装

当前最稳论文标题方向：

> Interface-Aware Distribution Alignment for Robust Blockwise Quantization under Calibration Shift

中文可写为：

> 面向校准域偏移鲁棒性的接口感知逐块量化损失设计

最稳 claim：

1. Naive distribution alignment can catastrophically fail in blockwise quantization.
2. Legal band distribution alignment fixes the failure.
3. Output distribution alignment should be interface-aware rather than applied to all layers.
4. Heavy-tail-aware loss selection is a promising adaptation signal.

不建议当前版本使用的强 claim：

1. LALW+ALS is universally best.
2. Loss-weight LALW is independently effective under SignSGD.
3. Current evidence is sufficient for ICLR main acceptance.

# 附录 E：面向正式 ICLR 版本的改写计划

1. 将方法名从 LALW+ALS 改成更准确的 `LOQ-ALS` 或 `LOQ-LALR-ALS`。
2. 删除或弱化 loss-scalar LALW 的强机制表述。
3. 在主实验中加入 LALR 重跑结果。
4. 增加多模型、多 seed、强 baseline。
5. 将 SimSelect-LOQ 放入 ablation，说明“更多分布对齐层不一定更好”。
6. 将 HumanEval Plus 和 DROP 作为重点困难任务，但避免把超过 FP 的结果解释过满。
7. 在 appendix 提供完整配置、命令、日志路径和失败实验。
