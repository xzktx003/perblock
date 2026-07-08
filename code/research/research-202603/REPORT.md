# 2026-03 Calibration Research Report

本报告整合了 research 目录下 20260322、20260323、20260323-v2、20260324 四轮研究的主要发现，并补充一轮新的校准集多样性分析。新增分析与制图统一由 calib_bench 环境中的脚本生成：

- analyze_calibration_research.py
- summary_metrics.json
- figures/closed_loop_progression.png
- figures/diversity_metric_heatmap.png
- figures/prototype_assignment_stacked.png
- figures/diversity_vs_generalization.png

结论先行：当前最稳的路线不是 token-level 在线引导，而是 20260323-v2 形成的“自生成候选池 + sequence-level all-block 梯度指导筛样”。这条路线同时满足两件事：

1. 它把校准集从单域数据扩展成高覆盖、多原型的宽分布集合。
2. 它又通过梯度响应约束，把这种宽覆盖压回到对量化最有用的响应区域，因此量化后泛化显著提升。

其中，最关键的定量结果是：

- 20260322 的 poolmatch 使 mean CE gap vs FP 从最佳单域的 0.0480 降到 0.0294，改进 38.7%。
- 20260323 的 pool_center 在 8 个 sampled 外部任务上达到 0.3730，优于所有单域量化模型。
- 20260323-v2 的 self_guided 达到 0.4289，几乎追平 FP 的 0.4299，并显著优于 self_random 的 0.3924。
- 20260324 的 poe_full 只有 0.3577，说明在线 token guidance 在当前实现下还没有稳定越过 sequence-level reranking。

## 1. Motivation

### 1.1 问题本质

低比特量化真正困难的不是“把误差压低”，而是“把误差压在不会系统性伤害泛化的位置”。

如果校准集只覆盖某一个窄 domain，那么量化器看到的激活范围、残差流形、注意力模式、MLP 饱和区间都会偏向这个 domain；量化参数会对该 domain 过拟合，而对其它输入分布的误差控制不足。于是最终现象常常是：

1. 单域任务内 loss 看似稳定。
2. 一旦换到推理、知识、代码、医学、中文考试等外部分布，性能突然掉得更快。

因此，研究的核心不是“有没有校准数据”，而是“校准数据是否覆盖了量化后最敏感的响应方向”。

### 1.2 为什么不能只看文本表面多样性

直觉上，多样性越高越好，但文本表面多样性并不等价于量化有用性。一个集合可以：

1. 词汇表看起来很多。
2. 语义上也很分散。
3. 但对网络内部真正引发量化敏感性的梯度响应却很弱。

反过来，一个样本即便只是普通的问答、百科、推理或代码文本，只要它能激活对量化敏感的 block 响应通路，它就比“表面花哨但内部不敏感”的样本更有校准价值。

这正是本系列研究从“文本 domain”逐步走向“梯度响应”的原因。

### 1.3 为什么用梯度衡量校准集质量

量化后的模型可写为：

$$
Q(\theta) = \theta + \delta\theta,
$$

其中 $\delta\theta$ 是量化扰动。对任一样本 $x$，其损失增量为：

$$
\Delta \ell(x)
= \ell(Q(\theta); x) - \ell(\theta; x).
$$

对 block hidden state 做一阶展开，记第 $l$ 个 block 输入为 $h_l(x)$，对应梯度为：

$$
g_l(x) = \nabla_{h_l} \ell(\theta; x),
$$

则有

$$
\Delta \ell(x)
\approx \sum_{l=1}^{L} g_l(x)^\top \delta h_l(x) + O(\|\delta h\|^2).
$$

由 Cauchy-Schwarz 不等式，得到上界：

$$
|\Delta \ell(x)|
\le
\sum_{l=1}^{L}\|g_l(x)\|_2 \cdot \|\delta h_l(x)\|_2 + O(\|\delta h\|^2).
$$

这说明：

1. 对量化误差最敏感的样本，必然在某些 block 上具有更强或更有代表性的梯度响应。
2. 如果校准集能覆盖这些响应方向，量化器就更可能学到对泛化有效的缩放与舍入参数。

因此，梯度不是附属统计量，而是量化敏感性的一阶代理量。

## 2. Research Storyline

下面这张研究树形图描述了整个月的主线推进。

```mermaid
flowchart TD
    A[校准集问题定义] --> B[单域校准集是否过窄]
    B --> C[不能只看文本来源]
    C --> D[寻找量化敏感性的内部指标]
    D --> E[20260322: first-block whole-model gradient]
    E --> F[发现 pool matching 与闭环 CE gap 强相关]
    F --> G[20260323: 扩展到 all-block response profile]
    G --> H[发现关键是传播强度 + 覆盖 + 慢衰减形状]
    H --> I[20260323-v2: 自生成候选池]
    I --> J[sequence-level gradient-guided reranking]
    J --> K[self_guided 接近 FP]
    K --> L[20260324: token-level online guidance]
    L --> M[方法推进成立]
    M --> N[但 decoding 质量坍缩导致泛化退步]
```

把它改写成一句更完整的研究故事就是：

1. 先确认单域校准集确实太窄。
2. 再确认“真正有用的不是文本标签，而是对量化扰动的梯度响应”。
3. 然后把观察对象从 first block 扩展到 all-block profile。
4. 接着把现成校准集选择问题，转化成 data-free 的自生成 + 梯度指导筛样问题。
5. 最后尝试把 sequence-level reranking 推到 decoding-time guidance，但发现在线引导的实现质量还不够稳定。

## 3. Mathematical Framework

### 3.1 All-block response 的定义

对样本 $x$，定义第 $l$ 个 block 输入梯度能量：

$$
r_l(x) = \|g_l(x)\|_2^2.
$$

对应的 all-block 响应向量为：

$$
r(x) = [r_1(x), r_2(x), \dots, r_L(x)] \in \mathbb{R}_{+}^{L}.
$$

归一化 profile 为：

$$
u(x) = \frac{r(x)}{\|r(x)\|_1}.
$$

其中：

- $\|r(x)\|_1$ 衡量总体响应强度。
- $u(x)$ 衡量响应如何在各个 block 上分布。
- $\log r_l(x)$ 的一阶差分和二阶差分描述衰减速度与平滑度。

这正对应 20260323 之后实际使用的三类信号：

1. strength
2. coverage / effective blocks
3. shape / slow-decay profile

### 3.2 命题一：梯度 profile 是量化鲁棒性的可操作代理量

**命题 1** 设量化后 hidden perturbation 满足 $\|\delta h_l(x)\|_2 \le \epsilon_l(x)$，则任一样本的损失上升满足：

$$
|\Delta \ell(x)|
\le
\sum_{l=1}^{L}\sqrt{r_l(x)}\,\epsilon_l(x) + O(\|\delta h\|^2).
$$

**证明** 由前述一阶展开：

$$
\Delta \ell(x)
= \sum_l g_l(x)^\top \delta h_l(x) + O(\|\delta h\|^2).
$$

对每一项使用 Cauchy-Schwarz：

$$
|g_l(x)^\top \delta h_l(x)|
\le \|g_l(x)\|_2 \cdot \|\delta h_l(x)\|_2
= \sqrt{r_l(x)}\,\|\delta h_l(x)\|_2.
$$

求和即可得到结论。

这说明，我们需要的不是“任意多样本”，而是“覆盖高响应方向、慢衰减方向、深层可传播方向”的样本。

### 3.3 命题二：自生成候选池会天然提高 domain 覆盖

把潜在 domain 记为 $z \in \{1, \dots, K\}$。假设模型先验或其局部采样分布可近似表示为：

$$
P_G(x) = \sum_{k=1}^{K} \pi_k P_k(x), \qquad \pi_k > 0,
$$

其中 $P_k$ 表示不同领域、体裁或任务风格的隐式子分布。

定义校准集 $S$ 在 $K$ 个原型上的经验占比为 $\hat p_k(S)$，原型熵定义为：

$$
H_{\mathrm{proto}}(S)
=
-\frac{1}{\log K}
\sum_{k=1}^{K}
\hat p_k(S)\log \hat p_k(S).
$$

定义有效覆盖率：

$$
C_{\mathrm{eff}}(S)=\frac{\exp(H_{\mathrm{proto}}(S)\log K)}{K}.
$$

**命题 2** 对任一单域集合 $S_j \sim P_j$，有 $H_{\mathrm{proto}}(S_j)=0$。而对自生成候选池 $S_n \sim P_G$，由大数定律可得：

$$
\hat p_k(S_n) \xrightarrow[]{a.s.} \pi_k,
$$

于是

$$
H_{\mathrm{proto}}(S_n) \xrightarrow[]{a.s.} -\frac{1}{\log K}\sum_{k=1}^{K}\pi_k\log\pi_k > 0.
$$

**结论** 只要生成分布对多个潜在 domain 都有正概率支持，自生成候选池的 domain 覆盖严格优于单域校准集。

这就是“为什么生成方式能提升校准集多样性”的数学原因。

### 3.4 命题三：梯度指导把“宽覆盖”变成“可泛化的宽覆盖”

只提高 coverage 还不够，因为一个宽集合也可能包含大量对量化没用甚至有害的样本。于是我们再引入响应分布空间上的选择问题。

设目标分布在响应空间上的分布为 $P_T(u)$，校准集经验分布为 $\hat P_S(u)$。对任意 $L_f$-Lipschitz 的测试泛函 $f$，由 Kantorovich-Rubinstein 对偶可得：

$$
\left| \mathbb{E}_{P_T}[f(u)] - \mathbb{E}_{\hat P_S}[f(u)] \right|
\le L_f W_1(P_T, \hat P_S).
$$

如果筛样过程优先选择：

1. 与 pooled center 更接近的样本。
2. 具有更合理 strength / coverage / smoothness 的样本。
3. 且不过度牺牲生成质量。

那么它就等价于在降低 $W_1(P_T, \hat P_S)$ 的上界，从而降低量化后泛化损失的期望偏差。

这就是“为什么 guidance 会提升量化后泛化”的数学原因。

## 4. Experimental Progression

### 4.1 阶段一：20260322，first-block gradient pool matching

这一轮先解决两个问题：

1. 观察的梯度必须来自 whole-model loss 对 first block 输入的真实反传，而不是局部热力图替身。
2. 校准集效果必须做闭环验证，而不是只看相关性。

关键结果：

- centroid cosine vs mean CE gap 的 Pearson = -0.8151
- strength match to pool vs mean CE gap 的 Pearson = -0.8448
- pool matched robustness vs mean CE gap 的 Pearson = -0.8379

闭环结果更重要：

| 模型 | mean CE gap vs FP |
| --- | ---: |
| poolmatch | 0.0294 |
| wiki | 0.0480 |
| mmlu | 0.0481 |
| gpqa | 0.0553 |
| gsm8k | 0.0580 |
| humaneval | 0.0719 |

因此 20260322 给出的硬结论是：first-block 的 whole-model 梯度几何中心，不仅相关，而且可以闭环指导更优校准集生成。

### 4.2 阶段二：20260323，all-block response profile

20260322 仍然只看第一个 block，这对量化误差在深层传播的刻画不够完整。20260323 把观察对象扩展到整个 decoder stack 的 28 个 block 输入响应，并发现真正稳定的好样本具有三个特征：

1. 总体响应更强。
2. 响应在更多 block 可传播。
3. 对数响应衰减更慢、曲线更平滑。

在 8 个 sampled 外部任务上：

| 模型 | mean score |
| --- | ---: |
| fp | 0.4299 |
| pool_center | 0.3730 |
| gsm8k | 0.3530 |
| mmlu | 0.3296 |
| prior_free | 0.3158 |
| wiki | 0.2977 |
| gpqa | 0.2977 |
| humaneval | 0.2776 |

pool_center 相比最强单域基线 gsm8k 仍高 0.0201。这说明真正重要的是跨 block 的响应形状，而不是某一个 domain 的文本标签。

### 4.3 阶段三：20260323-v2，data-free self-generation + sequence-level reranking

这一轮把问题进一步推进：如果没有外部校准集，能否直接从模型自身生成候选池，再靠 all-block 梯度结构来筛样？

答案是肯定的，而且效果非常强：

| 模型 | mean score |
| --- | ---: |
| fp | 0.4299 |
| self_guided | 0.4289 |
| self_prior_free | 0.3974 |
| self_random | 0.3924 |
| pool_center | 0.3730 |
| gsm8k | 0.3530 |
| mmlu | 0.3296 |
| prior_free | 0.3158 |
| wiki | 0.2977 |
| gpqa | 0.2977 |
| humaneval | 0.2776 |

最关键的不是 self_guided 接近 FP，而是以下三层对照同时成立：

1. self_guided 比 supervised 的 pool_center 高 0.0559。
2. self_guided 比 self_random 高 0.0365。
3. self_guided 与 FP 只差 0.0010。

这证明生成本身解决了“数据来源受限”的问题，而梯度指导解决了“广度如何真正转化成泛化”的问题。

### 4.4 阶段四：20260324，token-level online guidance

这一步的方法意义很强，但结果没有超过 v2：

| 模型 | mean score |
| --- | ---: |
| fp | 0.4383 |
| poe_full | 0.3577 |

需要注意：这一轮评测 budget 为 limit=120，与 20260323-v2 的 limit=20 不能直接横比绝对值；但即便如此，它也没有表现出接近 FP 的闭环特征。

更关键的是补充分析发现 poe_full 的：

- Prototype entropy = 0.9132，仍然很高。
- Semantic spread = 0.9510，也不低。
- 但 Distinct-2 = 0.2087，MATTR-50 = 0.3200，明显发生文本退化。

这说明在线 guidance 的问题不在“覆盖不够广”，而在“解码质量坍缩让广度变成了低质量广度”。

## 5. Diversity Analysis of Calibration Sets

本报告新增了一组统一多样性指标，全部由 research-202603 下的新脚本生成。其目的是正式回答两个问题：

1. 现有校准集是不是确实 domain 偏窄？
2. 生成校准集是不是确实更宽？

### 5.1 指标设计

本轮采用两类指标：

**A. 覆盖类指标**

1. Prototype entropy：基于五个基准 domain 原型的分配熵。
2. Effective coverage：由原型熵推得的有效覆盖率。
3. Semantic pairwise distance：TF-IDF 语义空间内平均两两距离。
4. Semantic effective rank：语义协方差的有效秩。

**B. 表面多样性指标**

1. Distinct-2
2. MATTR-50

### 5.2 关键结论

图表见：

![Diversity Heatmap](./figures/diversity_metric_heatmap.png)

主要结论如下：

1. 所有单域数据集的 Prototype entropy 都是 0，因为它们天然只落在一个 domain 原型上。
2. pool_center 的 Prototype entropy = 0.9206，说明监督混合集确实显著改善了覆盖。
3. self_gen_pool 的 Prototype entropy = 0.9164，证明“自生成候选池”本身就具备高覆盖宽度。
4. self_guided 的 Prototype entropy = 0.9092，虽然比 pool_center 略低，但仍远高于任何单域校准集。
5. self_guided 的 Semantic spread = 0.9694，远高于单域集，说明它不只是跨域，而且在语义空间更分散。
6. self_random 的覆盖宽度与 self_guided 接近，但泛化显著更差，因此“宽”不是充分条件。

用一句话概括：

> 自生成解决了 support coverage，梯度指导解决了 response quality。

### 5.3 Prototype coverage 可视化

图表见：

![Prototype Assignment](./figures/prototype_assignment_stacked.png)

从原型分配比率来看：

- 单域 Wiki 完全塌缩到一个原型。
- Pool-Center 明显覆盖五个原型，且分布相对均衡。
- Self-Gen Pool、Self-Guided、Self-Random、PoE-Full 都分布在五个原型上，证明生成路径确实打破了单域限制。

其中，self_gen_pool 的原型分配为 [32, 16, 57, 13, 42]，self_guided 为 [22, 13, 44, 10, 39]。这说明 self_guided 并没有把候选池压回单域，而是在保留宽覆盖的同时做了高质量筛样。

## 6. Why Generated Calibration Improves Generalization

图表见：

![Diversity vs Generalization](./figures/diversity_vs_generalization.png)

这个散点图是本报告最重要的证据之一。它揭示了三个事实：

1. 单域集大多位于“低覆盖、低泛化”区域。
2. self_random 位于“高覆盖、中等泛化”区域。
3. self_guided 位于“高覆盖、高泛化”区域，而且几乎贴近 FP。

因此，最稳健的解释不是“diversity 越大越好”，而是：

$$
\text{good calibration} = \text{wide support} + \text{correct gradient response matching}.
$$

如果只有 wide support，没有 gradient matching，就会得到 self_random 这种“够宽，但不够准”的结果。

如果只有 gradient matching，没有宽 support，就会退化成某种窄域过拟合。

而 self_guided 的优势就在于它同时满足这两项。

## 7. Key Figures

### 7.1 研究进展总图

![Closed Loop Progression](./figures/closed_loop_progression.png)

这张图把四轮研究的闭环结果压缩成一页：

1. 20260322 先用 CE gap 验证 first-block metric 的闭环价值。
2. 20260323 把最优点推进到 all-block 的 pool_center。
3. 20260323-v2 进一步由 self_guided 几乎追平 FP。
4. 20260324 虽然把方法推进到 token-level，但暂时没有超越 v2。

### 7.2 多样性热图

见前面的 diversity heatmap。它负责证明“现有单域校准集确实窄，生成集确实宽”。

### 7.3 原型覆盖堆叠图

见前面的 prototype assignment 图。它负责证明“生成路径真正跨过了多个 domain 原型，而不是换一种方式重复单域文本”。

### 7.4 多样性-泛化散点图

见前面的 diversity vs generalization。它负责证明“仅有 coverage 不够，gradient guidance 才是把 diversity 转化为 quantized generalization 的桥梁”。

## 8. Interpretation of the Full Month

把四轮研究放在一起看，可以得到一条很清晰的技术判断：

### 8.1 已经被验证的部分

1. 梯度响应确实是校准集质量的有效代理量。
2. 从 first-block 扩展到 all-block 后，指标稳定性更强，闭环效果也更好。
3. 自生成候选池确实能把校准集从单域支持扩展为宽覆盖支持。
4. sequence-level 梯度指导筛样已经在 Qwen3-0.6B 上给出接近 FP 的结果。

### 8.2 仍需谨慎的部分

1. 20260323 与 20260323-v2 的外部评测仍是 sampled 版本，适合形成强趋势判断，但还不是最终 full-benchmark 定论。
2. 20260324 的 token-level online guidance 说明理论方向未必错，但当前实现还被 decoding 质量问题限制。
3. 生成集的表面多样性与内部有用性并不总是同步，因此后续必须继续保留梯度质量约束，而不能只靠文本表面统计量。

## 9. Failure Analysis of 20260324

20260324 的负面结果恰好帮助我们把路线收敛得更清楚。

poe_full 的问题不是 coverage 不足，而是：

1. Prototype entropy 高，但 lexical diversity 明显退化。
2. 在线 chunk guidance 会反复放大局部高分模式，导致重复模板、重复问答、重复短语。
3. 一旦生成质量坍缩，量化器虽然仍看到“某种多原型分布”，但这些样本的有效响应与真实泛化需求开始脱节。

所以 20260324 最有价值的结论不是“在线 guidance 失败了”，而是：

> online guidance 必须与更强的 anti-collapse decoding 机制联动，否则它会把梯度高分模式推成低质量重复模式。

## 10. Final Conclusion

本月研究可以压缩成四条最终结论。

### 结论一：为什么要用梯度

梯度是量化扰动导致损失上升的一阶代理量，因此校准集质量应该首先由梯度响应来刻画，而不是只由文本 domain 或词汇表差异来刻画。

### 结论二：为什么生成会提升多样性

在潜在多 domain 先验下，自生成候选池天然具备更广的 support。经验上，self_gen_pool 的 Prototype entropy 达到 0.9164，而单域集恒为 0，这已经形成了直接证据。

### 结论三：为什么 guidance 会提升量化后泛化

广度只是必要条件，不是充分条件。self_random 说明“够宽”但“不够准”时，泛化仍然受限；self_guided 说明在宽覆盖基础上加入梯度响应筛样，可以显著缩小量化后与 FP 的差距。

### 结论四：当前最优路线是什么

截至 2026-03，本仓库里最值得作为主线继续推进的方法是：

1. 先用自生成方式构造宽覆盖候选池。
2. 再用 sequence-level all-block 梯度响应进行筛样。
3. 暂时不要把在线 token guidance 当成主方案，而应把它作为后续研究支线。

## 11. Recommended Next Steps

1. 在更大评测预算下复核 20260323-v2，优先确认 self_guided 对 full benchmark 的稳定性。
2. 在 online guidance 中加入 anti-collapse 约束，例如 repetition-aware penalty、prototype-balanced beam regularization、long-range distinctness penalty。
3. 继续把 diversity 指标和 gradient 指标联合建模，避免后续方法只优化某一侧而出现“宽但无效”或“准但过窄”的偏置。