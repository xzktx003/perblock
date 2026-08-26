# QDQ-Trust：离散部署流形上的受约束量化器优化与反事实块认证

## 摘要

可学习后训练量化通常把舍入、截断和尺度写成连续变量，再用少量校准数据优化这些变量。训练过程因此发生在连续代理空间中，而部署模型由离散量化码及其反量化尺度共同决定。两种空间并不等价：很小的参数更新可能让大量权重跨过量化边界，较大的参数更新也可能停留在同一个量化单元。我们在低比特大语言模型上观察到，局部重构损失或词表蒸馏损失下降，并不能保证导出的 packed checkpoint 获得更低的端到端风险。

本文提出 QDQ-Trust，一个面向量化器参数优化的两阶段方法。第一阶段以可靠量化模型为锚点，在真实 quantize-dequantize 权重上定义信赖域。候选相对锚点的部署位移由锚点自身的量化误差归一化，从而同时约束整数码变化、尺度漂移及其实际幅度。优化目标沿用并修正本仓库已有的接口感知设计：中间 Transformer 块采用 Huber 响应重构，末端块经冻结的 terminal norm 和 LM head 后采用带尾部桶的双向 KL。第二阶段采用 Held-out Counterfactual Block Acceptance，简称 HCBA。该阶段从锚点出发，逐块换入候选专家，直接测量每个块在当前已接受集合下对完整模型验证 NLL 的条件边际贡献，只保留能够降低端到端风险的更新。全部全精度权重始终冻结，最终模型仍是标准低比特 checkpoint，不保留双模型、adapter 或额外推理分支。

在 Qwen3-4B-Instruct-2507 的 W3A16、group size 128 设置下，QDQ-Trust 将 WikiText-2 test PPL 从 AutoRound/MSE 的 15.90 降至 12.28，并将六项零样本任务宏平均从 61.15% 提升至 64.28%。HCBA 进一步把 test PPL 降至 11.99，在保持六任务宏平均的同时，将完整 GSM8K CoT flexible exact match 提升到 72.55%。相对同 token GPTQ，最终 PPL 降低 7.58%。Qwen3-8B 与 Meta-Llama-3-8B 的结果支持该方法在 W3 上的跨规模和跨架构有效性。我们也报告 W4 的混合结果和 W2 的全预算失败结果。它们表明该方法适用于量化边界频繁跨越但仍存在局部安全邻域的区间，而不是所有位宽上的通用改进。

**关键词：** 大语言模型量化；后训练量化；可学习舍入；部署流形；信赖域；反事实块选择

---

## 1 引言

### 1.1 研究背景

大语言模型推理需要存储并反复读取数十亿参数。权重量化把 FP16 或 BF16 权重映射到低比特表示，可以降低显存占用和内存带宽压力。与更新全部权重的量化感知训练相比，后训练量化只依赖少量无标签校准数据，更适合已有模型的快速部署。

GPTQ、AWQ、OmniQuant 和 AutoRound 分别从二阶补偿、激活感知缩放、等价变换和可学习舍入等角度改善后训练量化。AutoRound 一类方法尤其符合实际部署需求：全精度权重保持冻结，只优化 rounding、clipping 和 scale，导出后仍使用标准量化格式。然而，这类方法通常默认连续代理参数的平滑优化会带来部署模型的平滑变化。

这个默认假设在低位宽下并不成立。设冻结权重为 $W$，量化器参数为 $\phi$，实际部署权重为

$$
\widehat W(\phi)=Q_{\phi}(W).
$$

$Q_{\phi}$ 包含舍入、截断、整数码映射和反量化。它关于 $\phi$ 分段平滑，并在量化边界处发生离散跳变。连续参数空间中的距离因此不能准确描述两个导出 checkpoint 之间的差异。

### 1.2 仓库实验揭示的三个问题

本研究不是从一个预设公式出发，而是从仓库中已经复现的正负结果逐步收敛。

第一个问题是输出接口错位。朴素 top-k reverse KL 丢弃尾部概率质量，所得向量不再位于同一个概率单纯形，训练中会出现负损失。把中间层 hidden state 强行送入最终 LM head，也相当于把中间层当成真实 token 接口。仓库因此形成了 Band-RKL 和 Layerwise Output-aware Quantization，简称 LOQ：末端块使用合法的 top-k 加 tail bucket 分布，中间块仍保持隐藏表示。

第二个问题是稳健目标仍可能给出危险更新。Qwen3-4B W3 中，保留 Huber 与 Band-KL 路由目标但移除部署约束后，test PPL 为 18.59，六任务宏平均为 60.64%，两项都低于仓库 MSE。加入 post-QDQ 位移约束后，PPL 降至 12.28，宏平均升至 64.28%。行为目标能够指出有利方向，却不能单独控制离散量化边界。

第三个问题是块更新不可简单相加。一个更强的层次消费者投影候选在完整替换全部块后，validation PPL 从锚点的 12.84 恶化到 13.08；逐块反事实评估却发现，其中 13 个块具有稳定的正边际贡献。换言之，候选块的价值依赖已接受块集合及其下游消费者，局部训练损失不能替代端到端验证。

### 1.3 研究问题

本文研究以下问题：

> 当仓库已经存在一个可靠的低比特模型时，怎样利用行为感知目标继续优化量化器，同时避免跨越危险的部署边界，并只组合具有正端到端边际价值的块更新？

这个问题包含两个相互依赖的决策。训练阶段需要回答候选能离开锚点多远，组合阶段需要回答哪些局部更新值得进入最终模型。QDQ-Trust 处理前一个决策，HCBA 处理后一个决策。

### 1.4 主要贡献

本文的贡献如下。

1. 我们把可学习量化器的信赖域定义在真实 post-QDQ 部署权重上，并用锚点量化误差归一化位移。该约束直接作用于最终部署对象，而不是连续 scale 或 rounding logit。
2. 我们保留仓库中经验证的接口感知目标：中间块使用稳健响应重构，末端块使用合法的 Band-RKL/FKL。QDQ 信赖域使该目标在 W3 中从退化方向变为有效更新。
3. 我们提出 HCBA，以端到端留出 NLL 检验块更新在当前组合中的条件边际价值。完整候选可以失败，但其中有效块仍能被识别并导出为单一标准量化模型。
4. 我们给出相对锚点重构界、局部响应漂移界、多层传播界及 HCBA 的验证风险单调性。理论明确区分优化期抽样约束、导出后精确审计和测试泛化。
5. 实验覆盖 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B，并包含同 token GPTQ、完整六任务、GSM8K CoT、packed-code 审计以及 W4/W2 失败边界。

---

## 2 相关工作

### 2.1 大语言模型后训练量化

GPTQ 使用近似二阶信息逐列补偿权重量化误差。AWQ 根据激活统计保护少量显著权重。OmniQuant 联合学习 clipping 和等价变换。AutoRound 通过符号梯度优化舍入与截断参数。这些方法主要在局部重构或代理参数空间中优化量化模型。

本文不提出新的基础量化器。我们使用 AutoRound 的可训练量化参数与标准导出格式，研究代理更新和实际部署变化之间的几何失配。

### 2.2 小参数量化优化

FOCUS 只学习 FP4 scale relaxation 与细粒度尺度，CAT-Q 在三值量化中学习分布调制和阈值，BATQuant 学习与 MXFP4 block 对齐的变换和 clipping。这些方法说明，冻结模型权重后，量化器参数仍有可观的修复能力。

QDQ-Trust 关注另一项问题：多个量化参数共同变化时，如何限制最终反量化权重偏离可靠锚点的程度。该定义不依赖某一种 FP4 或三值硬件格式，只要求能够执行真实 QDQ 并读取导出的量化权重。

### 2.3 输出感知量化与仓库方法谱系

本仓库早期探索包括 Band-RKL、LOQ、Adaptive Loss Selection、Layer-Adaptive Loss Weighting 和 Layer-Adaptive Learning Rate。Band-RKL 修复了截断 reverse KL 的概率支持问题；LOQ 区分中间隐藏接口和末端词表接口；ALS 根据层级 heavy-tail 程度选择 MSE 或 Huber。

这些发现并非全部原样进入本文。当前方法直接在所有中间块使用 Huber，因此保留了 ALS 的稳健重构动机，但不再使用 kurtosis 阈值选择器。LALW 在默认 SignSGD 下不改变梯度符号，LALR 虽能改变 checkpoint，却没有通过完整七任务门槛。二者只作为机制诊断与负结果保留。本文的正向主线由 Band-RKL、LOQ、QDQ 部署约束和反事实块认证构成。

### 2.4 全参数 QAT 与推理保持

ReQAT 针对 FP4 推理中的低熵数字和操作符 token 进行 trace-aligned QAT。QUASAR 在全参数 QAT 中持续执行 saliency-weighted reconstruction。这类方法拥有更大的训练参数空间和数据预算，能够恢复或学习更强的推理能力。

本文只优化量化器参数，使用不足 0.1M token 的主实验数据，并保持标准 packed checkpoint。合理的比较目标是在低数据、量化器参数优化和零额外推理开销的约束下超过强 PTQ 基线，而不是把不同训练范式的绝对准确率混为同一排行榜。

### 2.5 块级重构与模型组合

块级重构降低了大模型 PTQ 的优化成本，但通常假设局部响应改善能够沿网络累积。模型融合或权重拼接方法则常用参数距离、启发式层选择或任务验证分数决定组合。HCBA 与它们的区别在于，候选块来自同一量化拓扑，评估对象是换入单个部署块后的完整模型风险，接受条件还依赖此前已经接受的块集合。

---

## 3 从原始发现到统一方法

### 3.1 合法的末端分布监督

给定浮点教师分布 $p$ 和量化模型分布 $q$，取教师 top-k 索引集合 $S_k$。将集合外的概率合并为一个 tail bucket：

$$
\bar p=\left(\{p_j\}_{j\in S_k},1-\sum_{j\in S_k}p_j\right),
$$

$$
\bar q=\left(\{q_j\}_{j\in S_k},1-\sum_{j\in S_k}q_j\right).
$$

$\bar p$ 与 $\bar q$ 位于同一个 $(k+1)$ 维概率单纯形。末端目标为

$$
\mathcal L_{\mathrm{term}}
=D_{\mathrm{KL}}(\bar q\|\bar p)
+\lambda_fD_{\mathrm{KL}}(\bar p\|\bar q).
$$

reverse KL 约束量化模型不要离开教师的高概率模式，较小的 forward KL 防止教师的重要模式被遗漏。

### 3.2 中间层需要保持真实接口

中间块的输出仍要经过后续 Transformer 层。将每个中间 hidden state 都投影到最终词表，相当于虚构一个不存在的消费者接口。我们对中间块采用

$$
\mathcal L_l^{\mathrm{mid}}
=\frac{1}{N}\sum_i
\operatorname{Huber}_{\kappa}
\left(h_{l,i}^{q}-h_{l,i}^{fp}\right),
\qquad l<L.
$$

Huber 在小误差区域保留平方损失的平滑性，在大误差区域降低异常 token 和通道的支配程度。该选择继承了 ALS 对 heavy-tail 层的观察，但删去了没有稳定收益的层级阈值切换。

### 3.3 行为目标和部署约束承担不同职责

组合后的接口感知目标为

$$
\mathcal L_{\mathrm{route}}
=\sum_{l=1}^{L-1}\mathcal L_l^{\mathrm{mid}}
+\mathcal L_{\mathrm{term}}.
$$

$\mathcal L_{\mathrm{route}}$ 决定优化方向。它本身不限制一次更新会改变多少量化码，也不限制反量化尺度的共同漂移。QDQ-Trust 因此不再增加另一个蒸馏损失，而是约束候选在真实部署空间中的移动。

---

## 4 方法

### 4.1 问题定义与训练范围

设 Transformer 包含 $L$ 个待量化块。第 $l$ 个块的全精度权重为 $W_l$，量化器参数为

$$
\phi_l=\{\phi_l^{\mathrm{round}},
\phi_l^{\mathrm{clip}},
\phi_l^{\mathrm{scale}}\}.
$$

部署权重记为

$$
\widehat W_l(\phi_l)=Q_{\phi_l}(W_l).
$$

全部 $W_l$ 固定且不进入优化器。训练只更新 $\phi_l$。导出时丢弃松弛变量，只保存标准整数码、scale 和必要的 zero-point。

### 4.2 可靠量化锚点

令 $\phi_l^0$ 表示仓库量化流程产生的锚点参数，

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),
\qquad
E_l^0=W_l-\widehat W_l^0.
$$

W2/W3 实验保留 AutoRound activation-imatrix scale search 和 WrapperV2 初始化，但在 runner 构造后重新绑定实际目标。扩展内部的 trimmed-MSE 不进入本文目标。初始化器、wrapper、目标、部署约束和可训练参数范围均写入 checkpoint provenance。

### 4.3 锚点误差归一化的 QDQ 信赖域

候选相对锚点的真实部署位移为

$$
D_l(\phi_l)=
\widehat W_l(\phi_l)-\widehat W_l^0.
$$

QDQ-Trust 约束

$$
\rho_l(\phi_l)
=\frac{\|D_l(\phi_l)\|_F^2}
{\|E_l^0\|_F^2+\epsilon}
\le\delta_l.
$$

分子直接计算 post-QDQ 权重差，因此整数码翻转和 scale 变化都会进入同一个度量。分母由该层锚点自身的量化误差给出，使 $\delta_l$ 成为无量纲预算。量化误差小的层受到更严格的绝对保护，误差较大的层允许更大的绝对搜索空间。

完整优化问题为

$$
\min_{\phi}\mathcal L_{\mathrm{route}}(\phi),
\qquad
\text{s.t. }\rho_l(\phi_l)\le\delta_l,\ \forall l.
$$

### 4.4 离散可行域中的有限网格投影

优化器给出 $\phi_l^{\mathrm{cand}}$ 后，我们沿锚点到候选的线段构造

$$
\phi_l(\alpha)
=\phi_l^0+\alpha
\left(\phi_l^{\mathrm{cand}}-\phi_l^0\right),
\qquad \alpha\in[0,1].
$$

由于 QDQ 包含离散跳变，$\rho_l(\phi_l(\alpha))$ 不保证单调。算法不使用依赖单调性的二分搜索，而是在固定网格

$$
\mathcal A=\left\{0,\frac1G,\frac2G,\ldots,1\right\}
$$

上执行真实 QDQ，并选择最大的可行点

$$
\alpha_l^*
=\max\left\{
\alpha\in\mathcal A:
\widehat\rho_l(\phi_l(\alpha))\le\delta_l
\right\}.
$$

优化期的 $\widehat\rho_l$ 由确定性哈希分层样本估计。导出后，算法解包全部量化张量，精确计算代码翻转率、QDQ 位移和重构误差。抽样约束只用于训练效率，论文不把它表述为全模型严格证书。

### 4.5 候选消费者专家

QDQ-Trust 锚点已经使用中间 Huber 和末端 Band-KL。为了探索更直接的消费者风险，我们再训练一个候选专家。对非末端块 $l$，候选把 $h_l$ 经冻结 terminal norm 和 LM head 映射到词表，得到消费者损失 $\mathcal L_l^{\mathrm{con}}$。由于该投影不是真实中间接口，我们只把它作为候选提议信号，并要求其梯度不破坏 Huber 下降方向。

记

$$
g_c=\nabla_{\phi_l}\mathcal L_l^{\mathrm{con}},
\qquad
g_h=\nabla_{\phi_l}\mathcal L_l^{\mathrm{mid}}.
$$

若 $\langle g_c,g_h\rangle<0$，则把消费者梯度投影到 Huber 非冲突半空间：

$$
\widetilde g_c
=g_c-
\frac{\langle g_c,g_h\rangle}
{\|g_h\|_2^2+\epsilon}g_h.
$$

若两者不冲突，则 $\widetilde g_c=g_c$。更新后仍执行 QDQ 信赖域投影。该专家用于产生块级备选方案，不直接整模型部署。

### 4.6 反事实块接受

设 QDQ-Trust 锚点为 $M^A$，候选消费者专家为 $M^C$。两者具有相同结构、位宽、张量键和量化拓扑。算法从

$$
M^{(0)}=M^A
$$

开始，按固定自然层序遍历块。对第 $l$ 个块构造反事实模型

$$
\widetilde M_l
=M^{(l)}\setminus B_l^A\cup B_l^C.
$$

除了第 $l$ 个块，其余块均与当前模型 $M^{(l)}$ 相同。在未参与量化训练的验证序列上计算平均 token NLL：

$$
\Delta_l
=\mathcal R_{\mathrm{val}}(M^{(l)})
-\mathcal R_{\mathrm{val}}(\widetilde M_l).
$$

接受规则为

$$
M^{(l+1)}=
\begin{cases}
\widetilde M_l,&\Delta_l\ge\eta,\\
M^{(l)},&\Delta_l<\eta.
\end{cases}
$$

$\eta$ 在打开 test 和下游任务之前固定。HCBA 测量的是块在当前已接受集合下的条件边际价值，因此结果可能依赖遍历顺序。本文固定自然层序，不在测试集上搜索顺序。

### 4.7 验证风险单调性

若接受块集合为 $\mathcal S$，则每次接受至少带来 $\eta$ 的验证 NLL 改善。因此

$$
\mathcal R_{\mathrm{val}}(M^{\mathrm{final}})
\le
\mathcal R_{\mathrm{val}}(M^A)
-\eta|\mathcal S|.
$$

该结论是接受规则的确定性性质，不是测试泛化定理。它保证离线组合过程不会在所用验证风险上退化。test PPL、六任务和 GSM8K 只在块集合冻结后用于评测。

### 4.8 QDQ 扰动界

若第 $l$ 层满足精确 QDQ 约束，则

$$
\|D_l\|_F
\le\sqrt{\delta_l}\|E_l^0\|_F.
$$

因为

$$
W_l-\widehat W_l
=E_l^0-D_l,
$$

由三角不等式可得

$$
\|W_l-\widehat W_l\|_F
\le
\left(1+\sqrt{\delta_l}\right)\|E_l^0\|_F.
$$

因此候选重构 SSE 相对锚点满足

$$
\frac{\|W_l-\widehat W_l\|_F^2}
{\|E_l^0\|_F^2}
\le
\left(1+\sqrt{\delta_l}\right)^2.
$$

设输入二阶矩满足 $\lambda_{\max}(\Sigma_x)\le M_x$，则局部线性响应漂移满足

$$
\mathbb E\|D_lx\|_2^2
\le
M_x\delta_l\|E_l^0\|_F^2.
$$

进一步假设后续块的隐藏状态 Lipschitz 常数为 $K_k$，第 $l$ 块对权重扰动的局部响应系数为 $B_l$，则

$$
\|f_{\phi}(x)-f_{\phi^0}(x)\|_2
\le
\sum_{l=1}^{L}
\left(\prod_{k=l+1}^{L}K_k\right)
B_l
\sqrt{\delta_l}\|E_l^0\|_F.
$$

这些界解释 QDQ 半径控制的对象及其传播路径。由于真实网络常数并不紧致，本文不把它们解释为任务准确率保证。

### 4.9 完整流程

完整方法包含以下步骤。

1. 使用仓库量化流程生成可靠锚点，并记录有效初始化器、量化 wrapper 和训练参数范围。
2. 冻结全部 FP 权重，使用接口感知目标和 QDQ 信赖域训练锚点候选。
3. 训练消费者投影专家，使用梯度冲突投影与同一 QDQ 约束生成块提议。
4. 在固定验证序列上按自然层序执行 HCBA，只接受降低完整模型 NLL 的块。
5. 导出单一标准 packed checkpoint，并对所有量化张量执行精确代码和位移审计。
6. 只使用 validation 指标执行仓库锚点安全门。test 和下游任务不参与选择。

---

## 5 实验

### 5.1 实验设置

主实验使用 Qwen3-4B-Instruct-2507、Qwen3-8B 和 Meta-Llama-3-8B。主要量化格式为整数 W3A16、group size 128。W4A16 用于观察接近饱和的区间，W2A16 用于检验极低位宽边界。

Qwen3-4B W3 量化训练使用 Pile-10k 的 16 条长度 512 序列，共 8,192 token，每块训练 30 iterations。HCBA 使用 WikiText-2 raw validation 的 32 条长度 2048 序列，实际 65,504 token。总训练与选择预算为 73,696 token。FP 权重始终冻结。

PPL 使用 WikiText-2 raw，sequence length 为 2048。准确率使用 lm-eval-harness，任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 和 WinoGrande。GSM8K 使用完整 1,319 题 CoT 评测。模型选择只读取 validation，test PPL 和下游任务在 checkpoint 冻结后打开。

### 5.2 Qwen3-4B W3 主结果

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ | 训练与选择 token |
|---|---:|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% | 8,192 |
| 同 token GPTQModel 7.0 | 12.9724 | 60.92% | 8,192 |
| QDQ-Trust | 12.2790 | 64.28% | 8,192 |
| **QDQ-Trust + HCBA** | **11.9894** | **64.34%** | **73,696** |

QDQ-Trust 相对 AutoRound/MSE 将 PPL 降低 22.77%，六任务宏平均提高 3.13 个百分点。HCBA 在此基础上再降低 2.36% PPL。最终模型相对同 token GPTQ 的 PPL 降低 7.58%，相对 AutoRound/MSE 降低 24.59%。

HCBA 对六任务宏平均的新增变化只有 0.0647 个百分点，因此不能把它表述为全面提高所有任务。其价值是显著降低 PPL，同时保持 QDQ-Trust 已经恢复的平均准确率。

### 5.3 六任务分项

| 任务 | AutoRound/MSE | QDQ-Trust | QDQ-Trust + HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 49.49% | 52.22% | 52.22% |
| ARC-Easy | 74.16% | 75.00% | 74.87% |
| HellaSwag | 60.45% | 63.94% | 63.43% |
| LAMBADA | 47.66% | 54.90% | 56.36% |
| PIQA | 72.14% | 73.23% | 73.67% |
| WinoGrande | 62.98% | 66.38% | 65.51% |
| **宏平均** | **61.15%** | **64.28%** | **64.34%** |

相对 AutoRound/MSE，最终模型在六项任务上全部取得更高分数。相对 QDQ-Trust 锚点，HCBA 提升 LAMBADA 和 PIQA，保持 ARC-Challenge，在 ARC-Easy、HellaSwag 和 WinoGrande 上有小幅下降。这说明验证 NLL 单调性不能推出每项下游任务单调性。

### 5.4 QDQ 核心机制干预

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% |
| 路由目标，无 QDQ | 18.5867 | 60.64% |
| **路由目标 + QDQ-Trust** | **12.2790** | **64.28%** |

无约束路由目标比仓库 MSE 更差。加入 QDQ 后，PPL 相对无约束版本降低 33.94%，宏平均提高 3.64 个百分点。三组实验共享模型、校准数据、预算和行为目标，关键差异是是否执行 post-QDQ 位移投影。该干预排除了行为损失本身已经足够的解释。

### 5.5 HCBA 的条件块价值

完整消费者专家的 validation PPL 为 13.0833，高于 QDQ-Trust 锚点的 12.8383，因此不能整体部署。HCBA 遍历 36 个块后接受 13 个：

$$
\{2,7,11,12,13,18,20,21,26,30,32,33,34\}.
$$

用于选择的子集 NLL 从 2.435488 降至 2.410306，对应 PPL 改善 2.487%。在此前未用于选择的完整 test 上，PPL 从 12.2790 降至 11.9894。这个结果说明候选块的端到端价值具有明显异质性，完整模型退化并不意味着每个局部更新都无效。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust | 71.80% | **68.92%** |
| QDQ-Trust + HCBA | **72.55%** | 68.61% |

QDQ-Trust 相对 AutoRound/MSE 在两个答案抽取口径上均有明显提升。HCBA 相对 QDQ-Trust 将 flexible exact match 提高 0.758 个百分点，strict exact match 下降 0.303 个百分点。后一个差异小于单次评测约 1.28 个百分点的标准误，本文把它报告为持平范围内的混合结果，而不宣称 HCBA 在两个口径上都获胜。

### 5.7 跨规模与跨架构

| 模型 | 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-8B | AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | QDQ-Trust | **11.51** | **67.49%** |
| Meta-Llama-3-8B | 仓库锚点 | 18.69 | 54.56% |
| Meta-Llama-3-8B | QDQ-Trust | **8.14** | **68.73%** |

Qwen3-8B 的 PPL 降低 20.59%，六任务宏平均提高 2.22 个百分点。Meta-Llama-3-8B 的 PPL 降低 56.44%，六任务宏平均提高 14.17 个百分点，六项任务全部改善。

Meta-Llama-3-8B 的完整 $2\times2$ 因子实验显示明显交互：标准初始化配 QDQ-Trust 的 validation PPL 为 41.53，imatrix/WrapperV2 配 MSE 为 1347.40，只有 imatrix/WrapperV2 与路由目标加 QDQ 的组合达到 8.37。该结果说明初始化器提供搜索能力，行为目标和部署约束共同决定这种能力能否转化为有效模型。

### 5.8 精确部署审计

Qwen3-4B QDQ-Trust 的精确审计覆盖 252 个量化张量和 3,633,315,840 个量化码。候选相对锚点有 1.1618% 的代码发生变化，全局 QDQ 位移比为 0.11818。候选的普通权重重构 SSE 略差于锚点，但 PPL 和下游任务更好。

HCBA 锚点与最终模型均包含 902 个 checkpoint 张量和 760,822,016 个元素，张量键、形状及 dtype 完全一致。最终模型没有新增 adapter、模型参数或推理分支。

### 5.9 W4 与 W2 边界

W4 中，候选 test PPL 从 10.5478 改善到 10.3375，但六任务宏平均从 68.61% 降到 68.44%。仓库锚点安全门拒绝候选。不同 QDQ 半径还产生了字节级相同的 packed checkpoint，说明较密量化网格使投影接近恒等映射。

W2 全预算实验采用 512 条长度 2048 序列和 1000 iterations。AutoRound/MSE 的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79。固定行为目标和固定相对半径无法直接迁移到更粗的 W2 离散流形，候选同样被安全门拒绝。

这些负结果限定了论文主张。QDQ-Trust 当前最适合 W3 这一量化边界活跃但仍存在可用局部邻域的区间。

---

## 6 分析与讨论

### 6.1 原仓库方法在新框架中的位置

Band-RKL 和 LOQ 是当前行为目标的直接来源。ALS 提供了使用稳健中间层重构的经验依据，但其 kurtosis 选择器没有保留。LALW 被证实为优化器无效实现，LALR 的跨任务结果不稳定，二者没有进入主算法。Fisher 对角价格、低秩传播草图、轨迹 adjoint、多块联合窗口和 code-flip-only 信赖域在真实 4B 实验中没有形成稳定正结果，因此只作为排除过的替代路线记录。

最新方法不是对仓库历史组件的机械堆叠。它保留经过实验支持的部分，并把原来的层级难度问题改写为两个更直接的问题：部署更新能走多远，以及局部块是否降低完整模型风险。

### 6.2 为什么 QDQ-Trust 和 HCBA 不能互相替代

QDQ-Trust 约束单个训练更新的部署幅度，但它不保证来自多个块的改进能够相加。HCBA 能识别条件块价值，却不能约束候选专家在训练阶段跨越多少量化边界。

两者形成明确分工。QDQ-Trust 负责产生受控候选，HCBA 负责组合候选。只有 HCBA 而没有受控提议，搜索空间会包含大量破坏性块；只有 QDQ-Trust 而没有条件接受，完整消费者专家的负交互仍可能进入最终模型。

### 6.3 与 On-Policy 量化器训练的关系

On-policy prefix distillation 改变的是校准状态分布，QDQ-Trust 控制的是部署更新几何。两者可以组合，但本文没有把 on-policy 作为主模块。当前正结果能够由仓库已有的离线行为目标、QDQ 机制干预和 HCBA 条件选择解释，加入 rollout 会增加成本，也会使能力迁移和量化损伤修复难以区分。

### 6.4 方法的适用主张

本文不声称在所有位宽和训练预算上超过全参数 QAT。当前证据支持的主张是：

> 在整数 W3A16、group size 128、少于 0.1M token、冻结全精度权重且零额外推理参数的设置下，部署空间约束与反事实块认证能够超过同协议 GPTQ 和 AutoRound/MSE，并改善仓库已有的 QDQ-Trust 锚点。

该主张同时包含准确率、数据预算、可训练范围和部署格式。脱离这些条件比较单个数字会产生误导。

---

## 7 局限性

1. HCBA 当前只在 Qwen3-4B W3 上完成最终验证，尚未在 Qwen3-8B 和 Meta-Llama-3-8B 上重复块级认证。
2. HCBA 固定自然层序，块之间存在交互，因此不同遍历顺序可能得到不同集合。验证风险单调性不等于全局最优子集保证。
3. 选择数据来自 WikiText-2 validation。test PPL 的改善支持同分布泛化，六任务和 GSM8K 只提供有限的分布外证据。
4. 理论使用局部响应和 Lipschitz 假设，不能直接预测任务准确率，也不能证明抽样 QDQ 约束在全权重上严格成立。
5. W4 的任务结果混合，W2 的全预算结果失败。当前方法不是位宽无关的统一方案。
6. 公开前沿工作使用不同 checkpoint、数值格式、训练预算和评测协议。本文可以严格声称超过同协议 GPTQ 与 AutoRound/MSE，但不能据此宣称全面超过 QUASAR、FOCUS 或 CAT-Q。

---

## 8 结论

本文研究可学习后训练量化中的两个误差来源。其一是连续代理更新和离散部署变化之间的几何失配，其二是局部块改进在深层网络中的非加性。QDQ-Trust 直接约束候选相对可靠锚点的 post-QDQ 位移，使行为感知目标在 W3 中得到安全的搜索范围。HCBA 随后用完整模型留出 NLL 检查块更新的条件边际价值，将一个整体退化的消费者专家转化为更好的单一量化 checkpoint。

该方法延续了仓库中 Band-RKL、LOQ 和稳健响应重构的有效发现，也明确剔除了 LALW、LALR 和若干传播近似中的失效部分。Qwen3-4B W3 的最终 test PPL 为 11.9894，低于同 token GPTQ 的 12.9724；六任务宏平均保持在 64.34%，完整 GSM8K flexible exact match 达到 72.55%。最终 checkpoint 没有新增推理参数。

W4 和 W2 的负结果同样重要。它们说明方法收益来自特定的离散边界结构，而不是验证集回退机制制造的普遍胜出。当前结果支持一条清晰的低预算量化路线：用真实消费者定义优化方向，用部署几何限制候选移动，再以端到端反事实风险决定哪些局部更新可以进入最终模型。

---

## 参考文献

1. Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers. arXiv:2210.17323, 2022.
2. Lin, J., Tang, J., Tang, H., et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. arXiv:2306.00978, 2023.
3. Shao, W., Chen, M., Zhang, Z., et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. arXiv:2308.13137, 2023.
4. Cheng, W., Zhang, W., Shen, H., et al. AutoRound: Optimizing Weight Rounding via Sign Gradient Descent for the Quantization of Large Language Models. arXiv:2309.05516, 2023.
5. Yan, X., Liu, H., Bao, C., et al. FOCUS: FP4 Optimization via Coupled-Relaxation and Dual-Granularity Scaling. arXiv:2608.01847, 2026.
6. Li, J.-F., Zhang, M., Xia, X., et al. BATQuant: Outlier-resilient MXFP4 Quantization via Learnable Block-wise Optimization. arXiv:2603.16590, 2026.
7. Wang, S., Li, C., Kang, Y., Fan, J., and Yao, A. CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs. arXiv:2606.26650, 2026.
8. Lee, J., Lee, S., Kim, J., et al. ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training. arXiv:2606.15682, 2026.
9. Counathe, V., Athiwaratkun, B., De Sa, C., and Zhang, T. QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction. arXiv:2608.13966, 2026.
10. Chen, X., Wang, J., Zhu, W., et al. SODA: Semi On-Policy Black-Box Distillation for Large Language Models. arXiv:2604.03873, 2026.
