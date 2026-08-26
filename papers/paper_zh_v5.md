# QDQ-Trust：低比特大语言模型的部署空间信赖域与反事实块认证

## 摘要

可学习后训练量化通常在连续松弛的舍入、截断和尺度参数上优化，但实际部署模型由离散整数码及其反量化尺度共同决定。连续代理中的小更新可能跨越大量量化边界，局部损失的改善也可能在深层网络中相互抵消。本文提出 QDQ-Trust，一种面向低比特大语言模型的两阶段量化器优化方法。第一阶段冻结全部全精度权重，以可靠量化模型为锚点，在真实 quantize-dequantize 权重上约束候选位移，并用锚点量化误差归一化不同块的搜索半径。第二阶段使用 Held-out Counterfactual Block Acceptance，简称 HCBA，在未参与训练的序列上逐块测量候选替换对完整模型 NLL 的条件边际贡献，只接受降低端到端风险的块。最终模型仍是标准 packed checkpoint，不包含 adapter、双模型或额外推理分支。在 Qwen3-4B-Instruct-2507 的 W3A16、group size 128 设置下，BF16、AutoRound/MSE、同 token GPTQ、QDQ-Trust 和 QDQ-Trust+HCBA 的 WikiText-2 test PPL 分别为 10.06、15.90、12.97、12.28 和 11.99；最终方法恢复了 AutoRound/MSE 相对 BF16 的 66.91% PPL 退化，并将六项零样本任务宏平均从 61.15% 提升至 64.34%。完整 GSM8K CoT flexible exact match 从 58.61% 提升至 72.55%。QDQ-Trust 在 Qwen3-8B 与 Meta-Llama-3-8B 上同样取得 W3 正结果，但 HCBA 当前只在 Qwen3-4B 上完成验证。W4 的混合结果与 W2 的全预算失败进一步表明，该方法适用于边界活跃且仍存在局部安全邻域的 W3 区间，而非位宽无关的通用改进。

**关键词：** 大语言模型量化；后训练量化；可学习舍入；部署空间；信赖域；反事实块认证

---

## 1 引言

大语言模型推理的显存和带宽成本主要来自数十亿参数的反复读取。权重量化将 BF16 或 FP16 权重压缩为低比特整数，可以在不改变模型结构的前提下降低存储与访存成本。与更新全部权重的量化感知训练相比，后训练量化只依赖少量无标签校准数据，更适合已有模型的快速部署。GPTQ [1]、AWQ [2]、OmniQuant [3] 和 AutoRound [4] 分别使用近似二阶补偿、激活感知缩放、可学习等价变换和舍入优化来降低量化误差。

可学习 PTQ 引入了一个容易被忽略的空间错位。训练发生在连续松弛的量化器参数空间中，部署模型却由离散量化码和尺度共同确定。设冻结权重为 $W$，量化器参数为 $\phi$，真实部署权重为 $\widehat W(\phi)=Q_{\phi}(W)$。映射 $Q_{\phi}$ 在量化边界处不连续，因此 $\|\phi-\phi^0\|$ 很小并不意味着 $\|\widehat W(\phi)-\widehat W(\phi^0)\|$ 很小。仅约束 scale、rounding logit 或 code-flip 数量，都可能遗漏另一种部署变化。

第二个问题来自深层网络中的块交互。块级重构使大模型 PTQ 可以在单卡和小数据预算下完成，但局部训练目标的下降不保证完整模型风险下降。我们观察到，一个消费者引导候选在替换全部 36 个块后使 validation PPL 从 12.84 恶化到 13.08；逐块放回完整网络测量时，其中 13 个块却具有正的条件边际价值。完整候选失败不等于每个局部更新都失败，独立块分数也不能表示块在已接受集合中的价值。

这两个现象要求方法同时回答两个问题：候选在离散部署空间中可以离开可靠锚点多远，以及哪些候选块值得进入最终模型。我们据此提出 QDQ-Trust。第一阶段把信赖域定义在真实 post-QDQ 权重上，使整数码翻转和 scale 漂移进入同一个度量；第二阶段 HCBA 从锚点出发构造逐块反事实模型，用 held-out 完整模型 NLL 决定是否接受当前块。QDQ-Trust 负责产生受控提议，HCBA 负责解决局部收益的非加性。

本文的贡献归纳为三点。

1. 我们提出锚点误差归一化的 post-QDQ 信赖域，直接约束可学习量化器诱导的真实部署位移，而非连续代理参数距离。该约束与 rounding、clipping 和 scale 的具体参数化解耦。
2. 我们提出 HCBA，在固定验证数据上测量候选块相对当前组合的条件边际价值，并把通过认证的块导出为单一标准量化 checkpoint。该方法不训练额外模型参数，也不增加推理结构。
3. 我们提供覆盖 PPL、六项零样本任务、完整 GSM8K CoT、QDQ 机制干预、跨规模、跨架构、packed-code 审计及 W2/W4 失败边界的证据。当前结果支持 integer W3A16、小校准预算和 quantizer-only PTQ 下的同协议领先，不据此宣称跨格式的普遍 SOTA。

---

## 2 相关工作

### 2.1 重构型后训练量化

GPTQ 使用近似二阶信息补偿顺序权重量化误差 [1]；AWQ 根据激活统计保护少量显著权重 [2]；OmniQuant 联合学习权重 clipping 和等价变换 [3]；AutoRound 通过符号梯度优化舍入与截断 [4]。这些方法为低数据预算 PTQ 建立了强基线，但优化目标主要是局部权重或块响应重构。本文不改变基础整数表示，而是研究量化器更新相对可靠 packed 锚点的部署几何。

### 2.2 旋转、变换与小参数量化优化

QuaRot 通过计算不变的旋转降低激活离群值 [5]，SpinQuant 进一步学习旋转以减少随机旋转造成的性能方差 [6]。近期 FOCUS 只学习 FP4 scale relaxation，BATQuant 学习适配 MXFP4 block 的变换与 clipping，CAT-Q 则优化三值量化中的分布调制和阈值 [7-9]。这些工作证明冻结 FP 权重后，小量参数仍能修复显著量化损伤。QDQ-Trust 与它们的区别是约束对象：方法不依赖某种 FP4、三值或旋转格式，只要求能够执行真实 QDQ 并读取导出权重。

### 2.3 大预算量化感知训练

ReQAT 针对 FP4 推理中易级联出错的低熵数字和操作符 token 进行 trace-aligned QAT [10]；QUASAR 在全权重 QAT 中结合显著性搜索与重构 [11]。这类方法使用数千万至数亿训练 token，并更新大范围模型权重。本文只训练量化器参数，Qwen3-4B 主实验的训练与选择数据少于 0.1M token。两类方法的训练能力和资源约束不同，因此本文把公开 QAT 结果用于能力边界讨论，不与 integer W3A16 的同协议 PTQ 数字混为同一排行榜。

### 2.4 输出感知块优化与模型组合

块级 PTQ 通常假设局部重构改善可以沿网络累积。输出蒸馏能够更接近最终行为，但中间 hidden state 并不直接由最终 LM head 消费。本文沿用已验证的接口感知目标：中间块保持隐藏表示，末端块使用具有合法尾部质量的词表分布。模型融合工作常用参数距离、独立层评分或任务分数决定拼接；HCBA 则在相同量化拓扑下，把单个候选块放回当前完整模型，直接评估其条件 NLL 改善。

---

## 3 动机：两个可复现观察

### 3.1 观察一：行为目标需要部署空间约束

量化模型的最终行为可能与普通权重 MSE 不一致。为改善这种错位，我们对中间块采用稳健隐藏响应重构，对末端块采用词表分布监督。然而，在 Qwen3-4B W3A16 上，保持相同模型、数据、训练预算与行为目标，只移除 post-QDQ 约束后，test PPL 为 18.5867，六任务宏平均为 60.64%，均差于 AutoRound/MSE 的 15.8988 和 61.15%。恢复 QDQ 约束后，两项指标分别达到 12.2790 和 64.28%。

这个干预说明行为目标负责给出优化方向，却不能限制该方向跨越多少离散边界。方法需要在真实部署对象上定义信赖域，而不是再增加一个损失权重。

### 3.2 观察二：候选块价值具有条件性

我们训练了一个更直接使用消费者投影的候选。完整候选的 validation PPL 为 13.0833，差于 QDQ-Trust 锚点的 12.8383，因此不能整体部署。若从锚点出发，每次只替换当前块并重新计算完整模型 NLL，则 36 个块中有 13 个满足正边际改善。接受这些块后，冻结的 test PPL 从 12.2790 降到 11.9894。

这个现象排除了“完整候选失败，所以所有局部更新都无效”的推断，也表明独立块分数不足以处理块交互。块 $l$ 的价值应以当前已接受集合为条件，通过反事实完整模型测量。

---

## 4 方法

### 4.1 问题定义与量化锚点

设 Transformer 包含 $L$ 个待量化块，第 $l$ 个块的冻结全精度权重为 $W_l$，量化器参数为

$$
\phi_l=\{\phi_l^{\mathrm{round}},\phi_l^{\mathrm{clip}},\phi_l^{\mathrm{scale}}\}.
$$

实际部署权重为

$$
\widehat W_l(\phi_l)=Q_{\phi_l}(W_l).
$$

全部 $W_l$ 固定且不进入优化器。令 $\phi_l^0$ 为可靠基础量化流程产生的锚点参数，

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),\qquad
E_l^0=W_l-\widehat W_l^0.
$$

本文 W2/W3 配方使用 activation-imatrix scale search 和 WrapperV2 初始化，但显式重新绑定实际训练目标。导出时丢弃连续松弛变量，只保留部署所需的整数码、scale 和 zero-point。

### 4.2 接口感知行为目标

对非末端块，量化输出仍由后续 Transformer 块消费，因此使用 Huber 隐藏响应重构：

$$
\mathcal L_l^{\mathrm{mid}}
=\frac{1}{N}\sum_i
\operatorname{Huber}_{\kappa}
\left(h_{l,i}^{q}-h_{l,i}^{fp}\right),\qquad l<L.
$$

对末端块，令教师与量化模型的词表分布为 $p$ 和 $q$，教师 top-k 索引集合为 $S_k$。把集合外的概率合并为 tail bucket：

$$
\bar p=\left(\{p_j\}_{j\in S_k},1-\sum_{j\in S_k}p_j\right),
\quad
\bar q=\left(\{q_j\}_{j\in S_k},1-\sum_{j\in S_k}q_j\right).
$$

末端目标为

$$
\mathcal L_{\mathrm{term}}
=D_{\mathrm{KL}}(\bar q\|\bar p)
+\lambda_fD_{\mathrm{KL}}(\bar p\|\bar q).
$$

tail bucket 保证两个向量位于同一概率单纯形，避免直接截断 reverse KL 丢失概率质量。完整行为目标为

$$
\mathcal L_{\mathrm{route}}
=\sum_{l=1}^{L-1}\mathcal L_l^{\mathrm{mid}}
+\mathcal L_{\mathrm{term}}.
$$

### 4.3 锚点误差归一化的 QDQ 信赖域

候选相对锚点的部署位移定义为

$$
D_l(\phi_l)=\widehat W_l(\phi_l)-\widehat W_l^0.
$$

QDQ-Trust 约束

$$
\rho_l(\phi_l)
=\frac{\|D_l(\phi_l)\|_F^2}
{\|E_l^0\|_F^2+\epsilon}
\le\delta_l.
$$

分子在真实反量化权重上计算，因此整数码变化和尺度漂移进入同一个度量。分母使用该块锚点自身的量化误差，使 $\delta_l$ 成为跨块可比较的无量纲半径。锚点量化误差较小的块受到更严格的绝对保护，误差较大的块保留更大搜索范围。

优化器产生 $\phi_l^{\mathrm{cand}}$ 后，沿锚点与候选之间构造

$$
\phi_l(\alpha)=\phi_l^0+\alpha(\phi_l^{\mathrm{cand}}-\phi_l^0),
\qquad \alpha\in[0,1].
$$

由于真实 QDQ 存在离散跳变，$\rho_l(\phi_l(\alpha))$ 不保证单调。我们在固定有限网格 $\mathcal A=\{0,1/G,\ldots,1\}$ 上逐点执行 QDQ，并选择最大的抽样可行点。训练期使用确定性哈希分层样本估计 $\rho_l$；导出后解包全部量化张量，精确审计代码翻转率和 QDQ 位移。抽样投影用于训练效率，不被表述为全参数严格证书。

### 4.4 消费者引导候选

为了产生与最终词表行为更接近的备选块，我们额外训练一个消费者引导候选。非末端 hidden state 经冻结 terminal norm 和 LM head 投影得到消费者损失 $\mathcal L_l^{\mathrm{con}}$。该投影并非真实中间接口，因此只作为提议信号，并通过梯度冲突投影保护 Huber 方向。

记 $g_c=\nabla_{\phi_l}\mathcal L_l^{\mathrm{con}}$，$g_h=\nabla_{\phi_l}\mathcal L_l^{\mathrm{mid}}$。若 $\langle g_c,g_h\rangle<0$，使用

$$
\widetilde g_c
=g_c-
\frac{\langle g_c,g_h\rangle}
{\|g_h\|_2^2+\epsilon}g_h;
$$

否则 $\widetilde g_c=g_c$。每次更新后仍执行相同的 QDQ 投影。该候选只提供块级替代方案，不能未经验证地整体部署。

### 4.5 Held-out Counterfactual Block Acceptance

设 QDQ-Trust 锚点为 $M^A$，消费者引导候选为 $M^C$。两者具有相同结构、位宽、张量键和量化拓扑。算法从 $M^{(0)}=M^A$ 开始，按固定自然层序遍历块。对第 $l$ 个块构造

$$
\widetilde M_l=M^{(l)}\setminus B_l^A\cup B_l^C,
$$

即只把当前模型的第 $l$ 个块替换为候选块。在未参与量化训练的验证序列上计算

$$
\Delta_l
=\mathcal R_{\mathrm{val}}(M^{(l)})
-\mathcal R_{\mathrm{val}}(\widetilde M_l).
$$

若 $\Delta_l\ge\eta$，接受替换并令 $M^{(l+1)}=\widetilde M_l$；否则保留 $M^{(l)}$。阈值 $\eta$ 在打开 test 和下游任务之前固定。由于每次测量都以当前已接受集合为条件，HCBA 可以反映块之间的交互，但结果也可能依赖遍历顺序。

### 4.6 完整算法

**算法 1：QDQ-Trust 与 HCBA**

**输入：** 冻结 FP 模型 $W$，校准集 $\mathcal D_{\mathrm{cal}}$，选择集 $\mathcal D_{\mathrm{val}}$，位宽与 group size，QDQ 半径 $\delta$，接受阈值 $\eta$。

1. 用基础量化流程得到锚点 $M^A$，记录初始化器、wrapper、训练目标及导出配置。
2. 在 $\mathcal D_{\mathrm{cal}}$ 上优化 $\mathcal L_{\mathrm{route}}$，每次更新后在真实 QDQ 网格中投影，得到 QDQ-Trust 候选与锚点指标。
3. 使用消费者引导损失、梯度冲突投影和相同 QDQ 约束训练候选 $M^C$。
4. 设置 $M\leftarrow M^A$。对 $l=1,\ldots,L$：
   1. 构造只替换第 $l$ 块的反事实模型 $\widetilde M_l$；
   2. 在 $\mathcal D_{\mathrm{val}}$ 上计算 $\Delta_l$；
   3. 若 $\Delta_l\ge\eta$，则令 $M\leftarrow\widetilde M_l$。
5. 导出 $M$ 为单一 packed checkpoint，并对全部量化张量执行精确 QDQ 审计。
6. 冻结模型与接受集合后，才运行 test PPL、六任务和 GSM8K。

**输出：** 标准低比特模型 $M$，不包含额外推理参数或分支。

### 4.7 方法性质

QDQ 半径给出相对锚点的可解释上界。若第 $l$ 块满足精确约束，则

$$
\|D_l\|_F\le\sqrt{\delta_l}\|E_l^0\|_F.
$$

由 $W_l-\widehat W_l=E_l^0-D_l$ 和三角不等式可得

$$
\|W_l-\widehat W_l\|_F
\le(1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

因此候选重构 SSE 相对锚点不超过 $(1+\sqrt{\delta_l})^2$。在输入二阶矩和后续块局部 Lipschitz 的条件下，该位移还可通过逐层递推界定输出扰动。该分析解释了方法控制的对象，不预测任务准确率，也不把训练期抽样约束提升为全模型严格保证。

HCBA 的接受规则则保证选择集风险单调：若接受集合为 $\mathcal S$，

$$
\mathcal R_{\mathrm{val}}(M^{\mathrm{final}})
\le\mathcal R_{\mathrm{val}}(M^A)-\eta|\mathcal S|.
$$

这是算法性质，而非测试泛化定理。本文将 test PPL 和下游任务与选择集完全分离，用冻结后的结果检验泛化。

---

## 5 实验

### 5.1 设置与验证问题

实验依次回答五个问题：完整方法能否超过同协议 PTQ 基线；QDQ 约束是否为必要机制；HCBA 是否能从整体退化候选中识别有效块；第一阶段能否跨规模和跨架构；方法的成本、部署性质和位宽边界是什么。

主模型为 Qwen3-4B-Instruct-2507，跨模型实验使用 Qwen3-8B 和 Meta-Llama-3-8B。主要格式为整数 W3A16、group size 128；W4A16 与 W2A16 只用于边界分析。Qwen3-4B W3 训练使用 Pile-10k 的 16 条长度 512 序列，共 8,192 token，每块训练 30 iterations。HCBA 使用 WikiText-2 raw validation 的 32 条长度 2048 序列，共 65,504 token。FP 权重始终冻结。

PPL 在 WikiText-2 raw test 上以 sequence length 2048 计算。准确率使用 lm-eval-harness，任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 和 WinoGrande。GSM8K 使用完整 1,319 题 CoT。模型选择只访问 validation；test PPL、六任务和 GSM8K 均在 checkpoint 与接受集合冻结后运行。GPTQModel 7.0 使用与本文第一阶段相同的 8,192 token。AutoRound/MSE 与本文共享基础实现、模型、量化格式和校准预算。

### 5.2 Qwen3-4B W3 主结果

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ | 训练与选择 token |
|---|---:|---:|---:|
| BF16 | 10.0557 | 未测 | 0 |
| AutoRound/MSE | 15.8988 | 61.15% | 8,192 |
| 同 token GPTQModel 7.0 | 12.9724 | 60.92% | 8,192 |
| QDQ-Trust | 12.2790 | 64.28% | 8,192 |
| **QDQ-Trust + HCBA** | **11.9894** | **64.34%** | **73,696** |

QDQ-Trust 相对 AutoRound/MSE 将 PPL 降低 22.77%，六任务宏平均提高 3.13 个百分点。HCBA 进一步把 PPL 降低 2.36%，最终结果相对同 token GPTQ 降低 7.58%。以 BF16 和 AutoRound/MSE 的 PPL 差距为量化退化，QDQ-Trust 恢复 61.95%，最终方法恢复 66.91%。最终 PPL 仍比 BF16 高 1.9337，因此本文不宣称恢复全部浮点能力。

HCBA 对六任务宏平均的增量约为 0.06 个百分点。它的主要作用是进一步降低 PPL 并保持第一阶段恢复的平均准确率，而不是全面提高每项任务。

### 5.3 六项零样本任务

| 任务 | AutoRound/MSE | QDQ-Trust | QDQ-Trust + HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 49.49% | 52.22% | 52.22% |
| ARC-Easy | 74.16% | 75.00% | 74.87% |
| HellaSwag | 60.45% | 63.94% | 63.43% |
| LAMBADA | 47.66% | 54.90% | 56.36% |
| PIQA | 72.14% | 73.23% | 73.67% |
| WinoGrande | 62.98% | 66.38% | 65.51% |
| **宏平均** | **61.15%** | **64.28%** | **64.34%** |

相对 AutoRound/MSE，最终模型在六项任务上均更高。相对 QDQ-Trust，HCBA 提升 LAMBADA 和 PIQA，保持 ARC-Challenge，在 ARC-Easy、HellaSwag 和 WinoGrande 上小幅下降。这进一步说明 selection NLL 单调不能推出每项下游任务单调。

### 5.4 QDQ 机制干预

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% |
| 路由目标，无 QDQ | 18.5867 | 60.64% |
| **路由目标 + QDQ-Trust** | **12.2790** | **64.28%** |

三组实验共享模型、数据和训练预算。无 QDQ 的行为目标低于基础 MSE；恢复 post-QDQ 投影后，PPL 相对无约束版本下降 33.94%，宏平均提高 3.64 个百分点。该干预支持“部署空间约束是行为目标在 W3 中安全生效的必要组件”，而非“更换损失已经足够”。

### 5.5 HCBA 的条件块价值

完整消费者引导候选的 validation PPL 为 13.0833，高于 QDQ-Trust 锚点的 12.8383。HCBA 按自然层序遍历 36 个块，接受集合为

$$
\{2,7,11,12,13,18,20,21,26,30,32,33,34\}.
$$

selection NLL 从 2.435488 降到 2.410306，对应 PPL 改善 2.487%。接受集合冻结后，完整 test PPL 从 12.2790 降至 11.9894。完整候选退化而经认证组合改善，直接证明候选块价值存在显著异质性与条件性。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust | 71.80% | **68.92%** |
| QDQ-Trust + HCBA | **72.55%** | 68.61% |

QDQ-Trust 相对 AutoRound/MSE 的 flexible 与 strict exact match 分别提高 13.19 和 6.67 个百分点。HCBA 相对 QDQ-Trust 的 flexible 指标提高 0.76 个百分点，strict 指标下降 0.30 个百分点。本文将后者报告为混合结果，不以单次评测误差替代重复实验，也不宣称 HCBA 在两个答案抽取口径上都获胜。

### 5.7 QDQ-Trust 的跨规模与跨架构结果

本小节只验证第一阶段 QDQ-Trust，不把尚未执行的跨模型 HCBA 计入结论。

| 模型 | 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-8B | AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | QDQ-Trust | **11.51** | **67.49%** |
| Meta-Llama-3-8B | MSE/PTQ 锚点 | 18.69 | 54.56% |
| Meta-Llama-3-8B | QDQ-Trust | **8.14** | **68.73%** |

Qwen3-8B 的 PPL 下降 20.59%，宏平均提高 2.22 个百分点。Meta-Llama-3-8B 的 PPL 下降 56.44%，宏平均提高 14.17 个百分点，六项任务全部改善。Llama 的完整 $2\times2$ 因子实验还显示明显交互：标准初始化配 QDQ-Trust 的 validation PPL 为 41.53，imatrix/WrapperV2 配 MSE 为 1347.40，只有 imatrix/WrapperV2 与路由目标加 QDQ 的组合达到 8.37。初始化器提供搜索能力，行为目标和部署约束共同决定这种能力能否转化为有效模型。

### 5.8 部署审计与选择成本

| 项目 | QDQ-Trust | QDQ-Trust + HCBA |
|---|---:|---:|
| FP 可训练参数 | 0 | 0 |
| 额外推理参数 | 0 | 0 |
| 量化训练 token | 8,192 | 8,192 |
| HCBA 选择 token | 0 | 65,504 |
| HCBA 选择耗时 | 0 | 483.01 秒 |
| 部署形式 | 标准 packed checkpoint | 标准 packed checkpoint |

QDQ-Trust 的精确审计覆盖 252 个量化张量和 3,633,315,840 个量化码。候选相对锚点的代码翻转率为 1.1618%，全局 QDQ 位移比为 0.11818。候选普通权重 SSE 略差于锚点，但 PPL 和下游任务更好，说明收益不能由普通权重重构最小化解释。

HCBA 锚点与最终模型均包含 902 个 checkpoint 张量和 760,822,016 个元素，张量键、形状及 dtype 完全一致。483.01 秒是单张实验 GPU 上对 36 个块执行选择的实测时间。现有记录没有可靠隔离 HCBA 峰值显存，因此本文不补写估计值。

### 5.9 位宽边界

W4A16 中，候选 test PPL 从 10.5478 改善到 10.3375，但六任务宏平均从 68.61% 降到 68.44%，validation 安全门拒绝候选。不同 QDQ 半径还产生字节级相同的 packed checkpoint，说明较密量化网格使部分投影接近恒等映射。

W2A16 的全预算实验使用 512 条长度 2048 序列和 1000 iterations。AutoRound/MSE 的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79。固定行为目标和固定相对半径无法直接迁移到更粗的 W2 离散流形，候选同样被 validation 安全门拒绝。

这两个完整负结果限定了论文的有效区间。当前证据支持 W3 中边界活跃但仍存在局部安全邻域的场景，不支持位宽无关的统一改进。

---

## 6 分析与讨论

### 6.1 两阶段方法为何不可互换

QDQ-Trust 限制训练更新的部署幅度，但不保证多个候选块的收益可以相加。HCBA 识别当前组合下的条件块价值，却不能控制候选生成时跨越多少量化边界。前者减少破坏性提议，后者阻止负交互进入最终模型。两者分别处理几何安全和组合安全。

### 6.2 与已有探索的关系

接口感知目标继承了合法 tail-bucket KL、末端输出监督和中间 Huber 重构的有效结论。层级损失加权在符号优化器下可能不改变更新方向，层级学习率及若干传播近似也没有通过完整任务门槛，因此不进入主算法。本文的统一方法不是历史组件的累加，而是保留经干预支持的行为目标，再用部署空间约束和端到端条件接受解决两个独立失效模式。

### 6.3 与 on-policy 量化器训练的关系

On-policy prefix distillation改变校准状态分布，QDQ-Trust 控制量化器更新的部署几何，两者并不冲突。本文未加入 rollout，是因为当前正结果已能由离线行为目标、QDQ 机制干预与 HCBA 条件选择解释。额外 on-policy 数据会同时改变知识迁移、状态覆盖和量化修复，反而削弱对现有机制的归因。它更适合作为独立后续方向，而不是当前论文必需组件。

### 6.4 可支持的主张

本文可以支持的最窄主张是：

> 在 integer W3A16、group size 128、小于 0.1M 训练与选择 token、冻结 FP 权重且零额外推理结构的设置下，post-QDQ 信赖域使接口感知量化器优化稳定超过同协议 AutoRound/MSE 与 GPTQ；在 Qwen3-4B 上，HCBA 还能从整体退化候选中识别降低完整模型 NLL 的块组合。

本文不宣称超过所有硬件格式、所有位宽或大预算全参数 QAT，也不把跨模型 QDQ-Trust 结果误写为跨模型 HCBA 结果。

---

## 7 局限性

1. HCBA 当前只在 Qwen3-4B W3 上完成，尚未验证其跨规模和跨架构稳定性。
2. HCBA 固定自然层序，块交互使不同遍历顺序可能产生不同接受集合。选择风险单调不等于全局最优子集。
3. HCBA 使用 WikiText-2 validation。test PPL 支持同分布泛化，六任务和 GSM8K 只提供有限的分布外证据。
4. 直接同协议基线目前为 AutoRound/MSE 与 GPTQModel 7.0。OmniQuant、QuaRot、SpinQuant 以及近期 FP4/QAT 方法的默认格式和预算不同，尚未完成公平 W3A16 复现。
5. 理论分析依赖局部响应和 Lipschitz 假设，只解释约束对象与传播路径，不保证任务准确率。
6. W4 结果混合，W2 全预算结果失败。当前固定半径和固定行为目标并非位宽无关配方。
7. 现有成本记录包含 HCBA 选择时间，但缺少隔离后的峰值显存与完整量化 GPU-hours。

---

## 8 结论

本文从两个可复现失效模式出发研究低比特大语言模型的可学习 PTQ：连续代理更新可能造成不受控的离散部署跳变，局部候选块的收益也可能在完整网络中相互抵消。QDQ-Trust 以可靠量化模型为锚点，直接约束 post-QDQ 权重位移；HCBA 则在 held-out 序列上测量块相对当前组合的条件边际价值。两阶段方法分别处理候选生成的部署几何和候选组合的端到端风险。

在 Qwen3-4B W3A16 上，最终 PPL 为 11.9894，相对同 token GPTQ 降低 7.58%，恢复 AutoRound/MSE 相对 BF16 的 66.91% PPL 退化；六任务宏平均为 64.34%，完整 GSM8K flexible exact match 为 72.55%。QDQ-Trust 的第一阶段还在 Qwen3-8B 与 Meta-Llama-3-8B 上获得 W3 正结果。最终 checkpoint 没有额外参数或推理分支。

W4 的混合结果和 W2 的全预算失败说明，收益来自 W3 中特定的离散边界结构，而不是验证集回退制造的普遍胜利。当前结果支持一条克制但可审计的路线：以真实消费者定义优化方向，以部署空间限制候选移动，再以完整模型反事实风险决定哪些局部更新可以进入最终模型。

---

## 参考文献

[1] Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers. ICLR, 2023.

[2] Lin, J., Tang, J., Tang, H., et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys, 2024.

[3] Shao, W., Chen, M., Zhang, Z., et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. ICLR Spotlight, 2024.

[4] Cheng, W., Zhang, W., Shen, H., et al. Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs. Findings of EMNLP, 2024.

[5] Ashkboos, S., Mohtashami, A., Croci, M. L., et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. NeurIPS, 2024.

[6] Liu, Z., Zhao, C., Fedorov, I., et al. SpinQuant: LLM Quantization with Learned Rotations. ICLR, 2025.

[7] Yan, X., Liu, H., Bao, C., et al. FOCUS: FP4 Optimization via Coupled-Relaxation and Dual-Granularity Scaling. arXiv:2608.01847, 2026.

[8] Li, J.-F., Zhang, M., Xia, X., et al. BATQuant: Outlier-resilient MXFP4 Quantization via Learnable Block-wise Optimization. arXiv:2603.16590, 2026.

[9] Wang, S., Li, C., Kang, Y., Fan, J., and Yao, A. CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs. arXiv:2606.26650, 2026.

[10] Lee, J., Lee, S., Kim, J., et al. ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training. arXiv:2606.15682, 2026.

[11] Counathe, V., Athiwaratkun, B., De Sa, C., and Zhang, T. QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction. arXiv:2608.13966, 2026.
