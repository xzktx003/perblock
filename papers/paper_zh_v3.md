# QDQ-Trust：面向低比特大语言模型量化器优化的部署流形信赖域

## 摘要

可学习后训练量化通常把舍入、截断和尺度写成连续可优化变量，再通过少量校准数据更新这些变量。问题在于，优化发生在连续代理参数空间中，而真正部署的是离散量化码及其反量化尺度：一个很小的连续更新可能同时越过大量量化边界，一个较大的参数更新也可能仍停留在同一个量化单元。因此，校准损失下降并不意味着导出的 packed checkpoint 更好；在 3 bit 及更低位宽下，这种代理空间与部署空间的几何失配尤其容易造成性能崩溃。

本文提出 QDQ-Trust，一种面向量化器参数优化的部署流形信赖域方法。给定一个可靠的仓库量化锚点，QDQ-Trust 不约束连续 scale 或 rounding 参数本身，而是直接约束候选量化器在真实 quantize--dequantize（QDQ）之后相对锚点产生的部署权重位移。该位移以锚点自身的量化误差归一化，从而得到跨层可比较、同时覆盖舍入码变化和尺度漂移的无量纲预算。为提高行为保持能力，本文进一步按网络接口路由校准目标：中间 Transformer 块采用稳健 Huber 响应重构，末端块经冻结的 terminal norm 和 LM head 后采用 top-$k$ 加尾部概率带上的双向 KL 监督。全部全精度权重始终冻结，只更新 rounding、clipping 和 scale，导出模型不包含 adapter，也不增加推理开销。

在理论上，本文给出候选相对锚点的重构误差界、局部响应漂移界以及多层网络的端到端扰动传播界。在实现上，算法通过真实 QDQ 运算评估有限网格中的可行步长，不假设离散可行域单调；优化期采用确定性哈希分层抽样，导出后再对全部 packed codes 做精确审计。为防止饱和位宽或极低位宽下的候选退化，本文还设计了只读取验证集指标的仓库锚点安全选择器。

实验覆盖 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B。Qwen3-4B W3A16 上，QDQ-Trust 将 WikiText-2 PPL 从 15.90 降至 12.28，将 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA 和 WinoGrande 六任务宏平均从 61.15% 提升至 64.28%，并将完整 GSM8K CoT 的 flexible exact match 从 58.61% 提升至 71.80%。Qwen3-8B 上，PPL 降低 20.59%，六任务宏平均提高 2.22 个百分点。Meta-Llama-3-8B 上，完整的初始化器—目标函数 $2\times2$ 因子实验发现二者存在强互补作用；选中组合将 test PPL 从 18.69 降至 8.14，六任务宏平均从 54.56% 提升至 68.73%，六项任务全部获胜。固定模型、数据、预算和路由目标，仅移除 QDQ 约束后，Qwen3-4B 的 PPL 与任务准确率同时降到仓库基线以下，证明部署几何约束是必要组件，而非装饰性正则项。与此同时，W4 的混合结果与全预算 W2 的失败结果表明，当前方法并不在所有位宽上无条件占优；安全选择器会在验证集上拒绝这些候选并返回仓库模型。

**关键词：** 大语言模型量化；后训练量化；可学习舍入；部署流形；信赖域；误差传播；推理能力

---

## 1 引言

### 1.1 背景

大语言模型的推理成本很大一部分来自权重存储和显存带宽。权重量化把 FP16/BF16 权重映射为低比特整数或浮点格式，可以显著减少模型大小和内存访问量，而且不改变 Transformer 的基本结构。与需要重新训练全部模型参数的量化感知训练（QAT）相比，后训练量化（PTQ）只需要少量无标签校准数据，因而更适合已有模型的快速部署。

GPTQ、AWQ、OmniQuant 和 AutoRound 分别从二阶重构、激活感知缩放、等价变换和可学习舍入等角度改善 PTQ。特别是 AutoRound 一类方法，把 rounding、clipping 和 scale 写成可微或近似可微的代理变量，使用几十到几百条校准样本进行优化。这种“小参数、低数据、零额外推理结构”的设定很有吸引力，但它隐含了一个常被忽略的假设：只要连续代理空间中的更新足够平滑，导出的离散量化模型也会平滑变化。

在低位宽下，这个假设并不成立。部署权重不是连续参数的原样拷贝，而是

$$
\widehat W=Q_{\phi}(W),
$$

其中 $W$ 是冻结的全精度权重，$\phi$ 包含舍入、截断和尺度变量，$Q_{\phi}$ 表示实际量化及反量化过程。$Q_{\phi}$ 关于 $\phi$ 是分段常数且带有离散跳变的。连续参数的一次小更新，只要推动大量权重越过舍入边界，就可能改变大量整数码；反过来，只要仍位于同一量化单元，较大的连续参数变化也可能导出完全相同的 checkpoint。

### 1.2 本文关注的问题

本文不试图用少量量化器参数给模型学习新的知识，也不把量化器优化包装成全参数蒸馏。本文研究一个更具体的问题：

> 当仓库已经存在一个效果较好的量化模型时，怎样利用行为感知目标继续优化 rounding、clipping 和 scale，同时避免候选模型在真实部署空间中越过危险的离散边界？

这个问题包含四个相互关联的矛盾。

第一，**训练几何与部署几何不一致**。常见的参数范数、学习率裁剪或 scale 范围只能控制连续代理变量，不能直接控制导出后到底有多少权重值发生了多大幅度的变化。

第二，**局部重构目标与语言模型行为不完全一致**。隐藏状态 MSE 是有效而便宜的校准目标，但语言模型最终消费的是词表分布和自回归决策。一个候选量化器可能具有稍差的逐权重 MSE，却拥有更好的 PPL 和推理准确率；也可能在局部重构上更好，却因为末端分布被扰动而导致生成错误级联。

第三，**不同网络位置的消费者接口不同**。中间块的输出仍是隐藏表示，直接在每个中间层使用词表 KL 会引入不存在的语义接口；末端块则紧邻 norm 和 LM head，只使用隐藏状态 MSE又没有直接约束最终 token 分布。统一使用一种损失并不一定合理。

第四，**有效配方具有明显的设置依赖性**。仓库实验显示，W3 中行为目标配合部署约束可以显著提升性能，但 W4 已接近饱和，W2 又具有更粗糙的离散流形。一个固定配方不可能在所有位宽上都自动优于强仓库锚点，因此方法必须包含明确的非退化选择机制。

### 1.3 为什么不把 On-Policy 蒸馏作为主方法

On-policy 或 student-visited-prefix 蒸馏是一个有价值的方向：让量化模型在自身访问的前缀上接受全精度教师监督，可以更直接地处理自回归 exposure bias。然而，它需要反复生成轨迹，训练和评测成本明显增加，并且容易把“蒸馏带来的能力迁移”与“量化损伤修复”混在一起。

本仓库已经验证的最强线索并不是 on-policy 数据，而是三条更直接的量化机制证据：行为感知路由目标有效；不受约束的行为目标会在 W3 中反向退化；对真实 QDQ 部署位移加约束后收益恢复。因此，本文优先沿着已验证机制深化，而不是把一个尚未验证的 on-policy 模块叠加进主方法。

类似 SODA 的方法研究黑盒强弱模型蒸馏，学生通常进行全参数训练；其“semi on-policy”负样本也来自训练前的静态学生快照。它与本文的 quantizer-only PTQ 在训练对象、数据规模和能力边界上不同，不能作为直接量化基线。本文的方法目标是恢复低比特部署造成的损伤，而不是让小模型从外部大教师学习大量新能力。

### 1.4 主要贡献

本文的主要贡献如下。

1. 提出 **QDQ-Trust**：以可靠量化 checkpoint 为锚点，在真实 post-QDQ 部署权重上定义信赖域，并使用锚点自身的量化残差归一化位移。该度量同时覆盖整数码变化、变化幅度与 scale 漂移。
2. 提出 **按消费者接口路由的量化器目标**：中间块使用 Huber 响应重构，末端块使用经冻结 norm 和 LM head 后的 top-$k$ 加尾部 Band-RKL/FKL，只优化 rounding、clipping 和 scale。
3. 给出 **相对锚点重构证书、局部响应界和端到端传播界**，把部署位移与多层误差放大风险联系起来，并明确理论成立的条件与不能推出的结论。
4. 通过 **机制干预而非种子表格** 验证 QDQ 的必要性：保持模型、数据、预算和行为目标不变，只移除部署约束，PPL 和六任务准确率同时退化；恢复 QDQ 后二者同时改善。
5. 在 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 上完成跨规模、跨架构验证，并在完整 GSM8K CoT 上获得 13.19 个百分点的提升。
6. 提供 **validation-only 仓库锚点安全选择器**，并公开 W4 混合结果和全预算 W2 失败结果，限定方法适用范围，避免用退化候选替换更好的原仓库模型。

---

## 2 相关工作

### 2.1 大语言模型后训练量化

GPTQ 使用近似二阶信息逐层或逐列补偿权重量化误差；AWQ 利用激活统计识别重要权重，并通过缩放降低量化损伤；OmniQuant 联合学习权重 clipping 和等价变换；AutoRound 则通过符号梯度下降优化舍入与截断参数。这些方法说明，在不更新全部模型权重的条件下，少量校准数据仍能显著改善低比特模型。

本文建立在 AutoRound 的量化器优化框架上，但关注的不是新的优化器，而是优化过程中的几何对象。参数空间的欧氏约束不能表达离散导出模型的实际变化，因此本文把信赖域直接定义在 post-QDQ 权重空间。

### 2.2 小参数量化优化

近期工作进一步探索了冻结模型权重、只学习量化相关参数的能力。FOCUS 解耦 FP4 的量化尺度和反量化尺度，并学习细粒度 relaxation coefficient；BATQuant 学习符合 MXFP4 block 结构的仿射变换和 clipping；CAT-Q 在三值量化中学习权重分布调制、阈值和软硬转换。

这些工作与本文共同说明“小参数空间并不等于没有优化容量”。区别在于，它们主要研究特定 FP4/ternary 格式或静态重构，而本文研究一个更一般的部署安全问题：当 rounding、clipping 和 scale 联合变化时，怎样限制候选 packed 模型偏离一个已知可靠锚点的程度。

### 2.3 全参数 QAT 与推理保持

ReQAT 发现 FP4 推理错误集中在低熵的数字和操作符 token，并通过 trace-aligned QAT、选择性熵最小化和量化友好初始化恢复推理能力。QUASAR 在全参数 QAT 的每一步执行 saliency-weighted reconstruction，并在 INT2 上取得较强结果。这类方法能利用更大的模型参数空间，但通常需要数千万到数亿训练 token，并更新被量化权重。

本文与它们的目标边界不同：QDQ-Trust 不更新原始权重，只在少量校准数据上修复量化器，部署模型保持标准低比特格式。合理的比较主张是“以显著更少的可训练参数和校准预算超过强 PTQ 基线”，而不是声称全面超过大预算全参数 QAT。

### 2.4 输出感知蒸馏与误差传播

词表分布蒸馏比隐藏状态 MSE 更接近语言模型最终行为，但将词表目标直接施加到所有中间层会造成接口错位。另一方面，只优化最后一层也无法处理前面各层累积的表示误差。本文采用分层路由：中间块维持稳健响应，末端块才进入词表空间。QDQ 信赖域则从部署几何上限制每层更新可能引入的离散扰动，为行为目标提供稳定边界。

---

## 3 Motivation：从仓库现象到方法设计

### 3.1 连续参数距离不是部署距离

考虑一个对称均匀量化器：

$$
q_i=\operatorname{clip}\left(\operatorname{round}\left(\frac{w_i}{s}\right),q_{\min},q_{\max}\right),
\qquad
\widehat w_i=sq_i.
$$

若尺度 $s$ 发生轻微变化，许多靠近舍入中点的 $w_i/s$ 可能同时从一个整数码跳到相邻整数码。即使 $\|s-s_0\|$ 很小，$\|\widehat W-\widehat W^0\|$ 也可能很大。反之，若所有元素都远离边界，较大的 $s$ 或 rounding-logit 变化也可能不改变任何 $q_i$。

因此，下列约束均不充分：

- 约束 scale 或 rounding-logit 的欧氏距离：不知道导出代码是否改变；
- 约束代码翻转率：只统计数量，不区分一步翻转、多步翻转和 scale 引起的反量化幅度；
- 继续最小化 FP 权重 MSE：没有利用已有量化锚点的可靠性，也不能表达语言模型行为。

真正需要控制的是候选导出权重相对可靠锚点的实际位移。

### 3.2 普通 MSE 与最终行为存在错位

逐权重 MSE 和隐藏状态 MSE很重要，但它们不是最终任务本身。语言模型最终根据 token 概率进行贪心或采样；一个很小的 logit 排序变化，在长链生成中就可能改变下一个 token，并使后续前缀完全不同。

仓库的精确审计提供了一个关键现象：Qwen3-4B W3 的最终候选具有略差于锚点的普通 FP-weight reconstruction SSE，但 PPL、六任务准确率和 GSM8K 都更好。这说明最优语言模型行为并不等价于最小逐权重误差。我们需要允许候选在受控范围内牺牲少量普通重构误差，换取更好的函数空间行为。

### 3.3 行为目标本身也不安全

仅仅把 MSE 换成 KL 并不能解决问题。仓库中，保留 Huber/Band-KL 路由目标但移除 QDQ 约束后，Qwen3-4B W3 的 PPL 从仓库基线 15.90 恶化到 18.59，六任务宏平均从 61.15% 降到 60.64%。恢复 QDQ 后，PPL 降到 12.28，宏平均升到 64.28%。

这说明行为感知损失提供了有价值的方向，但离散部署流形过于脆弱，优化器可以沿着一个校准损失下降方向跨越大量危险代码边界。方法需要的不是更多损失项，而是一个与部署对象一致的可行域。

### 3.4 初始化器和目标函数存在交互

Meta-Llama-3-8B 的完整 $2\times2$ 因子实验进一步表明，组件不能被简单独立归因：

- 标准初始化 + MSE：validation PPL 19.85；
- 标准初始化 + 路由目标/QDQ：41.53；
- imatrix/WrapperV2 + MSE：1347.40；
- imatrix/WrapperV2 + 路由目标/QDQ：8.37。

更激进的 imatrix 初始化单独配 MSE 会崩溃，路由目标/QDQ 单独配标准初始化也不够好，但两者组合显著优于仓库锚点。这不是两个独立增益相加，而是初始化器提供更有潜力但更危险的搜索起点，行为目标和部署约束共同把这种搜索能力转化为有效解。

因此，本文显式记录“初始化器—wrapper—实际目标—部署约束”的有效组件，不使用含糊的 `alg_ext` 名称掩盖到底执行了什么。

### 3.5 不同位宽需要允许回退

W4 中，候选 PPL 改善约 1.99%，但六任务宏平均下降 0.17 个百分点；W2 全预算实验中，强 MSE 基线 test PPL 为 28.93，而候选为 37.79，退化 30.62%。这两个结果说明：

1. W4 已接近饱和，行为目标可能只是在多个指标之间移动 Pareto 点；
2. W2 的量化单元更粗，W3 有效的固定目标和固定相对半径不能直接迁移；
3. 一个可信的方法必须允许候选失败，并保证失败候选不会进入最终交付模型。

这直接导出本文的 validation-only 仓库锚点安全门。

---

## 4 方法

### 4.1 问题定义与训练范围

设 Transformer 共有 $L$ 个待量化块。第 $l$ 层全精度权重为 $W_l$，量化器参数为

$$
\phi_l=\{\phi_l^{\mathrm{round}},\phi_l^{\mathrm{clip}},\phi_l^{\mathrm{scale}}\}.
$$

真实部署权重记为

$$
\widehat W_l(\phi_l)=Q_{\phi_l}(W_l).
$$

全文始终冻结 $W_l$。优化器只接收 $\phi_l$，并执行以下审计：

1. 基础参数 `requires_grad=False`；
2. 优化器参数集合与基础模型参数集合交集为空；
3. 每个块记录量化器参数拓扑与指纹；
4. 导出后只保留标准 packed code、scale 和必要 zero-point，不保留训练期松弛变量或 adapter。

因此，本文属于 quantizer-only PTQ，而不是全参数 QAT。

### 4.2 可靠量化锚点

令 $\phi_l^0$ 为优化开始前的量化器，锚点部署权重为

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),
$$

锚点自身的量化残差为

$$
E_l^0=W_l-\widehat W_l^0.
$$

锚点不是随意的 RTN 模型，而是仓库现有量化流程给出的可靠起点。对 W2/W3，本文保留 AutoRound activation-imatrix scale search 与 WrapperV2 初始化；但 runner 构造完成后重新绑定实际损失。因此，扩展中自带的 trimmed-MSE 并未作为主方法目标执行。这个实现细节会写入每个 checkpoint 的 `effective_components`，包括 initializer、wrapper、objective、deployment constraint 和 trainable scope。

### 4.3 按消费者接口路由的行为目标

#### 4.3.1 中间块：稳健响应重构

对中间块 $l<L$，给定全精度响应 $h_l^{fp}$ 和量化响应 $h_l^q$，本文使用

$$
\mathcal L_l^{\mathrm{mid}}
=\frac{1}{N}\sum_{i=1}^{N}
\operatorname{Huber}_{\kappa}
\left(h_{l,i}^{q}-h_{l,i}^{fp}\right).
$$

其中

$$
\operatorname{Huber}_{\kappa}(e)=
\begin{cases}
\frac12 e^2,& |e|\le \kappa,\\
\kappa\left(|e|-\frac12\kappa\right),& |e|>\kappa.
\end{cases}
$$

小误差区域仍具有 MSE 的平滑性，大误差区域转为线性惩罚，避免极少数异常 token 或通道支配所有 rounding/clipping 更新。中间块的消费者仍是后续隐藏层，因此此处不虚构词表接口。

#### 4.3.2 末端块：概率带上的双向 KL

对最后一个 Transformer 块，将 $h_L^{fp}$ 和 $h_L^q$ 分别送入冻结的 terminal norm 与 LM head，得到教师和量化模型 logits：

$$
z^{fp}=\operatorname{LMHead}(\operatorname{Norm}(h_L^{fp})),
\qquad
z^q=\operatorname{LMHead}(\operatorname{Norm}(h_L^q)).
$$

在温度 $T$ 下得到分布 $p$ 与 $q$。完整词表 KL 计算昂贵，而且大量尾部 token 单独贡献很小。本文取教师 top-$k$ 集合 $S_k$，并把其余词表合并为一个合法的 tail bucket：

$$
\bar p=left(\{p_j\}_{j\in S_k},\ 1-\sum_{j\in S_k}p_j\right),
$$

$$
\bar q=left(\{q_j\}_{j\in S_k},\ 1-\sum_{j\in S_k}q_j\right).
$$

这样 $\bar p$ 与 $\bar q$ 都是归一化概率分布，而不是对 top-$k$ logits 做不完整截断。末端目标为

$$
\mathcal L_L^{\mathrm{term}}
=D_{\mathrm{KL}}(\bar q\|\bar p)
+\lambda_fD_{\mathrm{KL}}(\bar p\|\bar q).
$$

reverse KL 强调让量化模型集中在教师支持的高概率模式上，小权重 forward KL 防止教师重要模式被完全遗漏。该目标只在存在真实 LM head 消费者的末端块使用。

#### 4.3.3 完整路由目标

不考虑部署约束时，候选目标为

$$
\mathcal L_{\mathrm{route}}(\phi)
=\sum_{l=1}^{L-1}\mathcal L_l^{\mathrm{mid}}
+\mathcal L_L^{\mathrm{term}}.
$$

但实验表明，仅优化 $\mathcal L_{\mathrm{route}}$ 会在 W3 中退化。因此它必须与下一节的 QDQ 信赖域联合使用。

### 4.4 锚点误差归一化的 QDQ 信赖域

定义候选相对锚点的真实部署位移

$$
D_l(\phi_l)=\widehat W_l(\phi_l)-\widehat W_l^0.
$$

QDQ-Trust 约束

$$
\rho_l(\phi_l)
=\frac{\|D_l(\phi_l)\|_F^2}
{\|E_l^0\|_F^2+\epsilon}
\le \delta_l.
$$

该定义有四个关键性质。

1. **定义在部署对象上。** 分子使用真实 QDQ 后权重，不是连续代理变量。
2. **同时覆盖 code 和 scale。** 无论变化来自整数码翻转还是 scale 漂移，只要反量化权重发生变化就会被计入。
3. **跨层无量纲。** 分母用该层锚点自身的量化误差归一化，使量化困难的层允许更大绝对移动，量化容易的层受到更严格保护。
4. **允许行为改善。** 约束候选相对可靠锚点的移动，而不是强迫候选继续最小化普通权重 MSE。

完整优化问题为

$$
\min_{\phi}\ \mathcal L_{\mathrm{route}}(\phi),
\qquad
\text{s.t. }\rho_l(\phi_l)\le\delta_l, \forall l.
$$

### 4.5 离散部署流形上的有限网格投影

优化器先给出候选 $\phi_l^{cand}$。本文只沿锚点到候选的线段构造

$$
\phi_l(\alpha)=\phi_l^0+alpha(\phi_l^{cand}-\phi_l^0),
\qquad \alpha\in[0,1].
$$

由于 $Q_{\phi}$ 是离散算子，$\rho_l(\phi_l(\alpha))$ 不一定关于 $\alpha$ 单调，因此不能把普通二分搜索称为严格投影。本文在预定有限网格

$$
\mathcal A=\left\{0,\frac1G,\frac2G,\ldots,1\right\}
$$

上逐点执行真实 QDQ，选择最大的可行网格点

$$
\alpha_l^*=\max\left\{\alpha\in\mathcal A:
\widehat\rho_l(\phi_l(\alpha))\le\delta_l\right\}.
$$

若完整候选可行，则 $\alpha_l^*=1$，算法不改变优化器更新；若候选跨越危险的部署边界，则更新被缩回到一个抽样可行的量化单元。

### 4.6 确定性哈希分层抽样

每一步对全模型所有权重执行 QDQ 会带来较高成本。优化阶段使用每层固定数量的确定性哈希分层样本估计 $\rho_l$。样本位置由层名、张量形状和实验 seed 共同生成，避免固定周期采样与 group size 发生混叠。

需要强调的是，$\widehat\rho_l\le\delta_l$ 只是优化期抽样约束，不是全权重严格证书。因此本文把两种审计明确分开：

- 训练期间报告 sampled candidate ratio、projected ratio、投影次数和平均 $\alpha$；
- 导出后解包全部 packed tensor，精确计算全模型代码翻转率、真实 QDQ 位移、锚点 SSE 和候选 SSE。

### 4.7 理论分析

#### 命题 1：候选相对锚点的重构退化界

若某层满足精确约束 $\rho_l(\phi_l)\le\delta_l$，则

$$
\|D_l\|_F\le\sqrt{\delta_l}\|E_l^0\|_F.
$$

又因为

$$
W_l-\widehat W_l
=E_l^0-D_l,
$$

由三角不等式和反三角不等式可得

$$
(1-\sqrt{\delta_l})_+\|E_l^0\|_F
\le
\|W_l-\widehat W_l\|_F
\le
(1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

因此候选相对锚点的重构 SSE 满足

$$
\frac{\|W_l-\widehat W_l\|_F^2}
{\|E_l^0\|_F^2}
\le(1+\sqrt{\delta_l})^2.
$$

这个界给出了半径的直接解释：方法允许普通重构误差在可控范围内变差，从而为行为目标留下空间，但不会允许候选任意远离可靠锚点。

#### 命题 2：局部响应漂移界

设输入二阶矩为

$$
\Sigma_x=\mathbb E[xx^\top],
$$

且 $\lambda_{\max}(\Sigma_x)\le M_x$，则

$$
\mathbb E\|D_lx\|_2^2
=\operatorname{tr}(D_l\Sigma_xD_l^\top)
\le M_x\|D_l\|_F^2
\le M_x\delta_l\|E_l^0\|_F^2.
$$

因此 QDQ 半径直接控制由候选相对锚点位移引起的期望线性响应漂移。

#### 命题 3：端到端扰动传播界

将量化网络写为

$$
f=F_L\circ F_{L-1}\circ\cdots\circ F_1.
$$

假设后续块 $F_k$ 对隐藏状态是 $K_k$-Lipschitz，并且第 $l$ 块的权重扰动满足

$$
\|F_l(h;\widehat W_l)-F_l(h;\widehat W_l^0)\|_2
\le B_l(h)\|D_l\|_F.
$$

逐层把候选块替换为锚点块并使用三角不等式，可得

$$
\|f_{\phi}(x)-f_{\phi^0}(x)\|_2
\le
\sum_{l=1}^{L}
\left(\prod_{k=l+1}^{L}K_k\right)
B_l(h_{l-1})
\sqrt{\delta_l}\|E_l^0\|_F.
$$

这个界说明，早期层的一次部署位移会被后续消费者敏感度连乘放大。它解释了为什么一个有利的局部损失梯度仍可能在多层网络中造成灾难性结果，也解释了为什么长链生成比单步 teacher-forced 指标更容易暴露量化扰动。

本文不声称已经得到紧致的 $K_k$ 或 $B_l$，也不把该上界解释成任务准确率保证。它的作用是确定正确的受控对象，并为“只移除 QDQ”的因果实验提供理论动机。

### 4.8 仓库锚点安全选择

候选模型完成后，只使用 validation 数据构造风险向量

$$
R(\phi)=\left(
\operatorname{PPL},
-A_{top1},
-A_{fragile},
F_{confident},
V_{margin}
\right),
$$

其中分别表示验证集 PPL、教师 top-1 一致率、脆弱 token 一致率、高置信翻转率和平均 margin violation。候选只有在所有指标都不超过预注册容差时才能被选中：

$$
R_j(\phi^{cand})
\le R_j(\phi^{ref})+\varepsilon_j,
\qquad\forall j.
$$

否则最终 manifest 返回仓库 checkpoint。test PPL、六任务和 GSM8K 从不参与模型选择，只用于冻结后的报告。这个机制不能保证所有未知分布上绝对安全，但能保证一个已经在验证指标上退化的实验候选不会替换仓库模型。

### 4.9 完整算法

```text
算法 1：QDQ-Trust 量化器优化

输入：冻结 FP 模型 W；校准集 D；锚点量化器 φ0；
      QDQ 半径 δ；网格大小 G；末端 top-k；前向 KL 权重 λf
输出：候选 packed checkpoint 或仓库 fallback

1. 使用仓库量化流程构造 φ0 和锚点权重 W_hat0 = Qφ0(W)
2. 冻结所有 FP 参数；仅注册 rounding、clipping、scale 为可训练变量
3. 记录 effective components 与参数范围审计
4. 对每个 Transformer 块 l：
   a. 若 l < L，计算 Huber(hq_l, hfp_l)
   b. 若 l = L，经冻结 norm/head 计算 Band-RKL + λf Band-FKL
   c. 优化器给出候选 φcand_l
   d. 对 α ∈ {0, 1/G, ..., 1} 执行真实 QDQ
   e. 计算确定性哈希样本上的归一化部署位移 ρ_hat_l(α)
   f. 选择最大的可行 α*，更新 φ_l ← φ0_l + α*(φcand_l-φ0_l)
5. 导出标准 packed checkpoint
6. 解包所有量化张量，执行 exact code/QDQ/SSE audit
7. 只读取 validation 指标执行 repository-anchor safety gate
8. 若全部门槛通过，返回候选；否则返回仓库 checkpoint
```

---

## 5 实验

### 5.1 实验设置

#### 模型与位宽

主实验使用：

- Qwen3-4B-Instruct-2507；
- Qwen3-8B；
- Meta-Llama-3-8B；
- W3A16，对称权重量化，group size 128。

W4A16 用于饱和区间验证，W2A16 用于极低位宽压力测试。

#### 校准与优化

W3 主实验采用 Pile-10k 校准数据，16 条序列、长度 512、30 iterations、batch size 2。W2 全预算实验采用 512 条序列、长度 2048、1000 iterations、batch size 8。全部模型都冻结 FP 权重，只优化量化器变量。

#### 评测

- PPL：WikiText-2 raw，sequence length 2048；
- 准确率：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande；
- 困难生成：完整 GSM8K CoT，共 1,319 题；
- 强基线：仓库 AutoRound/MSE 与同 token GPTQModel 7.0；
- 模型选择：只使用 WikiText-2 validation 和验证集行为指标；test 与下游任务只做最终报告。

本文不进行多 seed 消融。稳定性证据来自固定其他条件、只移除核心机制的因果干预，以及跨规模、跨架构和跨任务验证。

### 5.2 Qwen3 W3 主结果

| 模型 | 方法 | WikiText-2 PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-4B | 仓库 AutoRound/MSE | 15.90 | 61.15% |
| Qwen3-4B | Imatrix/WrapperV2 + MSE | 19.98 | — |
| Qwen3-4B | GPTQModel 7.0 | 12.97 | 60.92% |
| Qwen3-4B | **QDQ-Trust** | **12.28** | **64.28%** |
| Qwen3-8B | 仓库 AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | **QDQ-Trust** | **11.51** | **67.49%** |

Qwen3-4B 上，QDQ-Trust 相对仓库 MSE 将 PPL 降低 22.77%，六任务宏平均提升 3.13 个百分点；相对同 token GPTQ，PPL 继续降低 5.35%，六任务宏平均高 3.36 个百分点。候选在六项任务上同时超过仓库 MSE 和 GPTQ。

Qwen3-8B 上，候选将 PPL 降低 20.59%，六任务宏平均提升 2.22 个百分点，结果为 5 胜 1 负。唯一退化是 ARC-Easy 下降 3.16 个百分点，因此本文把它表述为跨规模整体迁移，而不是逐任务严格单调。

### 5.3 Qwen3-4B 六任务分项结果

| 任务 | 仓库 MSE | QDQ-Trust | 绝对变化 |
|---|---:|---:|---:|
| ARC-Challenge | 49.49% | 52.22% | +2.73pp |
| ARC-Easy | 74.16% | 75.00% | +0.84pp |
| HellaSwag | 60.45% | 63.94% | +3.50pp |
| LAMBADA | 47.66% | 54.90% | +7.24pp |
| PIQA | 72.14% | 73.23% | +1.09pp |
| WinoGrande | 62.98% | 66.38% | +3.39pp |
| **宏平均** | **61.15%** | **64.28%** | **+3.13pp** |

LAMBADA 的提升最大，这与方法直接约束末端词表分布的设计一致；但其余常识和推理任务也同步改善，说明收益没有局限于语言建模指标。

### 5.4 QDQ 机制因果消融

| 方法 | PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| 仓库 MSE | 15.90 | 61.15% |
| 路由目标，无 QDQ | 18.59 | 60.64% |
| **路由目标 + QDQ-Trust** | **12.28** | **64.28%** |

无约束路由目标比仓库 MSE 更差，说明 Huber/Band-KL 本身并不足以产生主结果。恢复 QDQ 后，PPL 相对无约束版本降低 33.93%，宏平均提高 3.64 个百分点。这是对核心部署几何的直接机制干预。

### 5.5 跨架构初始化器—目标函数因子实验

Meta-Llama-3-8B validation PPL：

| 目标 | 标准初始化 | Imatrix/WrapperV2 |
|---|---:|---:|
| MSE | **19.85** | 1347.40 |
| 路由 LOQ + QDQ | 41.53 | **8.37** |

选中的组合在冻结 test 上达到 8.14 PPL，而最强仓库锚点为 18.69，相对降低 56.44%。其六任务结果如下。

| 任务 | 仓库锚点 | QDQ-Trust | 绝对变化 |
|---|---:|---:|---:|
| ARC-Challenge | 38.48% | 47.53% | +9.04pp |
| ARC-Easy | 62.37% | 73.65% | +11.28pp |
| HellaSwag | 64.21% | 73.91% | +9.70pp |
| LAMBADA | 24.32% | 69.03% | +44.71pp |
| PIQA | 74.21% | 77.53% | +3.32pp |
| WinoGrande | 63.77% | 70.72% | +6.95pp |
| **宏平均** | **54.56%** | **68.73%** | **+14.17pp** |

四个格点的 NLL difference-in-differences 为 $-5.8194$，表明组合收益远非两个主效应的简单相加。这个结果也解释了为什么方法必须记录有效组件，而不能只报告一个模糊的“开启扩展”选项。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match | Strict exact match |
|---|---:|---:|
| 仓库 AutoRound/MSE W3 | 58.61% | 62.24% |
| **QDQ-Trust W3** | **71.80%** | **68.92%** |
| **绝对提升** | **+13.19pp** | **+6.67pp** |

两个实验臂均覆盖完整 1,319 题，并使用相同的 lm-eval generation 协议。Flexible 口径相对提升 22.51%。即使保守地把两个臂当作独立样本，标准化差异也分别约为 7.18 和 3.61。两个答案抽取规则方向一致，说明结果不是单一 parser 偶然性。

GSM8K 的增益显著大于六任务宏平均，符合误差传播动机：长链推理会反复消费模型自己生成的前缀，早期 token 的量化扰动更容易级联放大。

### 5.7 精确部署审计

Qwen3-4B W3 的 exact audit 覆盖 252 个量化张量和 3,633,315,840 个代码。候选相对锚点有 1.1618% 的代码发生变化，全模型精确 QDQ 位移比为 0.11818。候选普通重构 SSE 略差于锚点，但 PPL 和任务结果明显更好。

这排除了两种平凡解释：

1. 候选不是简单回退到锚点，因为真实 packed codes 已发生变化；
2. 候选也不是仅仅找到更低的普通权重 MSE，因为其 SSE 略差而行为更好。

### 5.8 W4 饱和区间与安全回退

W4 仓库配方下，候选 test PPL 从 10.55 改善到 10.34，但六任务宏平均从 68.61% 降到 68.44%，结果为 3 胜 3 负。一个额外 decision-margin loss 虽然改善部分一致性指标，却使 validation PPL 超过预注册容差，因此同样被拒绝。

最终 W4 manifest 返回仓库 checkpoint。这个结果说明 QDQ-Trust 的主要价值位于更脆弱的 W3 区间；在接近饱和的 W4 中，额外行为目标可能只改变不同指标之间的权衡。

### 5.9 W2 全预算失败边界

| 方法 | Validation PPL | Test PPL | 是否选中 |
|---|---:|---:|---|
| **AutoRound/MSE，全预算** | **30.03** | **28.93** | 是 |
| QDQ-Trust，全预算 | 39.07 | 37.79 | 否 |

早期 16 条、长度 512、30 iterations 的小预算压力测试中，MSE 基线 PPL 高达 281.09，而 QDQ-Trust 为 49.61。完整 512 条、长度 2048、1000 iterations 公平协议把 MSE 降到 28.93，并反转相对排序。这说明早期结果主要反映候选在欠优化条件下收敛更快，不能用于声称超过强 W2 基线。

W2 失败提供了重要设计边界：量化单元变得更粗后，固定行为目标可能把优化器推离一个已经很强的重构解，而固定相对 QDQ 半径又不足以刻画不同代码边界的局部风险。未来 W2 方法应考虑由代码稳定性和传播敏感度共同决定的自适应路由与预算，而不是继续扫描固定 $\delta$。

---

## 6 讨论

### 6.1 方法的真正创新点是什么

本文的创新不在于单独发明 Huber、KL、哈希采样或 AutoRound 优化器，而在于把三个原本分离的问题统一起来：

1. 行为目标决定“往哪里优化”；
2. post-QDQ 信赖域决定“在真实部署空间中最多能走多远”；
3. 仓库锚点安全门决定“候选失败时是否允许替换已有模型”。

如果只有行为目标，W3 会退化；如果只有 QDQ 半径，模型只是停留在锚点附近而缺少行为改善方向；如果没有安全门，W4/W2 的负候选可能被错误交付。这一闭环比单纯增加一个损失权重更接近完整的方法创新。

### 6.2 为什么 W3 比 W4 更受益

W4 的量化网格较密，普通仓库方法已经能得到较好解。实验中，不同 QDQ 半径甚至可能落在同一量化等价类，产生字节级相同的 checkpoint。此时 QDQ 投影接近恒等映射，新增方法的收益空间有限。

W3 的网格更粗，行为目标更新更容易跨越离散边界，无约束版本因此明显退化；QDQ 信赖域在这个区间真正承担稳定作用。W2 则更加极端，固定半径与固定目标已经不足，需要新的自适应机制。

### 6.3 与 On-Policy 量化器训练的关系

QDQ-Trust 与 on-policy prefix distillation 并不冲突。前者控制部署几何，后者改变校准状态分布。未来可以让当前量化模型生成前缀，在这些前缀上查询 FP teacher，并仍使用 QDQ-Trust 限制量化器更新。但在本文中不加入该模块，原因是当前主结果已经能够由仓库验证过的行为目标和部署约束解释；提前加入 on-policy 会增加生成成本，并削弱对核心机制的因果归因。

### 6.4 实际部署开销

训练阶段需要额外执行 sampled QDQ、末端词表分布计算和导出后 exact audit，但这些都是离线量化成本。部署阶段只保留普通低比特 code、scale 和已有 kernel 所需元数据，不增加 adapter、额外分支或在线变换。因此推理期参数量和计算图与标准量化模型一致。

---

## 7 局限性

1. 当前理论界依赖层级 Lipschitz 和局部扰动假设，尚未估计紧致的真实网络常数；理论用于解释受控对象，不能直接预测准确率。
2. 优化期间使用确定性抽样 QDQ，因此训练半径不是全模型严格保证；必须依赖导出后的 exact packed audit。
3. 困难生成目前只覆盖 GSM8K，尚未加入 IFEval、开放式对话 judge 和代码生成。
4. GSM8K 没有同协议 FP 对照，因此本文只声称超过仓库 W3 量化基线，不声称超过或完全恢复 FP reasoning。
5. 当前固定目标与固定 QDQ 半径在全预算 W2 上失败，不能推广为所有位宽通用方案。
6. 近期 FOCUS、ReQAT、QUASAR 等方法使用不同硬件格式或全参数 QAT，无法与本文的 integer W3 quantizer-only PTQ 做完全同表比较。本文已经加入同 token GPTQ 和仓库 AutoRound 强基线，但未来仍应关注新的直接 W3 对手。
7. 本文没有用多 seed 表格作为主要证据；虽然机制消融、跨模型和完整任务结果更直接，未来若投稿规范明确要求统计重复，可补充置信区间或 paired bootstrap，但不应替代机制实验。

---

## 8 结论

本文提出 QDQ-Trust，把可学习 PTQ 的稳定性约束从连续代理参数空间移动到真正部署的 post-QDQ 权重空间。方法以可靠仓库量化模型为锚点，用锚点自身量化误差归一化候选位移，并将中间块的稳健响应重构与末端词表分布监督按消费者接口路由。基础权重全程冻结，最终模型保持标准 packed 格式和零额外推理开销。

理论上，相对锚点重构界说明 QDQ 半径如何限制普通重构退化；局部响应界和端到端传播界说明离散部署扰动怎样被后续网络放大。实验上，固定其他条件只移除 QDQ 会使 W3 的 PPL 与任务准确率同时降到仓库基线以下，证明部署几何是主方法的必要机制。最终结果跨越 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B，并在完整 GSM8K CoT 上获得 13.19 个百分点提升。

本文同时保留 W4 混合结果和 W2 全预算失败，不把局部正结果包装成普遍胜出。validation-only 仓库锚点安全门确保实验候选只有在已记录风险指标上非退化时才会替换已有模型。总体而言，QDQ-Trust 展示了一条比“继续堆损失项”更清晰的低比特优化路线：先选择与模型行为一致的方向，再用真实部署几何限制步长，最后用可靠锚点保证失败可回退。

---

## 参考文献

1. Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. **GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers.** arXiv:2210.17323, 2022.
2. Lin, J., Tang, J., Tang, H., et al. **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.** arXiv:2306.00978, 2023.
3. Shao, W., Chen, M., Zhang, Z., et al. **OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models.** arXiv:2308.13137, 2023.
4. Cheng, W., Zhang, W., Shen, H., et al. **AutoRound: Optimizing Weight Rounding via Sign Gradient Descent for the Quantization of Large Language Models.** arXiv:2309.05516, 2023.
5. Yan, X., Liu, H., Bao, C., et al. **FOCUS: FP4 Optimization via Coupled-Relaxation and Dual-Granularity Scaling.** arXiv:2608.01847, 2026.
6. Li, J.-F., Zhang, M., Xia, X., et al. **BATQuant: Outlier-resilient MXFP4 Quantization via Learnable Block-wise Optimization.** arXiv:2603.16590, 2026.
7. Wang, S., Li, C., Kang, Y., Fan, J., and Yao, A. **CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs.** arXiv:2606.26650, 2026.
8. Lee, J., Lee, S., Kim, J., et al. **ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training.** arXiv:2606.15682, 2026.
9. Counathe, V., Athiwaratkun, B., De Sa, C., and Zhang, T. **QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction.** arXiv:2608.13966, 2026.
10. Chen, X., Wang, J., Zhu, W., et al. **SODA: Semi On-Policy Black-Box Distillation for Large Language Models.** arXiv:2604.03873, 2026.
