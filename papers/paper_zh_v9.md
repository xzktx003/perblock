# QDQ-Trust：低比特大语言模型的部署空间信赖域与反事实块认证

## 摘要

可学习后训练量化通常借助连续松弛来优化舍入、截断和尺度参数，部署时却必须将这些参数折叠为离散整数码。这种训练空间与部署空间的错位带来两个问题。首先，连续代理损失下降并不保证最终量化权重只发生小幅变化；一次看似温和的参数更新可能同时跨越大量量化边界。其次，逐块训练得到的局部改进未必能够相加，多个候选块合并后可能在完整网络中相互放大误差。本文据此提出 QDQ-Trust，一种冻结全精度权重的低比特后训练量化方法。QDQ-Trust 以稳定量化模型为锚点，直接约束候选模型相对锚点的 quantize-dequantize 后权重位移，并用锚点自身的量化误差归一化各块的信赖域半径。在候选生成之后，我们进一步提出双向 held-out 反事实块认证 Bi-HCBA：沿浅层到深层和深层到浅层两个固定方向，将候选块逐一置入当前完整模型，只有在预先声明的验证风险上取得条件改进时才接受替换，并在测试前冻结风险较低的方向。最终模型仍为单一标准 packed checkpoint，不引入适配器、路由器或额外推理分支。

在整数 W3A16、group size 128 和 8,192 个量化校准 token 的设置下，QDQ-Trust 在 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 上均同时改善 WikiText-2 test PPL 与六项零样本任务宏平均。Qwen3-4B 上，QDQ-Trust 以 12.2790 PPL 和 64.28% 宏平均超过公开 Qwen3 兼容 OmniQuant 实现的 12.3398 与 63.49%；后者使用非对称 W3、262,144 个校准 token 和 20 epochs。Bi-HCBA 进一步达到 11.9767 PPL、64.47% 宏平均和 74.07% GSM8K flexible exact match。跨模型结果同时揭示了第二阶段的边界：Bi-HCBA 在三个模型上都降低 PPL，但 Qwen3-8B 和 Meta-Llama-3-8B 的六任务宏平均分别下降 0.47 和 0.06 个百分点。因此，QDQ-Trust 是当前证据支持的跨模型主方法；Bi-HCBA 的保证只覆盖预先声明的选择风险，不覆盖全部能力指标。W4 的混合结果与 W2 的全预算失败进一步将本文结论限定在小预算、quantizer-only 的 W3 PTQ。

关键词：大语言模型量化；后训练量化；可学习舍入；部署空间；信赖域；反事实块认证

---

## 1 引言

大语言模型推理需要反复从显存读取大规模权重。权重量化把 BF16 或 FP16 权重映射到低比特表示，能够减少模型存储与内存带宽开销。量化感知训练可以利用大量数据修复低比特损伤，但往往需要更新全模型或较大范围的权重；后训练量化只依赖少量无标签文本，更适合已有模型的快速部署。GPTQ [1]、AWQ [2]、OmniQuant [3] 和 AutoRound [4] 分别从近似二阶补偿、激活感知缩放、等价变换和可学习舍入等角度改进了这一过程。

现有可学习 PTQ 大多在连续代理空间中优化局部重构误差。实际部署模型却由离散量化算子决定。设冻结的全精度权重为 $W$，量化器参数为 $\phi$，则部署权重为

$$
\widehat W(\phi)=Q_{\phi}(W).
$$

$Q_{\phi}$ 包含截断、尺度计算、整数码映射、舍入与反量化，并在量化边界处不连续。因此，$\phi$ 的欧氏距离很小，甚至连续代理损失明显下降，都不能推出 $\widehat W(\phi)$ 只发生小幅变化。单独约束 rounding logit、scale 或代码翻转率也不充分，因为这些因素共同决定最终部署权重。

逐块优化还隐含了另一个更少被检验的假设：局部收益可以相加。我们的实验表明，这一假设并不成立。在 Qwen3-4B 上，一个由消费者接口监督得到的完整候选模型把 validation PPL 从锚点的 12.84 恶化到 13.08；然而，将其中若干候选块单独放回完整模型时，端到端 NLL 反而下降。更重要的是，块 13、18 和 26 相对原始锚点有利，在浅层到深层的组合上下文中也有利，却在已经接受若干后层候选块的反向上下文中变为有害。候选块的价值取决于当前已接受集合，而不是一个与上下文无关的局部分数。

这两个失效模式发生在不同阶段。训练空间与部署空间的错位需要约束候选的真实部署位移；候选块之间的非加性交互需要在完整模型中重新判断。QDQ-Trust 处理第一个问题：它以稳定量化模型为锚点，在 post-QDQ 权重空间中建立归一化信赖域。Bi-HCBA 处理第二个问题：它在 held-out 文本上执行完整模型反事实替换，检查两个确定性拓扑方向，并依据预先声明的风险冻结最终组合。

公开基线复现进一步检验了第一阶段相对公开方法的表现。我们使用固定提交的 LightCompress Qwen3 兼容实现，在 Qwen3-4B 上运行 OmniQuant W3A16/G128。该基线使用 32 倍唯一校准 token、20 epochs 和具有更大表示自由度的非对称量化。尽管预算更大，OmniQuant 的统一评测 PPL 和六任务宏平均仍分别为 12.3398 和 63.49%，均低于 QDQ-Trust 的 12.2790 和 64.28%。这一比较排除了收益只来自弱仓库锚点的解释，但它仍是单模型、实现级的公开基线结果，不能扩写为所有 W3 方法上的普遍领先。

本文还区分“降低语言建模风险”与“保持所有下游能力”。Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 上，Bi-HCBA 选择的模型都取得更低的 WikiText-2 test PPL，说明验证 NLL 能够泛化到同类测试风险；但六任务宏平均只在 Qwen3-4B 上提高。C4 PPL 与 token 级教师一致性也不能可靠预测任务平均是否非退化。这个负结果直接限定了 Bi-HCBA 的方法定位。

本文的贡献如下。

1. 提出锚点误差归一化的 post-QDQ 信赖域。该约束直接作用于最终部署权重，在同一度量中吸收舍入、截断与尺度变化造成的离散位移。
2. 提出 Bi-HCBA。该方法以前向和反向两个固定顺序测量候选块相对当前完整模型的条件价值，并在测试前依据 held-out 风险冻结最终组合。
3. 通过移除 QDQ、独立块合并、双向顺序、条件改善符号翻转和 packed-code 审计，验证部署约束与组合认证的实际作用，并排除若干替代解释。
4. 在 Qwen3-4B 上完整复现公开 Qwen3 兼容 OmniQuant W3 基线，并在三个模型上报告 QDQ-Trust 与 Bi-HCBA 的完整结果。W4 混合、W2 失败和任务目标错位也进入主文，本文不作位宽无关或能力无条件非退化的主张。

---

## 2 相关工作

### 2.1 重构型后训练量化

GPTQ 使用近似二阶信息补偿顺序量化误差 [1]；AWQ 根据激活统计保护显著权重 [2]；OmniQuant 联合学习截断与等价变换 [3]；AutoRound 使用符号梯度优化舍入和截断 [4]。这些方法确立了低成本 PTQ 的基本范式：在少量校准数据上优化权重、激活或块输出的局部近似。QDQ-Trust 不改变基础整数表示，也不替代候选生成目标。它约束的是可学习量化器相对可靠锚点的真实部署位移。

原始 OmniQuant 公开仓库不支持 Qwen3。为避免引用不可比的论文表格，本文使用 LightCompress 的 Qwen3 兼容实现重新运行 W3A16/G128，并公开固定提交、配置、兼容补丁、完整日志和 checkpoint 哈希。该实现保存 fake-dequantized checkpoint，因此本文只比较模型质量，不比较 checkpoint 大小或推理吞吐。

### 2.2 旋转与小参数量化优化

QuaRot 通过计算不变旋转抑制激活离群值 [5]，SpinQuant 进一步学习旋转矩阵 [6]。FOCUS 只优化 FP4 scale 与 relaxation coefficient，BATQuant 学习适配 MXFP4 block 的变换与 clipping，CAT-Q 则调整三值量化中的调制和阈值 [7-9]。这些工作说明，冻结全精度权重后，小型量化参数空间仍能修复明显的部署损伤。本文研究可显式读取 post-QDQ 权重的量化器，不限定 FP4 或三值格式。

### 2.3 量化感知训练与蒸馏

ReQAT 针对低熵推理 token 的尾质量膨胀进行 FP4 QAT [10]，QUASAR 则结合显著性搜索与全权重量化训练 [11]。这类方法使用数千万到数亿 token，并更新更大的参数空间，适合追求极低位宽下的绝对能力上限。本文使用不足 0.1M 唯一文本 token，只更新量化器参数，目标是改善资源受限 PTQ。不同数值格式、训练预算和可训练参数范围下的结果不能直接拼入同一排行榜。

On-policy 蒸馏在学生自身访问的前缀上查询教师，主要解决 teacher-forced 训练的状态分布偏移。本文研究的是离散部署位移与离线候选组合，两者并不相同。现有结果可以通过冻结 checkpoint 与反事实替换直接验证，因此本文没有引入 rollout 训练。On-policy quantizer adaptation 是值得单独研究的方向，但不是解释本文结果所需的组件。

### 2.4 块级选择与模型组合

块级重构降低了大模型 PTQ 的优化成本，但组合阶段通常默认各块相互独立。层替换、模型融合和专家路由也常使用独立层评分。Bi-HCBA 的差异在于，每个候选块都在当前完整量化模型中评估，接受集合会随前序决策更新。选择完成后只保留一个普通量化 checkpoint，不需要双模型常驻或运行时路由。

---

## 3 问题定义与经验动机

### 3.1 量化设置

考虑包含 $L$ 个 Transformer 块的全精度模型 $M^{\mathrm{fp}}$。第 $l$ 个待量化权重为 $W_l$。锚点量化器与候选量化器分别导出

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),
\qquad
\widehat W_l=Q_{\phi_l}(W_l).
$$

可训练变量 $\phi_l$ 仅包含 rounding、clipping 和 scale 等量化器参数，全精度权重 $W_l$ 始终冻结。本文主实验使用整数 W3A16、group size 128 的 packed 表示。

### 3.2 失效模式一：行为目标没有部署半径

权重 MSE 无法完整描述语言模型行为。我们因此在中间块匹配稳健隐藏响应，在靠近输出的块匹配词表分布，并用梯度冲突投影保护锚定目标。然而，更贴近行为的监督并不自动带来更安全的量化结果。

在 Qwen3-4B W3A16 上，保持模型、数据与训练预算不变，接口感知目标在移除 QDQ 约束后得到 18.5867 test PPL 和 60.64% 六任务宏平均，均差于 AutoRound/MSE 的 15.8988 和 61.15%。恢复 post-QDQ 约束后，两项指标达到 12.2790 和 64.28%。这组干预表明，行为目标可以提供有用的搜索方向，但部署信赖域决定更新能否安全落到离散 checkpoint。

### 3.3 失效模式二：局部收益不可相加

设锚点模型为 $M^A$，候选块集合为 $\{B_l^C\}_{l=1}^{L}$。在当前模型 $M$ 中替换第 $l$ 个块得到 $M\oplus B_l^C$，定义该替换的条件改善为

$$
\Delta_l(M)=
\mathcal R_{\mathrm{sel}}(M)-
\mathcal R_{\mathrm{sel}}(M\oplus B_l^C).
$$

$\Delta_l(M)>0$ 只说明该块在当前上下文中有利。每次接受替换都会改变 $M$，进而改变后续块的 $\Delta_l$。因此，“独立评分后一次性合并”与“基于当前完整模型的条件选择”一般不是同一个问题。

Qwen3-4B 上，前向条件选择恰好与独立合并导出同一 checkpoint，说明自然层序没有暴露额外交互；反向遍历却使三个块的条件改善由正变负。该观察促使我们检查两个确定的拓扑端点，而不假设某一固定层序普遍更优。

---

## 4 方法

### 4.1 总体流程

方法包含三个对象：可靠锚点 $M^A$、受约束候选 $M^C$ 和认证后的最终模型。

1. 训练或复用一个稳定的量化锚点。
2. 在相同量化拓扑上，用接口感知目标训练候选，同时执行 QDQ-Trust 投影。
3. 分别以前向和反向顺序执行完整模型反事实块认证。
4. 在测试前依据预先声明的 held-out 风险选择方向并冻结 checkpoint。
5. 导出单一 packed 模型，随后运行 PPL 与下游任务评测。

第一阶段回答“候选可以离开锚点多远”，第二阶段回答“哪些候选块在当前完整模型中值得保留”。

### 4.2 接口感知的候选目标

对于中间块，候选以锚点或全精度模型的隐藏响应为参照。为降低少数异常 token 的影响，我们使用 Huber 损失

$$
\mathcal L_{\mathrm{hid}}^{(l)}=
\frac{1}{N}\sum_{i=1}^{N}
\operatorname{Huber}\!\left(h_{l,i}^{q}-h_{l,i}^{t}\right).
$$

靠近输出的块直接影响词表决策，隐藏 MSE 未必能保留这些边界。我们在教师 top-$k$ 集合 $\mathcal K_i$ 上使用带状分布蒸馏

$$
\mathcal L_{\mathrm{vocab}}^{(l)}=
\frac{1}{N}\sum_{i=1}^{N}
D_{\mathrm{band}}\!\left(
p_i^{t}|_{\mathcal K_i},
p_i^{q}|_{\mathcal K_i}
\right).
$$

该目标保留教师高概率候选及其相对边界，避免为匹配整个词表的低概率尾部支付不必要的优化成本。若行为梯度 $g_b$ 与锚定梯度 $g_a$ 冲突，即 $g_b^{\top}g_a<0$，则将行为梯度投影为

$$
g_b^{\perp}=g_b-
\frac{g_b^{\top}g_a}{\|g_a\|_2^2+\epsilon}g_a.
$$

消费者接口、Band-RKL、稳健重构和冲突投影共同构成候选生成器。本文不把它们拆成若干平行创新点；它们负责提出行为上可能有利的更新，QDQ-Trust 决定这些更新是否仍处于可接受的部署邻域。

### 4.3 post-QDQ 部署信赖域

定义锚点的量化误差

$$
E_l^0=\widehat W_l^0-W_l,
$$

以及候选相对锚点的实际部署位移

$$
D_l=\widehat W_l-\widehat W_l^0.
$$

QDQ-Trust 使用归一化位移

$$
r_l(\phi_l)=
\frac{\|D_l\|_F^2}
{\|E_l^0\|_F^2+\varepsilon},
$$

并施加约束

$$
r_l(\phi_l)\leq\delta_l.
$$

分母把搜索半径表示为锚点原有量化损伤的相对比例，使不同块能够在可比尺度上受约束。候选优化每隔固定步数执行一次真实 QDQ。我们在有限投影强度集合中选择最接近原更新的可行点；若不存在可行点，则回退到锚点参数。由于约束直接作用于 $\widehat W_l$，舍入、截断和尺度的联合作用都被纳入同一部署度量。

由三角不等式可得

$$
\|W_l-\widehat W_l\|_F
\leq
(1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

该上界只保证候选不会在权重空间任意远离锚点；它不推出 NLL 或任务准确率必然改善。QDQ-Trust 的作用是限制搜索区域，而不是替代行为目标。

### 4.4 双向 held-out 反事实块认证

给定遍历方向 $\pi$，初始化 $M_{\pi}^{(0)}=M^A$。第 $t$ 步令 $l=\pi_t$，并构造只替换当前候选块的反事实模型

$$
\widetilde M_{\pi}^{(t)}=
M_{\pi}^{(t-1)}\oplus B_l^C.
$$

若

$$
\mathcal R_{\mathrm{sel}}\!\left(\widetilde M_{\pi}^{(t)}\right)
<
\mathcal R_{\mathrm{sel}}\!\left(M_{\pi}^{(t-1)}\right)-\tau,
$$

则接受该块，否则保持当前模型不变。本文使用两个固定方向

$$
\pi_{\rightarrow}=(1,2,\ldots,L),
\qquad
\pi_{\leftarrow}=(L,L-1,\ldots,1),
$$

并在测试前选择

$$
\pi^*=\arg\min_{\pi\in\{\pi_{\rightarrow},\pi_{\leftarrow}\}}
\mathcal R_{\mathrm{sel}}\!\left(M_{\pi}^{(L)}\right).
$$

主实验中的 $\mathcal R_{\mathrm{sel}}$ 是 WikiText-2 validation NLL。它与语言建模 PPL 对齐，但不包含下游准确率保证。若部署目标是特定任务，必须在查看测试结果之前，把选择风险替换为与该任务匹配的独立验证指标；不能事后追加权重或修改选择规则。

### 4.5 算法性质与部署形式

完整算法如下。

1. 冻结全精度权重，只开放量化器参数。
2. 使用接口感知目标更新候选量化器。
3. 周期性执行真实 QDQ，计算各块归一化位移并投影到锚点邻域。
4. 保存候选块，但不直接用完整候选替换锚点。
5. 在同一选择集上分别执行前向和反向条件认证。
6. 依据最终 selection NLL 冻结方向与接受集合。
7. 导出单一 packed checkpoint，检查张量键、形状、dtype 和量化码。
8. checkpoint 冻结后才运行 test PPL、六任务和生成评测。

对于任一方向，接受规则使选择风险单调不增。因此

$$
\mathcal R_{\mathrm{sel}}\!\left(M_{\pi^*}^{(L)}\right)
\leq
\min_{\pi\in\{\pi_{\rightarrow},\pi_{\leftarrow}\}}
\mathcal R_{\mathrm{sel}}\!\left(M_{\pi}^{(L)}\right)
\leq
\mathcal R_{\mathrm{sel}}(M^A).
$$

这是选择集上的确定性性质，不是测试集泛化定理。Bi-HCBA 在离线阶段完成选择，部署时只保留一个标准量化模型。

---

## 5 实验

### 5.1 实验设置

主模型为 Qwen3-4B-Instruct-2507，跨模型实验使用 Qwen3-8B 和 Meta-Llama-3-8B。主量化格式为整数 W3A16，group size 128。QDQ-Trust 的量化训练使用 Pile-10k 的 16 条长度为 512 的序列，共 8,192 个校准 token，每块优化 30 iterations。Bi-HCBA 使用 WikiText-2 raw validation 的 32 条长度为 2048 的序列，共 65,504 个唯一选择 token。所有实验均冻结全精度权重。

PPL 在 WikiText-2 raw test 上评测，sequence length 为 2048。准确率使用 lm-eval-harness，覆盖 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 和 WinoGrande。Qwen3-4B 另在完整 1,319 题 GSM8K 上进行 CoT 评测。所有方向与接受集合先由选择集冻结，之后才运行 test 和下游任务。

直接基线包括 AutoRound/MSE、使用相同 8,192 个校准 token 的 GPTQModel 7.0，以及公开的 LightCompress OmniQuant。OmniQuant 使用非对称 W3、group size 128、128×2048 WikiText-2 token 和 20 epochs；这相当于 32 倍唯一校准 token 和约 21.33 倍名义 per-block token-iteration 乘积。该配置有意给公开基线更充分的优化预算。所有 PPL 与六任务结果均由同一仓库评测器计算。

### 5.2 Qwen3-4B W3 主结果

| 方法 | 对称性 | 唯一量化校准 token | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|---:|
| BF16 | 不适用 | 0 | 10.0557 | 未测 |
| AutoRound/MSE | 对称 | 8,192 | 15.8988 | 61.15% |
| 同 token GPTQModel 7.0 | 对称 | 8,192 | 12.9724 | 60.92% |
| LightCompress OmniQuant | **非对称** | **262,144** | 12.3398 | 63.49% |
| QDQ-Trust | 对称 | 8,192 | **12.2790** | **64.28%** |
| 前向 HCBA | 对称 | 8,192 | 11.9894 | 64.34% |
| QDQ-Trust + Bi-HCBA | 对称 | 8,192 | **11.9767** | **64.47%** |

相对 AutoRound/MSE，最终方法将 PPL 降低 24.67%，六任务宏平均提高 3.32 个百分点；相对同 token GPTQ，PPL 降低 7.68%。更重要的是，QDQ-Trust 相对公开 OmniQuant 将 PPL 降低 0.49%，宏平均提高 0.79 个百分点；Bi-HCBA 的对应优势为 2.94% 和 0.98 个百分点。若把 BF16 与 AutoRound/MSE 的 PPL 差距定义为量化退化，QDQ-Trust 恢复其中 61.95%，Bi-HCBA 恢复 67.12%。该恢复率只描述 PPL。

### 5.3 公开 OmniQuant 逐任务比较

| 任务 | OmniQuant | QDQ-Trust | Bi-HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 51.11% | **52.22%** | 52.05% |
| ARC-Easy | **76.52%** | 75.00% | 75.34% |
| HellaSwag | 62.96% | **63.94%** | 63.77% |
| LAMBADA | 52.65% | 54.90% | **56.08%** |
| PIQA | 73.29% | 73.23% | **73.67%** |
| WinoGrande | 64.40% | **66.38%** | 65.90% |
| 宏平均 | 63.49% | 64.28% | **64.47%** |

QDQ-Trust 相对 OmniQuant 为 4 胜 2 负，Bi-HCBA 为 5 胜 1 负。OmniQuant 在 ARC-Easy 上最好，QDQ-Trust 在 PIQA 上低 0.05 个百分点。因此，本文方法没有逐任务支配公开基线；宏平均优势主要来自 ARC-Challenge、HellaSwag、LAMBADA 和 WinoGrande。

LightCompress 内置评测给出 12.330714 PPL，统一评测器从冻结 checkpoint 得到 12.339796。主表使用后者。公开复现保存的是已经应用量化误差的 fake-dequantized checkpoint，而 QDQ-Trust 保存 packed W3。两者的 PPL 与准确率可比较，checkpoint 大小、吞吐和实际显存占用不可直接比较。

### 5.4 QDQ 的因果干预

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% |
| 接口感知目标，无 QDQ | 18.5867 | 60.64% |
| 接口感知目标 + QDQ-Trust | **12.2790** | **64.28%** |

移除 QDQ 后，接口感知目标同时损害 PPL 与宏平均。恢复 QDQ-Trust 后，PPL 相对无约束版本降低 33.94%，宏平均提高 3.64 个百分点。由于模型、数据、预算与行为目标保持不变，这一干预支持如下解释：行为目标给出搜索方向，post-QDQ 部署半径阻止更新跨越破坏性的离散边界。

### 5.5 条件性与顺序消融

| 选择方式 | Selection NLL ↓ | 接受块数 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|---:|---:|
| 前向条件 HCBA | 2.410306 | 13 | 11.9894 | 64.34% |
| 独立评分后合并 | 2.410306 | 13 | 11.9894 | 64.34% |
| 反向条件 HCBA | **2.410064** | 10 | **11.9767** | **64.47%** |

前向条件选择与独立评分接受相同的 13 个块，导出的 safetensors SHA-256 完全一致。这个负结果排除了“自然层序条件性”作为收益来源。反向遍历剔除块 13、18 和 26，并在 test 打开前因更低的 selection NLL 被选中。

| 块 | 相对原始锚点的独立 $\Delta$ | 前向上下文 $\Delta$ | 反向上下文 $\Delta$ |
|---:|---:|---:|---:|
| 13 | +0.000093 | +0.000470 | -0.000076 |
| 18 | +0.001286 | +0.000800 | -0.000317 |
| 26 | +0.000035 | +0.000427 | -0.000148 |

三个块在原始锚点和前向组合中有利，在接受若干后层候选后的反向组合中却变为有害。条件改善的符号翻转直接说明，块价值取决于组合上下文。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust | 71.80% | **68.92%** |
| 前向 HCBA | 72.55% | 68.61% |
| Bi-HCBA | **74.07%** | 68.46% |

Bi-HCBA 相对 AutoRound/MSE 的 flexible 与 strict 指标分别提高 15.47 和 6.22 个百分点。相对 QDQ-Trust，flexible 提高 2.27 个百分点，strict 下降 0.46 个百分点。两个答案抽取口径给出不同方向，因此本文只把该实验作为生成能力的补充证据，不用单一口径概括整体推理能力。

### 5.7 QDQ-Trust 的跨模型结果

| 模型 | 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-4B | AutoRound/MSE | 15.90 | 61.15% |
| Qwen3-4B | QDQ-Trust | **12.28** | **64.28%** |
| Qwen3-8B | AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | QDQ-Trust | **11.51** | **67.49%** |
| Meta-Llama-3-8B | MSE/PTQ 锚点 | 18.69 | 54.56% |
| Meta-Llama-3-8B | QDQ-Trust | **8.14** | **68.73%** |

QDQ-Trust 在三个模型上均同时改善 PPL 与六任务宏平均。Qwen3-8B 的 PPL 降低 20.59%，宏平均提高 2.22 个百分点。Meta-Llama-3-8B 的完整 $2\times2$ 因子实验显示，初始化与包装扩展和“接口目标加 QDQ”之间存在强交互：任一因素单独启用都不稳定，组合后才得到 8.14 PPL。由于 Llama 的 MSE/PTQ 锚点偏弱，该结果用于验证跨架构机制，不用于宣称公开 SOTA。

### 5.8 Bi-HCBA 的跨模型结果

| 模型 | QDQ 锚点 PPL | Bi-HCBA PPL | 相对变化 | 锚点六任务 | Bi-HCBA 六任务 | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 12.2790 | **11.9767** | -2.46% | 64.28% | **64.47%** | +0.19 pp |
| Qwen3-8B | 11.5097 | **11.1968** | -2.72% | **67.49%** | 67.03% | -0.47 pp |
| Meta-Llama-3-8B | 8.1407 | **8.1076** | -0.41% | **68.7274%** | 68.6625% | -0.06 pp |

三个模型的 selection NLL 与 WikiText-2 test PPL 均同向改善，支持 Bi-HCBA 对声明语言建模风险的跨模型泛化。任务结果则不同：4B 略升，8B 回退，Llama 接近持平但数值略降。Qwen3-8B 的前向方向在 C4 PPL 上优于反向方向，六任务仍低于锚点；Llama 的 WikiText-2 与 C4 都偏好反向方向，宏平均仍下降 0.06 个百分点。由此可见，跨域 PPL 投票仍不能代替任务匹配的验证风险。

### 5.9 成本与部署审计

| 项目 | OmniQuant | QDQ-Trust | QDQ-Trust + Bi-HCBA |
|---|---:|---:|---:|
| 全精度可训练参数 | 0 | 0 | 0 |
| 额外推理参数 | 0 | 0 | 0 |
| 唯一量化校准 token | 262,144 | 8,192 | 8,192 |
| 名义 per-block token-iterations | 5,242,880 | 245,760 | 245,760 |
| 唯一选择 token | 0 | 0 | 65,504 |
| 双向选择 token-visits | 0 | 0 | 131,008 |
| 公开基线量化耗时 | 2.729 GPU-hours | 未统一 | 未统一 |
| 4B 双向选择耗时 | 0 | 0 | 975.71 秒 |
| 部署形式 | fake-dequantized checkpoint | packed W3 | packed W3 |

OmniQuant 的完整量化与保存耗时为 9,825.61 秒，PPL 与六任务合计耗时 534.40 秒。该运行只使用一张 A100 80GB。兼容和磁盘失败产生的额外开销不计入算法成本，但已在实验报告中逐次保留。由于本轮没有统一记录峰值显存，本文不补写估计值。

QDQ-Trust 的精确审计覆盖 252 个量化张量和 3,633,315,840 个量化码。Qwen3-4B 候选相对锚点的代码翻转率为 1.1618%，全局 QDQ 位移比为 0.11818。锚点与最终模型均包含 902 个 checkpoint 张量和 760,822,016 个元素，张量键、形状与 dtype 一致。

### 5.10 位宽边界

在 W4A16 中，候选 test PPL 从 10.5478 改善到 10.3375，但六任务宏平均从 68.61% 降到 68.44%，验证安全门拒绝该候选。不同 QDQ 半径还产生字节级相同的 checkpoint，说明在更密的量化网格中，部分投影接近恒等映射。

W2A16 全预算实验使用 512 条长度为 2048 的序列和 1,000 iterations。AutoRound/MSE 的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79。固定行为目标与固定相对半径不能直接迁移到更粗的 W2 离散流形。

W3 的量化边界足够活跃，部署信赖域能够排除破坏性更新；与此同时，锚点附近仍保留可利用的局部邻域。现有证据只支持这一位宽范围。

---

## 6 分析与讨论

### 6.1 为什么公开 OmniQuant 比较重要

AutoRound/MSE 与同 token GPTQ 控制了校准 token 和对称 W3 格式，但审稿人仍可能质疑这些基线没有充分优化。公开 OmniQuant 复现使用更多、且与 WikiText-2 test 同域的校准文本，训练预算也更高。QDQ-Trust 仍在 PPL 与宏平均上同时超过它，说明收益不能由较少预算的对照方法解释。

这项结果的强度也有明确上限。LightCompress 的 Qwen3 适配不是原始 OmniQuant 仓库，且输出为 fake-dequantized checkpoint。它证明的是 Qwen3-4B W3A16/G128 上相对一个公开强 PTQ 实现的质量优势，不证明推理速度、存储占用或跨模型公开 SOTA。

### 6.2 组件分工与方法主线

消费者接口决定监督位置；Band-RKL 与 Huber 损失定义行为目标；梯度投影处理行为目标与锚定目标的局部冲突；QDQ-Trust 约束真实部署位移；Bi-HCBA 则在完整网络中处理候选块的组合风险。这样的分工比把所有组件并列成独立创新点更符合实验因果关系。

前四项能够生成更有信息的候选，但在没有 QDQ 时可能严重退化。QDQ-Trust 是三个模型上同时改善 PPL 和任务宏平均的稳定核心，并在 Qwen3-4B 上超过公开 OmniQuant。Bi-HCBA 的跨模型稳定性仅限于它直接优化的语言建模风险。

### 6.3 为什么 Bi-HCBA 不是能力安全门

WikiText-2 selection NLL 与 test PPL 共享语言建模目标，三模型同向改善具有明确的目标一致性。零样本多项选择与 LAMBADA accuracy 依赖不同的决策边界。Qwen3-8B 和 Llama 的结果说明，更低的平均 token NLL 可以与少数任务关键样本的预测翻转同时发生。

我们还检查了 C4 PPL 与全精度教师一致性。C4 的方向偏好不能保证六任务非退化；严格 top-1 agreement、fragile agreement、confident flip 和 margin violation 等规则又会同时拒绝 Qwen3-4B 的正候选与 Qwen3-8B 的负候选。继续根据这三个模型事后调整混合系数，会把评测模型变成隐含训练集。因此，本文保留任务回退，并把能力匹配的风险设计留作独立问题。

### 6.4 双向认证的价值与限制

Bi-HCBA 只检查两个拓扑端点，不搜索全部 $L!$ 个顺序，也不保证找到全局最优块子集。它提供的是两个确定、可复现且不依赖测试反馈的条件上下文。Qwen3-4B 的符号翻转证明，反向上下文可以暴露独立评分无法发现的交互；Qwen3-8B 与 Llama 的不同接受集合则说明，该方法不是固定层号剪枝。

计算开销随块数和方向数线性增长。若部署目标明确是语言建模 PPL，三个模型的结果支持使用 Bi-HCBA。若部署目标是通用任务能力，当前更稳妥的选择是 QDQ-Trust 锚点，或在测试前构造与目标任务匹配的独立验证风险。

### 6.5 与 on-policy 量化器训练的关系

On-policy prefix distillation 让量化模型在自身访问的状态上匹配全精度教师，可能缓解长序列生成中的暴露偏差，但它同时引入 rollout 分布、更新频率和策略信赖域等新变量。本文的核心现象已经能够通过离线候选和冻结 checkpoint 验证。此时加入 on-policy 训练会改变状态分布、目标与计算预算，难以辨认收益来源。因此，本文不把 on-policy 作为主体组件。

### 6.6 证据所支持的主张

本文支持三层结论。第一，在 Qwen3-4B 的 W3A16/G128 设置下，QDQ-Trust 以 32 倍更少的唯一校准 token 超过公开 Qwen3 兼容 OmniQuant 的 PPL 与六任务宏平均。第二，在整数 W3A16、8,192 个校准 token 且全精度权重冻结的设置下，post-QDQ 信赖域使接口感知量化器优化在三个模型上超过各自的 MSE/AutoRound 锚点。第三，Bi-HCBA 在三个模型上进一步降低 WikiText-2 test PPL，但不保证六任务宏平均提高。

本文不声称超过所有数值格式、大预算 QAT 或全部公开方法，也不把 SODA 等全参数蒸馏方法与 W3 PTQ 直接比较。

---

## 7 局限性

1. 公开 OmniQuant 只在 Qwen3-4B 上完成复现，Qwen3-8B 与 Meta-Llama-3-8B 仍只有各自的 MSE/AutoRound 对照。
2. LightCompress 的 Qwen3 兼容实现需要接口补丁，并保存 fake-dequantized checkpoint。当前结果比较模型质量，不比较 packed 大小、吞吐或真实推理显存。
3. Qwen3-4B 是 Bi-HCBA 唯一同时改善 PPL、六任务宏平均和 GSM8K flexible 的模型；第二阶段的跨模型任务结果是混合的。
4. 双向遍历只覆盖两个固定顺序，不能保证全局最优组合。
5. selection NLL 的单调性只在选择集成立，不构成测试泛化或任务准确率保证。
6. Meta-Llama-3-8B 的 MSE/PTQ 锚点偏弱，其第一阶段大幅收益主要用于机制验证。
7. 当前配方在 W4 上结果混合，在 W2 全预算下失败，不能宣称位宽无关。
8. 现有成本记录没有统一覆盖所有方法的完整 GPU-hours 与峰值显存。
9. 本文不进行量化种子消融。若需要统计区间，可在固定 checkpoint 的逐样本预测上使用 paired bootstrap，而不把随机种子变化当作方法贡献。

---

## 8 结论

本文研究了可学习低比特 PTQ 中两个相互关联但不能混为一谈的问题：连续代理更新可能在离散部署空间造成过大的真实位移，局部候选块的价值也会随完整模型的接受集合而变化。QDQ-Trust 通过锚点误差归一化的 post-QDQ 信赖域约束第一类风险；Bi-HCBA 以前向和反向的完整模型反事实替换处理第二类风险，并在测试前依据声明的 held-out 指标冻结组合。

在 Qwen3-4B 上，QDQ-Trust 使用 8,192 个校准 token，取得 12.2790 PPL 与 64.28% 六任务宏平均；公开 Qwen3 兼容 OmniQuant 使用非对称 W3 和 262,144 个校准 token，对应结果为 12.3398 与 63.49%。QDQ-Trust 在 Qwen3-8B 和 Meta-Llama-3-8B 上也同时改善各自锚点的 PPL 与任务宏平均。Bi-HCBA 在 Qwen3-4B 上进一步取得 11.9767 PPL、64.47% 宏平均和 74.07% GSM8K flexible exact match，但在另外两个模型上没有提高六任务宏平均。

这些结果支持一个可检验命题：可学习量化器应在真实部署空间中受约束，局部行为候选则应在预先声明的完整模型风险下重新认证。公开强基线验证支持第一个命题，跨模型负结果限定了第二个命题的能力范围。部署风险与任务能力并非同一目标，论文与部署决策都应分别报告二者。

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
