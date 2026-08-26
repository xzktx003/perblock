# QDQ-Trust：低比特大语言模型的部署空间信赖域与目标条件化块认证

## 摘要

可学习后训练量化通常在连续松弛的舍入、截断和尺度参数上优化，部署时却必须导出离散整数码。连续代理损失的下降不等于部署模型变好：很小的参数更新可能同时跨越许多量化边界，局部改善也可能在完整网络中被后续块放大或抵消。本文从这两个失效模式出发，提出 QDQ-Trust，一种冻结全精度权重的低比特量化方法。QDQ-Trust 以可靠量化模型为锚点，直接约束候选与锚点在 quantize-dequantize 后的权重位移，并用锚点自身的量化误差归一化各块的搜索半径。为处理候选块之间的非加性交互，本文进一步提出双向 held-out 反事实块认证 Bi-HCBA。该方法沿浅层到深层和深层到浅层两种顺序，将单个候选块放回当前完整模型，只接受降低预先声明验证风险的替换，并在测试前冻结风险更低的方向。最终模型仍是标准 packed checkpoint，不增加推理参数或运行分支。

在 integer W3A16、group size 128 和 8,192 个量化校准 token 下，QDQ-Trust 在 Qwen3-4B、Qwen3-8B 与 Meta-Llama-3-8B 上均显著优于仓库的 MSE/AutoRound 锚点。Qwen3-4B 上，Bi-HCBA 将 WikiText-2 test PPL 从 12.2790 降至 11.9767，六项零样本任务宏平均从 64.28% 提高到 64.47%，GSM8K flexible exact match 从 71.80% 提高到 74.07%。跨模型实验给出更克制的结论：Bi-HCBA 在三个模型上均降低 test PPL，但 Qwen3-8B 和 Meta-Llama-3-8B 的六任务宏平均分别下降 0.47 和 0.06 个百分点。因此，Bi-HCBA 是目标条件化的语言建模风险优化器，不是无条件的能力安全门。W4 的混合结果和 W2 的全预算失败进一步把当前方法的适用范围限定在 W3 小预算 quantizer-only PTQ。

关键词：大语言模型量化；后训练量化；可学习舍入；部署空间；信赖域；块级反事实选择

---

## 1 引言

大语言模型推理的主要开销之一是反复读取权重。权重量化将 BF16 或 FP16 权重映射到低比特表示，可以减少模型存储和内存带宽需求。量化感知训练能够通过大量数据修复低比特损伤，但它需要更新全模型或大范围参数。后训练量化只使用少量无标签文本，更适合已有模型的快速部署。GPTQ [1]、AWQ [2]、OmniQuant [3] 和 AutoRound [4] 分别从近似二阶补偿、激活感知缩放、等价变换和可学习舍入改进了这一过程。

低比特可学习 PTQ 有一个常被局部重构目标掩盖的问题。训练发生在连续代理空间，部署发生在离散量化空间。设冻结权重为 $W$，量化器参数为 $\phi$，实际部署权重为

$$
\widehat W(\phi)=Q_{\phi}(W).
$$

$Q_{\phi}$ 同时包含 clipping、尺度计算、整数码映射、舍入和反量化。它在量化边界处不连续。因此，$\phi$ 的欧氏距离很小，或者局部重构误差下降，并不能保证 $\widehat W(\phi)$ 只发生小幅变化。仅约束 rounding logit、scale 或代码翻转率也不完整，因为三者共同决定最终权重。

完整网络还引入第二个困难。块级 PTQ 通常逐块优化，然后把所有局部最优块一次性合并。该做法隐含地假设局部收益能够相加。我们的实验不支持这一假设。Qwen3-4B 上，一个消费者接口引导的完整候选将 validation PPL 从锚点的 12.84 恶化到 13.08，但其中部分块单独放回完整模型时可以降低端到端 NLL。更进一步，块 13、18 和 26 相对原始锚点有利，在浅层到深层的当前组合中也有利，却在已经接受若干后层块的反向组合中变为有害。候选块的价值取决于已接受集合，而非候选块自身的局部分数。

本文分别处理部署几何和组合交互。QDQ-Trust 以可靠量化模型为锚点，在真实 post-QDQ 权重上定义信赖域。候选优化可以使用隐藏响应、词表分布或其他行为目标，但候选不能离开锚点的局部部署邻域。Bi-HCBA 随后在 held-out 文本上进行完整模型反事实替换，分别检查两个确定性拓扑方向，再依据同一个预先声明风险选择最终 checkpoint。

本文不把第二阶段描述为通用能力保证。新增的跨规模和跨架构实验表明，Bi-HCBA 在 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 上都降低 WikiText-2 test PPL，说明其选择目标能够跨模型泛化到同类语言建模风险；但六任务宏平均只在 Qwen3-4B 上提高。WikiText-2、C4 甚至 token 级 teacher alignment 都无法在现有结果中可靠预测任务平均是否非退化。这个负结论决定了本文对方法的最终定位。

本文的贡献如下。

1. 提出锚点误差归一化的 post-QDQ 信赖域。该约束直接作用于最终部署权重，统一度量舍入、截断和尺度共同造成的离散位移。
2. 提出 Bi-HCBA。它以前向和反向两种固定顺序测量候选块相对当前完整模型的条件价值，并在测试前按声明的 held-out 风险冻结最终组合。
3. 通过移除 QDQ、独立块合并、双向顺序、条件改善符号翻转和 packed-code 审计，给出方法机制证据，而不仅报告最终指标。
4. 在 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 上报告完整 W3 结果，同时公开 W4 混合、W2 失败以及第二阶段的任务目标错位。本文只主张同协议、小预算、quantizer-only W3 PTQ 下的有效性。

---

## 2 相关工作

### 2.1 重构型后训练量化

GPTQ 使用近似二阶信息补偿顺序量化误差 [1]。AWQ 根据激活统计保护显著权重 [2]。OmniQuant 联合学习 clipping 与等价变换 [3]。AutoRound 使用符号梯度优化舍入和截断 [4]。这些方法建立了低成本 PTQ 的主要范式：用少量校准数据优化权重、激活或块输出的局部近似。QDQ-Trust 不改变基础整数表示，而是约束可学习量化器相对可靠锚点的真实部署位移。

### 2.2 旋转与小参数量化优化

QuaRot 使用计算不变旋转抑制激活离群值 [5]，SpinQuant 进一步学习旋转矩阵 [6]。FOCUS 只优化 FP4 scale 与 relaxation coefficient，BATQuant 学习适配 MXFP4 block 的变换与 clipping，CAT-Q 调整三值量化中的调制和阈值 [7-9]。这些工作说明，即使冻结全精度权重，小型量化参数空间仍可修复明显的部署损伤。本文关注的不是某一种 FP4 或三值格式，而是任意可读取 post-QDQ 权重的量化器。

### 2.3 量化感知训练与蒸馏

ReQAT 针对低熵推理 token 的尾质量膨胀进行 FP4 QAT [10]。QUASAR 结合显著性搜索与全权重量化训练 [11]。这类方法使用数千万到数亿 token，并更新更大的参数空间，适合追求低位宽下的绝对能力上限。本文使用不足 0.1M 唯一文本 token，只更新量化器参数，目标是改善资源受限的 PTQ，而非把不同数值格式和训练预算放入同一个名义排行榜。

On-policy 蒸馏在学生自身访问的前缀上查询教师，可以减少 teacher-forced 训练中的状态分布偏移。它与本文研究的问题不同。QDQ-Trust 约束离散部署位移，Bi-HCBA 处理离线候选组合。仓库已有结果已能通过冻结 checkpoint 和反事实替换验证，因此本文没有引入 rollout 训练。On-policy quantizer adaptation 是后续方向，不是当前结果的解释条件。

### 2.4 块级选择与模型组合

块级重构降低了大模型 PTQ 的计算成本，但组合阶段往往默认各块独立。层替换、模型融合和专家路由也常使用独立层评分。Bi-HCBA 的差异在于，每个候选块都在当前完整量化模型中评估，接受集合会随前序决策更新。它不保留路由器、双模型或额外 adapter，选择结束后只导出一个普通 checkpoint。

---

## 3 问题定义与经验动机

### 3.1 量化设置

考虑含 $L$ 个 Transformer 块的全精度模型 $M^{\mathrm{fp}}$。第 $l$ 个待量化权重为 $W_l$。锚点量化器导出

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),
$$

候选量化器导出

$$
\widehat W_l=Q_{\phi_l}(W_l).
$$

可训练变量 $\phi_l$ 只包含 rounding、clipping 与 scale 等量化参数。全精度 $W_l$ 始终冻结。最终 checkpoint 使用 integer W3、group size 128 的标准 packed 表示。

### 3.2 失效模式一：行为目标缺少部署半径

普通权重 MSE 不能完整描述语言建模行为。仓库因此对中间块使用稳健隐藏响应，对末端块使用词表分布监督，并通过梯度冲突投影抑制辅助目标对锚定目标的破坏。该目标本身并不安全。

在 Qwen3-4B W3A16 上，保持模型、数据和训练预算不变，使用行为路由目标但移除 QDQ 约束后，test PPL 为 18.5867，六任务宏平均为 60.64%，均差于 AutoRound/MSE 的 15.8988 和 61.15%。恢复 post-QDQ 约束后，两项指标达到 12.2790 和 64.28%。行为目标提供方向，部署信赖域决定这个方向能否安全落到离散 checkpoint。

### 3.3 失效模式二：局部块收益不可相加

消费者引导候选在局部接口上提供了更贴近最终输出的训练信号，但整体合并后可能变差。设锚点模型为 $M^A$，候选块集合为 $\{B_l^C\}_{l=1}^L$。若在当前模型 $M$ 中替换第 $l$ 块得到 $M\oplus B_l^C$，则该块的条件改善为

$$
\Delta_l(M)=\mathcal R_{\mathrm{sel}}(M)-
\mathcal R_{\mathrm{sel}}(M\oplus B_l^C).
$$

当 $\Delta_l(M)>0$ 时，该块只在当前上下文中有利。不同接受集合会改变 $M$，也会改变后续 $\Delta_l$。因此，独立评分后合并和条件顺序选择在一般情况下不是同一个问题。

Qwen3-4B 的自然层序恰好与独立合并导出相同 checkpoint，说明前向上下文没有改变决策。反向遍历却让三个块的 $\Delta_l$ 从正变负。这一结果促使我们检查两个确定性拓扑端点，而不是继续宣称固定自然层序具有普遍优势。

---

## 4 方法

### 4.1 方法总览

完整流程包含三个对象：可靠锚点、受约束候选和认证后的最终模型。

1. 训练或复用一个稳定的量化锚点 $M^A$。
2. 在相同量化拓扑上，以接口感知目标训练候选 $M^C$，同时施加 QDQ-Trust 投影。
3. 分别以前向和反向顺序执行完整模型反事实块认证。
4. 在测试前，依据预先声明的 held-out 风险选择方向并冻结 checkpoint。
5. 导出单一 packed 模型，运行 PPL 与下游任务评测。

第一阶段决定候选可以离开锚点多远，第二阶段决定哪些候选块值得进入最终模型。

### 4.2 接口感知的候选目标

对于中间块，候选以锚点或全精度模型的隐藏响应为参照。为降低少量异常 token 的影响，使用 Huber 损失

$$
\mathcal L_{\mathrm{hid}}^{(l)}=
\frac{1}{N}\sum_{i=1}^{N}
\operatorname{Huber}\left(h_{l,i}^{q}-h_{l,i}^{t}\right).
$$

对于靠近输出的块，隐藏 MSE 未必保留词表决策。本文使用 top-$k$ 集合 $\mathcal K_i$ 上的带状分布蒸馏

$$
\mathcal L_{\mathrm{vocab}}^{(l)}=
\frac{1}{N}\sum_{i=1}^{N}
D_{\mathrm{band}}\left(
p_i^{t}|_{\mathcal K_i},
p_i^{q}|_{\mathcal K_i}
\right).
$$

该目标保留教师的高概率候选及其相对边界，不要求匹配整个词表的低概率尾部。若行为梯度 $g_b$ 与锚定梯度 $g_a$ 冲突，即 $g_b^\top g_a<0$，则投影为

$$
g_b^{\perp}=g_b-
\frac{g_b^\top g_a}{\|g_a\|_2^2+\epsilon}g_a.
$$

这一目标来自仓库已验证的消费者接口、Band-RKL、稳健重构和冲突投影。V7 不把它们拆成彼此独立的新方法，而是把它们作为受 QDQ-Trust 保护的候选生成器。

### 4.3 post-QDQ 信赖域

定义锚点量化误差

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

并要求

$$
r_l(\phi_l)\le\delta_l.
$$

分母使不同块的半径与锚点自身的量化损伤处于同一相对尺度。候选优化每隔固定步数执行真实 QDQ，若某个投影强度满足预算，则保留与原更新最接近的可行点；若有限搜索没有可行解，则回退锚点参数。约束作用于 $\widehat W_l$，所以 rounding、clipping 与 scale 的联合作用都被纳入。

由三角不等式可得

$$
\|W_l-\widehat W_l\|_F
\le
(1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

该式只说明候选不会在权重空间任意远离可靠锚点。它不保证 NLL 或任务准确率改善。

### 4.4 双向 held-out 反事实块认证

给定方向 $\pi$，初始化 $M_{\pi}^{(0)}=M^A$。按照 $\pi$ 遍历块索引。第 $t$ 步对块 $l=\pi_t$ 构造

$$
\widetilde M_{\pi}^{(t)}=
M_{\pi}^{(t-1)}\oplus B_l^C.
$$

若

$$
\mathcal R_{\mathrm{sel}}(
\widetilde M_{\pi}^{(t)})
<
\mathcal R_{\mathrm{sel}}(
M_{\pi}^{(t-1)})-\tau,
$$

则接受该块，否则保留当前模型。本文使用

$$
\pi_{\rightarrow}=(1,2,\ldots,L),
\qquad
\pi_{\leftarrow}=(L,L-1,\ldots,1).
$$

最终方向为

$$
\pi^*=\arg\min_{pi\in
\{\pi_{\rightarrow},\pi_{\leftarrow}\}}
\mathcal R_{\mathrm{sel}}(M_{\pi}^{(L)}).
$$

本文的主选择风险是 WikiText-2 validation NLL。它适合选择语言建模 PPL，但不包含任务准确率保证。若目标部署指标是特定任务，$\mathcal R_{\mathrm{sel}}$ 必须在测试前替换为任务匹配的独立验证风险，不能在看到结果后追加权重。

### 4.5 算法

输入为全精度模型、锚点 checkpoint、校准集、选择集、QDQ 预算和接受阈值。

1. 冻结全精度权重，只开放量化器参数。
2. 使用接口感知目标更新候选量化器。
3. 周期性执行真实 QDQ，计算各块归一化位移并投影到锚点邻域。
4. 保存完整候选块，不直接整体替换锚点。
5. 在同一选择集上分别执行前向和反向条件认证。
6. 依据最终 selection NLL 冻结方向和接受集合。
7. 导出单一 packed checkpoint，检查张量键、形状、dtype 和量化码。
8. 冻结后才运行 test PPL、六任务与生成评测。

对于每个方向，接受规则保证 selection 风险单调不增，因此

$$
\mathcal R_{\mathrm{sel}}(M_{\pi^*}^{(L)})
\le
\min_{pi\in\{\rightarrow,\leftarrow\}}
\mathcal R_{\mathrm{sel}}(M_{\pi}^{(L)})
\le
\mathcal R_{\mathrm{sel}}(M^A).
$$

这是选择集上的确定性性质，不是测试集泛化定理。

---

## 5 实验

### 5.1 设置

主模型为 Qwen3-4B-Instruct-2507，跨模型使用 Qwen3-8B 和 Meta-Llama-3-8B。主要量化格式为 integer W3A16，group size 128。量化训练使用 Pile-10k 的 16×512 序列，共 8,192 个校准 token，每块 30 iterations。Bi-HCBA 使用 WikiText-2 raw validation 的 32×2048 序列，共 65,504 个唯一选择 token。全精度权重始终冻结。

PPL 在 WikiText-2 raw test 上评测，sequence length 为 2048。准确率使用 lm-eval-harness，任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 和 WinoGrande。Qwen3-4B 另评测完整 1,319 题 GSM8K CoT。所有方向和块集合先在选择集上冻结，再打开 test 与下游任务。

直接基线包括仓库的 AutoRound/MSE 配方，以及使用相同 8,192 个校准 token 的 GPTQModel 7.0。公开方法若数值格式、训练 token 或权重更新范围不同，只在相关工作中讨论，不把论文中的数字直接拼入同协议表。

### 5.2 Qwen3-4B W3 主结果

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ | 唯一训练或校准 token |
|---|---:|---:|---:|
| BF16 | 10.0557 | 未测 | 0 |
| AutoRound/MSE | 15.8988 | 61.15% | 8,192 |
| 同 token GPTQModel 7.0 | 12.9724 | 60.92% | 8,192 |
| QDQ-Trust | 12.2790 | 64.28% | 8,192 |
| 前向 HCBA | 11.9894 | 64.34% | 73,696 |
| QDQ-Trust + Bi-HCBA | **11.9767** | **64.47%** | 73,696 |

最终方法相对 AutoRound/MSE 将 PPL 降低 24.67%，六任务宏平均提高 3.32 个百分点；相对同 token GPTQ，PPL 降低 7.68%。以 BF16 与 AutoRound/MSE 的 PPL 差距为量化退化，QDQ-Trust 恢复 61.95%，Bi-HCBA 恢复 67.12%。该恢复比例只针对 PPL。

### 5.3 六项零样本任务

| 任务 | AutoRound/MSE | QDQ-Trust | Bi-HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 49.49% | **52.22%** | 52.05% |
| ARC-Easy | 74.16% | 75.00% | **75.34%** |
| HellaSwag | 60.45% | **63.94%** | 63.77% |
| LAMBADA | 47.66% | 54.90% | **56.08%** |
| PIQA | 72.14% | 73.23% | **73.67%** |
| WinoGrande | 62.98% | **66.38%** | 65.90% |
| 宏平均 | 61.15% | 64.28% | **64.47%** |

Bi-HCBA 相对 AutoRound/MSE 六项均更高。相对 QDQ-Trust，三项提高、三项下降，宏平均提高 0.19 个百分点。因此第二阶段在 4B 上降低 PPL并保持平均任务能力，不能解释为每项任务单调改善。

### 5.4 QDQ 机制干预

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% |
| 接口路由目标，无 QDQ | 18.5867 | 60.64% |
| 接口路由目标 + QDQ-Trust | **12.2790** | **64.28%** |

移除 QDQ 后，接口感知目标同时损害 PPL 与宏平均。恢复 QDQ-Trust 后，PPL 相对无约束版本降低 33.94%，宏平均提高 3.64 个百分点。这个干预支持以下因果解释：接口目标的梯度方向可以有用，但只有 post-QDQ 部署半径阻止它越过破坏性离散边界。

### 5.5 条件性与顺序消融

| 选择方式 | Selection NLL ↓ | 接受块数 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|---:|---:|
| 前向条件 HCBA | 2.410306 | 13 | 11.9894 | 64.34% |
| 独立评分后合并 | 2.410306 | 13 | 11.9894 | 64.34% |
| 反向条件 HCBA | **2.410064** | 10 | **11.9767** | **64.47%** |

前向条件选择与独立评分接受相同 13 个块，导出的 safetensors SHA-256 完全相同。这个负结果否定了自然层序条件性是收益来源的早期解释。反向遍历剔除块 13、18 和 26，并在 test 打开前由更低 selection NLL 胜出。

三个块的条件改善出现符号翻转：

| 块 | 相对原始锚点的独立 $\Delta$ | 前向上下文 $\Delta$ | 反向上下文 $\Delta$ |
|---:|---:|---:|---:|
| 13 | +0.000093 | +0.000470 | -0.000076 |
| 18 | +0.001286 | +0.000800 | -0.000317 |
| 26 | +0.000035 | +0.000427 | -0.000148 |

它们在原始锚点和前向组合中有利，在已经接受后层候选的反向组合中有害。这一符号翻转是块交互的直接证据。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust | 71.80% | **68.92%** |
| 前向 HCBA | 72.55% | 68.61% |
| Bi-HCBA | **74.07%** | 68.46% |

Bi-HCBA 相对 AutoRound/MSE 的 flexible 与 strict 指标分别提高 15.47 和 6.22 个百分点。相对 QDQ-Trust，flexible 提高 2.27 个百分点，strict 下降 0.46 个百分点。两个抽取口径不一致，本文只把 flexible 结果作为生成能力的补充证据。

### 5.7 QDQ-Trust 跨模型结果

| 模型 | 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-4B | AutoRound/MSE | 15.90 | 61.15% |
| Qwen3-4B | QDQ-Trust | **12.28** | **64.28%** |
| Qwen3-8B | AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | QDQ-Trust | **11.51** | **67.49%** |
| Meta-Llama-3-8B | MSE/PTQ 锚点 | 18.69 | 54.56% |
| Meta-Llama-3-8B | QDQ-Trust | **8.14** | **68.73%** |

QDQ-Trust 在三个模型上同时改善 PPL 和六任务宏平均。Qwen3-8B 的 PPL 降低 20.59%，宏平均提高 2.22 个百分点。Llama 的完整 $2\times2$ 因子实验显示，初始化/包装扩展与接口目标加 QDQ 存在强交互：任一单独使用都不稳定，组合后才得到 8.14 PPL。Llama 的 MSE 锚点较弱，因此该结果主要证明跨架构机制，不作为公开 SOTA 比较。

### 5.8 Bi-HCBA 跨模型结果

| 模型 | QDQ 锚点 PPL | Bi-HCBA PPL | 相对变化 | 锚点六任务 | Bi-HCBA 六任务 | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 12.2790 | **11.9767** | -2.46% | 64.28% | **64.47%** | +0.19 pp |
| Qwen3-8B | 11.5097 | **11.1968** | -2.72% | **67.49%** | 67.03% | -0.47 pp |
| Meta-Llama-3-8B | 8.1407 | **8.1076** | -0.41% | **68.7274%** | 68.6625% | -0.06 pp |

三个模型的 selection NLL 与 WikiText-2 test PPL 均同向改善，支持 Bi-HCBA 对声明风险的跨模型泛化。六任务结果不同：4B 略升，8B 回退，Llama 近似持平但数值略降。Qwen3-8B 的前向方向虽然在 C4 PPL 上优于反向方向，六任务仍低于锚点；Llama 的 WikiText-2 与 C4 都偏好反向方向，宏平均仍下降 0.06 个百分点。跨域 PPL 投票不能替代任务匹配的验证风险。

### 5.9 成本与部署审计

| 项目 | QDQ-Trust | QDQ-Trust + Bi-HCBA |
|---|---:|---:|
| 全精度可训练参数 | 0 | 0 |
| 额外推理参数 | 0 | 0 |
| 量化训练 token | 8,192 | 8,192 |
| 唯一选择 token | 0 | 65,504 |
| 双向 token-visits | 0 | 131,008 |
| 4B 双向选择耗时 | 0 | 975.71 秒 |
| 8B 双向选择耗时 | 0 | 1,371.03 秒 |
| Llama 双向选择耗时 | 0 | 1,162.39 秒 |
| 部署形式 | 标准 packed checkpoint | 标准 packed checkpoint |

QDQ-Trust 的精确审计覆盖 252 个量化张量和 3,633,315,840 个量化码。Qwen3-4B 候选相对锚点的代码翻转率为 1.1618%，全局 QDQ 位移比为 0.11818。锚点与最终模型均包含 902 个 checkpoint 张量和 760,822,016 个元素，张量键、形状与 dtype 一致。

所有实验在单张 A100 80GB 上顺序运行。现有正式记录覆盖候选训练和选择时间，未在一次统一流程中记录基础锚点训练的完整 GPU-hours，因此不补写估计值。

### 5.10 位宽边界

W4A16 中，候选 test PPL 从 10.5478 改善到 10.3375，但六任务宏平均从 68.61% 降到 68.44%，验证安全门拒绝候选。不同 QDQ 半径还产生字节级相同 checkpoint，说明较密量化网格使部分投影接近恒等映射。

W2A16 全预算实验使用 512×2048 序列和 1000 iterations。AutoRound/MSE 的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79。固定目标和固定相对半径不能直接迁移到更粗的 W2 离散流形。

W3 的量化边界足够活跃，使部署信赖域能够排除破坏性更新；局部安全邻域又没有完全消失。现有证据只支持这一范围。

---

## 6 分析与讨论

### 6.1 仓库原有发现如何进入最终方法

最终方法没有丢弃仓库前期探索。消费者接口决定监督位置，Band-RKL 保留末端词表边界，Huber 损失降低隐藏异常值影响，梯度投影处理行为目标与锚定目标的冲突，QDQ 投影限制部署位移，HCBA 负责把局部候选放回完整网络验证。V7 对这些组件重新分工：前四项生成有用提议，QDQ-Trust提供几何安全，Bi-HCBA处理组合风险。实验表明，真正具有跨模型稳定性的核心是 QDQ-Trust；Bi-HCBA 的稳定能力限于它直接优化的语言建模风险。

### 6.2 为什么不把 Bi-HCBA 写成能力安全门

WikiText-2 selection NLL 与 test PPL共享语言建模目标，三模型同向并不意外。零样本多项选择和 LAMBADA accuracy 依赖不同决策边界。Qwen3-8B 和 Llama 的结果说明，更低的平均 token NLL 可以与少量任务关键样本的翻转同时发生。

我们还检查了 C4 PPL 和 FP teacher alignment。C4 方向一致性无法保证六任务非退化；严格 top-1 agreement、fragile agreement、confident flip 和 margin violation 安全门会同时拒绝 Qwen3-4B 的正候选与 Qwen3-8B 的负候选。继续事后调一个混合系数只会把当前三个模型变成隐含训练集。本文因此保留负结果，并要求未来在新模型上预先登记能力代理。

### 6.3 双向认证的作用与限制

Bi-HCBA 只检查两个拓扑端点，不搜索所有 $L!$ 个顺序，也不保证最优块子集。它的价值是提供两个确定、可复现、无需测试反馈的条件上下文。Qwen3-4B 的符号翻转证明方向能够暴露独立评分看不到的交互；Qwen3-8B 与 Llama 的不同接受集合又说明它不是固定层号剪枝。

其代价随块数和方向数线性增长。对于明确以语言建模 PPL 为目标的部署，三模型结果支持使用 Bi-HCBA。对于通用任务能力优先的部署，现阶段更稳妥的选择是 QDQ-Trust 锚点，或者使用与目标任务匹配、且在测试前固定的独立验证集。

### 6.4 与 on-policy 量化器训练的关系

On-policy prefix distillation 可以让量化模型在自身访问状态上匹配全精度教师。它可能改善长序列暴露偏差，但需要训练时 rollout 和新的信赖域设计。本文方法已经从离线候选和固定文本中得到清晰的部署几何证据，加入 on-policy 会同时改变状态分布、目标和优化预算，反而难以判断收益来源。因此 V7 不把 on-policy 作为主体组件。

### 6.5 可支持的结论

本文支持两层主张。

第一层是跨模型主结论：在 integer W3A16、group size 128、8,192 个校准 token、冻结全精度权重的设置下，post-QDQ 信赖域使接口感知量化器优化在三个模型上超过仓库 MSE/AutoRound 锚点。

第二层是目标条件化结论：Bi-HCBA 在三个模型上进一步降低 WikiText-2 test PPL，但不保证六任务宏平均提高。Qwen3-4B 是 PPL、平均准确率和 GSM8K flexible 同向的完整正例；Qwen3-8B 与 Llama 是任务目标错位的边界证据。

本文不声称超过所有数值格式、大预算 QAT 或所有公开方法，也不把 SODA 等全参数蒸馏方法与 W3 PTQ 直接比较。

---

## 7 局限性

1. 公开同协议基线仍以 AutoRound/MSE 与 GPTQModel 为主。OmniQuant、QuaRot、SpinQuant 及近期 FP4/QAT 方法尚未在完全相同的 W3A16、group size 128 和 token 预算下复现。
2. Qwen3-4B 是 Bi-HCBA 唯一同时改善 PPL、六任务宏平均和 GSM8K flexible 的模型。跨模型任务能力结论是混合的。
3. 双向遍历只覆盖两个确定顺序，不能保证找到全局最优组合。
4. selection NLL 的单调性只在选择集成立，不构成测试泛化或任务准确率保证。
5. Meta-Llama-3-8B 的 MSE 锚点较弱，其大幅第一阶段收益主要用于机制验证。
6. 当前配方在 W4 上结果混合，在 W2 全预算下失败，不能宣称位宽无关。
7. 现有成本记录未统一覆盖所有阶段的 GPU-hours 和峰值显存。
8. 本文没有重复量化种子。结果文件保留完整固定预测；若后续需要不确定性，可对固定样本做 paired bootstrap，而不把种子变化当作方法创新。

---

## 8 结论

本文研究可学习低比特 PTQ 中两个彼此独立的问题：连续代理更新可能在离散部署空间产生过大的真实位移，局部候选块在完整网络中的价值也取决于已接受集合。QDQ-Trust 通过锚点误差归一化的 post-QDQ 信赖域控制第一类风险。Bi-HCBA 以前向和反向完整模型反事实替换处理第二类风险，并在测试前依据声明的 held-out 指标冻结组合。

QDQ-Trust 在 Qwen3-4B、Qwen3-8B 和 Meta-Llama-3-8B 的 W3A16 实验中同时改善 PPL 与六任务宏平均。Qwen3-4B 上，Bi-HCBA 进一步取得 11.9767 PPL、64.47% 六任务宏平均和 74.07% GSM8K flexible exact match。跨模型实验同时给出方法边界：Bi-HCBA 在三个模型上都降低 PPL，但 Qwen3-8B 与 Llama 的六任务宏平均没有提高。

这些结果把论文的核心从工程调参收拢为一个可检验命题：可学习量化器需要在真实部署空间中受约束，块级行为提议则必须在声明的完整模型风险下重新认证。部署风险与任务能力不是同一个目标。把二者分开报告，比用单一平均分掩盖这种差异更接近低比特模型实际部署时需要做出的选择。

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
