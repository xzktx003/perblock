# QDQ-Trust：低比特大语言模型的部署空间信赖域与双向反事实块认证

## 摘要

可学习后训练量化在连续松弛的舍入、截断和尺度参数上优化，但实际部署模型由离散整数码与反量化尺度共同决定。连续代理中的小更新可能跨越大量量化边界，局部损失的改善也可能在深层网络中发生非加性交互。本文提出 QDQ-Trust，一种面向低比特大语言模型的两阶段量化器优化方法。第一阶段冻结全部全精度权重，以可靠量化模型为锚点，直接约束候选相对锚点的 quantize-dequantize 权重位移，并用锚点量化误差归一化不同块的搜索半径。第二阶段提出 Bidirectional Held-out Counterfactual Block Acceptance，简称 Bi-HCBA。该方法分别按浅层到深层和深层到浅层遍历候选块，在未参与训练的序列上测量块相对当前组合的完整模型 NLL 改善，再以同一选择风险冻结较优方向。最终模型仍是标准 packed checkpoint，不包含 adapter、双模型或额外推理分支。在 Qwen3-4B-Instruct-2507 的 W3A16、group size 128 设置下，BF16、AutoRound/MSE、同 token GPTQ、QDQ-Trust 和最终方法的 WikiText-2 test PPL 分别为 10.06、15.90、12.97、12.28 和 11.98。最终模型恢复 AutoRound/MSE 相对 BF16 的 67.12% PPL 退化，将六项零样本任务宏平均从 61.15% 提升至 64.47%，并将完整 GSM8K CoT flexible exact match 从 58.61% 提升至 74.07%。消融发现，自然层序条件选择与独立块评分导出相同模型，而反向条件遍历会剔除三个后层条件下冗余的块，并由 selection NLL 在测试前选中。QDQ-Trust 的第一阶段在 Qwen3-8B 和 Meta-Llama-3-8B 上同样取得 W3 正结果，但 Bi-HCBA 当前只在 Qwen3-4B 上完成。W4 混合与 W2 全预算失败进一步限定了方法的适用范围。

**关键词：** 大语言模型量化；后训练量化；可学习舍入；部署空间；信赖域；反事实块认证；双向选择

---

## 1 引言

大语言模型推理需要反复读取数十亿参数。权重量化把 BF16 或 FP16 权重映射到低比特表示，可以降低模型存储和内存带宽压力。与更新全部权重的量化感知训练相比，后训练量化只依赖少量无标签数据，更适合已有模型的快速部署。GPTQ [1]、AWQ [2]、OmniQuant [3] 和 AutoRound [4] 分别从近似二阶补偿、激活感知缩放、等价变换和可学习舍入等角度改善 PTQ。

可学习 PTQ 同时涉及连续优化与离散部署。设冻结权重为 $W$，量化器参数为 $\phi$，实际部署权重为 $\widehat W(\phi)=Q_{\phi}(W)$。映射 $Q_{\phi}$ 包含 clipping、整数码映射、舍入和反量化，在量化边界处不连续。因此，连续参数距离很小不代表导出 checkpoint 变化很小；只约束 rounding logit、scale 或 code-flip 数量，也可能遗漏另一类部署变化。

局部块优化还面临非加性。我们观察到，一个消费者引导候选在整体替换 36 个块后使 validation PPL 从 12.84 恶化到 13.08，但部分候选块放回完整网络后能够降低端到端 NLL。进一步的顺序消融发现，自然层序条件选择与所有块相对原始锚点独立评分得到同一 13 块组合；反向条件遍历却在后层已经接受的条件下拒绝其中三个块，并获得更低 selection NLL。块价值不仅取决于局部训练损失，也取决于当前模型已经包含哪些上下游块。

这两个现象要求方法回答两个不同问题：候选在离散部署空间中可以离开可靠锚点多远，以及在网络拓扑的不同遍历方向下，哪些候选块具有正条件价值。本文据此提出 QDQ-Trust 与 Bi-HCBA。QDQ-Trust 把信赖域定义在真实 post-QDQ 权重上；Bi-HCBA 分别执行前向和反向完整模型反事实认证，并只用 held-out NLL 决定最终方向。前者控制候选生成的部署几何，后者处理候选组合的块交互和最直接的顺序不确定性。

本文贡献如下。

1. 提出锚点误差归一化的 post-QDQ 信赖域，统一度量 rounding、clipping 和 scale 共同诱导的真实部署位移，而非连续代理参数距离。
2. 提出 Bi-HCBA，以固定前向和反向两种拓扑顺序测量块的条件端到端价值，并在 test 之前由 selection NLL 冻结最终组合。方法只发生在离线阶段，最终仍是单一量化 checkpoint。
3. 提供 PPL、六项零样本任务、完整 GSM8K CoT、QDQ 机制干预、条件性与顺序消融、跨规模、跨架构、packed-code 审计以及 W2/W4 失败边界。本文只声称 integer W3A16、小预算、quantizer-only PTQ 下的同协议领先。

---

## 2 相关工作

### 2.1 重构型后训练量化

GPTQ 使用近似二阶信息补偿顺序权重量化误差 [1]；AWQ 依据激活统计保护显著权重 [2]；OmniQuant 联合学习 clipping 与等价变换 [3]；AutoRound 通过符号梯度优化舍入和截断 [4]。这些工作建立了小校准预算 PTQ 的强基线，但主要优化局部权重或块响应。本文不改变基础整数表示，而是研究可学习量化器相对可靠 packed 锚点的部署几何。

### 2.2 旋转、变换与小参数量化优化

QuaRot 使用计算不变的旋转抑制激活离群值 [5]，SpinQuant 学习旋转以减少随机旋转的性能方差 [6]。近期 FOCUS 只学习 FP4 scale relaxation，BATQuant 学习适配 MXFP4 block 的变换与 clipping，CAT-Q 优化三值量化中的调制和阈值 [7-9]。这些结果说明冻结 FP 权重后，小参数空间仍有明显修复能力。QDQ-Trust 的约束不依赖特定 FP4、三值或旋转格式，只要求能够执行真实 QDQ 并读取部署权重。

### 2.3 量化感知训练

ReQAT 针对 FP4 推理中易级联出错的低熵 token 进行 trace-aligned QAT [10]；QUASAR 在全权重 QAT 中结合显著性搜索和重构 [11]。它们使用更大的可训练空间和数千万至数亿 token，能够追求更高的绝对能力。本文只训练量化器参数，使用不足 0.1M 唯一数据 token，目标是在资源和部署约束相同的 integer W3 PTQ 赛道上超过直接基线，而不是把不同格式的公开数字拼成统一排行榜。

### 2.4 块级优化与模型组合

块级重构降低了大模型 PTQ 成本，却隐含局部收益能够沿网络累积的假设。模型融合或层拼接通常依赖参数距离、独立层评分或任务分数。Bi-HCBA 的候选来自相同量化拓扑，每个提议都被放回当前完整模型测量 NLL；前向和反向两种固定顺序进一步检验块价值是否随已接受集合变化。选择完成后不保留候选模型或路由器。

---

## 3 动机：两个失效模式

### 3.1 行为目标不能替代部署约束

普通权重 MSE 与最终语言建模行为并不完全一致。我们因此对中间块采用稳健隐藏响应重构，对末端块采用词表分布监督。但在 Qwen3-4B W3A16 上，固定模型、校准数据、训练预算与行为目标，移除 post-QDQ 约束后，test PPL 为 18.5867，六任务宏平均为 60.64%，均差于 AutoRound/MSE 的 15.8988 和 61.15%。恢复 QDQ 约束后，两项指标达到 12.2790 和 64.28%。

这说明行为目标负责给出有用方向，却不控制该方向跨越多少离散边界。稳定性约束必须直接作用于导出模型，而不是通过增加另一个损失权重间接实现。

### 3.2 块价值依赖已接受集合与遍历方向

完整消费者引导候选的 validation PPL 为 13.0833，差于 QDQ-Trust 锚点的 12.8383。前向条件认证接受 13 个块并降低 test PPL，但独立块评分也接受相同集合并导出字节级相同模型。因此，前向结果本身不能证明条件评分优于独立评分。

当遍历顺序反转后，后层块先进入当前模型，块 13、18 和 26 不再具有正条件价值。反向组合只保留 10 个块，selection NLL 从前向的 2.410306 降至 2.410064，并在冻结 test 上取得更低 PPL、更高六任务宏平均与更高 GSM8K flexible exact match。这个现象直接支持双向条件认证，而非固定自然层序。

---

## 4 方法

### 4.1 问题定义与可靠锚点

设 Transformer 包含 $L$ 个待量化块，第 $l$ 个块的冻结全精度权重为 $W_l$，量化器参数为

$$
\phi_l=\{\phi_l^{\mathrm{round}},\phi_l^{\mathrm{clip}},\phi_l^{\mathrm{scale}}\}.
$$

实际部署权重为 $\widehat W_l(\phi_l)=Q_{\phi_l}(W_l)$。令 $\phi_l^0$ 表示可靠基础量化流程产生的锚点参数，

$$
\widehat W_l^0=Q_{\phi_l^0}(W_l),\qquad
E_l^0=W_l-\widehat W_l^0.
$$

全部 $W_l$ 固定且不进入优化器。W2/W3 配方使用 activation-imatrix scale search 和 WrapperV2 初始化，并显式记录实际训练目标与导出配置。部署时丢弃连续松弛变量，只保留整数码、scale 和 zero-point。

### 4.2 接口感知行为目标

非末端 hidden state 仍由后续 Transformer 块消费，因此使用 Huber 响应重构：

$$
\mathcal L_l^{\mathrm{mid}}
=\frac1N\sum_i\operatorname{Huber}_{\kappa}
\left(h_{l,i}^{q}-h_{l,i}^{fp}\right),\qquad l<L.
$$

末端块经冻结 terminal norm 与 LM head 得到词表分布。令教师 top-k 集合为 $S_k$，将集合外概率合并为一个 tail bucket：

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

tail bucket 保证两个分布位于同一概率单纯形。完整目标为

$$
\mathcal L_{\mathrm{route}}
=\sum_{l=1}^{L-1}\mathcal L_l^{\mathrm{mid}}
+\mathcal L_{\mathrm{term}}.
$$

### 4.3 QDQ-Trust

候选相对锚点的部署位移为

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

分子直接计算 post-QDQ 权重差，使整数码变化与尺度漂移进入同一度量。分母使用该块锚点量化误差，使 $\delta_l$ 成为跨块可比较的无量纲预算。

优化器产生候选 $\phi_l^{\mathrm{cand}}$ 后，沿锚点与候选构造

$$
\phi_l(\alpha)=\phi_l^0+\alpha(\phi_l^{\mathrm{cand}}-\phi_l^0),
\qquad \alpha\in[0,1].
$$

真实 QDQ 具有离散跳变，$\rho_l(\phi_l(\alpha))$ 不保证单调。算法在固定网格 $\mathcal A=\{0,1/G,\ldots,1\}$ 上执行真实 QDQ，选取最大的抽样可行点。训练期用确定性哈希分层样本估计位移，导出后对全部量化张量执行精确代码与 QDQ 审计。

### 4.4 消费者引导候选

为了产生更接近最终词表行为的替代块，我们训练一个消费者引导候选。非末端 hidden state 经冻结 terminal norm 和 LM head 投影得到消费者损失 $\mathcal L_l^{\mathrm{con}}$。该投影不是真实中间接口，因此只作为提议信号，并通过梯度冲突投影保护 Huber 方向。

令 $g_c=\nabla_{\phi_l}\mathcal L_l^{\mathrm{con}}$，$g_h=\nabla_{\phi_l}\mathcal L_l^{\mathrm{mid}}$。若 $\langle g_c,g_h\rangle<0$，使用

$$
\widetilde g_c=g_c-
\frac{\langle g_c,g_h\rangle}{\|g_h\|_2^2+\epsilon}g_h;
$$

否则 $\widetilde g_c=g_c$。候选更新后仍执行 QDQ-Trust 投影。该模型只提供块级提议，不直接整体部署。

### 4.5 双向反事实块认证

设 QDQ-Trust 锚点为 $M^A$，消费者候选为 $M^C$。定义两个固定遍历顺序：

$$
\pi_{\rightarrow}=(0,1,\ldots,L-1),\qquad
\pi_{\leftarrow}=(L-1,L-2,\ldots,0).
$$

对任一方向 $\pi$，从 $M_{\pi}^{(0)}=M^A$ 开始。访问块 $l=\pi(t)$ 时，只把当前模型的第 $l$ 块替换为候选块：

$$
\widetilde M_{\pi,l}
=M_{\pi}^{(t)}\setminus B_l^A\cup B_l^C.
$$

在未参与量化训练的选择序列上计算条件改善

$$
\Delta_{\pi,l}
=\mathcal R_{\mathrm{sel}}(M_{\pi}^{(t)})
-\mathcal R_{\mathrm{sel}}(\widetilde M_{\pi,l}).
$$

若 $\Delta_{\pi,l}\ge\eta$，接受替换；否则回滚。两个方向完成后，选择

$$
\pi^*=\arg\min_{\pi\in\{\pi_{\rightarrow},\pi_{\leftarrow}\}}
\mathcal R_{\mathrm{sel}}(M_{\pi}^{\mathrm{final}}).
$$

阈值、两个方向和选择风险均在打开 test 前固定。Bi-HCBA 不是随机顺序搜索，而是用两种确定性拓扑端点覆盖最直接的顺序不确定性。

### 4.6 完整算法

**算法 1：QDQ-Trust 与 Bi-HCBA**

**输入：** 冻结 FP 模型，校准集 $\mathcal D_{\mathrm{cal}}$，选择集 $\mathcal D_{\mathrm{sel}}$，位宽与 group size，QDQ 半径 $\delta$，接受阈值 $\eta$。

1. 生成可靠量化锚点 $M^A$，记录初始化器、wrapper、目标和导出配置。
2. 在 $\mathcal D_{\mathrm{cal}}$ 上优化接口感知目标，每次更新后执行真实 QDQ 网格投影。
3. 使用消费者引导损失、梯度冲突投影和同一 QDQ 约束生成候选 $M^C$。
4. 分别按前向和反向顺序，从 $M^A$ 出发执行条件块接受。
5. 仅依据 $\mathcal D_{\mathrm{sel}}$ 上的最终 NLL 选择方向 $\pi^*$。
6. 导出 $M_{\pi^*}^{\mathrm{final}}$ 为单一 packed checkpoint，并执行全量 QDQ 与模型拓扑审计。
7. 冻结方向与块集合后，才运行 test PPL、六任务和 GSM8K。

### 4.7 方法性质

若第 $l$ 块满足精确 QDQ 约束，则

$$
\|D_l\|_F\le\sqrt{\delta_l}\|E_l^0\|_F,
$$

并由三角不等式得到

$$
\|W_l-\widehat W_l\|_F
\le(1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

因此候选重构 SSE 相对锚点不超过 $(1+\sqrt{\delta_l})^2$。该性质解释了部署半径保护的对象，不构成任务准确率保证。

对每个方向，接受规则保证 selection NLL 单调。双向最终模型又选择二者中风险更低者，因此

$$
\mathcal R_{\mathrm{sel}}(M_{\pi^*}^{\mathrm{final}})
\le
\min_{\pi\in\{\rightarrow,\leftarrow\}}
\mathcal R_{\mathrm{sel}}(M_{\pi}^{\mathrm{final}})
\le\mathcal R_{\mathrm{sel}}(M^A).
$$

这是选择集性质，不是测试泛化定理。test 与下游任务只用于冻结后的独立评测。

---

## 5 实验

### 5.1 设置与验证问题

实验依次回答：完整方法是否超过同协议 PTQ；QDQ 是否为必要机制；条件接受与顺序是否影响块组合；第一阶段能否跨模型；最终模型是否保持推理能力、标准部署形式与清晰位宽边界。

主模型为 Qwen3-4B-Instruct-2507，跨模型使用 Qwen3-8B 和 Meta-Llama-3-8B。主要格式为 integer W3A16、group size 128。Qwen3-4B 量化训练使用 Pile-10k 的 16×512，共 8,192 token，每块 30 iterations。Bi-HCBA 使用 WikiText-2 raw validation 的 32×2048，共 65,504 个唯一 selection token；前向和反向共产生 131,008 个 selection token-visits。FP 权重始终冻结。

PPL 使用 WikiText-2 raw test，sequence length 2048。准确率使用 lm-eval-harness，任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 和 WinoGrande。GSM8K 使用完整 1,319 题 CoT。模型选择只访问 selection split，test 与下游任务在方向和 checkpoint 冻结后运行。GPTQModel 7.0 使用与第一阶段相同的 8,192 个校准 token。

### 5.2 Qwen3-4B W3 主结果

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ | 唯一数据 token |
|---|---:|---:|---:|
| BF16 | 10.0557 | 未测 | 0 |
| AutoRound/MSE | 15.8988 | 61.15% | 8,192 |
| 同 token GPTQModel 7.0 | 12.9724 | 60.92% | 8,192 |
| QDQ-Trust | 12.2790 | 64.28% | 8,192 |
| 前向 HCBA | 11.9894 | 64.34% | 73,696 |
| **QDQ-Trust + Bi-HCBA** | **11.9767** | **64.47%** | **73,696** |

最终方法相对 AutoRound/MSE 将 PPL 降低 24.67%，宏平均提高 3.32 个百分点；相对同 token GPTQ，PPL 降低 7.68%。以 BF16 和 AutoRound/MSE 的 PPL 差距为量化退化，QDQ-Trust 恢复 61.95%，Bi-HCBA 最终恢复 67.12%。最终 PPL 仍比 BF16 高 1.9210，因此不宣称完全恢复浮点能力。

### 5.3 六项零样本任务

| 任务 | AutoRound/MSE | QDQ-Trust | Bi-HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 49.49% | **52.22%** | 52.05% |
| ARC-Easy | 74.16% | 75.00% | **75.34%** |
| HellaSwag | 60.45% | **63.94%** | 63.77% |
| LAMBADA | 47.66% | 54.90% | **56.08%** |
| PIQA | 72.14% | 73.23% | **73.67%** |
| WinoGrande | 62.98% | **66.38%** | 65.90% |
| **宏平均** | **61.15%** | **64.28%** | **64.47%** |

Bi-HCBA 相对 AutoRound/MSE 六项均更高；相对 QDQ-Trust 三项提高、三项下降，但宏平均提高 0.19 个百分点。因此其稳妥结论是降低 PPL 并保持或略升平均任务准确率，不是每项任务单调改善。

### 5.4 QDQ 机制干预

| 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|
| AutoRound/MSE | 15.8988 | 61.15% |
| 路由目标，无 QDQ | 18.5867 | 60.64% |
| **路由目标 + QDQ-Trust** | **12.2790** | **64.28%** |

无 QDQ 的行为目标低于基础 MSE；恢复 post-QDQ 投影后，PPL 相对无约束版本降低 33.94%，宏平均提高 3.64 个百分点。该干预证明部署空间约束是行为目标在 W3 中安全生效的必要组件。

### 5.5 条件性与顺序消融

| 选择方式 | Selection NLL ↓ | 接受块数 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|---:|---:|
| 前向条件 HCBA | 2.410306 | 13 | 11.9894 | 64.34% |
| 独立评分后合并 | 2.410306 | 13 | 11.9894 | 64.34% |
| **反向条件 HCBA** | **2.410064** | **10** | **11.9767** | **64.47%** |

前向与独立方法接受相同 13 个块，且 safetensors SHA-256 相同。这一负结果说明自然层序本身没有显现条件交互。反向条件遍历接受前向集合的子集，剔除块 13、18 和 26。双向方法在打开 test 前仅凭较低 selection NLL 选择反向模型，随后 test PPL 与六任务宏平均都验证了该选择方向。

三个被剔除块的条件改善发生符号翻转：

| 块 | 相对原始锚点的独立 $\Delta$ | 前向上下文 $\Delta$ | 反向上下文 $\Delta$ |
|---:|---:|---:|---:|
| 13 | +0.000093 | +0.000470 | **-0.000076** |
| 18 | +0.001286 | +0.000800 | **-0.000317** |
| 26 | +0.000035 | +0.000427 | **-0.000148** |

三块相对锚点和前向当前模型均有利，却在包含已接受后层块的反向当前模型中变为有害。这一符号翻转是 Bi-HCBA 捕获条件交互的直接机制证据，而不是仅比较两个最终 PPL。

### 5.6 完整 GSM8K CoT

| 方法 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust | 71.80% | **68.92%** |
| 前向 HCBA | 72.55% | 68.61% |
| **Bi-HCBA** | **74.07%** | 68.46% |

Bi-HCBA 相对 AutoRound/MSE 的 flexible 与 strict 指标分别提高 15.47 和 6.22 个百分点。相对前向 HCBA，flexible 提高 1.52 个百分点，strict 下降 0.15 个百分点。两个口径结果混合，因此本文把主要发现限定为 flexible 主指标改善，不声称所有答案抽取规则一致获胜。

### 5.7 QDQ-Trust 的跨规模与跨架构结果

本小节只验证第一阶段 QDQ-Trust，不能作为 Bi-HCBA 的跨模型证据。

| 模型 | 方法 | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|
| Qwen3-8B | AutoRound/MSE | 14.49 | 65.27% |
| Qwen3-8B | QDQ-Trust | **11.51** | **67.49%** |
| Meta-Llama-3-8B | MSE/PTQ 锚点 | 18.69 | 54.56% |
| Meta-Llama-3-8B | QDQ-Trust | **8.14** | **68.73%** |

Qwen3-8B 的 PPL 降低 20.59%，宏平均提高 2.22 个百分点。Meta-Llama-3-8B 的 PPL 降低 56.44%，宏平均提高 14.17 个百分点。Llama 的完整 $2\times2$ 因子实验显示，只有 imatrix/WrapperV2 与路由目标加 QDQ 的组合有效，说明初始化器提供搜索能力，而行为目标与部署约束共同决定该能力能否转化为稳定模型。

### 5.8 成本与部署审计

| 项目 | QDQ-Trust | QDQ-Trust + Bi-HCBA |
|---|---:|---:|
| FP 可训练参数 | 0 | 0 |
| 额外推理参数 | 0 | 0 |
| 量化训练 token | 8,192 | 8,192 |
| 唯一 selection token | 0 | 65,504 |
| selection token-visits | 0 | 131,008 |
| 块选择耗时 | 0 | 975.71 秒 |
| 部署形式 | 标准 packed checkpoint | 标准 packed checkpoint |

QDQ-Trust 的精确审计覆盖 252 个量化张量和 3,633,315,840 个量化码。候选相对锚点的代码翻转率为 1.1618%，全局 QDQ 位移比为 0.11818。普通权重 SSE 略差但 PPL 与下游任务更好，说明收益不能由权重 MSE 最小化解释。

HCBA 锚点与导出模型均包含 902 个 checkpoint 张量和 760,822,016 个元素，张量键、形状及 dtype 完全一致。双向选择在单张 A100 上顺序运行，不同时占用多卡。现有正式记录没有隔离完整量化阶段峰值显存，因此不补写估计值。

### 5.9 位宽边界

W4A16 中，候选 test PPL 从 10.5478 改善到 10.3375，但六任务宏平均从 68.61% 降到 68.44%，validation 安全门拒绝候选。不同 QDQ 半径还产生字节级相同 checkpoint，说明较密量化网格使部分投影接近恒等映射。

W2A16 全预算实验使用 512×2048 序列和 1000 iterations。AutoRound/MSE 的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79。固定目标和固定相对半径无法迁移到更粗的 W2 离散流形，候选同样被拒绝。

这些负结果把主张限定在 W3 中边界活跃但仍存在局部安全邻域的场景。

---

## 6 分析与讨论

### 6.1 为什么需要两阶段控制

QDQ-Trust 约束训练更新的部署幅度，却不保证多个候选块的收益可加；Bi-HCBA 能测量组合条件价值，却不能阻止候选训练跨越危险边界。前者减少破坏性提议，后者阻止负交互进入最终模型，两者分别处理几何安全与组合安全。

### 6.2 双向认证解决了什么

Bi-HCBA 不搜索所有 $L!$ 个顺序，也不保证全局最优块子集。它利用 Transformer 的自然拓扑，以前向和反向两个确定端点检测最直接的顺序依赖。当前实验中，只有反向遍历显现条件冗余，并且 selection NLL 的方向选择泛化到 PPL、宏平均和 GSM8K flexible 指标。它提供了比固定自然层序更稳健的低成本选择，但不是组合优化的最终解。

### 6.3 与 on-policy 量化器训练的关系

On-policy prefix distillation 改变校准状态分布，QDQ-Trust 控制部署几何，Bi-HCBA 控制块组合。本文未加入 rollout，因为当前机制可以由冻结 checkpoint、固定离线数据和反事实干预独立验证。On-policy 更适合作为后续扩展，而不是解释当前收益的必要组件。

### 6.4 可支持的主张

本文可以支持的最窄主张是：

> 在 integer W3A16、group size 128、不足 0.1M 唯一数据 token、冻结 FP 权重且零额外推理结构的设置下，post-QDQ 信赖域使接口感知量化器优化超过同协议 AutoRound/MSE 与 GPTQ；在 Qwen3-4B 上，双向条件块认证进一步通过 selection NLL 识别更好的标准量化组合。

本文不宣称超过所有数值格式、所有位宽或大预算全参数 QAT，也不把跨模型 QDQ-Trust 结果误写为跨模型 Bi-HCBA 证据。

---

## 7 局限性

1. Bi-HCBA 当前只在 Qwen3-4B W3 上完成，尚无跨规模和跨架构验证。
2. 双向遍历只覆盖两个确定性顺序，不能保证找到全局最优块子集。
3. 前向条件选择与独立合并相同，条件性优势只在反向遍历中显现。结论可能依赖当前候选的块结构。
4. 选择数据来自 WikiText-2 validation。test PPL 支持同分布泛化，六任务和 GSM8K 只提供有限分布外证据。
5. 直接同协议基线为 AutoRound/MSE 与 GPTQModel 7.0。OmniQuant、QuaRot、SpinQuant 和近期 FP4/QAT 方法尚未完成公平 W3A16 复现。
6. 理论性质解释约束对象与选择风险，不保证任务准确率。
7. W4 结果混合，W2 全预算失败，当前配方不是位宽无关方法。
8. 双向选择增加离线计算，已有选择耗时为 975.71 秒，但完整量化 GPU-hours 与隔离峰值显存尚未统一记录。

---

## 8 结论

本文从两个可复现失效模式出发研究低比特大语言模型的可学习 PTQ：连续代理更新可能造成不受控的离散部署跳变，局部候选块在不同网络上下文中也可能产生非加性交互。QDQ-Trust 以可靠量化模型为锚点，直接约束 post-QDQ 权重位移；Bi-HCBA 则以前向和反向两种确定性顺序测量块相对当前组合的条件价值，并在 test 前依据 held-out NLL 选择最终模型。

Qwen3-4B W3A16 上，最终 test PPL 为 11.9767，相对同 token GPTQ 降低 7.68%，恢复 AutoRound/MSE 相对 BF16 的 67.12% PPL 退化；六任务宏平均为 64.47%，GSM8K flexible exact match 为 74.07%。QDQ-Trust 第一阶段还在 Qwen3-8B 与 Meta-Llama-3-8B 上获得 W3 正结果。最终 checkpoint 没有额外参数或推理分支。

顺序消融同时修正了原方法的解释：自然层序条件选择并不优于独立评分，真正有效的是反向遍历在后层条件下剔除三个冗余块，以及由 selection NLL 预先冻结的双向选择。W4 与 W2 负结果进一步说明，这是一条针对 W3 离散边界结构的克制路线，而不是所有量化设置上的普遍胜出。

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
