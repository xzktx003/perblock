# 局部重构不是部署决策：低比特大语言模型的传播风险认证量化

## 摘要

低比特权重量化缓解大语言模型推理中的存储与权重带宽压力，但主流后训练量化通常把逐层或逐块重构损失当作最终部署决策。我们发现这一假设在 W3 下系统性失效：由同一逐块优化配方生成的完整候选，在 Qwen3-4B/8B/14B/32B 和 Llama-3.1-8B 五个模型上没有一个同时优于完整预算 AutoRound 的 PPL 与六任务宏平均；Qwen3-32B 的候选甚至使 PPL 恶化 18.87%、宏平均下降 4.78 个百分点。更反常的是，这些失败候选仍包含少量在完整模型上下文中有益的块。该现象说明局部更新不是普遍无效，而是其价值高度非均匀、依赖已接受块集合，并会随深度产生非加性传播。

由此我们提出部署投影与风险认证量化（Deployment-Projected Risk-Certified Quantization，DPRQ）。DPRQ 保留强 PTQ 检查点作为安全锚点，在真实 quantize-dequantize 权重空间限制候选位移；随后把每个候选块视为反事实动作，只在 held-out NLL、全精度教师 margin 违例和高置信翻转同时不恶化时写入当前完整模型。深层版本进一步用互斥数据完成高召回筛选和严格认证，并在没有候选通过时返回锚点。最终仍是单一标准 packed W3 检查点，不增加推理参数、路由分支或运行时计算。

在 W3A16/G128 下，DPRQ 在 Qwen3-4B/14B 与 Llama-3.1-8B 上同时改善 AutoRound 的 PPL 和宏平均，在 Qwen3-8B 上取得更低 PPL并把准确率回退限制在 0.051 个百分点，在 Qwen3-32B 上恢复有害候选宏平均损失的 99.42%。DPRQ 在 Qwen3-4B/8B/14B 上均超过同位宽 OmniQuant；但每块更新次数更高的 TesseraQ 在 Qwen3-14B 上又将 DPRQ 的 PPL 降低 1.03%、宏平均提高 0.27 个百分点，并在 Llama-3.1-8B 上保持领先；32B OmniQuant 也形成更低 PPL、略低任务均值的另一 Pareto 点。结果支持的结论不是普适 W3 SOTA，而是：局部改动需要在完整部署模型中认证，且候选生成器与风险认证共同决定最终前沿。

**关键词：** 大语言模型量化；后训练量化；部署空间；反事实认证；误差传播；有效平均位宽。

## 1. 引言

大语言模型推理反复从显存读取权重，因而模型容量与权重带宽常比算术吞吐更早成为资源墙。权重量化把 BF16/FP16 权重映射到低比特表示，在不改变网络宽度与深度的情况下直接减少存储和数据搬运。GPTQ、AWQ、OmniQuant、AutoRound 与 TesseraQ 分别从近似二阶补偿、显著通道保护、可学习等价变换、舍入优化和块重构推进后训练量化。这些方法共同证明，只用少量无标签校准数据优化量化器，就能恢复大量全精度能力。

然而，现有可学习 PTQ 通常把局部代理同时当作优化目标和部署决策：若一个层或块在校准激活上的重构更好，就把该更新无条件写入最终模型。这个做法隐含两个未经检验的假设。第一，连续松弛参数的小更新对应部署量化模型的小变化。第二，各块的局部收益可以沿深度安全相加。设冻结权重为 $W$，量化器参数为 $\phi$，真实部署权重为

$$
\widehat W(\phi)=Q_{\phi}(W),
$$

其中 $Q_{\phi}$ 同时包含截断、尺度、整数映射、舍入和反量化。量化边界不连续，因此 $\phi$ 的小位移可能触发大量整数码翻转；前层扰动还会改变后层输入分布，使误差传播与决策边界漂移产生非加性交互。局部重构改善因而不是一个自足的部署判据。

![核心现象：局部优化与部署行为错位](../img/dprq_failure_phenomenon_v13.svg)

上图给出一个跨模型、可证伪的失效现象：逐块训练得到的完整候选在 Qwen3-4B/8B/14B/32B 与 Llama-3.1-8B 上没有一个同时优于完整预算 AutoRound。Qwen3-14B 候选的 PPL 恶化 1.27%、宏平均下降 0.16 个百分点，但将其中第 10 块单独放回锚点却同时改善两项指标。Qwen3-32B 更极端：完整候选的 PPL 恶化 18.87%、宏平均下降 4.78 个百分点，64 个候选块中只有 7 个进入独立短名单，最终仅 1 个通过严格认证并恢复 99.42% 的宏平均损失。候选生成器并非完全无效；错误的是把所有局部更新当作同质资源并无条件叠加。

这个现象几乎唯一地导出一个最小干预：保留已经很强的部署锚点，不再要求第二个量化器整体获胜，而只问每个候选块在当前完整模型中的条件价值。本文据此提出 DPRQ。候选阶段冻结全精度权重，只训练舍入、截断和尺度等量化变量，并在真实 quantize-dequantize 权重空间限制其相对锚点的位移；组合阶段逐个构造完整模型反事实，只有 held-out NLL、全精度教师 margin 违例和高置信翻转同时通过门禁时才接受。深层模型把高召回筛选与严格认证放在互斥数据上，并保留空集回退。

DPRQ 改善的资源对象是离线可得的质量—存储 Pareto，而不是未经测量的 kernel 加速。最终只保留一个标准 packed W3 检查点，与锚点使用相同整数码、scale/zero-point 布局和推理算子；它不增加 adapter、路由器、运行时双模型或额外推理参数。本文没有真实 kernel 吞吐数据，因此只声称相同部署格式与存储预算下的质量改善。

公平性建立在端到端平均位宽而非名义 W3 上。嵌入、输出头、归一化参数、group scale、zero-point 和物理打包对齐会使各模型实际位宽落在 3.7590—5.1018 bit/parameter。所有主表只在同一模型内比较相同或接近的最终部署负载，并单独披露校准 token、优化轮数和检查点数量。

本文贡献如下：

1. 揭示并跨五个模型验证“局部优化—部署行为错位”：完整候选双指标胜率为 0/5，但条件有益块仍稀疏存在，且 32B 暴露明显的深度累积悬崖。
2. 从该现象导出最小干预 DPRQ：真实部署权重投影限制单块位移，完整模型三目标门禁判断条件价值，互斥筛选—认证与空集回退处理深层选择偏差。
3. 在 Qwen3-4B/8B/14B/32B 与 Llama-3.1-8B 上统一报告 PPL-2048、六项任务、实际/等价平均位宽和离线预算。DPRQ 在 Qwen3-4B/8B/14B 上同位宽超过 OmniQuant，并诚实保留 Qwen3-14B 与 Llama-8B TesseraQ 的双指标优势、32B OmniQuant 的 PPL 优势以及 8B/32B 的轻微锚点回退。

## 2. 相关工作

### 2.1 标量权重后训练量化

GPTQ 用近似 Hessian 补偿顺序量化误差；AWQ 根据激活统计保护显著通道；OmniQuant 联合学习截断范围与等价变换；AutoRound 使用符号梯度优化舍入与截断。它们的共同点是以局部权重、激活或块输出近似作为主要优化信号。DPRQ 不替代这些候选生成器，而是在强量化锚点和候选检查点之间增加部署位移约束与完整模型风险认证。实验中 AutoRound 是统一锚点，GPTQModel、LightCompress OmniQuant 与 AWQ 是直接对照。

### 2.2 块重构与全局舍入优化

TesseraQ 通过渐进自适应舍入与反量化尺度优化稳定块重构，在 INT2/3/4 上形成强 PTQ 基线。VQRound 用向量量化码本重参数化逐权重舍入矩阵，并以约 0.2% 的可训练变量进行轻量端到端优化。两者都比简单的独立舍入更充分地利用跨元素或跨层补偿。DPRQ 研究的正交问题是：当两个完整量化解在不同块上各有优势时，怎样只接受在当前完整模型中经传播风险验证的离散替换。Qwen3-14B 与 Llama-3.1-8B 上 TesseraQ 仍优于 DPRQ，说明更强候选生成器与风险认证可以互补，而不是互相替代。

### 2.3 等价变换、旋转与激活修正

QuaRot 用计算不变旋转抑制离群值，SpinQuant 进一步学习旋转。D²Quant 针对 down-projection 使用可吸收的双尺度量化，并修正量化导致的 LayerNorm 均值偏移。FOCUS、BATQuant 与 CAT-Q 分别在 FP4 block scale、MXFP4 变换和三值量化参数空间中展示了小参数优化的潜力。这些工作主要扩展量化表示或候选质量；DPRQ 保持最终整数 W3 格式不变，关注候选是否能安全进入部署模型。

### 2.4 训练型低比特方法

ReQAT 针对推理 token 的尾质量膨胀进行 FP4 量化感知训练，QUASAR 使用更大数据和全权重量化训练降低极低位宽损失下界。这类方法的可训练参数、数值格式和训练 token 显著大于本文 PTQ 设置，适合研究绝对能力上限，但不能与 quantizer-only W3 PTQ 直接混成同一表格。本文将其作为资源—性能上界讨论，不据此声称跨赛道 SOTA。

## 3. 方法

![DPRQ 方法总览](../img/dprq_overview_v10.svg)

核心现象要求方法同时满足两点：单块更新不能在离散部署空间任意远离强锚点；是否写入最终模型不能再由该块自己的训练损失决定。DPRQ 因而只保留两个必要操作：部署态投影控制候选动作幅度，完整模型风险认证判断动作的条件价值。筛选—认证拆分只是大模型上的数据隔离实现，不引入第三套优化目标。

### 3.1 问题定义

考虑由 $L$ 个 Transformer 块组成的全精度教师 $M^{\mathrm{fp}}$。同一量化拓扑下，强基线导出锚点块 $\{B_l^A\}_{l=1}^L$，另一量化器导出候选块 $\{B_l^C\}_{l=1}^L$。两者具有相同整数位宽、group size 和推理算子。DPRQ 的目标不是证明 $M^C$ 整体优于 $M^A$，而是在保持部署格式不变的前提下选择集合 $S$，构造

$$
M(S)=\{B_l^C:l\in S\}\cup\{B_l^A:l\notin S\}.
$$

当没有候选替换能够通过认证时，$S=\varnothing$，最终模型严格等于锚点。

### 3.2 为什么局部重构不足

把第 $l$ 个量化块的部署误差记为 $e_l$，残差网络在一阶近似下的终端扰动可写为

$$
\Delta h_L\approx\sum_{l=1}^{L}J_{l\rightarrow L}e_l,
$$

其中 $J_{l\rightarrow L}$ 是从第 $l$ 块输出到模型末端的下游 Jacobian。局部 MSE 只控制 $\|e_l\|$，但不控制传播增益 $\|J_{l\rightarrow L}\|$，也忽略不同块扰动在终端空间中的相消或相长。因此，所有块分别改善局部重构并不推出总终端误差变小。DPRQ 用两层约束处理这一问题：候选阶段限制每个 $e_l$ 的部署位移，组合阶段直接测量完整模型的终端风险变化。

### 3.3 部署态候选投影

对于冻结的全精度权重 $W_l$，锚点和候选的真实部署权重分别为

$$
\widehat W_l^A=Q_{\phi_l^A}(W_l),\qquad
\widehat W_l^C=Q_{\phi_l^C}(W_l).
$$

候选训练只更新 $\phi_l^C$ 中的舍入、截断和尺度变量。定义锚点固有量化误差与候选相对锚点的部署位移

$$
E_l^A=\widehat W_l^A-W_l,\qquad
D_l=\widehat W_l^C-\widehat W_l^A.
$$

DPRQ 约束归一化位移

$$
r_l=\frac{\|D_l\|_F^2}{\|E_l^A\|_F^2+\epsilon}\leq\delta_l.
$$

该约束在真实 QDQ 权重上计算，而不是在 rounding logit 或 scale 参数空间中计算。因此，一次更新引起的码翻转、截断范围变化和尺度变化会被统一计入。实际优化在有限投影强度集合中选择最接近原候选更新的可行点；若不存在可行点，则回退到锚点量化参数。

由三角不等式可得

$$
\|W_l-\widehat W_l^C\|_F
\leq(1+\sqrt{\delta_l})\|E_l^A\|_F.
$$

若块输入协方差 $\Sigma_l$ 满足 $\lambda_{\max}(\Sigma_l)\leq\rho_l$，则候选相对锚点的局部响应漂移满足

$$
\mathbb E\|D_lx_l\|_2^2
\leq\rho_l\delta_l\|E_l^A\|_F^2.
$$

这两个界只限制候选不在部署空间任意远离锚点，并不保证 test PPL 或任务准确率改善；后者由完整模型认证处理。

### 3.4 三目标传播风险

在 held-out 前缀上，对当前模型 $M$ 定义三类风险。

第一类是平均 token NLL：

$$
R_{\mathrm{nll}}(M)=
-\frac{1}{|\mathcal D|}\sum_{(x,y)\in\mathcal D}\log p_M(y\mid x).
$$

第二类是全精度教师决策边界违例。令教师 top-1 token 为 $a_t$，其与次优 token 的 margin 为 $m_t^{\mathrm{fp}}$，量化模型对应 margin 为 $m_t^M$：

$$
R_{\mathrm{margin}}(M)=
\frac{1}{T}\sum_t
\min\{\gamma,\max(0,m_t^{\mathrm{fp}}-m_t^M)\}.
$$

第三类统计教师高置信位置上的 top-1 翻转：

$$
R_{\mathrm{flip}}(M)=
\sum_t\mathbf 1[m_t^{\mathrm{fp}}\geq\eta]
\mathbf 1[\arg\max p_M(\cdot\mid x_{\leq t})\neq a_t].
$$

NLL 衡量语言建模质量，margin 风险覆盖接近决策翻转但 top-1 尚未改变的位置，flip 风险专门保护已经发生的高置信离散错误。三者避免只优化一个连续代理。

### 3.5 反事实条件认证

给定预先固定的遍历顺序 $\pi$，从 $M_0=M^A$ 开始。第 $t$ 步令 $l=\pi_t$，构造只把第 $l$ 块换成候选块的反事实模型

$$
\widetilde M_t=M_{t-1}\oplus B_l^C.
$$

仅当下列三个条件同时成立时接受替换：

$$
R_{\mathrm{nll}}(\widetilde M_t)\leq R_{\mathrm{nll}}(M_{t-1})-\tau,
$$

$$
R_{\mathrm{margin}}(\widetilde M_t)\leq R_{\mathrm{margin}}(M_{t-1}),
$$

$$
R_{\mathrm{flip}}(\widetilde M_t)\leq R_{\mathrm{flip}}(M_{t-1}).
$$

我们预先承诺浅到深与深到浅两个方向，在测试前选择认证 NLL 更低的方向。由于每次决策以当前完整模型为条件，同一块可以在不同已接受集合下得到不同结果；这正是相对独立层评分的关键区别。

对固定认证样本和固定方向，上述门禁直接给出经验风险单调性：最终模型的三项认证风险均不高于锚点，NLL 至少下降 $|S|\tau$。这一性质只对认证数据成立，不是测试泛化保证，因此本文仍完整报告 8B 和 32B 上的轻微测试回退。

### 3.6 筛选—认证数据隔离

直接在 $L$ 个块上反复使用同一验证集既昂贵，也会把候选发现和最终确认耦合。大模型版本将验证片段划分为互斥的 $\mathcal D_{\mathrm{screen}}$ 与 $\mathcal D_{\mathrm{cert}}$：

1. **独立筛选：** 对每个块单独构造 $M^A\oplus B_l^C$，在 $\mathcal D_{\mathrm{screen}}$ 上使用同一三目标门禁，得到高召回短名单 $\mathcal S$。
2. **严格认证：** 只在从未参与筛选的 $\mathcal D_{\mathrm{cert}}$ 上，对 $\mathcal S$ 执行前向和反向条件扫描。
3. **冻结与回退：** 在测试前冻结认证 NLL 较低的方向；若 $\mathcal S$ 为空或没有替换通过认证，输出 $M^A$。

筛选把昂贵的严格评估从全部 $L$ 个块缩减到 $|\mathcal S|$ 个候选，同时使最终门禁不直接复用候选发现样本。Qwen3-32B 中，短名单从 64 个块降至 7 个块。

### 3.7 部署形式与复杂度

候选生成阶段需要一个强锚点和一个量化器候选；认证阶段训练参数为零，只加载同格式块并做前向评估。完成后，被接受块离线写入锚点检查点。最终模型与锚点具有相同的量化码、scale/zero-point 布局和推理算子，额外推理参数、路由分支与 token 延迟均为零。代价主要发生在离线阶段：需要生成第二个候选检查点，并对短名单执行完整模型验证前向。

## 4. 实验设置

### 4.1 模型与数据

模型包括 Qwen3-4B-Instruct-2507、Qwen3-8B、Qwen3-14B、Qwen3-32B 与 Llama-3.1-8B-Instruct。所有模型在运行前用配置、参数量和模型标签进行身份预检。Llama-3.1-70B 留作最后的大规模扩展，不进入当前结果表。

AutoRound 与部署投影候选使用 128 条长度 2048 的 Pile 校准序列，每块 200 次更新。Qwen3 的 LightCompress OmniQuant 使用 WikiText-2 的 128 条长度 2048 序列、20 epochs、非对称 W3A16/G128。Qwen3-14B TesseraQ 使用 C4 的 256 条长度 2048 序列和每块 2500 次更新；Llama-3.1-8B TesseraQ 使用相同序列数与更新次数，但校准语料为 WikiText-2。不同公开实现的预算与校准语料并不完全相同，因而本文把质量、平均位宽与离线预算分开报告。

模型选择只使用 WikiText-2 validation。4B、8B、14B 使用 32 个长度 2048 的验证片段进行条件认证；32B 用前 8 个片段独立筛选、后 24 个互斥片段严格认证。测试模型冻结后，计算 WikiText-2 raw test PPL，sequence length 固定为 2048。准确率任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 与 WinoGrande。

### 4.2 平均位宽

令 $N_q$ 为量化权重数，$N_{fp}$ 为保留 BF16 的参数数，$G$ 为量化 group 数，则算法口径总 bit 为

$$
B=3N_q+16G+b_zG+16N_{fp}+B_{\mathrm{extra}}.
$$

实际 packed 检查点进一步直接累计 safetensors payload。Qwen3-4B/8B/14B/32B 的 AutoRound 实际平均位宽分别为 4.3918、5.1018、4.5027 和 3.7590 bit/parameter；Llama-3.1-8B 为 4.8304。不同模型的差异主要来自未量化参数占比，而不是把 W3 权重偷偷改成更高位宽。

## 5. 实验结果

### 5.1 同平均位宽主结果

| 模型 | 方法 | 平均 bit | WikiText-2 PPL↓ | 六任务平均↑ | 位宽口径 |
|---|---|---:|---:|---:|---|
| Qwen3-4B | OmniQuant | 4.3918 | 12.3398 | 63.4900% | 等价 |
| Qwen3-4B | AutoRound | 4.3918 | 12.0977 | 65.1302% | 实际 |
| Qwen3-4B | **DPRQ** | 4.3918 | **11.6873** | **65.4501%** | 实际 |
| Qwen3-8B | OmniQuant | 5.1018 | 11.5509 | 66.1808% | 等价 |
| Qwen3-8B | AutoRound | 5.1018 | 11.1840 | **68.9843%** | 实际 |
| Qwen3-8B | **DPRQ** | 5.1018 | **11.1429** | 68.9333% | 实际 |
| Qwen3-14B | GPTQModel-v7 | 4.5069 | 9.9896 | 69.2982% | 实际 |
| Qwen3-14B | OmniQuant | 4.5027 | 9.9267 | 71.3284% | 等价 |
| Qwen3-14B | AutoRound | 4.5027 | 9.6736 | 72.1452% | 实际 |
| Qwen3-14B | DPRQ | 4.5027 | 9.6636 | 72.2729% | 实际 |
| Qwen3-14B | **TesseraQ** | 4.5027 | **9.5643** | **72.5423%** | 等价 |
| Qwen3-32B | GPTQModel-v7 | 3.7627 | 8.9821 | 71.0292% | 实际 |
| Qwen3-32B | **OmniQuant** | 3.7590 | **8.2222** | 73.4863% | 等价 |
| Qwen3-32B | AutoRound | 3.7590 | 8.5700 | **73.7174%** | 实际 |
| Qwen3-32B | DPRQ | 3.7590 | 8.5722 | 73.6897% | 实际 |
| Llama-3.1-8B | GPTQModel-v7 | 4.8353 | 13.9899 | 54.5020% | 实际 |
| Llama-3.1-8B | AWQ | 4.8100 | 10.4617 | 67.2529% | 等价 |
| Llama-3.1-8B | AutoRound | 4.8304 | 8.6835 | 62.7005% | 实际 |
| Llama-3.1-8B | 全块部署投影候选 | 4.8304 | 8.7282 | 66.0910% | 实际 |
| Llama-3.1-8B | DPRQ | 4.8304 | 8.5241 | 65.7535% | 实际 |
| Llama-3.1-8B | **TesseraQ** | 4.8304 | **8.4395** | **69.8093%** | 等价 |

结果分为三个层次。

第一，DPRQ 在 Qwen3-4B、Qwen3-14B 和 Llama-3.1-8B 上同时降低 AutoRound PPL 并提高六任务平均；4B 的改善分别为 3.39% 和 0.32 个百分点，Llama-8B 为 1.84% 和 3.05 个百分点。14B 的双指标变化较小，单任务差异大多低于标准误，因此只能写成观测到双指标改善。

第二，8B 与 32B 显示风险认证不是测试集保证。Qwen3-8B 的 PPL 改善 0.37%，宏平均低 0.051 个百分点，属于与 AutoRound 基本持平而非准确率胜出。Qwen3-32B 的最终 PPL 高 0.026%，宏平均低 0.028 个百分点，同样不能写成超过锚点。

第三，当前方法尚未在同位宽最强候选上达到前沿。DPRQ 在 Qwen3-4B/8B/14B 上超过 OmniQuant，并在 14B/32B 上明显优于近似同位宽 GPTQModel-v7；但 Qwen3-14B TesseraQ 取得 9.5643 PPL 与 72.5423% 宏平均，相对 DPRQ 又降低 1.03% PPL、提高 0.27 个百分点。32B OmniQuant 相对 DPRQ 的 PPL 低 4.08%、宏平均低 0.20 个百分点，二者互不支配；Llama-3.1-8B TesseraQ 则双指标领先。本文因此不声称普遍 W3 SOTA；更准确的结论是 DPRQ 对强锚点上的有害局部更新具有风险控制价值，而候选生成器决定可达到的上限，下一步必须围绕 TesseraQ 级锚点验证认证增益。

![跨模型同平均位宽结果](../img/dprq_results_v10.svg)

### 5.2 全块候选与风险认证

| 模型 | 全块候选 PPL 相对 AutoRound | 全块候选平均变化 | DPRQ PPL 相对 AutoRound | DPRQ 平均变化 |
|---|---:|---:|---:|---:|
| Qwen3-4B | +4.61% | -0.81 pp | **-3.39%** | **+0.32 pp** |
| Qwen3-8B | +3.26% | -0.79 pp | **-0.37%** | -0.05 pp |
| Qwen3-14B | +1.27% | -0.16 pp | **-0.10%** | **+0.13 pp** |
| Qwen3-32B | +18.87% | -4.78 pp | +0.03% | -0.03 pp |
| Llama-3.1-8B | +0.51% | +3.39 pp | **-1.84%** | **+3.05 pp** |

完整候选在五个模型中没有一个同时优于 AutoRound，32B 甚至严重失效；风险认证后，4B/14B/Llama-8B 获得双指标改善，8B 保留 PPL 收益并把准确率回退压缩到 0.05 个百分点，32B 则把宏平均损失从 4.78 个百分点压缩到 0.03。收益因此不能归因于候选本身更强，而来自对少量条件有益块的离散组合。

![规模扩展中的候选失效与认证恢复](../img/dprq_scaling_v10.svg)

### 5.3 三目标门禁

Qwen3-8B 上，只按 validation NLL 选择得到 10.9489 PPL 和 68.8008% 宏平均；加入教师 margin 与高置信 flip 门禁后，PPL 为 11.1429，宏平均为 68.9333%。三目标版本牺牲一部分 PPL 收益，却把相对 AutoRound 的宏平均回退从 0.184 压缩到 0.051 个百分点，即恢复约 72.3% 的能力损失。该结果说明教师风险并非为了继续压低 NLL，而是提供与任务能力更相关的保守边界。

### 5.4 32B 筛选—认证

Qwen3-32B 的全块候选为 10.1874 PPL、68.9358% 宏平均，远差于 AutoRound 的 8.5700 与 73.7174。第一阶段在 8 个验证片段上将 64 个块筛至 7 个；第二阶段在互斥的 24 个片段上，前向和反向认证分别选中不同单块，最终在测试前冻结反向方向。最终模型为 8.5722 PPL 和 73.6897% 宏平均，恢复相对 AutoRound 宏平均损失的 99.42%。C4 事后机制审计中，所选块把 PPL 从 14.0006 降至 13.9845；但 WikiText-2 test 仍轻微回退，因此 C4 只作为跨语料机制证据。

### 5.5 资源与预算

| 方法 | 校准序列 | 每块更新 | 离线检查点 | 推理额外参数 |
|---|---|---:|---:|---:|
| GPTQModel-v7 | 128×2048 | 二阶顺序求解 | 1 | 0 |
| AutoRound | 128×2048 | 200 | 1 | 0 |
| OmniQuant | 128×2048 | 20 epochs | 1 | 0 |
| DPRQ | 2×(128×2048) | 2×200 + 认证 | 2→1 | 0 |
| TesseraQ | 256×2048 | 2500 | 1 | 0 |

DPRQ 的代价高于一次 AutoRound：需要生成锚点与候选两个检查点，并执行离线完整模型认证。它不增加最终模型大小或推理开销。TesseraQ 的 Llama-8B 运行使用两倍校准 token 和 12.5 倍每块更新次数，并取得更好质量；这既不能抹去 TesseraQ 的前沿优势，也说明未来工作应同时比较质量、训练 token、GPU-hours 与最终位宽。

Qwen3-14B OmniQuant 的量化与保存阶段耗时 36,601.88 秒（10.17 GPU-hours），32B 对应 72,933.30 秒（20.26 GPU-hours）；Qwen3-14B TesseraQ 耗时 14,453.04 秒（4.01 GPU-hours）。32B OmniQuant 的统一 PPL 与六任务评测另耗时约 0.79 小时。当前历史运行没有为所有方法统一记录端到端 GPU-hours，因此本文只披露已验证数字，不用不完整时间宣称训练效率 SOTA。已结束且不再用于组合的公开基线 fake checkpoint 被删除；14B TesseraQ checkpoint 暂留用于强锚点认证，不能把该 BF16 中间文件大小当作部署收益。

### 5.6 QuaRot 前置变换的负结果

按照“先做 QuaRot，再训练/重构”的顺序，我们在 Llama-3.1-8B 上成功生成旋转模型，再运行 TesseraQ。QuaRot-TesseraQ 的 WikiText-2 PPL 为 9.7905，明显差于未旋转 TesseraQ 的 8.4395。由于当前加载器尚未对在线旋转路径完成六任务部署验证，该结果不进入主表；它至少说明在本模型与 W3A16 路径中，QuaRot 不是自动增益模块。

## 6. 讨论

### 6.1 方法创新在哪里

DPRQ 不是把 clipping 系数或 scale 换一组超参数，也不是在 AutoRound 后附加一个经验 rerank。它改变了优化对象：

- 候选训练的可行域由连续参数距离改为真实部署权重位移；
- 局部更新不再被视为最终决策，而是完整模型中的离散反事实动作；
- 安全性不由单一 NLL 表示，而由 NLL、教师 margin 与高置信翻转的 Pareto 门禁共同定义；
- 深层模型把候选发现与最终认证置于互斥数据上，并允许输出空集锚点。

这些设计共同解释了为什么一个整体很差的候选仍能产生更好的最终模型，也解释了为什么 Qwen3-32B 不能直接沿用 4B/8B 的全块更新。

### 6.2 为什么现在仍不能声称领域 SOTA

Qwen3-14B 与 Llama-3.1-8B 上，TesseraQ 在同一有效平均位宽档同时优于 DPRQ 的 PPL 与六任务平均；Qwen3-32B 上 OmniQuant 则取得更低 PPL、但任务平均略低。Qwen3-32B TesseraQ、VQRound、D²Quant 和 Llama-3.1-70B 尚未完成统一协议复现。因此，当前最强且可守住的结论是：DPRQ 在多个模型上改进 AutoRound，并在已复现的 Qwen3-4B/8B/14B 上超过 OmniQuant；它不是所有模型、所有候选生成器上的绝对前沿。

### 6.3 下一步实验

最终投稿前需要补齐：

1. 将 Qwen3-14B TesseraQ 作为 DPRQ 强锚点；先统一 packed/fake-dequantized 拓扑，再做合法的条件块认证；
2. Qwen3-32B TesseraQ/VQRound；
3. Llama-3.1-70B，最后执行，并继续保持单 GPU 实验和相同平均位宽审计；
4. 固定检查点逐样本 paired bootstrap，而不是种子消融；
5. 真实低比特 kernel 的显存、prefill/decode 吞吐与延迟。

## 7. 局限性

DPRQ 的经验门禁保证只覆盖认证集，不构成 test PPL 或下游任务的单调性定理；Qwen3-8B 与 32B 的轻微测试回退已经证明这一边界。当前前向/反向扫描是两个预承诺顺序，不求解指数规模的全局最优块子集。方法需要两个父检查点，离线成本高于单次 PTQ。Qwen3-14B 与 Llama-3.1-8B 上 TesseraQ 双指标领先，Qwen3-32B 上 OmniQuant 取得更低 PPL，说明当前候选生成器仍不是前沿。Qwen3-32B TesseraQ、VQRound、D²Quant 和 Llama-3.1-70B 尚未完成统一复现。本文也未给出真实低比特 kernel 的吞吐测量；平均位宽相同只证明存储预算可比，不自动证明端到端速度相同。

## 8. 结论

本文首先给出一个独立于方法的跨规模现象：逐块优化得到的完整候选在五个模型上的双指标胜率为 0/5，但少量候选块仍能在完整模型上下文中产生正价值。由此，低比特 PTQ 的核心对象不应只是局部重构误差，而应是离散块更新在当前部署模型中的条件价值。DPRQ 是这一观察的最小自然干预：真实量化权重投影限制单块位移，NLL、教师 margin 和高置信翻转认证条件替换，互斥筛选—认证与空集回退处理深层模型。

在相同 W3A16/G128 部署格式下，DPRQ 在 Qwen3-4B、Qwen3-14B 与 Llama-3.1-8B 上同时改善完整预算 AutoRound 的 PPL 与六任务宏平均，在 Qwen3-8B 上取得更低 PPL和基本持平的准确率，在 Qwen3-32B 上将严重有害的全块候选恢复到锚点邻域。DPRQ 在 Qwen3-4B/8B/14B 上超过同位宽 OmniQuant，并在 14B/32B 上优于 GPTQModel-v7；但 Qwen3-14B 与 Llama-3.1-8B TesseraQ 双指标更强，32B OmniQuant 的 PPL 也更低。

这些结果支持的主张不是“一个新的局部损失普遍刷新量化 SOTA”，而是：部署态位移与传播风险必须成为低比特量化算法的一等对象。强候选生成器决定可达到的上限，风险认证决定这些局部改动能否安全组成一个可部署模型。

## 参考文献

[1] Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers. ICLR, 2023.

[2] Lin, J., Tang, J., Tang, H., et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys, 2024.

[3] Shao, W., Chen, M., Zhang, Z., et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. ICLR, 2024.

[4] Cheng, W., Zhang, W., Shen, H., et al. AutoRound: Optimizing Weight Rounding via Sign Gradient Descent for the Quantization of Large Language Models. 2023.

[5] Li, Y. and Panda, P. TesseraQ: Ultra Low-Bit LLM Post-Training Quantization with Block Reconstruction. arXiv:2410.19103, 2024.

[6] Ashkboos, S., Mohtashami, A., Croci, M. L., et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. NeurIPS, 2024.

[7] Liu, Z., Zhao, C., Fedorov, I., et al. SpinQuant: LLM Quantization with Learned Rotations. ICLR, 2025.

[8] Zhou, Y., Chen, Q., Benini, L., Sun, G., and Li, Y. Revisiting Adaptive Rounding with Vectorized Reparameterization for LLM Quantization. arXiv:2602.02151, 2026.

[9] Yan, X., Bao, C., Li, Z., et al. D²Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs. arXiv:2602.02546, 2026.

[10] Lee, J., Lee, S., Kim, J., et al. ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training. arXiv:2606.15682, 2026.

[11] Counathe, V., Athiwaratkun, B., De Sa, C., and Zhang, T. QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction. arXiv:2608.13966, 2026.
