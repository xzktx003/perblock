# 量化块没有固有价值：交互感知的低比特部署风险认证

## 摘要

权重量化缓解大语言模型解码时的容量与带宽压力，但主流后训练量化把层或块视为可独立优化的对象。我们发现，量化块不存在与上下文无关的固有价值：Qwen3-4B/8B/14B/32B 中，同一块在浅到深与深到浅组合下分别有 3/36、2/36、4/40 和 2/7 次 NLL 边际值符号翻转。更极端地，Llama 3 70B 上局部重构损失下降，完整模型 PPL 却从 RTN 的 9.26 恶化至 6201.41。局部误差更小既不定义块价值，也不保证局部动作可加。

由此，我们提出条件交互风险选择（CIRS）。它以强 packed W3 为锚点，用单块与成对完整模型反事实拟合离散二阶集合风险；候选按集合基数分层接受精确校验，控制高阶截断偏差；冻结提案再在互斥数据上接受 NLL、教师 margin 与高置信翻转认证。风险容差由随 token 数收缩的条件 Hoeffding—Azuma 分辨率给出。最终仍是标准 packed W3，不增加推理参数、动态路由或运行时计算。

在各自与强锚点相同的实际平均位宽下，CIRS 连续扩展三个 Qwen3 尺度的已测 Pareto 前沿：4B 达到 11.7515 PPL/66.1725%，同时优于 AutoRound；8B 以 11.0409 获得最低 PPL，宏平均为 68.8252%；14B 以 9.5417 获得最低 PPL，宏平均为 72.2141%。后两者分别以 0.159 和 0.235 个百分点的准确率代价推进低 PPL 端，因而不是双指标统治。SliderQuant 在统一 4B 协议下为 12.4423/63.9054%，D²Quant 发生数值崩溃。本文不声称普适 W3 SOTA。

**关键词：** 大语言模型量化；后训练量化；条件交互；风险认证；部署态；有效平均位宽。

## 1. 引言

![Figure 1：同一量化块的条件价值会随已接受集合改变符号](../img/conditional_value_reversal_v16.svg)

Figure 1 是本文方法的直接动机。若块价值是固有标量，正向与反向组合得到的边际 NLL 改善应保持同号；实际四个 Qwen3 尺度均出现符号翻转，4B 与 32B 还发生最终门禁决定翻转。因此问题不是“找到更好的固定层分数”，而是显式建模块之间的终端交互，并对组合后的完整模型做独立认证。

大语言模型自回归生成时需要反复从显存读取权重。对于 batch 较小的解码阶段，模型容量和权重带宽往往比峰值算力更早成为资源墙。权重量化把 BF16/FP16 权重映射到低比特整数或浮点表示，在不改变网络深度和宽度的前提下减少模型存储与权重搬运。GPTQ、AWQ、OmniQuant、AutoRound 与 TesseraQ 分别通过二阶误差补偿、显著通道保护、等价变换、舍入优化和块重构推进了后训练量化。

这些方法虽然优化细节不同，却常共享一个决策假设：如果某一层或某一块在校准激活上的重构误差更小，就应当把该局部更新写入最终模型。这个假设把“优化代理”和“部署决策”视为同一问题。设冻结权重为 $W$，量化器参数为 $\phi$，真实部署权重为

\[
\widehat W(\phi)=Q_{\phi}(W),
\]

其中 $Q_\phi$ 同时包含截断、尺度、整数映射、舍入、序列化与反量化。连续参数的小变化可能跨越离散码边界；更重要的是，前层扰动会改变后续所有块看到的输入分布。因而，一个块的价值不只由该块自身的重构误差决定，还取决于它位于哪一深度、当前模型已经接受了哪些其他块，以及误差如何经过下游 Jacobian 放大、抵消或改变决策边界。

![Figure 2：Llama 3 70B 上局部代理改善与完整部署崩溃](../img/figure1_llama70b_proxy_failure_v15.svg)

Figure 2 给出本文最强的失效实例。在 Meta Llama 3 70B、对称 W3/G128 和 Pile 128×2048 下，未修改 AutoRound API 把第 0 块重构损失从 0.000512 降至 0.000001、第 79 块从 0.063772 降至 0.034379，完整 WikiText-2 PPL 却达到 6201.41。相同 pack/load 链路的纯 RTN 为 9.26，完整预算 GPTQModel-v7 为 7.56；四种真实线性层形状的 pack/dequant 相对 $L_2$ 误差仅为 $3.36\times10^{-4}$—$3.42\times10^{-4}$。模型固有不可量化、W3 位布局损坏和仓库审计 hook 因而均被排除，剩余证据指向局部学习轨迹跨过了完整模型的部署悬崖。

![Figure 3：五个较小模型的逐块优化与完整部署行为错位](../img/dprq_failure_phenomenon_v13.svg)

这并非单模型异常。Figure 3 显示，由逐块优化产生的完整候选在 Qwen3-4B/8B/14B/32B 和 Llama-3.1-8B 上双指标胜率为 0/5。Qwen3-14B 的完整候选使 PPL 恶化 1.27%、宏平均下降 0.16 个百分点，但其中第 10 块单独写回锚点时反而同时改善两项指标。Qwen3-32B 更极端：完整候选使 PPL 恶化 18.87%、宏平均下降 4.78 个百分点；64 个候选块中只有 7 个进入独立短名单，最终仅 1 个通过严格认证。候选生成器并非完全无效；真正错误的是把所有局部更新当作同质、独立、可加的收益。

我们还检验了一个更直接的解释：也许失败仅来自训练态量化参数没有被精确写入部署格式。固定所有 W3 code 和 zero-point 后，我们把 Qwen3-14B 每组 scale 替换为其在 FP16 部署网格上的精确最小二乘点。该操作将部署 QDQ SSE 从 132.03 降至 5.38，但 PPL 从 9.563720 变为 9.563826，六任务宏平均仅从 72.3615% 变为 72.4493%。这个结果非常重要：部署数值闭合是正确实现的必要条件，却不是完整模型质量的充分条件。继续发明更复杂的局部 loss，无法回答局部动作能否安全组成最终模型。

Figure 1 将上述失效推进一步：同一块在不同已接受集合下会改变 NLL 边际值符号。我们保留已经很强的同拓扑量化锚点，并先由部署态位移约束控制候选动作。CIRS 随后用单块和成对完整模型反事实构造离散二阶集合风险，以 $O(L^2)$ 查询近似指数组合；按集合基数分层精确校验控制高阶截断偏差；最终用随有效 token 数收缩的有限样本分辨率认证唯一冻结提案。该方法直接回答条件价值翻转，而不是增加新的局部 loss。

这一方法并非只在最小模型上产生偶然收益。在同一实际位宽下，CIRS 在 4B 推进准确率端，在 8B 与 14B 推进低 PPL 端：三者分别得到 11.7515/66.1725%、11.0409/68.8252% 和 9.5417/72.2141%。4B 同时优于 AutoRound；8B 与 14B 则牺牲 0.159/0.235 个百分点宏平均换取最低 PPL。前沿移动方向随尺度与父 checkpoint 改变，正是“块价值依赖集合上下文”而非固定层分数的外部验证。

本文研究的资源对象是相同存储预算下的模型质量，而不是未经测量的 kernel 加速。最终 CIRS/DPRQ 模型只保留一个标准 packed W3 checkpoint，与参考模型使用相同的整数码、group scale/zero-point 布局与推理算子；额外推理参数、路由分支和 token 级计算均为零。由于本文没有提供 native W3 kernel 的吞吐测试，我们不把平均位宽相同自动解释为端到端延迟相同。

公平比较必须使用端到端平均位宽，而不是只写“W3”。embedding、lm head、norm、group scale、zero-point、`g_idx` 与 INT32 打包对齐都会进入最终 payload。Qwen3-4B/8B/14B/32B 的主方法实际平均位宽分别为 4.3918、5.1018、4.5027 和 3.7590 bit/parameter；Llama 3 70B 的 GPTQ/DPRQ 为 3.5343 bit/parameter。差异来自未量化 BF16 参数占比与标准打包元数据，而不是把 W3 矩阵偷偷换成更高位宽。

本文贡献如下：

1. 我们揭示并跨两个模型族、4B—70B 验证“局部代理—完整部署行为错位”：70B 上局部重构 loss 下降而 PPL 恶化三个数量级；五个较小模型的完整候选双指标胜率为 0/5，但条件有益块稀疏存在。
2. 我们通过 pack/dequant、纯 RTN、未修改 API 与固定码配对四类反事实排除实现损坏和部署网格误差；即使 14B 局部部署 SSE 降低 95.92%，PPL 仍基本不变。
3. 我们提出 DPRQ：同拓扑强锚点、真实部署权重位移约束、完整模型三目标条件认证、互斥筛选—认证和空集回退共同组成零推理开销的离线模型选择方法。
4. 我们揭示条件价值符号翻转，并提出 CIRS 的离散二阶交互、基数分层精确校验与有限分辨率风险门；三者分别对应不可加性、高阶截断偏差与有限样本误判。
5. 我们在六个模型上报告 PPL-2048、六项任务或预注册熔断、实际平均位宽与离线预算；CIRS 在 4B/8B/14B 三个尺度均扩展已测同位宽 Pareto 前沿，并补充 D²Quant 与 SliderQuant 的统一 4B 协议负结果。

## 2. 相关工作

SliderQuant 用跨层滑动窗口与渐进量化比例联合恢复相邻块，是近期训练型 PTQ 的强候选生成路线；D²Quant 则按投影类型分解权重量化难度。二者仍以产生更好的量化候选为目标。CIRS 研究与候选优化正交的集合决策问题：同一候选块的终端价值为何随已接受集合改变，以及如何在冻结部署格式下认证组合。第 5 节在统一 Qwen3-4B W3 协议下复现二者，而不把其模块拼接成本文创新。

### 2.1 标量权重后训练量化

GPTQ 使用近似 Hessian 在顺序量化权重列时补偿未量化列；AWQ 根据激活统计保护显著通道；OmniQuant 联合学习截断范围与等价变换；AutoRound 用符号梯度优化舍入与截断。这些方法代表了经典二阶、显著性和可学习舍入三条主要路线。本文不把 GPTQ 当作唯一强对手：四个 Qwen3 尺度都使用 128×2048 完整校准预算重新运行 GPTQModel-v7，并同时比较公开 OmniQuant、完整预算 AutoRound 与更高预算 TesseraQ。

### 2.2 块重构与轻量训练

TesseraQ 通过渐进硬化的自适应舍入与 scale 优化提高 INT2/3/4 块重构质量。VQRound 以向量化重参数方式对舍入状态进行轻量端到端优化。它们说明更充分的候选训练可以提高可达到的质量上限。DPRQ 研究的是一个正交问题：给定两份同格式量化解，局部候选块是否能安全进入当前完整模型。14B 与 Llama-8B 上 TesseraQ 仍优于 DPRQ，说明候选质量与条件认证是两个互补维度，而不是用认证替代更强优化器。

### 2.3 等价变换、旋转与激活修正

QuaRot 用函数等价旋转分散离群值，SpinQuant 进一步学习旋转。D²Quant、FOCUS、BATQuant 与 CAT-Q 分别针对 down-projection、FP4 block scale、MXFP4 变换和三值量化空间设计表示修正。这些方法改变“什么量化表示更容易优化”；DPRQ 保持整数 W3 拓扑与运行时格式不变，关注“一个已经生成的局部解是否应写入完整部署模型”。

### 2.4 训练型低比特方法

ReQAT 和 QUASAR 使用更大数据、更多可训练权重或量化感知训练降低极低位宽损失下界。这些方法适合回答绝对能力上限，但其训练 token、可训练参数和数值格式与本文 quantizer-only W3 PTQ 不同。本文将它们作为邻近方向讨论，不把其论文数字直接混入同协议主表，也不声称跨训练预算或跨数值格式 SOTA。

### 2.5 模型组合与验证选择

层替换、模型融合和动态路由常使用独立层分数，或在推理时保留多个分支。DPRQ 每次替换都在当前完整量化模型中重新评估；CIRS 进一步显式测量块对交互并搜索集合。两者最终都只输出单一 checkpoint。筛选集只发现候选，互斥认证集决定最终组合，测试集始终在模型冻结后打开。

## 3. 方法

![Figure 4：CIRS 从条件交互测量到有限分辨率认证](../img/cirs_overview_v17.svg)

### 3.1 问题定义

考虑由 $L$ 个 Transformer 块组成的模型。一个强 PTQ 配方得到锚点块 $\{B_l^A\}_{l=1}^L$，另一份同拓扑量化运行得到候选块 $\{B_l^C\}_{l=1}^L$。二者具有相同整数位宽与 group size，并可无损转换到锚点的标准推理格式；若不满足该条件则不允许组合。全精度模型只用于候选生成和可选的决策参考，不是最终部署必须常驻的第三份模型。对于选择集合 $S\subseteq\{1,\ldots,L\}$，完整量化模型为

\[
M(S)=\{B_l^C:l\in S\}\cup\{B_l^A:l\notin S\}.
\]

CIRS 不假设 $M(\{1,\ldots,L\})$ 优于 $M(\varnothing)$。它寻找一个在 held-out 完整模型风险上可接受的集合 $S$；若不存在安全替换，则输出 $S=\varnothing$。DPRQ 是只做顺序一阶条件扫描的特例与强基线。

### 3.2 为什么独立块分数不成立

记第 $l$ 个量化块的局部部署误差为 $e_l$。在残差网络的一阶近似下，终端隐藏状态扰动为

\[
\Delta h_L\approx\sum_{l=1}^{L}J_{l\rightarrow L}e_l,
\]

其中 $J_{l\rightarrow L}$ 是从第 $l$ 块输出到模型末端的下游 Jacobian。局部 MSE 控制 $\|e_l\|$，却不控制传播增益 $\|J_{l\rightarrow L}\|$，也不描述不同误差在终端空间中的相消或相长。

更直接地，定义候选块 $l$ 在已接受集合 $S$ 下的条件边际价值

\[
v_l(S)=R(M(S))-R(M(S\cup\{l\})),
\]

其中 $R$ 是完整模型风险。独立层排序隐含假设 $v_l(S)\approx v_l(\varnothing)$，甚至假设 $v_l(S)>0$ 可以逐块相加。Figure 3 的 0/5 完整候选胜率和稀疏通过块否定了这个假设；Figure 2 进一步表明，即使 $v_l(\varnothing)$ 的 NLL 分量为正，决策风险分量也可能显著为负。CIRS 因而直接建模集合条件交互，而不是预测全局固定块分数。

### 3.3 真实部署权重空间的位移约束

对于冻结全精度权重 $W_l$，参考模型与候选模型的部署态权重为

\[
\widehat W_l^A=Q_{\phi_l^A}(W_l),\qquad
\widehat W_l^C=Q_{\phi_l^C}(W_l).
\]

定义参考量化误差与候选相对位移

\[
E_l^A=\widehat W_l^A-W_l,\qquad
D_l=\widehat W_l^C-\widehat W_l^A.
\]

候选更新必须满足

\[
r_l=\frac{\|D_l\|_F^2}{\|E_l^A\|_F^2+\epsilon}\leq\delta_l.
\]

这个约束直接在反量化后的真实部署权重上计算，因此 code 翻转、截断变化和 scale 变化被统一计入，而不是只约束 rounding logit 或其他连续内部参数。由三角不等式可得

\[
\|W_l-\widehat W_l^C\|_F
\leq(1+\sqrt{\delta_l})\|E_l^A\|_F.
\]

若块输入协方差 $\Sigma_l$ 的最大特征值不超过 $\rho_l$，则候选相对参考模型的局部响应漂移满足

\[
\mathbb E\|D_lx_l\|_2^2
\leq\rho_l\delta_l\|E_l^A\|_F^2.
\]

该界只防止候选在离散部署空间任意远离强锚点，不保证最终 PPL 或任务准确率改善；70B 的 169.21 PPL 正是“可信域必要但不充分”的反例，终端质量仍须由完整模型认证。

### 3.4 完整模型风险向量

在 held-out 前缀上，对模型 $M$ 定义三类风险。

平均 token 负对数似然为

\[
R_{\mathrm{nll}}(M)=-\frac{1}{|\mathcal D|}
\sum_{(x,y)\in\mathcal D}\log p_M(y\mid x).
\]

令固定决策参考模型 $M^{\mathrm d}$ 在位置 $t$ 的 top-1 token 为 $a_t$，其 top-1 与次优 token 的 margin 为 $m_t^{\mathrm d}$，量化模型对同一 token 的 margin 为 $m_t^M$。$M^{\mathrm d}$ 可以是全精度教师；在单卡无法同时容纳 70B 全精度模型与两个量化父模型时，也可以是冻结强锚点。截断 margin 违例为

\[
R_{\mathrm{margin}}(M)=\frac{1}{T}\sum_t
\min\{\gamma,\max(0,m_t^{\mathrm d}-m_t^M)\}.
\]

高置信 top-1 翻转率为

\[
R_{\mathrm{flip}}(M)=\frac{1}{T_\eta}\sum_t
\mathbf 1[m_t^{\mathrm d}\geq\eta]
\mathbf 1[\arg\max p_M(\cdot\mid x_{\leq t})\neq a_t].
\]

其中 $T_\eta=\sum_t\mathbf 1[m_t^{\mathrm d}\geq\eta]$。固定样本规模的顺序扫描比较翻转数，跨样本规模认证统一比较翻转率。

NLL 衡量平均语言建模质量；margin 覆盖尚未发生 top-1 改变、但已经靠近决策边界的位置；flip 专门保护参考模型高置信位置上的离散错误。全精度参考回答“是否保持原始能力”，锚点参考回答“是否破坏已部署强解”；二者保护对象不同，不能混写。三类风险共同避免把一个连续代理当作全部行为。

### 3.5 条件交互风险选择

令 $R_k(S)$ 表示选择集合 $S$ 后第 $k$ 类完整模型风险，并记单块增量 $\Delta_i^k=R_k(\{i\})-R_k(\varnothing)$。固定层分数隐含集合风险可加；CIRS 显式测量离散混合差分

\[
I^k_{ij}=R_k(\{i,j\})-R_k(\{i\})-R_k(\{j\})+R_k(\varnothing).
\]

若 $I^{\mathrm{nll}}_{ij}<0$，两个单块动作的联合 NLL 风险低于独立增量之和，表现为互补性。由全部单块和短名单块对拟合二阶离散展开

\[
\widehat R_k(S)=R_k(\varnothing)+\sum_{i\in S}\Delta_i^k+
\sum_{i<j,\,i,j\in S}I^k_{ij}.
\]

CIRS 在三类预测风险可行的集合上执行 beam search。它把指数枚举替换为 $O(L^2)$ 次完整模型测量与受控组合搜索；这里的二阶结构来自可观测的离散混合差分，而不是把连续 Hessian 直接套到块索引上。

### 3.6 基数分层精确校验

二阶展开忽略三阶及更高阶交互，其截断误差通常随 $|S|$ 增长。若把所有预测集合全局排序，大集合会因累积负二阶项获得系统性优势。CIRS 先在每个集合基数内排序，再按基数轮转分配有限的精确完整模型校验预算。只有精确风险同时满足三目标门的集合才保留，其中 NLL 最低者成为唯一冻结提案。该步骤不声称消除高阶项，而是防止二阶模型在最易失真的单一基数上耗尽验证预算。

### 3.7 有限样本风险分辨率

严格要求两个经验决策风险差不大于零不随样本数缩放，也会把统计上不可分辨的微小变化当作确定退化。对同一 token 上的配对 margin 违例差 $Z_m\in[-\gamma,\gamma]$ 和 flip 指示差 $Z_f\in[-1,1]$，条件 Hoeffding—Azuma 分辨率为

\[
\epsilon(b,n,\delta)=b\sqrt{2\log(1/\delta)/n}.
\]

该界可作用于沿自回归前缀形成的有界适应过程：若 $\mu_t=\mathbb E[Z_t\mid\mathcal F_{t-1}]$，则以至少 $1-\delta$ 的概率，平均条件期望不超过经验均值加 $\epsilon$。总失败概率 0.05 在 margin 与 flip 两类风险之间作 union bound。只有认证 NLL 改善，且两类经验回退分别低于 $\epsilon(\gamma,n,0.025)$ 与 $\epsilon(1,n_f,0.025)$ 时接受。它只控制当前认证流的有限分辨率，不是任意测试分布上的绝对无回退定理。

**命题 1（分辨率有界认证）。** 对 $j\in\{\mathrm{margin},\mathrm{flip}\}$，令 $\widehat\Delta_j$ 为提案相对锚点的经验回退，$\epsilon_j$ 为相应半径。若两类配对差构成上述有界适应过程，且 CIRS 接受 $\widehat\Delta_j\leq\epsilon_j$，则以至少 95% 的联合概率，二者在该认证流上的平均条件期望回退同时满足

\[
\Delta_j^{\mathrm{cond}}\leq\widehat\Delta_j+\epsilon_j\leq2\epsilon_j.
\]

证明直接来自两次单侧条件 Hoeffding—Azuma 界和 union bound。该命题允许分辨率内的小回退，因而比“总体无回退”弱；它明确量化了被接受风险的最坏上界，并随有效样本数按 $O(n^{-1/2})$ 收缩。

### 3.8 一阶特例：DPRQ 顺序条件认证

DPRQ 不显式拟合块对交互，而是沿两个预承诺顺序逐步重新测量条件价值，可视为 CIRS 的一阶贪心特例。

给定预先固定的遍历顺序 $\pi$，从 $M_0=M(\varnothing)$ 开始。第 $t$ 步令 $l=\pi_t$，构造只替换该块的完整模型反事实

\[
\widetilde M_t=M_{t-1}\oplus B_l^C.
\]

仅当

\[
R_{\mathrm{nll}}(\widetilde M_t)
\leq R_{\mathrm{nll}}(M_{t-1})-\tau,
\]

\[
R_{\mathrm{margin}}(\widetilde M_t)
\leq R_{\mathrm{margin}}(M_{t-1}),
\qquad
R_{\mathrm{flip}}(\widetilde M_t)
\leq R_{\mathrm{flip}}(M_{t-1})
\]

同时成立时才接受替换。我们在测试前预先承诺浅到深和深到浅两个方向，并以认证 NLL 选择方向。由于每一步都以当前完整模型为条件，同一块在不同 $S$ 下可以得到不同决策。

对固定认证样本和固定遍历方向，上述门禁立即给出经验风险单调性：

\[
R_k(M_L)\leq R_k(M_0),
\quad k\in\{\mathrm{nll},\mathrm{margin},\mathrm{flip}\},
\]

且认证 NLL 至少下降 $|S|\tau$。若 $S=\varnothing$，合成器复制锚点全部 packed tensor，因此输出在函数和物理载荷上都与锚点相同；70B 的 PPL、六任务和位宽逐值相等验证了这一 identity fallback。这只是认证集上的确定性性质，不是测试泛化定理；Qwen3-8B 与 32B 的轻微测试回退正是该边界的实证展示。

### 3.9 数据隔离与冻结提案

对深层模型，重复在同一小验证集上发现候选并确认候选会造成选择偏差。我们把 held-out 数据划分为互斥的 $\mathcal D_{\mathrm{screen}}$ 与 $\mathcal D_{\mathrm{cert}}$：

1. 在 $\mathcal D_{\mathrm{screen}}$ 上完成单块/块对测量、二阶搜索和基数分层精确校验；
2. 从精确安全集合中只冻结一个 CIRS 提案，不再根据 $\mathcal D_{\mathrm{cert}}$ 搜索集合；
3. 只在从未参与搜索的 $\mathcal D_{\mathrm{cert}}$ 上应用有限分辨率门；若提案为空或认证失败，则返回锚点。

作为一阶对照，DPRQ 对独立短名单执行两个预承诺顺序并以认证 NLL 选择方向，因此承担比 CIRS 单提案门更高的认证选择负担。DPRQ 在 Qwen3-32B 中把 64 个块缩减为 7 个并最终只接受 1 个；Llama 3 70B 的 80 个块中虽有 45 个降低筛选 NLL，但没有一个同时满足决策风险门。CIRS 则有意在打开认证集前消除方向或集合选择。

### 3.10 实现审计：固定码部署闭合

学习型量化器可能在 BF16/FP32 中保存连续 scale，而运行时只存 FP16。对于固定 code $c_i$ 和 zero-point $z$，部署误差关于 scale 的精确最优解为

\[
s^*=\frac{\sum_i(c_i-z)w_i}{\sum_i(c_i-z)^2}.
\]

由于目标可写成 $A(s-s^*)^2+C$，将 $s^*$ 映射到最近正 FP16 数即可得到部署网格上的离散最优 scale。我们在 Qwen3-4B/8B/14B/32B 上观察到，该步骤稳定消除 95.64%—96.03% 的 metadata-to-deployment QDQ SSE。

![Figure 5：优化态 scale 与真实 FP16 部署网格的跨规模失配](../img/figure1_deployment_grid_mismatch_v15.svg)

但 14B 固定码配对实验表明，这一巨大局部 SSE 修复只带来 +0.0878 个百分点宏平均，PPL 基本不变。因而固定码投影在本文中承担两项职责：保证 checkpoint 是该固定码解在运行时网格上的最优表示；提供一个反证，说明局部数值指标不能替代完整模型风险。它不是 DPRQ 质量收益的单独来源。

### 3.11 部署形式与复杂度

候选生成需要参考 checkpoint 与候选 checkpoint；认证阶段不训练参数，只执行完整模型前向。CIRS 测量全部单块及短名单块对，完整模型查询为 $O(L^2)$；搜索本身不增加模型前向。接受块离线写入参考模型后，未采用的候选 checkpoint 可以删除。若两个父 checkpoint 的逻辑 W3 相同但 `qzeros` 存储约定不同，组合器先解包到真实零点，再按锚点格式重打包，并逐张量验证反量化零点不变；否则拒绝组合。最终模型保持原有 W3 code、scale/zero-point 拓扑和推理算子，额外推理参数、动态分支和运行时模型数量均为零。离线代价来自第二份候选、块对测量与认证，本文在实验中单独报告。

## 4. 实验设置

### 4.1 研究问题

实验按“现象—机制—方法—Pareto—边界”回答五个问题：

1. 局部优化与完整部署行为错位是否跨模型和规模稳定？
2. 大幅降低局部部署误差是否足以改善完整模型质量？
3. 完整模型风险向量能否识别并抑制有害块组合？
4. 在相同或接近的实际平均位宽下，CIRS/DPRQ 与 GPTQ、OmniQuant、AutoRound、TesseraQ、SliderQuant 形成怎样的前沿？
5. 高压缩率、大模型、公开强候选和前置旋转上的失败边界在哪里？

### 4.2 模型、数据和评测

模型包括 Qwen3-4B-Instruct-2507、Qwen3-8B、Qwen3-14B、Qwen3-32B、Llama-3.1-8B-Instruct 与 Meta Llama 3 70B。所有模型在运行前读取 config 与 safetensors 元数据，验证家族、层数、隐藏维度和参数规模；70B 检查点实测为 70.5537B 参数、80 个 Transformer 块，而不是 Llama-3.1-70B。

完整预算 GPTQModel-v7 与 AutoRound 使用 Pile-10k 的 128×2048 校准窗口。GPTQ 启用 activation order、true sequential 和 static groups；AutoRound 每块 200 次更新。Qwen3 OmniQuant 使用公开 LightCompress 配方、128×2048 校准序列和 20 epochs。TesseraQ 使用 C4 256×2048、10 个硬化阶段、每阶段 250 次更新。不同公开方法的推荐语料和更新预算并不完全相同，因此本文分别报告最终质量、实际位宽和离线预算，不把“相同位宽”误写成“相同训练成本”。

DPRQ 的候选发现只使用 WikiText-2 validation。4B、8B、14B 使用 32 个长度 2048 的验证片段；32B 与 70B 用前 8 个片段筛选、后 24 个互斥片段认证。CIRS 在 4B/8B/14B 均使用相同的 8+24 互斥协议：前 8 个片段分别测量 36/36/40 个单块、630/630/780 个块对，并执行 36 次基数分层精确校验；后 24 个片段只裁决各尺度唯一的冻结提案。70B 使用冻结 GPTQ 锚点的 top-2 决策作为参考，因为单张 A100 无法同时常驻 BF16 70B 教师和两份量化父模型。测试模型冻结后，PPL 在 WikiText-2 raw test 上以 sequence length 2048 评测。六项零样本任务为 ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA 与 WinoGrande；ARC-C、ARC-E、HellaSwag 报告 acc_norm，其余报告 acc，宏平均为未加权平均。70B 对 PPL 超过 100 的候选执行预注册熔断；只有最终认证模型进入六任务。

本文不做随机种子消融。固定 seed 只定义唯一配置；小幅任务差异如实报告，不把低于抽样误差的变化写成显著提升。

### 4.3 端到端平均位宽

令 $N_q$ 为 W3 量化参数数，$N_{fp}$ 为保留 BF16 的参数数，$G$ 为 group 数，则算法位宽成本为

\[
B=3N_q+16G+b_zG+16N_{fp}+B_{\mathrm{extra}},
\]

其中对称量化 $b_z=0$，非对称量化 $b_z=3$。实际 packed 位宽进一步直接枚举 safetensors 中 BF16/F16/I32 tensor，包含 `qzeros`、`g_idx` 和物理对齐。有效平均位宽定义为 $B/(N_q+N_{fp})$。

GPTQ 在 4B/8B 的实际平均位宽分别为 4.3994 和 5.1070，比其他主方法只高 0.1736% 和 0.1016%；14B/32B 的差异也小于 0.1%。70B 的 GPTQ/DPRQ 为 3.534268 bit/parameter，AutoRound/RTN 为 3.531444，差异仅 0.0799%。因此这些比较都处于同一实际位宽邻域。

为排除“DPRQ 只是 BF16 fake-quant 评测”这一混淆，我们将测试前冻结的 4B/8B 集合独立重物化为标准 packed checkpoint。实际位宽分别为 4.391757 与 5.101838 bit；重载 PPL 11.6873/11.1429 及六任务逐项分数都和原评测完全一致。因此下表 DPRQ 的“实际”标签来自自身 payload 审计，不是借用锚点位宽。

## 5. 实验结果

### 5.1 同逻辑 W3 位宽邻域主结果

| 模型 | 方法 | 平均 bit | WikiText-2 PPL↓ | 六任务平均↑ | 位宽口径 |
|---|---|---:|---:|---:|---|
| Qwen3-4B | 完整预算 GPTQModel-v7 | 4.3994 | 12.4567 | 63.8044% | 实际 |
|  | OmniQuant | 4.3918 | 12.3398 | 63.4865% | 等价 |
|  | AutoRound | 4.3918 | 12.0977 | 65.1302% | 实际 |
|  | TesseraQ + 部署闭合 | 4.3918 | 12.1110 | 65.4357% | 实际 |
|  | SliderQuant | 4.3918 | 12.4423 | 63.9054% | 等价 |
|  | **DPRQ** | 4.3918 | **11.6873** | 65.4501% | 实际 |
|  | **CIRS** | 4.3918 | 11.7515 | **66.1725%** | 实际 |
| Qwen3-8B | 完整预算 GPTQModel-v7 | 5.1070 | 11.6319 | 64.8856% | 实际 |
|  | OmniQuant | 5.1018 | 11.5509 | 66.1808% | 等价 |
|  | AutoRound | 5.1018 | 11.1840 | **68.9843%** | 实际 |
|  | TesseraQ + 部署闭合 | 5.1018 | 11.2908 | 67.8124% | 实际 |
|  | DPRQ | 5.1018 | 11.1429 | 68.9333% | 实际 |
|  | **CIRS** | 5.1018 | **11.0409** | 68.8252% | 实际 |
| Qwen3-14B | 完整预算 GPTQModel-v7 | 4.5069 | 9.9896 | 69.2982% | 实际 |
|  | OmniQuant | 4.5027 | 9.9267 | 71.3284% | 等价 |
|  | AutoRound | 4.5027 | 9.6736 | 72.1452% | 实际 |
|  | DPRQ | 4.5027 | 9.6636 | 72.2729% | 实际 |
|  | **TesseraQ + 部署闭合** | 4.5027 | 9.5638 | **72.4493%** | 实际 |
|  | **CIRS** | 4.5027 | **9.5417** | 72.2141% | 实际 |
| Qwen3-32B | 完整预算 GPTQModel-v7 | 3.7627 | 8.9821 | 71.0292% | 实际 |
|  | **OmniQuant** | 3.7590 | **8.2222** | 73.4863% | 等价 |
|  | TesseraQ + 部署闭合 | 3.7590 | 8.3149 | 73.5947% | 实际 |
|  | AutoRound | 3.7590 | 8.5700 | **73.7174%** | 实际 |
|  | DPRQ | 3.7590 | 8.5722 | 73.6897% | 实际 |
| Llama-3.1-8B | GPTQModel-v7 | 4.8353 | 13.9899 | 54.5020% | 实际 |
|  | AWQ | 4.8100 | 10.4617 | 67.2529% | 等价 |
|  | AutoRound | 4.8304 | 8.6835 | 62.7005% | 实际 |
|  | DPRQ | 4.8304 | 8.5241 | 65.7535% | 实际 |
|  | **TesseraQ** | 4.8304 | **8.4395** | **69.8093%** | 等价 |

![Figure 6：Qwen3 四规模同位宽质量 Pareto](../img/figure2_qwen3_pareto_v17.svg)

主结果揭示的不是一个方法在所有规模上垄断最优，而是前沿结构随规模改变。

- **Qwen3-4B：** DPRQ 与 CIRS 构成前沿：前者 PPL 最低，后者宏平均最高。CIRS 相对 AutoRound 将 PPL 降低 2.86%、宏平均提高 1.04 个百分点；相对 DPRQ 的 PPL 高 0.55%，宏平均高 0.722 个百分点，不能写成双指标统治。
- **Qwen3-8B：** CIRS、DPRQ 与 AutoRound 构成三点前沿。CIRS 在同为 5.1018 bit 时把 PPL 从 AutoRound 的 11.1840 和 DPRQ 的 11.1429 降至 11.0409，分别改善 1.28% 与 0.92%；宏平均为 68.8252%，分别低 0.159 与 0.108 个百分点。它推进低 PPL 端，但不是准确率胜出。
- **Qwen3-14B：** CIRS 与 native packed TesseraQ 构成两点前沿。CIRS 在同为 4.5027 bit 时将 PPL 从 9.5638 降至 9.5417，改善 0.231%，同时宏平均从 72.4493% 降至 72.2141%。相对 DPRQ，CIRS 的 PPL 改善 1.261%，宏平均低 0.059 个百分点。该结果再次是前沿扩展而非双指标统治。
- **Qwen3-32B：** OmniQuant、TesseraQ、AutoRound 分别占据低 PPL、中间折中和高宏平均区域。DPRQ 与 AutoRound 基本重合且略被后者支配，不能宣称 32B 提升。
- **Llama-3.1-8B：** TesseraQ 双指标领先；DPRQ 相对 AutoRound 改善 PPL 1.84%、宏平均 3.05 个百分点，但仍未达到更高预算候选的前沿。

因此，DPRQ 当前支持的是“风险控制与安全组合”主张，而不是“统一最佳候选生成器”主张。

### 5.2 条件交互与有限分辨率认证

Qwen3-4B 的 630 个块对中有 407 对（64.60%）呈负 NLL 交互。无基数控制时，二阶排序把 32 个精确名额全部给了 12-block 集合且全部违反决策风险；基数分层后，14/36 个候选同时改善三风险。冻结 6-block 提案在互斥认证集上将 NLL 降低 0.033117，margin 与 flip-rate 回退为 0.002441 与 0.000560，低于 95% 分辨率 0.049018 与 0.014377。最终实际平均位宽为 4.391757，六任务宏平均为 66.1725%。

这一机制跨尺度保持，但最优集合和前沿方向不同。8B 的 630 个块对中有 413 对负 NLL 交互，15/36 个精确候选安全；冻结集合 `{8,19,28,32}` 在认证集上改善 NLL 0.013582，最终以 11.0409 PPL、5.101838 实际 bit 推进低 PPL 前沿。14B 的 780 个块对中有 366 对负交互，11/36 个精确候选安全；冻结集合 `{0,2,32,38}` 改善认证 NLL 0.002530，最终为 9.5417 PPL、4.502705 实际 bit。三尺度的接受集合、负交互比例和前沿移动方向均不相同，支持条件价值而非通用固定层排序。

14B 还暴露了一个系统边界。首次屏蔽与认证直接加载原始父模型，因此冻结选择有效；但旧组合器把候选 `auto_round:auto_gptq` 的“真实零点减一”编码直接写入使用 `auto_round` 原值零点编码的 TesseraQ 锚点，使错误 checkpoint 的 PPL 达到 14.9469。格式桥对 28 个 `qzeros` 张量逐一完成“解包真实零点—按锚点重打包—回环等价检查”，恢复模型得到 9.5417 PPL。该修复只保证表示等价，不改变选择或优化目标；失败 checkpoint 已删除 7.752 GiB，日志和证据保留。

近期基线并未自动带来这一收益：相同 Qwen3-4B W3/G128 下，SliderQuant 训练 4.52 小时得到 12.4423 PPL 与 63.9054% 宏平均；D²Quant 的三比特求解即使仅对奇异批次启用 Moore—Penrose 回退，PPL 仍为 $2.61\times10^6$。两者只进入负结果与适用边界，不是 CIRS 的组成模块。

### 5.3 70B 极端 W3：代理反转、机制排除与安全回退

| 方法/反事实 | 更新 | 实际 bit | PPL↓ | 六任务平均↑ | 作用 |
|---|---:|---:|---:|---:|---|
| GPTQModel-v7 | 二阶顺序求解 | 3.534268 | **7.5619** | 63.2895% | 同预算强锚点 |
| AutoRound RTN | 0 step | 3.531444 | 9.2621 | — | 证明 pack/load 链路可用 |
| AutoRound 原生 API | 200 step | 3.531444 | 6201.4066 | — | 无仓库 hook 仍崩溃 |
| DPRQ 可信域候选 | 200 step | 3.534268 | 169.2125 | — | 相对原生轨迹恢复 97.27%，仍不可部署 |
| DPRQ 条件认证 | 0/80 块 | 3.534268 | **7.5619** | 63.2895% | 空集 identity fallback |

这组反事实把四个容易混淆的命题分开。第一，标准 GPTQ 和纯 RTN 的正常 PPL 说明该模型在 3.53 bit 邻域可量化。第二，四种真实线性层形状的 pack/dequant 相对 $L_2$ 误差为 $3.36\times10^{-4}$—$3.42\times10^{-4}$，说明灾难结果不是 W3 位布局整体损坏。第三，未修改 AutoRound API 仍为 6201.41，排除审计 hook；与此同时首末块局部 loss 均下降，直接构成代理方向反转。第四，部署态位移约束将 PPL 降至 169.21，证明可信域组件有效，但远未达到可部署质量，故它是必要而非充分条件。

风险筛选进一步解释为什么不能凭 validation NLL 直接选块。80 个块中有 45 个独立替换能降低筛选 NLL；改善最大的 block 1 将 NLL 从 1.652191 降至 1.516466，却造成 465 个高置信翻转、3.9788% 高置信 flip rate 和 0.482124 平均 margin violation。预注册 margin 门没有放过任何块，因此前向与反向认证的接受集合均为空。最终合成器替换 0 个 tensor，测试 PPL、六任务六个分数、算法位宽和实际位宽与 GPTQ 锚点逐值相同。70B 结果不支持精度 SOTA，而支持“检测伪改善并保证同格式回退”的规模外推主张。

### 5.4 完整候选失败与认证恢复

| 模型 | 完整候选 PPL 变化 | 完整候选宏平均变化 | DPRQ PPL 变化 | DPRQ 宏平均变化 |
|---|---:|---:|---:|---:|
| Qwen3-4B | +4.61% | −0.81 pp | **−3.39%** | **+0.32 pp** |
| Qwen3-8B | +3.26% | −0.79 pp | **−0.37%** | −0.05 pp |
| Qwen3-14B | +1.27% | −0.16 pp | **−0.10%** | **+0.13 pp** |
| Qwen3-32B | +18.87% | −4.78 pp | +0.03% | −0.03 pp |
| Llama-3.1-8B | +0.51% | +3.39 pp | **−1.84%** | **+3.05 pp** |

![Figure 7：完整候选到风险认证模型的跨尺度迁移](../img/dprq_scaling_v10.svg)

完整候选在五个模型上双指标胜率为 0/5；风险认证后，4B、14B 与 Llama-8B 获得双指标改善，8B 保留 PPL 收益并把宏平均回退压缩到 0.05 个百分点，32B 将宏平均损失从 4.78 个百分点压缩到 0.03。收益不能归因于候选整体更强，而来自对条件有益块的稀疏组合。

### 5.5 三目标风险的作用

Qwen3-8B 上，只按 validation NLL 选择得到 10.9489 PPL 和 68.8008% 宏平均；加入教师 margin 和高置信 flip 约束后，PPL 为 11.1429，宏平均为 68.9333%。三目标版本牺牲一部分 PPL 收益，却把相对 AutoRound 的宏平均回退从 0.184 压缩到 0.051 个百分点，恢复约 72.3% 的能力损失。这说明教师风险不是另一种压低 NLL 的技巧，而是为平均似然之外的决策行为提供保守边界。

Qwen3-32B 的全块候选为 10.1874 PPL、68.9358% 宏平均，远差于 AutoRound 的 8.5700 与 73.7174。筛选从 64 个块得到 7 个；严格认证最终选择单个块，得到 8.5722 PPL、73.6897% 宏平均。测试集仍有极小回退，说明认证集单调性不是分布外泛化保证。

### 5.6 固定码部署闭合的因果消融

Qwen3 四个规模中，固定码 scale 投影均消除约 96% 的 metadata-to-FP16 部署 SSE。为判断这是否直接造成质量收益，我们在 14B 上比较两个 `qweight/qzeros` 完全相同的 checkpoint：560 个离散 tensor、1,248,307,200 个元素逐元素一致，只有 95,124,302 个 FP16 scale 元素发生变化。

投影把部署 SSE 从 132.0256 降至 5.3812；PPL 却从 9.563720 变为 9.563826，宏平均从 72.3615% 变为 72.4493%。逐任务三升三降。该消融给出一个比“局部误差与下游分数相关性较低”更强的结论：即使通过受控干预几乎消除该局部误差，终端 PPL 仍不会相应改善。完整模型条件风险是不可省略的对象。

### 5.7 完整预算 GPTQ 的影响

旧 Qwen3-4B GPTQ 仅使用 16×512 校准 token。改为与 AutoRound 相同的 128×2048 预算后，PPL 从 12.9724 降至 12.4567，宏平均从 60.92% 提高到 63.80%，证明旧基线确实偏弱。即便如此，完整预算 GPTQ 在 4B 仍被 AutoRound、TesseraQ 和 DPRQ 双指标支配，在 8B 被 OmniQuant、AutoRound、TesseraQ 和 DPRQ 全部双指标支配。论文因此保留 GPTQ 作为经典二阶基线，但主要性能结论面对更强的可学习 PTQ。

### 5.8 离线预算与真实部署对象

| 方法 | 校准序列 | 每块更新/求解 | 中间 checkpoint | 最终额外推理开销 |
|---|---:|---:|---:|---:|
| GPTQModel-v7 | 128×2048 | 二阶顺序求解 | 1 | 0 |
| AutoRound | 128×2048 | 200 | 1 | 0 |
| OmniQuant | 128×2048 | 20 epochs | 1 | 0 |
| DPRQ | 2×(128×2048) | 2×200 + 认证 | 2→1 | 0 |
| TesseraQ | 256×2048 | 2500 | 1 | 0 |
| SliderQuant | 128×2048 | 20 epochs / 37 windows | 1→0 | 0 |
| CIRS（4B/8B/14B） | 8+24 validation segments | 36/36/40 singles + 630/630/780 pairs | 2→1 | 0 |

DPRQ 的离线成本高于一次 AutoRound，因为需要锚点与候选两个父 checkpoint，并执行完整模型验证前向。TesseraQ 使用更大优化预算并取得更好的 Llama-8B 准确率。本文不把预算差异当作抹去其结果的理由，而是同时披露质量、位宽和成本。Qwen3-8B CIRS 的搜索、认证与正式评测耗时 8,586 秒；14B 首次完整运行耗时 13,570 秒，格式桥恢复与重评测另耗时 6,613 秒，后者不是方法固有预算。70B GPTQ 锚点重建耗时 4 h 21 min；筛选、认证与最终六任务共耗时约 15 h 43 min。

本文删除了已完成评测且不再用于组合的 GPTQ、OmniQuant、TesseraQ fake 或对照 checkpoint，只保留正式 packed 方法 checkpoint 和可复现日志。4B/8B DPRQ 的真实 packed 复现通过后，四份旧 fake 条件 checkpoint 共删除 14,909,595,201 bytes（13.885 GiB）；SliderQuant 删除 260,440,354-byte 离线恢复参数；14B 错误格式 CIRS checkpoint 删除 7.752 GiB；70B 最终模型通过 PPL、六任务和位宽门后，删除中间 GPTQ 锚点与失败候选共约 58.09 GiB。文件删除不影响表格证据。

### 5.9 QuaRot 前置变换的负结果

按照“先做 QuaRot，再开始训练/重构”的顺序，我们在 Llama-3.1-8B 上生成旋转模型后运行 TesseraQ。QuaRot—TesseraQ 的 WikiText-2 PPL 为 9.7905，明显差于未旋转 TesseraQ 的 8.4395。当前在线旋转加载路径没有完成六任务部署验证，因此该结果不进入主表；它至少证明旋转不是可以无条件叠加的增益模块，也支持本文关于“局部或单模块改善不能脱离完整部署验证”的总体结论。

## 6. 局限性

第一，DPRQ 的经验单调性只覆盖固定认证样本，不构成测试 PPL 或下游任务的泛化定理；8B 与 32B 的轻微测试回退是明确反例。第二，前向与反向扫描只探索两个预承诺顺序，不求解指数规模的全局最优块集合。第三，方法需要两份父 checkpoint，离线成本高于单次 PTQ。第四，DPRQ 在 Qwen3-14B、Qwen3-32B 和 Llama-3.1-8B 上没有统一达到所有指标前沿；TesseraQ、OmniQuant 或 AutoRound 分别占据更优区域。70B 上没有候选块通过严格风险门，最终结果等于 GPTQ 而非超过 GPTQ。

第五，70B AutoRound 机制审计针对本地 0.12.0 版本，不能外推为更新版本、其他模型或其他位宽上的普遍失效。第六，VQRound 尚无同模型公开 W3 检查点；D²Quant 与 SliderQuant 已在本地统一协议复现，但分别出现数值崩溃与弱于当前前沿的结果。第七，不同公开实现的推荐校准语料和更新预算不完全相同；本文通过分别披露预算降低误导，但这不等于严格计算等成本。第八，CIRS 的前沿扩展证据覆盖 Qwen3-4B/8B/14B，但尚未覆盖 32B、Llama 模型族或不同校准分布；其条件 Hoeffding—Azuma 半径只控制当前认证流的有限分辨率。8B/14B 的宏平均分别回退 0.159/0.235 个百分点，明确反驳统一双指标改进。第九，本文没有 native W3 kernel 的 prefill/decode 延迟和吞吐结果。

## 7. 结论

本文从一个可证伪现象出发：70B W3 上局部重构 loss 显著下降，完整模型 PPL 却从 RTN 的 9.26 恶化到 6201.41；五个较小模型的完整候选也没有一次双指标胜出，但少量块在完整模型上下文中仍有条件正价值。严格固定码实验进一步表明，把局部部署 SSE 降低 95.92% 仍不会带来相应 PPL 改善。低比特量化的关键对象因此不是一个更精致的局部误差，而是离散局部动作在当前完整部署模型中的条件边际价值。

DPRQ 是这一观察导出的最小干预：真实部署权重空间限制候选位移，完整模型 NLL、固定参考 margin 与高置信翻转认证条件替换，互斥筛选—认证和空集回退处理深层模型的选择风险。它在三个模型上双指标改善完整预算 AutoRound，在另两个模型上把有害完整候选恢复到锚点邻域；70B 上则拒绝 45 个仅改善 NLL 而破坏决策边界的候选块，无损返回 GPTQ。所有最终模型保持相同位宽和零额外推理开销。

CIRS 进一步表明，同一块的价值会因已接受集合改变符号；离散二阶交互、基数分层校验与有限分辨率认证分别对应不可加性、高阶截断偏差和有限样本误判。在相同实际位宽下，CIRS 在 Qwen3-4B 以 66.1725% 推进准确率前沿，在 8B/14B 以 11.0409/9.5417 推进低 PPL 前沿。三尺度稳定扩展 Pareto，但移动方向不同，因而支持条件价值机制而非统一双指标 SOTA。下一步必须检验 32B、Llama 模型族与真实 W3 kernel。

## 参考文献

1. Frantar, E., et al. GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers. 2022.
2. Lin, J., et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. 2023.
3. Shao, W., et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. 2023.
4. Cheng, W., et al. AutoRound: Optimizing Weight Rounding via Sign Gradient Descent for the Quantization of Large Language Models. 2023.
5. Li, Y., and Panda, P. TesseraQ: Ultra Low-Bit LLM Post-Training Quantization with Block Reconstruction. 2024.
6. Ashkboos, S., et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. NeurIPS 2024.
7. Liu, Z., et al. SpinQuant: LLM Quantization with Learned Rotations. ICLR 2025.
8. Zhou, Y., et al. Revisiting Adaptive Rounding with Vectorized Reparameterization for LLM Quantization. 2026.
9. Yan, X., et al. D²Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs. 2026.
10. Yan, X., et al. FOCUS: FP4 Optimization via Coupled-Relaxation and Dual-Granularity Scaling. 2026.
11. Li, J.-F., et al. BATQuant: Outlier-resilient MXFP4 Quantization via Learnable Block-wise Optimization. 2026.
12. Wang, S., et al. CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs. 2026.
13. Lee, J., et al. ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training. 2026.
14. Counathe, V., et al. QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction. 2026.
15. Wang, S., et al. SliderQuant: Accurate Post-Training Quantization for LLMs. ICLR 2026.
