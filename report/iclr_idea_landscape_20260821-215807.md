# PerBlock 面向 ICLR 的创新路线调研与候选构思（2026-08-21 21:58:07 CST）

## 1. 结论先行

当前 `Band-RKL + LOQ + ALS + LALR` 方法族还不足以稳定支撑 ICLR 主会论文。问题不只是实验规模，而是中心命题仍偏“局部损失替换与层级启发式”：

1. Band-RKL 修复了非法 Top-K RKL，技术上正确，但更像必要的概率建模修复；
2. LOQ 的“中间层表示对齐、末层输出分布对齐”合理，但输出感知量化已经是成熟方向；
3. ALS 以峰度选择 MSE/Huber，属于可信的自适应部件，但单独贡献偏轻；
4. LALW 在无动量 SignSGD 下为 no-op，LALR 虽改变参数轨迹，但完整任务结果失败；
5. 双视图误差债务、接受与回滚具有专利和工程价值，但 2026 年近期工作已经覆盖跨层误差状态、顺序漂移输入、跨块回访和离散重优化，仅靠组合不足以形成清晰的 ICLR novelty gap。

本仓库仍有两个很有价值的研究资产：

- `hybrid_online_rerank`：在线生成过程中匹配逐块梯度响应轨迹，再做终局重排；当前是仓库最强非 FP 校准集方法。
- “优化目标是否真正改变优化器更新”的机制审计：已用理论、toy SignSGD 和真实 checkpoint 证明 loss-scalar LALW 无效。

建议不要继续堆部件，而是选择一个更尖锐的中心问题：

> 量化噪声沿哪些任务相关方向注入，被后续块放大多少，并最终是否跨过自回归决策边界？

围绕这个问题，最推荐的主方案是“传播感知的鲁棒伴随噪声整形”；最适合复用仓库现有数据生成代码的备选方案是“量化影响空间中的反事实实验设计”。

## 2. 近半年相关工作与创新门槛

检索时间范围为 2026-02-21 至 2026-08-21。除特别标注外，下列工作是 arXiv 预印本，不等同于已通过同行评审。

| 日期 | 工作 | 核心发现或方法 | 对本仓库的约束 |
|---|---|---|---|
| 2026-02-21 | [MoBiQuant](https://arxiv.org/abs/2602.20191) | 发现不同精度下敏感 token 会发生 outlier migration，用递归残差 bit slices 和 token router 实现 any-precision | “token 敏感度 + 动态位宽”本身已不新 |
| 2026-03-17 | [ZipCal](https://arxiv.org/abs/2603.16105) | 用 Zipf 词频与词汇多样性做模型无关校准集选择，强调校准数据覆盖 | 仅做文本多样性或数据选择不够 |
| 2026-05-07 | [SARQC](https://arxiv.org/abs/2605.05693) | 从泛化风险出发，用显著性加权的参考权重漂移正则约束 PTQ | “防止校准过拟合/权重漂移”已有直接竞争者 |
| 2026-06-09 | [PiSO](https://arxiv.org/abs/2606.10890) | 对 RTN channel-wise scale 给出分段闭式精确优化，并扩展到 group-wise 与 GPTQ | scale 搜索需要算法或理论实质，启发式调参不够 |
| 2026-07-01 | [TASA](https://arxiv.org/abs/2607.00908) | 揭示 perplexity sensitivity 与推理 sensitivity 排名近乎无关；用梯度 trace 搜索通用/任务校准混合，再做两级混合精度 | “任务数据 + 通用数据混合”和 trace alignment 已被占据 |
| 2026-07-16 | [Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching](https://arxiv.org/abs/2607.14630) | 用精确递推状态 `e_(l+1)=A_l e_l+q_l` 联合优化全层离散码，并匹配有限样本统计 | 普通“跨块误差债务/累积”不再足够新 |
| 2026-07-25 | [MixQuant](https://arxiv.org/abs/2607.23047) | 层敏感度依赖上游量化配置；对随机上游 contexts 做均值场边缘化，并在 allocator 产生的 plans 上校准 | 仅在真实量化前缀上测敏感度或随机上下文平均已不新 |
| 2026-08-07 | [ReQuant](https://arxiv.org/abs/2608.07019) | 在固定量化网格上反复更新整数 assignment，保证重建 MSE 单调下降 | “量化后再回滚/重算”需要比离散 refinement 更强的目标 |
| 2026-08-08 | [Quantization Degradation: A Signal-Noise Perspective](https://arxiv.org/abs/2608.08188) | 将 source SNR 分解为权重误差幅值 M、任务信号 S、噪声方向对齐 N；用 `R_(l+1)≈G_l R_l+Q_l` 分析传播 | 提供了本仓库下一步最有价值的可优化对象，但该论文只分析、未提出相应 PTQ 优化器 |
| 2026-08-10 | [ICBQ](https://arxiv.org/abs/2608.09595) | 固定两块窗口中重复访问 chunk seam，并给出 seam-amortized contraction 上界 | 固定跨块回访和 seam schedule 已有工作 |
| 2026-08-16 | [SchurQuant](https://arxiv.org/abs/2608.15567) | Schur complement 离散优化，并组合 quantized-prefix teacher、参考权重正则、residual-add target、teacher-decision token weighting | 单纯 teacher-decision token 加权也已进入强基线 |

补充：检索到的 RDQ（arXiv:2607.10137）已由作者撤回，不能作为可靠实验依据，因此本报告只把“真实漂移输入顺序校准”视为需要规避的已公开构思，不引用其数值结论。

## 3. 本仓库当前创意是否已经足够

### 3.1 可以保留为论文贡献或重要观察的部分

1. **非法 Top-K RKL 的失效机制与 Band-RKL 修复。** 若能证明该问题普遍存在于多种 PTQ/蒸馏代码并给出概率单纯形上的统一截断散度，它可成为一个扎实子贡献。
2. **输出接口错位。** 中间层不是 LM head 的真实读取接口，对每层强施加 logits KL 会破坏表示传递；这个观察可以支撑方法设计和消融。
3. **优化器等价性审计。** `sign(alpha*g)=sign(g)` 导致 LALW 为 no-op，是有普适意义的负结果。
4. **在线校准数据生成。** `hybrid_online_rerank` 同时约束 prefix 路径和终局样本质量，且已有比多个常规校准集更强的结果。

### 3.2 目前不足以独立成为 ICLR 中心贡献的部分

1. 只在末层使用 Band-RKL；
2. 仅用峰度阈值切换 MSE/Huber；
3. 用层级 scalar、learning rate 或固定预算表示“层难度”；
4. 把已有输出损失、跨层累积、回滚和混合精度串成流水线；
5. 只在单模型、单 seed 和少数校准偏移上展示均值提升。

### 3.3 更现实的评价

当前版本适合作为：

- 一篇系统性研究或 workshop/Findings 稿的基础；
- 新主方法的强动机、负结果和若干关键部件；
- 专利技术交底的实施基础。

但若目标是 ICLR 主会，仍需要一个能用一句话表达、能给出理论对象、且近期工作没有直接覆盖的主命题。

## 4. 候选创意一：RANS-Q——传播感知的鲁棒伴随噪声整形（首选）

### 4.1 一句话命题

> PTQ 不应只减小量化误差的大小，而应把量化误差推入跨任务激活的低能方向，并优先抑制会被后续网络放大的噪声方向。

### 4.2 与近期工作的关键差异

- Signal-Noise 论文只分析 `M/S/N` 和传播增益 `G_l`，没有把它们变成量化目标。
- Cross-Layer Error Compensation 优化最终累计 feature error，核心是误差抵消；RANS-Q 显式区分不同任务/域的 signal covariance 和 noise alignment，并做 worst-domain 风险优化。
- TASA 选择数据混合和 bit allocation，但不改变量化误差方向。
- MixQuant 对上游 contexts 取平均，而 RANS-Q 针对任务域和传播风险做鲁棒最坏情形优化。

### 4.3 数学对象

对第 `l` 层、第 `d` 个域，令浮点权重为 `W_l`，量化扰动为 `Delta W_l`，任务激活协方差为 `Sigma_l^d`。定义 task-conditioned source noise ratio：

```text
Q_l^d = tr(Delta W_l Sigma_l^d Delta W_l^T)
        / [tr(W_l Sigma_l^d W_l^T) + eps]
```

定义从该层到真实输出接口的传播价格 `P_l^d`。它可由以下任一方式估计：

1. 传播增益连乘/递推；
2. 从 Band-KL 或 token-margin terminal cost 反向传播得到的 adjoint/co-state；
3. 低秩 JVP/VJP sketch。

鲁棒目标为：

```text
min_theta  max_{pi in U}  sum_d pi_d sum_l P_l^d Q_l^d
           + lambda_ref * D(W_hat, W)
           + lambda_band * D_band(p_fp, p_q)
```

其中 `U` 是域混合不确定集合。重要点是：优化目标同时决定“误差多大、误差朝哪里、误差被放大多少”。

### 4.4 算法形态

1. 用通用、数学、代码、多语言和指令视图估计低秩 `Sigma_l^d`；
2. 前向运行量化前缀，估计 source noise；
3. 从末端 Band-KL 或决策 margin 反向获得每层 propagation price；
4. 在 AutoRound rounding variables 上执行 block-coordinate noise shaping；
5. 每若干块做一次 backward price refresh，而不是所有块固定同一损失；
6. 使用 DRO/CVaR 聚合多域，不让平均值掩盖 Arabic、code 或 reasoning 的灾难方向。

### 4.5 可主张的理论

在局部 Lipschitz 或一阶线性化条件下，可推导最坏域终端扰动上界：

```text
R_L^d <= sum_l (product_{j>l} G_j^d) Q_l^d + interaction remainder
```

伴随变量给出的 `P_l^d` 是该上界或 terminal loss 对局部噪声的边际价格。算法每次更新降低其一阶上界，而不仅降低 local MSE。

### 4.6 与仓库的结合

- 用现有 block response/gradient trajectory 作为 propagation price 的初始 sketch；
- 用 `hybrid_online_rerank` 提供高质量多域探针；
- 用 Band-RKL 作为合法 terminal distribution cost；
- ALS 仅作为重尾层的局部鲁棒优化器，不再作为主贡献；
- LALW/LALR 被传播价格驱动的方向性 preconditioner 替代。

### 4.7 风险

- 完整 covariance 和 adjoint 成本高，必须依赖低秩/随机 sketch；
- 必须证明收益来自 error direction 与 propagation，而不是更多计算或更多校准域；
- 与 2607.14630 的区别必须在正文第一段写清楚：其状态是累计 feature error，本方法的状态是 task-conditioned noise energy 与 output adjoint price。

### 4.8 ICLR 潜力判断

高。它同时具有新诊断量、新目标、算法和理论上界，且能自然解释本仓库为什么 LALR 会失败：层难度不是一个静态标量，而是“任务噪声方向 × 后续传播价格”。

## 5. 候选创意二：PrefixCert-Q——自回归前缀决策稳定性量化

### 5.1 一句话命题

> 量化模型即使 accuracy/PPL 接近浮点模型，也可能改变生成路径；应直接控制每一步量化 logit 扰动相对 teacher 决策 margin 的比例，并给出整条 greedy trajectory 不变的概率保证。

### 5.2 核心定义

对浮点 teacher 在时刻 `t` 的 top-1 token `y_t` 与最强竞争 token `j_t`，定义 margin：

```text
m_t = z_t(y_t) - z_t(j_t)
```

量化后相对 margin 扰动风险：

```text
r_t = [(z_hat_t(j_t)-z_hat_t(y_t)) - (z_t(j_t)-z_t(y_t))] / m_t
```

当每个 teacher prefix 上 `r_t < 1` 时，该位置的 top-1 不翻转。由前缀归纳可得：若所有位置均满足条件，量化模型的整条 greedy 生成轨迹与 teacher 相同。

### 5.3 方法

1. 让 FP 模型生成通用、推理、代码、多语言轨迹；
2. 选取 margin 小、Band-KL 大或容易发生 top-K 交换的 fragile tokens；
3. 优化 rounding，使 trajectory-level `CVaR(max_t r_t)` 最小；
4. 用 held-out calibration trajectories 对风险分位数进行 split-conformal 校准；
5. 对无法满足风险阈值的 block/token path 分配更高 bit 或更小 group。

### 5.4 新颖性边界

SchurQuant 已使用 teacher-decision token weighting，因此不能只说“重要 token 加权”。区别必须是：

- 序列级前缀归纳证书；
- normalized margin risk，而非启发式 token weight；
- 有限样本风险覆盖或 conformal bound；
- 同一目标同时决定 rounding 与混合精度。

### 5.5 仓库结合

Band-RKL 用于 top-K/tail 的平滑分布保护，margin certificate 用于 hard decision 保护；两者分别覆盖分布相似性和路径不变性。现有 online prefix 生成代码可直接生成 teacher trajectories。

### 5.6 风险与潜力

潜力高、风险也高。它对 greedy/低温解码最自然，对高温采样需要改成 distributional coupling；证书可能只覆盖有限校准轨迹，必须避免夸大为全分布保证。

## 6. 候选创意三：Q-Influence Design——量化影响空间中的反事实校准集设计

### 6.1 一句话命题

> 校准集应该覆盖“样本对量化决策的影响方向”，而不是覆盖词汇、隐藏状态或逐块 response shape。

### 6.2 为什么仓库当前 D-opt 会失败

仓库的 `intrinsic_equilibrium_dopt` 已经证明：response-shape D-opt 能去重复、缓解文本塌缩，但不能保证 benchmark 所需的任务覆盖。根因是特征 `phi(x)` 没有编码量化扰动如何影响最终任务决策。

### 6.3 新的影响特征

对样本 `x`，定义传播加权的 quantization influence sketch：

```text
phi(x) = Sketch([ d L_terminal(x) / d theta_1, ..., d L_terminal(x) / d theta_L ])
```

`theta_l` 是 scale、rounding 或 group code 参数；`L_terminal` 可取 Band-KL、margin risk 或多任务 teacher loss。为了降低成本，可使用：

- blockwise VJP random projection；
- K-FAC/diagonal Fisher sketch；
- source-noise × propagation-price 的乘积特征。

集合选择目标不再是纯 logdet，而是：

```text
max_S  logdet(eta I + sum_{x in S} phi(x)phi(x)^T)
       - lambda_dup * redundancy(S)
       - lambda_shift * worst_domain_gap(S)
```

### 6.4 生成版本

复用 `hybrid_online_rerank`：生成时不追 teacher response center，而追当前集合缺失的 influence eigen-direction；终局用 logdet marginal gain、typicality 和多域覆盖重排。这样直接修复 20260331 失败报告指出的“几何多样但任务覆盖不足”。

### 6.5 与近期工作的差异

- ZipCal：词汇覆盖；
- TASA：layer trace alignment；
- 本方法：量化参数到真实输出任务的 influence subspace coverage。

### 6.6 风险与潜力

仓库复用度最高，ICLR 潜力中高。主要风险是 influence sketch 计算昂贵，以及 logdet 覆盖是否真的能转化为多任务量化收益；需要用理论或强诊断证明它比 response D-opt 更接近目标。

## 7. 候选创意四：OEQ-Compiler——优化器有效的量化目标编译器

### 7.1 一句话命题

> 一个损失项只有在给定优化器下改变更新映射才是“算法贡献”；应把语义上的重要性权重编译成对实际优化器有效的采样、步长、坐标掩码或信赖域。

### 7.2 理论框架

对优化器 `O` 定义 objective update-equivalence：

```text
L_1 ~_O L_2  iff  O(theta, grad L_1) = O(theta, grad L_2)
```

对无动量 SignSGD，任意正 layer scalar 不改变该层更新方向；对 gradient normalization、clipping、Adam、momentum 或 early stopping，可分别推导不同等价类和破缺条件。

### 7.3 方法贡献

构造 compiler：输入期望的重要性 `alpha_l` 或 `alpha_(l,g,x)`，根据优化器输出以下有效动作之一：

- sampling frequency；
- per-coordinate/per-group learning rate；
- update mask 或 update count；
- rounding trust region；
- bit-width/group-size action；
- optimizer state reset/retention。

### 7.4 论文形态

这更像“理论 + 审计 benchmark + 修复器”论文，而不是单一 SOTA 算法。若能审计多个公开 PTQ 方法并发现广泛的 silent no-op，ICLR 潜力中高；若只有 LALW 一个案例，则贡献不够。

## 8. 候选创意五：DRO-Context Quant——最坏上游配置鲁棒量化

### 8.1 一句话命题

> MixQuant 对随机上游量化配置取平均可能掩盖少数灾难 contexts；应把数据域和上游 bit-plan 联合作为 adversary，优化 CVaR 或最坏情形量化风险。

### 8.2 方法

1. 初始采样若干上游 bit plans 和数据域；
2. 对当前 quantizer 搜索造成最大 Band-KL、margin risk 或 propagation-weighted NSR 的 context；
3. 把该 context 加入 active set；
4. 重新优化量化参数；
5. 使用 column generation 直到最坏风险不再明显上升。

### 8.3 新颖性与风险

与 MixQuant 的 mean-field average 形成清晰差异，也能解释任意预算部署的 tail failure。潜力中高，但会把仓库从固定 W4A16 推向 any-budget/mixed-precision，工程跨度较大。

## 9. 候选方案排序

| 方案 | 新颖性 | 理论空间 | 仓库复用 | 实现风险 | 审稿叙事清晰度 | 综合建议 |
|---|---:|---:|---:|---:|---:|---|
| RANS-Q 传播感知鲁棒噪声整形 | 5 | 5 | 4 | 4 | 5 | **首选主线** |
| PrefixCert-Q 前缀决策稳定性 | 5 | 5 | 4 | 5 | 5 | 高风险高回报 |
| Q-Influence Design 影响空间校准 | 4 | 4 | 5 | 4 | 4 | **最适合快速延续仓库** |
| OEQ-Compiler 优化器有效编译 | 4 | 5 | 4 | 3 | 4 | 理论/负结果路线 |
| DRO-Context Quant 最坏配置鲁棒 | 4 | 4 | 2 | 5 | 4 | 适合另开 mixed-precision 项目 |

## 10. 推荐的论文中心结构

最推荐把 RANS-Q 作为唯一主方法，其他仓库部件降级为支持组件：

1. **现象：** local MSE、weight error magnitude、perplexity sensitivity 都无法预测跨任务量化退化；
2. **分解：** 退化由 task-conditioned source noise alignment 与 downstream propagation price 共同决定；
3. **方法：** robust adjoint noise shaping；
4. **理论：** worst-domain terminal distortion upper bound / adjoint marginal price；
5. **算法：** 可扩展的低秩 covariance 与 VJP sketch、block-coordinate optimization；
6. **已有部件：** Band-RKL 是 terminal cost，ALS 是局部 robust loss，hybrid calibration 是 probe provider；
7. **负结果：** LALW/LALR 说明静态 layer scalar 不能表达方向和传播。

论文标题候选：

- **RANS-Q: Robust Adjoint Noise Shaping for Task-Generalizable LLM Quantization**
- **Quantize the Noise Direction, Not Just Its Magnitude**
- **From Local Reconstruction to Task-Conditioned Noise Propagation in LLM Quantization**

## 11. 当前不建议继续投入的方向

1. 继续扫 LALR 的 `rho/clip/lr`；已有负结果说明静态 layer scalar 的建模能力不足。
2. 只把 Band-RKL 放到更多层；这会重新遇到接口错位，并与输出感知工作重叠。
3. 只增加更多校准域然后平均 loss；TASA、SARQC 和 MixQuant 已经使简单平均缺乏新意。
4. 只做跨块窗口、seam 回访或回滚；CBQ、ICBQ、ReQuant 和跨层误差递推已有强竞争。
5. 继续优化纯 response-shape D-opt；仓库已经得到明确的 coverage mismatch 负结果，应更换 feature space，而不是继续调 logdet 权重。

## 12. 最终建议

如果追求 ICLR 创新上限，选择 RANS-Q；如果追求最大化复用和尽快形成可验证原型，选择 Q-Influence Design。两者可以共享底层统计，但不应在第一版论文里同时作为两个平行主方法。

最合理的下一步不是立刻跑大实验，而是先为 RANS-Q 完成三项纸面工作：

1. 写出 source noise、propagation price 和 terminal Band-KL 之间的一阶推导；
2. 明确与 arXiv:2607.14630、2608.08188、2607.00908 和 2607.23047 的逐项区别；
3. 在现有 AutoRound 更新方程中确定可以真正改变 error direction 的控制变量，避免再次出现 optimizer no-op。
