# QDQ 流形信赖域近期工作与新颖性审计

## 审计目的

核验当前方法的核心——“在冻结基础权重、只优化 rounding/clipping/scale 时，以初始量化器为锚点，约束真实 quantize-dequantize 部署权重的归一化位移”——是否已被近期低比特 LLM 量化论文直接提出，并明确最接近工作的重叠与差异，避免以术语差异伪造新颖性。

## 检索方法

- 时间窗口：重点检查 2026-02-22 至 2026-08-22，向前追溯 AutoRound/SignRound 等直接基础工作。
- 网页/论文：通过 Agent Reach 的 Exa 后端检索 `post-QDQ displacement`、`quantized weight displacement`、`anchor trust region`、`code flip budget`、`rounding clipping scale` 等组合。
- GitHub：通过 Agent Reach 的 `gh` CLI 搜索仓库和代码，并直接检查 ReRound 官方仓库的配置与 rounding 实现。
- 精确 GitHub 代码检索 `qdq_displacement` 和 `quantize-dequantize trust region` 未返回公开匹配；宽泛仓库检索也未发现同名实现。检索无结果不是数学意义上的“不存在证明”，因此以下结论限定为“在本次公开检索范围内”。
- Agent Reach v1.5.0 健康可用，GitHub 认证有效；检索后版本检查显示已为最新版。

## 最接近工作

### AutoRound / SignRound

[AutoRound/SignRound](https://arxiv.org/abs/2309.05516) 使用 SignSGD 优化 rounding 与 clipping，通过块输出重构在少量步数内改善 W2–W4，且部署无额外开销。它是本仓库和当前实现的直接基础。

重叠：都只优化量化器相关变量、冻结基础权重、使用块级校准。

差异：AutoRound 主要以代理参数边界和局部输出重构稳定优化，没有以一个已部署锚点为参照，约束优化后真实 QDQ 权重位移；也没有区分中间块稳健响应损失和末块词表分布损失。

### ReRound

[ReRound](https://arxiv.org/abs/2608.11045) 从 RTN 代码出发，使用扩散重构信号解决 midpoint rounding ambiguity，再按全精度权重与候选反量化矩阵的领先奇异值差选择候选。其论文和[官方 GitHub](https://github.com/louisYen/ReRound)明确限制每个矩阵最多改变 1% 的 RTN integer assignments；代码中的 `max_changed_ratio=0.01` 与 `rounding_delta=0.10` 已直接核验。

这是最容易与当前工作混淆的近期方法，因为两者都从锚点出发并限制离散变化。

关键差异：

- ReRound 控制代码改变比例；QDQ 信赖域控制反量化后位移能量，包含 scale 与翻转幅度。
- ReRound 固定既有 scale/zero point 并选择整数 rounding 候选；当前方法联合优化 rounding、clipping、scale。
- ReRound 无校准文本，以扩散权重重构与奇异值选择候选；当前方法使用校准响应与末层词表分布目标。
- ReRound 的 1% 是每矩阵硬候选过滤；当前 (delta) 是锚点误差归一化的抽样 QDQ 位移预算，并需额外全量 packed 审计。

因此“限制离散更新范围”不能作为独立新颖性主张；可主张的更窄贡献是“锚点误差归一化的反量化权重能量信赖域，联合约束可学习 scale/clipping/rounding”。

### ReQuant

[ReQuant](https://arxiv.org/abs/2608.07019) 接受一个已完成的 PTQ 模型，冻结 bit-width、scale、zero point、grid 与 kernel，在固定网格上对 integer codes 做无需反向传播的离散坐标下降，并保证接受的单步严格降低局部二次重构目标。

重叠：都把上游 PTQ 输出视为初始化/锚点，并继续在可部署离散解附近优化。

差异：ReQuant 固定 scale/zero point，只改代码，采用精确局部二次损失变化；当前方法允许 scale/clipping/rounding 联合变化，以梯度式块/词表目标提出候选，再用 QDQ 位移信赖域控制离散跃迁。ReQuant 不使用锚点量化误差作为归一化预算，也不提供当前的末层消费者损失路由。

这意味着论文不能泛称“第一个对已量化模型继续离散优化的方法”，只能聚焦信赖域几何和路由目标。

### PiSO

[PiSO](https://arxiv.org/abs/2606.10890) 对 data-aware RTN scale selection 给出分段闭式/搜索算法，并扩展到 group-wise 近似及与 GPTQ/Qronos 交替优化。

重叠：都强调 scale 选择不应被简单固定，且在低位宽收益更大。

差异：PiSO最小化层响应重构，并在 RTN/channel-wise 条件下讨论 scale 最优性；它不约束候选相对 PTQ 锚点的部署位移，也不联合使用末层词表分布路由。

### FOCUS

[FOCUS](https://arxiv.org/abs/2608.01847) 冻结模型权重，只优化 FP4 block scales 与 relaxation coefficients，使用静态校准 prefix 和 top-k KL，部署无额外参数。

重叠：小参数量化器优化、词表分布蒸馏、零额外推理开销。

差异：FOCUS 面向 MXFP4/NVFP4 硬件 scale 解耦，没有当前的整数 W2/W3 rounding code、锚点归一化 QDQ 位移或抽样/精确 packed 审计框架。

### StableQAT 与 HeRo-Q

[StableQAT](https://arxiv.org/abs/2601.19320) 从离散 Fourier 分析构造稳定的 QAT 反向代理，主要解决 STE forward-backward mismatch；[HeRo-Q](https://arxiv.org/abs/2601.21626) 用 Hessian 条件化的 smoothing/rotation 压低敏感谱方向，并报告 W3A16 结果。

它们分别从梯度代理和权重空间预条件方向解决低比特不稳定，与 QDQ 锚点信赖域互补而非同一算法。当前检索未找到这些论文对应的公开 GitHub 仓库，因此本轮无法在同一 Qwen3-4B 协议下直接复现；论文实验应明确这一限制，不能拿不可复现性当作性能优势。

## 新颖性判断

本次公开论文与 GitHub 检索没有发现与以下完整组合相同的方法：

1. 冻结基础权重，仅更新可部署 rounding、clipping、scale；
2. 用中间块稳健响应重构与末块词表分布损失进行角色路由；
3. 每步在锚点—候选线段上搜索，并以

   \[
   \|Q_{\phi}(W)-Q_{\phi_0}(W)\|^2 /
   \|W-Q_{\phi_0}(W)\|^2
   \]

   约束真实部署位移；
4. 同时报告优化期哈希分层抽样预算和最终 packed checkpoint 全量审计。

所以当前方法具有可辩护的新颖性，但必须采用窄而准确的表述：

> 我们提出锚点误差归一化的 QDQ 部署流形信赖域，用于稳定量化器参数的梯度优化；它控制的是候选相对已部署锚点的反量化权重能量，而不是参数范数、代码翻转计数或候选到 FP 的普通 MSE。

不应使用的表述：

- “第一个限制量化代码变化的方法”——ReRound 已限制 1% 代码改变；
- “第一个对 PTQ 结果继续优化的方法”——ReQuant 已做固定网格 refinement；
- “第一个只训练 scale/rounding 的方法”——AutoRound、FOCUS 等已覆盖；
- “第一个考虑量化误差传播的方法”——HeRo-Q、多种 block reconstruction/QAT 工作已讨论传播或敏感度。

## 对方法和实验的直接影响

- 主方法保留普通权重 QDQ 度量；响应对角度量作为负消融，不为增加理论感而堆入主模型。
- 必须保留 exact packed 审计，因为当前 W3 抽样预算 0.10 对应全局精确位移 0.118，W2 对应 0.192；抽样预算不是严格全局界。
- ReRound 与 ReQuant 应进入 Related Work 的“邻域/固定网格离散 refinement”小节，而不能只和 GPTQ/AWQ/AutoRound 比较。
- 性能表至少包括同 token AutoRound/MSE 与 GPTQ；若 ReRound 发布适配 Qwen3-4B 的恢复权重或 ReQuant 发布代码，应追加同协议复现。
- ICLR 贡献应由“新几何 + 可部署约束 + 实证反直觉性”共同构成：候选普通权重 MSE略差却有更好 PPL，说明控制搜索路径/邻域与单纯最小化重构误差不同。

## 审计结论

当前方法不是“完全没有相近思想”的孤立新概念；ReRound 的小比例代码改变和 ReQuant 的固定网格 refinement 是必须正面回应的近邻。但在本次检索范围内，锚点量化误差归一化的 post-QDQ 位移信赖域、可学习 scale/clipping/rounding 联合更新、损失角色路由以及 sampled-to-exact 部署审计的组合仍未发现直接先例。该创新强度足以继续按论文主线验证，但最终能否达到 ICLR 水平仍取决于六任务、跨架构和更广基线，而不能仅凭新颖性检索判定。
