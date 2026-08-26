# 传播曲率量化方法筛选实验报告（2026-08-22 15:15:59 CST）

## 1. 实验目的

验证仅训练 rounding、clipping、scale 等可部署量化参数时，传播敏感度是否能在低比特条件下稳定优于仓库 AutoRound/MSE 基线。重点回答三点：

1. 0.6B 上的对角 Fisher 改善能否扩展到真实 4B 模型；
2. 非对角低秩曲率是否能弥补逐通道价格无法表示的误差耦合；
3. 多块联合窗口或逐轨迹 adjoint 是否能显式控制跨层传播误差。

本实验是方法筛选，不构成 ICLR 级效果声明。所有失败结果均保留，避免通过选择性报告制造正结论。

## 2. 实验原理

### 2.1 对角传播价格

在浮点教师模型上用预测 Fisher Monte Carlo probe 估计每层输出处 `diag(J^T F J)`，并优化：

\[
L_{diag}=\frac{1}{BTD}\sum_{b,t,d}p_{l,d}(h^Q_{l,b,t,d}-h^{FP}_{l,b,t,d})^2.
\]

模型原始权重冻结，只允许 AutoRound 内部 rounding/clipping/scale 参数进入优化器。

### 2.2 Propagation Curvature Sketch（PCS）

用 rank-16 因子 `B_l` 逼近非对角曲率 `B_l^T B_l`，加入：

\[
L_{PCS}=\frac{1}{BTD}\sum_{b,t}\|B_l(h^Q_{l,b,t}-h^{FP}_{l,b,t})\|_2^2.
\]

该项可以区分通道误差相消和共同放大，单元测试证明它不是对 MSE 的标量缩放。

### 2.3 两块传播窗口

令 AutoRound 同时包装两个连续 Transformer block，在窗口末端计算损失，使两个 block 的量化参数可以联合补偿。每个参数仍获得 30 次更新，因此按参数更新次数与单块基线一致。

### 2.4 轨迹条件 adjoint 响应

保存每条校准样本在选定 token 上的教师 score 梯度，直接约束局部响应：

\[
\Delta s(\tau)\approx\sum_t g_{l,t}^{\top}(h^Q_{l,t}-h^{FP}_{l,t}).
\]

测试了逐样本归一化和保留真实层间强度的全局 RMS 归一化。两者均以 0.1 权重与 MSE 锚定项组合。

## 3. 实验配置

| 配置项 | 设置 |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB，GPU 6 |
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 模型结构核验 | hidden=2560，36 layers，intermediate=9728 |
| 量化 | W2A16，symmetric，group size=128，AutoRound algorithm extension |
| 可训练范围 | rounding/clipping/scale；原始模型权重冻结 |
| 校准集 | `NeelNanda/pile-10k` |
| 校准参数 | 16 samples × 512 tokens，batch=2，30 iterations，seed=42 |
| 优化器 | SignSGD，cosine schedule，初始 lr=1/30 |
| PPL 数据 | WikiText-2 raw test |
| PPL 参数 | seqlength=2048，146 个不重叠片段，298,862 个预测 token，bf16 |
| 软件 | 仓库内 AutoRound、PyTorch、Transformers、自研 `research_propagation` 脚本 |

注意：本地 `/data01/datasets/Qwen3-4B` 与 Qwen3-0.6B 的 config SHA256 完全相同，是错误命名副本。本报告仅使用真实的 `Qwen3-4B-Instruct-2507`；机器可读审计见 `INVALID_MODEL_AUDIT.json`。

## 4. 实验步骤

1. 核验模型 config 与 FP WikiText2 PPL；FP PPL 为 10.0557。
2. 在同一校准流上估计对角 Fisher，并生成 MSE 与 Fisher checkpoint。
3. 增加 rank-16 PCS，草图平均解释 76.07% 的梯度能量。
4. 分别运行 `nblocks=1` 和 `nblocks=2` 的 MSE/PCS 因果消融。
5. 保存 16 条校准轨迹的 token-aligned adjoint，分别测试逐样本与全局 RMS 归一化。
6. 对所有 checkpoint 运行完整 146×2048 WikiText2 PPL。
7. 每次失败均写入 autoresearch professor-critic ledger，并按预设停止规则终止无效支线。

## 5. 实验结果

| 方法 | nblocks | PPL↓ | 相对单块 MSE |
|---|---:|---:|---:|
| FP | — | 10.0557 | — |
| AutoRound MSE | 1 | **281.0858** | 0.00% |
| 对角 Fisher | 1 | 299.0996 | +6.41% |
| PCS rank-16, mix=0.5 | 1 | 488.2047 | +73.69% |
| AutoRound MSE | 2 | 743.4661 | +164.50% |
| PCS rank-16, mix=0.5 | 2 | 439.0726 | +56.21% |
| 轨迹 adjoint，逐样本归一，mix=0.1 | 1 | 315.2226 | +12.14% |
| 轨迹 adjoint，全局归一，mix=0.1 | 1 | 423.3596 | +50.62% |

补充因果结论：在同一个 `nblocks=2` 条件下，PCS 比 MSE 降低 PPL 40.94%，说明 PCS 捕获了一部分有用耦合；但现成两块包装本身在 INT2 上造成严重退化，因此该局部修复仍远差于单块 MSE。

此前 0.6B 结果：W2 对角 Fisher 将 PPL 从 208.8129 降至 180.3595（-13.63%），但 W3 正式预算仅从 35.2620 降至 35.0824（-0.51%）。本次真实 4B 反证说明该收益不能跨规模外推。

## 6. 结果分析与停止决策

1. **对角 Fisher 不具备规模稳定性。** 层内平均价格在 0.6B/低预算下可加速收敛，但在真实 4B 上与最终语言建模误差错配。
2. **聚合低秩曲率丢失条件信息。** 即使 rank-16 解释大部分梯度能量，把不同样本和 token 汇总成单一层度量仍会产生错误方向。
3. **现成多块联合不是可用创新。** `nblocks=2` 在 MSE 下已经崩坏，不能将 PCS 对它的部分修复包装成正结果。
4. **轨迹 adjoint 仍与离散 rounding 更新错配。** 保留样本/token 耦合及恢复真实层间尺度均未解决问题，因此停止继续扫描 mix、rank 或归一化。
5. **下一主线必须建立在仓库已验证的组件上。** 采用中间层稳健 hidden 重构作为稳定锚点，只在真实消费者接口（末层 norm→lm_head）使用 Band-RKL；创新放在可证伪的消费者路由、冲突检测与离散更新信赖域，而不再使用离线 Fisher 作为主目标。

## 7. 当前结论和剩余风险

本轮没有得到可发表的正结果，但完成了真实 4B 模型、完整 PPL2048 和严格因果消融，排除了三条表面新颖但无效的路线。当前 ICLR 证据门仍应失败：尚缺新的正方法、两规模多种子、六项 lm-eval、强外部基线和统计显著性。任何后续论文或专利不得把本报告中的失败方法表述为已验证有效。
