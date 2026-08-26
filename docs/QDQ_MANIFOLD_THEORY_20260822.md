# QDQ 流形信赖域：理论草案与可证伪边界

## 1. 问题定义

给定冻结的全精度权重 (W_l)，量化器参数 (phi_l) 只包含可部署的 rounding、clipping 和 scale。记

\[
\widehat W_l(\phi_l)=Q_{\phi_l}(W_l),\qquad
\widehat W_l^0=Q_{\phi_l^0}(W_l),
\]

其中 (phi_l^0) 是优化前锚点，(widehat W_l^0) 是真实量化—反量化后的部署权重。候选相对锚点的离散部署位移为

\[
D_l(\phi_l)=\widehat W_l(\phi_l)-\widehat W_l^0,
\]

锚点自身的量化残差为

\[
E_l^0=W_l-\widehat W_l^0.
\]

主方法约束归一化 QDQ 位移

\[
\rho_l(\phi_l)=
\frac{\lVert D_l(\phi_l)\rVert_F^2}
{\lVert E_l^0\rVert_F^2+\epsilon}
\leq \delta_l.
\]

与约束 scale、rounding 参数的欧氏距离不同，(\rho_l) 直接定义在最终部署权重上；与代码翻转率不同，它同时考虑代码改变的数目、量化步长和 scale 漂移；与普通 FP 重构 MSE 不同，它控制优化解相对一个已知锚点的移动，而不是假设更小的逐权重误差必然带来更好语言模型行为。

## 2. 路由优化目标

基础权重全程冻结。对中间 Transformer 块使用稳健响应重构

\[
\mathcal L_l^{\mathrm{mid}}
=\operatorname{Huber}_{\kappa}
\left(h_l^q-h_l^{fp}\right),
\]

降低少数异常 token 对 rounding/clipping 更新的支配。对末块把隐藏状态经冻结的 norm 与 LM head 映射到词表分布，在 teacher top-(k) 支撑带上优化 reverse KL，并以小权重 forward KL 防止漏覆盖：

\[
\mathcal L_L^{\mathrm{term}}
=D_{\mathrm{RKL}}^{\mathrm{band}}(p^{fp}\Vert p^q)
+\lambda_fD_{\mathrm{FKL}}^{\mathrm{band}}(p^{fp}\Vert p^q).
\]

因此完整问题为

\[
\min_{\phi}\ \sum_{l<L}\mathcal L_l^{\mathrm{mid}}
+\mathcal L_L^{\mathrm{term}}
\quad\text{s.t.}\quad
\rho_l(\phi_l)\leq\delta_l,\ \forall l,
\]

且 (phi) 不包含任何基础模型权重或部署时额外 adapter。

### 2.1 决策边界证书扩展

W4 实验表明，较低的平均 PPL/KL 不保证所有 accuracy 型任务改善。令 FP teacher 在 token (t) 的 top-1 类为 (a_t)，其 runner-up 为 (b_t)，定义截断 teacher margin

\[
m_t^p=\min\left\{M,
\log p(a_t\mid h_t)-\log p(b_t\mid h_t)\right\}.
\]

量化模型的竞争类必须由自身分布决定，记
(c_t=\arg\max_{j\neq a_t}q(j\mid h_t))，则其 teacher-class margin 为

\[
m_t^q=\log q(a_t\mid h_t)-\log q(c_t\mid h_t).
\]

新增的 margin certificate loss 为

\[
\mathcal L_{\mathrm{margin}}
=\frac{\sum_t w_t[m_t^p-m_t^q]_+}{\sum_t w_t},
\qquad
w_t=\frac{1}{1+m_t^p}.
\]

逆 margin 权重强调靠近 teacher 决策边界的脆弱 token，同时保留对高置信决策的非零约束。末块目标扩展为

\[
\mathcal L_L^{\mathrm{term+}}
=\mathcal L_L^{\mathrm{term}}
+\lambda_m\mathcal L_{\mathrm{margin}}.
\]

它与 QDQ 信赖域控制不同对象：margin loss 约束函数空间中的离散决策边界，QDQ 约束部署权重空间相对可靠锚点的移动。两者联合仍只更新 rounding、clipping 和 scale。

**命题 1（高置信 teacher 决策翻转界）。** 令
(v_t=[m_t^p-m_t^q]_+)，且 margin cap 为 (M)。对于任意
(\gamma\in(0,M])，若 teacher margin 满足 (m_t^p\geq\gamma) 但量化模型翻转 top-1，则 (m_t^q\leq0)，从而 (v_t\geq\gamma)。由于
(w_t\geq1/(1+M))，有

\[
\Pr\left[m_t^p\geq\gamma\ \land\
\arg\max q\neq a_t\right]
\leq\frac{(1+M)\mathbb E[w_tv_t]}{\gamma}.
\]

证明由翻转蕴含 margin deficit 至少为 (\gamma)，再应用 Markov 不等式。这个界不声称所有任务准确率单调提高，但把可优化的 margin surrogate 与“teacher 高置信决策被翻转的比例”直接联系起来，比仅报告平均 KL 更接近 accuracy 型指标。

**预注册反证边界。** 命题 1 只约束决策翻转风险，并不保证语言建模损失不恶化。W4 上 `(lambda_m=0.05,0.10)` 将 mean margin violation 从 0.26217 降至 0.25648/0.25239，同时将 validation PPL 从 10.8080 提高到 10.8586/10.8971。两个候选均超过事前规定的 0.2% PPL 回退上限，因此 margin 加权和被拒绝，不属于当前主方法。这个负结果说明直接把两个 surrogate 线性相加会沿 Pareto 前沿交换风险，而不是自动实现安全改进。

### 2.2 仓库锚点安全选择

令仓库原量化解为 (\phi^{repo})，validation 风险向量为

\[
R(\phi)=\left(
\operatorname{PPL},
-A_{top1},
-A_{fragile},
F_{confident},
V_{margin}
\right).
\]

候选只有在预注册容差 (\epsilon) 下逐坐标满足

\[
R_j(\phi^{cand})\leq R_j(\phi^{ref})+\epsilon_j,
\quad\forall j
\]

时才能进入冻结 test；否则部署选择器返回 (\phi^{repo})。这里的
(\phi^{ref}) 可以是当前安全 incumbent，而 fallback 始终是仓库解。

**安全门控不变量。** 对任意候选集合，只要实现严格执行上述判定，最终 manifest 要么选择一个通过全部 validation 门槛的候选，要么选择仓库 fallback。因此“某一实验候选显著退化”不会直接导致最终交付模型退化。这个不变量只针对已记录的 validation 指标和执行协议；它不声称有限 validation 集能在分布外 test 上提供无条件泛化保证。

## 3. 投影算子

每次优化器给出候选 (phi_l^{cand}) 后，只在锚点—候选线段

\[
\phi_l(\alpha)=\phi_l^0+\alpha
(\phi_l^{cand}-\phi_l^0),\qquad \alpha\in[0,1]
\]

上搜索可行 (alpha)。由于量化代码关于 (phi) 不连续，算法不假设可微凸投影或可行性单调，而是在部署 QDQ 运算后逐点评估有限网格，选择网格内最大的可行点。这是离散可部署流形上的受约束更新，而不是参数空间 gradient clipping。

当前实现使用确定性哈希分层样本估计 (\rho_l)。因此 (delta_l) 是优化期抽样预算，不是全体权重的严格上界。论文必须同时报告抽样统计和 packed checkpoint 的全量解包审计。

**命题 2（安全区域中的恒等性与量化等价类）。** 若候选本身满足
(\rho_l(\phi_l^{cand}) \leq \delta_l)，则线段搜索的最大可行点为
(\alpha=1)，投影不改变候选。更一般地，即使两个预算得到不同的连续
(\alpha)，只要对应参数仍位于同一个 QDQ 量化单元，二者就满足

\[
Q_{\phi_l(\alpha_1)}(W_l)=Q_{\phi_l(\alpha_2)}(W_l),
\]

从而导出完全相同的 packed checkpoint。这个性质把方法自然分成两个可检验的工作区：高位宽或安全更新时，QDQ 约束退化为恒等映射，性能变化来自路由损失；低位宽或激进更新跨越量化边界时，投影才承担防退化作用。W4 的 0.02/0.05/0.10 三个预算产生字节级相同 checkpoint，而 W3 去掉 QDQ 后 PPL 从 12.2790 恶化到 18.5867，正好对应这两个工作区。该命题不保证路由目标一定改善任务性能，因此仍需 validation 安全门。

## 4. 相对锚点重构证书

**命题 3（候选相对锚点的重构退化界）。** 若某层满足精确 QDQ 约束
(\rho_l(\phi_l)\leq\delta_l)，则候选相对 FP 权重的重构误差满足

\[
\left(1-\sqrt{\delta_l}\right)_+
\lVert E_l^0\rVert_F
\leq
\lVert W_l-\widehat W_l(\phi_l)\rVert_F
\leq
\left(1+\sqrt{\delta_l}\right)
\lVert E_l^0\rVert_F.
\]

从而平方误差满足

\[
\frac{\lVert W_l-\widehat W_l(\phi_l)\rVert_F^2}
{\lVert E_l^0\rVert_F^2}
\leq\left(1+\sqrt{\delta_l}\right)^2.
\]

证明注意到
(W_l-\widehat W_l(\phi_l)=E_l^0-D_l(\phi_l))，分别应用三角不等式
与反三角不等式，并由约束得到
(\lVert D_l\rVert_F\leq\sqrt{\delta_l}\lVert E_l^0\rVert_F)。

该命题给归一化半径一个直接解释：它限制候选普通权重重构误差相对可靠锚点
最多能恶化多少，而不要求候选继续最小化普通 MSE。后者很重要，因为 W3 精确审计
显示候选普通重构 SSE 略差于锚点、语言模型行为却更好。此证书只在精确层约束下成立；
当前优化采用抽样约束，因此论文必须把抽样统计与全量 packed 审计分开报告，不能把
优化期 (\delta_l) 误写成全模型严格保证。

## 5. 局部响应界

**命题 4（线性层期望响应位移）。** 设输入 (x) 的二阶矩为 (\Sigma_x=\mathbb E[xx^\top])，且 (\lambda_{\max}(\Sigma_x) \leq M_x)。若某层满足精确 QDQ 约束 (\rho_l \leq \delta_l)，则

\[
\mathbb E\lVert D_lx\rVert_2^2
=\operatorname{tr}(D_l\Sigma_xD_l^\top)
\leq M_x\lVert D_l\rVert_F^2
\leq M_x\delta_l\lVert E_l^0\rVert_F^2.
\]

证明直接来自半正定矩阵谱界。该命题说明锚点归一化 QDQ 预算给出了层响应漂移上界；分母使允许移动量自动随该层初始量化困难度缩放。

响应对角变体以 (H_{jj}=\sum_t x_{tj}^2) 直接估计

\[
\lVert D_l\rVert_H^2
=\sum_jH_{jj}\lVert D_{l,:,j}\rVert_2^2,
\]

但它忽略跨通道协方差。真实实验中该变体 PPL 为 12.4968，优于 MSE 的 15.8988，却弱于 (H=I) 的 12.2790，因此不进入主方法。

## 6. 端到端扰动界

**命题 5（锚点网络的望远镜界）。** 将量化网络写为块复合 (f=F_L\circ\cdots\circ F_1)。若后续块 (F_k) 对隐藏状态是 (K_k)-Lipschitz，并且第 (l) 块在固定输入邻域内满足

\[
\lVert F_l(h;\widehat W_l)-F_l(h;\widehat W_l^0)\rVert_2
\leq B_l(h)\lVert D_l\rVert_F,
\]

则候选和锚点网络输出满足

\[
\lVert f_{\phi}(x)-f_{\phi^0}(x)\rVert_2
\leq
\sum_{l=1}^{L}
\left(\prod_{k=l+1}^{L}K_k\right)
B_l(h_{l-1})\sqrt{\delta_l}\lVert E_l^0\rVert_F.
\]

证明通过逐层替换候选块为锚点块并应用三角不等式。这个界揭示两点：一是深层误差会被后续块敏感度放大；二是即使损失函数给出有利梯度，也需要部署空间信赖域避免一次更新制造大规模离散代码跃迁。

当前主方法没有声称精确估计全部 (K_k) 或 (B_l)。早期 Fisher、低秩曲率、trajectory adjoint 和简单深度预算实验均未超过更简单方案，已保留为负消融。理论界用于解释约束对象和风险来源，而不是把失败的传播估计伪装成已验证模块。

## 7. 与常见约束的区别

| 约束/目标 | 控制对象 | 主要缺陷 | QDQ 信赖域的区别 |
|---|---|---|---|
| scale/rounding 参数范数 | 连续代理参数 | 小参数变化可能触发大量代码跃迁 | 在真实 QDQ 后权重上度量 |
| 代码翻转率 | 离散代码数量 | 忽略步长、scale 和翻转幅度 | 度量实际反量化位移能量 |
| FP 权重 MSE | 候选到 FP 的距离 | 与序列行为不总一致 | 控制候选相对可靠锚点的移动 |
| 层输出 MSE | 静态 teacher-forced 响应 | 易受异常 token 和局部代理失配影响 | Huber/词表路由目标外再加部署约束 |
| 全参数 QAT | 所有模型参数 | 训练和存储预算大，改变能力边界 | 只更新可部署量化器参数 |

## 8. 已验证和未验证的理论边界

已验证：

- 基础参数冻结及优化器零重叠审计；
- 抽样 QDQ 投影确实发生，并改变真实 packed 代码；
- W3 精确审计中普通权重 MSE略差但 PPL更好，排除“只是 MSE 更低”；
- W2/W3、4B/8B 及 GPTQ 强基线的正向 PPL 证据；
- 固定模型、校准 token、预算与路由目标，只移除 QDQ 约束的机制因果消融；
- W3 六项规定任务中，相对仓库 MSE 与同 token GPTQ 均为 6/0/0 胜/平/负；
- Qwen3-8B W3 中，PPL 相对仓库 MSE 改善 20.59%，六任务 macro 同时提升
  2.22 个百分点（5/0/1），验证了 Qwen 架构内从 4B 到 8B 的规模迁移；
- Meta-Llama-3-8B W3 完整 2×2 因子实验中，组合候选相对最强仓库锚点
  test PPL 改善 56.44%，六任务 macro 提升 14.17 个百分点（6/0/0），完成跨架构验证；
- Qwen3-4B W3 完整 GSM8K CoT 中，flexible exact match 从 58.61% 提升至
  71.80%（+13.19 个百分点），strict exact match 从 62.24% 提升至 68.92%，
  验证了困难自回归推理收益；
- W4 仓库预算下，关闭不适配的 `alg_ext` 后 validation/test PPL 均改善；三个 QDQ 半径产生相同 packed shard 哈希，验证了安全区等价类，而不是事后按 test 挑半径。
- W4 六任务已完成：仓库 MSE macro 68.61%，无 margin 候选 68.44%（3/0/3）；严格安全选择器因 margin violation 恶化而返回仓库锚点。
- W4 margin 扩展按事前协议完成且被拒绝；两个权重均改善决策指标但未通过 validation PPL 门槛，test 和六任务未被打开。

尚未验证：

- 抽样预算对全模型精确位移的高概率统一界；
- 命题 5 中实际网络 Lipschitz 常数的紧估计；
- 指令遵循和开放式生成质量是否同步改善。

这些未验证项必须留在限制或后续工作中，不能由理论上界替代实验。
