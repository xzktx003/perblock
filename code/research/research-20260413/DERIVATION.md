# 从梯度强度到覆盖度：完整推导链

**日期**: 2026-04-13  
**作者**: calib_bench 研究组  
**摘要**: 本文档完整记录了校准集质量评估理论从"单层梯度标量"一步步演化到"逐层对抗覆盖"的全部推导链条。每一步推导都标注了其动机（前一步暴露的缺陷）、数学形式化、以及实验验证/否证结果。全链条横跨 11 个研究阶段（2026.03.22 — 2026.04.13），最终以一个关键否定性结论收尾。

---

## 目录

1. [起点：梯度强度作为质量信号](#1-起点梯度强度作为质量信号)
2. [第一步扩展：从单层到全层梯度剖面](#2-第一步扩展从单层到全层梯度剖面)
3. [引入熵：梯度分布的均匀性度量](#3-引入熵梯度分布的均匀性度量)
4. [从标量打分到集合级优化](#4-从标量打分到集合级优化)
5. [引入量化噪声先验](#5-引入量化噪声先验)
6. [从全局覆盖到逐层覆盖](#6-从全局覆盖到逐层覆盖)
7. [偏差-方差分解与最终否证](#7-偏差-方差分解与最终否证)
8. [完整公式演化对照表](#8-完整公式演化对照表)
9. [结论：什么是稳定的，什么不是](#9-结论什么是稳定的什么不是)

---

## 1. 起点：梯度强度作为质量信号

### 1.1 原始问题

AutoRound 量化器使用校准集 $S$ 来估计每层的激活 Hessian $H_l(S)$，然后基于此决定最优量化舍入方向。核心问题是：**哪些样本组成的校准集能让 Hessian 估计最准确？**

### 1.2 关键概念辨析：一阶梯度 vs 二阶 Hessian

在开始推导之前，必须先厘清一个贯穿全文的核心关系：**我们计算的是一阶梯度，但我们要估计的是二阶 Hessian。二者为什么能联系起来？**

**AutoRound 实际使用的 Hessian 是什么？** 对 Transformer 的线性层 $h_l = W_l \cdot a_l$（$a_l$ 是该层输入激活，$h_l$ 是输出），AutoRound/GPTQ 的量化舍入优化目标是最小化逐层重构误差：

$$\min_{\Delta W_l} \|\Delta W_l \cdot a_l\|_2^2 = \min_{\Delta W_l} \text{tr}\left(\Delta W_l^\top \underbrace{a_l a_l^\top}_{H_l} \Delta W_l\right)$$

因此 AutoRound 的"Hessian"实际上是**输入激活的外积**：

$$H_l(S) = \frac{1}{|S|}\sum_{x \in S} \sum_t a_l^{(t)}(x) \cdot a_l^{(t)}(x)^\top$$

这是重构损失对权重的二阶导（因为重构损失是 $\Delta W$ 的二次函数），但注意其构成要素 $a_l(x)$ 是**前向激活值**，不是反向传播梯度。

**那我们为什么要计算一阶梯度？** 我们不能直接用 $H_l(S)$ 评估校准集质量——因为 $H_l(S)$ 本身就是我们要估计的目标。但我们可以计算**反向传播梯度** $g_l(x) = \nabla_{h_l} \mathcal{L}(x)$，它度量"层 $l$ 的输出变化对总损失的影响"。

**关键桥梁**：梯度范数 $\|g_l(x)\|^2$ 等于 Fisher 信息矩阵的迹 $\text{tr}(F_l(x))$，其中 $F_l(x) = g_l(x)g_l(x)^\top$。Fisher 信息在正则条件下近似于 loss 的 Hessian。更直觉地说：

- 某样本在层 $l$ 产生**强梯度** → 该层对此样本敏感 → 该样本对该层 Hessian 估计贡献大
- 某样本在层 $l$ 产生**弱梯度** → 该层对此样本"透明" → 该样本对该层 Hessian 估计贡献小

> **因此，一阶梯度的范数和方向可作为 Hessian 估计质量的代理指标——虽不等于 Hessian 本身，但能判断样本对 Hessian 估计的贡献大小和方向。下文全部推导都基于这个"梯度作为 Hessian 代理"的框架。**

### 1.3 最朴素的观察

对任意输入序列 $x$，通过一次前向+反向传播可得到每层的梯度响应。最简单的质量信号就是**第一层的梯度强度**：

$$s_0(x) = \left\|\frac{\partial \mathcal{L}(x)}{\partial h_0(x)}\right\|_2^2$$

其中 $h_0(x)$ 是 embedding 层输出，$\mathcal{L}(x) = -\sum_t \log p_\theta(x_t | x_{<t})$ 是自回归损失。

### 1.4 第一个表示：隐维度剖面

不直接用标量 $s_0(x)$，而是保留隐藏维度上的分布信息：

$$p_j(x) = \frac{1}{T_x}\sum_{t=1}^{T_x} \left|\frac{\partial \mathcal{L}(x)}{\partial h_{0,j}^{(t)}(x)}\right|, \quad j = 1, \dots, d$$

归一化为单位向量：$\tilde{p}(x) = p(x) / \|p(x)\|_2$

### 1.5 Pool-Center 评分

给定候选池 $\{x_1, \dots, x_N\}$，计算池中心 $c = \frac{1}{N}\sum_i \tilde{p}(x_i)$，然后对每个样本打分：

$$\text{score}_{\text{pool}}(x) = \underbrace{\cos(\tilde{p}(x),\, c)}_{\text{方向典型性}} \times \underbrace{\exp\left(-\left|\log s_0(x) - \mu_{\log s}\right|\right)}_{\text{强度典型性}}$$

**含义**：选择梯度剖面接近池中心、且强度不偏离均值的样本。

### 1.6 实验结果与暴露的缺陷

- ✅ 混合域选择比单域好 38.7%（跨域鲁棒性）
- ❌ **只看第一层**：不同域在第一层可能相似，但深层差异巨大
- ❌ **只看方向 + 强度**：两个梯度剖面方向相同但覆盖不同深层激活模式的样本会被等价对待

**缺陷定位**：信息维度不足——仅用 $h_0$ 一层、仅用隐维度剖面，遗漏了层间结构信息。

---

## 2. 第一步扩展：从单层到全层梯度剖面

### 2.1 动机

实验发现不同域的样本在**浅层梯度剖面几乎相同**，但在**深层衰减曲线**上差异显著。例如：
- WikiText2 的梯度在 block 10 之后快速衰减
- 代码类数据在深层仍保持较强响应

因此，"好"的校准样本应该在**尽可能多的层**上提供有效信号。

### 2.2 全层梯度响应向量

将单层标量扩展为 $L$ 层向量：

$$s_l(x) = \sum_{t=1}^{T_x}\left\|\frac{\partial \mathcal{L}(x)}{\partial h_l^{(t)}(x)}\right\|_2^2, \quad l = 0, 1, \dots, L-1$$

总强度：$S(x) = \sum_{l=0}^{L-1} s_l(x)$

层分布：$p_l(x) = s_l(x) / S(x)$

### 2.3 对数归一化

由于不同层的梯度强度跨越多个数量级（block 0 可占总能量的 93-96%），直接使用 $p_l$ 会被浅层主导。取对数后均值去除：

$$z_l(x) = \log(s_l(x) + \varepsilon)$$

$$\tilde{z}(x) = \frac{z(x) - \bar{z}(x)\cdot\mathbf{1}}{\|z(x) - \bar{z}(x)\cdot\mathbf{1}\|_2}$$

### 2.4 更新后的评分

$$\text{score}_{\text{allblock}}(x) = \cos(\tilde{z}(x),\, c_z) \times \exp\left(-\left|\log S(x) - \mu_{\log S}\right|\right)$$

其中 $c_z$ 是所有候选的 $\tilde{z}$ 均值。

### 2.5 进步与残留问题

- ✅ 现在能区分"浅层强、深层弱"和"全层均匀"的样本
- ❌ **仍然是逐样本独立打分**：选出的 128 个高分样本可能梯度方向高度重叠
- ❌ **没有直接度量"层间均匀性"**：两个样本的 $\tilde{z}$ 都接近中心，但可能从不同角度接近

---

## 3. 引入熵：梯度分布的均匀性度量

### 3.1 动机

逐样本的"接近中心"不等于"层间均匀"。需要一个**显式的均匀性度量**。

### 3.2 层分布熵

对每个样本 $x$，其梯度层分布 $p_l(x) = s_l(x)/S(x)$ 的归一化熵为：

$$H_{\text{norm}}(x) = \frac{-\sum_{l=1}^L p_l(x)\log p_l(x)}{\log L}$$

$H_{\text{norm}} \in [0, 1]$：
- $H_{\text{norm}} = 1$：梯度在所有层上完全均匀分布
- $H_{\text{norm}} \to 0$：梯度集中在极少数层

### 3.3 GEP：梯度-熵乘积

**关键洞察**：好的校准样本需要**同时**满足两个条件：
1. 梯度信号足够强（回忆 1.2 节：梯度强度是样本对 Hessian 估计贡献度的代理指标）
2. 梯度分布足够均匀（强激活均匀分布在所有层，而非集中于少数层）

单独满足任一条件不够：
- 强信号但不均匀 → 只在少数层产生了强激活，多数层的 Hessian 估计得不到有效贡献
- 均匀但信号弱 → 所有层的激活都很弱，对 Hessian 估计的贡献被噪声淹没

因此用乘积结构：

$$\text{GEP}(x) = \log(1 + S(x)) \times H_{\text{norm}}(x)$$

取 $\log(1+S)$ 而非 $S$ 是因为总梯度强度跨越多个数量级，对数压缩让强度与熵处于相似尺度。

### 3.4 从一阶梯度到 Fisher 信息的桥接

回忆 1.2 节：梯度范数平方 $\|g_l(x)\|^2 = \text{tr}(F_l(x))$。因此 GEP 有一个更深的信息论解释：

$$\text{GEP}(x) \propto \log\left(\sum_l \text{tr}(F_l(x))\right) \times H\left(\frac{\text{tr}(F_l(x))}{\sum_l \text{tr}(F_l(x))}\right)$$

其中 $F_l(x) = g_l(x)g_l(x)^\top$ 是层 $l$ 的（秩1近似）Fisher 信息矩阵，$\text{tr}(F_l(x)) = \|g_l(x)\|^2 = s_l(x)$ 就是我们一直在计算的梯度响应强度。

换言之，**GEP 并不直接计算 Hessian——它用 Fisher 信息迹（等于梯度范数平方）作为代理，度量每个样本对各层 Hessian 估计的潜在贡献强度和均匀性**。

### 3.5 实验验证

| 模型尺度 | GEP 有效性 | 说明 |
|---------|-----------|------|
| 8B / 9B | ✅ 好 | 自生成 GEP 选择接近或达到最优 |
| 4B | ⚠️ 中等 | 低于 GPQA 等外部域 |
| 0.6B | ❌ 差 | 32.89% vs 最优 36.17%，差距 ~3% |

### 3.6 暴露的新缺陷

GEP 仍然是**逐样本独立评分**。实验中发现：

> 128个高GEP样本的梯度方向可能高度共线（尤其是小模型的自生成样本）。此时 GEP 选出了 128 个"各自高质量"但"集体冗余"的样本。

**需要的是集合级的优化——不仅每个样本好，而且样本之间互补。**

---

## 4. 从标量打分到集合级优化

### 4.1 动机

GEP 给每个样本一个标量分数，选 top-K。但 top-K 选择不考虑样本间的冗余。

类比：选 128 篇论文来理解一个领域。选引用最高的 128 篇可能全是同一个子方向的；应该选**覆盖面最广**的 128 篇。

### 4.2 梯度方向特征向量

将每个样本的多层梯度信息压缩为一个低维特征向量 $\phi(x)$：

$$\phi(x) = P^\top \cdot \text{normalize}\left(\begin{bmatrix} \alpha_1 \cdot g_1(x) / \|g_1(x)\| \\ \alpha_2 \cdot g_2(x) / \|g_2(x)\| \\ \vdots \\ \alpha_L \cdot g_L(x) / \|g_L(x)\| \end{bmatrix}\right) \in \mathbb{R}^p$$

其中 $P \in \mathbb{R}^{(L \cdot d) \times p}$ 是随机投影矩阵（$p \ll L \cdot d$，通常 $p = 4$），$\alpha_l$ 是层权重。

### 4.3 logdet 子模优化

给定特征集 $\{\phi(x_1), \dots, \phi(x_N)\}$，要求选 $K$ 个使得"方向覆盖"最大。标准做法是最大化 Gram 矩阵的 log-行列式：

$$\max_{|S|=K} F(S) = \log\det\left(\tau I + \sum_{x \in S} \phi(x)\phi(x)^\top\right)$$

**为什么 logdet？**

$\det(A_S) = \prod_i \lambda_i(A_S)$，其中 $\lambda_i$ 是 Gram 矩阵的特征值。$\log\det$ 等于所有特征值对数之和：

$$\log\det(A_S) = \sum_i \log \lambda_i(A_S)$$

- 如果所有方向被均匀覆盖，$\lambda_i$ 都较大 → $\log\det$ 大
- 如果某些方向没有覆盖，对应的 $\lambda_i = \tau$（仅正则化项）→ $\log\det$ 被压低

因此 **logdet 惩罚方向遗漏**，而不仅是**奖励方向覆盖**。

### 4.4 次模性与贪心保证

$F(S) = \log\det(\tau I + \Phi_S \Phi_S^\top)$ 是**单调递增的次模函数**。次模性意味着：添加一个新样本的边际收益随着集合增大而递减（信息饱和效应）。

贪心算法每次选边际增益最大的样本：

$$x^* = \arg\max_{x \notin S} F(S \cup \{x\}) - F(S)$$

边际增益可以用 Woodbury 恒等式高效计算：

$$\Delta F(x | S) = \log(1 + \phi(x)^\top A_S^{-1} \phi(x))$$

$$A_S^{-1} \leftarrow A_S^{-1} - \frac{(A_S^{-1}\phi(x))(\phi(x)^\top A_S^{-1})}{1 + \phi(x)^\top A_S^{-1}\phi(x)}$$

**定理（Nemhauser et al., 1978）**：贪心得到的集合 $S^{\text{greedy}}$ 满足：

$$F(S^{\text{greedy}}) \ge (1 - 1/e) \cdot F(S^{\text{OPT}})$$

### 4.5 质量×新颖度联合评分 (MMGDC)

纯 logdet 不考虑样本质量。实际使用质量-新颖度联合评分：

$$\text{score}_{\text{MMGDC}}(x | S) = \sqrt{Q(x) \cdot D(x|S)}$$

其中：
- 质量项：$Q(x) = \text{GEP}(x) \cdot \sqrt{H_{\text{token}}(x) \cdot R_{\text{len}}(x)}$
- 新颖度项：$D(x|S) = 1 - \exp(-\Delta\log\det(x|S))$

几何均值确保两者都不能太低。$D \to 0$ 当样本与已选集高度共线；$D \to 1$ 当样本提供全新方向。

### 4.6 从 GEP 到 MMGDC 的关键跃迁

| 性质 | GEP（逐样本） | MMGDC（集合级） |
|------|-------------|---------------|
| 目标 | $\max \sum_{x \in S} Q(x)$ | $\max \log\det + \sum Q$ |
| 冗余处理 | 无 | logdet 自动惩罚共线样本 |
| 理论保证 | 无（top-K 可以任意差） | $(1-1/e)$ 近似比 |
| 计算量 | $O(N)$（单遍排序） | $O(NK \cdot p^2)$（贪心迭代） |

### 4.7 实验结果

MMGDC 在全局四模型平均上达到最优（55.18%），但仍存在问题：

- ❌ 特征向量 $\phi(x)$ 将所有层混合为**单一向量**
- ❌ 小模型中 block 0 占梯度能量的 93-96%，导致 $\phi$ 被浅层主导
- ❌ logdet 实际上只优化了浅层方向覆盖，深层信号被淹没

---

## 5. 引入量化噪声先验

### 5.1 动机

MMGDC 对所有层的梯度一视同仁（$D_l = I$）。但不同层的量化噪声不同——量化误差更大的层，其 Hessian 估计质量对最终精度的影响也更大（参见 1.2 节的代理框架）。

### 5.2 从浮点权重推导量化噪声

对 W4G128 量化（4bit，group size 128），每个 group $g$ 在层 $l$ 的第 $j$ 个输出通道上的量化步长为：

$$\Delta_{l,j,g} = \frac{\max_i |W_{l,j,i}|}{2^{b-1} - 1}$$

均匀量化的噪声方差为：

$$\sigma^2_{l,j,g} \approx \frac{\Delta_{l,j,g}^2}{12}$$

对所有 group 和通道取均值，得到层 $l$ 的量化噪声先验 $\bar{q}_l$：

$$\bar{q}_{l,j} = \frac{1}{G}\sum_g \sigma^2_{l,j,g}$$

归一化为 $D_l = \text{diag}(\bar{q}_l / \mu_l)$，其中 $\mu_l = \text{mean}(\bar{q}_l)$。

### 5.3 参数加权梯度响应 (PWRGC)

用量化噪声先验加权梯度：

$$\rho(x) = \sum_l \sum_t \left\|D_l^{1/2} \cdot \frac{\partial \mathcal{L}(x)}{\partial h_l^{(t)}(x)}\right\|_2^2$$

**区别于 GEP 的 $S(x)$**：$S(x)$ 对所有层权重相同；$\rho(x)$ 在量化噪声大的层上赋予更高权重。

### 5.4 更新后的质量评分

$$Q_{\text{PWRGC}}(x) = \log(1 + \rho(x)) \cdot H_{\text{layer}}(x) \cdot \sqrt{H_{\text{token}}(x) \cdot R_{\text{len}}(x)}$$

其中：
- $H_{\text{layer}}(x)$：基于 $D_l$-加权后的层分布熵
- $H_{\text{token}}(x)$：token 级梯度强度的熵（度量时间维度均匀性）
- $R_{\text{len}}(x)$：序列长度正则化

### 5.5 理论依据

量化误差的二阶近似为：

$$\epsilon_l \approx \text{tr}(\Delta W_l^\top H_l \Delta W_l)$$

如果 $\Delta W_l$ 的分布与 $D_l$ 一致（量化噪声先验），则：

$$\mathbb{E}[\epsilon_l] \approx \text{tr}(D_l \cdot H_l)$$

因此，校准集对层 $l$ 的"有效贡献"应与 $D_l$ 联合度量。$D_l^{1/2} g_l$ 恰好度量了梯度在量化敏感方向上的投影。

### 5.6 残留问题

PWRGC 引入了量化噪声先验，但仍然把所有层**混合到单一特征向量**中做 logdet 选择：

$$\phi_{\text{PWRGC}}(x) = P^\top \cdot \text{normalize}\left(\begin{bmatrix} \alpha_1 D_1^{1/2} g_1(x) / \|D_1^{1/2} g_1(x)\| \\ \vdots \\ \alpha_L D_L^{1/2} g_L(x) / \|D_L^{1/2} g_L(x)\| \end{bmatrix}\right)$$

问题回到 4.7 节暴露的：**浅层梯度在混合特征向量中占主导地位，覆盖优化实际上只关照了浅层**。

---

## 6. 从全局覆盖到逐层覆盖

### 6.1 动机：浅层遮蔽深层的数学论证

设层 $l$ 的梯度特征贡献为 $\phi_l(x) = \alpha_l D_l^{1/2} g_l(x) / \|D_l^{1/2} g_l(x)\|$，混合特征为：

$$\phi(x) = P^\top \cdot \text{normalize}\left(\sum_l \phi_l(x)\right)$$

实验中观察到 $\|\phi_0(x)\| / \sum_l \|\phi_l(x)\| \in [0.93, 0.96]$（block 0 占总能量 93-96%），因此：

$$\phi(x) \approx \alpha_0 \phi_0(x) + \epsilon, \quad \|\epsilon\| \ll \|\alpha_0 \phi_0(x)\|$$

logdet 选择实际优化的是：

$$\log\det\left(\tau I + \sum_{x \in S} \phi_0(x)\phi_0(x)^\top + O(\epsilon)\right)$$

**即几乎只覆盖了 block 0 的方向，深层覆盖被忽视。**

### 6.2 解决方案：逐层独立覆盖矩阵

对每层 $l$ 维护独立的覆盖矩阵：

$$A_l = \tau_l I_p + \sum_{x \in S} s_l(x) \cdot \tilde{d}_l(x) \tilde{d}_l(x)^\top$$

其中：
- $\tilde{d}_l(x) = P_l^\top d_l(x) / \|P_l^\top d_l(x)\| \in \mathbb{R}^p$：层 $l$ 的投影梯度方向
- $d_l(x) = D_l^{1/2} g_l(x) / \|D_l^{1/2} g_l(x)\| \in \mathbb{R}^d$：层 $l$ 的归一化加权梯度方向
- $s_l(x)$：层 $l$ 的梯度强度权重

现在每层有自己的 $\log\det(A_l)$，深层不再被浅层淹没。

### 6.3 对抗性层选择

如何利用 $L$ 个独立的 $\log\det$？直接求和 $\sum_l \log\det(A_l)$ 会回到旧问题（强层贡献大、弱层贡献小）。

改用 **minimax** 准则——优先补当前最差的层：

$$x^* = \arg\max_x \min_{l \in [L]} \left(\gamma_l \cdot \Delta\log\det_l(x | S)\right)$$

其中 $\gamma_l = \|\Delta W_l\|_F^2 / \sum_{l'} \|\Delta W_{l'}\|_F^2$ 是层 $l$ 的量化噪声权重。

### 6.4 谱方差惩罚

minimax 准则过于激进——可能反复为同一个"最差层"选样本而忽略其他层。加入层间平衡项：

$$\text{penalty}(S) = \text{Var}_l\left(\log\frac{\det(A_l)}{\tau_l^p}\right)$$

### 6.5 HAAC 完整评分公式

$$\text{score}_{\text{HAAC}}(x | S) = \underbrace{Q(x)}_{\text{质量}} \times \underbrace{\left(1 - \exp\left(-\min_l \gamma_l \Delta\log\det_l(x|S)\right)\right)}_{\text{对抗新颖度}} \times \underbrace{\exp\left(-\lambda \cdot \text{Var}_l(\log\det(A_l^+))\right)}_{\text{谱平衡}}$$

### 6.6 理论保证

**核心定理（量化误差上界）**：

$$\epsilon_q(S) \le \sum_{l=1}^L \|\Delta W_l\|_F^2 \cdot \lambda_{\max}\left(H_l^* \cdot H_l(S)^{-1}\right)$$

HAAC 的 minimax 目标直接优化此上界中的 $\max_l$ 项。

**近似比**：HAAC 的贪心选择在 $K$ 步后满足：

$$\forall l, \quad \log\det(A_l^{(K)}) \ge (1 - 1/e) \cdot \log\det(A_l^{(\text{OPT}, K)})$$

### 6.7 实验结果：代理指标改善

| 模型 | HAAC 覆盖方差 | PWRGC 覆盖方差 | 方差改进 |
|------|-------------|---------------|---------|
| 0.6B | 低 | 高 | +22.16 |
| 4B | 低 | 高 | +51.77 |
| 8B | 低 | 高 | +26.95 |
| 9B | 低 | 高 | +427.07 |

HAAC **确实**在所有模型上改善了覆盖均匀性。

### 6.8 实验结果：最终精度下降 ❌

| 模型 | HAAC | PWRGC | 差距 |
|------|------|-------|-----|
| 0.6B | 31.53% | 31.96% | -0.43% |
| 4B | 58.68% | 58.89% | -0.22% |
| 8B | 62.25% | 62.83% | -0.58% |
| 9B | 66.20% | 66.34% | -0.14% |

**四个尺度一致：代理指标（覆盖方差）改善，最终精度（benchmark）下降。**

---

## 7. 偏差-方差分解与最终否证

### 7.1 为什么"更好的覆盖"导致"更差的精度"？

设目标校准分布为 $p(x)$（由候选池与 AutoRound 的 tuning objective 隐式决定），选中集合 $S$ 对应经验分布 $q_S(x)$。层 $l$ 的 Hessian 估计误差可做经典分解：

$$\mathbb{E}\left[\|\hat{H}_l(S) - H_l^*\|_F^2\right] = \underbrace{\|\mathbb{E}[\hat{H}_l(S)] - H_l^*\|_F^2}_{\text{bias}^2\text{ (分布偏差)}} + \underbrace{\mathbb{E}\left[\|\hat{H}_l(S) - \mathbb{E}[\hat{H}_l(S)]\|_F^2\right]}_{\text{variance (覆盖不足)}}$$

### 7.2 各方法在偏差-方差谱上的位置

| 方法 | bias（分布偏差） | variance（覆盖不足） | 策略 |
|------|----------------|---------------------|------|
| top-K GEP | 低（选高质量主流样本） | 高（可能高度冗余） | 纯偏差最小化 |
| MMGDC/PWRGC | 中（质量×新颖度折中） | 中（logdet 降低冗余） | 平衡 |
| HAAC | **高**（为补最差层偏离主密度） | **低**（逐层 minimax 确保覆盖） | 纯方差最小化 |

### 7.3 HAAC 偏差增大的机制

HAAC 的得分中 $\min_l \gamma_l \Delta\log\det_l$ 项会优先选择那些能补当前最差层的样本。这类样本的特征：

1. 梯度层剖面偏离候选池主密度中心（因为它们在"罕见层"上有异常强的响应）
2. 平均 log-probability 更低（模型对它们"不自信"）
3. 整体质量分数 $Q(x)$ 更低

它们虽然改善了覆盖均匀性，但把经验分布 $q_S$ 从"AutoRound 期望的典型输入分布"上**系统性地拉开了**。

### 7.4 否证定理

**定理（Coverage-only 非充分条件）**：

设 $S_1, S_2$ 为两个校准集，满足：

1. $S_1$ 比 $S_2$ 有更好的逐层覆盖：$\forall l, \log\det A_l(S_1) \ge \log\det A_l(S_2)$
2. 但 $S_1$ 的分布偏差更大：$\sum_l \|\hat{H}_l(S_1) - H_l^*\|_F^2 > \sum_l \|\hat{H}_l(S_2) - H_l^*\|_F^2 + c$

则当偏差增量 $c$ 超过覆盖改善带来的方差下降时：

$$\mathcal{R}(S_1) > \mathcal{R}(S_2)$$

即覆盖更好的集合反而有更高的量化风险。

### 7.5 完整闭环

$$\boxed{\text{梯度强度} \xrightarrow{\text{单层→多层}} \text{梯度剖面} \xrightarrow{\text{+熵}} \text{GEP} \xrightarrow{\text{+logdet}} \text{MMGDC} \xrightarrow{\text{+噪声先验}} \text{PWRGC} \xrightarrow{\text{+逐层}} \text{HAAC} \xrightarrow{\text{否证}} \text{偏差>覆盖}}$$

这条推导链的每一步都是对前一步缺陷的修复。但最终一步（HAAC）揭示了：**在这条链上继续增强覆盖度已经走到了尽头**——问题不在于覆盖不够好，而在于过度追求覆盖会系统性破坏分布匹配。

---

## 8. 完整公式演化对照表

| 阶段 | 方法 | 评分公式 | 信息维度 | 优化粒度 |
|------|------|---------|---------|---------|
| 1 | Pool-Center | $\cos(\tilde{p}, c) \cdot \exp(-\|\log s_0 - \mu\|)$ | 1层×隐维度 | 逐样本 |
| 2 | All-Block | $\cos(\tilde{z}, c_z) \cdot \exp(-\|\log S - \mu\|)$ | L层（对数） | 逐样本 |
| 3 | GEP | $\log(1+S) \cdot H_{\text{norm}}$ | L层+熵 | 逐样本 |
| 4 | MMGDC | $\sqrt{Q \cdot (1-e^{-\Delta\log\det})}$ | L层+logdet | 集合级 |
| 5 | PWRGC | $\log(1+\rho)\cdot H_l\cdot\sqrt{H_t\cdot R}$ + logdet | L层+噪声先验+logdet | 集合级 |
| 6 | HAAC | $Q\cdot(1-e^{-\min_l\gamma_l\Delta\log\det_l})\cdot e^{-\lambda\text{Var}}$ | 逐层独立+minimax | 集合级+逐层 |

### 每步跃迁的动机

| 跃迁 | 动机（前一步的缺陷） |
|------|-------------------|
| 1→2 | 单层无法区分深层衰减模式不同的样本 |
| 2→3 | 仅用方向相似度无法显式度量层间均匀性 |
| 3→4 | 逐样本打分导致集合内样本高度冗余 |
| 4→5 | 未区分各层量化敏感度差异 |
| 5→6 | 全局特征向量被浅层主导，深层覆盖被遮蔽 |
| 6→❌ | 过度追求覆盖均匀破坏了分布匹配（bias > variance） |

---

## 9. 结论：什么是稳定的，什么不是

### 9.1 整条链上经实验验证为稳定的结论

1. **梯度响应是有效的校准集质量信号**——在所有尺度上，梯度信号强且层分布均匀的样本确实比随机样本更好
2. **集合级优化优于逐样本选择**——logdet 去冗余在多数场景下带来 0.5-2% 的提升
3. **量化噪声先验有帮助**——PWRGC 的参数加权在多数场景下略优于无加权的 MMGDC
4. **层分布熵是有效的单样本质量指标**——$H_{\text{norm}}$ 与最终精度正相关

### 9.2 被否证的结论

1. ❌ **"更均匀的逐层覆盖一定带来更好的量化精度"**——四尺度一致否证
2. ❌ **"worst-layer-first 是对 logdet 的正确改进方向"**——引入的 bias 大于消除的 variance
3. ❌ **"自生成方法在小模型上可以通过更好的覆盖追上外部域"**——0.6B 上 HAAC (31.53%) 远低于 WikiText2 (35.10%)

### 9.3 当前的理解边界

在 $K=128$ 的极小样本量化校准设置下：

$$\text{总风险} = \underbrace{\text{bias}^2}_{\text{主导项}} + \underbrace{\text{variance}}_{\text{次要项}}$$

正确的优化目标不是纯覆盖最大化，而是：

$$\max_S \left[\underbrace{\text{density-match}(S, p_{\text{target}})}_{\text{低偏差}} + \alpha \cdot \underbrace{\text{coverage}(S)}_{\text{低方差}}\right]$$

其中 $\alpha$ 应随样本量 $K$ 增大而增大——当 $K$ 足够大时，偏差可以忽略，覆盖成为主导因素。但在 $K=128$ 时，**密度匹配优先于覆盖均匀性**。

### 9.4 没有稳定的校准集生成方法

截至全部 11 个阶段的实验，**不存在一个在所有模型尺度上都稳定优于简单外部域基线（如 WikiText2、GPQA）的校准集生成/选择方法**。

跨尺度最优方法因模型而异：
- 0.6B：beam_v3_concat（36.17%）
- 4B：gpqa_s0（60.97%）
- 8B：pile10k_i300（65.12%）
- 9B：beam_v3_concat（67.70%）

这不是"理论不够深"的问题，而是**校准集优化在当前 128-sample regime 下本质上是一个 bias-dominated 问题**，而偏差的方向因模型架构、参数量和训练数据的不同而不同。

---

*本文档记录了从最朴素的"梯度越强越好"到最精细的"逐层对抗覆盖"的完整推导链，以及每一步的动机、公式、实验验证和失败原因。推导链本身是正确的——每一步确实修复了前一步暴露的数学缺陷。但最终步揭示了整条链的根本假设（"覆盖度是校准集质量的充分代理"）是错误的。*
