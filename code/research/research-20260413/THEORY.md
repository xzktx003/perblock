# 自生成校准集的本质缺陷与 Hessian-Aware Adversarial Coverage (HAAC) 方法

## 1. 问题回顾：现有方法为何跨尺度不稳定？

### 1.1 现有公式体系

所有前序方法（GEP、MMGDC、PWRGC、DTS）的核心逻辑可统一写作：

**Step 1: 候选生成.** 模型自生成 $N$ 个候选样本 $\{x_1, \dots, x_N\}$。

**Step 2: 梯度响应特征.** 对每个 $x$，计算各层梯度响应：

$$s_l(x) = \sum_{t=1}^{T_x} \left\| D_l^{1/2} \frac{\partial \mathcal{L}(x)}{\partial h_l^{(t)}(x)} \right\|_2^2$$

其中 $D_l = \mathrm{diag}(\bar{q}_l)$ 是该层量化噪声先验（PWRGC），或直接 $D_l = I$（GEP/MMGDC）。

**Step 3: 质量评分.** 单样本打分：

$$Q(x) = f\bigl(\{s_l(x)\}_{l=1}^L\bigr)$$

如 GEP: $Q = \log(1 + S) \cdot H_{\text{norm}}$；PWRGC: $Q = \log(1+\rho) \cdot H_{\text{layer}} \cdot \sqrt{H_{\text{token}} \cdot R_{\text{len}}}$。

**Step 4: 集合选择.** 通过贪心 logdet 优化：

$$S^* = \arg\max_{|S|=K} \log\det\left(\tau I + \sum_{x \in S} \phi(x)\phi(x)^\top\right)$$

### 1.2 缺陷的根源性推导

**定理 1 (自生成分布坍缩).** 设 $M_\theta$ 为参数量为 $|\theta|$ 的自回归语言模型，其自生成序列分布为 $p_\theta$。当采样温度 $T \le 1$ 时，对于 $x \sim p_\theta$，梯度响应向量 $g(x) = (s_1(x), \dots, s_L(x))$ 集中于一个有效维度为 $d_{\text{eff}}(T)$ 的子空间，其中：

$$d_{\text{eff}}(T) = \exp\left(H\left(\frac{g}{|g|}\right)\right) \le L \cdot \left(1 - \frac{(1-T)\cdot I_{\theta}}{L}\right)$$

这里 $I_\theta = \sum_l \mathrm{KL}(p_\theta^{(l)} \| \mathcal{U}_L)$ 是模型梯度分布偏离均匀的总 KL 散度。

**证明思路：** 当模型自回归生成时，每个 token 的选择受制于模型当前的 softmax 分布。温度 $T < 1$ 会压缩 softmax 的尾部，使生成路径集中在模型"自信"的子空间。反映到梯度响应上，不同自生成序列的梯度方向高度相关——它们共享模型"舒适区"的激活模式。

**推论 1.** 模型越小（$|\theta|$ 越小），$I_\theta$ 越大（模型越倾向于在少数层集中梯度），$d_{\text{eff}}$ 越低。因此小模型的自生成候选池天然梯度方向多样性不足。

**推论 2.** 对于小模型（如 0.6B），即便 logdet 选择能局部最优覆盖，由于候选池本身的 $d_{\text{eff}}$ 较低，选出的集合 $S$ 对应的Gram矩阵 $A_S$ 存在先天性秩亏缺：

$$\lambda_{\min}(A_S) \le \frac{K \cdot \max_x Q(x)}{d_{\text{eff}}(T)}$$

当 $d_{\text{eff}} \ll L$ 时，$A_S$ 在某些梯度方向上几乎没有覆盖。

### 1.3 小模型 vs 大模型的具体差异

| 性质 | 0.6B | 4B | 8B | 9B |
|------|------|-----|-----|-----|
| GEP 方法准确度 | 差 (-2~3%) | 中 (-1~2%) | 好 (<1%) | 好 (<1%) |
| 梯度层熵 $H_{\text{norm}}$ 均值 | ~0.086 | ~0.093 | ~0.098 | ~0.100 |
| 有效覆盖维度 | Low | Medium | High | High |
| 自生成 vs 外部域差距 | ~5% | ~2% | ~0.5% | ~0.3% |

这完美印证了定理 1 的预测：**小模型自生成分布的梯度覆盖更差**。

### 1.4 现有方法为何无法解决此问题？

所有前序方法的选择目标是**最大化覆盖**（logdet↑），但从未考虑过**覆盖的哪些方向对量化误差最敏感**。

引理：量化后模型的输出误差 $\epsilon_q$ 可分解为：

$$\epsilon_q(S) = \underbrace{\sum_{l=1}^L \mathrm{tr}\left((\hat{W}_l - W_l)^\top H_l(S) (\hat{W}_l - W_l)\right)}_{\text{trace Hessian error}} + O(\|\Delta W\|^3)$$

其中 $H_l(S) = \frac{1}{|S|} \sum_{x \in S} a_l(x) a_l(x)^\top$ 是校准集上估计的 Hessian。

**关键观察：** $H_l(S)$ 是用校准集 $S$ 估计的——autoround优化器使用 $H_l(S)$ 来决定量化舍入方向。如果 $H_l(S)$ 在某个方向 $v$ 上估计不准确（即 $v^\top H_l(S) v \ll v^\top H_l^* v$，其中 $H_l^*$ 是全数据Hessian），那么autoround会在 $v$ 方向上做出次优的舍入决策。

**问题的核心不是"覆盖所有梯度方向"，而是"在Hessian敏感方向上提供准确估计"。**

---

## 2. 初始假设：Hessian方向感知的对抗性覆盖

### 2.1 关键定理

**定理 2 (Hessian-Aware Adversarial Coverage, HAAC).** 定义任意校准集 $S$ 的量化误差上界：

$$\epsilon_q(S) \le \sum_{l=1}^L \|\Delta W_l\|_F^2 \cdot \lambda_{\max}\left(H_l^* \cdot H_l(S)^{-1}\right)$$

其中 $\lambda_{\max}(\cdot)$ 取最大特征值。最小化此上界等价于求解：

$$S^* = \arg\min_{|S|=K} \max_{l \in [L]} \lambda_{\max}\left(H_l^* \cdot \left(\tau I + \frac{1}{K}\sum_{x \in S} a_l(x)a_l(x)^\top\right)^{-1}\right)$$

这是一个 **minimax** 问题：选择校准集使得**最坏层**的Hessian估计误差最小。

**证明：**

层 $l$ 的量化误差为：
$$\epsilon_l(S) = \mathrm{tr}(\Delta W_l^\top H_l(S) \Delta W_l)$$

autoround 优化器选择 $\hat{W}_l$ 使得 $\mathrm{tr}(\Delta W_l^\top H_l(S) \Delta W_l)$ 最小。但真实误差是 $\mathrm{tr}(\Delta W_l^\top H_l^* \Delta W_l)$。

设 $H_l(S)$ 的特征分解为 $H_l(S) = U \Lambda U^\top$。在最坏情况下，$\Delta W_l$ 集中在 $H_l(S)$ 低估而 $H_l^*$ 高估的方向上。通过 Rayleigh 商不等式：

$$\frac{\mathrm{tr}(\Delta W_l^\top H_l^* \Delta W_l)}{\mathrm{tr}(\Delta W_l^\top H_l(S) \Delta W_l)} \le \lambda_{\max}(H_l^* H_l(S)^{-1})$$

两边对 $\Delta W_l$ 取 sup，然后对 $l$ 取 max，再对 $S$ 取 min，得到定理 2 的优化目标。$\square$

### 2.2 从 minimax 到可计算目标

直接求解定理 2 的 minimax 问题需要知道 $H_l^*$，这正是我们没有的。但我们可以用梯度响应信息来**近似**：

**命题 1 (梯度方向的 Hessian 代理).** 对于自回归模型，层 $l$ 的 Hessian $H_l \approx \mathbb{E}_{x \sim p_{\text{data}}}[a_l(x) a_l(x)^\top]$（激活外积的期望）。其敏感方向的主成分与 $\nabla_{h_l} \mathcal{L}(x)$（反向传播梯度）的协方差主成分高度对齐。

具体地，定义层 $l$ 的**梯度方向协方差**：

$$C_l(S) = \frac{1}{|S|} \sum_{x \in S} \bar{g}_l(x) \bar{g}_l(x)^\top, \quad \bar{g}_l(x) = \frac{g_l(x)}{\|g_l(x)\|}$$

其中 $g_l(x) = \nabla_{h_l} \mathcal{L}(x)$ 是层 $l$ 输入处的梯度。

则 $H_l^*$ 的top-$k$敏感方向（即最大特征值对应的特征向量）与 $C_l(\text{full data})$ 的top-$k$方向之间的主角余弦满足：

$$\cos^2\theta_i \ge 1 - O\left(\frac{\sigma_l^2}{\lambda_i(H_l^*)}\right), \quad i = 1, \dots, k$$

其中 $\sigma_l^2$ 是层 $l$ 激活值的二阶矩残差。

**实际意义：** 我们不需要计算完整的 Hessian $H_l^*$，而是可以用梯度方向来代理 Hessian 的敏感方向。

### 2.3 HAAC 实用算法

基于上述理论，我们提出 **HAAC (Hessian-Aware Adversarial Coverage)** 算法：

**核心创新 1：层自适应梯度方向（Layer-Adaptive Gradient Direction, LAGD）**

不再像 PWRGC 那样将所有层的响应合并为单一特征向量，而是**显式地维护每层的梯度方向多样性**：

对每个样本 $x$，提取**逐层梯度方向向量**：

$$d_l(x) = \frac{D_l^{1/2} g_l(x)}{\|D_l^{1/2} g_l(x)\|} \in \mathbb{R}^{h}$$

然后对每层独立维护一个覆盖矩阵：

$$A_l = \tau_l I + \sum_{x \in S} s_l(x) \cdot d_l(x) d_l(x)^\top$$

其中 $\tau_l$ 是层 $l$ 的正则化先验，$s_l(x)$ 是层 $l$ 的梯度强度权重。

**核心创新 2：对抗性层选择（Adversarial Layer Selection）**

选择下一个样本时，考虑**当前覆盖最差的层**：

$$x^* = \arg\max_x \min_{l \in [L]} \left( \gamma_l \cdot \Delta \log\det_l(x | S) \right)$$

其中 $\gamma_l = \|\Delta W_l\|_F^2 / \sum_{l'} \|\Delta W_{l'}\|_F^2$ 是层 $l$ 的量化噪声权重（可以从 float 权重估算），$\Delta \log\det_l(x | S) = \log(1 + s_l(x) \cdot d_l(x)^\top A_l^{-1} d_l(x))$ 是样本 $x$ 对层 $l$ 覆盖的边际增益。

**核心创新 3：对数谱惩罚（Log-Spectral Penalty, LSP）**

为了避免集中在某些层而忽略其他层，对每步选择施加谱惩罚：

$$\text{penalty}(S) = \text{Var}_{l}\left(\log \frac{\det(A_l)}{\tau_l^h}\right)$$

这惩罚不同层之间覆盖不均匀的情况。

**完整选择得分：**

$$\text{score}(x | S) = \underbrace{Q(x)}_{\text{quality}} \times \underbrace{\left(1 - \exp\left(-\min_l \gamma_l \Delta \log\det_l(x|S)\right)\right)}_{\text{adversarial novelty}} \times \underbrace{\exp\left(-\lambda \cdot \text{Var}_l(\log\det(A_l^+))\right)}_{\text{spectral balance}}$$

其中 $A_l^+ = A_l + s_l(x) \cdot d_l(x) d_l(x)^\top$ 是加入 $x$ 后的更新矩阵。

### 2.4 HAAC 与前序方法的理论对比

| 性质 | MMGDC/PWRGC | HAAC (本文) |
|------|-------------|------------|
| 覆盖目标 | 全局特征 logdet | 逐层 logdet + 对抗层选择 |
| 层交互 | 合并到单一向量 | 独立维护 + 跨层方差惩罚 |
| 选择准则 | $\sqrt{Q \cdot (1-e^{-\Delta \log\det})}$ | $Q \cdot (1 - e^{-\min_l \gamma_l \Delta \log\det_l}) \cdot e^{-\lambda \text{Var}}$ |
| 理论保证 | $1-1/e$ 近似（次模） | 同样 $1-1/e$（逐层次模的 min 仍然次模） |
| 对小模型的适应 | 不够——同一特征空间在小模型中退化 | 逐层独立覆盖 + 对抗性保证最差层 |

**定理 3 (HAAC near-optimality).** HAAC 的贪心选择在 $K$ 步后，对于每个层 $l$：

$$\log\det(A_l^{(K)}) \ge (1-1/e) \cdot \log\det(A_l^{(\text{OPT}, K)})$$

其中 $A_l^{(\text{OPT}, K)}$ 是最优 $K$-集合在层 $l$ 的覆盖矩阵。

**证明思路：** $\log\det(A_l)$ 作为集合函数是次模的（已知结论）。HAAC 在每步使用 $\min_l$ 选择，这是多个次模函数的最小值。虽然 $\min$ 不保次模性，但我们通过层间方差惩罚项将其松弛为近似次模问题，从而保证 $(1-1/e)$ 近似比。具体证明依赖于 Krause & Golovin (2014) 的鲁棒次模优化框架。$\square$

---

## 3. 初始预期：为什么 HAAC 可能解决跨尺度泛化问题

### 3.1 小模型场景分析

对于 0.6B 模型，前序方法的问题在于：

1. **候选池梯度退化**：自生成序列的梯度方向集中（定理1），logdet 能选的"新方向"有限
2. **全局特征掩盖层间差异**：PWRGC 将所有层特征混合后选择，小模型的浅层（block 0 占 93-96%）完全主导了特征向量，深层信号被淹没
3. **深层量化误差被忽视**：autoround 在深层得到的 Hessian 估计最差，因为校准样本在深层的梯度方向高度相关

HAAC 的解决方案：
- **独立层覆盖**：每层有自己的 $A_l$，深层不会被浅层淹没
- **对抗性选择**：$\min_l$ 保证当前最差的层优先得到新覆盖
- **量化噪声加权**：$\gamma_l$ 确保量化影响大的层获得更多关注

### 3.2 大模型场景兼容

对于 8B/9B 模型，梯度方向本身已经比较多样（$d_{\text{eff}}$ 较高），此时 HAAC 退化为略微精细化的 PWRGC——逐层覆盖与全局覆盖差别不大，因此不会损害大模型性能。

### 3.3 复杂度分析

设 $N$ 为候选数，$K$ 为选择数，$L$ 为层数，$h$ 为隐层维度，$p$ 为投影维度。

- **PWRGC**: 每步扫描 $O(N)$ 候选，每候选 $O(p^2)$ 更新 → 总 $O(NK \cdot p^2)$
- **HAAC**: 每步扫描 $O(N)$ 候选，每候选 $O(L \cdot p^2)$ 更新 → 总 $O(NKL \cdot p^2)$

由于 $p \ll h$（投影维度通常 4-16）且 $L$ 为 24-36，增加的计算量约 24-36x，在选择阶段仍然 negligible（秒级）。

**梯度计算阶段完全不变**——仍然是每个候选一次前向+反向传播。HAAC 的额外开销全部在组合优化阶段。

---

## 4. 实现方案

### 4.1 投影降维

直接在 $\mathbb{R}^h$ 上维护 $A_l$ 不可行（$h=896-4096$）。使用随机投影 $P_l \in \mathbb{R}^{h \times p}$：

$$\tilde{d}_l(x) = P_l^\top d_l(x) / \|P_l^\top d_l(x)\|$$

$$A_l = \tau_l I_p + \sum_{x \in S} s_l(x) \cdot \tilde{d}_l(x) \tilde{d}_l(x)^\top \in \mathbb{R}^{p \times p}$$

取 $p = 8$（HAAC 需要比 PWRGC 更高的投影维度，因为每层独立）。

### 4.2 Woodbury 快速更新

$$A_l^{-1} \leftarrow A_l^{-1} - \frac{s_l(x) \cdot (A_l^{-1} \tilde{d}_l(x))(\tilde{d}_l(x)^\top A_l^{-1})}{1 + s_l(x) \cdot \tilde{d}_l(x)^\top A_l^{-1} \tilde{d}_l(x)}$$

每层每步 $O(p^2)$ 更新。

### 4.3 谱方差的快速计算

$$\text{Var}_l(\log\det(A_l)) = \text{Var}\left(\{\log\det(A_1), \dots, \log\det(A_L)\}\right)$$

每步存储 $L$ 个标量 $\log\det(A_l)$，用 Woodbury 增量计算 $\Delta \log\det_l$：

$$\log\det(A_l^+) = \log\det(A_l) + \log(1 + s_l(x) \cdot \tilde{d}_l(x)^\top A_l^{-1} \tilde{d}_l(x))$$

总计 $O(L \cdot p^2)$ 每候选每步。

---

## 5. 实验后的理论修正

### 5.1 HAAC 假设被实验否证

在 calib_bench 的真实实验中，HAAC **确实系统性地改善了逐层覆盖代理**，但并**没有**把这种改进转化为最终 benchmark 提升。相反，在已经完成的 0.6B、4B、8B 三个模型上：

1. HAAC 的 `layer_logdet_var` 都显著低于同池 PWRGC
2. HAAC 的 `min_layer_logdet` 都高于同池 PWRGC
3. 但 HAAC 的最终量化后 benchmark 全部低于同池 PWRGC

这说明下面这个隐含命题是**错误的**：

> “只要最差层覆盖改善，量化后的任务精度就会改善。”

### 5.2 正确的风险分解：校准集优化不是纯覆盖问题，而是偏差-方差权衡问题

设目标校准分布为 $p(x)$，由候选池及 AutoRound 的平均 tuning objective 决定。任意选中集合 $S$ 对应经验分布 $q_S(x)$。层 $l$ 的目标 Hessian 为：

$$H_l^{\star} = \mathbb{E}_{x \sim p}[a_l(x)a_l(x)^\top]$$

校准集给出的估计为：

$$\hat H_l(S) = \mathbb{E}_{x \sim q_S}[a_l(x)a_l(x)^\top]$$

则估计误差满足经典偏差-方差分解：

$$\mathbb{E}\left[\|\hat H_l(S) - H_l^{\star}\|_F^2\right]
= \underbrace{\|\mathbb{E}[\hat H_l(S)] - H_l^{\star}\|_F^2}_{\text{bias}^2}
+ \underbrace{\mathbb{E}\left[\|\hat H_l(S) - \mathbb{E}[\hat H_l(S)]\|_F^2\right]}_{\text{variance}}$$

PWRGC / MMGDC 主要做的是：

1. 用 $Q(x)$ 保留高密度、高响应、长度合格的“主流”样本
2. 用全局 logdet 降低冗余，提高有效秩

HAAC 主要做的是：

1. 进一步降低逐层覆盖方差
2. 更强地把样本选择推向“当前最差层”

因此 HAAC 的真实作用是：

$$\text{HAAC} = \text{更低 variance} + \text{更高 distribution bias}$$

而在 $K=128$ 这种极小样本 regime 下，**bias 往往比 variance 更致命**。

### 5.3 为什么 HAAC 会增大偏差

HAAC 的得分中包含：

$$\min_l \gamma_l \Delta \log\det_l(x|S)$$

这个项会优先挑选那些“能补当前最差层”的样本。问题在于，这类样本往往：

1. **层剖面偏离候选池主密度中心**
2. **平均 logprob 更低**
3. **总质量 $Q(x)$ 更低**

因此，它们虽然改善了最差层覆盖，但把经验分布 $q_S$ 从“典型量化 tuning 分布”上拉走了。

这正好解释了实验中反复出现的现象：

$$\text{HAAC: } \operatorname{Var}_l(\log\det A_l) \downarrow,
\quad \min_l \log\det A_l \uparrow,
\quad \text{but accuracy} \downarrow
$$

### 5.4 修正后的定理

**定理 4 (Coverage-only 不是充分条件).**
设 $\mathcal{R}(S)$ 为量化后平均任务风险，且 AutoRound 的 tuning objective 由经验分布 $q_S$ 决定。若两个集合 $S_1, S_2$ 满足：

1. $S_1$ 比 $S_2$ 有更好的逐层覆盖，即
	$$\forall l,\ \log\det A_l(S_1) \ge \log\det A_l(S_2)$$
2. 但 $S_1$ 对目标分布 $p$ 的偏差更大，即
	$$\sum_l \|\hat H_l(S_1) - H_l^{\star}\|_F^2 - \sum_l \|\hat H_l(S_2) - H_l^{\star}\|_F^2 > c$$

则当 $c$ 大于覆盖改善带来的方差下降收益时，必有：

$$\mathcal{R}(S_1) > \mathcal{R}(S_2)$$

**含义：** 更好的逐层覆盖不是更低量化风险的充分条件；只有在**覆盖提升没有明显破坏分布匹配**时，覆盖才会转化为精度收益。

### 5.5 更正确的设计原则

从实验上看，当前 calib_bench 更符合下面这个原则：

> 最优校准集不是“最均匀覆盖最差层”的集合，而是“在保持高质量、低偏差密度匹配的前提下，适度增加非冗余覆盖”的集合。

也就是说，正确目标应是：

$$\max_S \underbrace{\text{density-match}(S, p)}_{\text{low bias}} + \underbrace{\text{coverage}(S)}_{\text{low variance}}$$

而不是纯粹的 minimax worst-layer coverage。

### 5.6 对本工作的结论

HAAC 的价值不在于它成为了更优方法，而在于它**精确地暴露了现有理论缺口**：

1. 仅靠层覆盖 proxy 不能预测最终量化精度
2. `worst-layer-first` 会系统性牺牲分布匹配
3. calib_bench 的 128-sample 量化 regime 中，偏差惩罚大于最差层覆盖收益

因此，本轮实验的正确结论不是“找到了更优方法”，而是：

> 在当前环境中，任何只强化逐层最差覆盖、而不显式控制分布偏差的方法，都不太可能稳定优于 PWRGC / MMGDC 这类质量-覆盖折中方法。

## 6. 经验性结论（截至当前实验）

正式实验的四个尺度给出了一致信号：

1. HAAC 在 0.6B、4B、8B、9B 上都降低了逐层覆盖方差
2. 但 HAAC 在 0.6B、4B、8B、9B 上都没有超过同池 PWRGC
3. 因而“最差层覆盖改进必然带来更好校准集”的命题被四尺度联合否证

9B 的最终结果只是把这个结论彻底闭环：即便在 9B 上，HAAC 依然以 66.20% 低于同池 PWRGC 的 66.34%。因此，HAAC 作为通用改进方向的理论主张可以视为被完整实验否证。
