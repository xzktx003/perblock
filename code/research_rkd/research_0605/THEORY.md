# 0605: Per-Block Band-RKL 蒸馏 — 理论推导

## 0. 问题设定

AutoRound 对第 $b$ 个 transformer block 做 **per-block** 量化微调：仅优化该 block 内各层的 rounding 参数 $\theta_b$，其余权重固定。

记 block 输出 hidden 为 $h_b(x)$（FP 教师）与 $\hat{h}_b(x)$（量化学生），$x$ 来自校准集。

为在**词表空间**比较下一 token 分布，定义共享投影（与 0518/0525 一致）：

$$
\pi(h) = \mathrm{softmax}\!\left(\frac{W_{\mathrm{head}}\,\mathrm{Norm}(h)}{\tau}\right) \in \Delta^{V-1}
$$

其中 $\mathrm{Norm}$ 为模型**最终** RMSNorm，$W_{\mathrm{head}}$ 为 LM head，$\tau=0.65$ 为温度。

对每个 block、每个采样位置，令 $p=\pi(h_b)$，$q=\pi(\hat{h}_b)$。优化目标为分布散度 $\mathcal{D}(q\|p)$ 或其与 MSE 的混合。

**为何每层都接 Norm+Head**：中间层 hidden 不在词表空间；不接 head 则无法定义「下一 token 条件分布」，只能回退到 hidden MSE。投影 $\pi$ 是把 block 输出映射到与 FP 教师**同一可观测空间**的最小假设，等价于用冻结的 readout 层做线性探测（probe）。

---

## 1. 反向 KL 的标准性质

对离散分布 $p,q \in \Delta^{n-1}$（$\sum_i p_i=\sum_i q_i=1$，$p_i,q_i>0$）：

$$
\mathrm{KL}(q\|p) = \sum_{i=1}^{n} q_i \log\frac{q_i}{p_i} \;\ge\; 0
$$

等号成立当且仅当 $q=p$。梯度（对 $q_i$）：

$$
\frac{\partial\,\mathrm{KL}(q\|p)}{\partial q_i} = \log\frac{q_i}{p_i} + 1
$$

**Mode-seeking 语义**：当 $q_i>0$ 且 $p_i\to 0$ 时，$\log(q_i/p_i)\to +\infty$，强烈惩罚学生在教师认为不可能处的质量。这是 RKL 用于蒸馏的正当动机——**前提是 $p_i$ 取真实概率，而非人为 clip**。

---

## 2. Naive-RKL（0601）为何 loss 可为负

0601 实现（在 FP 排序 top-$K$ 上）：

$$
L_{\mathrm{naive}} = \sum_{i\in\mathcal{K}} q_i \log\frac{q_i}{\max(p_i,\varepsilon)}, \quad \varepsilon=10^{-8}
$$

其中 $\mathcal{K}$ 为 top-$K$ 索引集，**未**对 $\{q_i\}_{i\in\mathcal{K}}$ 重归一化。

### 2.1 非单纯形上的「假 KL」

记 $Q_\mathcal{K}=\sum_{i\in\mathcal{K}} q_i$，$P_\mathcal{K}=\sum_{i\in\mathcal{K}} p_i$。完整词表上 $\sum_{i=1}^V p_i=\sum_{i=1}^V q_i=1$，但通常 $P_\mathcal{K}, Q_\mathcal{K} \ll 1$（$K=64$，$\tau=0.65$ 时头部质量约 $0.3\sim0.6$）。

$L_{\mathrm{naive}}$ **不是** $\Delta^{K-1}$ 上的 KL。存在构造使之为负：当 $Q_\mathcal{K} \ll P_\mathcal{K}$ 且各项 $\log(q_i/p_i)<0$ 占主导时，加权和可为负。

**0605 实测**：Qwen3-8B 全部 35 个 logged block 的末 loss 均为负（均值 **-0.170**），与 exp2 训练日志一致。这直接违反 $\mathrm{KL}\ge 0$，证明优化目标非法。

### 2.2 绝对 clip 制造虚假梯度

当真实 $p_i \sim 10^{-12}$、$q_i \sim 10^{-2}$ 时，clip 后 $\log(q_i/\varepsilon) \sim \log(10^{6})\approx 14$。probe 分析（0602，`qwen3_8b_qp_summary.json`）：

| 指标 | W4-MSE | Naive-RKL |
|------|--------|-----------|
| $\max\log(q/p)$ | 3.42 | **10.08** |
| 朴素 RKL 目标贡献 $\sum q\log(q/p)$ | +0.0019 | **-0.218** |

Naive 的负贡献与负训练 loss 一致：优化器在「奖励」某些 rank 上的比率项，而非对齐分布。

### 2.3 与下游崩溃的因果链

非法目标 → 每层 rounding 学到与 FP 流形无关的局部最优 → 误差经 36 层累积 → GSM8K/BBH 等长链任务崩溃（exp2 全量：mean **0.4005**，GSM8K **0.0227**，BBH **0.0003**）。**主因是 loss 定义，而非 W4 rounding 表达能力不足。**

---

## 3. Band-RKL：对完整 KL 的一致截断

### 3.1 Band 构造

对 FP 概率 $p$，取 top-$K$ 索引 $\pi_1,\ldots,\pi_K$，定义 **$(K{+}1)$ 维 band 分布**：

$$
\tilde{p}_i = p_{\pi_i},\; i=1,\ldots,K; \qquad \tilde{p}_{K+1} = 1-\sum_{i=1}^{K} p_{\pi_i}
$$

$$
\tilde{q}_i = q_{\pi_i},\; i=1,\ldots,K; \qquad \tilde{q}_{K+1} = 1-\sum_{i=1}^{K} q_{\pi_i}
$$

再归一化 $\tilde{p}\leftarrow \tilde{p}/\sum_i \tilde{p}_i$，$\tilde{q}\leftarrow \tilde{q}/\sum_i \tilde{q}_i$，落入 $\Delta^{K}$。

**Band-RKL**：

$$
L_{\mathrm{band}} = \mathrm{KL}(\tilde{q}\|\tilde{p}) = \sum_{i=1}^{K+1} \tilde{q}_i \log\frac{\tilde{q}_i}{\tilde{p}_i} \;\ge\; 0
$$

这是对全词表 KL 的 **一致截断**：保留 FP 排序下头部质量 + 尾部总质量（tail bucket），与 overlap 的 band 支撑集相同，梯度语义明确。

### 3.2 相对 $p$ 下界（可选）

当 $q_i\gg p_i$ 且 $p_i$ 极小时，$\log(\tilde{q}_i/\tilde{p}_i)$ 仍可能很大。相对下界：

$$
\tilde{p}'_i = \max\!\left(\tilde{p}_i,\; \eta\cdot\max_j \tilde{p}_j\right), \quad \eta=10^{-3}
$$

再对 $\tilde{p}'$ 归一化。这**不是**截断 KL 本身，而是对数值极小的 $p_i$ 施加与峰值成比例的下界，避免绝对 $\varepsilon$ 在 $p_i\ll\varepsilon$ 时把比率抬到 $\mathcal{O}(10)$。

---

## 4. 梯度路径与学习率

### 4.1 链式法则

Rounding 参数 $\theta_b$ 影响 $\hat{h}_b$，进而影响 $q=\pi(\hat{h}_b)$：

$$
\frac{\partial L}{\partial \theta_b} = \sum_i \frac{\partial L}{\partial q_i}\cdot \frac{\partial q_i}{\partial \hat{h}_b}\cdot \frac{\partial \hat{h}_b}{\partial \theta_b}
$$

其中 $\partial q/\partial \hat{h}$ 经 **Norm + $W_{\mathrm{head}}$**（维度 $V\times d$，$V\sim 10^5$）反传，幅度通常大于 hidden MSE 路径（直接 $\partial \hat{h}/\partial\theta$）。

对 RKL：$\partial\mathrm{KL}/\partial q_i = \log(q_i/p_i)+1$。深层 block 上 $q,p$ 差异更大（0605：band_rkl layer 8 init $\sim 0.39$，末层仍 $\sim 0.08$），梯度范数更大。

### 4.2 学习率缩放

AutoRound 默认 $\mathrm{lr}=1/\mathrm{iters}=0.005$（iters=200）对 MSE 稳定。对分布目标，有效步长 $\mathrm{lr}\cdot\|\nabla_\theta L_{\mathrm{dist}}\|$ 偏大。

**经验规则**：令 $\mathrm{lr}_{\mathrm{dist}} = \alpha/\mathrm{iters}$，$\alpha\in(0,1]$。0605 取 $\alpha=0.25$ 时，末 loss 均值从 **0.109** 降至 **0.044**，深层（layer 20–35）均值从 **0.077** 降至 **0.031**，收敛更平。

---

## 5. MSE 锚定：约束搜索域

纯分布目标在 per-block 量化中存在**退化解**：hidden 偏离 FP 流形后，$\pi(\hat{h})$ 可趋于退化（0602 CH-RKL loss→0），使分布 loss 极小但下游崩溃。

混合目标：

$$
L = \underbrace{\| \hat{h}_b - h_b \|^2}_{L_{\mathrm{MSE}}} + \lambda\,\underbrace{\mathrm{KL}(\tilde{q}\|\tilde{p})}_{L_{\mathrm{band}}}, \quad \lambda=0.05
$$

等价于在 MSE 可行域附近做分布修正；$\lambda$ 小保证优化不会远离 hidden 几何。

**深层现象**：MSE+Band-RKL 在 layer 0–10 总 loss $\sim 10^{-3}$，但 layer 30–35 升至 **0.99–3.57**。因深层 $\hat{h}$ 接近最终 logits，微小 rounding 误差经 $\pi$ 放大，$L_{\mathrm{band}}$ 激增；MSE 项仍约束 hidden，但 $\lambda L_{\mathrm{band}}$ 在深层可主导总 loss。这解释了为何深层需要更小 lr 或更小 $\lambda$。

---

## 6. 与 0602「trick」的区分

| 方法 | 是否合法 KL | 本质 |
|------|------------|------|
| Naive-RKL | ✗ | 未归一化 top-K + 绝对 clip |
| T-RKL / Band-RKL | ✓ | 单纯形上标准 RKL |
| CH-RKL | ✗（非 KL） | 有界启发式惩罚，易塌缩 |
| MSE+Band-RKL | ✓（分布项） | 约束域内的合法 KL 辅助 |

0605 的核心修正**只有一条**：在合法支撑集上算 RKL。相对 $p$ 下界与 lr 缩放是数值稳定与优化动力学的自然推论，不是独立 trick。

---

## 7. 实验矩阵与判据

| 代号 | 目标 | lr |
|------|------|-----|
| naive_rkl | $L_{\mathrm{naive}}$ | $1/\mathrm{iters}$ |
| band_rkl | $\mathrm{KL}(\tilde{q}\|\tilde{p})$ | $1/\mathrm{iters}$ |
| band_rkl_lr025 | 同上 | $0.25/\mathrm{iters}$ |
| band_rkl_rel | 同上 + $\eta=10^{-3}$ 相对 $p$ | $1/\mathrm{iters}$ |
| mse_band_rkl | $L_{\mathrm{MSE}}+0.05\,L_{\mathrm{band}}$ | $1/\mathrm{iters}$ |

**训练判据**：band 系列 loss $\ge 0$、无 NaN、无 CH 式全局塌缩。  
**下游判据**：十任务 mean $\ge 0.65$，且相对 W4-MSE $\ge -0.02$。

---

## 8. 0605 训练结果摘要（Qwen3-8B）

| 方法 | init mean | final mean | 负 loss block |
|------|-----------|------------|---------------|
| Naive-RKL | -0.029 | **-0.170** | **35/35** |
| Band-RKL | 0.376 | 0.109 | 0/35 |
| Band-RKL (lr×0.25) | 0.220 | **0.044** | 0/35 |
| Band-RKL (rel-p) | 0.342 | 0.133 | 0/35 |
| MSE+Band-RKL | 2.310 | 0.448 | 0/35 |

深层 block（layer 20–35）末 loss 均值：Naive **-0.173**；Band-RKL **0.077**；lr×0.25 **0.031**；MSE+Band **0.997**（深层分布项主导）。

**结论（训练侧）**：修正 band 后 RKL 满足非负性与可收敛性；Naive 失败确系 loss 非法，而非「RKL 不适合量化」。
