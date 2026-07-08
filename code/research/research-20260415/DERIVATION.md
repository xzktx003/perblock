# Weight-Gradient Observation & WGI Metric Research

## 1. 研究动机

此前的研究在不同尺度的模型上尝试了多种校准集生成策略（GEP、ACS、DTS、HAAC），
但发现**没有一种生成方法能在 0.6B–9B 全尺度上稳定优于外部基准数据集**。

本次研究改变思路：**先观察，再建模**。
- 不再从数据输入点梯度 $\partial L / \partial x$ 入手（反映的是特征敏感性）
- 而是直接观察 **权重梯度** $\partial L / \partial W$（反映的是量化扰动敏感性）

核心问题：**能否从权重梯度的分布特征中提取一个稳定的 metric，
用于评价校准集质量？**

---

## 2. 观察方案

### 2.1 实验设置

| 项目 | 设置 |
|------|------|
| 模型 | Qwen3-0.6B (28L), Qwen3-4B (36L), Qwen3-8B (36L), Qwen3.5-9B (36L) |
| 校准集 | GPQA, GSM8K, HumanEval, MMLU (128 samples × 512 tokens) |
| 观测量 | 每层每个 Linear 模块的 $\|\partial L / \partial W\|_F$ |
| 分解 | Attention (q/k/v/o_proj) vs MLP (gate/up/down_proj) |

### 2.2 权重梯度的物理意义

对于一个 Linear 层 $y = Wx + b$，量化引入的扰动为 $\delta W$。
量化后输出误差：

$$\delta y = \delta W \cdot x$$

而语言建模 loss 对该层的敏感度为：

$$\frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} \cdot x^T$$

因此 $\|\partial L / \partial W\|_F$ 同时编码了：
1. **上游梯度信号** $\partial L / \partial y$：该层输出对最终 loss 的影响
2. **下游输入激活** $x$：流经该层的数据特征

一个好的校准集应该让**所有需要精确量化的层都被充分激活**。

---

## 3. 候选 Metric 定义

### M1: Mean Layer Entropy (MLE) — 平均层熵

定义每个 sample $i$ 的梯度份额向量：

$$s_i^{(l)} = \frac{\|\nabla_{W_l} L_i\|_F}{\sum_{l'} \|\nabla_{W_{l'}} L_i\|_F}$$

Layer entropy:

$$H_i = -\sum_l s_i^{(l)} \log s_i^{(l)} / \log L$$

$$\text{MLE} = \frac{1}{N} \sum_i H_i$$

**直觉**：MLE 高 → 梯度均匀分布于各层 → 校准集让每层都在"工作"。

### M2: Gradient Sensitivity Variance (GSV) — 梯度敏感性方差

$$\text{CV}_l = \frac{\text{std}(\|\nabla_{W_l} L_i\|_F)}{\text{mean}(\|\nabla_{W_l} L_i\|_F)}$$

$$\text{GSV} = \frac{1}{L} \sum_l \text{CV}_l$$

**直觉**：GSV 低 → 不同样本对同一层的梯度响应一致 → 信号稳定。
GSV 高 → 某些样本只激活部分层 → 可能存在领域偏差。

### M3: Effective Gradient Rank (EGR) — 有效梯度秩

将 sample × layer Frobenius 矩阵 $F \in \mathbb{R}^{N \times L}$
做 SVD，定义有效秩：

$$\text{EGR} = \exp\left(-\sum_k \tilde{\sigma}_k \log \tilde{\sigma}_k\right)$$

其中 $\tilde{\sigma}_k = \sigma_k / \sum_j \sigma_j$。

**直觉**：EGR 高 → 校准样本在梯度空间的覆盖范围大 →
不同样本带来了不同的梯度信息。

### M4: Mean Pairwise Cosine (MPC) — 平均样本间余弦相似度

$$\text{MPC} = \frac{2}{N(N-1)} \sum_{i<j} \cos(\mathbf{s}_i, \mathbf{s}_j)$$

**直觉**：MPC 低 → 样本不冗余 → 每个新样本贡献独特信息。

### M5: Weighted Gradient Information (WGI) — 权重梯度信息量（复合指标）

$$\boxed{\text{WGI} = \underbrace{\text{MLE}}_{\text{coverage}} \times \underbrace{\sqrt{\text{EGR} / L}}_{\text{diversity}} \times \underbrace{(1 - \text{MPC})}_{\text{complementarity}}}$$

**设计原理**：
- **Coverage (MLE)**: 确保梯度信号覆盖所有层
- **Diversity (EGR)**: 确保样本在梯度空间中张成高维子空间
- **Complementarity (1-MPC)**: 确保样本间信息互补

---

## 4. 数学推导：WGI 与量化误差的理论联系

### 4.1 量化误差分解

假设模型有 $L$ 层，第 $l$ 层量化噪声为 $\delta W_l$。
校准过程最小化：

$$\mathcal{L}_\text{calib} = \frac{1}{N}\sum_{i=1}^N L(x_i; W) \approx \frac{1}{N}\sum_i \sum_l \text{tr}\left(\frac{\partial L_i}{\partial W_l}^T \delta W_l\right) + O(\|\delta W\|^2)$$

### 4.2 Fisher Information 近似

在 calibration context 下，校准集的"信息量"可以用 empirical Fisher 近似：

$$\hat{F}_l = \frac{1}{N} \sum_i \text{vec}\left(\frac{\partial L_i}{\partial W_l}\right) \text{vec}\left(\frac{\partial L_i}{\partial W_l}\right)^T$$

校准集质量的关键在于 $\hat{F}_l$ 能否**准确代表真实数据分布**的 Fisher。

### 4.3 WGI 各分量的 Fisher 解释

- **MLE → trace 均衡性**：
  $\text{tr}(\hat{F}_l) \propto \frac{1}{N}\sum_i \|\nabla_{W_l} L_i\|_F^2$。
  MLE 高意味着 $\{\text{tr}(\hat{F}_l)\}_{l=1}^L$ 分布均匀——
  不会因为某些层的 Fisher 信息极低而导致那些层的量化参数估计不准。

- **EGR → Fisher 有效维度**：
  $F$ 矩阵的 sample × layer 分解的有效秩反映了
  calibration 数据在 Fisher 空间中跨越的独立方向数。
  高 EGR → 能估计 Fisher 矩阵的更多主分量。

- **MPC → redundancy**：
  高 MPC 意味着不同样本的 Fisher 贡献方向高度对齐——
  增加样本不增加新方向，信息冗余。

### 4.4 量化误差上界

假设量化采用 per-group symmetric quantization，
每层量化误差的方差约 $\propto 1/\text{tr}(\hat{F}_l)$（Cramér–Rao 下界精神）。

总量化 loss 退化上界（忽略层间交互）：

$$\Delta L \lesssim \sum_l \frac{\text{Var}(\delta W_l)}{\text{tr}(\hat{F}_l)} \propto \sum_l \frac{1}{\text{tr}(\hat{F}_l)}$$

当 $\text{tr}(\hat{F}_l)$ 分布极不均匀时（低 MLE），
Fisher 最小的层成为瓶颈 → **短板效应**。

$$\sum_l \frac{1}{\text{tr}(\hat{F}_l)} \geq \frac{L^2}{\sum_l \text{tr}(\hat{F}_l)}$$

等号成立当且仅当 $\text{tr}(\hat{F}_l)$ 对所有层相等 → 即 MLE = 1。

---

## 5. Per-Sample Quality Score (用于生成引导)

给定已选集合 $\mathcal{S}$，新候选 $x$ 的边际贡献：

$$\text{score}(x) = H_x \cdot \left(1 - \max_{j \in \mathcal{S}} \cos(\mathbf{s}_x, \mathbf{s}_j)\right) \cdot \log(1 + \|\nabla_W L_x\|)$$

三个因子分别对应：
- **层覆盖性**：新样本自身的梯度是否覆盖多层
- **互补性**：与已有样本最大相似度的补集
- **信号强度**：确保不选择"静默"（near-zero gradient）样本

### 5.1 生成引导策略 (未来方向)

在自生成（self-generation）流程中，可以每生成一批候选后：
1. 快速计算每个候选的 weight gradient share vector
2. 用上述 score 贪心选择，使得 WGI 单调递增
3. 当 WGI 收敛（增量 < ε）时停止生成

---

## 6. 预期观察

基于理论分析，我们预计会观察到：

1. **小模型（0.6B）的梯度集中在浅层**：
   因为参数少，深层梯度迅速消失 → MLE 低

2. **大模型（8B/9B）的梯度分布更均匀**：
   残差连接和 normalization 帮助梯度传播 → MLE 高

3. **不同任务域的校准集激活不同层组合**：
   数学（GSM8K）可能更多激活推理相关的中深层，
   代码（HumanEval）可能更多激活语法/结构相关的浅中层

4. **MLP 和 Attention 的梯度比例随层深度变化**：
   浅层 Attention 梯度更大（token mixing），
   深层 MLP 梯度更大（知识 recall）

5. **WGI 与量化后精度正相关**：
   如果 WGI 确实捕捉了校准集质量，
   那么在固定量化配置下，WGI 高的校准集应该产生更好的量化模型

---

## 7. 文件结构

```
research-20260415/
├── scripts/
│   ├── compute_weight_gradients.py   # Step 1: 采集权重梯度
│   ├── plot_weight_grad_heatmaps.py  # Step 2: 可视化
│   ├── analyze_metrics.py            # Step 3: 计算候选 metric
│   └── run_pipeline.sh               # 一键运行
├── data/                              # 每模型×数据集的 .npz + summary
├── figures/                           # 热力图、对比图
├── results/                           # metric 对比表
└── DERIVATION.md                      # 本文件
```
