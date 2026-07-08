# 0602: 稳定化 RKL 与长推理（BBH）专项 Loss 设计

## 1. 0601 朴素 RKL 失败的根本原因

0601 实现的 $L = \sum_{i \in \text{top-K}} q_i \log(q_i / p_i)$ 存在四个结构性缺陷：

| 问题 | 后果 |
|------|------|
| **未重归一化** | top-K 上的 $q, p$ 之和 $\ll 1$，不是合法分布上的 KL，梯度语义错误 |
| **无 tail bucket** | overlap 用 $\min(\tau_{fp}, \tau_q)$ 约束尾部质量；RKL 完全忽略 tail，量化可在 tail 任意"幻觉" |
| **$p_i$ 硬 clip 到 $10^{-8}$** | 当真实 $p_i \sim 10^{-12}$ 而 $q_i \sim 10^{-2}$ 时，$\log(q/p) \sim 10$，梯度爆炸 |
| **无 MSE anchor** | 纯分布目标可把整个 hidden 几何推离 FP 流形，Qwen3-8B 上灾难性崩溃 |

用户直觉正确：**$q_i$ 大、$p_i$ 小的 case 需要惩罚，但必须"有界地"惩罚**，否则优化器学到的是消灭梯度而非对齐分布。

## 2. 改进原则

1. **在合法支撑集上算散度**：top-K + tail bucket，再归一化为 $K{+}1$ 维单纯形（与 overlap band 一致）。
2. **相对 $p$ 下界**：$p'_i = \max(p_i,\; \eta \cdot p_{\max})$，$\eta \sim 10^{-3}$，避免绝对 clip 制造虚假大比率。
3. **幻觉项有界**：只对 $q_i > p_i$ 的超额质量惩罚，且 $\log(q/p)$ 截断到 $c_{\max}$（如 4.0）。
4. **MSE 为主、分布为辅**：$L = L_{\text{MSE}} + \lambda L_{\text{dist}}$，$\lambda \in [0.03, 0.1]$，保证收敛域包含 MSE 解附近。
5. **温度与 0525 对齐**：$\tau = 0.65$，避免 $\tau=1$ 时分布过平导致梯度稀释。

## 3. 三种 RKL 变体

### 3.1 Truncated Renormalized RKL (T-RKL)

在 FP 排序的 top-K 与 tail bucket 上构造 band 分布 $\tilde{p}, \tilde{q}$（和为 1），再算：

$$L_{\text{T-RKL}} = \sum_{b} \tilde{q}_b \log \frac{\tilde{q}_b}{\tilde{p}_b}$$

其中 $b \in \{1,\ldots,K\} \cup \{\text{tail}\}$。这是对完整 KL 的一致截断近似，梯度有界（在单纯形内）。

### 3.2 Capped Hallucination Penalty (CH-RKL)

只惩罚 student 超额（幻觉）质量，且对数比率截断：

$$L_{\text{CH}} = \sum_i \tilde{q}_i \cdot \mathbf{1}[q_i > p_i] \cdot \min\big(\log(q_i / p'_i),\; c_{\max}\big)$$

$p'_i = \max(p_i, \eta \cdot \max_j p_j)$。该项保留 mode-seeking 语义，但不会出现无界梯度。

### 3.3 Jensen–Shannon 辅助项 (JS，可选对照)

$$L_{\text{JS}} = \tfrac{1}{2}\text{KL}(\tilde{p}\|m) + \tfrac{1}{2}\text{KL}(\tilde{q}\|m),\quad m=\tfrac{1}{2}(\tilde{p}+\tilde{q})$$

JS 天然有界 $[0, \log 2]$，作为温和对称项；本实验主测 T-RKL 与 CH-RKL。

### 3.4 混合目标

$$L_{\text{hybrid}} = L_{\text{MSE}} + \lambda_{\text{ch}} L_{\text{CH}}, \quad \lambda_{\text{ch}} = 0.05$$

## 4. BBH / 长推理专项：Reasoning Chain Auxiliary (RCA)

BBH 是 multi-step CoT；0601 overlap 的主要掉分在 BBH（$\sim -0.05$）。长链推理的特点：

- **序列后部 token** 更常承载推理结论（position ramp）。
- **高熵位置** 更常是"推理分叉点"，量化误差更易破坏后续链（entropy weighting）。

定义 per-position 权重：

$$w_t = w_{\text{late}} \cdot \frac{t}{T-1} + (1-w_{\text{late}}), \quad w_{\text{late}}=0.5$$

$$u_t = \frac{H(\tilde{p}_t)}{\mathbb{E}_s[H(\tilde{p}_s)]}, \quad H(\tilde{p}) = -\sum_b \tilde{p}_b \log \tilde{p}_b$$

RCA 损失（在 MSE 上加小权重辅助）：

$$L_{\text{RCA}} = L_{\text{MSE}} + \lambda_{\text{rca}} \cdot \mathbb{E}_t\big[ w_t \cdot u_t \cdot (1 - O_K(\tilde{p}_t, \tilde{q}_t)) \big]$$

$\lambda_{\text{rca}} = 0.08$，$O_K$ 为 band overlap（与 0525 一致，$\tau=0.65$）。这比纯 RKL 更温和，且显式偏向长序列推理敏感位置。

## 5. 实验矩阵

| 代号 | 公式概要 | 预期 |
|------|----------|------|
| mse | 基线 | 稳定 |
| trunc_rkl | 纯 T-RKL | 比 0601 RKL 稳定，仍可能略逊于 MSE |
| chrkl | 纯 CH-RKL | 惩罚幻觉但不爆炸 |
| mse_chrkl | MSE + 0.05·CH | **最可能接近或略优于 MSE** |
| mse_rca | MSE + 0.08·RCA | **BBH 专项，望改善 BBH** |

模型：Qwen3-8B（必测，0601 RKL 崩溃）、Qwen3.5-9B（验证泛化）。  
校准：pile-10k；W4A16；其余同 0601。

## 6. 成功判据

1. **稳定性**：量化 loss 曲线无 NaN/Inf，下游 mean 不低于 MSE - 0.02。
2. **相对 0601 RKL**：Qwen3-8B mean 从 0.40 恢复到 $\geq 0.65$。
3. **BBH**：mse_rca 的 BBH $\geq$ mse_chrkl $\geq$ trunc_rkl，且 BBH 差距相对 MSE 小于 0601 overlap 的 -0.05。
