# TLAS：线性注意力结构感知的自适应量化损失

> **研究编号**：research_0623  
> **模型**：Qwen3.5-9B（32 text layers，24 linear + 8 full attention）  
> **对照**：research_0617 LALW+ALS base（超参不变）  
> **动机**：0617 消融表明 lr / η_min / κ 分位 / temperature / λ_fwd 对 gsm8k、humaneval_plus 几乎无本质提升——根因是现有自适应策略**未建模 GatedDeltaNet 线性注意力的结构特性**。

---

## 1. 问题诊断：为何超参消融失效

### 1.1 Qwen3.5 混合注意力架构

Qwen3.5-9B text 部分采用 **3×linear + 1×full** 交替模式（`full_attention_interval=4`）：

| 类型 | 层数 | Token Mixer | 关键模块 |
|------|------|-------------|----------|
| linear_attention | 24 | GatedDeltaNet | in_proj_qkv/z/a/b, conv1d, recurrent state |
| full_attention | 8 | Multi-Head Attention | q/k/v/o_proj |

GatedDeltaNet 前向（简化）：

$$
\begin{aligned}
\tilde{qkv} &= \text{Conv1D}(\text{in\_proj\_qkv}(x)) \\
q, k, v &= \text{split}(\tilde{qkv}) \\
g, \beta &= \sigma(\text{in\_proj\_a}(x)), \sigma(\text{in\_proj\_b}(x)) \\
S_t &= e^{g_t} S_{t-1} + k_t^\top (\beta_t \odot (v_t - S_{t-1} k_t)) \\
y_t &= \text{out\_proj}(\text{RMSNormGated}(S_t q_t, z_t))
\end{aligned}
$$

**关键特性**：状态 $S_t$ 通过 $e^{g_t}$ **乘性衰减**，误差沿序列**累积放大**，而非标准 Transformer 的加性残差。

### 1.2 现有 LALW+ALS 的结构性盲区

research_0612/0617 的 LALW+ALS 对每层 block **聚合全部 weight** 计算峰度 $\kappa_l$：

$$
\kappa_l = \frac{\mathbb{E}[(w-\mu)^4]}{(\mathbb{E}[(w-\mu)^2])^2 + \varepsilon}, \quad w \in W_l^{block}
$$

其中 $W_l^{block} = W_l^{token\_mixer} \cup W_l^{mlp} \cup W_l^{norm}$。

**问题 1 — 统计混淆**：MLP 权重（占 block 参数量 ~67%）主导 $\kappa_l$，掩盖 gate 路径（in_proj_a/b/z）的真实分布，导致 ALS 对 linear 层误判。

**问题 2 — 损失模型失配**：MSE/Huber 假设 hidden-state 误差**加性**：

$$
\mathcal{L}_{MSE} = \|h_l^{fp} - h_l^{quant}\|_2^2
$$

但 GatedDeltaNet 的 Jacobian 含乘性项 $\partial y / \partial W \propto e^{\sum g_t}$，MSE 对**方向漂移**（gate 饱和/反饱和边界）不敏感。

**问题 3 — 末层 RKL 忽略链式累积**：Band-RKL 仅对齐 L31 输出分布，但 gsm8k / humaneval 的推理链依赖前 24 层 linear 状态的精度；线性链误差在 L31 表现为**方向性 hidden 偏移**，纯 RKL 无法拉回。

### 1.3 0617 实验证据

| 超参维度 | gsm8k 变化范围 | humaneval 信号 |
|----------|----------------|----------------|
| κ 分位 P33–P67 | < 0.4% | 无显著变化 |
| lr 0.0025–0.01 | < 0.7% | 无显著变化 |
| η_min 0.01–0.10 | < 0.5% | 无显著变化 |

→ 说明瓶颈在**损失结构**，而非优化超参。

---

## 2. TLAS 方法：三项结构感知改造

> **TLAS** = **T**oken-mixer aware **L**ALW + **A**LS + linear-chain **R**KL

所有公式均沿用 0617 base 超参（$\beta=0.5$, $\gamma_{cos}=0.1$, $\lambda_{fwd}=0.1$, $\tau=0.65$, $\delta=1.0$），**不引入新超参**。

### 2.1 TM-ALS：Token-Mixer 自适应损失选择

**改进 1**：用 token-mixer 子模块峰度替代 block 聚合峰度：

$$
\kappa_l^{tm} = \text{kurtosis}(W_l^{token\_mixer})
$$

其中 token_mixer 权重为：
- linear 层：`linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d, out_proj}`
- full 层：`self_attn.{q,k,v,o}_proj`

阈值仍取中位数（P50，与 base 一致）：

$$
\tau^{tm} = \text{median}(\{\kappa_l^{tm}\})
$$

**改进 2**：对 linear_attention 层，当 $\kappa_l^{tm} \leq \tau^{tm}$ 时，不用 MSE，改用 **huber_cos**：

$$
\mathcal{L}^{huber\_cos} = \text{Huber}_\delta(h^{fp}, h^{quant}) + \gamma_{cos} \cdot (1 - \cos(h^{fp}, h^{quant}))
$$

**理论依据**：
- Huber：抑制 gate 路径 outlier 梯度主导（与 ALS 原意一致）
- Cosine：GatedDeltaNet 对 hidden **方向**敏感（$S_t q_t$ 内积方向决定输出），$\gamma_{cos}=0.1$ 沿用 LOQ 中间层 mse_cos 默认值

对 full_attention 层保持原 ALS 规则（$\kappa > \tau \Rightarrow$ Huber，否则 MSE）。

### 2.2 TM-LALW：Gate 路径放大加权

定义 gate 峰度（仅 in_proj_a/b/z）：

$$
\kappa_l^{gate} = \text{kurtosis}(W_l^{gate})
$$

线性注意力层的放大因子：

$$
\phi_l = 1 + \beta \cdot \frac{\kappa_l^{gate}}{\bar{\kappa}^{gate}}
$$

结构感知难度分数：

$$
d_l^{TM} = \underbrace{\frac{\kappa_l^{tm}}{\bar{\kappa}^{tm}} \left(1 + \beta \frac{r_l^{tm}}{\bar{r}^{tm}}\right)}_{\text{原 LALW}} \cdot \phi_l \cdot \mathbb{1}[\text{linear\_attn}]
$$

归一化权重（保持均值=1，命题 1 仍成立）：

$$
\alpha_l^{TM} = \frac{d_l^{TM}}{\frac{1}{L}\sum_j d_j^{TM}}
$$

**命题 1'（归一化保持）**：$\frac{1}{L}\sum_l \alpha_l^{TM} = 1$。

*证明*：归一化步骤显式除以均值，与原始 LALW 相同。$\square$

### 2.3 LC-RKL：Linear-Chain 末层 RKL 修正

末层 L31 为 full_attention，保留 Band-RKL + $\lambda_{fwd}$ FKL（与 base 相同）。

新增 **hidden 几何锚点**（补偿 24 层 linear 链式累积误差）：

$$
\mathcal{L}_{L31} = w_{dist} \cdot \left(\mathcal{L}_{Band-RKL} + \lambda_{fwd} \mathcal{L}_{FKL}\right) + \varepsilon_{lc} \cdot \mathcal{L}_{norm\_MSE}
$$

其中：

$$
\varepsilon_{lc} = \gamma_{cos} \cdot \frac{|\mathcal{L}_{lin}|}{L} = 0.1 \times \frac{24}{32} = 0.075
$$

$\mathcal{L}_{norm\_MSE}$ 为 per-token RMS 归一化后的 MSE（对齐形状而非绝对尺度，避免与 RKL 冲突）。

**理论依据**：线性层占比 $|\mathcal{L}_{lin}|/L = 3/4$ 直接决定链式误差累积强度；$\varepsilon_{lc}$ 由架构导出，非调参。

---

## 3. 与 baseline 的预期差异

| 组件 | LALW+ALS (0617 base) | TLAS (0623) |
|------|----------------------|-------------|
| ALS 统计域 | block 全权重 | token-mixer 权重 |
| linear 层低 κ 损失 | MSE | huber_cos |
| LALW 加权 | 统一 $\alpha_l$ | linear 层 × $\phi_l$ |
| 末层 RKL | 纯 Band-RKL+FKL | + LC 锚点 $\varepsilon_{lc}=0.075$ |
| 超参 | base | **完全相同** |

---

## 4. 数学验证要点

1. **乘性放大**：toy GatedDeltaNet 上，gate 路径状态误差 > 加性 MLP 路径（amplification ratio > 1.5）
2. **方向敏感性**：norm-preserving 扰动使 MSE > 0 但 cosine ≈ 0，验证 huber_cos 必要性
3. **ALS 重分类**：linear 层中 ≥ 8 层从 MSE 切换为 huber_cos
4. **LALW 归一化**：TLAS 权重均值 = 1.0
5. **LC 锚点**：$\varepsilon_{lc} = 0.075$ 与公式一致

验证脚本：`scripts/verify_theory.py` → `results/theory_verification.json`

---

## 5. 实验设计

| 方法 | 模型名 | 来源 |
|------|--------|------|
| FP | — | 复用 0617 |
| W4-MSE | mse_pile | 复用 0615/0617 |
| LALW+ALS base | lalw_als_pile | 复用 0617 |
| **TLAS** | tlas_pile | 本研究新量化 |

**校准集**：pile-10k（与 0617 base 相同）  
**评测**：标准 7 任务 + 困难 2 任务（gsm8k, humaneval_plus 为重点）  
**GPU**：0 / 2 / 7，`calib_bench` 环境

---

*详见 `report.md` 实验结果与 `results/linear_structure_analysis.json` 逐层统计。*
