# MMGDC: Minimax Multi-source Gradient-Direction Coverage for Calibration Set Construction

## 1. Why 20260406 Fails

20260406 的核心指标 GEP 定义为

$$
\operatorname{GEP}(x) = \log(1 + S(x)) \cdot H_{\text{layer}}(x),
$$

其中 $S(x)$ 是跨层总梯度强度，$H_{\text{layer}}(x)$ 是层级梯度分布熵。

这个指标解决了一个真实问题：**单个样本**是否同时具有足够大的梯度信号，以及是否能激活比较均匀的层覆盖。

但 20260406 的经验结果已经表明，单样本 GEP 最大化并不等价于最终校准集最优：

1. 不同模型尺度的最优校准域不同。
2. 多个高 GEP 样本之间可能高度共线，只是重复提供同一种梯度方向。
3. 对 AutoRound / GPTQ 真正重要的不是“每条样本都强”，而是**最终 128 条样本形成的梯度子空间是否覆盖充分**。

因此，问题的根本不是样本质量本身，而是目标函数层级错了：

- GEP 优化的是 sample-level quality。
- 我们真正需要的是 set-level coverage。

这就是 20260407 必须升级的地方。

---

## 2. Quantization Error as a Direction-Coverage Problem

考虑 decoder 中某一层的线性映射 $y = Wx$。量化后 $\hat W = W + \Delta W$，则输出误差为

$$
\hat y - y = \Delta W x.
$$

对校准分布 $\mathcal D$ 取期望，均方误差满足

$$
\mathbb E_{x \sim \mathcal D}\left[\|\Delta W x\|^2\right]
= \operatorname{tr}(\Delta W H \Delta W^\top),
\quad
H = \mathbb E[x x^\top].
$$

GPTQ 与 AutoRound 的共同难点都在于：只能用有限校准集 $\mathcal C$ 来估计 $H$。

令 $\widehat H(\mathcal C)$ 为校准集估计得到的二阶矩，则量化额外损失在局部二次近似下可以写成

$$
\Delta \mathcal L_{m,q}(\mathcal C)
\lesssim
\sum_{l=1}^{L}
\langle A_{m,q,l}, H^\star_{m,l} - \widehat H_{m,l}(\mathcal C) \rangle,
$$

其中：

- $m$ 表示模型；
- $q$ 表示量化方法；
- $A_{m,q,l}$ 表示该模型与量化器在第 $l$ 层的灵敏度矩阵；
- $H^\star_{m,l}$ 表示理想目标分布下的二阶矩。

如果只用标量强度排序样本，那么即使所有被选样本都很强，也可能在一个低维子空间内高度重复，从而导致 $\widehat H$ 的某些敏感方向依然估计很差。

因此，量化最优校准集的核心不是“强样本越多越好”，而是：

$$
\text{所有敏感梯度方向都要被足够多、足够独立的样本覆盖。}
$$

---

## 3. Sample-Level Feature: Gradient Direction, Not Just Gradient Magnitude

对任意候选样本 $x$，我们定义三个互补的梯度方向特征。

### 3.1 Layer-Coverage Feature

令 $s_l(x)=\|g_l(x)\|^2$，其中 $g_l(x)$ 是第 $l$ 层输出残差流的 loss 梯度。定义

$$
u(x)=\operatorname{normalize}(\log(1+s_1(x)), \ldots, \log(1+s_L(x))).
$$

它描述样本在 **层维度** 上激活了哪些方向。

### 3.2 First-Block Gradient Direction

记第一层 block 输入隐藏态梯度为 $G_1(x) \in \mathbb R^{T \times d}$。取 token 维平均，得到

$$
\bar g_1(x) = \frac{1}{T} \sum_{t=1}^{T} G_1(x)_t \in \mathbb R^d.
$$

再做固定随机投影 $R \in \mathbb R^{d \times r}$，定义

$$
v(x)=\operatorname{normalize}(\bar g_1(x)^\top R) \in \mathbb R^r.
$$

它描述样本在 **隐藏空间** 中驱动了哪些实际梯度方向。

### 3.3 Token-Position Gradient Profile

记 token 位置梯度范数为

$$
p_t(x)=\|G_1(x)_t\|_2.
$$

把它分桶成 $B$ 个区间后得到

$$
w(x) \in \mathbb R^B,
$$

它描述样本的梯度是否只集中在少量局部 token，还是沿序列更均匀地展开。

---

## 4. Quality Term: Why GEP Needs Two Extra Factors

GEP 本身仍然有价值，因为它告诉我们样本是否“有信号”。

但 20260406 的结果说明它缺两个约束：

1. **token-level spread**：如果梯度只集中在少量局部 token，那么它对长序列量化的代表性不足。
2. **length sufficiency**：如果文本重分词后达不到有效长度，AutoRound / GPTQ 的有效样本数会下降。

因此我们定义新的 sample-level quality：

$$
Q(x) = \operatorname{GEP}(x)
\cdot
\sqrt{H_{\text{token}}(x) \cdot R_{\text{len}}(x)},
$$

其中：

- $H_{\text{token}}(x)$ 是 token 位置梯度分布的归一化熵；
- $R_{\text{len}}(x)=\min(T_x/T_0, 1)$，$T_0=512$。

这一步直接对应 20260406 的两个实际问题：

- GEP 会偏好某些信息密度高但局部化的样本；
- 自生成样本在 decode 再 tokenize 后可能有效长度不足。

---

## 5. Set-Level Objective

把三个方向特征拼接后，定义单样本梯度方向向量

$$
\phi(x)=\operatorname{normalize}\Bigl([
\alpha u(x);
\beta v(x);
\gamma w(x);
\delta c(x)
]\Bigr),
$$

其中 $c(x)$ 是低维标量统计（如 $\log(1+S), H_{\text{layer}}, H_{\text{token}}, R_{\text{len}}$），
$(\alpha,\beta,\gamma,\delta)$ 是固定权重。

对当前已选集合 $S$，定义 Gram 矩阵

$$
A_S = \tau I + \sum_{x \in S} \phi(x)\phi(x)^\top,
$$

其中 $\tau > 0$ 是对角先验。

我们最终优化的对象不是 $Q(x)$ 本身，而是

$$
F(S) = \log \det(A_S).
$$

并在 greedy 过程中使用 bounded marginal novelty

$$
\Delta_F(x \mid S)
= \log\left(1 + \phi(x)^\top A_S^{-1}\phi(x)\right),
$$

$$
D(x \mid S)=1-\exp(-\Delta_F(x \mid S)).
$$

最终选择分数定义为

$$
\boxed{
S_{\text{MMGDC}}(x\mid S)=\sqrt{Q(x)D(x\mid S)}
}
$$

它的含义非常直接：

- $Q(x)$ 控制单样本本身必须有足够强、足够均匀、足够长的梯度信号；
- $D(x\mid S)$ 控制它必须给现有集合带来新的梯度方向，而不是重复样本。

---

## 6. Formal Optimality Statement

### Assumption A1: Local Quadratic Calibration Risk

对目标模型 $m$ 与量化器 $q$，存在一个特征映射 $\phi_m(x)$，使得校准误差上界可写成

$$
\mathcal R_{m,q}(S)
\le
C_{m,q}
\cdot
\operatorname{tr}(A_{m,S}^{-1}),
\quad
A_{m,S}=\tau I+\sum_{x\in S}\phi_m(x)\phi_m(x)^\top.
$$

这表示：每个敏感方向的估计方差由该方向在选集上的总能量决定。

### Assumption A2: Isotropic Prior over Sensitive Directions

若把未知下游敏感方向视为各向同性先验，则 Bayes calibration risk 与

$$
-\log\det(A_{m,S})
$$

单调等价。

这时最优集合满足

$$
S_m^\star
=
\arg\max_{|S|=K}
\log\det\left(\tau I+\sum_{x\in S}\phi_m(x)\phi_m(x)^\top\right).
$$

### Proposition 1

在 A1-A2 下，**对每个模型 $m$，最大化 $\log\det(A_{m,S})$ 的集合就是该 surrogate 风险下的全局最优校准集**。

这比 20260406 的 GEP 更强，因为 GEP 只是在 sample-level 上挑 $Q(x)$ 最大的样本，而不是直接优化最终集合的风险函数。

### Proposition 2

$\log\det(A_S)$ 是单调子模函数，因此经典 greedy 选择满足

$$
F(S_{\text{greedy}})
\ge
\left(1-\frac{1}{e}\right)F(S^\star).
$$

也就是说，在集合级覆盖 surrogate 上，greedy 方案有严格的近似最优保证。

### Proposition 3

若两个模型 $m_1,m_2$ 的量化敏感方向不同，那么最优集 $S_{m_1}^\star, S_{m_2}^\star$ 一般不同；但它们都由**同一个最优性原理**产生：

$$
S_m^\star
=
\arg\max_{|S|=K} \log\det(A_{m,S}).
$$

因此，“跨模型最优”的正确含义不是“同一个校准集对所有模型都最优”，而是：

> 同一个 MMGDC 优化准则，对每个模型都给出该模型自己的 surrogate-optimal 选择。

这正好对应用户提出的问题：不同尺度模型会被不同校准域超过，说明真实目标本来就是 model-adaptive 的，而不是 one-size-fits-all。

---

## 7. Why Multi-source Reservoir Is Necessary

20260406 已经给出一个关键事实：

- 0.6B 最优接近 WikiText2 / GPQA；
- 4B 最优接近 GPQA / MMLU / WikiText2；
- 8B 最优接近 Mix4 / MMLU；
- 9B 最优接近 MMLU。

这意味着真实高质量校准样本并不只存在于单一域。

因此 20260407 不再只在 self-generated pool 中选，而是构造 multi-source reservoir：

$$
\Omega = \Omega_{\text{self}} \cup \Omega_{\text{gpqa}} \cup \Omega_{\text{gsm8k}} \cup \Omega_{\text{humaneval}} \cup \Omega_{\text{mmlu}} \cup \Omega_{\text{wikitext2}} \cup \Omega_{\text{mix4}}.
$$

对这个 reservoir 做 MMGDC 选择，本质上是在求解：

$$
\max_{S \subset \Omega, |S|=K} \log\det(A_{m,S})
\quad \text{s.t.}\quad Q(x) \text{足够高}.
$$

这一步的优势是：

1. 允许模型自行决定最终该偏向哪个域；
2. 允许保留少量自生成样本填补外部域的缺口；
3. 允许 set-level objective 自动压制重复域样本，而不是手工设固定配比。

---

## 8. What This Method Guarantees, and What It Does Not

### It guarantees

1. 在局部二次 surrogate 下，集合级 logdet 是正确目标，而不是单样本排序。
2. greedy 选择对该 surrogate 有 $1-1/e$ 近似保证。
3. 同一准则对不同模型都成立，因此它天然支持尺度自适应。

### It does not guarantee

1. 真实 benchmark 上的绝对全局最优。
2. 用单一 proxy 完整重排所有强外部基线。
3. 所有模型共享同一个最优校准集。

这三个限制都是真实存在的，不能靠“更强的措辞”消除。

但相较于 20260406，本次升级至少解决了真正的理论错位：

- 旧方法把 set problem 误降成了 sample problem；
- 新方法把目标拉回了集合级梯度方向覆盖本身。

---

## 9. Practical Consequence

从实现上看，MMGDC 做了四个关键修正：

1. 从单样本分数升级为 set-level logdet 选择。
2. 从单纯 layer entropy 升级为 layer + hidden + token-position 的梯度方向特征。
3. 从纯自生成池升级为 multi-source reservoir。
4. 在 quality 项里显式补入 token spread 和 length sufficiency，避免 20260406 的有效样本损失。

因此，20260407 的研究目标不再是“证明 self-generated GEP 一定普适最优”，而是：
**证明 set-level 梯度方向覆盖比 sample-level 质量分数更能预测量化后任务表现。**

---

## 10. Experimental Confound: Prepacked vs Normal Pipeline

### 10.1 问题发现

在前期实验（20260407 第一轮）中，MMGDC / ACS 的量化评估走了一条**自定义预打包**流水线：

```
build_gradient_direction_set.py → pack_selected_calibration_set.py → build_prepacked.py → AutoRound
```

而基线实验（existing data baselines with mfix）走的是标准流水线：

```
quantize_calib_dataset.py --concat → calib_dataset.py (concat_dataset_element) → AutoRound
```

两条路径的关键差异在于**文本拼接的实现不同**：

1. `pack_selected_calibration_set.py` 先将短文本按 token 计数拼接成固定长度窗口（贪心 bin-packing），再输入 AutoRound；
2. `calib_dataset.py` 的 `concat_dataset_element` 是在 tokenize 之后对 token IDs 做滑窗截取和拼接。

这意味着：
- 预打包走的是 **text-level concat**（先拼文本字符串，再整体 tokenize）；
- 标准流水线走的是 **token-level concat**（先分别 tokenize，再在 token 空间拼接）。

两个路径下，即使输入相同的 128 条文本，最终送入 AutoRound 的 calibration batch 不同，导致量化结果不可直接比较。

### 10.2 影响评估

前期 MMGDC 结果（prepacked pipeline）：

| Model | MMGDC | ACS | ACS2 |
|-------|-------|-----|------|
| 0.6B  | 0.3289 | 0.3510 | 0.3196 |
| 4B    | 0.5910 | 0.5846 | 0.5918 |
| 8B    | 0.6290 | 0.6261 | 0.6240 |
| 9B    | 0.6584 | 0.6677 | — |

mfix 基线（标准 calib_dataset.py pipeline）：

| Model | Best Config | Score |
|-------|------------|-------|
| 0.6B  | wikitext2 s42 i200 | 0.3546 |
| 4B    | gpqa s0 i200 | 0.6097 |
| 8B    | pile-10k s42 i300 | 0.6512 |
| 9B    | mmlu s42 i200 | 0.6691 |

由于流水线差异，上面两组数不能直接对比。需要将 MMGDC/ACS 数据重新通过标准 `quantize_calib_dataset.py --concat` 管线量化，产生公平可比的结果。

### 10.3 修正方案

MMGDC/ACS 选出的数据文件（`*_128x512.jsonl`）均包含 `text` 字段，可直接被 `calib_dataset.py` 的 jsonl 分支加载（line 537-569）：

```python
elif data_path.endswith(".jsonl"):
    ...
    for data in dataset:
        if isinstance(data, dict) and "text" in data.keys():
            text = data["text"]
```

因此只需改用标准量化命令：

```bash
python quantize_calib_dataset.py \
    --model $MODEL \
    --dataset $DATA/qwen3_8b_mmgdc_128x512.jsonl \
    --output-dir $OUT --concat --iters 200 --seed 42
```

即可将 MMGDC 数据送入与基线完全相同的 tokenization + concat 路径。

### 10.4 验证矩阵

本次重新验证覆盖：

- 4 个模型 × 3 种梯度方法（MMGDC, ACS, ACS2）× 标准 mfix pipeline
- 部分组合加 seed=0 / iters=300 变体
- 共计约 26 组实验，6 张 GPU 并行

验证脚本：`scripts/run_full_validation.sh`

---

## 11. Theoretical Robustness Check

### 11.1 理论核心是否受流水线差异影响？

**不受影响。** MMGDC 的理论保证建立在：

1. 选择准则 $\max \log\det(A_S)$ ——这取决于梯度方向特征 $\phi(x)$；
2. Greedy 近似保证 $(1-1/e)$ ——这是子模函数的组合性质；
3. Quality-weighted marginal gain ——这取决于 GEP / token entropy。

以上三者都发生在**样本选择阶段**，与后续 tokenize/concat 方式无关。

### 11.2 什么会受影响？

受影响的是：相同文本集合在不同 concat 方式下的**实际量化精度**。

具体来说：
- text-level concat 可能在拼接点产生不自然的 token boundary；
- token-level concat 在拼接点处理更规范（直接截取 token IDs）。

两种方式对最终量化精度有可能有系统性偏差（正或负不确定），因此必须统一流水线后重新比较。

### 11.3 如果标准流水线下 MMGDC 仍不如 existing data？

这不等于理论有误——可能的原因包括：

1. **特征提取粒度不足**：当前 $\phi(x)$ 基于 projection 到 32 维，可能丢失关键信息；
2. **先验 $\tau$ 不够优**：$\tau = 1.0$ 可能过于保守或激进；
3. **候选池覆盖不足**：multi-source reservoir 仍是有限集，可能缺少真正好的样本；
4. **Quality 项不精确**：GEP × √(token_entropy × length_util) 不一定是最佳质量度量。

这些都是实验可调超参数，不影响**集合级覆盖**这个基本建模方向的正确性。

---

## 12. Validation Results: Standard Pipeline (mfix)

### 12.1 实验设置

将 MMGDC/ACS 选出的数据通过 `quantize_calib_dataset.py --concat` 管线重新量化，使用与 baseline 相同的 `calib_dataset.py` 路径。

脚本：`scripts/run_full_validation.sh`，26 组实验，GPU 1,2,3,5,6,7 并行。

### 12.2 Qwen3-0.6B 结果

| 实验 | Score | Δ vs pile-10k |
|------|-------|---------------|
| pile-10k (HF, 10K samples) | **0.3660** | — |
| wiki512_repro (512 raw wiki) | 0.3539 | -0.012 |
| randpool_s123 (random 128 from pool) | 0.3417 | -0.024 |
| **06b_acs2_mfix** (gradient) | 0.3310 | -0.035 |
| randpool_s42 (random 128 from pool) | 0.3310 | -0.035 |
| preconcat_wiki (128 pre-concat wiki) | 0.3282 | -0.038 |
| 06b_mmgdc_s0 (gradient, seed=0) | 0.3274 | -0.039 |
| 06b_acs_mfix (gradient) | 0.3224 | -0.044 |
| 06b_acs_s0 (gradient) | 0.3160 | -0.050 |
| full512_wiki (512 raw wiki, copy) | 0.3153 | -0.051 |
| 06b_acs_i300 (gradient) | 0.3146 | -0.051 |
| 06b_mmgdc_mfix (gradient) | 0.3053 | -0.061 |
| 06b_mmgdc_i300 (gradient) | 0.3031 | -0.063 |
| randpool_s0 (random 128 from pool) | 0.3031 | -0.063 |

**统计对比：**

| 类别 | Mean | Range |
|------|------|-------|
| Random from pool (3 seeds) | 0.3253 | 0.3031–0.3417 |
| MMGDC (3 configs) | 0.3119 | 0.3031–0.3274 |
| ACS (3 configs) | 0.3177 | 0.3146–0.3224 |
| ACS2 (1 config) | 0.3310 | — |

**结论**：0.6B 上梯度方法未能战胜同一候选池的随机抽样。差异在随机噪声范围内。

### 12.3 Qwen3-4B-Instruct-2507 结果

Baseline: gpqa s0 i200 = 0.6097

| 实验 | Score | Δ |
|------|-------|---|
| 4b_acs2_s0 | 0.6032 | -0.007 |
| 4b_mmgdc_i300 | 0.5954 | -0.014 |
| 4b_acs_s0 | 0.5925 | -0.017 |
| 4b_mmgdc_s0 | 0.5904 | -0.019 |
| 4b_acs2_mfix | 0.5882 | -0.022 |
| 4b_acs_mfix | 0.5868 | -0.023 |
| 4b_mmgdc_mfix | 0.5839 | -0.026 |

**结论**：4B 上所有梯度方法均低于 baseline。最好的 ACS2 仍差 0.007。

### 12.4 Qwen3-8B 结果

Baseline: pile-10k s42 i300 = 0.6512

| 实验 | Score | Δ |
|------|-------|---|
| 8b_acs2_i300 | 0.6397 | -0.012 |
| 8b_mmgdc_mfix | 0.6333 | -0.018 |
| 8b_acs2_mfix | 0.6297 | -0.022 |
| 8b_acs_mfix | 0.6205 | -0.031 |
| 8b_acs_i300 | 0.6154 | -0.036 |
| 8b_mmgdc_i300 | 0.6147 | -0.037 |

**结论**：8B 上所有梯度方法均低于 pile-10k baseline。最好的 ACS2 差 0.012。

### 12.5 Qwen3.5-9B 结果

Baseline: mmlu s42 i200 = 0.6691

| 实验 | Score | Δ |
|------|-------|---|
| **9b_mmgdc_i300** | **0.6820** | **+0.013** |
| 9b_mmgdc_mfix | 0.6726 | +0.004 |
| 9b_acs_mfix | 0.6641 | -0.005 |

**结论**：9B 上 MMGDC 表现最好，尤其 i300 比 baseline 高 1.3 个百分点。
但注意：9B baseline 的计算时间不同，存在代码版本一致性风险。

### 12.6 跨模型汇总

| 模型 | Baseline | Best Gradient | Δ | Method |
|------|----------|---------------|---|--------|
| 0.6B | 0.3660 (pile-10k) | 0.3310 | -0.035 | ACS2 |
| 4B | 0.6097 | 0.6032 | -0.007 | ACS2 |
| 8B | 0.6512 | 0.6397 | -0.012 | ACS2 |
| 9B | 0.6691 | **0.6820** | **+0.013** | MMGDC |

**梯度方法在 0.6B/4B/8B 上全面低于 baseline，仅 9B 上 MMGDC 有优势。**

---

## 13. Diagnostic Experiments: Why Gradient Methods Fail

### 13.1 实验设计

为了隔离失败原因，设计了四组诊断实验（均使用 Qwen3-0.6B, --concat, i200, s42, 当前代码版本）：

1. **rawwiki**: 从 512 条 raw wikitext2 文章中随机抽 128 条（4 个 seed）
2. **preconcat_wiki**: 128 条预拼接的 wikitext2 片段（来自 MMGDC pool 的 wikitext2 子集）
3. **full512_wiki**: 全部 512 条 raw wikitext2 文章
4. **randpool**: 从 MMGDC 候选池中随机抽 128 条（3 个 seed）

### 13.2 结果

| 实验 | Score | Valid Samples | 说明 |
|------|-------|--------------|------|
| rawwiki_s0 | 0.2953 | 42 | Token 不足！|
| rawwiki_s7 | 0.2996 | 43 | Token 不足！|
| rawwiki_s123 | 0.3267 | 38 | Token 不足！|
| rawwiki_s999 | 0.3132 | ~42 | Token 不足！|
| preconcat_wiki | 0.3282 | 128 | 正常 |
| full512_wiki | 0.3153 | 164 | 正常 |
| randpool_s42 | 0.3310 | ~127 | 正常 |
| randpool_s0 | 0.3031 | ~127 | 正常 |
| randpool_s123 | 0.3417 | ~127 | 正常 |

### 13.3 发现

#### Token 饥饿效应

128 条 raw wikitext2（平均 745 chars ≈ 185 tokens）总计仅 ~23K tokens，远不够填充 128 × 512 = 65.5K tokens 的校准窗口。
`concat_dataset_element` 最多只能产出 42-43 个有效窗口，AutoRound 发出 WARNING: "valid samples count is 42"。
结论：raw 短文本需要 **远超 128 条** 才能满足 token 预算。

#### 预拼接数据的优势

`preconcat_wiki`（128 条，每条 ~2248 chars ≈ 560 tokens）→ 全部 128 个有效窗口 → Score 0.3282。
`full512_wiki`（512 条 raw，~726 chars）→ 164 个有效窗口 → Score 0.3153。
预拼接数据由于每条都足够长，不存在 token 浪费，因此 128 条 > 512 条 raw 文本。

#### 随机 vs 梯度选择

从同一候选池中：
- Random 平均 = 0.3253（range 0.3031–0.3417）
- MMGDC 平均 = 0.3119（range 0.3031–0.3274）
- ACS 平均 = 0.3177（range 0.3146–0.3224）
- ACS2 = 0.3310

**梯度选择 ≈ 随机选择**，无统计显著差异。MMGDC 反而略差于随机。

---

## 14. Root Cause Analysis

### 14.1 候选池问题

MMGDC 的候选池通过 `preprocess_calib_datasets.py` 构建，该脚本：
1. 从 HuggingFace 下载原始数据
2. 全部 tokenize 后拼接为一条长序列
3. 分割为固定长度（seqlen+margin）窗口
4. decode 回文本

这产生的文本与原始数据有本质区别：
- 原始 wikitext2：mean=726 chars, min=201, max=2759（自然段落）
- Pool wikitext2：mean=2248 chars, min=1867, max=2580（跨段落拼接窗口）

#### Double-concat 问题

Pool 数据已经在 preprocess 阶段做过一次拼接。当通过 `--concat` 送入 `calib_dataset.py` 时，
`concat_dataset_element` 会**再次**拼接这些已经拼接过的文本，产生 **double-concat** 效应。

虽然 double-concat 后的 token 窗口在数量上足够（127-128 个），但 token content 与 baseline 使用的 single-concat 数据不同。

#### 缺失 pile-10k

对 8B 模型来说，最优 baseline 数据是 pile-10k（0.6512），但 pile-10k 从未出现在 MMGDC 候选池中。
候选池缺少最优数据源是另一个结构性弱点。

### 14.2 方法论问题

#### 梯度特征与量化精度的弱相关性

MMGDC 的核心假设是：梯度方向的覆盖度（logdet）能预测量化后的精度。
但诊断结果表明：从同一池中随机抽取 ≈ 梯度选择。

这意味着：
1. 当前梯度特征（layer-strength, hidden projection, position profile）未能捕捉到对量化精度真正重要的信息维度。
2. 或者 logdet 选择准则的信噪比不足——在候选池规模（~800 条）和选择规模（128 条）的比例下，greedy logdet 的增益被噪声淹没。

#### 模型规模效应

唯一正面结果出现在 9B 模型上（MMGDC +0.013）。可能的解释：
1. 更大的模型有更丰富的梯度结构，使梯度特征的信号更强。
2. 9B 模型（Qwen3.5 而非 Qwen3）可能与候选池中的数据有特殊的匹配性。
3. 统计噪声——需要更多 seed 验证。

### 14.3 评估方法论问题

#### Baseline 代码版本不一致

`calib_dataset.py` 在 2026-04-08 14:41 被修改。
- Baseline（qwen3_06b_minimal_fix）在 14:21 完成量化 → 使用旧代码
- 所有 MMGDC 验证实验在 16:28+ 运行 → 使用新代码
- 诊断实验在 18:57+ 运行 → 使用当前代码

当我们用当前代码重新运行 pile-10k baseline 时得到 0.3660（vs 旧 0.3546）。
用当前代码运行 wiki512 时得到 0.3539（vs 旧 0.3546 近似一致）。

这意味着 MMGDC 实验与 pile-10k baseline 之间的工作代码相同，
因此 **pile-10k (0.3660) 是 0.6B 的真正 baseline**。

#### 评估噪声

0.6B 模型上，同一数据不同 seed 的标准差约 0.02（randpool range = 0.039）。
这意味着梯度方法与随机方法的差异（MMGDC 0.3119 vs Random 0.3253, Δ=0.013）
仅为 0.6σ 左右，远未达到统计显著。

---

## 15. Conclusions and Path Forward

### 15.1 梯度方法的现状

**在当前实现下，MMGDC/ACS 梯度选择法未能稳定超过 random selection。**

- 0.6B/4B/8B：梯度方法全面低于 best existing baseline
- 0.6B 诊断：梯度 ≈ 随机（无统计显著差异）
- 9B：MMGDC 表现积极（+0.013），但需要更多验证

### 15.2 理论本身是否有误？

核心建模方向（set-level coverage > sample-level scoring）可能仍然正确。
但当前实现存在多个弱环节：

1. **候选池偏差**：预拼接数据、缺少 pile-10k 等高质量源
2. **特征信噪比低**：32 维随机投影 + 分桶可能丢失关键信息
3. **池规模过小**：~800 候选中选 128 条，greedy logdet 余地不足
4. **Quality weighting 失效**：GEP-based quality 在选择阶段反而引入偏差

### 15.3 下一步方向

如果要继续推进此方法，需要同时解决以下问题：

1. **候选池重建**：使用 raw（未预拼接）数据 + 加入 pile-10k、pileval-backup 等高性能源
2. **特征工程升级**：考虑直接用 Hessian 近似的 Fisher information matrix，而非低维梯度投影
3. **扩大候选池**：从 ~800 扩大到 5000+，给 logdet 更多选择空间
4. **去除 quality weighting**：先验证纯 logdet（无 quality 项）能否改善结果
5. **Multi-seed 验证**：所有实验至少 3 个 seed，并计算置信区间

### 15.4 替代方向

鉴于 pile-10k 以 0.3660 领先，也许更高效的方向是：

- **简单混合策略**：从 pile-10k + wikitext2 + domain-specific 中按比例混合
- **Online adaptation**：利用 AutoRound 优化过程中的梯度信号进行动态校准集调整
- **数据规模**：增加 nsamples（从 128 到 256/512）可能比精选 128 条更有效
> 证明如果目标是跨尺度、跨量化器地减少最差梯度方向估计误差，那么最合理的优化对象必须是集合级梯度方向覆盖，而 MMGDC 正是这个对象的可计算实现。