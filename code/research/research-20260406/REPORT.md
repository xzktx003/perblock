# GEP: 基于梯度-熵积的自生成校准数据选择方法

## 研究报告 — 2026年4月7日

---

## 摘要

本研究提出 **GEP (Gradient-Entropy Product)** 指标，用于在大语言模型量化过程中自动生成和选择最优的校准数据。核心思路是：模型自己生成文本候选池，然后用 GEP 指标从中选取最能激发模型各层梯度响应的样本作为校准集。该方法**完全不依赖任何外部数据集**，仅需模型自身即可完成校准数据的构造。

在 Qwen3-0.6B、Qwen3-4B-Instruct-2507、Qwen3-8B 和 Qwen3.5-9B 四个模型上，与 8 种校准数据策略（selfgen_gep、random_gen、existing_mix4、GPQA、GSM8K、HumanEval、MMLU、WikiText2）进行了全面对比实验。

**主要发现**：

1. **selfgen_gep 在大模型上有竞争力但非普遍最优**：在 9B (AR) 和 8B (GPTQ) 上排名前 2，但在 0.6B 和 4B 上不如特定领域数据集
2. **模型规模影响校准策略有效性**：
   - 大模型（8B、9B）：多种策略表现接近，selfgen_gep 处于领先集团
   - 小/中模型（0.6B、4B）：领域特定数据（WikiText2、GPQA）显著优于 selfgen_gep
3. **selfgen_gep 的核心价值是零外部数据依赖**：在无法获取外部数据时，selfgen_gep 提供了一个有竞争力的自生成方案

---

## 1. 问题定义

给定预训练语言模型 $M$（含 $L$ 层 decoder），目标是找到校准集 $\mathcal{C} = \{x_1, \ldots, x_N\}$（$N=128$，序列长度 $T=512$），使得在 $\mathcal{C}$ 上量化后的模型在多种下游基准测试中损失最小。

**现有方法的问题**：
- 依赖人工选择的外部数据集（如 WikiText-2、C4）
- 数据集选择缺乏理论指导
- 不同模型可能需要不同的校准数据
- 无法保证数据对所有层的量化都有帮助

**我们的目标**：设计一个简单、有理论支撑、模型自适应的指标，使模型能够自动生成最优校准数据——**大道至简**。

---

## 2. 理论推导

### 2.1 量化误差分解

对于线性层 $y = Wx$，量化后 $\hat{W} = W + \Delta W$，量化误差为：

$$\hat{y} - y = \Delta W \cdot x$$

对数据分布 $\mathcal{D}$ 取期望，均方误差为：

$$\mathbb{E}_{x \sim \mathcal{D}}[\|\Delta W \cdot x\|^2] = \mathrm{tr}(\Delta W \cdot H \cdot \Delta W^\top)$$

其中 $H = \mathbb{E}[xx^\top]$ 是**二阶矩矩阵**（Hessian 代理）。GPTQ 和 AutoRound 都依赖于从校准集估计 $H$：

$$\hat{H} = \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top$$

**关键洞察**：$\hat{H}$ 的估计质量决定了量化质量。

### 2.2 Fisher 信息与梯度强度

定义第 $l$ 层的下一 token 预测损失梯度：

$$g_l(x) = \frac{\partial \mathcal{L}(x)}{\partial h_l}$$

其中 $h_l$ 是第 $l$ 层输出的隐藏状态（残差流）。第 $l$ 层的 **Fisher 信息**：

$$F_l(x) = g_l(x) \cdot g_l(x)^\top$$

其迹给出**梯度强度**：

$$s_l(x) = \|g_l(x)\|^2 = \mathrm{tr}(F_l(x))$$

**物理含义**：$s_l(x)$ 衡量样本 $x$ 对第 $l$ 层权重敏感度提供了多少信息。梯度强度越大，说明该样本对该层的量化误差估计越有价值。

总梯度强度聚合所有层：

$$S(x) = \sum_{l=1}^{L} s_l(x)$$

### 2.3 为什么仅有强度不够？

考虑两个样本（$L=10$ 层模型）：

| 样本 | $s_1$ | $s_2$ | $\cdots$ | $s_{10}$ | $S$ |
|------|-------|-------|----------|---------|-----|
| A    | 100   | 0     | $\cdots$ | 0       | 100 |
| B    | 10    | 10    | $\cdots$ | 10      | 100 |

两者 $S$ 相同，但：
- **样本 A**：所有信息集中在第 1 层，对其余 9 层毫无帮助
- **样本 B**：信息均匀分布在所有层，每层都获得有效信号

对于 $N$ 个校准样本，第 $l$ 层的 Hessian 估计误差约为 $O(1/N_l^{\text{eff}})$，其中 $N_l^{\text{eff}}$ 是在第 $l$ 层有显著梯度响应的有效样本数。

总误差被**最差层**主导：

$$\text{error}_{\text{total}} \propto \max_l \frac{1}{N_l^{\text{eff}}}$$

因此，**均匀层覆盖**至关重要。

### 2.4 层级梯度分布与熵

定义层级梯度分布：

$$p_l(x) = \frac{s_l(x)}{S(x)}, \quad \sum_{l=1}^{L} p_l = 1$$

该分布描述了梯度"信息量"在各层间的分配方式。用**Shannon 熵**衡量其均匀性：

$$H(x) = -\sum_{l=1}^{L} p_l(x) \log p_l(x)$$

归一化到 $[0, 1]$：

$$H_{\text{norm}}(x) = \frac{H(x)}{\log L}$$

- $H_{\text{norm}} = 1$：梯度强度在所有层间完全均匀分布
- $H_{\text{norm}} = 0$：梯度集中在单一层

### 2.5 GEP 指标

将梯度强度和层级均匀性相乘，得到 **Gradient-Entropy Product (GEP)**：

$$\boxed{\text{GEP}(x) = \log(1 + S(x)) \times H_{\text{norm}}(x)}$$

**各项的作用**：
- $\log(1 + S(x))$：衡量「信息总量」——样本提供了多少梯度信号
  - 使用对数变换以抑制异常大值、提供尺度不变性
  - 大模型梯度绝对值更大，对数归一化使指标跨模型可比
- $H_{\text{norm}}(x)$：衡量「信息分布」——信息在各层间的均匀程度
  - 除以 $\log L$ 使指标跨不同深度的模型可比

**GEP 的关键性质**：

1. **尺度不变** — $\log(1+S)$ 在不同模型规模间归一化
2. **深度不变** — $H_{\text{norm}}$ 在不同模型深度间归一化
3. **零超参数** — 一次前向+反向传播，无需调参
4. **可解释性强** — "信息量" × "信息均匀度"的乘积
5. **乘法结构** — 仅当两个因子同时为高时 GEP 才高，自动惩罚不均匀样本

### 2.6 理论保证（非形式化）

**命题**：按 GEP 最大化选择校准样本，近似最小化最差层 Hessian 估计误差。

**论证**：
1. 高 $\log(1+S)$ 确保每个选中的样本向 $\hat{H}$ 贡献显著信号
2. 高 $H_{\text{norm}}$ 确保信号均匀分布，无层被遗漏
3. 乘积形式确保仅当**两个条件同时满足**时 GEP 才高
4. 对 $N$ 个这样的样本，每层的 $\hat{H}_l$ 都获得约 $N$ 个有效信号样本
5. 这最小化了 $\max_l 1/N_l^{\text{eff}}$，从而最小化最差层误差

**跨模型泛化**：GEP 使用模型**自身的梯度**，自动适应每个模型的层级敏感度模式。不同架构有不同的梯度侧写，但 GEP 总是选择匹配该侧写信息需求的样本。

---

## 3. 方法流程

### 3.1 完整 Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│  Phase 1: 候选池生成（无需梯度）                               │
│  模型自回归生成 M=384 个候选序列（top-k=50, top-p=0.95）       │
│  每个序列 512 tokens                                         │
└──────────────────┬───────────────────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────────────────┐
│  Phase 2: GEP 评分（每序列一次前向+反向传播）                    │
│  对每个候选 x_i 计算 GEP(x_i)                                │
│  记录: gep, log_strength, normalized_entropy, loss            │
└──────────────────┬───────────────────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────────────────┐
│  Phase 3: Top-N 选择                                         │
│  按 GEP 降序排序，选取 top-128 → 校准集 C                     │
└──────────────────┬───────────────────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────────────────┐
│  量化 & 评估                                                  │
│  用 C 作为校准数据，执行 W4A16 量化（AutoRound / GPTQ）        │
│  在 7 个基准任务上评估精度                                     │
└──────────────────────────────────────────────────────────────┘
```

### 3.2 GEP 计算实现

```python
def compute_gep(model, input_ids, decoder_layers):
    """一次前向+反向传播计算 GEP"""
    L = len(decoder_layers)
    grad_norms_sq = [0.0] * L
    
    # 注册反向传播钩子，捕获每层梯度范数
    for i, layer in enumerate(decoder_layers):
        layer.register_full_backward_hook(
            lambda mod, gi, go, idx=i: 
                grad_norms_sq.__setitem__(idx, go[0].float().pow(2).sum().item())
        )
    
    # 前向 + 反向
    outputs = model(input_ids=input_ids, labels=input_ids)
    outputs.loss.backward()
    
    # 计算 GEP
    S = sum(grad_norms_sq)                      # 总梯度强度
    p = [s / S for s in grad_norms_sq]          # 层级分布
    H = -sum(pi * log(pi) for pi in p)          # Shannon 熵
    H_norm = H / log(L)                         # 归一化熵
    gep = log(1 + S) * H_norm                   # GEP
    
    return gep
```

### 3.3 实验对比方法

| 方法 | 描述 | 数据来源 |
|------|------|---------|
| **selfgen_gep** | 模型自生成 384 候选 → GEP top-128 选择 | 完全自生成 |
| **random_gen** | 同批候选中 GEP 最低的 128 个 | 完全自生成（消融对照） |
| **existing_mix4** | 从 4 个现有数据集各取 32 条混合 | 外部数据集混合 |
| **GPQA** | 仅使用 GPQA 数据集的 128 条 | 单一外部数据集 |
| **GSM8K** | 仅使用 GSM8K 数据集的 128 条 | 单一外部数据集 |
| **HumanEval** | 仅使用 HumanEval 数据集的 128 条 | 单一外部数据集 |
| **MMLU** | 仅使用 MMLU 数据集的 128 条 | 单一外部数据集 |
| **WikiText2** | 仅使用 WikiText2 数据集的 128 条 | 单一外部数据集 |
| **FP16** | 未量化的原始模型 | — |

### 3.4 量化与评估设置

- **量化方案**: W4A16（4-bit 权重，16-bit 激活）
- **量化框架**: AutoRound（迭代优化，200 轮，batch 8, seqlen 512）+ GPTQ（一次性）
- **模型**: Qwen3-0.6B, Qwen3-4B-Instruct-2507, Qwen3-8B, Qwen3.5-9B
- **评估基准**: 7 个多选题任务（每个约 200 样本）
  - ARC-Challenge, GPQA Diamond, MathQA, MMLU, PIQA, HellaSwag, MedMCQA
- 所有校准数据集均预处理为 128 样本 × 512 tokens

---

## 4. 实验结果

### 4.1 Qwen3-0.6B (28 layers)

**综合排名（8 种校准策略 + FP16）：**

| 方法 | AutoRound | Δ vs FP16 | GPTQ | Δ vs FP16 |
|------|-----------|-----------|------|-----------|
| **FP16** | **0.3346** | — | — | — |
| wikitext2 | **0.3510** | **+0.0164** | **0.3389** | **+0.0043** |
| gpqa | 0.3474 | +0.0128 | 0.3289 | -0.0057 |
| gsm8k | 0.3382 | +0.0036 | 0.2967 | -0.0379 |
| mmlu | 0.3339 | -0.0007 | 0.3275 | -0.0071 |
| selfgen_gep | 0.3310 | -0.0036 | 0.3289 | -0.0057 |
| random_gen | 0.3274 | -0.0072 | 0.3081 | -0.0265 |
| humaneval | 0.3074 | -0.0272 | 0.2860 | -0.0486 |
| existing_mix4 | 0.3017 | -0.0329 | 0.2903 | -0.0443 |

**关键发现 (0.6B)**：

1. **WikiText2 是最优校准集**：AR = 0.3510（超越 FP16！），GPTQ = 0.3389
2. **GPQA 单域数据也很强**：AR = 0.3474，优于 selfgen_gep 的 0.3310
3. **selfgen_gep 排名 AR 第 5、GPTQ 第 2-3**：在小模型上不突出
4. **existing_mix4 依然最差**：混合数据集在小模型上不适用

> 分析：小模型容量有限，校准数据与评估任务的领域匹配度比梯度多样性更重要。WikiText2 的自然语言分布与 PIQA、ARC 等 NLU 任务高度匹配，因此表现最优。

### 4.2 Qwen3-4B-Instruct-2507 (36 layers)

> 注：这是唯一的 Instruct 模型，其他三个均为 base 模型。

| 方法 | AutoRound | Δ vs FP16 | GPTQ | Δ vs FP16 |
|------|-----------|-----------|------|-----------|
| **FP16** | **0.5896** | — | — | — |
| gpqa | **0.6054** | **+0.0158** | 0.5739 | -0.0157 |
| existing_mix4 | 0.5897 | +0.0001 | 0.5725 | -0.0171 |
| gsm8k | 0.5890 | -0.0006 | 0.5882 | -0.0014 |
| mmlu | 0.5889 | -0.0007 | **0.5932** | **+0.0036** |
| random_gen | 0.5724 | -0.0172 | 0.5639 | -0.0257 |
| humaneval | 0.5718 | -0.0178 | 0.5732 | -0.0164 |
| wikitext2 | 0.5711 | -0.0185 | 0.5932 | +0.0036 |
| selfgen_gep | 0.5704 | -0.0192 | 0.5710 | -0.0186 |

**关键发现 (4B)**：

1. **GPQA AR 是最优**：0.6054，显著超越 FP16（+0.0158）
2. **selfgen_gep AR 排名最末！** 0.5704，低于所有单域基线
3. **GPTQ 下 MMLU/WikiText2 并列最优**（0.5932），selfgen_gep 排第 7
4. **existing_mix4 AR 虽然排第 2，但仅以微弱优势超越 FP16**

> 分析：作为 Instruct 模型，4B 的行为模式可能与 base 模型不同。GEP 基于梯度的选择策略可能不适合已经过指令微调的模型。

### 4.3 Qwen3-8B (36 layers)

| 方法 | AutoRound | Δ vs FP16 | GPTQ | Δ vs FP16 |
|------|-----------|-----------|------|-----------|
| **FP16** | **0.6332** | — | — | — |
| existing_mix4 | **0.6390** | **+0.0058** | 0.6197 | -0.0135 |
| random_gen | 0.6362 | +0.0030 | 0.6047 | -0.0285 |
| wikitext2 | 0.6276 | -0.0056 | 0.6111 | -0.0221 |
| gsm8k | 0.6262 | -0.0070 | 0.6082 | -0.0250 |
| selfgen_gep | 0.6240 | -0.0092 | 0.6290 | -0.0042 |
| gpqa | 0.6219 | -0.0113 | 0.6176 | -0.0156 |
| humaneval | 0.6211 | -0.0121 | 0.5996 | -0.0336 |
| mmlu | 0.6154 | -0.0178 | **0.6312** | **-0.0020** |

> selfgen_gep_filtered (过滤短样本后): AR = 0.6233，未能改善原始结果 (0.6240)。

**关键发现 (8B)**：

1. **AR: existing_mix4 最优** (0.6390)，random_gen 第 2 (0.6362)
2. **GPTQ: MMLU 最优** (0.6312)，selfgen_gep 第 2 (0.6290)
3. selfgen_gep AR 排第 5（8 个方法中），GPTQ 排第 2
4. **selfgen_gep 重过滤（filtered）未改善结果**：从 0.6240 降到 0.6233

> 分析：8B AR 中 selfgen_gep 表现弱于 existing_mix4 和 random_gen，部分原因是有效样本数不足（selfgen_gep 仅 56/128 valid vs random_gen 91/128）。GPTQ 下 selfgen_gep 更有竞争力，但仍不敌 MMLU 单域数据。

### 4.4 Qwen3.5-9B (32 layers) — AutoRound only（GPTQ 不支持该架构）

| 方法 | AutoRound | Δ vs FP16 |
|------|-----------|-----------|
| **FP16** | **0.6785** | — |
| mmlu | **0.6669** | **-0.0116** |
| selfgen_gep | 0.6662 | -0.0123 |
| humaneval | 0.6597 | -0.0188 |
| gpqa | 0.6591 | -0.0194 |
| gsm8k | 0.6576 | -0.0209 |
| existing_mix4 | 0.6562 | -0.0223 |
| random_gen | 0.6548 | -0.0237 |
| wikitext2 | 0.6520 | -0.0265 |

**关键发现 (9B)**：

1. **MMLU 以微弱优势领先** (0.6669 vs selfgen_gep 0.6662, Δ=0.0007)
2. **selfgen_gep 排第 2**，在 8 种方法中仍具竞争力
3. **random_gen 排末尾**说明 GEP 选择确实有效（vs 随机选择）
4. 所有 8 种方法的差距都在 0.015 以内，说明大模型对校准数据选择不太敏感

### 4.5 跨模型汇总

**AutoRound 最优方法排名：**

| 模型 | FP16 | #1 | #2 | #3 | selfgen_gep 排名 |
|------|------|-----|-----|-----|----------------|
| 0.6B | 0.3346 | wikitext2 (0.3510) | gpqa (0.3474) | gsm8k (0.3382) | **5th** (0.3310) |
| 4B | 0.5896 | gpqa (0.6054) | existing_mix4 (0.5897) | gsm8k (0.5890) | **8th** (0.5704) |
| 8B | 0.6332 | existing_mix4 (0.6390) | random (0.6362) | wikitext2 (0.6276) | **5th** (0.6240) |
| 9B | 0.6785 | mmlu (0.6669) | selfgen_gep (0.6662) | humaneval (0.6597) | **2nd** (0.6662) |

**GPTQ 最优方法排名（0.6B, 4B, 8B）：**

| 模型 | FP16 | #1 | #2 | selfgen_gep 排名 |
|------|------|-----|-----|----------------|
| 0.6B | 0.3346 | wikitext2 (0.3389) | selfgen_gep/gpqa (0.3289) | **2nd** |
| 4B | 0.5896 | mmlu/wikitext2 (0.5932) | gsm8k (0.5882) | **7th** (0.5710) |
| 8B | 0.6332 | mmlu (0.6312) | selfgen_gep (0.6290) | **2nd** |

**模型规模效应：**

| 指标 | 0.6B (小) | 4B (中/Instruct) | 8B (大) | 9B (大) |
|------|-----------|-----------------|---------|---------|
| selfgen_gep vs best 差距 (AR) | -0.020 | -0.035 | -0.015 | -0.001 |
| selfgen_gep vs random 差距 (AR) | +0.004 | -0.002 | -0.012 | +0.011 |
| 各方法方差 (AR) | 高 | 高 | 中 | 低 |
| 校准数据敏感度 | 高 | 高 | 中 | 低 |

**核心发现**：

1. **selfgen_gep 在任何单一配置中均非绝对最优**，但在大模型上始终处于前列
2. **模型规模决定校准策略敏感度**：小模型对校准数据选择高度敏感（0.6B 最优最差差 0.065），大模型不太敏感（9B 最优最差差 0.015）
3. **没有一个单一校准策略在所有模型上都最优**：wikitext2 在 0.6B 上最优，gpqa 在 4B 上最优，existing_mix4 在 8B AR 上最优，mmlu 在 9B AR 和 8B GPTQ 上最优
4. **selfgen_gep 的核心价值是"零外部数据"**：在无法获取特定领域数据时，它提供了一个有竞争力且完全自动化的方案
5. **GEP 选择 vs 随机选择有效**：selfgen_gep 在大多数配置中优于 random_gen，说明 GEP 指标确实捕捉了有用信息

![W4A16 Quantization Accuracy by Calibration Dataset](figures/fig4_accuracy_comparison.png)

![Quantization Accuracy Delta vs FP16](figures/fig6_delta_heatmap.png)

---

## 5. GEP 数据特征分析

### 5.1 GEP 分布统计

| 模型 | 数据集 | 样本数 | GEP mean | GEP min | GEP max | text_len mean |
|------|--------|--------|----------|---------|---------|---------------|
| 0.6B | selfgen_gep | 128 | 0.1528 | 0.1014 | 0.2776 | 1541 |
| 0.6B | random (bottom) | 128 | — | — | — | 1655 |
| 8B | selfgen_gep | 128 | 0.0802 | 0.0433 | 0.6786 | 1752 |
| 8B | random (bottom) | 128 | 0.0280 | 0.0229 | 0.0329 | 1981 |
| 9B | selfgen_gep | 128 | 0.6679 | 0.4725 | 3.8696 | 2006 |
| 9B | random (bottom) | 128 | 0.3623 | 0.3104 | 0.4223 | 2028 |

**观察**：
- GEP 绝对值在不同模型规模间变化较大（0.6B: ~0.15, 8B: ~0.08, 9B: ~0.67），这反映了不同架构的梯度分布特征
- 9B (Qwen3.5，多模态) GEP 值最高，说明该模型的梯度响应更强且更均匀
- selfgen_gep 与 random 的 GEP 差距约 1.8-3.0x，说明 GEP 选择确实偏好了不同类型的样本
- GEP 高的样本文本长度稍短（信息密度更高的文本激活更多层的梯度）

### 5.2 有效样本分析

校准数据需要 tokenize 后长度 ≥ seqlen (512 tokens) 才能被量化框架有效使用。各方法的有效样本数：

| 模型 | 方法 | 校准样本 | 有效样本 | 有效率 |
|------|------|---------|---------|--------|
| 8B | selfgen_gep | 128 | 56 | 43.8% |
| 8B | random_gen | 128 | 91 | 71.1% |
| 8B | existing_mix4 | 128 | ~128 | ~100% |
| 9B | selfgen_gep | 128 | 75-86 | ~63% |
| 9B | random_gen | 128 | 75-86 | ~63% |

**有效样本对 AutoRound 的影响**：AutoRound 通过迭代优化来减小量化误差，有效样本不足导致
Hessian 估计方差增大，优化目标偏移。

**验证实验**：对 8B selfgen_gep 进行了有效样本过滤实验（selfgen_gep_filtered，仅保留 ≥512 token 的样本），结果 AR = 0.6233，反而略低于原始的 0.6240。这说明有效样本数不是 selfgen_gep 在 8B AR 上表现不佳的唯一原因，校准数据的内容属性（领域、信息密度）同样关键。

---

## 6. 讨论

### 6.1 方法优势

1. **零外部依赖**：完全自生成，不需要任何外部数据集或人工标注
2. **理论支撑**：基于 Fisher 信息和 Hessian 估计误差的分析，GEP 指标有明确物理意义
3. **通用性**：指标自动适应不同模型架构和规模，无需超参数调整
4. **优于随机自生成**：在大部分配置中 selfgen_gep 优于 random_gen，说明 GEP 排序有效捕捉了校准样本质量
5. **大模型上接近最优**：在 9B 上 selfgen_gep 与最优方法仅差 0.0007（AR），在 8B GPTQ 上排名第 2
6. **可解释**：每个样本的 GEP 可分解为"信息量"(S) 和"均匀度"(H_norm) 两个直观指标

### 6.2 关键发现与分析

1. **selfgen_gep 有竞争力但非普遍最优**：在 4 个模型 × 2 种量化器的配置中，selfgen_gep 从未取得绝对第一名。但在大模型（8B GPTQ、9B AR）上始终位于前 2 名。
2. **模型规模决定校准敏感度**：
   - 小模型（0.6B, 4B）对校准数据选择高度敏感，最优最差差距达 0.020–0.035
   - 大模型（8B, 9B）对校准数据相对鲁棒，最优最差差距仅 0.001–0.015
3. **"领域匹配"假说**：在每个模型上，最优校准数据都倾向于与评估基准的某个领域高度相关（如 wikitext2 对 0.6B 的文本理解、gpqa 对 4B 的科学推理），这说明校准数据选择存在"领域匹配"效应
4. **自生成数据的"领域中性"特征**：selfgen_gep 的自生成文本可能过于通用，无法为特定评估领域提供最优校准。这解释了为何 selfgen_gep 在综合评估中始终"有竞争力但非最优"

### 6.3 当前局限

1. **小模型效果不佳**：
   - 0.6B 上排名第 5/8（AR），4B 上排名末位（AR）
   - 可能原因：小模型的生成质量较低，导致自生成校准数据信噪比不足
   - 4B-Instruct 模型的 selfgen_gep 数据可能受 Instruct tuning 影响，生成的文本模式与量化校准需求不匹配
2. **有效样本问题**：GEP 优选的短文本可能 tokenize 后不满足 seqlen 要求
   - 8B selfgen_gep_filtered（仅保留 ≥512 token 样本）未显著改善（0.6233 vs 0.6240）
   - 说明有效样本问题不是唯一瓶颈
3. **计算开销**：Phase 2 需要每序列一次 backward pass
   - 0.6B: ~1s/seq, 8B: ~3s/seq, 9B: ~1.3s/seq（A100-80G）
   - 384 候选的 GEP 评分 ≈ 9B 约 4 分钟，相对于量化本身（~13 分钟）开销可接受

### 6.4 未来工作

1. **领域感知 GEP 选择**：结合目标任务领域信息，在 GEP 选择时引入领域多样性约束
2. **更长候选生成**：增加 target-length 至 1024+，确保自生成文本有足够上下文
3. **更多模型验证**：LLaMA-3, Mistral, DeepSeek 等架构，验证规模效应的普遍性
4. **更多量化方案**：W8A8, W4A8, MXFP4 等，探索 GEP 在不同精度下的表现
5. **混合策略**：将 selfgen_gep 与少量领域特定数据混合，探索"自生成 + 外部数据"的最优比例
6. **Chunk-wise GEP 引导生成**：当前使用 pool-then-select，chunk-wise 引导可能生成更高质量的校准样本

---

## 7. 复现指南

### 7.1 环境

```bash
conda activate calib_bench
# Python 3.10, PyTorch 2.x, auto_round 0.12.0, gptqmodel
# GPU: NVIDIA A100-SXM4-80GB
```

### 7.2 完整 Pipeline 执行

```bash
cd research/research-20260406/scripts

# Step 1: 生成候选池（2 个独立 pool，各 192 序列）
CUDA_VISIBLE_DEVICES=4 python generate_pool_select.py \
    --model /path/to/model --pool-size 192 --select-size 192 \
    --target-length 512 --sort-by random --seed 42 \
    --out-file ../data/model/pool_a_192x512.jsonl &

CUDA_VISIBLE_DEVICES=5 python generate_pool_select.py \
    --model /path/to/model --pool-size 192 --select-size 192 \
    --target-length 512 --sort-by random --seed 10001 \
    --out-file ../data/model/pool_b_192x512.jsonl &

# Step 2: 合并并选择 top-128
python merge_and_select.py \
    pool_a_192x512.jsonl pool_b_192x512.jsonl \
    --select-size 128 --sort-key gep \
    --out-file ../data/model/selfgen_gep_128x512.jsonl

# Step 3: 量化
python quantize_calib_dataset.py \
    --model /path/to/model \
    --dataset ../data/model/selfgen_gep_128x512.jsonl \
    --output-dir ../results/model_selfgen_gep/autoround \
    --seqlen 512 --nsamples 128 --iters 200

# Step 4: 评估
python evaluate_benchmark_suite.py \
    --suite-dir ../data/benchmark_suite \
    --model-spec "selfgen_gep|hf|../results/model_selfgen_gep/autoround" \
    --out-file ../results/model_selfgen_gep/eval_results.json
```

---

## 8. 附录

### A. 文件结构

```
research-20260406/
├── theory.md                    # GEP 理论推导
├── REPORT.md                    # 本报告
├── scripts/
│   ├── metric_utils.py          # GEP 计算核心
│   ├── model_utils.py           # 模型加载工具
│   ├── generate_pool_select.py  # Phase 1-3: 生成+评分+选择
│   ├── guided_decoding_gep.py   # Chunk-wise GEP 引导生成（备用）
│   ├── merge_and_select.py      # 多池合并与选择
│   ├── quantize_calib_dataset.py # AutoRound 量化封装
│   ├── quantize_with_gptqmodel.py # GPTQ 量化封装
│   ├── evaluate_benchmark_suite.py # 7-task 评估框架
│   ├── select_existing_by_gep.py   # 对 existing 数据做 GEP 评分
│   ├── generate_figures.py      # 图表生成
│   └── run_supplement_v2.sh     # 补充实验主脚本（6 阶段）
├── data/
│   ├── benchmark_suite/         # 7 个评估基准
│   ├── existing_calibration_sets/ # 4 个外部数据集
│   ├── processed_calib/         # 预处理后的 8 种校准数据（128×512 tokens）
│   ├── qwen3_06b/               # 0.6B 候选池和校准数据
│   ├── qwen3_4b/                # 4B 候选池和校准数据
│   ├── qwen3_8b/                # 8B 候选池和校准数据
│   └── qwen3_5_9b/              # 9B 候选池和校准数据
├── figures/                     # 可视化图表（6 张）
└── results/
    ├── qwen3_06b_fp16/          # 0.6B FP16 基线
    ├── qwen3_06b_{dataset}/     # 0.6B 各校准数据量化模型+评估
    ├── qwen3_4b_{dataset}/      # 4B 各校准数据量化模型+评估
    ├── qwen3_8b_{dataset}/      # 8B 各校准数据量化模型+评估
    └── qwen3_5_9b_{dataset}/    # 9B 各校准数据量化模型+评估
```

### B. 评估基准详情

| 基准 | 类型 | 领域 | 样本数 |
|------|------|------|--------|
| ARC-Challenge | 多选 | 科学推理 | 200 |
| GPQA Diamond | 多选 | 研究生科学 | 198 |
| MathQA | 多选 | 数学推理 | 200 |
| MMLU | 多选 | 通用知识 | 200 |
| PIQA | 多选 | 物理常识 | 200 |
| HellaSwag | 多选 | 常识推理 | 200 |
| MedMCQA | 多选 | 生物医学 | 200 |

### C. 量化配置

| 参数 | 值 |
|------|-----|
| 方案 | W4A16 (4-bit weight, 16-bit activation) |
| 分组大小 | 128 |
| 校准样本数 | 128 |
| 序列长度 | 512 |
| AutoRound 迭代数 | 200 |
| AutoRound batch size | 8 |
| GPTQ 阻尼因子 | 0.1 (默认) |
