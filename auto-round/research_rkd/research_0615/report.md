# Qwen3.5-9B 自适应量化方法验证实验报告

> 模型：Qwen3.5-9B（Multimodal, text 32层），W4A16（group=128）
> GPU: 0号卡 + 7号卡。环境：`calib_bench`。
> 日期：2026-06-15

---

## 1. 实验目的

在 Qwen3.5-9B 上复现并验证 Qwen3-8B 上的自适应量化结论：
1. W4-MSE 在数据偏移场景下退化显著
2. LALW+ALS 对数据偏移更鲁棒
3. 在困难任务（代码生成、阅读理解）上差异更明显

---

## 2. 实验设置

### 2.1 模型信息

| 项目 | 值 |
|------|-----|
| 模型 | Qwen3.5-9B (Qwen3_5ForConditionalGeneration) |
| 架构 | 32 text layers + vision encoder |
| 层前缀 | `model.language_model.layers.{0-31}` |
| 末层 | `model.language_model.layers.31` |
| 量化模式 | `--force-llm-mode`（仅量化 text 部分） |

### 2.2 量化超参数（复用 Qwen3-8B 设置）

| 参数 | 值 |
|------|-----|
| bits / group | W4A16, group=128 |
| iters | 200 |
| nsamples / seqlen | 128 / 512 |
| batch | 1 |
| 中间层 lr | 0.005 (1/iters) |
| 末层 lr | 0.0025 (0.5/iters) |
| lr scheduler | cosine, η_min=5% |
| 末层目标 (LOQ/LALW+ALS) | Band-RKL + λ_fwd=0.1 |
| LALW β | 0.5 |

### 2.3 对比方法

| 方法 | 中间层 | 末层 | 自适应 |
|------|--------|------|--------|
| FP | — | — | — |
| W4-MSE | MSE | MSE | 无 |
| LOQ | Huber | Band-RKL | 无 |
| LALW+ALS | 自适应选择+加权 | Band-RKL | 双重自适应 |

### 2.4 权重分布分析（Qwen3.5-9B FP 基线）

LALW+ALS 量化前需统计各 text block 的权重分布，用于自动确定 **LALW 损失权重** 与 **ALS 损失选择**（Huber / MSE）。本实验在 LALW+ALS 量化启动时 **on-the-fly** 从 FP 权重计算（日志 `[Adaptive] Computing weight distribution on-the-fly...`），与离线脚本结果一致。完整 JSON 见 `results/weight_distribution_analysis.json`。

#### 2.4.1 统计范围与脚本

| 项目 | 说明 |
|------|------|
| 模型 | `/data01/datasets/Qwen3.5-9B`，FP16 加载 |
| 统计对象 | 32 个 text block：`model.language_model.layers.{0–31}` |
| 参量范围 | 每层 block 内 **全部 `weight` 张量**（linear_attn / self_attn / MLP / LayerNorm 等），**不含** bias；vision encoder 不统计 |
| 脚本 | `research_0612/scripts/analyze_weight_distribution.py`（LALW+ALS 调用 `research_0612/scripts/quantize_adaptive.py` 内同名函数） |
| 层键 | 内部以 `model.layers.{idx}` 索引，量化时按 **layer index** 与 `model.language_model.layers.{idx}` 对应 |

每层参数量：linear 层 block ≈ **2.18×10⁸**，full-attention 层 block ≈ **2.10×10⁸**（24 linear + 8 full，3×linear + 1×full 交替）。

#### 2.4.2 Kurtosis 的计算方法

对第 $l$ 层，将该 block 内所有 weight 展平后拼接为向量 $\mathbf{w}=(w_1,\ldots,w_N)$，计算：

$$
\mu = \frac{1}{N}\sum_{i=1}^{N} w_i, \quad
\sigma = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(w_i - \mu)^2}
$$

$$
\kappa_l = \frac{\frac{1}{N}\sum_{i=1}^{N}(w_i - \mu)^4}{\sigma^4 + \varepsilon}, \quad \varepsilon = 10^{-12}
$$

这是 **Pearson 峰度**（四阶标准化矩），**不是** excess kurtosis（不减 3）。理想正态分布 $\kappa \approx 3$；$\kappa \gg 3$ 表示 **heavy tail**，W4 量化时 MSE 易被少数 outlier 主导。

**Outlier ratio**（辅助 LALW）：

$$
r_l = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\big[|w_i| > 3\sigma\big]
$$

**LALW 难度分数与权重**（$\beta=0.5$）：

$$
d_l = \frac{\kappa_l}{\bar{\kappa}} \cdot \left(1 + \beta \cdot \frac{r_l}{\bar{r}}\right), \quad \alpha_l = \frac{d_l}{\bar{d}}
$$

**ALS 阈值**：$\tau = \text{median}(\{\kappa_l\})$（P50）；$\kappa_l > \tau$ → Huber，否则 → MSE。

#### 2.4.3 汇总统计

| 统计量 | Qwen3.5-9B（32 text layers） | Qwen3-8B（36 layers，0612 对照） |
|--------|------------------------------|----------------------------------|
| Kurtosis 范围 | **12.78 – 35.39** | 29.03 – 34,771.66 |
| Kurtosis 中位数（ALS 阈值 $\tau$） | **24.02** | 84.52 |
| Outlier ratio 范围 | 0.53% – 0.83% | 0.098% – 1.58% |
| LALW $\alpha_l$ 范围 | **0.576 – 1.523** | 0.18 – 11.81 |
| ALS 分割 | **16 Huber / 16 MSE** | 18 Huber / 18 MSE |

与 Qwen3-8B 相比，9B text 部分 kurtosis **动态范围显著收窄**（约 3× 而非 3 个数量级），但层间仍有明显异质性；首尾及中后段（L13、L29–L30）峰度更高，故自适应策略仍然必要。

#### 2.4.4 逐层分布

| Layer | 类型* | $\kappa_l$ | Outlier % | $\alpha_l$ | ALS |
|-------|-------|-----------|-----------|------------|-----|
| L0 | linear | 25.64 | 0.76 | 1.121 | Huber |
| L1 | linear | 22.37 | 0.68 | 0.938 | MSE |
| L2 | linear | 24.20 | 0.69 | 1.019 | Huber |
| L3 | full | 12.78 | 0.83 | **0.576** | MSE |
| L4 | linear | 21.71 | 0.70 | 0.922 | MSE |
| L5 | linear | 20.61 | 0.68 | 0.865 | MSE |
| L6 | linear | 19.01 | 0.72 | 0.813 | MSE |
| L7 | full | 19.20 | 0.70 | 0.815 | MSE |
| L8 | linear | 24.43 | 0.69 | 1.030 | Huber |
| L9 | linear | 26.54 | 0.69 | 1.121 | Huber |
| L10 | linear | 25.36 | 0.70 | 1.077 | Huber |
| L11 | full | 26.32 | 0.67 | 1.098 | Huber |
| L12 | linear | 27.41 | 0.74 | 1.183 | Huber |
| L13 | linear | **35.39** | 0.73 | **1.523** | Huber |
| L14 | linear | 31.01 | 0.75 | 1.350 | Huber |
| L15 | full | 29.26 | 0.70 | 1.241 | Huber |
| L16 | linear | 31.52 | 0.74 | 1.361 | Huber |
| L17 | linear | 29.82 | 0.78 | 1.316 | Huber |
| L18 | linear | 23.20 | 0.78 | 1.021 | MSE |
| L19 | full | 24.44 | 0.73 | 1.052 | Huber |
| L20 | linear | 17.62 | 0.74 | 0.762 | MSE |
| L21 | linear | 16.28 | 0.72 | 0.696 | MSE |
| L22 | linear | 16.51 | 0.69 | 0.696 | MSE |
| L23 | full | 18.29 | 0.69 | 0.771 | MSE |
| L24 | linear | **15.11** | 0.64 | 0.624 | MSE |
| L25 | linear | 16.93 | 0.62 | 0.692 | MSE |
| L26 | linear | 20.76 | 0.57 | 0.827 | MSE |
| L27 | full | 24.00 | 0.80 | 1.065 | MSE |
| L28 | linear | 24.04 | 0.60 | 0.972 | Huber |
| L29 | linear | 30.11 | 0.53 | 1.172 | Huber |
| L30 | linear | 34.61 | 0.61 | 1.406 | Huber |
| L31 | full | 19.75 | 0.79 | 0.875 | MSE |

\* 3×linear + 1×full 交替（`full_attention_interval=4`）。

**主要模式**：

1. **高峰度层**：L13（$\kappa=35.39$，$\alpha$ 最大）、L30（34.61）、L16（31.52）— 中后段 linear 层 heavy-tail 最明显。
2. **低峰度层**：L3 full-attn（12.78，$\alpha$ 最小 0.576）、L24（15.11）— full-attention 层整体 kurtosis 偏低。
3. **L0–L2 首层**：kurtosis 25–26，高于 8B 中间层但远低于 8B 首层（$\kappa \approx 1.6\times10^4$）。
4. **ALS 分割非简单"首尾 Huber"**：Huber 层集中在 L0、L2、L8–L17、L19、L28–L30；MSE 层含 L1、L3–L7、L18、L20–L27、L31。

#### 2.4.5 复现

```bash
conda activate calib_bench
cd research_rkd/research_0615

python ../research_0612/scripts/analyze_weight_distribution.py \
  --model /data01/datasets/Qwen3.5-9B \
  --output results \
  --device cpu
```

LALW+ALS 量化时无需预跑上述脚本；`quantize_adaptive.py` 会在 GPU 量化前自动调用同一套统计逻辑。

### 2.5 校准集

| 校准集 | 偏移类型 | 数据源 |
|--------|----------|--------|
| pile-10k | 域内 | `NeelNanda/pile-10k` |
| Arabic | 跨语言偏移 | `ieasybooks/arabic-text` |
| GSM8K | 跨域偏移 | `gsm8k` |

### 2.6 测试集

**标准 7 任务**：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, mathqa

**困难 2 任务**：ifeval (prompt_level_strict_acc), humaneval_plus (pass@1)

---

## 3. 标准任务结果

### 3.1 Pile-10k 校准（域内）

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |
|------|---------|------|-------|-----|------------|-------|--------|------|-----------|
| FP | 0.4931 | 0.7873 | 0.8878 | 0.7564 | 0.5371 | 0.5614 | 0.4663 | 0.6413 | — |
| W4-MSE | 0.4921 | 0.7502 | 0.7923 | 0.7225 | 0.5401 | 0.5461 | 0.4302 | 0.6105 | -0.0309 |
| LOQ | 0.4912 | 0.7502 | 0.7953 | 0.7222 | 0.5401 | 0.5461 | 0.4302 | 0.6107 | -0.0306 |
| LALW+ALS | 0.4915 | 0.7502 | 0.7968 | 0.7199 | 0.5401 | 0.5461 | 0.4302 | 0.6107 | -0.0307 |

### 3.2 Arabic 校准（跨语言偏移）

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |
|------|---------|------|-------|-----|------------|-------|--------|------|-----------|
| FP | 0.4931 | 0.7873 | 0.8878 | 0.7564 | 0.5371 | 0.5614 | 0.4663 | 0.6413 | — |
| W4-MSE | 0.4924 | 0.7502 | 0.7923 | 0.7223 | 0.5401 | 0.5461 | 0.4302 | 0.6105 | -0.0308 |
| LOQ | 0.4912 | 0.7502 | 0.7968 | 0.7203 | 0.5401 | 0.5461 | 0.4302 | 0.6107 | -0.0307 |
| LALW+ALS | 0.4924 | 0.7502 | 0.7945 | 0.7197 | 0.5401 | 0.5461 | 0.4302 | 0.6105 | -0.0309 |

### 3.3 GSM8K 校准（跨域偏移）

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |
|------|---------|------|-------|-----|------------|-------|--------|------|-----------|
| FP | 0.4931 | 0.7873 | 0.8878 | 0.7564 | 0.5371 | 0.5614 | 0.4663 | 0.6413 | — |
| W4-MSE | 0.4913 | 0.7502 | 0.7968 | 0.7209 | 0.5401 | 0.5461 | 0.4302 | 0.6108 | -0.0305 |
| LOQ | 0.4923 | 0.7502 | 0.7915 | 0.7220 | 0.5401 | 0.5461 | 0.4302 | 0.6103 | -0.0310 |
| LALW+ALS | 0.4920 | 0.7502 | 0.7938 | 0.7226 | 0.5401 | 0.5461 | 0.4302 | 0.6107 | -0.0306 |

---

## 4. 困难任务结果

### 4.1 Pile-10k 校准（域内）

| 方法 | ifeval | humaneval_plus |
|------|--------|----------------|
| FP | 0.4510 | 0.6280 |
| W4-MSE | 0.4381 | 0.5488 |
| LOQ | 0.4307 | 0.5549 |
| LALW+ALS | 0.4307 | 0.5549 |

### 4.2 Arabic 校准（跨语言偏移）

| 方法 | ifeval | humaneval_plus |
|------|--------|----------------|
| FP | 0.4510 | 0.6280 |
| W4-MSE | 0.4381 | 0.5488 |
| LOQ | 0.4288 | 0.5488 |
| LALW+ALS | 0.4307 | 0.5732 |

### 4.3 GSM8K 校准（跨域偏移）

| 方法 | ifeval | humaneval_plus |
|------|--------|----------------|
| FP | 0.4510 | 0.6280 |
| W4-MSE | 0.4214 | 0.5732 |
| LOQ | 0.4214 | 0.5610 |
| LALW+ALS | 0.4270 | 0.5732 |

---

## 5. 结果分析

### 5.1 标准任务（跨域 / 跨语言偏移）

三种校准集下，W4-MSE / LOQ / LALW+ALS 相对 FP 的平均 Gap 均在 **-0.0305 ~ -0.0310**，偏移场景间差异很小：

| 校准集 | W4-MSE Gap | LOQ Gap | LALW+ALS Gap |
|--------|-----------|---------|--------------|
| Pile-10k（域内） | -0.0309 | -0.0306 | -0.0307 |
| Arabic（跨语言） | -0.0308 | -0.0307 | -0.0309 |
| GSM8K（跨域） | -0.0305 | -0.0310 | -0.0306 |

主要退化来自 **mmlu**（-0.037）和 **gsm8k**（-0.09 ~ -0.10），agieval / bbh / arc_c / mathqa 基本持平。跨语言（Arabic）与跨域（GSM8K）校准并未显著放大 W4-MSE 的额外退化，三种量化方法在偏移场景下表现接近。

### 5.2 困难任务

- **humaneval_plus**：FP 0.628 → 量化后 0.55~0.57；Arabic 校准下 LALW+ALS 最高（0.5732），与 FP 差距最小。
- **ifeval**：FP 0.451 → 量化后 0.42~0.44；GSM8K 校准下各方法均降至 ~0.421~0.427，偏移影响更明显。

---

## 6. 实验状态

| 阶段 | 状态 |
|------|------|
| 权重分布分析 | ✅ `results/weight_distribution_analysis.json` |
| 量化 (9 模型) | ✅ 已完成 |
| 标准 7 任务评测 | ✅ 已完成（GPU0 + GPU7，10 模型 × 7 任务） |
| 困难任务评测 (ifeval + humaneval) | ✅ 已完成（GPU0 hard_g1 + GPU7 hard_g2） |
| 报告填充 | ✅ `python scripts/collect_results.py` |

*更新时间：2026-06-25*
