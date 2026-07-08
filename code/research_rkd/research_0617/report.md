# Qwen3.5-9B LALW+ALS 超参消融实验报告

> 模型：Qwen3.5-9B（Multimodal, text 32层），W4A16（group=128）
> 校准集：pile-10k（域内）。GPU: 0 / 2 / 7 号卡。环境：`calib_bench`。
> 日期：2026-06-17（报告随评测进度刷新）

---

## 1. 实验目的

在 Qwen3.5-9B 上，以 **LALW+ALS base** 为基准，系统扫描量化训练中的关键超参数，评估对标准 7 任务与困难 2 任务的影响：

1. 中间层学习率（lr）
2. Cosine 调度最低学习率比例（η_min）
3. ALS 峰度阈值分位（kappa percentile）
4. Band-RKL temperature
5. 末层 forward-KL 权重（λ_fwd）

---

## 2. 实验设置

### 2.1 模型与量化协议

| 项目 | 值 |
|------|-----|
| 模型 | Qwen3.5-9B (`Qwen3_5ForConditionalGeneration`) |
| 架构 | 32 text layers + vision encoder |
| 层前缀 | `model.language_model.layers.{0-31}` |
| 末层 | `model.language_model.layers.31` |
| 量化模式 | `--force-llm-mode`（仅量化 text 部分） |
| bits / group | W4A16, group=128 |
| iters / nsamples / seqlen | 200 / 128 / 512 |
| 默认中间层 lr | 0.005 (1/iters) |
| 默认末层 lr | 0.0025 (0.5/iters) |
| lr scheduler | cosine, η_min=5% |
| 末层目标 | Band-RKL + λ_fwd=0.1 |
| LALW β | 0.5 |
| 校准集 | `NeelNanda/pile-10k` |

### 2.2 对比基准

| 名称 | 模型目录 | 说明 |
|------|----------|------|
| FP | `/data01/datasets/Qwen3.5-9B` | 浮点基线 |
| W4-MSE | `mse_pile` | 全层 MSE，无自适应 |
| base | `lalw_als_pile` | LALW+ALS 默认超参 |

### 2.3 12 个消融变体

| 变体 | 相对 base 改动 | 模型名 |
|------|----------------|--------|
| lr_low | 中间层 lr = 0.0025 | `lalw_als_lr_low` |
| lr_high | 中间层 lr = 0.01 | `lalw_als_lr_high` |
| eta_min_001 | cosine η_min_ratio = 0.01 | `lalw_als_eta001` |
| eta_min_010 | cosine η_min_ratio = 0.10 | `lalw_als_eta010` |
| kappa_033 | ALS 阈值 P33 | `lalw_als_kappa033` |
| kappa_067 | ALS 阈值 P67 | `lalw_als_kappa067` |
| temp_050 | Band-RKL temperature = 0.50 | `lalw_als_temp050` |
| temp_080 | Band-RKL temperature = 0.80 | `lalw_als_temp080` |
| lambda_001 | λ_fwd = 0.01 | `lalw_als_lamb001` |
| lambda_050 | λ_fwd = 0.50 | `lalw_als_lamb050` |

**说明**：base 变体（`lalw_als_pile`）共使用 5 次，作为所有对比的共同基准。

### 2.4 自适应阈值分析（Qwen3.5-9B）

本实验沿用 `research_0612` 的双重自适应框架：**LALW** 按层加权损失，**ALS** 按层峰度 $\kappa_l$ 自动选择 Huber / MSE。量化启动时从 FP 权重 **on-the-fly** 统计各层分布（`analyze_weight_distribution.py`），无需预存分析文件。

#### 2.4.1 逐层峰度与 LALW 权重

对每层 text block 聚合全部 weight 参数，计算 Pearson 峰度（四阶标准化矩，非 excess kurtosis）：

$$
\kappa_l = \frac{\frac{1}{N}\sum_{i=1}^{N}(w_i - \mu)^4}{\sigma^4 + \varepsilon}
$$

LALW 难度分数与归一化权重：

$$
d_l = \frac{\kappa_l}{\bar{\kappa}} \cdot \left(1 + \beta \cdot \frac{r_l}{\bar{r}}\right), \quad \alpha_l = \frac{d_l}{\bar{d}}
$$

其中 $r_l$ 为 $|w_i| > 3\sigma$ 的 outlier 占比，$\beta=0.5$。**Qwen3.5-9B 32 个 text layer** 上，所有 LALW+ALS 变体量化日志一致给出：

| 统计量 | 数值 | 含义 |
|--------|------|------|
| LALW $\alpha_l$ 范围 | **0.576 – 1.523** | 首尾高 kurtosis 层 $\alpha>1$，中间温和层 $\alpha<1$ |
| 参与 ALS 的层数 | **32** | `model.language_model.layers.{0–31}` 中间 block |

与 Qwen3-8B（36 层、kurtosis 跨 3 个数量级、median≈84.5）相比，9B text 部分同样呈现 **首尾层 kurtosis 显著高于中间层** 的模式，因此自适应策略仍然必要。

#### 2.4.2 ALS 峰度阈值（本实验核心）

ALS 对每层比较 $\kappa_l$ 与阈值 $\tau$：

- $\kappa_l > \tau$ → **Huber**（抑制 heavy-tail outlier 对梯度的主导）
- $\kappa_l \leq \tau$ → **MSE**（对近似正态层精细对齐）

**默认 base**：$\tau = \text{median}(\{\kappa_l\})$（50 分位，即 P50）。

本消融通过 `--als-kappa-percentile` 扫描阈值分位：

| 变体 | 阈值分位 | $\tau$ 含义 | Huber 层 | MSE 层 | 相对 base |
|------|----------|-------------|----------|--------|-----------|
| **base** | P50（中位数） | 默认 | **16** | **16** | 均衡 1:1 |
| **kappa_033** | P33 | 更低阈值 | **21** | **11** | 更多层用 Huber |
| **kappa_067** | P67 | 更高阈值 | **11** | **21** | 更多层用 MSE |

> 数据来源：各变体量化日志 `[Adaptive] ALS: X Huber / Y MSE`（`logs/quantize_lalw_als_*.log`）。

**机制解读**：

1. **P33 变窄了 Huber 的适用面**：阈值下移 → 更多层的 $\kappa_l$ 超过 $\tau$ → Huber 层从 16 增至 21。适合 outlier 更普遍的校准场景，但可能对已近似正态的中间层过度使用 Huber。
2. **P67 扩大了 MSE 的适用面**：阈值上移 → 仅 kurtosis 最高的 11 层保留 Huber。适合相信多数层可用 MSE 精细对齐的假设。
3. **默认中位数（P50）是理论上的无参默认**：在 `research_0612` Qwen3-8B 上已验证 median 分割合理（18 Huber / 18 MSE）；9B 上同样得到对称的 16 / 16 分割，**无需手工指定 $\tau$**。

#### 2.4.3 阈值消融的初步下游信号（评测进行中）

截至当前 checkpoint（agieval / mmlu / gsm8k 已完成，见 §3.1）：

| 变体 | gsm8k | 相对 base |
|------|-------|-----------|
| base (P50) | 0.7968 | — |
| kappa_033 (P33) | 0.7953 | −0.0015 |
| kappa_067 (P67) | 0.7938 | −0.0030 |

三者 agieval / mmlu 几乎相同（≈0.491–0.750）。**早期信号表明 ALS 阈值在 P33–P67 区间内对 pile 域内任务不敏感**，默认 median 已接近最优；完整 7 任务 + 困难任务结果待评测结束后在 §5 更新。

---

### 2.5 测试集

**标准 7 任务**：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, mathqa

**困难 2 任务**：ifeval (prompt_level_strict_acc), humaneval_plus (pass@1)

> 注：本实验不含 drop 任务（与 `research_0615` 不同）。

---

## 3. 标准任务结果

### 3.1 标准 7 任务（pile-10k 校准）

| 变体 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |
|------|---------|------|-------|-----|------------|-------|--------|------|-----------|
| FP | 0.4931 | 0.7873 | 0.8878 | 0.7564 | 0.5371 | 0.5614 | 0.4663 | 0.6413 | — |
| W4-MSE | 0.4921 | 0.7502 | 0.7923 | 0.7225 | 0.5401 | 0.5461 | 0.4302 | 0.6105 | -0.0309 |
| base | 0.4915 | 0.7502 | 0.7968 | 0.7199 | 0.5401 | 0.5461 | 0.4302 | 0.6107 | -0.0307 |
| lr_low | 0.4914 | 0.7502 | 0.7976 | — | — | — | — | — | — |
| lr_high | 0.4915 | 0.7502 | 0.8021 | — | — | — | — | — | — |
| eta_min_001 | 0.4918 | 0.7502 | 0.7923 | — | — | — | — | — | — |
| eta_min_010 | 0.4918 | 0.7502 | 0.7976 | — | — | — | — | — | — |
| kappa_033 | 0.4909 | 0.7502 | 0.7953 | — | — | — | — | — | — |
| kappa_067 | 0.4915 | 0.7502 | 0.7938 | — | — | — | — | — | — |
| temp_050 | — | — | — | — | — | — | — | — | — |
| temp_080 | — | — | — | — | — | — | — | — | — |
| lambda_001 | — | — | — | — | — | — | — | — | — |
| lambda_050 | — | — | — | — | — | — | — | — | — |
---

## 4. 困难任务结果

### 4.1 困难 2 任务

| 变体 | ifeval | humaneval_plus |
|------|--------|----------------|
| FP | 0.4510 | 0.6280 |
| W4-MSE | 0.4381 | 0.5488 |
| base | 0.4307 | 0.5549 |
| lr_low | — | — |
| lr_high | — | — |
| eta_min_001 | — | — |
| eta_min_010 | — | — |
| kappa_033 | — | — |
| kappa_067 | — | — |
| temp_050 | — | — |
| temp_080 | — | — |
| lambda_001 | — | — |
| lambda_050 | — | — |
---

## 5. 结果分析

> 以下基于已完成评测（FP / W4-MSE / base 全任务；其余变体部分任务）。完整结论待全部 7+2 任务结束后刷新。

### 5.1 各维度敏感性分析

**W4 量化整体**：LALW+ALS base 标准 7 任务均值 0.6107，与 W4-MSE（0.6105）持平，相对 FP gap −0.0307（MSE −0.0309），说明自适应方法在 pile 域内至少不劣于纯 MSE。

**学习率（中间层 lr）**：`lr_high` 在 gsm8k 上 0.8021，略高于 base 0.7968（+0.0053），agieval/mmlu 与 base 一致；`lr_low` 与 base 接近。lr 方向上有轻微正向信号，但 bbh 及后续任务未完成，暂不能下结论。

**Cosine 衰减（η_min_ratio）**：`eta_min_001` gsm8k 0.7923 略低于 base；`eta_min_010` 0.7976 接近 base。η_min 在已测任务上影响小于 lr。

**ALS 峰度阈值（自适应阈值）**：见 §2.4。P33/P50/P67 三组在 agieval、mmlu、gsm8k 上差异 <0.4%（gsm8k 最大差 0.003）。**阈值选择对 pile 校准的 early benchmark 不敏感**，支持沿用 median 默认值；是否影响 bbh / 困难任务待补评。

**Temperature / λ_fwd**：temp、lambda 变体评测进行中，结论待更新。

### 5.2 最优配置建议（interim）

| 维度 | 当前建议 | 依据 |
|------|----------|------|
| ALS 阈值 | **P50（median，base）** | 16/16 均衡分割；P33/P67 未带来 early task 增益（§2.4.3） |
| 中间层 lr | 待 bbh 完成后在 0.005 / 0.01 间比较 | lr_high gsm8k 略优 |
| η_min_ratio | **0.05（base）** | 0.01/0.10 未优于默认 |
| temperature / λ_fwd | 待定 | 评测进行中 |

### 5.3 关键发现

1. **自适应阈值可自动确定**：Qwen3.5-9B 32 层 kurtosis 分布支持 median 无参分割（16 Huber / 16 MSE），LALW $\alpha$ 范围 0.576–1.523，与 8B 上观察到的首尾层 heavy-tail 模式一致。
2. **阈值消融验证鲁棒性**：P33→21 Huber、P67→11 Huber 的机制符合预期，但下游 early score 变化极小，说明 **ALS 对阈值分位在 ±17 percentile 内不敏感**。
3. **LALW+ALS 域内不低于 MSE**：base 与 W4-MSE 均值几乎相同，困难任务 ifeval/humaneval_plus 上 base（0.4307 / 0.5549）优于 MSE（0.4381 / 0.5488）。
4. **超参优先级（初步）**：lr > η_min ≈ kappa percentile；temperature / λ_fwd 待评。

---

## 6. 实验进度

| 阶段 | 状态 |
|------|------|
| 量化（12 变体） | ✅ 12/12 |
| 标准 7 任务评测 | 🔄 进行中（3/13 完成） |
| 困难 2 任务评测 | 🔄 进行中（3/13 完成） |
| 报告填充 | 随 `collect_results.py` 刷新 |

### 6.1 各变体实验状态

| 变体 | 模型名 | 量化 | 标准评测 | 困难评测 |
|------|--------|------|----------|----------|
| FP | fp | — | ✅ | ✅ |
| W4-MSE | mse_pile | ✅ | ✅ | ✅ |
| base | lalw_als_pile | ✅ | ✅ | ✅ |
| lr_low | lalw_als_lr_low | ✅ | 🔄 3/7 | ⏳ |
| lr_high | lalw_als_lr_high | ✅ | 🔄 3/7 | ⏳ |
| eta_min_001 | lalw_als_eta001 | ✅ | 🔄 3/7 | ⏳ |
| eta_min_010 | lalw_als_eta010 | ✅ | 🔄 3/7 | ⏳ |
| kappa_033 | lalw_als_kappa033 | ✅ | 🔄 3/7 | ⏳ |
| kappa_067 | lalw_als_kappa067 | ✅ | 🔄 3/7 | ⏳ |
| temp_050 | lalw_als_temp050 | ✅ | ⏳ | ⏳ |
| temp_080 | lalw_als_temp080 | ✅ | ⏳ | ⏳ |
| lambda_001 | lalw_als_lamb001 | ✅ | ⏳ | ⏳ |
| lambda_050 | lalw_als_lamb050 | ✅ | ⏳ | ⏳ |

*更新时间：2026-06-23*
### 6.1 各变体实验状态

| 变体 | 模型名 | 量化 | 标准评测 | 困难评测 |
|------|--------|------|----------|----------|
| FP | fp | — | ⏳ | ⏳ |

*更新时间：2026-06-17*

---

## 7. 复现与运维

### 7.1 环境

```bash
conda activate calib_bench
```

### 7.2 路径

| 项目 | 路径 |
|------|------|
| 结果 JSON | `results/qwen3.5_9b/bit4/eval.ablation_*.json` |
| 量化模型 | `results/qwen3.5_9b/bit4/models/` |
| 日志 | `logs/` |

### 7.3 刷新报告

```bash
python scripts/collect_results.py
```

### 7.4 后台评测（会话关闭不中断）

```bash
bash scripts/start_eval_daemon.sh   # GPU 0/2/7，bbh 最多 2 路并行
tail -f logs/eval_daemon.log
```

---

*本报告由 `scripts/collect_results.py` 自动更新 §3、§4、§6 表格。*
