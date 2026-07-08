# 自适应加权量化损失函数研究计划

> 模型：Qwen3-8B，W4A16（group=128）。GPU: 7号卡。环境：`calib_bench`。
> 基线方案：Huber(中间层) + Band-RKL(末层)，超参固定为0609默认值。

---

## 1. 研究动机

0609已验证"中间层Huber + 末层Band-RKL"的分层目标量化（LOQ）在分布对齐上优于W4-MSE。但存在以下未解决问题：

1. **各层损失权重一视同仁**：不同block的量化难度差异巨大（权重分布的outlier比例、激活值范围不同），当前所有层使用相同的loss scale。
2. **数据偏移下鲁棒性不足**：当校准集分布与测试分布不匹配时，W4-MSE在部分任务上严重退化。LOQ方案能否在这些退化场景上提供更稳定的表现？

**核心假设**：通过根据每层权重分布特征（outlier ratio、kurtosis、range）自适应调整损失函数权重或选择策略，可以在数据偏移场景下提升量化模型的鲁棒性。

---

## 2. 方法设计

### 2.1 自适应加权策略

#### 策略A：基于权重分布统计的逐层损失加权（Layer-Adaptive Loss Weighting, LALW）

对每层block l，计算权重分布统计量：
- $\kappa_l$ = 权重的kurtosis（峰度，衡量outlier程度）
- $\sigma_l$ = 权重标准差
- $r_l$ = outlier ratio（|w| > 3σ的比例）

定义自适应权重：
$$\alpha_l = \frac{\kappa_l / \bar{\kappa}}{\sum_{j} \kappa_j / \bar{\kappa}} \cdot L$$

其中 $\bar{\kappa}$ 为全网均值，L为总层数。对outlier密集层加大损失权重，使rounding优化更聚焦于量化难度高的层。

#### 策略B：基于量化误差反馈的动态权重（Error-Feedback Weighting, EFW）

在逐层量化完成后，计算每层的量化残差：
$$e_l = \|h_l^{fp} - h_l^{quant}\|_2 / \|h_l^{fp}\|_2$$

对残差较大的层，在后续全网微调阶段提高其损失权重：
$$w_l = \text{softmax}(e_l / \tau_{adapt})$$

#### 策略C：自适应损失函数选择（Adaptive Loss Selection, ALS）

根据每层权重分布自动选择损失函数：
- 高kurtosis层（outlier多）→ Huber（抑制outlier主导梯度）
- 低kurtosis层（分布均匀）→ MSE（精细对齐）
- 末层 → Band-RKL（分布对齐）

决策规则：
$$\mathcal{L}_l = \begin{cases} \text{Huber}(\delta=1.0) & \text{if } \kappa_l > \kappa_{thresh} \\ \text{MSE} & \text{if } \kappa_l \leq \kappa_{thresh} \end{cases}$$

### 2.2 后量化全网微调（Post-Quantization Global Fine-tuning, PQGF）

在逐层量化结束后，增加一个全网微调阶段：
1. 固定所有量化参数，仅微调rounding参数
2. 使用加权loss：$\mathcal{L}_{global} = \sum_l w_l \cdot \mathcal{L}_l$
3. 权重 $w_l$ 由策略A或B确定

---

## 3. 实验设计

### 3.1 对照组

| 编号 | 方法 | 说明 |
|------|------|------|
| Base-MSE | W4-MSE (iters=200) | 0609基线② |
| Base-LOQ | Huber+Band-RKL (iters=200) | 0609基线⑤ |
| LALW | LOQ + 逐层自适应加权 | 策略A |
| EFW | LOQ + 误差反馈加权 | 策略B |
| ALS | 自适应损失选择 | 策略C |

### 3.2 校准集

- pile-10k（默认，英文通用）
- GSM8K（数学领域偏移）
- Arabic（语言偏移）

### 3.3 评测集选择

**需找到W4-MSE表现差的测试集**（与FP差距大）：
- 从0609数据看：Arabic校准时W4-MSE均值0.6383（vs pile 0.6457，下降0.0074）
- 需新增2-3个W4-MSE退化明显的测试集（如 ifeval、gpqa 等推理/指令遵循任务）

最终测试矩阵：
- 0609已有：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, mathqa（7任务）
- 新增探索：ifeval, gpqa（需先跑FP和W4-MSE对比）

### 3.4 分布分析

- 绘制各方法L35输出分布曲线（与0609 §4同协议）
- 对比自适应加权前后的分布overlap变化
- 分析逐层权重分布统计量与量化误差的相关性

---

## 4. 执行步骤

### Phase 1: 理论推导与公式证明（本文件 + theory.md）
- [x] 设计自适应加权公式
- [ ] 证明LALW的收敛性质
- [ ] 分析各策略的理论优势

### Phase 2: 实现
- [ ] 实现权重分布统计分析脚本
- [ ] 实现LALW/EFW/ALS三种策略
- [ ] 集成到quantize_loq.py框架

### Phase 3: 探测退化测试集
- [ ] 跑FP基线在ifeval/gpqa上的分数
- [ ] 跑W4-MSE在同样任务上的分数
- [ ] 确认2-3个退化明显的任务

### Phase 4: 量化实验
- [ ] pile-10k校准 + 各方法量化
- [ ] GSM8K校准 + 各方法量化
- [ ] Arabic校准 + 各方法量化

### Phase 5: 评测与分析
- [ ] 所有方法在完整测试集上评测
- [ ] 绘制分布曲线
- [ ] 汇总实验报告

---

## 5. 预期结论

- LALW/ALS在数据偏移场景下比固定loss权重的LOQ更鲁棒
- 自适应策略在W4-MSE退化严重的任务上有显著改善
- 全网微调（PQGF）可进一步缩小与FP的差距
