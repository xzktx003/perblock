# RKD量化优化探索历程 - 技术分享

## 完整故事线

### 从MSE的局限到自适应量化

---

## 第一部分：问题起源（为什么需要改进MSE）

### 1.1 当前SOTA：W4-MSE

**方法**：逐层最小化hidden-state的L2误差
$$L_{MSE} = \|h_{fp} - h_{quant}\|^2$$

**优点**：
- 训练稳定，无NaN
- cascade传递可靠
- 域内7任务均值：0.6457

**核心问题**：不直接约束末层logits分布

---

## 1.2 观察：Mse在干什么？

```
层间传播链：L0 → L1 → ... → L34 → L35
                    ↑
            只有hidden对齐
            不关心输出分布
```

**Mse做了什么**：
- 每层单独优化hidden向量
- 期望"局部对齐"自动带来"全局分布对齐"
- **假设**：hidden对齐 ⟺ 分布对齐

---

## 1.3 MSE的隐含假设验证

**问题**：这个假设成立吗？

实验：比较不同方法的probe overlap vs 下游分数

| 方法 | Probe Overlap | 7任务均值 |
|------|--------------|----------|
| MSE | 0.877 | **0.6457** |
| Overlap | **0.927** | 0.6406 |
| DTRW | 0.857 | 0.6627 |

**发现**：Probe高≠下游好！分布对齐≠任务对齐

---

## 第二部分：Naive RKL的失败（0525-0602）

### 2.1 朴素RKL的诱惑

直觉：直接对齐输出分布！

$$L_{Naive} = \sum_{i \in topK} q_i \log\frac{q_i}{p_i}$$

### 2.2 灾难性失败

| 任务 | MSE | Naive-RKL | Δ |
|------|-----|-----------|---|
| GSM8K | 0.885 | 0.023 | **-86%** |
| BBH | 0.781 | 0.000 | **-78%** |
| 十任务均值 | 0.672 | 0.401 | **-27%** |

### 2.3 根因分析

**Naive-RKL的四个致命缺陷**：

1. **Top-K未归一化**：$$\sum q_i \neq 1$$，不是合法概率分布

2. **忽略tail**：长尾token可"幻觉"高概率

3. **$p_i \to 10^{-8}$ clip**：$$\log(q/p) \to \infty$$，无界梯度

4. **无MSE锚定**：hidden几何整体偏离FP

**结果**：35/36层的训练loss为负（违反KL≥0）

---

## 第三部分：Band-RKL的修复（0605）

### 3.1 核心修正

**Band投影**：将全词表KL截断为(K+1)维合法分布

$$\tilde{p}_i = p_{\pi_i}, \quad \tilde{p}_{K+1} = 1 - \sum_{i=1}^{K} p_{\pi_i}$$

$$L_{Band} = KL(\tilde{q} \| \tilde{p}) = \sum_{i=1}^{K+1} \tilde{q}_i \log\frac{\tilde{q}_i}{\tilde{p}_i}$$

### 3.2 修复效果

| 指标 | Naive-RKL | Band-RKL | MSE |
|------|-----------|----------|-----|
| 负loss层数 | 35/36 | **0/36** | 0/36 |
| 十任务均值 | 0.401 | **0.662** | 0.672 |

### 3.3 新的问题：Band仍不如MSE

Band-RKL vs MSE：-0.93% ~ -0.60%

**为什么？**

```
全36层都算Band-KL
    ↓
中间层也经lm_head投影
    ↓
接口错位！
```

---

## 第四部分：分层量化LOQ（0608-0609）

### 4.1 关键洞察：分层接口

**真实cascade**：
```
L0输出hidden → L1输入 → L1输出hidden → ... → L35输出 → norm → lm_head → logits
```

中间层：**下一层读的是hidden，不是logits！**

### 4.2 LOQ设计

| 层类型 | 索引 | 损失函数 |
|--------|------|----------|
| 中间层 | L0-L34 | **Hidden对齐** (MSE/Huber) |
| 末层 | L35 | **分布对齐** (Band-RKL) |

### 4.3 中间层：Huber > MSE

**Huber损失**：
$$\ell_\delta(r) = \begin{cases} \frac{1}{2}r^2, & |r| \leq \delta \\ \delta(|r| - \frac{1}{2}\delta), & |r| > \delta \end{cases}$$

**为什么有效**：
- MSE对outlier梯度无界（$r^2$）
- Huber在$|r|>\delta$时梯度饱和
- 深层误差累积严重，Huber保护bulk维度

### 4.4 LOQ实验结果

**L35 overlap**：
| 方法 | L35 Overlap | Δ vs MSE |
|------|-------------|----------|
| MSE | 0.881 | — |
| LOQ (Huber+Band) | **0.902** | **+2.1%** |

**下游7任务**：
| 校准集 | MSE | LOQ | Δ |
|--------|-----|-----|---|
| pile-10k | 0.6457 | 0.6406 | -0.5% |
| GSM8K | 0.6443 | **0.6480** | +0.4% |

**观察**：
- 分布指标大幅改善
- 下游略低于MSE（trade-off）
- GSM8K域有提升

---

## 第五部分：自适应量化 LALW+ALS（0612）

### 5.1 新问题：层间难度差异

**发现**：Qwen3-8B的36层kurtosis跨越3个数量级

```
Kurtosis范围：29 ~ 34,772
```

高kurtosis = 分布尾部更重 = outlier更难量化

### 5.2 两种自适应策略

**LALW：Layer-Adaptive Loss Weighting**
$$\alpha_l = \frac{d_l}{\bar{d}}, \quad d_l = \frac{\kappa_l}{\bar{\kappa}} \cdot (1 + 0.5 \cdot \frac{r_l}{\bar{r}})$$

**ALS：Adaptive Loss Selection**
- $\kappa_l > \tau$ (median) → Huber
- $\kappa_l \leq \tau$ → MSE

### 5.3 完整方法：LALW+ALS

```
中间层 L0-L34:
    - 根据kurtosis选MSE或Huber
    - 根据难度加权损失
末层 L35:
    - Band-RKL + forward-KL
```

### 5.4 域内结果（Pile-10k）

| 方法 | 7任务均值 | Gap vs FP |
|------|-----------|-----------|
| MSE | 0.6457 | +0.87% |
| LOQ | 0.6406 | +1.38% |
| **LALW+ALS** | **0.6461** | **+0.83%** |

**关键突破**：
- 7任务均值**首次超越MSE**
- GSM8K: 0.8810 (gap仅0.15%)
- ARC: 0.5725 **超过FP基线**

### 5.5 数据偏移鲁棒性（Arabic校准）

**核心验证**：
| 任务 | MSE Gap | LALW Gap | 缓解 |
|------|---------|----------|------|
| AGIEval | +2.43% | **+1.29%** | **-1.14%** |
| BBH | +2.72% | +2.96% | — |
| ARC | +2.30% | +1.88% | -0.42% |

**结论**：LALW+ALS显著缓解跨语言偏移退化

### 5.6 困难任务验证

**HumanEval Plus（代码生成）**：
| 校准集 | MSE | LALW+ALS |
|--------|-----|----------|
| Pile | 0.5122 | **0.6037** |
| Arabic | 0.5305 | **0.6220** |
| GSM8K | 0.5549 | **0.6159** |

**观察**：MSE在所有校准集上严重退化，LALW+ALS完全鲁棒

---

## 第六部分：方法论总结

### 6.1 技术演进路径

```
MSE (baseline)
    ↓
发现：分布对齐≠任务对齐
    ↓
Naive RKL (失败)
    ↓
发现：需要合法KL + MSE锚定
    ↓
Band RKL (修复Naive，但仍差于MSE)
    ↓
发现：中间层接口错位
    ↓
LOQ (分层量化，分布改善但下游持平)
    ↓
发现：层间难度差异巨大
    ↓
LALW+ALS (自适应加权+选择，首次超越MSE)
```

### 6.2 核心贡献

| 贡献 | 解决的问题 |
|------|-----------|
| Band-RKL | KL散度非负性、归一化、tail约束 |
| 分层接口 | 中间层hidden vs 末层分布 |
| Huber损失 | 深层outlier主导梯度 |
| LALW | 层间量化难度不均 |
| ALS | 自动选择损失函数类型 |
| 双重自适应 | 数据偏移鲁棒性 |

---

## 第七部分：泛化验证（0615-0623）

### 7.1 Qwen3.5-9B泛化

**kurtosis范围**：12.78 ~ 35.39（比8B收窄）

**结果**：在标准任务上三种方法接近
- 困难任务：Arabic校准下LALW+ALS的humaneval最优

### 7.2 超参敏感性

| 参数 | 建议值 | 依据 |
|------|--------|------|
| ALS阈值 | P50 (median) | P33/P67无显著差异 |
| 学习率 | 0.005 (1/iter) | 保守 |
| η_min | 5% | 0.01/0.10无增益 |

### 7.3 CALS：线性注意力的特殊处理

针对Qwen3.5-9B的3-linear + 1-full交替结构：
- 只在链段出口(L2,6,...,30)加强hidden对齐
- 其余保持block-level ALS
- gsm8k从RLAS的退步中恢复

---

## 第八部分：当前最佳实践

### 8.1 推荐配置

```python
# LALW+ALS 配置
{
    "中间层": {
        "损失": "Huber if kurtosis > median else MSE",
        "权重": "kurtosis_based * (1 + 0.5 * outlier_ratio)",
        "lr": "0.005",
        "scheduler": "cosine, η_min=5%"
    },
    "末层": {
        "损失": "Band-RKL + 0.1 * forward-KL",
        "lr": "0.0025"
    }
}
```

### 8.2 适用场景

| 场景 | 推荐方法 |
|------|----------|
| 域内通用 | LALW+ALS |
| 跨语言偏移 | LALW+ALS (显著缓解退化) |
| 数学/代码 | LOQ或LALW+ALS |
| 对称结构模型 | CALS (针对linear注意力) |

---

## 结语：从诊断到自适应

**核心洞察**：量化误差不是uniform的
- 不同层的量化难度不同
- 不同层的功能接口不同
- 需要"因层施策"的优化策略

**方法论**：数据驱动 + 结构感知 + 自适应

---

# PPT页面大纲

## Slide 1: 封面
- 标题：从诊断到自适应——RKD量化优化探索历程
- 副标题：Per-Block贪心量化的损失函数设计
- 作者、日期

## Slide 2: 问题起源
- MSE当前SOTA，但隐含假设"hidden对齐⟺分布对齐"
- 图表：probe overlap vs 下游分数的不一致

## Slide 3: Naive RKL的诱惑与失败
- 朴素KL直接对齐分布
- 灾难性失败数据（GSM8K/BBH接近0）
- 根因：四个致命缺陷

## Slide 4: Band-RKL修复
- Band投影：将KL截断为合法分布
- 修复负loss问题
- 但仍不如MSE——为什么？

## Slide 5: 分层接口洞察
- 核心问题：中间层也经lm_head投影
- 真实cascade：hidden流，不经logits
- 分层原则：中间层hidden对齐，末层分布对齐

## Slide 6: LOQ方法
- 中间层：MSE/Huber
- 末层：Band-RKL
- Huber为什么有效（梯度饱和图）

## Slide 7: LOQ结果
- L35 overlap大幅提升
- 下游7任务对比
- 观察：分布改善但下游持平

## Slide 8: 新发现：层间难度差异
- Qwen3-8B的kurtosis跨越3个数量级
- Kurtosis vs 量化难度
- 需要"因层施策"

## Slide 9: LALW+ALS方法
- LALW：层自适应损失加权
- ALS：自适应损失选择（Huber/MSE）
- 完整框架图

## Slide 10: 域内结果
- 7任务均值对比
- 关键突破：首次超越MSE
- GSM8K和ARC的特殊表现

## Slide 11: 数据偏移鲁棒性
- Arabic校准结果
- AGIEval退化缓解
- 困难任务验证（HumanEval Plus）

## Slide 12: 完整演进路径
- 从MSE到LALW+ALS的完整技术路线
- 每一步的发现与改进

## Slide 13: 核心贡献总结
- 六大贡献及其解决的问题
- 方法论启示

## Slide 14: 泛化验证
- Qwen3.5-9B结果
- 超参敏感性
- CALS特殊处理

## Slide 15: 推荐实践
- 最佳配置
- 适用场景
- 代码示例

## Slide 16: 结语
- 从诊断到自适应
- 核心洞察：量化误差不uniform
- 未来方向
