# Exp2 理论推导：Reverse KL Loss 替代 Overlap

## 1. 动机

0525 实验表明：
- Overlap 面积 metric 在 probe 上表现好，但下游任务不如 MSE
- DTRW（双温度 + rank-weighted）部分缓解了问题，但仍未超过 MSE

Overlap 面积本质是 $\sum \min(p_i, q_i)$，这是一个对称度量，不区分「谁向谁对齐」。
本实验尝试一种非对称的 KL 散度方向：**Reverse KL**。

## 2. Forward KL vs Reverse KL

设 $p$ = teacher (FP), $q$ = student (quantized)：

**Forward KL** (mode-covering):
$$D_{\text{KL}}(p \| q) = \sum_i p_i \log \frac{p_i}{q_i}$$

- 由 $p$ 加权，强制 $q$ 在 $p$ 有质量的地方也有质量
- 倾向于让 $q$ 覆盖 $p$ 的所有模式（mode-covering）
- 当 $p_i > 0$ 但 $q_i \to 0$ 时，loss 爆炸

**Reverse KL** (mode-seeking):
$$D_{\text{KL}}(q \| p) = \sum_i q_i \log \frac{q_i}{p_i}$$

- 由 $q$（student）加权，只关注 student 自己认为重要的 token
- 倾向于让 $q$ 集中在 $p$ 的某个模式上（mode-seeking）
- 当 $q_i > 0$ 但 $p_i \to 0$ 时，loss 爆炸 → 惩罚 student 的「幻觉」

## 3. 为什么选 Reverse KL

对于量化场景：
1. **惩罚幻觉**：如果量化模型给某个 token 高概率，但 FP 模型不认为它重要，RKL 会强烈惩罚
2. **自适应关注**：梯度由 $q$ 的当前状态决定，训练过程中自动聚焦于量化模型当前的错误
3. **与 overlap 的区别**：overlap 是 min 操作，梯度只来自较小的一方；RKL 的梯度始终来自 student

## 4. Top-K 截断的 RKL

全词表 RKL 计算量大且 tail token 噪声多。只在 FP top-K 上计算：

$$L_{\text{RKL}} = \sum_{i=1}^{K} q_{\pi_i} \cdot \log \frac{q_{\pi_i}}{p_{\pi_i}}$$

其中 $\pi_1, \ldots, \pi_K$ 是 FP 概率最高的 K 个 token。

**数值稳定性**：对 $p, q$ 施加下界 clip：$\max(x, \epsilon)$，$\epsilon = 10^{-8}$。

## 5. 与 0525 方法的关系

| 方法 | Loss 形式 | 加权方式 | 方向性 |
|------|-----------|----------|--------|
| Overlap | $1 - \sum \min(p, q)$ | 等权/RWO | 对称 |
| DTRW | 双温度 overlap + rank-weighted | FP 质量加权 | 对称 |
| **RKL (本实验)** | $\sum q \log(q/p)$ | Student 自加权 | 非对称 |

## 6. 实验设计

- 校准集：pile-10k（默认，不引入偏离）
- 对照：MSE vs RKL
- 模型：Qwen3-8B, Qwen3.5-9B
- 量化：W4, group_size=128, iters=200
- 评估：10 个下游任务

## 7. 预期

**乐观预期**：RKL 的 mode-seeking 特性让量化模型更精确地保持 FP 的主要预测模式，
下游任务（尤其是需要精确推理的 BBH、GSM8K）有所改善。

**悲观预期**：RKL 的 mode-seeking 可能导致 tail 分布被忽略，
在需要多样性的任务（TruthfulQA）上退化。

**判据**：RKL 均值 > MSE 均值即为成功。
