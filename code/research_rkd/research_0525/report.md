# Overlap 温度调整与 DTRW Loss 实验报告

**状态**：Qwen3-8B、Qwen3.5-9B W4 全流程已完成（量化、probe、τ 扫描、六任务 lm-eval）。

---

## 目录

1. [核心结论](#核心结论)
2. [实验设置](#实验设置)
3. [理论：从 Overlap 到 DTRW](#理论从-overlap-到-dtrw)
4. [实验结果](#实验结果)
5. [图表说明](#图表说明)
6. [分析与建议](#分析与建议)
7. [产物路径](#产物路径)

---

## 核心结论

**主判据**：六任务 lm-eval 均值及相对 MSE 的胜负。  
**辅助**：probe overlap（统一用评估温度 τ=0.5、top-K=64）与 τ 扫描曲线。

| 结论 | Qwen3-8B | Qwen3.5-9B |
| --- | --- | --- |
| 下游最佳 | **MSE** 0.6749 | **MSE** 0.6406 |
| **Overlap** vs MSE | 0.6554（-0.0195，0/6 胜） | 0.6397（-0.0009，1/6 胜） |
| **tau=0.65** vs Overlap | +0.0003，仍远低于 MSE | -0.0011，无效 |
| **DTRW** vs Overlap | **+0.0074**，仍 -0.0122 vs MSE | **+0.0008**，-0.0001 vs MSE（2/6 胜） |
| Probe：Overlap vs MSE | +0.0501 | +0.0012（几乎相同） |

**五条结论**：

1. **MSE 在下游上始终最好**；所有 overlap 变体均未超过 MSE 六任务均值。
2. **Probe 高不等于下游好**：8B 上 Overlap probe 最高但下游最差；DTRW probe 低于 MSE，却是 overlap 族里下游最好。
3. **只把训练温度提到 0.65（tau=0.65 方法）** 不能改善下游，两模型均相对 Overlap 几乎无变化。
4. **DTRW（双 τ + rank-weighted）** 是改 loss 结构的有效方向：8B 明显优于 Overlap；9B 与 MSE 基本持平。
5. **9B 与 8B 不同**：9B 上四种方法 probe 均在 ~0.895，柱状图/τ 曲线难区分，**以下游表为准**。

---

## 实验设置

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-8B、Qwen3.5-9B |
| 量化 | W4，group_size=128，iters=200，pile-10k 校准 |
| 下游任务 | AGIEval、MMLU、GSM8K、BBH、TruthfulQA MC2、ARC Challenge |
| Probe 评估 | 固定 τ_eval=0.5，K=64（所有方法同一把尺子） |
| τ 扫描 | 0.25～1.0，对已训 checkpoint **只改测量 τ**，不重新训练 |

### 训练目标对照

| 名称 | 说明 | 训练用温度 | RWO |
| --- | --- | --- | --- |
| **MSE** | hidden L2 基线 | — | 否 |
| **Overlap** | 原始 overlap + head-focus + abnormal-peak | 主项 τ=0.5，辅助 0.35 | 否 |
| **tau=0.65** | 同上，全部统一到 τ=0.65 | 0.65 | 否 |
| **DTRW** | 双 τ + rank-weighted + 弱化辅助项 | 0.35 与 0.75 各算一次 | 是 |

代码目录可能为 `weighted_overlap_head_focus_abnormal_peak` 等；下文统一称 **Overlap**。

---

## 理论：从 Overlap 到 DTRW

本节只讲**训练 loss**；与后文 probe、τ 扫描（测量用温度）分开。

### 0. 为什么不只用 MSE？

MSE 压的是 hidden 的 L2，不直接约束「下一个 token 的概率分布」。  
Overlap 路线在 LM head 之后，让量化分布 **q** 贴近 FP 分布 **p**。

### 1. 温度与 softmax

对 logits `z`（FP）和 `z'`（量化），温度 τ 只通过 softmax 除法进入：

$$
p_i(\tau)=\frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}, \qquad
q_i(\tau)=\frac{\exp(z'_i/\tau)}{\sum_j \exp(z'_j/\tau)}
$$

- τ **小**（如 0.35）：分布更尖，更看重 top token。
- τ **大**（如 0.75、1.0）：分布更平，tail（非 top-K 质量）更重要。

**没有「分段」**：改 τ 就是改 `softmax(z/τ)` 里的除数。

### 2. 重叠面积 O(τ)

取 top-K（实验 K=64），按 **FP 排序** π₁…π_K 对齐两边概率。

**头部重叠**（等权版）：

$$
\mathrm{head}(\tau)=\sum_{i=1}^{K}\min\bigl(p_{\pi_i}(\tau),\, q_{\pi_i}(\tau)\bigr)
$$

**尾部桶**（top-K 之外的质量各成一个桶）：

$$
p_{\mathrm{rest}}=1-\sum_{i=1}^{K} p_{\pi_i}(\tau), \qquad
\mathrm{tail}(\tau)=\min\bigl(p_{\mathrm{rest}}(\tau),\, q_{\mathrm{rest}}(\tau)\bigr)
$$

**总 overlap**（越大越好，最大为 1）：

$$
O(\tau)=\mathrm{head}(\tau)+\mathrm{tail}(\tau)
$$

**主损失项**：

$$
L_{\mathrm{overlap}}(\tau)=1-O(\tau)
$$

### 3. 原始 Overlap 基线

在 `L_overlap` 外再加两项：

- **Head-focus**：权重 γ=0.2，温度 τ_h=0.35，在更宽 top 集合上强调头部形状。
- **Abnormal-peak**：权重 η=0.2，τ_p=0.35，惩罚量化侧多出来的尖峰。

主 overlap 用 **τ=0.5**，辅助项用 **0.35**（训练里会出现两个温度数字，但**主项只有一个 τ**）。

$$
L_{\mathrm{Overlap}} = w_l \cdot \Bigl[ L_{\mathrm{overlap}}(0.5) + 0.2\,L_{\mathrm{head}}(0.35) + 0.2\,A_{\mathrm{peak}}(0.35) \Bigr]
$$

`w_l`：先用 MSE 训一版，按每层 overlap 缺口映射到 [0.5, 2.0]。

### 4. 为何要改（三个现象）

1. **Probe 高、下游低**（8B 最明显）。
2. **温度不一致**：主项 0.5、辅助 0.35，解码行为更像 τ 接近 1。
3. **等权 min**：top-K 里每个 rank 对 loss 贡献相同，低概率 rank 噪声大。

对应三个对照：**tau=0.65**、**RWO**、**双 τ**（合成 DTRW）。

### 5. 消融 A：tau=0.65（只统一训练温度）

$$
L_{\tau0.65} = w_l \cdot \Bigl[ L_{\mathrm{overlap}}(0.65) + 0.1\,L_{\mathrm{head}}(0.65) + 0.1\,A_{\mathrm{peak}}(0.65) \Bigr]
$$

**回答**：「是否训练温度高一点就能救下游？」  
**结果**：不能（8B/9B 下游相对 Overlap 几乎不变）。

### 6. 消融 B：Rank-weighted Overlap（RWO）

用 FP 在 top-K 内的质量做权重：

$$
w_i(\tau)=\frac{p_{\pi_i}(\tau)}{\sum_{j=1}^{K} p_{\pi_j}(\tau)}
$$

$$
\mathrm{head}^{\mathrm{RWO}}(\tau)=\sum_{i=1}^{K} w_i(\tau)\cdot \min\bigl(p_{\pi_i}(\tau),\, q_{\pi_i}(\tau)\bigr)
$$

$$
O^{\mathrm{RWO}}(\tau)=\mathrm{head}^{\mathrm{RWO}}(\tau)+\mathrm{tail}(\tau)
$$

FP 越看重的 token，对不齐时罚得越重。

### 7. 为何两个训练温度？（DTRW 核心）

**不是**把 τ 轴切成两段，**不是**两个模型。

对**同一对** (z, z')，用**同一套** `O^RWO` 公式算**两遍**，只改 softmax 里的 τ：

$$
L_{\mathrm{sharp}} = 1 - O^{\mathrm{RWO}}(\tau_s), \quad \tau_s=0.35
$$

$$
L_{\mathrm{smooth}} = 1 - O^{\mathrm{RWO}}(\tau_l), \quad \tau_l=0.75
$$

$$
L_{\mathrm{main}} = \beta\, L_{\mathrm{sharp}} + (1-\beta)\, L_{\mathrm{smooth}}, \quad \beta=0.55
$$

| 只用一个 τ | 双 τ（DTRW） |
| --- | --- |
| τ 太小 → 只盯尖峰，tail 差 | τ_s=0.35 专管「尖、头部」 |
| τ 太大 → top 差异被抹平 | τ_l=0.75 专管「更平、tail」 |
| 很难选一个折中 | 两路同时进 loss，加权合并 |

仍是 `softmax(z/τ)` 算两遍，再加权；没有新公式族。

### 8. DTRW 完整目标

**DTRW** = Dual-τ + Rank-weighted。

**主项**（双 τ + RWO）：

$$
L_{\mathrm{main}} = \beta\bigl(1-O^{\mathrm{RWO}}_{0.35}\bigr) + (1-\beta)\bigl(1-O^{\mathrm{RWO}}_{0.75}\bigr), \quad \beta=0.55
$$

**完整 DTRW**：

$$
L_{\mathrm{DTRW}} = w_l \cdot \bigl[ L_{\mathrm{main}} + 0.08\,L_{\mathrm{head}}(0.35) + 0.12\,A_{\mathrm{peak}}(0.35) \bigr]
$$

| 项目 | Overlap | DTRW |
| --- | --- | --- |
| 主 overlap 温度 | 单 τ=0.5 | τ_s=0.35 与 τ_l=0.75 各算一次 |
| rank 权重 | 等权 min | RWO |
| head / peak | 0.2 / 0.2 | 0.08 / 0.12 |

**训练 vs 评估（务必分清）**：

| 用途 | 温度 | 说明 |
| --- | --- | --- |
| DTRW **训练** | 0.35、0.75 | 写进 loss |
| Probe / 柱图 | **τ_eval=0.5** | 所有方法统一尺子 |
| τ **扫描图** | 横轴 0.25～1.0 | 只改测量 τ，不重训 |

### 推导链（一览）

```text
MSE(hidden)
  → softmax(z/τ) 得 p, q
  → O(τ), L = 1 − O
  → + head + peak          ⇒ Overlap（训练 τ=0.5）
  → 全改为 τ=0.65          ⇒ tau=0.65（消融，下游几乎不变）
  → RWO + 双 τ 主项        ⇒ DTRW
```

---

## 实验结果

### 下游六任务均值（主判据）

| 方法 | Qwen3-8B | Δ vs MSE | 胜/负 vs MSE | Qwen3.5-9B | Δ vs MSE | 胜/负 vs MSE |
| --- | --- | --- | --- | --- | --- | --- |
| FP | 0.6798 | +0.0049 | — | 0.6696 | +0.0290 | — |
| **MSE** | **0.6749** | — | — | **0.6406** | — | — |
| Overlap | 0.6554 | -0.0195 | 0/6 | 0.6397 | -0.0009 | 1/2 |
| tau=0.65 | 0.6557 | -0.0192 | 1/5 | 0.6386 | -0.0020 | 1/2 |
| DTRW | 0.6627 | -0.0122 | 0/6 | 0.6405 | -0.0001 | 2/1 |

### Probe overlap（评估 τ=0.5）

| 方法 | Qwen3-8B | Δ vs MSE | Qwen3.5-9B | Δ vs MSE |
| --- | --- | --- | --- | --- |
| MSE | 0.8768 | — | 0.8955 | — |
| Overlap | 0.9269 | +0.0501 | 0.8967 | +0.0012 |
| tau=0.65 | 0.9228 | +0.0460 | 0.8961 | +0.0006 |
| DTRW | 0.8570 | -0.0198 | 0.8953 | -0.0002 |

### τ 扫描辅助量（测量 τ=1.0 时，相对 MSE 的 overlap 增量）

| 方法 | 8B | 9B |
| --- | --- | --- |
| Overlap | +0.0092 | +0.0058 |
| tau=0.65 | +0.0163 | +0.0039 |
| DTRW | -0.0315 | +0.0053 |

### Qwen3-8B 分项

| 数据集 | FP | MSE | Overlap | tau=0.65 | DTRW |
| --- | --- | --- | --- | --- | --- |
| AGIEval | 0.5682 | 0.5573 | 0.5519 | 0.5456 | 0.5491 |
| MMLU | 0.7295 | 0.7213 | 0.7092 | 0.7084 | 0.7139 |
| GSM8K | 0.8764 | 0.8749 | 0.8711 | 0.8757 | 0.8658 |
| BBH | 0.7968 | 0.7805 | 0.7251 | 0.7378 | **0.7690** |
| TruthfulQA MC2 | 0.5441 | 0.5419 | 0.5391 | 0.5319 | 0.5316 |
| ARC Challenge | 0.5640 | 0.5734 | 0.5358 | 0.5350 | 0.5469 |

DTRW 相对 Overlap 主要增益：BBH +0.0439，MMLU +0.0047，ARC +0.0111。

### Qwen3.5-9B 分项

| 数据集 | FP | MSE | Overlap | tau=0.65 | DTRW |
| --- | --- | --- | --- | --- | --- |
| AGIEval | 0.4919 | 0.4925 | 0.4931 | 0.4929 | 0.4929 |
| MMLU | 0.7872 | 0.7510 | 0.7510 | 0.7510 | 0.7510 |
| GSM8K | 0.8666 | 0.7779 | 0.7733 | 0.7703 | 0.7756 |
| BBH | 0.7773 | 0.7411 | 0.7395 | 0.7364 | 0.7423 |
| TruthfulQA MC2 | 0.5367 | 0.5402 | 0.5402 | 0.5402 | 0.5402 |
| ARC Challenge | 0.5580 | 0.5410 | 0.5410 | 0.5410 | 0.5410 |

---

## 图表说明

### 三种「温度」别混

| 名称 | 在哪出现 | 含义 | 会重训吗 |
| --- | --- | --- | --- |
| **训练温度** | 各方法 loss | Overlap 主项 0.5；tau=0.65 全 0.65；DTRW 用 0.35+0.75 | 是 |
| **探针评估 τ_eval** | 柱图、probe 表 | 固定 **0.5**，横向可比 | 否 |
| **扫描横轴 τ_scan** | 敏感性图、下表各列 | 模型固定，只改算 O(τ) 时的 τ | 否 |

**为何有 tau=0.65 方法，还要看 0.25～1.0 各列？**

- **tau=0.65（行名）** = 一种**训练目标**。
- **表列 0.65** = 用 τ_scan=0.65 **测量**已训好的模型。
- 两者无关；每一列都是对**所有行**各测一次，用来判断是否在某一测量温度「过拟合」了 metric。

### 表 1：看哪张图

| 优先级 | 文件 | 内容 |
| --- | --- | --- |
| P0 | 上文结果表 | 下游主结论 |
| P1 | `objective_overlap_summary.png` | 四根柱 = 四方法 probe（τ_eval=0.5） |
| P1 | `tau_sensitivity.png` | 四条线，横轴 = τ_scan |
| P2 | `average_overlap.png` | 四宫格：蓝=FP、橙=方法、绿=重叠面积 |

### 表 2：τ 扫描（列=测量温度，行=训练方法）

**加粗 0.5 列** = 与 probe 柱图一致。

**Qwen3-8B**

| 训练方法 \ τ_scan → | 0.25 | 0.35 | **0.5** | 0.65 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| MSE | 0.9162 | 0.9015 | **0.8768** | 0.8665 | 0.8671 | 0.8810 |
| Overlap | 0.9498 | 0.9410 | **0.9269** | 0.9119 | 0.9001 | 0.8902 |
| tau=0.65（训练） | 0.9598 | 0.9476 | **0.9228** | 0.9060 | 0.8987 | 0.8973 |
| DTRW | 0.9175 | 0.8862 | **0.8570** | 0.8484 | 0.8482 | 0.8495 |

**Qwen3.5-9B**

| 训练方法 \ τ_scan → | 0.25 | 0.35 | **0.5** | 0.65 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| MSE | 0.8898 | 0.8957 | **0.8954** | 0.8826 | 0.8720 | 0.8644 |
| Overlap | 0.8898 | 0.8957 | **0.8956** | 0.8752 | 0.8669 | 0.8701 |
| tau=0.65（训练） | 0.8862 | 0.8961 | **0.8956** | 0.8821 | 0.8668 | 0.8683 |
| DTRW | 0.8844 | 0.8955 | **0.8952** | 0.8857 | 0.8739 | 0.8697 |

### 附图

**Qwen3-8B**

![8B tau sensitivity](results/qwen3_8b/bit4/tau_sensitivity.png)

![8B average overlap](figures/qwen3_8b/bit4/average_overlap.png)

![8B objective summary](figures/qwen3_8b/bit4/objective_overlap_summary.png)

**Qwen3.5-9B**

![9B tau sensitivity](results/qwen35_9b/bit4/tau_sensitivity.png)

![9B average overlap](figures/qwen35_9b/bit4/average_overlap.png)

![9B objective summary](figures/qwen35_9b/bit4/objective_overlap_summary.png)

**8B 读图要点**：Overlap 在 0.5 列 probe 最高但下游最差；往 1.0 列看 Overlap 相对 MSE 优势缩小。  
**9B 读图要点**：0.5 列四行几乎重合，以下游表为准。

---

## 分析与建议

### Qwen3-8B

- Overlap 相对 MSE 缺口约 -0.019；DTRW 收回约 38%（至 -0.012），主要来自 BBH。
- 勿用 probe overlap 或单一训练 τ 代替下游结论。

### Qwen3.5-9B

- Overlap 与 MSE 下游几乎持平；DTRW 与 MSE 差 -0.0001。
- probe/τ 图区分力弱，**以下游为准**。

### 对照组与推导步骤

| 方法 | 推导步骤 | 验证问题 |
| --- | --- | --- |
| MSE | 基线 | 下游参考 |
| Overlap | 第 3 步 | 原始 overlap 基线 |
| tau=0.65 | 第 5 步 | 只调训练温度是否够 |
| DTRW | 第 6～8 步 | RWO + 双 τ 是否够 |

---

## 产物路径

| 内容 | 路径 |
| --- | --- |
| 8B eval | `results/qwen3_8b/bit4/eval.json` |
| 9B eval | `results/qwen35_9b/bit4/eval.json` |
| 进度 | `PROGRESS.json` |
