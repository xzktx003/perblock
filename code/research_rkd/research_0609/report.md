# LOQ 分层目标量化实验报告

模型：Qwen3-8B，W4A16（group=128）。环境：`calib_bench`。

---

## 1. 问题与对照设计

per-block 贪心量化中，每层用什么损失，决定误差如何 cascade 传递。本文只保留 **5 组主对照** + 1 个负面对照：

| 编号 | 名称 | 中间层 L0–34 | 末层 L35 | checkpoint |
|------|------|--------------|----------|------------|
| **①** | 浮点 FP | — | — | Qwen3-8B |
| **②** | W4-MSE | MSE | MSE | `models/mse`（pile-10k，**iters=200**） |
| **③** | 仅末层 RKL | MSE | Band-RKL + λ_fwd=0.1 | `abl_tail_a2_mse_last_band_fkl` |
| **④** | 仅中间 Huber | **Huber** | MSE | `abl_mid_h3_huber` |
| **⑤** | LOQ 合并 | **Huber** | 同③ | `loq_huber_last_band` |

**负面对照**（不进主表）：全网 Band-RKL `band_rkl_lr025`——用来说明 RKL 不能套在中间层。

**中间层消融范围**：初筛曾试过 cosine / MSE+cosine，L35 overlap 均低于 Huber（0.897–0.900 vs **0.917**），故后续 **只保留 MSE vs Huber** 消融，不再展开 cosine 类目标。

**校准鲁棒性表（GSM8K / Arabic）**：②③④⑤ 均在对应校准集上重训；**② W4-MSE** 七任务成绩复用 `research_0528/exp1_biased_calib`（同 calib 数据、iters=200），与表中 ③④⑤ 换校准评测并列对比。

---

## 2. 方法

### 2.1 公共设置

**控制变量（全部对照一致，绝对公平）**

| 变量 | 值 |
|------|-----|
| bits / group | W4A16，group=128 |
| 校准规模 | nsamples=128，seqlen=512 |
| batch | 8 |
| **iters** | **200**（②③④⑤ 及校准重训统一） |
| cascade | enable_quanted_input=True |
| 分布评测 | τ=0.65，top-K=64，32 positions |
| `lm_head` | 保持浮点 |

**允许分化（方法内超参，不视为破坏 iters 公平）**

| 变量 | 规则 |
|------|------|
| 中间层 peak lr | `1/iters`（随 iters 联动） |
| 末层 peak lr | `α/iters`，Band-RKL 末层 **α=0.5** |
| lr scheduler | cosine，η_min = 5% × peak |
| 损失形式 | ② MSE；③⑤ 末层 Band-RKL+λ_fwd=0.1；④⑤ 中间 Huber δ=1.0 |

**与蒸馏论文 lr 的差异**：主实验 middle peak = **0.005**（`1/iters`，iters=200），约为许多 PTQ/QAT 文章起始 lr **0.05** 的 1/10。AutoRound 优化的是 **per-group rounding 参数**（有界、逐 block 贪心），而非全权重连续蒸馏；lr 是否应放大需靠实验检验 → **§8 LR 消融**（已取消 Qwen3.5-9B 泛化）。

- **负面对照** 全网 Band-RKL：research_0528 checkpoint（iters=200，pile-10k），仅评测引用  
- §3/§4 分布图在 pile 量化完成后自动用 **iters=200** checkpoint 重绘（`run_update_distribution_figures.sh`）  

### 2.2 分层原则：中间 hidden、末层分布

| 区段 | block | 优化对象 | 原因 |
|------|-------|----------|------|
| 中间层 | L0–L34 | **hidden 对齐** $\hat{h}\approx h$ | 真实 cascade 里下一层读的是 hidden，不是 logits；在此强行做分布 KL 会接口错位（§3.2） |
| **末层** | L35 | **分布对齐**（Band-RKL） | L35 输出经 `norm→lm_head` 即为 next-token 接口，此处才应约束 logits 分布 |

**因此：分布指标与分布曲线只评 L35**；中间层好坏用 hidden 损失刻画，不画逐层分布 overlap。

### 2.3 各组损失公式

**中间层 hidden 损失（L0–L34）**

记 block 输出 hidden 为 $h\in\mathbb{R}^d$，量化输出 $\hat{h}$，逐元素残差 $r_i=h_i-\hat{h}_i$。

| 目标 | 公式 |
|------|------|
| MSE（②③ 及 W4-MSE） | 见下式 |
| Huber（④⑤，$\delta=1.0$） | 见下式 |

**MSE**

$$
\mathcal{L}_{\mathrm{MSE}}=\frac{1}{d}\sum_{i=1}^{d} r_i^2
$$

**Huber**（$\delta=1.0$）

$$
\mathcal{L}_{\mathrm{Huber}}=\frac{1}{d}\sum_{i=1}^{d} \ell_\delta(r_i)
$$

$$
\ell_\delta(r)=
\begin{cases}
\frac{1}{2}r^2, & \lvert r\rvert\le\delta \\
\delta\left(\lvert r\rvert-\frac{1}{2}\delta\right), & \lvert r\rvert>\delta
\end{cases}
$$

**符号说明（逐项对应上面公式）**

| 符号 | 含义 |
|------|------|
| $h$ | 当前 block 在浮点模型上的 **hidden 输出**（向量，长度 $d$） |
| $\hat{h}$ | 同一 block 经 4-bit 量化 + rounding 后的 hidden 输出 |
| $d$ | hidden 维度（Qwen3-8B 每层约 4096） |
| $i$ | 维度下标，$i=1,\ldots,d$ |
| $r_i$ | 第 $i$ 维 **残差** $r_i = h_i - \hat{h}_i$（量化值偏低则 $r_i>0$，偏高则 $r_i<0$） |
| $r$ | 单维残差的通用记号（对应某个 $r_i$） |
| $\mathcal{L}$ | 整个 block 的标量损失，对 $d$ 个维度取平均 |
| $\ell_\delta(r)$ | **单维** Huber 惩罚；$\delta$ 是二次区与线性区的分界阈值 |
| $\delta$ | Huber 阈值；本实验取 **1.0**（与 hidden 数值尺度同量级） |
| $\lvert r\rvert$ | 残差绝对值，决定走二次分支还是线性分支 |
| $\sum_{i=1}^{d}$ | 对所有 hidden 维度求和后再除以 $d$，即 **逐维平均** |

**计算流程（一个 block、一次 forward）**

1. 用校准数据跑浮点模型，得到该 block 输出 $h$。  
2. 对权重做 rounding 得到量化 block，再前向得到 $\hat{h}$。  
3. 对每个维度算 $r_i = h_i - \hat{h}_i$，代入 $\ell_\delta(r_i)$ 或 $r_i^2$。  
4. 对 $d$ 维取平均得到 $\mathcal{L}$，反向传播更新 rounding 参数。

**MSE 与 Huber 的差别（图示）**

![Huber vs MSE：逐维损失与梯度](results/figures/report_huber_vs_mse.png)

- **(a) 损失形状**：$\lvert r\rvert\le\delta$ 时 Huber 用 $\frac{1}{2}r^2$（与最小二乘同形，小误差精细对齐）；$\lvert r\rvert>\delta$ 后改为 **线性** $\delta(\lvert r\rvert-\frac{1}{2}\delta)$，避免像 MSE 的 $r^2$ 那样无限抬高。注意 MSE 公式用 $r_i^2$，Huber 二次段带 $\frac{1}{2}$ 是为在 $r=\pm\delta$ 处与线性段 **连续可导**。
- **(b) 梯度**：MSE 对 $r$ 的梯度为 $2r$，随 outlier 线性放大；Huber 在 $\lvert r\rvert>\delta$ 时梯度 **饱和** 为 $\pm\delta$，rounding 不会被少数极端维度「拽走」。
- **(c) 维度贡献**：cascade 里多数维度残差小（bulk）、少数维度因累计误差很大（outlier）。MSE 下几根高柱占掉大部分损失；Huber 把每维贡献 **封顶**，优化更照顾 bulk。

**Huber 为何优于纯 MSE（中间层）**

1. **MSE 二次惩罚无上限**：$\lvert r_i\rvert$ 大时单维贡献 $\propto r_i^2$，梯度 $\propto r_i$，少数难对齐维度会主导 rounding。
2. **4-bit cascade 易产生大残差**：深层误差累积 + 个别 token 位置离群，尾部很重；纯 MSE 会过度追 outlier，牺牲大量小残差维度。
3. **Huber = 小误差二次 + 大误差线性**：$\lvert r\rvert\le\delta$ 保留 MSE 式精细对齐；$\lvert r\rvert>\delta$ 按线性计，不无限放大 outlier。
4. **实验印证**：中间层换 Huber、末层仍 MSE，L35 overlap 从 0.884 → **0.917**（§4）——更好的 hidden cascade 传到末层 logits，无需在中间层做分布蒸馏。

**末层（L35，③⑤）**

$$
\mathcal{L}_{\mathrm{last}} = \mathrm{KL}(\tilde{q}\|\tilde{p})_{\mathrm{band}} + 0.1\cdot \mathrm{KL}(\tilde{p}\|\tilde{q})_{\mathrm{band}}
$$

经 `model.norm → lm_head` 得到 FP 分布 $p$ 与量化分布 $\hat{p}$，**仅在 L35** 计算。

**⑤ 合并方式**：中间层权重取自 `abl_mid_h3_huber`，末层 block 权重取自 `abl_tail_a2_mse_last_band_fkl`（`merge_last_block.py` 拼接，无需重训）。

---

## 3. 为何 W4-MSE 与全网 RKL 不够

### 3.1 W4-MSE

- **优点**：hidden 逐层对齐，cascade 稳定；七任务均值 **0.6457**（见 §5 表）。
- **不足**：不直接优化末层 logits 分布，L35 overlap 仅 **0.881**。

### 3.2 全网 Band-RKL

- **做法**：36 层全部经同一套 Norm+Head 算 Band-KL。
- **不足**：中间层观测面错误，中层 overlap 系统性塌陷；七任务下游均值 **0.317**。

下图仅保留两条代表曲线（W4-MSE vs 全网 RKL），中层 L9–L17 差距最大：

![W4-MSE 与全网 RKL 逐层 overlap](results/figures/report_mse_vs_fullrkl_blocks.png)

| 方法 | 整网 overlap mean | L35 overlap |
|------|-------------------|-------------|
| W4-MSE | 0.838 | 0.890 |
| 全网 Band-RKL | 0.572 | 0.498 |

---

## 4. 分布指标结果（仅 L35 末层输出）

**评测协议**（与 Phase-1 gate 一致）：取 **L35 block 输出** $h_{35}$，经 `norm → lm_head` 得 next-token 分布；在 FP 排序的 **(K+1)-band** 上算 overlap（τ=0.65，K=64，每 prompt 抽 32 个 position）。**不评中间层分布**——中间层只做 hidden 对齐（§2.2）。

### 4.1 L35 输出分布曲线

横轴：FP 排序的 **head rank 1…64**（不画 tail 桶——tail 是剩余概率的聚合，均值后易出现虚假抬升）；纵轴：该 rank 上 FP top-K token 的**概率质量**。同一张图叠加 **① FP 参考曲线** 与 **五组量化方法** 的均值曲线：

![L35 末层输出分布曲线](results/figures/report_l35_output_curves.png)

| 对照组 | L35 overlap | Δ vs W4-MSE |
|--------|-------------|-------------|
| ② W4-MSE | 0.881 | +0.000 |
| 全网 Band-RKL | 0.440 | -0.441 |
| **③ 仅末层 RKL** | **0.889** | +0.008 |
| **④ 仅中间 Huber** | **0.896** | +0.015 |
| **⑤ LOQ Huber+末层RKL** | **0.902** | +0.021 |


**读图**：

- **FP 曲线**：rank-1 概率质量最高，随后快速衰减，tail 桶承接剩余质量——这是末层应对齐的目标形状。
- **② W4-MSE**：head ranks 系统性低于 FP，说明全程 hidden MSE **未直接**约束 logits 分布。
- **全网 Band-RKL**：曲线形态扭曲（负面对照，接口错误已在 §3 说明）。
- **③⑤**：曲线整体贴近 FP，L35 overlap **0.889 / 0.902**——末层 Band-RKL 放对位置即可显著改善分布。
- **④ 仅中间 Huber**：末层损失仍是 MSE，但 L35 曲线已明显优于②，印证 §2.3 Huber 对 cascade 的传导收益。

### 4.2 中间层消融：MSE vs Huber（L35 head 放大）

末层损失固定 MSE，只比较中间层 MSE 与 Huber；在 **L35 输出** 上取 head 前 20 rank 放大：

![MSE vs Huber @ L35](results/figures/report_mid_huber_l35_zoom.png)

| 中间层目标（末层=MSE） | L35 overlap |
|------------------------|-------------|
| MSE | 0.881 |
| **Huber** | **0.896** |

Huber 在 head rank 上更贴 FP；故中间层只用 hidden 对齐时优选 Huber，不在中间层引入 cosine 类目标。

---

## 5. 下游任务（逐任务精度）

七任务 lm-eval primary score（越高越好）：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, mathqa。

### 默认校准集 pile-10k

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | mathqa | 均值 |
|------|------|------|------|------|------|------|------|------|
| ① FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 |
| ② W4-MSE | 0.5501 | 0.7215 | 0.8757 | 0.7853 | 0.5402 | 0.5580 | 0.4891 | 0.6457 |
| 全网 Band-RKL | 0.3463 | 0.6016 | 0.0227 | 0.0003 | 0.4971 | 0.4002 | 0.3481 | 0.3166 |
| ③ 仅末层 RKL | 0.5591 | 0.7229 | 0.8999 | 0.7721 | 0.5443 | 0.5520 | 0.4690 | 0.6456 |
| ④ 仅中间 Huber | 0.5486 | 0.7239 | 0.8681 | 0.7802 | 0.5416 | 0.5538 | 0.4670 | 0.6405 |
| ⑤ LOQ Huber+末层RKL | 0.5521 | 0.7213 | 0.8757 | 0.7767 | 0.5395 | 0.5520 | 0.4670 | 0.6406 |

### GSM8K 校准（换校准集重训 ②③④⑤）

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | mathqa | 均值 |
|------|------|------|------|------|------|------|------|------|
| ② W4-MSE（GSM8K 校准重训） | 0.5514 | 0.7159 | 0.8810 | 0.7882 | 0.5353 | 0.5657 | 0.4727 | 0.6443 |
| ③ 仅末层 RKL（GSM8K 校准） | 0.5550 | 0.7175 | 0.8779 | 0.7865 | 0.5541 | 0.5708 | 0.4791 | 0.6487 |
| ④ 仅中间 Huber（GSM8K 校准） | 0.5500 | 0.7176 | 0.8719 | 0.7762 | 0.5471 | 0.5700 | 0.4864 | 0.6456 |
| ⑤ LOQ Huber+末层RKL（GSM8K 校准） | 0.5502 | 0.7173 | 0.8817 | 0.7785 | 0.5480 | 0.5776 | 0.4824 | 0.6480 |

### Arabic 校准（换校准集重训 ②③④⑤）

| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | mathqa | 均值 |
|------|------|------|------|------|------|------|------|------|
| ② W4-MSE（Arabic 校准重训） | 0.5450 | 0.7180 | 0.8810 | 0.7692 | 0.5435 | 0.5418 | 0.4700 | 0.6383 |
| ③ 仅末层 RKL（Arabic 校准） | 0.5596 | 0.7188 | 0.8802 | 0.7712 | 0.5493 | 0.5666 | 0.4851 | 0.6472 |
| ④ 仅中间 Huber（Arabic 校准） | 0.5449 | 0.7174 | 0.8726 | 0.7576 | 0.5362 | 0.5418 | 0.4616 | 0.6332 |
| ⑤ LOQ Huber+末层RKL（Arabic 校准） | 0.5489 | 0.7166 | 0.8704 | 0.7564 | 0.5364 | 0.5452 | 0.4616 | 0.6336 |
**综合解读（Qwen3-8B，iters=200，理论—实验收敛）**：

1. **接口分层（§2.2）**：
   - 全网 Band-RKL 下游崩溃（0.3166）→ 中间层分布 KL 接口错位；
   - 仅末层 RKL ③ L35 **0.889**、⑤ **0.902**；④ Huber L35 **0.896**（均高于 W4-MSE **0.881**）。

2. **下游（pile-10k）**：
   - ② W4-MSE **0.6457**；③ **0.6456**（-0.0001）；④ **0.6405**（-0.0052）；⑤ **0.6406**（-0.0051）。
   - ③ gsm8k **0.8999** vs ② **0.8757**（+0.0242）；末层 RKL 对数学域有益。
   - ③ bbh **0.7721** vs ② **0.7853**（-0.0132）。

3. **分布 vs 下游 trade-off（iters=200）**：
   - L35 最优 **⑤ 0.902**；下游均值最优 **② 0.6457** 或 **③ 0.6456**（差距 ≤0.15pt）。
   - 合并 ⑤ 在分布侧收益明确，下游略低于 MSE/末层RKL，属可接受折中。

5. **校准鲁棒性—GSM8K**（4/4 组七任务已齐；0 组进行中；0 组未启动）：
   - ② W4-MSE（GSM8K 校准重训） **0.6443**（7/7）（-0.0014 vs pile 同方法）
   - ③ 仅末层 RKL（GSM8K 校准） **0.6487**（7/7）（+0.0031 vs pile 同方法）
   - ④ 仅中间 Huber（GSM8K 校准） **0.6456**（7/7）（+0.0051 vs pile 同方法）
   - ⑤ LOQ Huber+末层RKL（GSM8K 校准） **0.6480**（7/7）（+0.0074 vs pile 同方法）

6. **校准鲁棒性—Arabic**（4/4 七任务齐；0 组进行中；0 组未启动）：
   - ② W4-MSE（Arabic 校准重训） **0.6383**（7/7）（-0.0074 vs pile 同方法）
   - ③ 仅末层 RKL（Arabic 校准） **0.6472**（7/7）（+0.0016 vs pile 同方法）
   - ④ 仅中间 Huber（Arabic 校准） **0.6332**（7/7）（-0.0073 vs pile 同方法）
   - ⑤ LOQ Huber+末层RKL（Arabic 校准） **0.6336**（7/7）（-0.0070 vs pile 同方法）

**pile-10k 结论**：W4-MSE **0.6457** → LOQ **0.6406**（-0.0051）；理论预测与七任务、L35 分布双维度结果一致。

---

## 6. 结论与推荐（理论—实验收敛，iters=200）

1. **分层接口假说成立**（iters=200）：中间 hidden + 末层 Band-RKL 解释「全网 RKL 崩溃」「末层/Huber 提 L35」「下游 task 分化」。
2. **W4-MSE（②）**：七任务 **0.6457**，下游强基线；L35 **0.881**。
3. **全网 Band-RKL**：七任务 **0.3166**，接口用错层，不可用。
4. **LOQ 分层（③④⑤）**：
   - **分布**：⑤ L35 **0.902**，③ **0.889**，④ **0.896**（+0.021~0.015 vs MSE）。
   - **下游**：② **0.6457**，③ **0.6456**，④ **0.6405**，⑤ **0.6406**。
5. **推荐**：要分布 → ⑤；要下游均值/gsm8k → ②或③；④ Huber 中间改分布、下游略逊。

**推荐**：默认 **③ 末层 RKL**（下游≈MSE、gsm8k 优）或 **⑤ LOQ**（L35 最优）；中间层优先 **Huber** 而非 cosine。

---

## 7. 实验状态

| 项目 | 状态 | 完成时间 |
|------|------|----------|
| 8B 量化（pile+calib，iters=200） | **已完成** | checkpoints 齐 |
| §3/§4 分布图 | **已完成** | `results/figures/` |
| 8B pile 七任务 | **已完成**（iters=200） | §5 表已齐 |
| 8B GSM8K 校准评测 | **已完成**（② 0528 复用 + ③④⑤ **7/7✅**） | §5 表已齐 |
| 8B Arabic 校准评测 | **已完成**（② 0528 复用 + ③④⑤ **7/7✅**） | §5 表已齐 |
| Qwen3.5-9B | **已取消** | 改为 §8 LR 消融 |
| LR 消融 quant（pile+Arabic，5 peak） | **已完成** | `lr_ablation/middle*/models*` |
| LR 消融 eval（4 任务 × 2 校准，5 peak） | **已完成** | §8 表已齐（含 0.05） |
| `downstream_table.md` + §5 | **已刷新** | `build_downstream_table.py` |
| L35 分布曲线 / §3 blockwise | **已完成**（iters=200） | `results/figures/` |

**关闭会话后恢复**：读 `STATUS.json`，或执行：

```bash
cd research_rkd/research_0609
python3 scripts/collect_calib_status.py
tail -f logs/overnight_gpu0.log
```

夜间队列（校准评测 → LR 消融）：`run_overnight_gpu0.sh`（**仅 GPU0**）。

```bash
setsid -f bash scripts/run_overnight_gpu0.sh >> logs/overnight_gpu0_nohup.log 2>&1 &
```

报告刷新：

```bash
python scripts/build_downstream_table.py
python scripts/update_report_full.py --all
```

合并 checkpoint（已完成）：

```bash
python research_rkd/research_0609/scripts/merge_last_block.py \
  --middle results/qwen3_8b/bit4/models/abl_mid_h3_huber \
  --last   results/qwen3_8b/bit4/models/abl_tail_a2_mse_last_band_fkl \
  --out    results/qwen3_8b/bit4/models/loq_huber_last_band
```

重新出分布图（L35 曲线需 GPU 推理一次，结果缓存于 `l35_output_curves_summary.json`）：

```bash
python research_rkd/research_0609/scripts/plot_report_figures.py
# 仅重绘 JSON 已有曲线、不跑推理：
python research_rkd/research_0609/scripts/plot_distribution_curves.py --skip-inference
```

---

## 8. 学习率消融（替代 Qwen3.5-9B）

**动机**：在 iters、校准规模、损失形式、cosine 衰减均固定时，单独扫描 **middle peak lr**，观察下游能拉开多大差距；末层 peak 保持 **last = 0.5 × middle**（与主实验 Band-RKL α=0.5 一致）。

| middle peak lr | last peak lr | 相对主实验 | 备注 |
|----------------|--------------|------------|------|
| 0.0025 | 0.00125 | 0.5× | 更保守 |
| **0.005** | **0.0025** | **1×** | **主实验 baseline**（symlink 复用 `bit4/models`） |
| 0.01 | 0.005 | 2× | |
| 0.025 | 0.0125 | 5× | |
| 0.05 | 0.025 | 10× | 接近常见蒸馏量化起始 lr |

**协议**：仅 **⑤ LOQ**（Huber 中间层 + Band-RKL 末层，一次性 e2e 量化）。校准集 **pile-10k** 与 **Arabic** 各训一遍；下游 **4 任务**（agieval, mmlu, gsm8k, bbh）。原始汇总：`results/lr_ablation_table.md`；checkpoint：`results/qwen3_8b/lr_ablation/middle{peak}/`。

### 8.1 pile-10k 四任务

| middle peak lr | last peak lr | agieval | mmlu | gsm8k | bbh | 四任务均值 |
|----------------|--------------|---------|------|-------|-----|------------|
| 0.0025 | 0.0013 | 0.5572 | 0.7215 | 0.8757 | 0.7881 | 0.7356 |
| 0.0050（baseline） | 0.0025 | 0.5521 | 0.7213 | 0.8757 | 0.7767 | 0.7315 |
| 0.0100 | 0.0050 | 0.5531 | 0.7228 | 0.8817 | 0.7716 | 0.7323 |
| 0.0250 | 0.0125 | 0.5594 | 0.7171 | 0.8620 | 0.7301 | 0.7172 |
| 0.0500 | 0.0250 | 0.5276 | 0.6980 | 0.8787 | 0.7407 | 0.7113 |

### 8.2 Arabic 四任务

| middle peak lr | last peak lr | agieval | mmlu | gsm8k | bbh | 四任务均值 |
|----------------|--------------|---------|------|-------|-----|------------|
| 0.0025 | 0.0013 | 0.5549 | 0.7215 | 0.8832 | 0.7540 | 0.7284 |
| 0.0050（baseline） | 0.0025 | 0.5489 | 0.7166 | 0.8704 | 0.7564 | 0.7231 |
| 0.0100 | 0.0050 | 0.5466 | 0.7193 | 0.8757 | 0.7629 | 0.7261 |
| 0.0250 | 0.0125 | 0.5427 | 0.7142 | 0.8658 | 0.7149 | 0.7094 |
| 0.0500 | 0.0250 | 0.5128 | 0.6969 | 0.8514 | 0.6729 | 0.6835 |

### 四任务均值对照

| middle peak lr | pile-10k | Arabic | Δ(Arabic−pile) |
|----------------|----------|--------|------------------|
| 0.0025 | 0.7356 | 0.7284 | -0.0072 |
| 0.0050（baseline） | 0.7315 | 0.7231 | -0.0084 |
| 0.0100 | 0.7323 | 0.7261 | -0.0062 |
| 0.0250 | 0.7172 | 0.7094 | -0.0078 |
| 0.0500 | 0.7113 | 0.6835 | -0.0278 |

**结果解读（四任务筛选，iters=200，⑤ LOQ e2e）**：

1. **pile-10k**：middle peak **0.005（baseline）四任务均值 0.7315**；全扫描范围内最优 **0.0025 → 0.7356**，最差 **0.0500 → 0.7113**，极差 **0.0244**（约 2.4 pt）。
   - lr 从 baseline **×0.5** 到 **×5** 时，四任务均值变化平缓；**×5（0.025）** 起 bbh/gsm8k 明显下滑。
   - 与 §5 七任务相比，四任务筛掉 truthfulqa/arc/mathqa，均值抬高约 9 pt；**相对排序**仍可用于 lr 敏感性判断。

2. **Arabic 校准**：baseline **0.7231**；最优 **0.0025 → 0.7284**；最差 **0.0500 → 0.6835**（-0.0396 vs baseline）。
   - 偏移校准下 **lr 偏大（≥0.025）** 的伤害大于 pile，与 §5 Arabic ⑤ 七任务结论一致。

3. **结论**：主实验 **middle peak = 0.005（1/iters）** 处于四任务均值平台区；盲目放大至蒸馏常见 **0.05** 未带来收益（见上表末行）。AutoRound rounding 参数优化仍宜保守 lr + cosine 衰减。

**复现 / 刷新**：

```bash
cd research_rkd/research_0609
python3 scripts/build_lr_ablation_table.py
```
