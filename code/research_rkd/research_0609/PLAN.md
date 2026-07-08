# 研究计划书：分层目标量化 — 末层 Band-RKL + 中间层 Hidden 对齐替代方案

> 模型：Qwen3-8B，W4A16（group=128）。执行环境：GPU 0，`calib_bench`。

---

## 1. 背景与动机

### 1.1 前序结论（简要）

在 **per-block 贪心量化** 框架下，我们已验证：

| 观察 | 含义 |
|---|---|
| 全网 Band-RKL 的 band-KL 可收敛 | rounding 参数在 (K+1) 维代理目标上可优化 |
| 整网 per-block overlap 仍系统性低于 W4-MSE | 中间层用 final Norm+Head 做 KL 是**反事实接口**，与真实 cascade 不一致 |
| 全网 RKL+forward-KL 联合未改善 overlap | 在错误接口上加大分布项，不能解决几何错位 |
| W4-MSE 十任务下游优于纯 Band-RKL | hidden 逐层传递更贴 PTQ 物理路径 |

**核心判断**：分布蒸馏应放在**真实 logits 接口**；中间层应做 **hidden 对齐**，但 **MSE 未必是唯一或最优** 的 hidden 对齐方式。

### 1.2 本研究核心假设

1. **最后一层 transformer block**（`model.layers.35`）的输出经 `model.norm → lm_head` 即为真实下一 token 分布接口；将该层目标从 **hidden MSE** 改为 **Band-RKL（± 小权重 forward-KL）**，比全网 Band 更合理，有机会在 **final logits overlap** 与下游任务上超过纯 MSE。
2. **第 0–34 层** 仍需 hidden 对齐以稳定 cascade，但可探索 **MSE 的替代或补充**，使对齐准则更贴表示几何（方向、尺度、鲁棒性），而非逐维 L2。

---

## 2. 研究目标

| 层级 | 目标 |
|---|---|
| 科学 | 验证「末层分布目标 + 中间层 hidden 对齐」是否优于全网 MSE / 全网 Band |
| 工程 | 实现按 block 切换 loss 的量化脚本，复用既有 Band-RKL 与评测管线 |
| 决策 | 给出中间层默认对齐方式与末层 RKL 超参建议；未过门控不进入十任务全评 |

**成功判据（分阶段）**

- **Phase-1**：final logits overlap（或 L35 per-block overlap）≥ W4-MSE 同位置；可选：十层抽样 prompt 上 end-to-end KL(q‖p) 下降。
- **Phase-2**：早停 agieval+mmlu 不劣于 W4-MSE 同任务均值 −0.005。
- **Phase-3**：十任务均值 ≥ W4-MSE −0.002，或至少 6/10 任务不差于 MSE。

---

## 3. 方法设计

### 3.1 总览：分层目标（Layerwise Objective Quantization, LOQ）

```mermaid
flowchart LR
  subgraph early [Block L0–L34]
    H[Hidden 对齐目标 ℒ_hidden]
  end
  subgraph last [Block L35]
    R[Band-RKL ± λ·FKL]
  end
  early --> last --> LOG[Norm + LM Head → logits]
```

| 区段 | block | 默认目标 | 说明 |
|---|---|---|---|
| 中间层 | `model.layers.0` … `model.layers.34` | **ℒ_hidden**（待选型，见 §4） | 优化 cascade，不直接碰词表分布 |
| **末层** | `model.layers.35` | **Band-RKL** | \(\mathrm{KL}(\tilde{q}\|\tilde{p})\) on FP-ranked (K+1)-band |
| 不量化 | `lm_head` | — | 保持 FP，与既有实验一致 |

**Band-RKL 定义**（与既有实现一致）：

\[
\tilde{p},\tilde{q} \in \Delta^{K},\quad
L_{\mathrm{band}} = \mathrm{KL}(\tilde{q}\|\tilde{p}),\quad
\tau=0.65,\; K=64
\]

**末层可选扩展**：

\[
L_{\mathrm{last}} = L_{\mathrm{band}} + \lambda_{\mathrm{fwd}}\,\mathrm{KL}(\tilde{p}\|\tilde{q})_{\mathrm{band}}
\]

或保守混合（防 hidden 流形漂移）：

\[
L_{\mathrm{last}} = \beta\, L_{\mathrm{MSE}} + (1-\beta)\, L_{\mathrm{band}}, \quad \beta \in \{0, 0.1, 0.2\}
\]

### 3.2 训练协议（与 W4-MSE 基线可比）

| 超参 | 值 | 备注 |
|---|---|---|
| iters | 300 | 末层分布目标略增迭代 |
| nsamples / seqlen | 128 / 512 | 与基线一致 |
| batch_size | 8 | |
| lr（中间层） | 1/iters（MSE 系）或按 §4 单独设 | |
| lr（末层 Band） | α/iters，α∈{0.25, 0.5} | 分布梯度更大，保留缩小 lr 选项 |
| lr_scheduler | **cosine**，η_min = 5% × peak | 替代线性 1→0 |
| enable_quanted_input | True | 与部署一致的贪心 cascade |

### 3.3 实现要点

- 在 `BaseCompressor._get_loss` 补丁中根据 `_active_output_distribution_block_name` 分支：
  - 末层 → `band_rkl` / `band_rkl_kl_joint`
  - 其余 → `mse` 或 §4 中候选 ℒ_hidden
- 中间层 block 使用 `quantization_objective="mse"` 路径；仅末层 block 启用 `dist_overlap` + 自定义 RKL。
- 新增目标名建议：`loq_mse_last_band`（中间 MSE + 末层 Band）、`loq_cos_last_band` 等。

---

## 4. 中间层 Hidden 对齐：MSE 替代与增强方案

中间层不直接优化词表 KL，而应对齐 **block 输出 hidden** \(h_b\) 与 \(\hat{h}_b\)。以下按**实现难度 / 与 PTQ 兼容性**排序，作为本研究探索矩阵。

### 4.1 基线对照

| 编号 | 方法 | 定义 | 优点 | 风险 |
|---|---|---|---|---|
| **H0** | Hidden MSE | \(\|h-\hat{h}\|_2^2\) | AutoRound 默认； cascade 直接 | 对尺度/outlier 敏感；与角度无关 |

### 4.2 一阶改进（低成本，优先实验）

| 编号 | 方法 | 定义 | 动机 |
|---|---|---|---|
| **H1** | Cosine + MSE 分解 | \(\mathcal{L}=\|h-\hat{h}\|^2 + \gamma(1-\cos(h,\hat{h}))\) | 分离方向与幅度；减轻「范数对了方向错了」 |
| **H2** | 仅 Cosine | \(1-\cos(h,\hat{h})\) | 纯方向对齐；适合深层表示角度比绝对值重要 |
| **H3** | Huber / Smooth L1 | \(\mathrm{Huber}_\delta(h-\hat{h})\) | 抑制校准集中少数大误差维度主导梯度 |
| **H4** | 归一化后 MSE | \(\|\mathrm{LN}(h)-\mathrm{LN}(\hat{h})\|^2\) | 对齐 shape 而非绝对激活尺度（可用 block 内 LayerNorm 统计或 per-token RMS） |

### 4.3 二阶改进（中等成本，需原型）

| 编号 | 方法 | 定义 | 动机 |
|---|---|---|---|
| **H5** | 随机投影 MSE | \(\|P h - P\hat{h}\|^2\)，\(P\in\mathbb{R}^{m\times d}\) 固定随机 | 降维去噪；比 full MSE 更贴「有效子空间」 |
| **H6** | 局部线性 probe | \(\|W_{\mathrm{probe}} h - W_{\mathrm{probe}}\hat{h}\|^2\)，\(W_{\mathrm{probe}}\in\mathbb{R}^{m\times d},\; m\ll V\) | 比 full lm_head 轻；比纯 MSE 多一层「语义」约束，但避免反事实全词表 |
| **H7** | Band-overlap（非 KL） | \(1 - \sum_i \min(p_i,q_i)\) on 小 probe 或 AutoRound 原生 overlap | 中间层轻量分布约束，不引入 RKL 的 mode-seeking 极端梯度 |
| **H8** | CKA / 线性 CKA 近似 | 对 batch 隐状态矩阵算相似度损失 | 对齐表示整体结构，而非逐 token 逐维 |

### 4.4 三阶 / 对照（高成本或作 upper bound 参考）

| 编号 | 方法 | 说明 |
|---|---|---|
| **H9** | 协方差 / 二阶匹配 | 匹配 batch 内 \(h h^\top\) 与 \(\hat{h}\hat{h}^\top\) 的低秩近似 |
| **H10** | 最优传输（ sliced Wasserstein） | hidden 分布级对齐；计算贵，仅作小样本 probe |
| **H11** | 中间层 FP-ranked band-RKL | 即前序全网 Band 在中间层单独使用 — **已知接口错位，作负面对照** |

### 4.5 推荐实验顺序（中间层）

```text
Round A（验证末层假设，中间层固定 H0-MSE）:
  LOQ-1: H0 + Last-Band
  LOQ-2: H0 + Last-Band+FKL(λ=0.1)
  LOQ-3: H0 + Last-(0.1·MSE + 0.9·Band)

Round B（末层取 Round A 最优，扫中间层）:
  LOQ-4: H1 + Last*
  LOQ-5: H4 + Last*
  LOQ-6: H6 + Last*   （若 H1/H4 提升有限）

Round C（仅当 B 有信号）:
  H2, H3, H7 微调
```

**默认主张**：在未扫完前，**H0（MSE）作中间层默认**；**H1（MSE+cosine）与 H4（归一化 MSE）为最值得先试的两个 MSE 替代**。

---

## 5. 实验设计

### 5.1 对照组

| ID | 中间层 ℒ_hidden | 末层 ℒ_out | 角色 |
|---|---|---|---|
| **Ref-MSE** | MSE | MSE | 现有 W4-MSE 全流程 |
| **Ref-FullBand** | Band-RKL | Band-RKL | 前序全网 Band（负面对照） |
| **LOQ-A1** | MSE | Band-RKL | **主实验** |
| **LOQ-A2** | MSE | Band + λ_fwd·FKL | |
| **LOQ-A3** | MSE | 0.1·MSE + 0.9·Band | 末层保守混合 |
| **LOQ-B*** | H1 / H4 / H6 | Round A 最优末层 | 中间层替代扫描 |

### 5.2 评测指标

**必须报告**

1. **Final overlap**：仅 `model.layers.35`（及可选 end-to-end logits）对 FP 的 band overlap。
2. **Per-block overlap 曲线**：预期中层仍低于 MSE，但**不作为主门控**。
3. **训练曲线**：末层 band-KL / 中间层各自 loss 的 iter 轨迹。
4. **十任务下游**（门控后）：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, winogrande, hellaswag, piqa, mathqa。

**门控规则**

- Phase-1 通过：L35 overlap ≥ Ref-MSE 在 L35 的 overlap（当前约 **0.913**）。
- 未通过：不跑十任务；仅记录并进入下一候选（调 α、λ、β 或中间层 H1/H4）。

### 5.3 资源与排期（预估）

| 阶段 | 内容 | GPU0 耗时（估） |
|---|---|---|
| 开发 | 分层 loss 脚本 + 单 block 单测 | 0.5 d |
| Round A | 3 个 LOQ-A 全量量化 + Phase-1 | 1 d |
| Round B | 3× 中间层变体 | 1–1.5 d |
| Phase-2/3 | 早停 + 十任务（1–2 个优胜配置） | 1–2 d |

---

## 6. 风险与应对

| 风险 | 应对 |
|---|---|
| 末层 alone 无法弥补前 35 层误差 | Round B 换 H1/H4；或末层用 β·MSE 混合 |
| Band-KL 降但 L35 overlap 仍低于 MSE | 增大 iters / cosine lr；试 overlap 原生目标代替 KL |
| 中间层 cosine 与 MSE 梯度冲突 | 调 γ；或仅在后 1/3 层用 H1 |
| 贪心 cascade 与全模型联合最优有 gap | 作长期方向；本计划不展开 joint block tuning |

---

## 7. 交付物

```
research_rkd/research_0609/
├── PLAN.md                 # 本计划书
├── EXPERIMENT_CONFIG.json  # 候选配置与路径（实现后填充）
├── scripts/                # quantize_loq.py, run_loq.sh, collect, plot
├── results/                # 量化 checkpoint、summary、figures
└── report.md               # 实验报告（完成后）
```

**代码复用**

- Band-RKL / joint loss：`research_0608/scripts/loss_functions.py`
- Cosine LR：`research_0608/scripts/lr_scheduler_utils.py`
- Phase-1 图与 overlap：`research_0608/scripts/plot_tune_figures.py`（扩展末层指标）
- 评测：`research_0518/scripts/evaluate_full_tasks.py`

---

## 8. 立即行动项

1. 实现 `quantize_loq.py`：`last_block_name="model.layers.35"`，中间 MSE / 末层 Band 分支。
2. 跑 **LOQ-A1**（H0 + Last-Band，cosine lr，α=0.5，iters=300）→ Phase-1 只看 **L35 overlap**。
3. 若 LOQ-A1 过门控 → 早停 + 十任务；否则 LOQ-A2/A3，再进入 Round B。

---

## 9. 预期贡献（若假设成立）

- 给出 per-block PTQ 下 **「中间 hidden 对齐 + 末层分布蒸馏」** 的分工范式，解释为何全网 Band-RKL 不生效、末层 Band 更合理。
- 系统比较 **MSE 替代方案**（cosine 分解、归一化 MSE、轻量 probe）在 cascade 量化中的边际收益。
- 形成可复用的分层目标配置，供后续 MoE / 更大模型迁移。

---

*文档版本：v1.0 · 与 `research_0608` 诊断结论衔接，不以实验目录编号指代方法。*
