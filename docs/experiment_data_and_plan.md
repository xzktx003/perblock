# Per-Block 量化损失研究：现有实验数据台账与后续实验计划

> 目的：集中记录当前已经完成的实验数据、可支持的结论、尚未闭环的风险，以及下一阶段实验规划。本文档用于后续开会讨论和排期，不等价于最终论文结果表。

## 0. 当前状态摘要

当前研究已经形成一条比较清楚的方法线：

```text
W4-MSE baseline
  -> Naive-RKL 失败诊断
  -> Band-RKL 合法化分布损失
  -> LOQ 分层损失：中间层 hidden alignment，末层 Band-RKL
  -> ALS：基于 kurtosis 的 MSE / Huber 自适应选择
  -> LALW：基于层难度的 loss weighting；但当前实现需审计
  -> 建议修订：LALR，即 layer-adaptive learning rate
```

现有实验可以支持以下判断：

| 结论 | 当前证据强度 | 备注 |
|---|---|---|
| Naive top-K RKL 会严重失败 | 强 | 10 任务全量评测，GSM8K / BBH 近乎崩溃 |
| Band-RKL 能修复非法 KL 导致的崩溃 | 强 | 训练 loss 非负，下游均值恢复至接近 W4-MSE |
| 中间层与末层应使用不同损失 | 中 | LOQ 与 Band-RKL 全层结果共同支持，但仍需更多模型验证 |
| ALS 是有希望的 heavy-tail-aware 机制 | 中 | Arabic setting 表现较好；机制本身会改变 loss 形状 |
| LALW loss-scalar 版是否有效 | 已否定 | P0 源码审计、toy SignSGD、tiny checkpoint diff 均显示当前正标量 loss-scalar LALW 是 no-op |
| LALR 是否真实生效 | 机制已验证 | P1 tiny checkpoint diff 显示 LALR 能改变 checkpoint |
| 当前 LALR/LALR+ALS 默认配置是否足够强 | 已否定 | P4-e rho_mix 0.5 `[0.5,2.0]` 在 smoke3 达到 0.5899，但 P5 完整 7-task 均值 0.6404，低于 ALS 0.6428 和 LALW+ALS 0.6450 |
| 当前结果足以直接支撑 ICLR main | 不足 | P5 gate 失败；LALR 只能作为机制修正/负结果，不能作为当前主贡献 |

## 1. 统一实验设置

除特别说明外，现有主实验使用以下设置：

| 项 | 值 |
|---|---|
| 模型 | Qwen3-8B |
| 量化规格 | W4A16 |
| group size | 128 |
| 校准样本数 | 128 |
| sequence length | 512 |
| 逐块优化轮数 | 200 |
| batch size | 8 |
| Band-RKL top-K | 64 |
| Band-RKL temperature | 0.65 |
| forward KL 权重 | 0.1 |
| 中间层 lr | 0.005 |
| 末层 lr | 0.0025 |
| scheduler | cosine, eta_min=5% |

主要数据来源：

| 来源 | 内容 |
|---|---|
| `code/research_rkd/research_0605/report.md` | Band-RKL 修复 Naive-RKL 的完整 10 任务实验 |
| `code/research_rkd/research_0612/report.md` | LALW / ALS / LALW+ALS 在 3 个校准集上的主结果与困难任务 |
| `code/research_rkd/research_0626/results/_comparison.md` | SimSelect-LOQ 后续对比 |
| `docs/perblock_iclr_paper_draft_cn.md` | 当前中文 ICLR 风格论文草稿 |

## 2. 已有实验数据

### 2.1 Band-RKL 修复 Naive-RKL 崩溃

实验目标：验证“直接使用 Naive top-K RKL 是否可靠”，以及 Band-RKL 是否能修复其数学定义问题。

#### 训练稳定性

| 方法 | init mean | final mean | 负 loss block | 塌缩 block | 备注 |
|---|---:|---:|---:|---:|---|
| Naive-RKL | -0.0292 | -0.1696 | 36/36 | 0/36 | KL 定义非法，训练 loss 可为负 |
| Band-RKL | 0.3760 | 0.1086 | 0/36 | 0/36 | 合法 band distribution |
| Band-RKL lr x0.25 | 0.2203 | 0.0435 | 0/36 | 0/36 | 训练末 loss 最低 |
| Band-RKL rel-p | 0.3419 | 0.1332 | 0/36 | 0/36 | 相对 p 下界 |
| MSE+Band-RKL | 2.3097 | 0.4482 | 0/36 | 0/36 | MSE 锚定 + 分布项 |

#### 下游 10 任务结果

| 方法 | 完成度 | 10 任务均值 | GSM8K | BBH | 相对 W4-MSE |
|---|---:|---:|---:|---:|---:|
| W4-MSE | 10/10 | 0.6718 | 0.8848 | 0.7807 | 0.0000 |
| Naive-RKL | 10/10 | 0.4005 | 0.0227 | 0.0003 | -0.2713 |
| Band-RKL | 10/10 | 0.6625 | 0.8848 | 0.7521 | -0.0093 |
| Band-RKL lr x0.25 | 10/10 | 0.6627 | 0.8764 | 0.7481 | -0.0091 |
| Band-RKL rel-p | 10/10 | 0.6636 | 0.8779 | 0.7655 | -0.0082 |
| MSE+Band-RKL | 10/10 | 0.6658 | 0.8643 | 0.7710 | -0.0060 |

#### 可支持结论

1. Naive-RKL 不是合法 KL，训练 loss 可为负，并导致推理任务崩溃。
2. Band-RKL 能恢复 KL 非负性，避免崩溃。
3. 单纯全层 Band-RKL 仍略低于 W4-MSE，说明分布对齐不能无脑替代 hidden alignment。

#### 待补证据

- 多模型验证：目前主要是 Qwen3-8B。
- 更强 baseline 对比：GPTQ / AWQ / OmniQuant / AutoRound official recipe。

### 2.2 0612 主实验：LALW / ALS / LALW+ALS

实验目标：验证基于权重分布的层自适应策略是否能提升校准域偏移鲁棒性。

#### Pile-10k 校准：域内

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5501 | 0.7215 | 0.8757 | 0.7853 | 0.5402 | 0.5580 | 0.4891 | 0.6457 | +0.87% |
| LOQ | 0.5521 | 0.7213 | 0.8757 | 0.7767 | 0.5395 | 0.5520 | 0.4670 | 0.6406 | +1.38% |
| LALW | 0.5526 | 0.7185 | 0.8810 | 0.7765 | 0.5335 | 0.5725 | 0.4747 | 0.6442 | +1.02% |
| ALS | 0.5530 | 0.7213 | 0.8764 | 0.7873 | 0.5434 | 0.5572 | 0.4670 | 0.6437 | +1.08% |
| LALW+ALS | 0.5512 | 0.7198 | 0.8795 | 0.7795 | 0.5388 | 0.5648 | 0.4891 | 0.6461 | +0.83% |

结论：Pile 域内，LALW+ALS 略高于 W4-MSE，但差距很小。该 setting 主要证明方法没有明显破坏域内性能，不能单独作为强贡献证据。

#### Arabic 校准：跨语言偏移

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5450 | 0.7180 | 0.8810 | 0.7692 | 0.5435 | 0.5418 | 0.4700 | 0.6383 | +1.61% |
| LOQ | 0.5489 | 0.7166 | 0.8704 | 0.7564 | 0.5364 | 0.5452 | 0.4616 | 0.6336 | +2.08% |
| LALW | 0.5564 | 0.7203 | 0.8688 | 0.7667 | 0.5325 | 0.5461 | 0.4777 | 0.6383 | +1.61% |
| ALS | 0.5455 | 0.7202 | 0.8749 | 0.7669 | 0.5461 | 0.5614 | 0.4848 | 0.6428 | +1.16% |
| LALW+ALS | 0.5472 | 0.7160 | 0.8870 | 0.7784 | 0.5465 | 0.5580 | 0.4817 | 0.6450 | +0.94% |

结论：Arabic 是当前最支持方法动机的标准 setting。LALW+ALS 均值比 W4-MSE 高 0.0067，比 LOQ 高 0.0114。

#### GSM8K 校准：跨任务偏移

| 方法 | AGIEval | MMLU | GSM8K | BBH | TruthfulQA | ARC-C | MathQA | 均值 | Gap vs FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.7963 | 0.5442 | 0.5648 | 0.4948 | 0.6544 | 0.00% |
| W4-MSE | 0.5514 | 0.7159 | 0.8810 | 0.7882 | 0.5353 | 0.5657 | 0.4727 | 0.6443 | +1.01% |
| LOQ | 0.5502 | 0.7173 | 0.8817 | 0.7785 | 0.5480 | 0.5776 | 0.4824 | 0.6480 | +0.64% |
| LALW | 0.5578 | 0.7177 | 0.8704 | 0.7902 | 0.5455 | 0.5614 | 0.4744 | 0.6453 | +0.91% |
| LALW+ALS | 0.5461 | 0.7162 | 0.8817 | 0.7851 | 0.5433 | 0.5614 | 0.4921 | 0.6466 | +0.78% |

结论：GSM8K setting 下 LOQ 最高，LALW+ALS 次之。这说明当前自适应组合不是全场景最优，后续论文应避免“全面 SOTA”表述。

### 2.3 困难任务：DROP / IFEval / HumanEval Plus

实验目标：观察更敏感任务上，W4-MSE 是否更容易受到校准域偏移影响。

#### Pile-10k 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.1039 | 0.1100 | 0.1301 | +6.0% | -17.6% |
| IFEval | 0.2311 | 0.1941 | 0.2107 | 0.1922 | +16.0% | +16.8% |
| HumanEval Plus | 0.5976 | 0.5122 | 0.6159 | 0.6037 | +14.3% | -1.0% |

#### Arabic 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.0866 | 0.0883 | 0.1033 | +21.7% | +6.6% |
| IFEval | 0.2311 | 0.2495 | 0.2403 | 0.2348 | -8.0% | -1.6% |
| HumanEval Plus | 0.5976 | 0.5305 | 0.6220 | 0.6220 | +11.2% | -4.1% |

#### GSM8K 校准

| 任务 | FP | W4-MSE | LOQ | LALW+ALS | MSE gap | LALW+ALS gap |
|---|---:|---:|---:|---:|---:|---:|
| DROP | 0.1106 | 0.0948 | 0.1076 | 0.1013 | +14.3% | +8.4% |
| IFEval | 0.2311 | 0.1922 | 0.2218 | 0.1922 | +16.8% | +16.8% |
| HumanEval Plus | 0.5976 | 0.5549 | 0.5915 | 0.6159 | +7.1% | -3.1% |

可支持结论：

1. HumanEval Plus 是当前最有利的困难任务证据：W4-MSE 在 3 个校准 setting 下均有明显退化，LALW+ALS 达到或超过 FP。
2. Arabic + DROP 显示明显 domain shift 敏感性：W4-MSE gap 21.7%，LALW+ALS gap 6.6%。
3. IFEval 波动较大，不宜作为主 claim 依据。

待补证据：

- HumanEval Plus / DROP 多 seed。
- 确认评测脚本、解码配置、pass@1 设置一致。
- 对“量化超过 FP”现象做统计显著性或置信区间分析。

### 2.4 SimSelect-LOQ 后续实验

实验目标：尝试把 Band-RKL 扩展到与末层 hidden-state 相似的深层中间层，验证“更多分布对齐层是否更好”。

#### 标准 7 任务均值

| 校准集 | LALW+ALS | SimSelect-LOQ | 观察 |
|---|---:|---:|---|
| Pile | 0.6461 | 0.6447 | SimSelect 略低 |
| Arabic | 0.6450 | 0.6426 | SimSelect 略低 |
| GSM8K | 0.6466 | 0.6474 | SimSelect 略高 |

#### 困难任务

| 校准集 | 方法 | IFEval | HumanEval Plus | 观察 |
|---|---|---:|---:|---|
| Pile | LALW+ALS | 0.1922 | 0.6037 | HE 接近 FP |
| Pile | SimSelect-LOQ | 0.2089 | 0.6098 | 两项略高 |
| Arabic | LALW+ALS | 0.2348 | 0.6220 | HE 强 |
| Arabic | SimSelect-LOQ | 0.2477 | 0.5610 | HE 明显低 |
| GSM8K | LALW+ALS | 0.1922 | 0.6159 | HE 强 |
| GSM8K | SimSelect-LOQ | 0.2255 | 0.5854 | IFEval 高，HE 低 |

可支持结论：

1. 扩展 Band-RKL 到相似深层不是稳定收益。
2. Distribution loss 的层选择仍需要谨慎。
3. SimSelect 可以作为论文 ablation，而不是当前主方法。

### 2.5 2026-07-14 LALW no-op 与 LALR 修订实验

实验目标：验证现有 LALW 是否真实生效，并判断 LALR/LALR+ALS 是否能替代 loss-scalar LALW 成为主方法。

#### P0：LALW loss-scalar no-op

| 证据 | 结果 |
|---|---|
| AutoRound 默认优化器 | `SignSGD` |
| 默认 momentum | 0.0 |
| LALW 操作 | 对中间层 hidden loss 乘正标量 `alpha_weight` |
| 理论结果 | `sign(alpha * grad) = sign(grad)`，不改变 SignSGD 更新方向 |
| toy SignSGD | `alpha=1` 与 `alpha=7` 轨迹一致 |
| tiny checkpoint diff | current alpha vs alpha=1：903/903 tensor 完全一致，max abs diff 0.0 |

结论：当前 loss-scalar LALW 不能作为主贡献。历史 `lalw_als` 的收益更可能来自 ALS、非确定性或组合路径，而不是 LALW loss scalar 本身。

#### P1：LALR 机制验证

新增 `lalr` / `lalr_als`：

```text
effective_middle_lr(layer) = middle_lr * clip(alpha_weight(layer), min_scale, max_scale)
```

tiny checkpoint diff：

| 对比 | tensor 总数 | 相同 tensor | 不同 tensor | 非零差异元素 |
|---|---:|---:|---:|---:|
| `lalr_arabic_current_tiny` vs `lalw_arabic_alpha1_tiny` | 903 | 791 | 112 | 164,072,128 |

结论：LALR 能真实改变 checkpoint，机制上比 loss-scalar LALW 合理。

#### P2/P3：Arabic smoke3

任务集合：`mmlu,arc_challenge,mathqa`。`truthfulqa_mc2` 当前因 lm-eval/HF URI 兼容问题暂未纳入本轮 smoke。

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |
| `lalr_als_arabic` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |

关键判断：

1. `lalr_als_arabic` 比 `lalr_arabic` 高 0.0044，ALS 仍有帮助。
2. `lalr_als_arabic` 低于 `lalw_als_arabic` 0.0026，低于 `als_arabic` 0.0062。
3. 当前 `[0.25, 4.0]` LALR clip 过强或形式不合适，不能直接扩完整 7 任务。

相关产物：

| 产物 | 路径 |
|---|---|
| P0 diff summary | `code/research_rkd/research_0612/results_p0_noop/p0_checkpoint_diff_summary.json` |
| P1 diff summary | `code/research_rkd/research_0612/results_p1_lalr/p1_lalr_vs_alpha1_diff_summary.json` |
| LALR smoke3 comparison | `code/research_rkd/research_0612/results_p2_lalr/p2_lalr_arabic_smoke3_comparison.json` |
| LALR+ALS smoke3 comparison | `code/research_rkd/research_0612/results_p2_lalr/p2_lalr_als_arabic_smoke3_comparison.json` |

## 3. 当前主要风险与待验证问题

### 3.1 LALW loss-scalar 可能在 SignSGD 下不生效

当前 LALW 实现为：

```text
loss_l = alpha_l * hidden_loss_l
```

但 AutoRound 默认使用 SignSGD，且 momentum 默认是 0：

```text
theta = theta - lr * sign(grad)
```

如果 `alpha_l` 是正数，则：

```text
sign(grad(alpha_l * loss)) = sign(alpha_l * grad(loss)) = sign(grad(loss))
```

因此，loss-scalar LALW 理论上可能不改变更新轨迹。

必须优先验证：

| 验证 | 目的 |
|---|---|
| LALW alpha=1 vs current alpha | 检查 current alpha 是否真的改变 checkpoint |
| LOQ vs LALW alpha=1 | 检查 LALW 代码路径本身是否引入额外差异 |
| SignSGD momentum=0 vs momentum>0 | 判断幅值是否通过 momentum 生效 |
| LALR 替代 LALW | 让层权重通过 lr 真实影响 SignSGD 更新 |

### 3.2 单模型单 seed 风险

当前主要结果来自 Qwen3-8B。正式论文至少需要：

- 多 seed：估计校准样本波动。
- 多模型：验证不是 Qwen3-8B 特例。
- 多 bit / group：验证不是 W4G128 特例。

### 3.3 Baseline 不足

当前大多是内部方法互比。需要补：

- AutoRound official recipe。
- GPTQ。
- AWQ。
- OmniQuant。
- 视资源情况补 SmoothQuant / QuaRot / SpinQuant 类相关方法。

## 4. 后续实验规划

### 4.1 阶段 P0：机制审计，优先级最高

目标：先判断 LALW 当前实现是否真实有效，避免后续在错误机制上继续扩展。

| 编号 | 实验 | 校准集 | 任务 | 成功判据 | 优先级 |
|---|---|---|---|---|---|
| P0-1 | LOQ baseline 重跑 | Pile / Arabic / GSM8K | 7 标准任务子集或全量 | 复现已有 LOQ 结果 | P0 |
| P0-2 | LALW alpha=1 | Pile / Arabic / GSM8K | 先跑 3 任务 smoke，再全量 | 与 LOQ 或 current LALW 的差异可解释 | P0 |
| P0-3 | LALW current alpha | Pile / Arabic / GSM8K | 同 P0-2 | 与 alpha=1 对比，确认是否 no-op | P0 |
| P0-4 | checkpoint / tensor diff | 同一 setting | 不需要下游评测 | 比较量化权重是否 bit-level 相同或高度接近 | P0 |

建议先跑最小 smoke：

| Smoke setting | 说明 |
|---|---|
| 模型 | Qwen3-8B |
| 校准集 | Arabic |
| 方法 | LOQ, LALW alpha=1, LALW current alpha |
| 任务 | AGIEval, BBH, ARC-C 或直接 checkpoint diff |
| 目的 | Arabic 是当前收益最明显 setting，适合快速暴露差异 |

决策规则：

- 如果 `alpha=1` 与 current alpha checkpoint 基本一致，则 loss-scalar LALW 不能作为主贡献。
- 如果下游分数不同但 checkpoint 差异极小，需要优先怀疑评测噪声。
- 如果 checkpoint 明显不同，需要定位差异来源：momentum、动态 best loss、非确定性、scheduler、代码路径等。

### 4.2 阶段 P1：实现并验证 LALR

目标：把 LALW 的思想改成在 SignSGD 下真实生效的 layer-adaptive learning rate。

建议方法：

```text
lr_l = base_lr * clip(alpha_l ^ rho, min_scale, max_scale)
```

建议 sweep：

| 参数 | 候选 |
|---|---|
| rho | 0.25, 0.5, 1.0 |
| min_scale | 0.5 |
| max_scale | 2.0, 4.0 |
| alpha 来源 | kurtosis only, kurtosis + outlier ratio |

实验矩阵：

| 编号 | 方法 | 校准集 | 任务 | 目的 |
|---|---|---|---|---|
| P1-1 | LOQ | Arabic | 7 标准任务 | baseline |
| P1-2 | ALS | Arabic | 7 标准任务 | 验证 loss selection |
| P1-3 | LALR | Arabic | 7 标准任务 | 验证 layer-wise LR 单独效果 |
| P1-4 | LALR+ALS | Arabic | 7 标准任务 + DROP + HumanEval Plus | 当前最可能成为主方法 |
| P1-5 | LALR+ALS | Pile / GSM8K | 7 标准任务 | 检查是否只在 Arabic 有效 |

成功判据：

- Arabic 7 任务均值优于 W4-MSE 和 LOQ。
- 不显著损害 Pile 域内结果。
- HumanEval Plus / DROP 至少保持当前 LALW+ALS 级别。
- checkpoint 差异可解释，方法机制与优化器一致。

### 4.3 阶段 P2：多 seed 稳定性

目标：判断当前提升是否超过校准采样和评测波动。

建议先跑最小矩阵：

| 方法 | 校准集 | seed 数 | 任务 |
|---|---|---:|---|
| W4-MSE | Arabic | 3 | 7 标准任务 |
| LOQ | Arabic | 3 | 7 标准任务 |
| ALS | Arabic | 3 | 7 标准任务 |
| LALR+ALS | Arabic | 3 | 7 标准任务 + DROP + HumanEval Plus |

若资源允许，再扩展：

| 方法 | 校准集 | seed 数 | 任务 |
|---|---|---:|---|
| W4-MSE / LOQ / LALR+ALS | Pile | 3 | 7 标准任务 |
| W4-MSE / LOQ / LALR+ALS | GSM8K | 3 | 7 标准任务 |

报告格式：

```text
mean ± std
per-task delta
paired delta vs W4-MSE
paired delta vs LOQ
```

成功判据：

- Arabic setting 下 LALR+ALS 平均提升超过标准差。
- 至少 5/7 标准任务不低于 W4-MSE 或 LOQ。
- DROP / HumanEval Plus 的收益在 seed 间稳定。

### 4.4 阶段 P3：多模型泛化

目标：验证不是 Qwen3-8B 特例。

建议模型优先级：

| 优先级 | 模型 | 理由 |
---|---|---|
| P3-a | Qwen3-4B | 快速验证趋势，成本低 |
| P3-b | Qwen3-8B | 主模型，已有完整历史数据 |
| P3-c | Qwen3-14B | 验证规模扩展 |
| P3-d | LLaMA / Mistral 7B 或 8B | 验证非 Qwen 泛化 |

建议方法：

| 方法 | 是否必须 |
|---|---|
| FP | 必须 |
| W4-MSE | 必须 |
| LOQ | 必须 |
| ALS | 建议 |
| LALR+ALS | 必须 |
| SimSelect-LOQ | 可选，放 ablation |

任务优先级：

| 任务组 | 任务 |
|---|---|
| 标准核心 | AGIEval, MMLU, GSM8K, BBH, ARC-C |
| 完整标准 | + TruthfulQA, MathQA |
| 困难任务 | DROP, HumanEval Plus |

### 4.5 阶段 P4：外部强 baseline

目标：补足 ICLR 论文必要对比。

| baseline | 对比意义 |
|---|---|
| AutoRound official recipe | 当前代码库官方主线，必须比 |
| GPTQ | 经典 PTQ baseline |
| AWQ | activation-aware 权重量化 baseline |
| OmniQuant | 与 per-block 可学习量化参数相关 |
| SmoothQuant / QuaRot / SpinQuant | 视 setting 与可复现成本决定 |

要求：

- 同模型。
- 同 W4A16 或可比 bit-width。
- 同 calibration sample count。
- 同 eval harness。
- 记录量化时间、显存、模型大小。

### 4.6 阶段 P5：消融与诊断图

目标：把论文故事讲清楚，而不是只堆结果。

建议消融：

| 消融 | 问题 |
|---|---|
| Naive-RKL vs Band-RKL | 分布损失合法性是否关键 |
| all-layer Band-RKL vs last-layer Band-RKL | 接口感知是否关键 |
| MSE vs Huber vs ALS | heavy-tail-aware selection 是否关键 |
| LALW loss scalar vs LALR lr scalar | 优化器有效性是否关键 |
| kurtosis only vs kurtosis + outlier ratio | 难度分数构造是否关键 |
| SimSelect top-1 / top-2 | 更多 Band 层是否有益 |

建议诊断图：

| 图 | 内容 |
|---|---|
| layer kurtosis / outlier ratio | 展示层间异质性 |
| Naive-RKL negative loss | 展示非法 loss 崩溃 |
| Band-RKL non-negative loss | 展示修复 |
| per-task delta heatmap | 展示 domain shift 下任务变化 |
| LALR alpha / lr per layer | 展示层自适应优化强度 |
| checkpoint diff / update norm | 验证 LALR 真实改变更新 |

## 5. 建议排期

### 5.1 最短闭环路线

| 周期 | 目标 | 输出 |
|---|---|---|
| 第 1 批 | P0 LALW no-op 审计 | 判断 loss-scalar LALW 是否保留 |
| 第 2 批 | P1 LALR 实现 + Arabic 结果 | 确定主方法是否升级为 LALR+ALS |
| 第 3 批 | P2 Arabic 多 seed | 判断核心提升是否稳定 |
| 第 4 批 | P3 Qwen3-4B / 非 Qwen 快速验证 | 判断泛化是否值得继续扩展 |
| 第 5 批 | P4 强 baseline | 补齐论文对比 |

### 5.2 如果资源紧张

优先级从高到低：

1. P0：LALW no-op 审计。
2. P1：LALR+ALS Arabic。
3. P2：Arabic 3 seed。
4. Qwen3-4B 快速验证。
5. AutoRound official / GPTQ / AWQ baseline。

理由：如果 P0 发现 LALW 是 no-op，继续扩展当前 LALW+ALS 没有意义，应立即切换到 LOQ-ALS 或 LALR+ALS。

## 6. 下一次讨论建议聚焦的问题

建议下一次讨论按以下顺序做决策：

1. **主方法命名**：当前先叫 LOQ-ALS，还是先实现 LALR 后叫 LOQ-LALR-ALS？
2. **P0 是否立即执行**：是否优先做 LALW alpha=1 vs current alpha checkpoint diff？
3. **LALR 设计**：`lr_l = base_lr * alpha_l^rho` 的 rho 和 clip 范围怎么设？
4. **主结果表保留哪些任务**：7 标准任务是否足够，DROP / HumanEval Plus 是否进主表？
5. **算力预算**：先跑 Qwen3-8B 多 seed，还是先跑 Qwen3-4B 快速验证？
6. **强 baseline 顺序**：先 AutoRound official，还是先 GPTQ / AWQ？

## 7. 当前推荐决策

我的建议：

1. **先不要继续扩大 LALW+ALS 当前版本。**
2. **立即做 P0：LALW no-op 审计。**
3. 如果 LALW loss-scalar 近似 no-op，则论文主线改为：

```text
Band-RKL + LOQ + ALS + LALR
```

4. 如果 LALR+ALS 在 Arabic 和 HumanEval Plus / DROP 上保持优势，再把它作为主方法。
5. 如果 LALR 不稳定，则保守主方法改成：

```text
LOQ-ALS
```

并把 LALW/LALR 放入 future work 或 appendix。

## 8. 2026-07-14 更新后的执行计划

> 本节基于 P0-P3 的新证据更新，覆盖上面第 4-7 节的旧排期。旧排期保留为历史讨论记录；后续执行以本节为准。

### 8.1 当前决策

当前不能把 `[0.25, 4.0]` 的 `lalr` 或 `lalr_als` 直接作为主方法扩到完整 7 任务。原因是：

1. P0 已证明原始 loss-scalar LALW 是 no-op，不能继续作为主贡献。
2. P1 已证明 LALR 机制真实改变 checkpoint，方向是合理的。
3. P2/P3 smoke3 显示当前 LALR 缩放形式还没调好：`lalr_als_arabic` 均值 0.5826，低于 `lalw_als_arabic` 0.5853 和 `als_arabic` 0.5888。

因此下一步不是扩完整表，而是先找到一个通过 smoke3 gate 的 LALR 缩放配置。

### 8.2 新 P4：LALR 缩放消融

目标：判断当前 LALR 是“方向错了”，还是“缩放太强/函数形式不合适”。

固定设置：

| 项 | 值 |
|---|---|
| 模型 | Qwen3-8B |
| 校准集 | Arabic |
| adaptive mode | 优先 `lalr_als` |
| 任务 | `mmlu,arc_challenge,mathqa` |
| 主比较对象 | `als_arabic`、`lalw_als_arabic`、`lalr_als_arabic [0.25,4.0]` |
| 第一 gate | smoke3 均值超过 `lalw_als_arabic` 0.5853 |
| 第二 gate | smoke3 均值接近或超过 `als_arabic` 0.5888 |

建议优先级：

| 编号 | 配置 | 动机 | 执行建议 |
|---|---|---|---|
| P4-a | `lalr_als`, clip `[0.5, 2.0]` | 降低极端 alpha 对 lr 的扰动，最保守 | 已完成：smoke3=0.5860，通过第一 gate，未通过第二 gate |
| P4-b | `lalr_als`, clip `[0.25, 2.0]` | 保留低 alpha 抑制，限制高 alpha 放大 | 已完成：smoke3=0.5820，失败，不扩展 |
| P4-c | sqrt-alpha LALR, clip `[0.5, 2.0]` | 压缩动态范围，保留排序 | 已完成：smoke3=0.5824，失败 |
| P4-d | rho 混合，rho=`0.25` | 让 scale 更接近 1，测试是否过强 | 已完成：smoke3=0.5824，失败 |
| P4-e | rho 混合，rho=`0.5` | 比 P4-d 更强，仍弱于 raw alpha | 已完成：smoke3=0.5899，通过两个 gate，进入 P5 |

建议新增 LALR scale 公式参数：

```text
raw_alpha = alpha_weight(layer)
clipped = clip(raw_alpha, min_scale, max_scale)

raw mode:
  scale = clipped

sqrt mode:
  scale = clip(sqrt(raw_alpha), min_scale, max_scale)

rho mix mode:
  scale = (1 - rho) + rho * (clipped - 1)
  或更直观地：
  scale = 1 + rho * (clipped - 1)
```

注意：rho mix 需要保证 scale 仍为正；建议最终再 clip 到 `[min_scale, max_scale]`。

### 8.3 新 P5：通过 gate 后再扩完整 7 任务

只有当某个 P4 配置通过 smoke3 gate，才进入完整评测。

完整任务：

| 任务组 | 任务 |
|---|---|
| 标准 7 任务 | `agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa` |
| 若 TruthfulQA 仍失败 | 先记录环境问题，使用 6-task 临时表；同时单独修复 lm-eval/HF URI |
| 困难任务候选 | DROP, HumanEval Plus, IFEval |

完整评测的最小方法集合：

| 方法 | 是否必须 | 说明 |
|---|---|---|
| W4-MSE | 必须 | 基础 baseline |
| LOQ | 必须 | 分层损失 baseline |
| ALS | 必须 | 当前 Arabic smoke3 最强历史方法 |
| LALW+ALS historical | 必须 | 论文草稿中的原组合，但需要标注 LALW loss-scalar no-op 风险 |
| best LALR+ALS from P4 | 必须 | 新主方法候选 |

### 8.4 新 P6：多 seed / 多模型 / 强 baseline

只有当 P5 完整 7 任务仍支持 best LALR+ALS，才进入论文级扩展。

多 seed：

| 方法 | 校准集 | seed 数 | 任务 |
|---|---|---:|---|
| W4-MSE | Arabic | 3 | 标准 7 任务 |
| ALS | Arabic | 3 | 标准 7 任务 |
| best LALR+ALS | Arabic | 3 | 标准 7 任务 + DROP + HumanEval Plus |

多模型：

| 优先级 | 模型 | 目的 |
|---|---|---|
| 1 | Qwen3-4B | 快速验证趋势，成本低 |
| 2 | Qwen3-8B | 主模型，已有完整历史 |
| 3 | LLaMA/Mistral 7B/8B | 验证非 Qwen 泛化 |
| 4 | Qwen3-14B | 资源允许时验证 scale-up |

强 baseline：

| baseline | 状态 |
|---|---|
| AutoRound official recipe | 必补 |
| GPTQ | 必补 |
| AWQ | 必补 |
| OmniQuant | 建议补 |
| SmoothQuant / QuaRot / SpinQuant | 视复现成本决定 |

### 8.5 停止规则

为了避免继续在弱配置上消耗算力，后续实验采用以下停止规则：

| 情况 | 动作 |
|---|---|
| P4 所有缩放配置都低于 `lalw_als_arabic` 0.5853 | 停止 LALR 主线，主方法改为 LOQ-ALS，LALR 放 appendix/future work |
| 某个 P4 配置超过 0.5853 但低于 `als_arabic` 0.5888 | 可补 7 任务，但暂不做多 seed |
| 某个 P4 配置超过 `als_arabic` 0.5888 | 进入 P5 完整 7 任务 |
| P5 完整 7 任务收益低于 smoke3 | 回到诊断，检查任务特异性和 TruthfulQA/BBH/GSM8K 拖累 |
| P5 完整 7 任务仍领先 | 进入 P6 多 seed、多模型、强 baseline |

### 8.6 下一次会议建议只讨论三个问题

1. 是否接受“LALW loss-scalar 已失效，论文主线必须改写”的判断。
2. P4 缩放消融先跑哪两个配置：我建议先跑 `[0.5,2.0]` 和 `[0.25,2.0]`。
3. 如果 P4 仍不超过 ALS，是否把主方法收敛为 `Band-RKL + LOQ + ALS`，把 LALR 作为工程修正和负结果写入 appendix。

## 9. 2026-07-14 P5 当前执行状态

> 本节是 P4-e 之后的执行更新。P5 目标仍是完整标准 7-task；当前已得到 5-task fallback 结果，但 BBH 和 TruthfulQA 仍需单独修复后补齐。

### 9.1 P5 目标配置

| 项 | 值 |
|---|---|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p5_clip0p5_2p0/` |
| adaptive mode | `lalr_als` |
| scale mode | `rho_mix` |
| rho | 0.5 |
| clip | `[0.5, 2.0]` |
| actual scale range | `[0.750, 1.500]` |
| calibration | Arabic |
| valid calibration samples | 86 / 128 |

### 9.2 已执行任务与阻塞

| 评测尝试 | 任务 | 状态 | 结论 |
|---|---|---|---|
| P5 7-task | `agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa` | 部分完成 | AGIEval、MMLU、GSM8K 已完成；BBH 卡在 `SaylorTwift/bbh` 的 Hugging Face xet/CAS 下载 |
| P5 6-task no-BBH | `agieval,mmlu,gsm8k,truthfulqa_mc2,arc_challenge,mathqa` | 失败 | TruthfulQA 触发已知 `Invalid HF URI 'hf://datasets/truthful_qa@...'` |
| P5 5-task fallback | `agieval,mmlu,gsm8k,arc_challenge,mathqa` | 完成 | 当前可用的同口径临时结果 |

阻塞项不能作为方法失败处理，但它们阻止了完整 7-task 主表成立：

| 阻塞项 | 证据 | 下一步 |
|---|---|---|
| BBH | xet log 中 `cas::get_reconstruction_v2` 对 `SaylorTwift/bbh` 返回 `500 Internal Server Error`，进程停在 `.incomplete` blob，GPU util 0% | 用 `HF_HUB_DISABLE_XET=1` 或单独 cache 目录重跑 BBH 单项；如仍失败，尝试稳定数据源或本地缓存 |
| TruthfulQA | `huggingface_hub.errors.HfUriError: Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'` | 检查 lm-eval task 配置和 datasets/huggingface_hub 版本兼容；必要时 patch 数据集路径为 `truthfulqa/truthful_qa` |

### 9.3 5-task fallback 结果

| 方法 | AGIEval | MMLU | GSM8K | ARC-C | MathQA | 5-task mean |
|---|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.5648 | 0.4948 | 0.6481 |
| W4-MSE Arabic | 0.5450 | 0.7180 | 0.8810 | 0.5418 | 0.4700 | 0.6312 |
| LOQ Arabic | 0.5489 | 0.7166 | 0.8704 | 0.5452 | 0.4616 | 0.6285 |
| LALW Arabic | 0.5564 | 0.7203 | 0.8688 | 0.5461 | 0.4777 | 0.6339 |
| ALS Arabic | 0.5455 | 0.7202 | 0.8749 | 0.5614 | 0.4848 | 0.6374 |
| LALW+ALS Arabic | 0.5472 | 0.7160 | 0.8870 | 0.5580 | 0.4817 | 0.6380 |
| LALR+ALS rho_mix 0.5 | 0.5510 | 0.7196 | 0.8757 | 0.5751 | 0.4750 | 0.6393 |

关键 delta：

| 对比 | delta |
|---|---:|
| LALR+ALS rho_mix 0.5 vs W4-MSE Arabic | +0.0081 |
| LALR+ALS rho_mix 0.5 vs LOQ Arabic | +0.0107 |
| LALR+ALS rho_mix 0.5 vs ALS Arabic | +0.0019 |
| LALR+ALS rho_mix 0.5 vs LALW+ALS Arabic | +0.0013 |
| LALR+ALS rho_mix 0.5 vs FP | -0.0088 |

### 9.4 当前决策

P5 fallback 支持继续推进 LALR+ALS，但还不能升级为论文主 claim：

1. 同口径 5-task 均值已经超过 ALS 和历史 LALW+ALS，方向是正的。
2. margin 很小，必须补齐 BBH 和 TruthfulQA 后才能判断是否稳定。
3. 单项结构不均衡：ARC-C 提升明显，MathQA 和 GSM8K 仍有拖累。
4. 因 P0 已证明 loss-scalar LALW 在 SignSGD 下 no-op，历史 LALW+ALS 即使数值接近，也不能作为主要机制叙事。

### 9.5 下一步 P5-b / P5-c

| 编号 | 目标 | 成功条件 |
|---|---|---|
| P5-b | 修复或绕过 BBH 数据下载，补跑 BBH 单项 | 得到 `bbh` score 并合并为 6-task no-TruthfulQA 表 |
| P5-c | 修复 TruthfulQA HF URI，补跑 TruthfulQA 单项 | 得到 `truthfulqa_mc2` score 并合并为完整 7-task 表 |
| P5-d | 若 P5-b/P5-c 都成功，生成最终 7-task comparison JSON | 与 W4-MSE、LOQ、ALS、LALW+ALS 做完整同口径对比 |
| P6 gate | 7-task 仍领先 ALS/LALW+ALS | 进入多 seed、多模型和强 baseline |

### 9.6 P5-b / P5-c 最新推进

| 编号 | 当前状态 | 证据 | 下一步 |
|---|---|---|---|
| P5-b BBH | 已恢复运行 | no-xet cache 路径下，BBH 已越过此前 xet/CAS 下载失败点，进入标准 `generate_until` | 等待 `6task_no_truthfulqa.json` 完成，生成 6-task 对比 |
| P5-c TruthfulQA | 已补跑完成 | `truthfulqa_mc2 = 0.543094`，817 examples；6-task no-BBH merged mean = 0.623247 | 等待 BBH 完成后合并为完整 7-task JSON |

TruthfulQA 后续命令需要带上：

```bash
--lm-eval-include-path code/research_rkd/research_0612/lm_eval_tasks
```

并继续使用：

```bash
env -u ALL_PROXY -u all_proxy HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
```

### 9.7 P5-c no-BBH 6-task 临时结论

补入 TruthfulQA 后，no-BBH 6-task 对比如下：

| 方法 | 6-task no-BBH mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6308 | -0.0075 |
| W4-MSE Arabic | 0.6166 | +0.0067 |
| LOQ Arabic | 0.6132 | +0.0101 |
| LALW Arabic | 0.6170 | +0.0063 |
| ALS Arabic | 0.6222 | +0.0011 |
| LALW+ALS Arabic | 0.6227 | +0.0005 |
| LALR+ALS rho_mix 0.5 | 0.6232 | 0.0000 |

TruthfulQA 单项是当前风险点：

| 方法 | TruthfulQA |
|---|---:|
| ALS Arabic | 0.5461 |
| LALW+ALS Arabic | 0.5465 |
| LALR+ALS rho_mix 0.5 | 0.5431 |

因此 P5 的判断越来越依赖 BBH：若 BBH 不能明显优于 ALS/LALW+ALS，则完整 7-task 的领先很可能消失或变得不可作为主 claim。

### 9.8 P5-d 最终 gate：失败，不进入 P6 主 claim 扩展

BBH 已完成，完整 7-task 已合并。

| 任务 | LALR+ALS rho_mix 0.5 |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| BBH | 0.7431 |
| TruthfulQA | 0.5431 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 7-task mean | 0.6404 |

完整 7-task 对比：

| 方法 | 7-task mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6544 | -0.0141 |
| W4-MSE Arabic | 0.6384 | +0.0020 |
| LOQ Arabic | 0.6336 | +0.0067 |
| LALW Arabic | 0.6384 | +0.0020 |
| ALS Arabic | 0.6428 | -0.0025 |
| LALW+ALS Arabic | 0.6450 | -0.0046 |
| LALR+ALS rho_mix 0.5 | 0.6404 | 0.0000 |

P5 gate 决策：

| 判断项 | 结果 |
|---|---|
| 是否超过 ALS | 否，低 0.0025 |
| 是否超过 LALW+ALS | 否，低 0.0046 |
| 是否超过 W4-MSE / LOQ / LALW | 是，但幅度不足以支撑主 claim |
| 是否进入 P6 多 seed、多模型主线扩展 | 否 |

收敛结论：P0-P5 的实验链条已经足以否定“LALR 作为主贡献”的当前版本。LALR 应保留为机制修正和负结果；后续研究主线应转向更稳定的 ALS/LOQ/Band-RKL 组合，或者重新设计 LALR 的任务/层级约束后再启动新的实验计划。
