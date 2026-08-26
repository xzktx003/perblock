# 近期大模型低比特量化 SOTA 效果与当前方法差距核验

时间：2026-08-23 11:17:52 CST

## 1. 调研目的

核验当前仓库 LOQ+QDQ-Trust 的 W3A16 实验是否已经达到公开论文中的最新水平，并回答三个问题：

1. 最近半年中，低比特 LLM 量化论文报告了怎样的最好效果；
2. 哪些结果能与当前仓库直接或近似比较，哪些只能作为性能上界；
3. 当前论文应当如何定位，下一轮实验需要超过哪条线，才能合理声称 SOTA。

本报告只做公开结果核验，不启动新实验。数值优先取论文原始 HTML 表格；由于模型版本、量化格式、训练数据和评测协议不同，禁止将不等价配置的绝对数值直接排列后宣称胜负。

## 2. 当前仓库结果与统一口径

### 2.1 当前主结果

| 模型 | 量化配置 | WikiText-2 PPL（2048） | 仓库六任务平均 | 可与公开五任务表对齐的平均 |
|---|---|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | W3A16，G128 | **12.2790** | **64.28** | **66.15** |
| Qwen3-8B | W3A16，G128 | **11.5097** | **67.49** | **68.58** |
| Meta-Llama-3-8B Base | W3A16，G128 | **8.1407** | **68.73** | **68.67** |

“仓库六任务”是 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；“公开五任务对齐平均”去掉 LAMBADA，用于和 FOCUS、CAT-Q 的 ARC-C、ARC-E、HellaSwag、PIQA、WinoGrande 表做有限比较。

当前方法的训练预算很小：16×512 校准 token、30 iterations、batch size 2，只更新 rounding、clipping 和 scale，冻结全精度权重。Qwen3-4B 上相对同 token GPTQModel 7.0 的 PPL 为 12.2790 对 12.9724，相对仓库 AutoRound/MSE 为 12.2790 对 15.8988；完整 GSM8K CoT flexible exact match 为 71.80%，仓库基线为 58.61%。这些是强同协议结果，但不等于公开 SOTA。

### 2.2 当前 W2 失效边界

Qwen3-4B-Instruct-2507 的全预算 W2A16、G128 实验中，仓库 AutoRound/MSE 的测试 PPL 为 28.9316，LOQ+QDQ 为 37.7918。因而当前方法不仅不能声称 W2 SOTA，而且在强仓库 W2 基线前已经失败。近期 W2 论文的结果会进一步放大这一差距。

## 3. 最近半年代表性 SOTA 论文

## 3.1 FOCUS：与“只训练量化参数”最接近的竞争者

论文：FOCUS，arXiv:2608.01847，2026-08。

FOCUS 冻结模型权重，只优化 FP4 block scale 与连续松弛系数，再把结果部署为标准 MXFP4/NVFP4，不引入推理适配器。它使用约 1,248 条 WikiText-2、长度 2048、1 epoch 的 KL-TopK 蒸馏。其训练参数范围与本仓库最接近，但格式是 FP4，主要是 W4A4，而不是整数 W3A16。

### Qwen3 主表

| 模型与格式 | WikiText-2 PPL | 五任务平均 | 对应 FP16 五任务平均 |
|---|---:|---:|---:|
| Qwen3-4B，FOCUS MXFP4 | 12.85 | 65.65 | 68.25 |
| Qwen3-4B，FOCUS NVFP4 | **12.57** | **67.05** | 68.25 |
| Qwen3-8B，FOCUS MXFP4 | 9.76 | 69.39 | 71.54 |
| Qwen3-8B，FOCUS NVFP4 | **9.47** | **71.37** | 71.54 |

Qwen3-8B 上，当前 W3A16 的 PPL 11.5097、五任务 68.58，分别落后 FOCUS MXFP4 的 9.76、69.39，以及 NVFP4 的 9.47、71.37。对 NVFP4 的表面差距为 PPL +21.5%、五任务 -2.79 个百分点。由于我们的权重只有 3 bit、激活为 16 bit，FOCUS 是 4-bit 浮点权重/激活，二者不是同一压缩点；这个比较说明当前结果没有形成跨格式的性能优势，但不能据此判定 FOCUS 在相同位宽下胜出。

Qwen3-4B 上，当前五任务 66.15 介于 FOCUS MXFP4 的 65.65 与 NVFP4 的 67.05 之间。这里的 Qwen checkpoint 也不完全相同，因此只能说明双方处于相近量级，不能写“超过 FOCUS”。

FOCUS 还在 Llama-3.1-8B-Instruct 的 MXFP4 上报告 GSM8K 73.31、MMLU 65.53；这说明轻量量化参数训练也能维持较强推理能力。当前 Qwen3-4B W3 的 GSM8K 71.80 与其不是同模型，不能直接比较。

结论：FOCUS 是当前论文最必须正面对照的“小参数训练、零额外推理开销”基线。当前实验没有在相同 checkpoint 和量化格式下超过它。

## 3.2 QUASAR：INT2/3/4 全权重 QAT 的近期性能上界

论文：QUASAR，arXiv:2608.13966，2026-08。

QUASAR 使用非对称 weight-only INT2/3/4、group size 128，训练全部被量化权重。主实验约 4,096 steps、2.46 亿监督 token，因此其计算量和可训练参数远大于本仓库。它不能作为同预算直接基线，但代表整数 W3/W2 的强性能上界。

### Qwen3-4B-Thinking-2507，INT3/G128

| 方法 | WikiText KL | Top-1 一致率 | GSM8K | 八任务平均 |
|---|---:|---:|---:|---:|
| GPTQ | 0.130 | 91.5 | 77.3 | 61.0 |
| Standard QAT | — | — | — | 62.1 |
| LSQ | — | — | — | **63.4** |
| BitDistiller | — | — | — | 62.1 |
| QUASAR | **0.054** | **94.9** | **81.7** | 62.7 |
| FP16 teacher | — | — | 87.0 | 66.1 |

QUASAR 在八任务平均上不是每一项都超过 LSQ，但在低 KL、top-1 一致率和 GSM8K 上很强。当前 Qwen3-4B-Instruct W3 的 GSM8K 71.80 比 QUASAR 的 Qwen3-4B-Thinking INT3 低 9.9 个百分点；模型版本和训练数据不同，不能直接判负，但说明当前结果离“最佳 INT3 推理表现”仍有明显距离。

### Llama-3.1-8B-Instruct，INT3/G128

| 方法 | GSM8K | 八任务平均 |
|---|---:|---:|
| GPTQ | 61.4 | 63.8 |
| Standard QAT | — | 65.1 |
| BitDistiller | — | 67.1 |
| QUASAR | **74.1** | **67.9** |
| FP16 teacher | 70.1 | 69.4 |

QUASAR 的 INT2 增益更显著：Qwen3-4B 上八任务平均 53.2，对 BitDistiller 48.9；Llama-3.1-8B 上 59.5，对 BitDistiller 56.0。该结果说明真正有较大创新和效果空间的是 W2/INT2，但也说明仅靠当前固定 QDQ 约束不足以进入这一竞争区间。

## 3.3 CAT-Q：1.58-bit 小参数优化的压缩率前沿

论文：CAT-Q，arXiv:2606.26650，2026-06。

CAT-Q 只学习少量分布调制与阈值参数，以约 512×2048、约 100 万校准 token 做 W1.58A16/A8 三值量化。

| 模型 | 配置 | 五任务平均 | FP16 平均 |
|---|---|---:|---:|
| Qwen3-4B | CAT-Q W1.58A16 | 57.06 | 68.25 |
| Qwen3-4B | CAT-Q W1.58A16，2M token | 58.80 | 68.25 |
| Qwen3-8B | CAT-Q W1.58A16 | **61.76** | 71.57 |

当前 W3 的 Qwen3-4B/8B 五任务平均 66.15/68.58，绝对准确率高于 CAT-Q；但我们使用 3-bit 权重，CAT-Q 只有约 1.58 bit。CAT-Q 的 SOTA 点在“每 bit 性能”和数据效率，而不是与 W3 比 raw accuracy。论文中不能用当前更高准确率声称击败 CAT-Q，除非补充模型大小、吞吐、平均 bit 与精度组成的 Pareto 曲线。

## 3.4 LC-QAT：2-bit 向量量化与训练效率前沿

论文：LC-QAT，arXiv:2606.10531，ICML 2026。

LC-QAT 是 2-bit 向量量化 QAT。它训练约 40 亿 token，明显重于当前方法，但比 ParetoQ 的 300 亿 token 少约 90%。

### Qwen3-8B，2-bit

| 方法 | WikiText-2 PPL | 六任务平均 |
|---|---:|---:|
| FP16 | 9.72 | 74.12 |
| GPTQ scalar PTQ | 4.68e4 | 37.29 |
| QTIP VQ-PTQ | 10.39 | 72.04 |
| YAQA VQ-PTQ | 10.50 | 72.14 |
| PV-Tuning VQ-QAT | 10.65 | 70.99 |
| LC-QAT | **10.23** | **72.18** |

### Llama-3-8B，2-bit

| 方法 | 训练 token | WikiText-2 PPL | 六任务平均 |
|---|---:|---:|---:|
| FP16 | — | 6.20 | 76.12 |
| EfficientQAT | 24M | 9.60 | 67.14 |
| ParetoQ | 30B | **8.00** | 72.07 |
| LC-QAT | 4B | 9.38 | **73.42** |

当前 Qwen3-4B W2 的最佳仓库基线 PPL 28.93、候选 37.79，和现代 2-bit VQ/QAT 的近 FP PPL 尚不在一个水平。虽然 scalar INT2 与向量量化不是同格式，这仍然证明当前 W2 路线不能作为 SOTA 主线。

## 3.5 Bit-by-Bit：W2A16 渐进式全权重 QAT

论文：Bit-by-Bit，ACL 2026，arXiv:2604.07888。

该方法将全权重 QAT 从 W8 逐步降到 W4、W2，并使用 outlier channel splitting。W2A16 的 WikiText-2 PPL 为：Llama-2-7B 6.50（FP16 5.47）、Llama-3.2-3B 11.02（FP16 7.81）、Llama-3-8B 8.32（FP16 6.13）。Llama-3.2-3B 的五任务平均为 56.91，超过 EfficientQAT 55.89 和 BitDistiller 56.18。

它进一步确认：W2 要做到近 FP，需要针对离散代码迁移的训练机制，而不是把 W3 的固定目标和信赖预算直接下移到 W2。

## 3.6 ReQAT：低比特推理模型的行为上界

论文：ReQAT，arXiv:2606.15682，2026-06。

ReQAT 面向推理模型，使用 1.4亿至3.5亿 token 的全权重 QAT。R1-Qwen-14B 的 NVFP4 W4A4KV4 在 AIME 上达到约 65.94，接近或略高于 BF16 微调模型 65.46；直接 PTQ 约 50.13。R1-Llama-8B 在同格式下，AIME 从直接 PTQ 的 23.13 提高到 41.85，BF16 微调模型为 48.75。

它和当前 W3A16不属于同一格式，但揭示了前沿论文的结果标准：需要证明复杂推理上的能力恢复，而不只是 WikiText PPL 或常识选择题平均提升。

## 4. 可比性分层

| 层级 | 论文/方法 | 与当前方法的关系 | 能否直接声称胜负 |
|---|---|---|---|
| A：同协议 | 仓库 AutoRound/MSE、同 token GPTQModel 7.0 | 同 checkpoint、W3A16、G128、同校准 token、同评测 | **可以**；当前方法胜出 |
| B：近似可比 | FOCUS、CAT-Q | 同 Qwen 家族、小参数训练，但量化格式/模型版本/校准预算不同 | **不可以**；只能做 Pareto/量级比较 |
| C：性能上界 | QUASAR、LC-QAT、Bit-by-Bit、ReQAT | 全权重 QAT、大数据或向量量化 | **不可以**；用于定义目标上界 |
| D：不同问题 | SODA | 黑盒 LLM 文本蒸馏，全参数学生训练，不是量化方法 | **不应放入量化 SOTA 主表** |

截至本次调研，没有找到“同一 Qwen3-4B-Instruct-2507/Qwen3-8B checkpoint、整数 W3A16、G128、仅训练 clipping/scale/rounding、约 8K 校准 token、同一六任务协议”的公开结果。因此当前方法可能占据一个未被完全覆盖的效率点，但这不是自动成立的 SOTA；它必须通过更强、同格式的重实现基线和完整成本指标来证明。

## 5. 对当前论文结论的修正

### 可以保留的结论

1. 在严格同模型、同 W3A16/G128、同校准 token 下，LOQ+QDQ-Trust 的 PPL 超过仓库 AutoRound/MSE 和 GPTQModel 7.0。
2. 在 Qwen3-4B/8B 和 Meta-Llama-3-8B 上，当前低预算配方取得一致的 W3 正信号，并显著改善长链生成和六任务平均。
3. 方法只训练量化器参数、无需额外推理模块，处于高数据效率、低训练成本的有价值 Pareto 区间。

### 当前不能写的结论

1. 不能写“达到或超过低比特量化 SOTA”；FOCUS、QUASAR、LC-QAT 等尚未在等价协议下被击败。
2. 不能写“W2 有效”；全预算 W2 候选已被仓库基线明确击败。
3. 不能把当前 W3 raw accuracy 高于 CAT-Q W1.58 的结果写成胜出，因为二者平均 bit 差异巨大。
4. 不能把 SODA 作为量化主基线，SODA 的问题定义、训练参数和评测指标都不同。

当前最准确的论文定位是：

> 在极小校准预算和仅量化器参数可训练的约束下，本文方法在整数 W3A16/G128 上形成了优于强 PTQ 基线的准确率—训练成本 Pareto 点；尚未证明绝对 SOTA。

## 6. 下一步最有价值的竞争路线

### 路线 A：建立“参数高效 W3 SOTA”同协议主表（优先）

固定 Qwen3-4B-Instruct-2507、Qwen3-8B、Llama-3.1-8B-Instruct，统一 W3A16/G128、相同校准 token、相同 WikiText-2 和六任务/GSM8K 协议，重实现或适配 GPTQ、AWQ、OmniQuant、AutoRound、EfficientQAT/LSQ 的整数 W3 版本。主张不应是绝对最高 accuracy，而应同时报告：

- PPL、六任务、GSM8K/MATH-500；
- trainable parameter ratio；
- 校准/训练 token；
- GPU-hours、峰值显存；
- packed model size 与真实吞吐。

成功门槛建议设为：相同 W3 下超过所有 PTQ/quantizer-only 基线，并以不足 1% 可训练参数和不足 100 万 token 接近全权重 QAT；若 accuracy 与 QAT 相差不超过约 0.5–1.0 个百分点而成本低两个数量级，会比单独追逐 raw SOTA 更有论文价值。

### 路线 B：在现有有效机制上增加真正的新方法，而不是继续扫阈值

当前结果最值得延展的是“行为路由目标 × 部署 QDQ 几何 × 激进 scale 初始化”的互补性。建议加入 FOCUS/QUASAR 启发、但仍保持量化器小参数训练的两个机制：

1. **传播敏感度加权的细粒度 scale relaxation**：根据块响应传播价格分配 scale/rounding 自由度，让高传播风险通道拥有子块级修复能力；
2. **离散代码稳定性约束**：信赖域不再只约束连续 QDQ 距离，同时约束 code-flip saliency，避免 W2/W3 中相同距离引发完全不同的代码跃迁。

这两项直接源于仓库已经验证的结论和 W2 失败边界，比增加普通 on-policy 蒸馏更连贯。On-policy 只适合作为后续复杂推理增强项，不应替代当前量化几何主线。

### 路线 C：单独攻 W2，但需要换方法族

如果目标是最醒目的 SOTA 数字，应转向 W2。但从 LC-QAT、Bit-by-Bit、QUASAR 的结果看，W2 需要向量码本、渐进式 bit curriculum、saliency-aware reconstruction 或全权重 QAT。当前固定 QDQ-Trust 不能通过普通调参解决。继续 W2 前，应先提出“传播敏感度驱动的 codebook/bit allocation”或“code-flip trust region”，再做一次明确的因果实验，而不是继续种子或阈值消融。

## 7. 最终判断

当前实验“没有达到公开 SOTA”的判断是正确的。它已经证明方法在仓库同协议下有效，甚至是较强结果，但离公开 SOTA 还缺两个层面：

1. **比较层面**：缺少 FOCUS/QUASAR/高质量 VQ-QAT 所代表的强竞争线在等价设置下的比较；
2. **方法层面**：当前 W3 是有效的组合机制，但 W2 明确失败，尚未解决离散代码跃迁与传播敏感度的核心矛盾。

因此，论文现阶段应撤掉“SOTA”措辞，保留“强同预算结果”和“参数高效 Pareto 优势”。下一步最合理的创新不是转成 SODA 或普通 on-policy，而是在已经有效的 LOQ+QDQ 主线上加入传播敏感度的细粒度 scale relaxation 与 code-flip trust region，再用同协议强基线证明性能—成本前沿。

## 8. 资料来源

1. FOCUS: https://arxiv.org/html/2608.01847
2. QUASAR: https://arxiv.org/html/2608.13966
3. CAT-Q: https://arxiv.org/html/2606.26650
4. LC-QAT: https://arxiv.org/html/2606.10531
5. Bit-by-Bit: https://aclanthology.org/2026.acl-long.1020/
6. ReQAT: https://arxiv.org/html/2606.15682
7. 当前 W3 GPTQ 对照：`report/w3_gptq_strong_baseline_20260822-1813.md`
8. 当前 Qwen3-4B 六任务：`report/w3_six_task_paired_validation_20260822-185932.md`
9. 当前 Qwen3-8B 六任务：`report/qwen3_8b_w3_six_task_cross_scale_20260822-2138.md`
10. 当前 Llama-3-8B 因子实验：`report/llama3_8b_w3_factorial_cross_architecture_20260822-2127.md`
11. 当前 W2 失效边界：`report/w2_full_budget_failure_boundary_20260823-040114.md`
