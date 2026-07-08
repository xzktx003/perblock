# Per-Block 量化损失研究可信度与 ICLR 投稿评估

本文整理对飞书文档《Per-Block量化的损失函数设计（domain偏移）》和本地 `auto-round` 研究代码、实验报告的只读分析结论。

## 一句话结论

这项研究有真实价值，也有若干扎实发现，尤其是 naive RKL 失败、Band-RKL 修复、末层分布对齐这些部分。但按当前证据和实现状态，**不建议直接按 ICLR main conference 论文投稿**。

更准确的判断是：

| 判断项 | 结论 | 置信度 |
|---|---|---|
| 研究问题是否有价值 | 有价值。Per-block PTQ 在 calibration domain shift 下确实是实际问题 | 高 |
| Band-RKL / LOQ 方向是否合理 | 合理。Band-RKL 修正 naive RKL 的数学问题，LOQ 的接口分层思想也成立 | 中高 |
| LALW+ALS 当前 claim 是否站得住 | 不完全站得住。尤其 LALW 机制存在实现层面的关键疑点 | 中高 |
| 当前结果是否足够 ICLR main | 不够。更像内部研究报告、workshop、arXiv 初稿或专利材料 | 高 |
| 补强后是否有机会 | 有机会，但需要先修掉 LALW 机制问题，并补多模型、多 seed、多 baseline 实验 | 中 |

## 已经比较靠谱的部分

### 1. 问题设定是有意义的

飞书文档聚焦的是大模型 W4A16 per-block 量化：每个 Transformer block 单独优化 rounding 参数，前面已量化 block 的输出继续级联到后续 block。这个设定贴近 AutoRound / OmniQuant 这类后训练量化范式。

研究问题是：传统 hidden-state MSE 只约束中间表示几何，不直接约束最终 token 分布；当 calibration data 与测试域存在语言或任务偏移时，固定 MSE 目标可能鲁棒性不足。

这个问题本身是合理的，也有工程价值。

### 2. Naive RKL 失败与 Band-RKL 修复比较扎实

本地报告 `research_rkd/research_0605/report.md` 记录了完整实验：

- Naive-RKL 的 top-K KL 没有重归一化，严格来说不是 simplex 上的 KL。
- 训练中出现负 loss，违反 KL 非负性。
- 下游任务出现严重崩溃。
- Band-RKL 用 FP top-K + tail bucket 构造 K+1 维 band distribution，再归一化后计算 `KL(q||p)`，修正了这个问题。

关键结果：

| 方法 | 10 任务均值 | GSM8K | BBH | 相对 W4-MSE |
|---|---:|---:|---:|---:|
| W4-MSE | 0.6718 | 0.8848 | 0.7807 | baseline |
| Naive-RKL | 0.4005 | 0.0227 | 0.0003 | -0.2713 |
| Band-RKL | 0.6625 | 0.8848 | 0.7521 | -0.0093 |
| Band-RKL rel-p | 0.6636 | 0.8779 | 0.7655 | -0.0082 |
| MSE+Band-RKL | 0.6658 | 0.8643 | 0.7710 | -0.0060 |

这说明：

1. 直接把未合法化的 distribution loss 用到 per-block PTQ 会失败。
2. Band-RKL 至少能把崩溃目标修复到接近 MSE 的水平。
3. 这部分可以作为论文中比较强的诊断贡献。

### 3. LOQ 的接口分层思想是合理的

飞书文档和本地研究主线都强调：中间层没有真实词表输出接口，强行对所有中间层施加 logits KL 属于反事实监督；末层才真正贴近 token distribution。

因此 LOQ 的基本设计是：

- 中间层：hidden-state alignment，使用 MSE 或 Huber。
- 末层：Band-RKL + forward KL，直接对齐 token distribution。

这个思想是合理的。它把“哪些层适合 distribution loss”这个问题讲清楚了，比“全网络统一 KL”更站得住。

## 当前最严重风险：LALW 可能是 no-op

这是我认为当前最需要先处理的问题。

`research_rkd/research_0612/scripts/quantize_adaptive.py` 中，LALW 的实现方式是把中间层 hidden loss 乘以 `alpha_weight`：

```python
if not is_last and adaptive_mode in ("lalw", "lalw_als"):
    layer_info = lalw_weights.get(block_name, {})
    loss_weight = layer_info.get("alpha_weight", 1.0)

return hidden_loss * loss_weight
```

但 AutoRound 默认优化器是 SignSGD：

```python
def _get_optimizer(self, optimizer: Any):
    return SignSGD
```

SignSGD 的核心更新是：

```python
param.add_(torch.sign(d_p), alpha=-lr)
```

同时 CLI 默认 momentum 是 0：

```python
--momentum default=0
```

这意味着：**如果只是把单个 block 的 loss 乘以一个正标量，梯度方向不会变，`torch.sign(gradient)` 也不会变。**

在默认 SignSGD + momentum=0 的情况下，LALW 的正数 loss 权重理论上不会改变每步更新方向。换句话说，当前 LALW 机制很可能并没有真正改变优化轨迹。

这会直接威胁论文核心 claim：

> LALW 通过层自适应 loss 权重提升量化鲁棒性。

如果 reviewer 发现这一点，会质疑：

1. LALW 的实验提升到底来自哪里？
2. 是否是随机性、脚本差异、baseline 不一致或评测噪声？
3. `LALW` 与 `alpha=1` 是否会得到相同 checkpoint？
4. 若使用 SignSGD，为什么 loss scalar 能产生机制性效果？

因此，在修复或解释这个问题之前，不建议把 LALW 作为 ICLR 论文核心贡献。

## 当前实验结果的支持与限制

### 1. 0612 主结果支持“方向值得继续”

`research_rkd/research_0612/report.md` 中，Qwen3-8B、W4A16、三种 calibration setting、7 个标准任务的结果如下：

| 校准集 | W4-MSE | LOQ | LALW+ALS | 观察 |
|---|---:|---:|---:|---|
| Pile-10k | 0.6457 | 0.6406 | 0.6461 | LALW+ALS 只比 MSE 高 0.0004 |
| Arabic | 0.6383 | 0.6336 | 0.6450 | LALW+ALS 比 MSE 高 0.0067 |
| GSM8K | 0.6443 | 0.6480 | 0.6466 | LALW+ALS 不如 LOQ |

这些结果说明：

- Arabic calibration shift 下，LALW+ALS 有比较明显的整体改善。
- Pile 域内改善很小。
- GSM8K setting 下，LOQ 反而更强。

所以不能写成“LALW+ALS 全场景最优”。更稳的说法是：LALW+ALS 在部分 domain shift setting 下改善较明显，但整体优势仍需更大规模验证。

### 2. 困难任务上有亮点

0612 还扩展了 DROP、IFEval、HumanEval Plus：

| Setting | 任务 | W4-MSE gap | LALW+ALS gap | 观察 |
|---|---|---:|---:|---|
| Pile | DROP | +6.0% | -17.6% | LALW+ALS 超过 FP |
| Arabic | DROP | +21.7% | +6.6% | 明显缓解 Arabic shift |
| GSM8K | DROP | +14.3% | +8.4% | 有缓解 |
| Pile | HumanEval Plus | +14.3% | -1.0% | LALW+ALS 接近或超过 FP |
| Arabic | HumanEval Plus | +11.2% | -4.1% | LALW+ALS 超过 FP |
| GSM8K | HumanEval Plus | +7.1% | -3.1% | LALW+ALS 超过 FP |

这些是目前最有吸引力的结果，尤其是 HumanEval Plus 和 DROP。

但它们也有风险：

1. 单模型、单 seed，不足以排除评测方差。
2. 量化模型超过 FP 需要谨慎解释，可能是评测噪声或 benchmark variance。
3. IFEval 报告自己也承认波动大，不适合作为可靠量化退化指标。

### 3. 0626 后续结果说明故事还没完全收敛

`research_rkd/research_0626/results/_comparison.md` 中，SimSelect-LOQ 后续实验显示：

- Pile 标准任务：LALW+ALS mean 0.6461，SimSelect 0.6447。
- Arabic 标准任务：LALW+ALS 0.6450，SimSelect 0.6426。
- GSM8K 标准任务：LALW+ALS 0.6466，SimSelect 0.6474。
- 困难任务中，SimSelect 在 IFEval 某些 setting 更好，但 HumanEval Plus 不稳定。

这说明当前方法族还在探索阶段，不宜过早包装成单一最终算法。

## 当前 ICLR 投稿风险

### 风险 1：核心机制 attribution 不稳

LALW 如果在 SignSGD 下是 no-op，那么“层自适应损失权重”的贡献解释就不成立。

这是最高优先级问题。

### 风险 2：实验规模不足

当前核心证据主要来自 Qwen3-8B。ICLR 量化论文通常需要更广泛验证：

- 多模型族：Qwen、LLaMA、Mistral 等。
- 多规模：4B / 7B / 8B / 14B / 32B。
- 多 bit-width：W4、W3、W2。
- 多 group size：128、64、32。
- 多 calibration size：32、128、512。

只在 Qwen3-8B 上成立，不足以支撑强 claim。

### 风险 3：baseline 不够强

目前主要对比：

- W4-MSE
- LOQ
- Band-RKL variants
- 内部 AutoRound 变体

ICLR 需要更强外部 baseline：

- AutoRound official recipe
- GPTQ
- AWQ
- OmniQuant
- SmoothQuant / QuaRot / SpinQuant 类相关方法，视 setting 而定
- 近期 low-bit LLM PTQ / QAT 方法

并且必须保证相同 calibration budget、相同 bit-width、相同 eval suite。

### 风险 4：统计显著性不足

很多标准任务提升只有 0.1% 到 0.7% mean。单 seed 不够。

至少需要：

- 3 个 calibration seeds。
- 报告 mean/std。
- 做 paired bootstrap 或 per-task significance。
- 对 HumanEval Plus / DROP 这种高波动任务尤其要重复。

### 风险 5：domain shift 定义还需要系统化

当前有：

- Pile-10k：域内通用英文。
- Arabic：跨语言 calibration。
- GSM8K：数学 calibration。

这是好的起点，但 ICLR 需要更严谨地定义 shift：

- language shift
- math shift
- code shift
- instruction shift
- long-context shift
- dialogue shift
- knowledge-domain shift

还要避免 “GSM8K calibration + GSM8K eval” 被质疑为同域调参。

## 建议的论文主线

不要把论文主 claim 写成：

> LALW+ALS 是全场景最优 per-block quantization loss。

这个 claim 当前太危险。

更稳的主线是：

> Blockwise LLM quantization losses are fragile under calibration shift; output-space distribution alignment must be interface-aware, and heavy-tail-aware layer selection improves robustness when implemented as optimizer-effective adaptation.

可以拆成三类贡献：

1. **诊断贡献**：naive distribution loss 在 blockwise PTQ 中为什么崩，Band-RKL 如何修复非法 KL。
2. **接口贡献**：中间层不应强行做词表 KL，末层或近输出层才适合 distribution alignment。
3. **自适应贡献**：用 heavy-tail 统计做 ALS，或者把 LALW 改成真正对 SignSGD 生效的 layer-wise LR / optimizer adaptation。

目前我更看好：

- Band-RKL
- LOQ
- ALS
- 经过修复后的 layer-wise LR 版 LALW

暂时不建议把“loss scalar 版 LALW”作为核心贡献。

## 必须先做的验证

### 1. LALW no-op sanity check

同一 seed 下跑：

| 实验 | 目的 |
|---|---|
| LOQ / adaptive_mode=none | 固定 Huber + 末层 Band-RKL baseline |
| LALW with all alpha=1 | 检查 LALW 代码路径本身是否引入差异 |
| LALW with current alpha | 检查 alpha 是否真的改变结果 |

如果 SignSGD + momentum=0，理论上 `alpha=1` 与 current alpha 应该几乎一致。

如果不一致，需要解释差异来源，例如：

- 是否启用了 momentum？
- 是否用了 Adam？
- 是否 best-loss selection 因 loss scale 改变而影响 early stopping？
- 是否脚本或 baseline checkpoint 不一致？
- 是否存在浮点非确定性？

### 2. 把 LALW 改成 layer-wise learning rate

当前 LALW 是：

```text
loss_l = alpha_l * hidden_loss_l
```

建议改成：

```text
lr_l = base_lr * f(alpha_l)
```

因为 SignSGD 对梯度幅值不敏感，但对 learning rate 敏感。

这会让“层难度越高，优化步长越大/预算越高”的机制真实生效。

### 3. 多 seed 复现

至少跑：

- calibration seed = 3
- Pile / Arabic / GSM8K 三个 calibration setting
- W4-MSE、LOQ、ALS、LALW+ALS

报告 mean/std。

### 4. 多模型验证

最低建议：

- Qwen3-4B
- Qwen3-8B
- Qwen3-14B
- 一个非 Qwen 模型族，例如 LLaMA / Mistral

如果算力不够，优先做：

1. Qwen3-4B 快速 sweep。
2. Qwen3-8B 完整主表。
3. 一个非 Qwen 7B/8B 模型验证泛化。

### 5. 强 baseline 对比

至少补：

- AutoRound official setting
- GPTQ
- AWQ
- OmniQuant

并保证：

- 相同 W4A16 / group size
- 相同 calibration samples
- 相同 eval harness
- 相同 model checkpoint

## 当前评分

| 维度 | 当前分数 / 10 | 说明 |
|---|---:|---|
| 问题重要性 | 8 | calibration shift + PTQ 很实际 |
| 方法新颖性 | 6 | LOQ/ALS 有想法，但 LALW 机制需修 |
| 理论严谨性 | 5 | Band-RKL 合法性清楚；LALW 归因有漏洞 |
| 实验可信度 | 5 | 有多任务，但单模型、单 seed、baseline 不足 |
| ICLR main readiness | 3.5 | 现在直接投很容易被拒 |
| 补强后潜力 | 6.5-7 | 如果机制修复且多模型验证，可能有竞争力 |

## 最终建议

这项研究不是“假的”，也不是没有价值。它有几个值得保留的真实发现：

1. Naive RKL 在 per-block PTQ 中会因为非法 top-K KL 崩溃。
2. Band-RKL 能修复 distribution loss 的数学定义问题。
3. 中间层与末层应使用不同类型的对齐目标。
4. Calibration domain shift 下，部分任务尤其 HumanEval Plus / DROP 对 loss design 很敏感。
5. Heavy-tail / kurtosis 作为 layer-level signal 值得继续研究。

但当前版本最不稳的是：

1. LALW 在默认 SignSGD 下可能不生效。
2. 实验主要集中在 Qwen3-8B。
3. 标准任务提升小，缺少统计显著性。
4. baseline 和 artifact 还不够 ICLR main 标准。

因此建议路线是：

1. 先做 LALW no-op 验证。
2. 若 no-op 成立，把 LALW 改成 layer-wise LR 或 optimizer-effective adaptation。
3. 把主 claim 从“全场景最优”改成“interface-aware distribution alignment + heavy-tail-aware adaptive selection improves robustness under calibration shift”。
4. 补多模型、多 seed、多 baseline 后，再考虑 ICLR main。

当前更适合：

- 内部技术报告
- 专利材料
- arXiv 初稿
- ICLR / NeurIPS workshop

补强后再冲 ICLR main 会更稳。
