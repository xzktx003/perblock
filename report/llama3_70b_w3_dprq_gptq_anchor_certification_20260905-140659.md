# Llama 3 70B W3 DPRQ-GPTQ 强锚点条件认证报告（2026-09-05 14:06）

## 1. 实验目的

检验全模型 DPRQ 候选在 Llama 3 70B 极端 W3 条件下失效后，是否仍存在能够安全迁移到强 GPTQ 锚点的局部量化块。核心问题不是“能否在验证集上找到更低 NLL”，而是“更低 NLL 的候选块能否同时保持强锚点的高置信决策”。实验还要验证空集回退机制：若没有块满足风险约束，最终部署模型应严格恢复 GPTQ 锚点，而不是输出退化候选。

## 2. 实验原理

设强 GPTQ 锚点为 $A$，DPRQ 全模型候选的第 $l$ 个量化块为 $C_l$。首先构造只把 $A$ 的第 $l$ 个块替换成 $C_l$ 的反事实模型，并在筛选集上计算：

1. 端到端语言建模 NLL；
2. 相对冻结锚点 top-2 决策的平均 margin violation；
3. 锚点高置信 token 上的 top-1 flip 数。

候选块只有在 NLL 至少下降 $10^{-5}$、平均 margin violation 增量不超过 0.01、且高置信 flip 增量不超过 8 时才进入认证短名单。随后在与筛选集不重叠的验证段上，分别按前向和反向顺序执行条件替换；认证要求 NLL 继续下降、margin violation 增量不超过 0.001、且高置信 flip 不增加。两个方向按认证 NLL 选择，若短名单或最终接受集为空，则返回 GPTQ 锚点原模型。

这一设计把“优化收益”和“决策风险”显式分开，避免仅凭某个验证切片的 NLL 改善覆盖大规模决策边界漂移。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta Llama 3 70B |
| 量化预算 | 对称整数 W3A16，group size 128 |
| 锚点 | GPTQModel 7.0.0，Pile 128×2048 校准 |
| 候选 | DPRQ/AutoRound 200 step，rounding/clipping/scale-only，冻结 FP 权重 |
| 筛选数据 | WikiText-2 validation，segments 0--7，共 16,376 个预测 token |
| 认证数据 | WikiText-2 validation，segments 8--31，共 49,128 个预测 token |
| 方向 | conditional forward / conditional reverse |
| 决策参考 | 冻结同位宽 GPTQ 锚点 top-2 logits |
| 温度/边界上限/脆弱阈值 | 0.65 / 4.0 / 1.0 |
| 最终 PPL | WikiText-2 test 全集，seqlen 2048，共 141 段、288,627 token |
| 下游任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测工具 | `evaluate_ppl.py`；lm-eval-harness 封装 `evaluate_six_tasks.py` |
| 推理运行时 | GPTQModel torch backend，BF16，batch size 1 |
| 硬件 | 单张 GPU（物理编号 2；进程内仅见 `cuda:0`） |

筛选、认证、测试三个阶段数据隔离；测试指标未参与任何块选择。实验没有进行种子消融。

## 4. 实验步骤

1. 加载强 GPTQ 锚点并缓存筛选段上的 top-2 决策参考。
2. 将 80 个 DPRQ 候选块逐一替换到固定锚点，计算独立反事实 NLL 与决策风险。
3. 仅将同时通过三项筛选门控的块送入不重叠认证集。
4. 在认证集上分别执行前向和反向条件贪心认证，按最终认证 NLL 选方向。
5. 根据认证清单原子合成标准 GPTQModel 检查点；空集时完整复制锚点。
6. 在测试集上运行完整 PPL 与六任务评测，并审计实际平均位宽。
7. 在最终模型通过 PPL、六任务完整性和位宽门后，删除中间 GPTQ 锚点与失败 DPRQ 候选检查点，仅保留最终模型和全部决策记录。

## 5. 筛选与认证结果

### 5.1 独立块筛选

| 统计量 | 结果 |
|---|---:|
| 被评估候选块 | 80 |
| 能降低筛选 NLL 的块 | 45 |
| 通过 margin 风险门的块 | 0 |
| 通过高置信 flip 门的块 | 1 |
| 同时通过全部门控的块 | 0 |
| 筛选耗时 | 1,990.29 s |

最显著的反例是 block 1：它把筛选 NLL 从 1.652191 降到 1.516466，绝对改善 0.135726；但同时产生 465 次高置信决策翻转，高置信 flip rate 达 3.9788%，平均 margin violation 达 0.482124。也就是说，“验证 NLL 大幅改善”与“保持强模型决策”并不等价。这正是单目标局部优化在极端 W3 下容易给出伪进步的直接证据。

### 5.2 独立认证

由于严格筛选短名单为空，前向和反向认证都没有可接受块：

| 方向 | 接受块 | 初始 NLL | 最终 NLL | 高置信 flip |
|---|---:|---:|---:|---:|
| conditional forward | 0 | 1.807327 | 1.807327 | 0 |
| conditional reverse | 0 | 1.807327 | 1.807327 | 0 |

最终选择前向方向只是确定性的字典序 tie-break；两个方向输出完全相同。合成清单显示替换张量数为 0，`empty_set_fallback=true`，最终模型严格等于 GPTQ 锚点。

## 6. 最终测试结果

| 指标 | DPRQ 条件认证模型 | 既有 GPTQ 正式结果 | 差值 |
|---|---:|---:|---:|
| WikiText-2 test PPL | 7.561885 | 7.561885 | 0.000000 |
| 六任务宏平均准确率 | 63.2895% | 63.2895% | 0.0000 pp |
| 算法平均位宽 | 3.508705 | 3.508705 | 0 |
| 实际打包平均位宽 | 3.534268 | 3.534268 | 0 |

六任务逐项结果：

| 任务 | 指标 | 分数 |
|---|---|---:|
| ARC-Challenge | acc_norm | 36.9454% |
| ARC-Easy | acc_norm | 59.2172% |
| HellaSwag | acc_norm | 72.5752% |
| LAMBADA-OpenAI | acc | 68.7173% |
| PIQA | acc | 72.9053% |
| WinoGrande | acc | 69.3765% |

完整六任务评测耗时 53,485.46 s；从筛选开始到最终清理完成的总墙钟时间为 56,611.89 s（约 15 h 43 min 32 s）。

## 7. 结论

本实验没有在 Llama 3 70B 上超过 GPTQ，因此不能将该结果表述为 70B 精度 SOTA。它验证的是更严格且可复现的安全结论：全模型 DPRQ 候选虽然把 AutoRound 的灾难性 PPL 从 6201.41 降到 169.21，但其任何单块都未同时通过预注册的 NLL 与决策风险门；认证器因此拒绝所有伪改善，并以相同的 3.5343 实际平均位宽无损回退到 PPL 7.5619 的强 GPTQ 模型。

这说明风险约束在 70B W3 上是必要但尚不足以产生额外收益的组件。论文应把该实验定位为“规模外推的安全边界/负结果”，而非主要 SOTA 证据；主要精度结论仍应建立在 Qwen3-14B、Qwen3-32B 和 Llama-3.1-8B 的同位宽 Pareto 结果上。

## 8. 检查点清理

最终模型通过完整 PPL、六任务和平均位宽门后，已不可恢复地删除：

- GPTQ 认证锚点：31,187,370,628 bytes；
- DPRQ 全模型候选：31,187,189,471 bytes。

共释放 62,374,560,099 bytes（约 58.09 GiB）。最终合成模型约 30 GiB，仍保留用于复核。

## 9. 结果文件

- 总协议：`code/research_propagation/results/llama3_70b_w3_dprq_gptq_anchor_certified_20260904-222500/run_protocol.json`
- 独立筛选：`code/research_propagation/results/llama3_70b_w3_dprq_gptq_anchor_certified_20260904-222500/screen.json`
- 双向认证：`certify_forward.json`、`certify_reverse.json`
- 合成清单：`composition.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- 位宽审计：`effective_bitwidth.json`
- 清理记录：`checkpoint_cleanup.json`
