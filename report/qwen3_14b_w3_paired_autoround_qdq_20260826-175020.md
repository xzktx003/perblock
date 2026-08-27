# Qwen3-14B W3A16/G128 配对实验：AutoRound 与本文候选

## 1. 实验目的

在完全一致的 Qwen3-14B、校准预算、量化格式、评测工具和部署态位宽下，对比 AutoRound 与本文当前的部署投影约束候选，检验已有方法能否直接扩展到 14B 模型。

## 2. 方法与公平性控制

两种方法均采用对称整数 W3A16、group size 128，使用 Pile-10k 的 128 条 2048-token 校准样本，每个 Transformer block 优化 200 次。AutoRound 使用标准 MSE 重构目标；本文候选增加中间层稳健重构、终端分布约束以及部署态 QDQ 位移预算，只训练舍入、裁剪与 scale 相关变量，不更新原始全精度权重。

两者均量化 280 个 Linear 矩阵，保持 `lm_head` 等非目标参数为 BF16。算法口径平均位宽均为 4.481737 bit/parameter，实际打包平均位宽均为 4.502705 bit/parameter，因此不存在用更高平均位宽换取精度的混杂因素。

## 3. 实验配置与步骤

- 模型：Qwen3-14B，14.7683B 参数，40 层。
- 硬件：单张 NVIDIA A100-SXM4-80GB。
- PPL：WikiText-2 raw test，sequence length 2048。
- 准确率：lm-eval-harness；ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande。
- 每种方法均先完成模型身份校验，再执行量化、保存部署态检查点、重新加载、完整 PPL 和六任务评测，最后审计实际位宽。

## 4. 实验结果

| 方法 | PPL↓ | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 六任务平均↑ | 实际平均位宽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoRound | **9.6736** | **58.2765** | 81.3973 | 75.9510 | 65.9422 | **78.4548** | **72.8493** | **72.1452** | 4.5027 |
| 本文当前候选 | 9.7960 | 57.4232 | 81.3973 | **76.1303** | **66.5826** | 78.0740 | 72.2968 | 71.9840 | 4.5027 |
| 候选相对 AutoRound | +1.2659% | -0.8532 pp | 0.0000 pp | +0.1792 pp | +0.6404 pp | -0.3808 pp | -0.5525 pp | -0.1612 pp | 0 |

量化阶段墙钟时间分别为 43 min 56 s（AutoRound）和 52 min 30 s（本文候选）；程序报告的峰值显存分别为 19.96 GB 和 20.42 GB。

## 5. 结果分析

当前候选在 HellaSwag 和 LAMBADA 上获得局部收益，但 PPL、ARC-C、PIQA、WinoGrande及宏平均均退化。这说明已有的统一 QDQ 位移预算不能直接视为跨规模单调有效的规则：14B 模型中，一部分局部重构改动改善语言建模相关决策，另一部分改动破坏常识与推理选择，最终总体收益为负。

该结果支持后续采用“以 AutoRound 为锚点、只接受经过独立验证的块级替换”的条件组合，而不支持把本文候选的全部 40 个块无条件写入最终模型。论文方法应把这种条件接受机制提升为核心算法约束，并报告空集回退保证：当候选块不能改善验证目标时，输出不得差于锚点。

## 6. 结论

当前全块候选在 Qwen3-14B 上没有超过 AutoRound，因而不能作为投稿中的 14B 正向主结果。下一步应验证部署态条件块选择能否从局部有益改动中组成优于锚点的模型；若验证集选择仍返回空集，则保留 AutoRound 性能作为安全回退，并将改进重点转向更有表达力、但仍受码空间信赖域约束的低秩舍入参数化。

## 7. 原始证据

- AutoRound：`code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/`
- 本文候选：`code/research_propagation/results/qwen3_14b_w3_qdq_full_128x2048_i200_20260825/`
- 两个目录均包含 `model_identity.json`、`run_protocol.json`、`wikitext2_ppl_full.json`、`six_tasks_full.json`、`effective_bitwidth.json` 和完整日志。
