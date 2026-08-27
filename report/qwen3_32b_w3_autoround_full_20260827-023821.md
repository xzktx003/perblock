# Qwen3-32B AutoRound W3A16/G128 正式基线实验报告

## 1. 实验目的

建立 Qwen3-32B 在统一 W3A16/G128 协议下的 AutoRound 正式锚点，为本文方法的 32B 扩展、同有效平均位宽比较和跨规模趋势分析提供可复现基准。

## 2. 实验原理

AutoRound 通过校准数据优化量化舍入与范围参数，以逐块输出重构误差为目标，冻结原始全精度权重。本实验采用对称整数 3-bit Linear 权重、group size 128，激活保持 BF16。所有结果由保存后的部署态检查点重新加载后计算。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-32B，32,762,122,240 个存储参数 |
| 架构 | 64 层，hidden size 5120，intermediate size 25600 |
| 量化格式 | symmetric W3A16，group size 128 |
| 校准集 | NeelNanda/pile-10k，128×2048 |
| 优化 | 200 iterations/block，batch size 2，seed 42 |
| PPL | WikiText-2 raw test，sequence length 2048 |
| 准确率 | lm-eval-harness；ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 准确率 batch size | 8 |
| 硬件 | 单张 NVIDIA A100-SXM4-80GB，低显存模式 |

模型身份预检通过：实际 32.7621B 参数落在标签允许的 24B--40B 区间内。

## 4. 实验步骤

1. 从 safetensors 元数据校验模型参数规模和架构签名。
2. 固定 128×2048 Pile 校准集，对 64 个 Transformer block 执行 AutoRound。
3. 保存对称 W3/G128 部署态检查点。
4. 完整计算 WikiText-2 test PPL（sequence length 2048）。
5. 逐项完成六个零样本任务并计算宏平均。
6. 基于参考模型结构和实际打包张量审计端到端平均位宽。

## 5. 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 PPL↓ | **8.569966** |
| ARC-Challenge (`acc_norm`) | 60.9215% |
| ARC-Easy (`acc_norm`) | 82.9966% |
| HellaSwag (`acc_norm`) | 80.4720% |
| LAMBADA (`acc`) | 63.5358% |
| PIQA (`acc`) | 80.7399% |
| WinoGrande (`acc`) | 73.6385% |
| 六任务宏平均↑ | **73.7174%** |

六项任务均完整执行；`completed_tasks=6` 且 `complete=true`。

## 6. 位宽与资源

| 项目 | 结果 |
|---|---:|
| 被量化参数占比 | 95.2491% |
| 算法口径有效平均位宽 | 3.736681 bit/parameter |
| 实际打包平均位宽 | 3.759005 bit/parameter |
| 实际打包 payload | 14.3369 GiB |
| 量化调优时间 | 4014.35 s |
| 量化命令墙钟时间 | 1 h 07 min 19 s |
| 程序报告峰值显存 | 20.24 GB |
| 峰值主存 | 52,158,992 KB |
| 量化与完整评测总墙钟 | 18,940.48 s（约 5 h 16 min） |

32B 模型中，被量化 Linear 权重占总参数比例高于 14B，因此虽然两者都是名义 W3，32B 的端到端平均位宽为 3.7590 bit，明显低于 14B 的 4.5027 bit。这再次说明跨模型比较必须报告实际平均位宽，而不能只写 W3。

## 7. 结论

Qwen3-32B AutoRound 锚点达到 PPL 8.5700、六任务宏平均 73.7174%，实际打包平均位宽 3.7590 bit/parameter。后续 32B 本文方法只有在相同校准预算和接近 3.759 bit 的条件下获得更低 PPL或更高准确率，才构成公平改进。

## 8. 原始证据

- 结果目录：`code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20260825/`
- 身份预检：`model_identity.json`
- 协议：`run_protocol.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- 位宽：`effective_bitwidth.json`
- 量化日志：`quantize.log`
