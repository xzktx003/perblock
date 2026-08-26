# Llama-3.1-8B W3 完整预算 AutoRound 基线报告

时间：2026-08-26 02:05:31 CST

## 1. 实验目的

建立 Llama-3.1-8B 上与 Qwen3-4B/8B 完全同预算、可直接比较的强 AutoRound 基线，用于检验后续 QDQ 与教师决策 Pareto 双锚投影是否具备跨架构有效性。本实验不是种子消融；固定 seed 42 只是确保数据与量化过程可复现。

## 2. 实验原理

AutoRound 在浮点权重冻结的前提下，通过可微舍入优化为每组权重学习离散量化舍入与范围，使块输出重构误差降低。这里使用仓库统一的对称整数 W3A16、group size 128，并采用完整校准预算，避免将小预算 AutoRound 当作弱基线。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 校准数据 | NeelNanda/pile-10k |
| 校准规模 | 128 samples × 2048 tokens |
| 优化步数 | 200 iterations |
| 校准 batch size | 8 |
| seed | 42（固定协议，不做 seed 消融） |
| AutoRound commit | `84bdea4`（完整 SHA 见 run_protocol.json） |
| PPL 测试 | WikiText-2 raw test，seqlength 2048 |
| 准确率测试 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| lm-eval batch size | 8 |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB |

## 4. 实验步骤

1. 在单 GPU 上加载 BF16 模型与 Pile-10k 校准数据。
2. 对 32 个 Transformer 块顺序执行完整预算 AutoRound W3 量化。
3. 保存标准量化模型，不引入额外推理模块。
4. 运行 WikiText-2 test PPL（seqlength 2048）。
5. 顺序运行六项完整 lm-eval，并计算宏平均。

## 5. 实验结果

### 5.1 WikiText-2 PPL

| 指标 | 结果 |
|---|---:|
| Test PPL↓ | **8.683538** |
| Mean NLL↓ | 2.161429 |
| Segments | 141 |
| Prediction tokens | 288,627 |

### 5.2 六任务准确率

| 任务 | 准确率↑ |
|---|---:|
| ARC-Challenge | 34.2150% |
| ARC-Easy | 57.6178% |
| HellaSwag | 73.6706% |
| LAMBADA | 69.0860% |
| PIQA | 70.1850% |
| WinoGrande | 71.4286% |
| **宏平均** | **62.7005%** |

六项任务均完整完成，`completed_tasks=6`、`complete=true`。

### 5.3 资源开销

| 项目 | 结果 |
|---|---:|
| 量化墙钟时间 | 32 分 23.82 秒 |
| 峰值 GPU 显存 | 33.53 GB |
| 峰值主存 RSS | 24,444,380 KB |

## 6. 结论

该实验建立了 Llama-3.1-8B W3A16/G128 的完整预算 AutoRound 强基线：PPL 8.6835、六任务宏平均 62.7005%。后续方法必须在相同模型、格式、校准规模和完整评测上比较；如果只优于历史小预算结果，不能声称超过 AutoRound。

## 7. 证据位置

- 运行脚本：`code/research_propagation/run_autoround_full_w3_model_20260825.sh`
- 结果目录：`code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/`
- 协议：`run_protocol.json`
- 量化日志：`quantize.log`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

实验终端返回码为 0。
