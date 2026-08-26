# Qwen3-8B W3 全预算 AutoRound 完整实验报告

时间：2026-08-25 19:39:58 CST

## 1. 实验目的

为双锚条件量化方法建立 Qwen3-8B 的强同格式重构锚点。此前 8B 只完成 16×512、30-iteration 的小预算对照，不能代表当前 AutoRound 完整能力。本实验运行 128×2048、200 iterations 的 symmetric W3A16/G128 AutoRound，并完成 PPL-2048 与仓库规定六任务。

本实验不做种子消融，固定 seed 42；全流程严格单张可见 GPU、顺序运行。

## 2. 实验原理

AutoRound 冻结全精度模型权重，仅优化 rounding、clipping 与 scale，以块输出 MSE 选择部署态 W3 代码和尺度。该 checkpoint 将作为后续行为候选条件投影的重构锚点；任何新方法必须在相同冻结评测协议下与其比较。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-8B` |
| 量化 | symmetric integer W3A16，group size 128 |
| 校准 | Pile-10k，128×2048，200 iterations，batch size 8 |
| 随机种子 | 42（固定配置） |
| AutoRound 提交 | `84bdea4ab085e5eccfb35ce9c24441be19f580d3` |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 主指标 | ARC-C/ARC-E/HellaSwag 用 acc_norm；其余用 acc |
| 评测 | batch 8，bfloat16，lm-evaluation-harness 0.4.4 |
| GPU | 物理 GPU 0，A100-SXM4-80GB；仅一张可见 GPU |

## 4. 实验步骤

1. 固定源码提交、模型、校准预算与单 GPU 环境。
2. 对 36 个 decoder block 分别执行 200 iterations 的 AutoRound/MSE。
3. 导出标准 packed W3 checkpoint。
4. 在冻结 checkpoint 上运行完整 WikiText-2 test PPL。
5. 依次运行六项完整 lm-eval 任务并汇总宏平均。

## 5. 实验结果

| 指标 | 数值 |
|---|---:|
| WikiText-2 PPL↓ | **11.1840** |
| 六任务宏平均↑ | **68.9843%** |

| 任务 | 分数 |
|---|---:|
| ARC-Challenge acc_norm | 55.63% |
| ARC-Easy acc_norm | 81.31% |
| HellaSwag acc_norm | 70.97% |
| LAMBADA acc | 61.98% |
| PIQA acc | 75.73% |
| WinoGrande acc | 68.27% |

运行成本：量化 wall time 35 分 29.31 秒，峰值显存 33.05 GB，峰值主存 23.60 GB；PPL 评测 82.62 秒，六任务累计约 61.19 分钟，成功流程总计约 98 分钟。

## 6. 结论

Qwen3-8B 的完整预算锚点明显强于此前小预算 AutoRound，因此后续 8B 论文主表必须使用本结果。当前尚不能据此判断双锚方法能否跨规模成立；需要生成同预算 QDQ 行为候选，并在 test 未打开前执行前向/反向条件块选择。只有最终组合同时低于 11.1840 PPL、并超过 68.9843% 宏平均，才能复现 4B 的完整正结论。

## 7. 证据位置

- 运行脚本：`code/research_propagation/run_autoround_full_w3_model_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/`
- 运行协议：`run_protocol.json`
- 量化日志：`quantize.log`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- checkpoint：`model/`

终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
