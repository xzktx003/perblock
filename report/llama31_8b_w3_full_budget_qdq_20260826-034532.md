# Llama-3.1-8B W3 完整预算 QDQ 实验报告

时间：2026-08-26 03:45:32 CST

## 1. 实验目的

在与完整预算 AutoRound 完全相同的 Llama-3.1-8B、W3A16/G128、校准数据和优化预算下，检验仓库原有 QDQ 行为目标与部署可行域投影是否能改善下游任务能力，并判断该现象能否从 Qwen 跨架构迁移到 Llama。

本实验不做种子消融，不扫描任务相关超参数；固定 seed 42 与 10% QDQ 位移预算是既有方法协议。

## 2. 实验原理

完整预算 AutoRound 主要最小化局部块重构误差，而 QDQ 在相同可训练范围内引入中间层稳健误差、终端分布风险与初始化缩放，并把优化后的候选量化器投影回锚点归一化的部署位移可行域。其目的不是单纯追求更小的局部 MSE，而是在保持标准 W3A16 表示与零额外推理开销的前提下，重排有限的量化自由度以维护模型行为。

QDQ 投影使用如下约束思想：若候选量化器相对部署锚点的归一化位移超过预算 $\rho=0.10$，则沿锚点—候选连线收缩，使最终离散量化状态回到可部署信赖域。只有舍入、clipping 与 scale 相关量化自由度被优化，原始浮点权重保持冻结。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 校准数据 | NeelNanda/pile-10k |
| 校准规模 | 128 samples × 2048 tokens |
| 优化步数 | 200 iterations |
| 校准 batch size | 8 |
| seed | 42（固定协议） |
| 方法模式 | LOQ + algorithm extensions |
| 部署约束 | anchor-error-normalized post-QDQ displacement |
| QDQ 位移预算 | 0.10 |
| 投影估计 | weight metric，4096 weights/layer，16 grid steps |
| PPL 测试 | WikiText-2 raw test，seqlength 2048 |
| 准确率测试 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB |

## 4. 实验步骤

1. 使用与 AutoRound 基线一致的 Pile-10k 校准样本和完整优化预算。
2. 对 32 个 Transformer 块顺序优化行为风险量化目标。
3. 在每次候选更新后检查 QDQ 位移并执行部署可行域投影。
4. 保存标准 W3A16 模型，不引入适配器或额外推理计算。
5. 运行 WikiText-2 test PPL 与六项完整 lm-eval。

## 5. 投影统计

| 指标 | 结果 |
|---|---:|
| QDQ 检查次数 | 44,800 |
| 实际投影次数 | 29,073 |
| 投影率 | 64.8951% |
| 候选平均位移比 | 0.107402 |
| 投影后平均位移比 | 0.092883 |
| 平均收缩系数 $\alpha$ | 0.909580 |
| 抽样权重总数 | 183,500,800 |
| 不支持模块数 | 0 |

这些统计说明结果不是“所有候选都被裁成同一个固定值”：约 35.1% 的检查无需投影，其余候选按实际超预算程度连续收缩；投影后平均位移落入 0.10 可行域。

## 6. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| 完整预算 AutoRound | **8.683538** | 62.7005% |
| **完整预算 QDQ** | 8.728217 | **66.0910%** |
| 差值 | +0.044679（+0.515%） | **+3.3905 pp** |

QDQ 的 PPL 略逊于 AutoRound，但下游宏平均提高 3.39 个百分点，显示低 PPL 与多任务能力并非同一个量化目标。

| 任务 | AutoRound | QDQ | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | 34.22% | **42.15%** | **+7.94** |
| ARC-Easy | 57.62% | **66.29%** | **+8.67** |
| HellaSwag | 73.67% | **74.88%** | **+1.20** |
| LAMBADA | **69.09%** | 68.27% | -0.82 |
| PIQA | 70.18% | **75.19%** | **+5.01** |
| WinoGrande | **71.43%** | 69.77% | -1.66 |
| **宏平均** | 62.70% | **66.09%** | **+3.39** |

QDQ 在四项任务上胜出，尤其显著恢复 ARC-C、ARC-E 和 PIQA；AutoRound 在 LAMBADA 与 WinoGrande 更好。这一互补结构与 Qwen3-8B 上观察到的“重构锚点与行为候选各有优势”一致，但在 Llama-3.1-8B 上行为候选的宏平均优势更大。

## 7. 资源开销

| 项目 | 结果 |
|---|---:|
| 量化墙钟时间 | 37 分 08.95 秒 |
| 峰值 GPU 显存 | 32.78 GB |
| 峰值主存 RSS | 17,879,348 KB |

作为参考，同预算 AutoRound 量化耗时 32 分 23.82 秒、峰值显存 33.53 GB。QDQ 的量化时间增加约 14.0%，部署后模型格式与推理开销不变。

## 8. 结论与论文含义

这是当前最强的跨架构正结果之一：在 Llama-3.1-8B W3A16/G128 上，QDQ 相对完整预算 AutoRound 将六任务宏平均提高 3.39 个百分点，且四项任务胜出；代价是 WikiText-2 PPL 恶化 0.515%。因此合理的论文结论不是“QDQ 全面支配 AutoRound”，而是：

> 局部重构最优量化器与下游行为最优量化器位于不同区域；QDQ 能在固定部署格式内显著恢复多任务能力，但需要反事实组合来同时保留 AutoRound 的语言建模优势。

下一阶段将使用已冻结的 FP 教师决策 Pareto 规则，在两个父模型之间寻找无需训练、零推理开销的安全组合。该选择器若能保持 QDQ 的任务优势并恢复 AutoRound 的 PPL，将构成比单一 QDQ 更完整的方法贡献。

## 9. 证据位置

- 运行脚本：`code/research_propagation/run_qdq_full_w3_model_20260825.sh`
- 结果目录：`code/research_propagation/results/llama31_8b_w3_qdq_full_128x2048_i200_20260825/`
- 协议：`run_protocol.json`
- 完整方法与投影统计：`model/exp_config.json`
- 量化日志：`quantize.log`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

实验终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
