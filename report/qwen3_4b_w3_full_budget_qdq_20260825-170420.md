# Qwen3-4B W3 全预算 QDQ-Trust 完整实验报告

时间：2026-08-25 17:04:20 CST

## 1. 实验目的

完整预算 AutoRound 在 Qwen3-4B W3A16/G128 上取得 12.0977 PPL 和 65.13% 六任务宏平均，超过此前仅使用 8,192 校准 token、30 iterations 的 QDQ-Trust。本实验将 QDQ-Trust 扩展到与强 AutoRound 完全相同的 128×2048、200-iteration 预算，检验当前方法是否能够通过增加训练预算追上或超过完整预算 AutoRound。

本实验不做种子消融，只使用固定 seed 42；量化、PPL 与六任务严格在单张可见 GPU 上顺序运行。

## 2. 实验原理

QDQ-Trust 冻结全部全精度权重，只优化 rounding、clipping 和 scale。中间块使用 Huber 响应重构，末块使用 Band-RKL/FKL 词表分布目标；每次量化器更新后，计算候选部署态反量化权重相对 RTN 锚点的抽样归一化位移，并把超过 0.10 预算的更新沿锚点—候选线段投影回可行域。

本次保留 `enable_alg_ext`，实际贡献为 activation-imatrix scale initialization 与 AutoRound WrapperV2；其扩展损失被 QDQ runner 的路由目标覆盖。完整预算 AutoRound 对照则使用标准初始化与 hidden-state MSE。因此本实验是“当前完整方法配方对强标准 AutoRound”的质量比较；它具有相同数据、格式和总预算，但不是只改变单一组件的因果消融。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 校准集 | `NeelNanda/pile-10k` |
| 校准预算 | 128 samples × 2048 tokens，200 iterations，batch size 8 |
| 随机种子 | 42（固定配置，不做种子消融） |
| 中间块目标 | Huber response reconstruction |
| 末块目标 | Band-RKL/FKL，temperature 0.65，top-k 64 |
| 初始化/包装 | activation-imatrix scale search + WrapperV2 |
| 部署约束 | post-QDQ weight displacement，budget 0.10 |
| QDQ 抽样 | 每层 4,096 个确定性哈希分层样本，16 个线段网格步 |
| 学习率 | 中间块 0.005；末块 0.0025；cosine scheduler |
| 可训练范围 | rounding、clipping、scale；原始权重冻结 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测 | batch size 8，bfloat16，lm-evaluation-harness 0.4.4 |
| AutoRound 提交 | `84bdea4ab085e5eccfb35ce9c24441be19f580d3` |
| GPU | 物理 GPU 0，NVIDIA A100-SXM4-80GB；仅一张可见 GPU |

## 4. 实验步骤

1. 写入固定运行协议，并确认结果目录不存在。
2. 使用完整校准预算运行 QDQ-Trust，逐块量化 36 个 decoder block。
3. 审计基础参数冻结、优化器成员与 QDQ 投影统计。
4. 导出 packed W3 checkpoint，并记录模型文件 SHA-256。
5. 从冻结 checkpoint 运行完整 WikiText-2 test PPL-2048。
6. 顺序运行六项完整 lm-eval 任务并生成可恢复结果。
7. 与同预算 AutoRound、原小预算 QDQ-Trust 及 Bi-HCBA 比较。

## 5. 实验结果

### 5.1 主要指标

| 方法 | 校准 token | iterations | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|---:|
| QDQ-Trust（小预算） | 8,192 | 30 | **12.2790** | 64.28% |
| QDQ-Trust + Bi-HCBA | 8,192 | 30 | **11.9767** | 64.47% |
| **QDQ-Trust（完整预算）** | **262,144** | **200** | 12.6550 | 64.32% |
| **AutoRound/MSE（完整预算）** | **262,144** | **200** | **12.0977** | **65.13%** |

完整预算 QDQ 相对完整预算 AutoRound：

- PPL 高 0.5573，即退化 4.61%；
- 六任务宏平均低 0.81 个百分点；
- 六项任务全部落后，形成 0/0/6 胜/平/负。

增加预算并未改善 QDQ：相对小预算 QDQ，PPL 从 12.2790 恶化至 12.6550，六任务宏平均仅从 64.28% 变化到 64.32%。这说明当前方法不是数据或 iterations 不足，而是长优化下目标与几何的组合存在结构性限制。

### 5.2 六项任务明细

| 任务 | 完整预算 AutoRound | 完整预算 QDQ | QDQ 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | **53.24%** | 51.45% | -1.79 |
| ARC-Easy | **76.89%** | 75.80% | -1.09 |
| HellaSwag | **64.65%** | 63.75% | -0.90 |
| LAMBADA | **56.05%** | 55.29% | -0.76 |
| PIQA | **74.05%** | 73.83% | -0.22 |
| WinoGrande | **65.90%** | 65.82% | -0.08 |
| **宏平均** | **65.13%** | 64.32% | **-0.81** |

### 5.3 投影与训练范围审计

| 指标 | 数值 |
|---|---:|
| QDQ 检查次数 | 50,400 |
| QDQ 投影次数 | 33,789 |
| 投影率 | 67.04% |
| 平均候选位移比 | 0.10890 |
| 平均投影后位移比 | 0.09258 |
| 平均线段系数 | 0.90457 |
| 抽样权重总数 | 206,438,400 |
| 不支持模块 | 0 |
| 原始参数可训练违规 | 0 |
| 优化器与原始参数重叠 | 0 |

约束确实频繁激活，但平均线段系数仍为 0.905，不能简单解释为“绝大多数更新被完全截断”。更准确的判断是：固定 RTN 锚点与 0.10 全程位移预算限制了最终可达区域，同时纯末块行为目标没有继承完整 MSE 解在全深度累积形成的优势。

### 5.4 运行成本

| 指标 | 数值 |
|---|---:|
| 量化 wall time | 33 分 13.45 秒 |
| 峰值 GPU 显存 | 27.56 GB |
| 峰值主存 | 10.87 GB |
| PPL 评测 | 48.53 秒 |
| 六任务评测 | 约 36.68 分钟 |
| 完整流程 | 约 71 分钟 |

## 6. 方法诊断与下一步

该负结果说明“从 RTN 锚点直接用行为目标搜索，再用固定 QDQ 球约束”适合小预算修复，但不是完整预算下的最优策略。强 AutoRound 的优势来自长期块重构；当前 QDQ 在整个优化过程中始终围绕较弱的 RTN 锚点，无法把强 MSE 解作为起点。继续调 seed、简单放宽预算或再增加后处理模块，不构成有说服力的方法创新。

下一步应转向**重构约束下的消费者梯度投影或两阶段 proximal continuation**：先保留完整 MSE 的下降方向，再只允许与重构不冲突的行为梯度进入量化参数空间；部署信赖域用于限制离散 QDQ 跳变，而不替代重构目标。仓库已经实现参数空间梯度锥投影，下一项正式实验应在相同完整预算下验证 `projected consumer + reconstruction + QDQ`，这是方法机制变化，不是随机种子或纯超参数消融。

## 7. 证据位置

- 运行脚本：`code/research_propagation/run_qdq_full_qwen3_4b_w3_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_4b_w3_qdq_full_128x2048_i200_20260825/`
- 协议与模型哈希：`run_protocol.json`
- 方法与投影审计：`model/exp_config.json`
- 量化日志：`quantize.log`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

终端返回码为 0；六任务结果记录 `completed_tasks=6`、`complete=true`。
