# Qwen3-8B W3 全预算 QDQ 行为候选完整报告

时间：2026-08-25 21:25:31 CST

## 1. 实验目的

在与 Qwen3-8B 完整预算 AutoRound 强锚点相同的 128×2048、200-iteration 协议下生成 QDQ-Trust 行为候选，检验行为目标与部署几何能否直接胜出，以及两类父解是否具有可供条件组合利用的互补任务结构。

固定 seed 42，不做种子消融；量化、PPL 与六任务严格单卡顺序运行。

## 2. 实验原理

候选冻结全精度权重，只更新 rounding、clipping、scale。中间块用 Huber 响应重构，末块用 Band-RKL/FKL；每次更新后将 post-QDQ 位移限制在 RTN 锚点误差归一化预算 0.10 内。初始化采用 activation-imatrix scale search 与 WrapperV2。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-8B` |
| 格式 | symmetric integer W3A16，group size 128 |
| 校准 | Pile-10k，128×2048，200 iterations，batch 8 |
| QDQ | budget 0.10，每层 4,096 个确定性样本，16 网格步 |
| 学习率 | middle 0.005，last 0.0025，cosine |
| 可训练范围 | rounding、clipping、scale；原始权重冻结 |
| PPL | WikiText-2 raw test，sequence length 2048 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，A100-SXM4-80GB；单卡顺序 |

## 4. 实验步骤

1. 运行完整预算 QDQ-Trust 并导出 packed W3 checkpoint。
2. 审计训练范围和 50,400 次 QDQ 检查。
3. 在冻结 checkpoint 上运行完整 PPL-2048。
4. 顺序运行六项完整 lm-eval 任务。
5. 与同预算 AutoRound 强锚点逐项比较。

## 5. 实验结果

| 方法 | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| 完整预算 AutoRound | **11.1840** | **68.9843%** |
| 完整预算 QDQ 候选 | 11.5489 | 68.1979% |

| 任务 | AutoRound | QDQ | QDQ 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | **55.63%** | 53.58% | -2.05 |
| ARC-Easy | **81.31%** | 77.48% | -3.83 |
| HellaSwag | **70.97%** | 70.60% | -0.37 |
| LAMBADA | 61.98% | **63.24%** | +1.26 |
| PIQA | 75.73% | **75.84%** | +0.11 |
| WinoGrande | 68.27% | **68.43%** | +0.16 |
| **宏平均** | **68.98%** | 68.20% | -0.79 |

QDQ 候选整体不如强锚点，PPL 退化 3.26%，宏平均下降 0.79 个百分点；但它在 LAMBADA、PIQA、WinoGrande 三项更高，表现出与 4B 相似的结构化互补。

QDQ 检查 50,400 次，投影 34,281 次，投影率 68.02%；平均候选位移比 0.10950，投影后 0.09250，平均线段系数 0.89722。量化耗时 40 分 56.63 秒，峰值显存 31.76 GB，峰值主存 16.83 GB。

## 6. 结论

完整 QDQ 不能作为 Qwen3-8B 的独立 SOTA 方法；继续简单增加预算没有意义。不过其三项任务优势和不同块目标为双锚条件组合提供了必要前提。下一步必须在 test 未打开的 held-out validation 上执行前向/反向条件块选择；若组合不能同时超过 11.1840 PPL 与 68.9843% 宏平均，则 4B 的双锚正结果不能声称跨规模成立。

## 7. 证据位置

- 运行脚本：`code/research_propagation/run_qdq_full_w3_model_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_8b_w3_qdq_full_128x2048_i200_20260825/`
- 协议：`run_protocol.json`
- 审计：`model/exp_config.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
