# Qwen3-4B W3 全预算 AutoRound 完整实验报告

时间：2026-08-25 15:49:53 CST

## 1. 实验目的

现有论文将 QDQ-Trust 与仓库内 16×512、30 iterations 的 AutoRound/MSE 锚点比较。该比较能够检验同小预算改进，却不能回答当前方法是否超过 AutoRound 的标准完整预算。本实验按当前 AutoRound 推荐量级补充 128×2048、200 iterations 的 W3A16/G128 基线，并在同一冻结检查点上完成 WikiText-2 PPL-2048 与六项完整 lm-eval 任务。

本实验不进行随机种子消融，只使用固定 seed 42；量化和评测严格在一张可见 GPU 上顺序执行。

## 2. 实验原理

AutoRound 冻结原始全精度权重，仅优化每组权重的连续 rounding 与 clipping/scale 参数，以块输出 MSE 选择量化解。与此前小预算版本相比，本实验同时扩大三个预算维度：校准样本由 16 增至 128，序列长度由 512 增至 2048，优化步数由 30 增至 200。唯一校准 token 从 8,192 增至 262,144，名义 token-iteration 乘积从 245,760 增至 52,428,800。

量化格式保持 integer W3A16、group size 128、对称量化，因而与 QDQ-Trust 的部署格式一致。实验使用仓库当前固定的 AutoRound 源码提交，不使用 `enable_alg_ext`，对应标准 W3 AutoRound/MSE 路径。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 方法 | AutoRound/MSE，完整预算 |
| AutoRound 提交 | `84bdea4ab085e5eccfb35ce9c24441be19f580d3` |
| 校准集 | `NeelNanda/pile-10k` |
| 校准样本 | 128 |
| 校准序列长度 | 2048 |
| 优化步数 | 每块 200 iterations |
| 优化 batch | 8 |
| 随机种子 | 42（固定配置，不做种子消融） |
| 全精度权重 | 冻结；仅优化 rounding、clipping、scale |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 准确率任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 主指标 | ARC-C/ARC-E/HellaSwag 使用 acc_norm；其余使用 acc |
| 评测 batch/dtype | 8 / bfloat16 |
| 测试工具 | lm-evaluation-harness 0.4.4；仓库统一评测器 |
| GPU | 物理 GPU 0，NVIDIA A100-SXM4-80GB；仅一张可见 GPU |

## 4. 实验步骤

1. 检查目标结果目录不存在，避免覆盖历史证据。
2. 固定一张可见 GPU 和 AutoRound 源码提交，写入运行协议。
3. 使用 128×2048 校准样本，对 36 个 decoder block 分别优化 200 iterations。
4. 导出标准 AutoRound packed W3 checkpoint，并记录每个模型文件的 SHA-256。
5. 从冻结 checkpoint 运行完整 WikiText-2 raw test PPL-2048。
6. 依次运行六项完整 lm-eval 任务，每项结束后写入可恢复 JSON。
7. 将结果与此前同模型的 GPTQModel、LightCompress OmniQuant、QDQ-Trust 和 Bi-HCBA 冻结结果比较。

## 5. 实验结果

### 5.1 PPL 与六任务宏平均

| 方法 | 唯一校准 token | 每块 iterations/epochs | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|---:|
| 同 token GPTQModel 7.0 | 8,192 | 一次二阶求解 | 12.9724 | 60.92% |
| LightCompress OmniQuant | 262,144 | 20 epochs | 12.3398 | 63.49% |
| QDQ-Trust（小预算） | 8,192 | 30 | 12.2790 | 64.28% |
| QDQ-Trust + Bi-HCBA | 8,192 | 30 + 条件选择 | **11.9767** | 64.47% |
| **AutoRound/MSE（完整预算）** | **262,144** | **200** | 12.0977 | **65.13%** |

完整预算 AutoRound 相对小预算 QDQ-Trust：

- PPL 从 12.2790 降至 12.0977，改善 1.48%；
- 六任务宏平均从 64.28% 提升至 65.13%，提高 0.85 个百分点；
- 逐任务为 5 胜 1 负，唯一落后项为 WinoGrande（-0.48 个百分点）。

相对 QDQ-Trust + Bi-HCBA，完整预算 AutoRound 的 PPL 高 1.01%，但六任务宏平均高 0.66 个百分点。因此当前最强检查点在“语言模型 PPL”与“六任务平均能力”两个目标上发生分离。

### 5.2 六项任务明细

| 任务 | 完整预算 AutoRound | QDQ-Trust | 差值（百分点） | QDQ + Bi-HCBA | 差值（百分点） |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | **53.24%** | 52.22% | +1.02 | 52.05% | +1.19 |
| ARC-Easy | **76.89%** | 75.00% | +1.89 | 75.34% | +1.55 |
| HellaSwag | **64.65%** | 63.94% | +0.71 | 63.77% | +0.88 |
| LAMBADA | **56.05%** | 54.90% | +1.15 | **56.08%** | -0.03 |
| PIQA | **74.05%** | 73.23% | +0.82 | 73.67% | +0.38 |
| WinoGrande | 65.90% | **66.38%** | -0.48 | 65.90% | 0.00 |
| **宏平均** | **65.13%** | 64.28% | **+0.85** | 64.47% | **+0.66** |

### 5.3 运行成本

| 指标 | 数值 |
|---|---:|
| 量化 wall time | 28 分 03.44 秒 |
| 峰值 GPU 显存 | 28.37 GB |
| 峰值主存 | 10.83 GB（日志）/ 10.83 GiB 量级（`time -v`） |
| PPL 评测时间 | 48.39 秒 |
| 六任务累计时间 | 2,189.04 秒（约 36.48 分钟） |
| 完整成功流程 | 约 65.7 分钟 |
| packed checkpoint | 约 2.1 GB |

## 6. 结论与论文影响

该结果推翻了一个过强的旧表述：当前 QDQ-Trust **没有超过完整预算 AutoRound 的六任务宏平均，也没有超过其 PPL**。此前“超过 AutoRound”只能准确写成“在相同 8,192-token、30-iteration 小预算协议下超过 AutoRound/MSE”。V10 不得再将小预算 AutoRound 作为唯一 AutoRound 主基线，也不得把现有 QDQ-Trust 宣称为广义 W3 SOTA。

同时，这个结果指出了下一步最合理的创新与实验方向：把 QDQ-Trust 的传播/部署几何应用到与 AutoRound 相同的完整预算，而不是继续增加工程后处理模块。若完整预算 QDQ 仍不能超过 65.13%，则需要把方法目标从局部 terminal distribution 改为覆盖全深度的传播风险或任务无关决策保持；若能够超过，则论文主张应定位为“在相同完整预算下，部署几何约束改善 AutoRound 解”，而非“少量调参击败所有 PTQ”。

## 7. 结果与代码位置

- 运行脚本：`code/research_propagation/run_autoround_full_qwen3_4b_w3_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/`
- 运行协议及模型哈希：`run_protocol.json`
- 量化日志：`quantize.log`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- packed checkpoint：`model/`

本实验终端返回码为 0，`six_tasks_full.json` 中 `completed_tasks=6` 且 `complete=true`。
