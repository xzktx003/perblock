# Qwen3-4B 完整预算 GPTQModel-v7 W3 正式实验报告

时间：2026-08-31 19:50:11 CST

## 1. 实验目的

补齐 Qwen3-4B 在完整校准预算下的经典二阶 GPTQ 强基线。此前 GPTQ 只使用 16×512（8,192 token）校准窗口，明显少于 AutoRound 的 128×2048 完整预算，不能判断差距来自方法还是校准数据。本实验将 GPTQ 扩展到相同的 128×2048 Pile-10k 校准预算，并在保存后的 packed checkpoint 上完成 WikiText-2 PPL-2048、六任务和实际平均位宽审计。

本实验固定 seed 42，仅定义唯一配置，不做种子消融；量化与评测全程只暴露一张 GPU。

## 2. 实验原理

GPTQ 使用校准激活构造逐层近似 Hessian，并在顺序量化权重列时将当前量化误差补偿到尚未量化的列。本实验采用 GPTQModel 7.0.0 的强配置：`desc_act=true`、`true_sequential=true`、`static_groups=true`，将 Transformer Linear 量化为 symmetric integer W3A16、group size 128，非量化参数保持 BF16。

公平性不只由名义 W3 判断。实验同时计算两种整模位宽：算法口径包含 W3 code、FP16 group scale 和 BF16 残差参数；物理口径直接枚举 packed safetensors 中各 dtype 的 tensor payload。主表使用后者。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507，4.022468B 参数，36 个 block |
| 方法 | GPTQModel 7.0.0 |
| 量化 | symmetric integer W3A16，group size 128 |
| GPTQ 强配置 | activation order、true sequential、static groups |
| 校准集 | NeelNanda/Pile-10k |
| 校准预算 | 128×2048，batch size 2，seed 42 |
| 全精度权重 | 冻结 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 主指标 | ARC-C/ARC-E/HellaSwag 使用 acc_norm；其余使用 acc |
| 评测 | GPTQModel torch backend，BF16，batch size 8 |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 1 |
| 运行入口 | `code/research_propagation/run_gptqmodel_full_w3_model_20260826.sh` |
| 结果目录 | `code/research_propagation/results/qwen3_4b_w3_gptqmodel_full_128x2048_20260831-192605/` |

## 4. 实验步骤

1. 验证模型身份、参数规模、层数和单 GPU 可见性。
2. 从 Pile-10k 固定导出 128 个长度 2048 的 token 窗口。
3. 使用 GPTQModel-v7 强配置逐层量化并保存原生 W3 packed checkpoint。
4. 从该 checkpoint 重新加载，在 WikiText-2 raw test 上评测 PPL-2048。
5. 顺序完成六项 lm-eval 任务并计算宏平均。
6. 枚举原模型和 packed safetensors，审计算法位宽、物理 payload 位宽及格式开销。
7. PPL、六任务和位宽门禁全部通过后，删除中间 checkpoint。

## 5. 实验结果

### 5.1 PPL 与六任务

| 方法 | 实际平均 bit | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| 旧 GPTQModel-v7（8,192 token） | 未重新审计 | 12.972352 | 60.9200% |
| **完整预算 GPTQModel-v7** | **4.399382** | **12.456693** | **63.8044%** |
| OmniQuant | 4.391757 | 12.339796 | 63.4865% |
| AutoRound | 4.391757 | 12.097689 | 65.1302% |
| TesseraQ + fixed-code deployment projection | 4.391757 | 12.110977 | 65.4357% |
| DPRQ | 4.391757 | **11.687254** | **65.4501%** |

完整预算相对旧 GPTQ 将 PPL 降低 3.9751%，六任务宏平均提高 2.8844 个百分点，说明旧 GPTQ 确实低估了该基线。与此同时：

- AutoRound 相对完整预算 GPTQ 的 PPL 低 2.8820%，宏平均高 1.3258 个百分点；
- TesseraQ 相对完整预算 GPTQ 的 PPL 低 2.7754%，宏平均高 1.6313 个百分点；
- DPRQ 相对完整预算 GPTQ 的 PPL 低 6.1768%，宏平均高 1.6457 个百分点；
- OmniQuant 的 PPL 低 0.9384%，但宏平均低 0.3179 个百分点，两者构成 Pareto，而非相互支配。

逐任务结果为：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 宏平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 52.7304% | 75.5051% | 62.4178% | 55.8898% | 72.9053% | 63.3781% | 63.8044% |

### 5.2 实际位宽

| 指标 | 数值 |
|---|---:|
| 逻辑参数量 | 4,022,468,096 |
| W3 量化参数占比 | 90.3255% |
| 算法平均位宽 | 4.370587 bit/parameter |
| 实际 packed payload | 2.060129 GiB |
| 实际平均位宽 | 4.399382 bit/parameter |
| GPTQ 格式/对齐开销 | 0.028795 bit/parameter |

完整预算 GPTQ 的实际位宽只比 AutoRound/TesseraQ/DPRQ 高 0.007625 bit/parameter，即 0.1736%，属于同一部署位宽邻域。其质量差距不能用更低存储预算解释。

### 5.3 计算成本与清理

| 阶段 | 时间 |
|---|---:|
| GPTQ 量化与保存 | 571.21 秒 |
| PPL-2048 | 23.01 秒 |
| 六任务合计 | 714.13 秒 |
| 完整流程 | 1,355.36 秒（22.59 分钟） |

全部门禁通过后删除中间 checkpoint：

`/var/tmp/perblock_gptqmodel_checkpoints_20260831/qwen3_4b_w3_gptqmodel_full_128x2048_20260831-192605/model`

共释放 2,223,707,511 bytes，删除不可恢复。原始日志、配置、评测 JSON、位宽审计和清理记录仍保存在项目 `code/` 目录。

## 6. 结果解释

完整校准预算显著增强了 GPTQ，因此论文不能继续引用旧的 8K-token 数字作为唯一 GPTQ 基线。不过，即使给足相同校准 token，GPTQ 仍被 AutoRound、TesseraQ 和 DPRQ 双指标支配。该结果排除了“本文优势仅来自把完整预算优化方法与欠预算 GPTQ 比较”的解释。

本实验也说明主张应分层：GPTQ 是必要的经典二阶基线，但在 Qwen3-4B W3 的本地同协议赛道上，它不是经验上界；强结论仍需主要面对 AutoRound、DPRQ 和可学习量化方法。由于 OmniQuant 与 GPTQ 各占一个指标优势，论文主表必须同时报告 PPL 和任务宏平均，不能只挑单指标。

## 7. 结论

Qwen3-4B 完整预算 GPTQ 正式基线已补齐。在实际 4.399382 bit/parameter 下，它显著超过旧的欠预算 GPTQ，但仍不及 AutoRound、TesseraQ 和 DPRQ。下一步以完全相同协议补齐 Qwen3-8B，之后 Qwen3 四规模的 GPTQ—AutoRound—OmniQuant—DPRQ/TesseraQ 主比较矩阵才完整。
