# W3 GPTQ 强基线六任务验证报告

时间：2026-08-22 19:12:10 CST

## 实验目的

在已证明当前 LOQ+QDQ 超过仓库 AutoRound/MSE 后，进一步用同一模型、完全相同校准 token、W3G128 格式和相同六任务协议比较 GPTQModel 7.0，排除收益仅来自弱基线的可能性。

## 实验原理

GPTQ 使用近似二阶信息顺序量化权重，是比普通局部 MSE 更强的 PTQ 基线。公平比较要求 GPTQ 与当前方法使用同一批 token，而不是只使用相同数据集名称。为此，将 AutoRound 实际选择的 16×512 token windows 导出为 JSONL，并用 SHA256 固定其内容，再供 GPTQModel 7.0 使用。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 量化 | W3A16，symmetric，group size 128 |
| 校准 token | `pile10k_qwen3_4b_s42_16x512.jsonl` |
| token SHA256 | `bd6024707014f749293e30febfa7b554914555b9eb734a3d3d482c3bbfbbe51f` |
| GPTQ 配置 | `desc_act=true`，`true_sequential=true`，`static_groups=true`，damp=0.05，batch=2 |
| GPTQ 版本/加载 | GPTQModel 7.0.0，native TorchLinear backend |
| 当前方法 | Huber middle + terminal Band-RKL/FKL + sampled QDQ trust，budget 0.10 |
| 评测 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；batch 8，bfloat16 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| GPU | GPTQ 检查点生成物理 GPU 5；六任务评测物理 GPU 7，A100-SXM4-80GB |

## 实验步骤

1. 从 AutoRound sampler 导出 seed 42 的精确 token windows 并记录 SHA256。
2. 使用 GPTQModel 7.0 生成 packed W3 检查点。
3. 通过 GPTQModel 原生 TorchLinear 加载器运行完整 PPL2048，避免通用 Transformers/Optimum 版本不兼容路径。
4. 保持原生 loader wrapper 存活，通过 lm-evaluation-harness 逐任务评测并逐项落盘。
5. 用统一 primary metric 汇总 GPTQ、AutoRound/MSE 与当前方法。

## 实验结果

| 任务 | GPTQModel 7.0 | AutoRound/MSE | LOQ+QDQ | LOQ+QDQ 相对 GPTQ |
|---|---:|---:|---:|---:|
| ARC-Challenge | 46.93 | 49.49 | **52.22** | **+5.29** |
| ARC-Easy | 71.34 | 74.16 | **75.00** | **+3.66** |
| HellaSwag | 61.18 | 60.45 | **63.94** | **+2.76** |
| LAMBADA | 51.37 | 47.66 | **54.90** | **+3.53** |
| PIQA | 71.87 | 72.14 | **73.23** | **+1.36** |
| WinoGrande | 62.83 | 62.98 | **66.38** | **+3.55** |
| **宏平均** | **60.92** | **61.15** | **64.28** | **+3.36** |

LOQ+QDQ 相对 GPTQ 为 **6/0/0** 胜/平/负；相对 AutoRound/MSE 也为 6/0/0。

| 方法 | WikiText-2 PPL↓ | 相对 GPTQ |
|---|---:|---:|
| GPTQModel 7.0 | 12.9724 | 0.00% |
| AutoRound/MSE | 15.8988 | +22.56% |
| **LOQ+QDQ** | **12.2790** | **-5.35%** |

## 结论与边界

在完全相同校准 token 和 W3 格式下，当前方法同时超过 GPTQ 的 PPL 与全部六项准确率，因此当前正结果不能由“只选了弱 MSE 基线”解释。GPTQ 在 HellaSwag/LAMBADA 上超过 AutoRound/MSE，但仍被当前方法超过，说明 LOQ+QDQ 的收益覆盖不同基线各自擅长的任务。

本报告仍是 Qwen3-4B、seed 42 的下游表。它支持 W3 主结果，但不能替代 W4 正式预算、W2 AutoRound-Best、跨架构和更多 seed 的完整证据。

## 证据位置

- 三方法汇总：`code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/strong_baseline_summary.json`
- GPTQ raw：`code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/gptqmodel_v7_w3_s42.json`
- GPTQ 元数据：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/gptqmodel_v7_fixed_gpu5_s42/gptqmodel_v7_metadata.json`
- PPL：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/gptqmodel_v7_fixed_gpu5_s42/ppl_wikitext2_2048.json`
