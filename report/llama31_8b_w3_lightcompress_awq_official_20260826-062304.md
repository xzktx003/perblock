# Llama-3.1-8B W3 LightCompress AWQ 公开配方完整实验报告

时间：2026-08-26 06:23:04 CST

## 1. 实验目的

使用公开 LightCompress AWQ 实现与其推荐 Pileval 校准配方，在 Llama-3.1-8B W3A16/G128 上建立比 GPTQ 更强的直接基线，并检验当前 FP 决策 Pareto 双锚投影是否已达到任务准确率前沿。

本实验不做种子消融。AWQ 使用其方法标准校准协议，而不是强行改成主方法的 Pile-10k/2048 配方；因此它属于“公开推荐配方”比较，校准 token 预算与主方法不同，需在表中明确标注。

## 2. 实验原理

AWQ 根据校准激活识别显著权重通道，通过等价缩放变换降低关键权重的量化误差，并搜索权重 clipping 范围。实验使用 scale transform v2、对称 clipping 与对称 W3/G128。最终保存已合并变换的 fake-quant checkpoint，重新以标准 Transformers 加载评测，没有额外适配器或推理模块。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 实现 | ModelTC/LightCompress |
| 固定提交 | `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 量化格式 | symmetric W3A16，group size 128 |
| 校准数据 | Pileval |
| 校准规模 | 128×512 tokens |
| 校准预处理 | `pileval_awq` |
| seed | 42（固定协议） |
| AWQ 变换 | trans v2 |
| clipping | enabled，symmetric |
| PPL | WikiText-2 raw test，seqlength 2048 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB |

## 4. 兼容性与可审计性

LightCompress 固定提交包含大量多模态可选导入，与当前精简文本环境不兼容。实验在独立临时 worktree 中应用项目内保存的最小兼容补丁，只保留 Llama/PPL 文本导入，并为 Transformers 5 的 Tensor decoder-layer 输出增加兼容处理。补丁不修改 AWQ 算法。

运行 manifest 记录：

| 项目 | 结果 |
|---|---|
| checkout dirty | true（仅上述项目补丁） |
| diff SHA256 | `48240b959a6f0453dfbd29b82e13aa06250fa6864583f479b0bc1a6ceb3ebf2a` |
| visible GPU count | 1 |
| LightCompress 返回码 | 0 |
| LightCompress 量化/保存阶段耗时 | 1174.55 秒 |

32 个 Transformer 块均有 start/end transform 记录，checkpoint 保存日志为 `save model done`。

## 5. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| GPTQModel-v7（配对预算） | 13.989945 | 54.5020% |
| 完整预算 AutoRound | 8.683538 | 62.7005% |
| 完整预算 QDQ | 8.728217 | 66.0910% |
| **FP 决策 Pareto 双锚投影** | **8.524114** | 65.7535% |
| **LightCompress AWQ（公开配方）** | 10.461734 | **67.2529%** |

AWQ 的宏平均比双锚投影高 1.4994 个百分点，因此当前方法不能声称六任务准确率 SOTA。另一方面，双锚投影的 PPL 比 AWQ 低 18.521%，形成显著不同的质量点。

| 任务 | AWQ | Pareto 双锚投影 | 差值（双锚−AWQ，pp） |
|---|---:|---:|---:|
| ARC-Challenge | **46.59%** | 39.08% | -7.51 |
| ARC-Easy | **71.17%** | 65.28% | -5.89 |
| HellaSwag | 72.33% | **74.94%** | +2.61 |
| LAMBADA | 65.67% | **69.12%** | +3.45 |
| PIQA | **77.20%** | 74.76% | -2.45 |
| WinoGrande | 70.56% | **71.35%** | +0.79 |
| **宏平均** | **67.25%** | 65.75% | **-1.50** |

两者各胜三项：AWQ 在 ARC-C、ARC-E、PIQA 更强；双锚投影在 HellaSwag、LAMBADA、WinoGrande 更强。该结构与 PPL 差异说明目前不是单一“谁全面更好”，而是明显的 Pareto 前沿。

## 6. 结论与后续方法方向

AWQ 是当前任务准确率最强的已运行直接基线，必须进入主表。现阶段可严格成立的赛道结论是：

> 在 Test PPL < 9 的高语言建模保真约束下，FP 决策 Pareto 双锚投影以 65.75% 宏平均优于 AutoRound 的 62.70%，而 AWQ 虽达到 67.25%，PPL 为 10.46、未满足该约束。

但“PPL<9 赛道最好”目前只限已运行方法，尚不能写成领域 SOTA。方法上，AWQ 不应只作为被比较对象：其 ARC/PIQA 优势表明 activation-aware 缩放提供了第三类互补量化状态。合理的下一步是把 AWQ 纳入多源反事实候选，并用冻结的 NLL/教师安全门筛选，而不是针对 AWQ 结果调阈值。

## 7. 证据位置

- 源配置：`code/public_baselines/lightcompress_awq_llama31_8b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_awq_llama31_8b_w3_20260826.sh`
- 审计 runner：`code/public_baselines/run_lightcompress_baseline.py`
- Llama/Transformers 兼容补丁：`code/public_baselines/lightcompress_llama_text_only_transformers5.patch`
- 结果目录：`code/public_baselines/results/lightcompress_awq_llama31_8b_w3_official_20260826/`
- 外置 checkpoint：`/var/tmp/perblock_lightcompress_checkpoints/awq_llama31_8b_w3_official_20260826/fake_quant_model`
- 运行 manifest：`run_manifest.json`
- 冻结配置：`resolved_config.yml`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

端到端终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
