# Llama-3.1-8B W3 完整配对 GPTQModel-v7 基线报告

时间：2026-08-26 05:46:01 CST

## 1. 实验目的

在与仓库方法相同的 Llama-3.1-8B、对称整数 W3A16、group size 128、Pile-10k 128×2048 校准窗口和完整评测协议下，建立 GPTQModel-v7 的直接运行基线。该实验用于避免只与 AutoRound 比较；不做种子消融。

## 2. 实验原理

GPTQ 使用校准激活估计每层 Hessian/二阶敏感度，并按列顺序量化权重、传播并补偿量化误差。实验启用 activation order、true sequential 和 static group，使配置对应 GPTQModel 的标准强模式；所有线性层量化为对称 W3、group size 128，lm_head 保持浮点。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 工具 | GPTQModel 7.0.0 |
| 量化格式 | symmetric W3A16，group size 128 |
| GPTQ 配置 | desc_act=true，true_sequential=true，static_groups=true |
| Hessian damp | 0.05（GPTQModel 默认记录值） |
| 校准数据 | NeelNanda/pile-10k |
| 校准窗口 | 128×2048，seed 42 |
| 校准 SHA256 | `4fe56b00906f9f9e7f376e3a130c5cae6758ae054c81311e1683cde98901e20c` |
| 量化 batch size | 2 |
| PPL | WikiText-2 raw test，seqlength 2048 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 加载后端 | GPTQModel torch backend |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB |

## 4. 实验步骤

1. 通过 AutoRound 数据接口导出与主方法协议一致的 128 个 Pile token 窗口。
2. 使用 GPTQModel 对 32 层顺序执行 GPTQ；每个模块均记录二阶量化损失。
3. 保存 GPTQ 原生打包模型，并用 GPTQModel torch backend 重新加载。
4. 运行 WikiText-2 test PPL 与完整六项 lm-eval。

## 5. 完整结果

| 方法 | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| GPTQModel-v7 | 13.989945 | 54.5020% |
| 完整预算 AutoRound | 8.683538 | 62.7005% |
| 完整预算 QDQ | 8.728217 | 66.0910% |
| **FP 决策 Pareto 双锚投影** | **8.524114** | **65.7535%** |

| 任务 | GPTQModel-v7 | Pareto 双锚投影 |
|---|---:|---:|
| ARC-Challenge | 32.17% | **39.08%** |
| ARC-Easy | 55.93% | **65.28%** |
| HellaSwag | 62.09% | **74.94%** |
| LAMBADA | 44.96% | **69.12%** |
| PIQA | 68.72% | **74.76%** |
| WinoGrande | 63.14% | **71.35%** |
| **宏平均** | 54.50% | **65.75%** |

双锚投影相对本次 GPTQModel 运行将 PPL 降低 39.07%，六任务宏平均提高 11.25 个百分点。

## 6. 资源与完整性核查

| 项目 | 结果 |
|---|---:|
| GPTQ 量化墙钟时间 | 14 分 20.67 秒 |
| 峰值主存 RSS | 6,586,136 KB |
| GPTQ 模块日志 | 32 层、所有线性子模块均有量化记录 |
| 六任务完成状态 | `completed_tasks=6`，`complete=true` |

量化日志没有模块失败、NaN 或异常回退报告；保存配置明确记录 `bits=3`、`group_size=128`、`sym=true`、`format=gptq`。PPL 与任务均由原生 GPTQModel loader 重新加载打包 checkpoint 后测得，不是伪量化内存模型。

GPTQModel 给出“建议校准样本多于 256”的警告，因为本研究为所有方法固定 128 个校准窗口以保证预算公平；该警告是本基线的限制，应在论文中披露。不能把本结果外推为 GPTQ 在更大校准集或其他实现下的最好成绩。

## 7. 结论与主表使用规则

本次运行是配置透明、协议配对的直接基线，可以进入“相同 128×2048 预算”的主表。但论文表述必须限定为“超过本研究配对的 GPTQModel-v7 实现”，不能据此声称超过所有 GPTQ 变体。由于 GPTQ 在 W3 下明显退化，仍需补 AWQ、OmniQuant 和 TesseraQ 等更强低比特基线后再判断领域 SOTA。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_gptqmodel_full_w3_model_20260826.sh`
- 校准导出：`code/research_propagation/export_autoround_calibration.py`
- GPTQ 量化器：`code/research_propagation/quantize_gptqmodel_v7_baseline.py`
- 结果目录：`code/research_propagation/results/llama31_8b_w3_gptqmodel_full_128x2048_20260826/`
- 运行协议：`run_protocol.json`
- GPTQ 元数据：`model/gptqmodel_v7_metadata.json`
- 保存配置：`model/quantize_config.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

实验终端返回码为 0。
