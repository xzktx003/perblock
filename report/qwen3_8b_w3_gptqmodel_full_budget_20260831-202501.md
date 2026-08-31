# Qwen3-8B 完整预算 GPTQModel-v7 W3 正式实验报告

时间：2026-08-31 20:25:01 CST

## 1. 实验目的

补齐 Qwen3-8B 在完整校准预算下的 GPTQModel-v7 强基线，使 Qwen3-4B/8B/14B/32B 都具备 GPTQ、AutoRound、OmniQuant、DPRQ/TesseraQ 的同位宽邻域比较。实验使用与完整预算 AutoRound 相同的 Pile-10k 128×2048 校准 token，并统一运行 WikiText-2 PPL-2048、六项下游任务与物理 payload 位宽审计。

实验固定 seed 42，不做种子消融；量化和评测严格在单张可见 GPU 上顺序执行。

## 2. 实验原理

GPTQ 使用校准激活估计逐层二阶曲率，按 activation order 量化权重列，并把已量化列的误差传播到尚未量化的列。本实验使用 GPTQModel 7.0.0，启用 `desc_act`、`true_sequential` 和 `static_groups`，采用 symmetric integer W3A16、group size 128，非 Transformer Linear 参数保持 BF16。

为避免把“名义 W3”误当作“整模 3 bit”，实验分别统计算法位宽和 packed safetensors 中实际 tensor payload；所有主表比较使用实际平均位宽。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-8B，8.190735B 参数，36 个 block |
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
| 结果目录 | `code/research_propagation/results/qwen3_8b_w3_gptqmodel_full_128x2048_20260831-195202/` |

## 4. 实验步骤

1. 验证模型身份、8.190735B 参数规模、36 层结构和单 GPU 可见性。
2. 从 Pile-10k 固定导出 128 个长度 2048 的 token 窗口。
3. 使用 GPTQModel-v7 强配置逐层量化，保存原生 W3 packed checkpoint。
4. 从部署态 checkpoint 重新加载，完成 WikiText-2 raw test PPL-2048。
5. 顺序完成六项 lm-eval 任务，按仓库主指标计算宏平均。
6. 枚举原模型与 packed safetensors，审计算法位宽、物理位宽及格式开销。
7. 全部门禁通过后删除 GPTQ checkpoint，只保留日志和正式 JSON 证据。

## 5. 实验结果

### 5.1 同位宽邻域主结果

| 方法 | 实际平均 bit | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| **完整预算 GPTQModel-v7** | 5.107022 | 11.631895 | 64.8856% |
| OmniQuant | 5.101838 | 11.550866 | 66.1808% |
| AutoRound | 5.101838 | 11.184046 | **68.9843%** |
| TesseraQ + fixed-code deployment projection | 5.101838 | 11.290825 | 67.8124% |
| **DPRQ** | 5.101838 | **11.142900** | 68.9333% |

相对完整预算 GPTQModel-v7：

- OmniQuant 的 PPL 低 0.6966%，宏平均高 1.2952 个百分点；
- AutoRound 的 PPL 低 3.8502%，宏平均高 4.0987 个百分点；
- TesseraQ 的 PPL 低 2.9322%，宏平均高 2.9268 个百分点；
- DPRQ 的 PPL 低 4.2039%，宏平均高 4.0477 个百分点。

四种强优化方法均双指标支配 GPTQ；这一结论不是由更高存储预算换得。

逐任务结果：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 宏平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 50.2560% | 73.9057% | 69.8068% | 57.0347% | 74.5375% | 63.7727% | 64.8856% |

### 5.2 实际位宽

| 指标 | 数值 |
|---|---:|
| 逻辑参数量 | 8,190,735,360 |
| W3 量化参数占比 | 84.8003% |
| 算法平均位宽 | 5.081963 bit/parameter |
| 实际 packed payload | 4.869684 GiB |
| 实际平均位宽 | 5.107022 bit/parameter |
| GPTQ 格式/对齐开销 | 0.025060 bit/parameter |

GPTQ 的实际平均位宽仅比其余主方法高 0.005185 bit/parameter，即 0.1016%，可视为同一部署位宽邻域。Qwen3-8B 的整模平均位宽高于 4B/14B/32B，原因是未量化 embedding、lm_head 等 BF16 参数占比更高，而不是量化矩阵使用了高于 W3 的 code。

### 5.3 计算成本与清理

| 阶段 | 时间 |
|---|---:|
| GPTQ 量化与保存 | 924.87 秒 |
| PPL-2048 | 35.17 秒 |
| 六任务合计 | 925.78 秒 |
| 完整流程 | 1,930.75 秒（32.18 分钟） |

全部门禁通过后删除：

`/var/tmp/perblock_gptqmodel_checkpoints_20260831/qwen3_8b_w3_gptqmodel_full_128x2048_20260831-195202/model`

共释放 5,240,540,407 bytes，删除不可恢复；日志、评测 JSON、位宽审计和清理记录保存在项目 `code/` 目录。

## 6. 结果解释

Qwen3-8B 的完整预算 GPTQ 并未形成竞争前沿。与 4B 上 GPTQ 和 OmniQuant 各占一个指标不同，8B 上 GPTQ 被所有强优化基线双指标支配。这进一步说明论文不应把“超过 GPTQ”作为核心新颖性或最强性能主张：GPTQ 是必要的经典参照，但真正决定前沿的是 AutoRound、OmniQuant、DPRQ/TesseraQ 等可优化方法之间的比较。

对于本文方法，8B 结果也应诚实表述：TesseraQ 的固定码部署投影稳定修复约 96% 的部署网格失配，但最终质量没有超过 AutoRound/DPRQ。机制的跨规模稳定性与质量排序的规模依赖性需要在论文中分开论证。

## 7. 结论

Qwen3-8B 完整预算 GPTQ 正式基线已补齐。在实际 5.107022 bit/parameter 下，其 PPL 为 11.631895、六任务宏平均为 64.8856%，被同位宽邻域中的 OmniQuant、AutoRound、TesseraQ 和 DPRQ 全部双指标支配。至此，Qwen3-4B/8B/14B/32B 的完整 GPTQ 证据矩阵已经闭合；下一阶段应将这组结果整合成跨规模主表和 Pareto 图，再处理 Llama-3.1-70B。
