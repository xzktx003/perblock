# Qwen3-8B W3 六任务跨规模验证报告

## 实验目的

验证在 Qwen3-4B 上得到的 LOQ+QDQ 方法能否扩展到 Qwen3-8B，并检查 WikiText-2 PPL 改善是否能够转化为仓库规定的六项零样本任务准确率，而不是只改善单一语言建模代理指标。

## 实验原理

仓库基线使用标准 AutoRound 隐状态 MSE。候选方法冻结全部 FP 权重，只优化 rounding、clipping 和 scale；中间块使用 Huber 响应重构，末块使用冻结 norm/LM head 上的词表分布 Band-RKL/FKL，并在每次更新后施加锚点误差归一化的 post-QDQ 部署权重位移约束。两臂使用相同校准 token、迭代数、seed 和评测协议。

## 实验配置

- 模型：Qwen3-8B
- 量化：W3A16，group size 128
- 校准数据：Pile-10k，16 samples × 512 tokens
- 量化优化：30 iterations，batch size 2，seed 42，deterministic CUDA
- 候选 QDQ budget：0.10，weight metric，hash-stratified sampler
- PPL：WikiText-2，sequence length 2048
- 准确率工具：`lm_eval`
- 任务：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande
- 任务指标：ARC-C/ARC-E/HellaSwag 使用 normalized accuracy，其余使用 accuracy
- 评测 batch size：8
- GPU：A100 80GB

## 实验步骤

1. 用完全相同的校准协议分别生成标准 MSE 和 LOQ+QDQ checkpoint。
2. 独立计算 WikiText-2 PPL，sequence length 固定为 2048。
3. 使用原生加载后的量化模型逐任务运行六项完整测试集；每完成一项即原子更新结果 JSON，避免长任务中断丢失已完成结果。
4. 使用统一汇总器读取事前规定的 primary metric，计算逐任务配对差值、macro average 和胜/平/负计数。

## 实验结果

### WikiText-2 PPL

| 方法 | PPL | 相对仓库 MSE |
|---|---:|---:|
| 仓库 MSE | 14.4936 | — |
| LOQ+QDQ | **11.5097** | **-20.59%** |

### 六任务准确率

| 任务 | 仓库 MSE | LOQ+QDQ | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | 50.94% | **51.79%** | **+0.85** |
| ARC-Easy | **79.04%** | 75.88% | -3.16 |
| HellaSwag | 67.08% | **70.44%** | **+3.37** |
| LAMBADA | 52.38% | **62.06%** | **+9.68** |
| PIQA | 74.32% | **75.24%** | **+0.92** |
| WinoGrande | 67.88% | **69.53%** | **+1.66** |
| Macro average | 65.27% | **67.49%** | **+2.22** |

配对计数为 **5 胜 / 0 平 / 1 负**。PPL 与 macro accuracy 同向改善，排除了“只优化 WikiText-2 而整体任务能力下降”的简单解释；最大正增益来自 LAMBADA，最大负增益来自 ARC-Easy。

## 结论与限制

该结果把 Qwen 架构内的证据从 4B 扩展到 8B：相同低成本配方同时带来 20.59% PPL 改善和 2.22 个百分点六任务 macro 改善。它支持路由分布目标与 QDQ 部署信赖域在模型规模上可扩展，但不支持“每个任务必然改善”的强说法。ARC-Easy 的下降必须保留为真实限制；跨架构结论仍需等待 Llama-3-8B 六任务完成。

## 结果文件

- `code/research_propagation/results/qwen3_8b_w3_s42_20260822/loq_qdq_hash_d010_gpu0_s42/ppl_wikitext2_2048.json`
- `code/research_propagation/results/qwen3_8b_w3_s42_20260822/mse_standard_gpu0_s42/ppl_wikitext2_2048.json`
- `code/research_propagation/results/six_task_qwen3_8b_w3_s42_20260822/loq_qdq_qwen3_8b_w3_s42.json`
- `code/research_propagation/results/six_task_qwen3_8b_w3_s42_20260822/mse_standard_qwen3_8b_w3_s42.json`
- `code/research_propagation/results/six_task_qwen3_8b_w3_s42_20260822/paired_summary.json`
