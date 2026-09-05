# Llama 3 70B W3 GPTQ 锚点重建实验报告（2026-09-04 22:20）

## 1. 实验目的

为 DPRQ 的“强锚点—候选块”条件风险认证重建一个可加载、可逐块替换且与正式 GPTQ 对照完全同预算的 Llama 3 70B 检查点。该实验不重新声称一组测试集结果，而是验证：后续认证使用的锚点遵守既定量化协议、能够被标准 GPTQModel 运行时加载，并具有正确的实际平均位宽。

## 2. 实验原理

局部量化优化在极端 W3 条件下可能降低层内重构误差，却破坏端到端语言建模质量。因此后续方法不以失败的全模型候选为起点，而以已经通过完整评测的 GPTQ W3 模型作为部署锚点，只接受在独立验证集上同时改善 NLL 且满足决策风险约束的候选块。为避免锚点差异成为混杂因素，本次使用与既有正式 GPTQ 实验相同的校准数据、量化超参数和标准打包格式重新生成锚点。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/llama3-70b-hf`（Meta Llama 3 70B） |
| 方法 | GPTQModel 7.0.0 |
| 权重/激活 | W3A16，对称整数权重量化 |
| 分组大小 | 128 |
| GPTQ 设置 | `desc_act=true`、`true_sequential=true`、`static_groups=true` |
| 校准集 | NeelNanda/pile-10k |
| 校准样本 | 128 条，每条 2048 token，batch size 1 |
| 校准种子 | 42（固定协议，不做种子消融） |
| 校准文件 SHA-256 | `4fe56b00906f9f9e7f376e3a130c5cae6758ae054c81311e1683cde98901e20c` |
| 快速加载验证 | WikiText-2 validation，第 1 个 2048-token 段 |
| PPL 工具 | `evaluate_ppl.py`，GPTQModel/torch 后端，BF16 |
| 平均位宽工具 | `audit_effective_bitwidth.py`，同时统计算法位宽和 safetensors 载荷位宽 |
| 硬件 | 单张 GPU（物理编号 2；进程内仅见 `cuda:0`） |

## 4. 实验步骤

1. 校验模型身份、GPU 可见性及磁盘空间。
2. 固化 Pile 128×2048 校准样本并记录内容哈希。
3. 使用 GPTQModel 7.0.0 逐层执行对称 W3/G128 GPTQ，并导出标准 8-shard safetensors 检查点。
4. 使用标准 GPTQModel torch 后端加载打包检查点，在 WikiText-2 validation 上运行单段快速验证。
5. 基于原始 FP 模型参数量与打包张量载荷分别审计算法平均位宽和实际平均位宽。
6. 保留该检查点，供后续独立筛选、条件认证与最终模型合成；量化期间的磁盘 offload 临时文件在打包成功后删除。

## 5. 实验结果

| 指标 | 结果 |
|---|---:|
| 量化状态 | 成功，退出码 0 |
| GPTQ 量化矩阵数 | 560 |
| 量化参数占比 | 97.0198% |
| 算法平均位宽 | 3.508705 bit/param |
| 实际打包平均位宽 | 3.534268 bit/param |
| 打包相对算法开销 | 0.025563 bit/param |
| 检查点张量载荷 | 29.0288 GiB |
| WikiText-2 validation 单段 PPL | 4.018055 |
| 量化墙钟时间 | 4:21:31 |
| 量化峰值主机内存 | 13,701,088 KiB |
| 检查点状态 | 保留，约 30 GiB |

单段 validation PPL 只是一项加载与数值通路 sanity check，不能替代完整测试集评价。相同正式配方此前在未参与选择的 WikiText-2 test 全集上得到 PPL 7.561885，并在 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande 六任务上得到 63.2895% 宏平均准确率；本次重建锚点仅用于复现该方法实例并支持块级认证。

## 6. 结论与下一步

重建锚点满足标准 GPTQModel 可加载性、W3/G128 同预算和实际平均位宽三项前置条件，可以进入 DPRQ 块级认证。下一步严格只使用 WikiText-2 validation 的 0--7 段进行独立块筛选，再在不重叠的 8--31 段进行前向/反向条件认证；测试集在模型选择完成前保持不可见。若没有候选块同时通过 NLL 与决策风险门控，最终模型必须原样回退到该 GPTQ 锚点。

## 7. 结果文件

- 协议：`code/research_propagation/results/llama3_70b_w3_gptq_anchor_for_dprq_20260904-181000/run_protocol.json`
- 快速 PPL：`code/research_propagation/results/llama3_70b_w3_gptq_anchor_for_dprq_20260904-181000/wikitext2_validation_ppl_1x2048.json`
- 位宽审计：`code/research_propagation/results/llama3_70b_w3_gptq_anchor_for_dprq_20260904-181000/effective_bitwidth.json`
- 锚点模型：`code/research_propagation/results/llama3_70b_w3_gptq_anchor_for_dprq_20260904-181000/model/`
