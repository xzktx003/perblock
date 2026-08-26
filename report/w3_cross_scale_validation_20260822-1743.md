# W3 QDQ 信赖域跨模型规模验证报告

## 实验目的

验证在 Qwen3-4B-Instruct 上获得的 W3 正结果是否能够迁移到更大的 Qwen3-8B，排除只对单一模型规模有效的可能性。

## 实验原理

候选方法冻结全精度模型权重，只更新 rounding、clipping 和 scale。中间块使用稳健 Huber 响应重构，末块使用输出分布重叠目标；每次更新后，以确定性哈希分层样本估计部署 QDQ 权重相对零位移锚点的归一化位移，并沿锚点—候选线段投影到 0.10 的抽样信赖预算内。

该设计与标准 MSE/AutoRound 的主要区别是：优化目标面向块响应与最终词表分布，信赖域定义在实际部署的离散代码和反量化尺度共同决定的权重几何中。

## 实验配置

- 模型：`/data01/datasets/Qwen3-8B`
- 量化：W3A16、对称、group size 128
- 校准集：`NeelNanda/pile-10k`
- 校准：16 条、sequence length 512、30 iterations、batch size 2
- Seed：42
- GPU：A100-SXM4-80GB，物理 GPU 0；候选与基线均固定在该卡
- 候选 QDQ：抽样预算 0.10、每层 4096 点、16 个网格步
- PPL：WikiText-2 raw test、sequence length 2048、146 段、298,862 token、bfloat16
- 工具：`quantize_consumer_projected.py`、`evaluate_ppl.py`

## 实验步骤

1. 在 GPU 0 上运行候选 LOQ + QDQ 方法并导出 AutoRound/GPTQ 检查点。
2. 在同一 GPU 上运行仓库标准 MSE/AutoRound，使用完全相同的校准预算。
3. 分别加载两个检查点，对完整 WikiText-2 test 进行固定长度 PPL 评测。
4. 与已完成的 Qwen3-4B-Instruct 三随机种子结果进行跨规模比较。

## 实验结果

| 模型 | 方法 | WikiText-2 PPL（2048） | 相对标准 MSE |
|---|---|---:|---:|
| Qwen3-4B-Instruct | 标准 MSE（三 seed 均值） | 15.281282 | 0.00% |
| Qwen3-4B-Instruct | LOQ + QDQ（三 seed 均值） | **12.482940** | **-18.22%** |
| Qwen3-8B | 标准 MSE（seed 42） | 14.493587 | 0.00% |
| Qwen3-8B | LOQ + QDQ（seed 42） | **11.509681** | **-20.59%** |

8B 候选绝对降低 2.98391 PPL。候选量化耗时约 306 秒，峰值显存 6.09GB；标准 MSE 量化耗时约 164 秒，峰值显存 5.13GB。候选增加了训练期投影开销，但导出后仍为标准 packed 量化权重，不增加推理参数或适配器。

## 结论

候选方法已在 4B 与 8B 两个规模上超过同预算的仓库标准 MSE/AutoRound，且改善幅度接近。这支持方法不是只针对 4B 的单点调参。不过两个模型仍属于 Qwen3 家族，8B 当前只有一个 seed；因此只能声称“跨规模初步验证”，不能声称跨架构泛化或 ICLR 级完整证据。

下一步需要补充更困难位宽或激活设置、第二架构、六项准确率、强 PTQ/QAT 基线以及响应对角 QDQ 几何消融。

## 结果文件

- 候选：`code/research_propagation/results/qwen3_8b_w3_s42_20260822/loq_qdq_hash_d010_gpu0_s42/`
- 标准 MSE：`code/research_propagation/results/qwen3_8b_w3_s42_20260822/mse_standard_gpu0_s42/`
- 4B 三 seed 汇总：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/results_summary.json`
