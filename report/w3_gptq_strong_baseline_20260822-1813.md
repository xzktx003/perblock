# W3 GPTQModel 7.0 强基线对比报告

## 实验目的

在完全一致的校准 token、位宽、group size、模型和 PPL 协议下，将当前 LOQ+QDQ 方法与二阶 GPTQ 强基线及仓库 AutoRound/MSE 基线比较，排除收益仅来自弱基线选择的可能性。

## 实验原理

GPTQ 使用校准激活形成逐层二阶近似，并按 Hessian 信息顺序量化权重。本次启用 `desc_act`、`true_sequential` 和 `static_groups`，使用对称 W3、group size 128。为消除数据抽样差异，先将 AutoRound 实际选中的 16 个长度 512 token 窗口导出为 JSONL，再直接作为 GPTQModel 校准输入。

当前方法冻结基础权重，只优化 rounding、clipping 和 scale；以 LOQ 路由损失驱动候选更新，并用 QDQ 位移信赖域限制相对锚点的部署权重变化。两种方法均导出真实 packed 检查点后评测，而不是在伪量化张量上报告结果。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 量化：W3A16，对称权重量化，group size 128
- 校准集：`NeelNanda/pile-10k`
- 校准 token：16×512，seed 42
- 校准文件 SHA256：`bd6024707014f749293e30febfa7b554914555b9eb734a3d3d482c3bbfbbe51f`
- GPTQ：GPTQModel 7.0.0，`desc_act=true`、`true_sequential=true`、`static_groups=true`、damp 0.05、batch size 2
- GPTQ 量化 GPU：物理 GPU 5；峰值日志约 33.38 GB，量化与打包约 13 分钟
- 当前方法：30 iterations、batch size 2、QDQ 抽样预算 0.10、seed 42
- PPL：WikiText-2 raw test，sequence length 2048，146 段，298,862 个预测 token，bfloat16
- GPTQ 推理：GPTQModel 原生 `TorchLinear` 后端
- 测试工具：`export_autoround_calibration.py`、`quantize_gptqmodel_v7_baseline.py`、`evaluate_ppl.py`

## 实验步骤

1. 按 AutoRound 的数据加载和随机抽样逻辑导出精确校准 token，并记录哈希。
2. 使用 GPTQModel 7.0 对同一模型运行对称 W3 GPTQ，保存 packed checkpoint、量化日志和元数据。
3. 使用 GPTQModel 原生加载器与 TorchLinear 部署后端加载检查点。
4. 在完整 WikiText-2 test 上运行固定 2048 长度 PPL。
5. 与同协议仓库 AutoRound/MSE和当前 LOQ+QDQ 比较。

## 实验结果

| 方法 | W3 WikiText-2 PPL | 相对 GPTQ |
|---|---:|---:|
| 仓库 AutoRound/MSE | 15.898841 | +22.56% |
| GPTQModel 7.0（强基线） | 12.972352 | 0.00% |
| **LOQ + QDQ（本文候选）** | **12.278954** | **-5.35%** |

当前方法相对仓库 AutoRound/MSE 降低 22.77% PPL，相对 GPTQModel 7.0 降低 5.35%。GPTQ 的通用 Transformers/Optimum 自动加载路径曾因本机 `optimum` 枚举版本不兼容而失败；该失败没有作为结果。最终数值来自 GPTQModel 7.0 自身成功加载的 packed checkpoint，使用其原生 TorchLinear 后端，完整评测 146 段。

## 结论

在相同校准预算下，LOQ+QDQ 不仅超过仓库 AutoRound/MSE，也超过启用常用强配置的 GPTQModel 7.0，初步排除了弱基线问题。该表证明的是 W3 PPL 强基线优势；六项下游准确率仍在配对运行，未完成前不能声称总体能力全面超过 GPTQ。

GPTQ 与 AutoRound/MSE构成当前 W3 对照中的两个适用强基线。FOCUS 等 FP4 专用方法以及 QUASAR 等大规模全权重 QAT 与当前整数 W3、小校准预算并非同部署或同训练设定，不能把其论文数字直接并入本表；若后续扩展到 FP4 或大规模 QAT，应另设同协议实验。

## 结果文件

- 精确校准 token：`code/research_propagation/data/pile10k_qwen3_4b_s42_16x512.jsonl`
- GPTQ 元数据：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/gptqmodel_v7_fixed_gpu5_s42/gptqmodel_v7_metadata.json`
- GPTQ packed checkpoint：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/gptqmodel_v7_fixed_gpu5_s42/`
- GPTQ PPL：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/gptqmodel_v7_fixed_gpu5_s42/ppl_wikitext2_2048.json`
- 当前方法 PPL：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/loq_qdq_hash_d010_gpu7_s42/ppl_wikitext2_2048.json`
