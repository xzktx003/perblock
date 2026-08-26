# Qwen3-4B W3 GSM8K 困难推理成对实验报告

## 实验目的

验证 QDQ-Trust 的 W3 改善是否只体现在 PPL 与多项选择题，还是能够转化为自回归长链推理能力。实验固定仓库 AutoRound/MSE 与 LOQ+QDQ 的已导出 packed W3 检查点，在完整 GSM8K CoT 上做成对评测，不进行种子消融或额外超参数调节。

## 实验原理

仓库基线在冻结 FP 权重的前提下优化量化参数的隐藏状态 MSE。候选同样只优化 rounding、clipping 和 scale，但使用中间块 Huber 重构、末块 Band-RKL/FKL，并约束相对仓库锚点的 post-QDQ 部署权重位移。若这一目标确实减少会沿生成轨迹传播的量化误差，优势应在需要多步自回归生成的 GSM8K CoT 中放大，而不是仅表现为 teacher-forced token likelihood 改善。

主指标采用 lm-eval 的 `exact_match,flexible-extract`；同时报告 `exact_match,strict-match`，避免结论依赖单一答案抽取规则。

## 实验配置

- 基础模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 量化：W3A16，group size 128
- 基线检查点：仓库 AutoRound/MSE W3 packed 模型
- 候选检查点：LOQ+QDQ W3 packed 模型
- 数据集/任务：GSM8K CoT，完整 test split，1,319 题
- 测试工具：lm-eval-harness，经 `evaluate_generation_tasks.py` 调用
- 模型加载：Transformers；bfloat16；无 GPTQ 特殊后端
- batch size：4
- chat template：关闭，使用任务原生 prompt 与 generation config
- 样本限制：无
- GPU：基线物理 GPU 5，候选物理 GPU 7
- 并发：两个实验臂同时运行；未启动第三个实验
- 运行时：基线 18,768.2 秒，候选 17,779.0 秒

## 实验步骤

1. 检查两份 packed W3 模型的配置与权重索引完整性。
2. 在两个独立 A100 80GB GPU 上分别加载基线与候选。
3. 对完整 1,319 道 GSM8K CoT 题生成答案。
4. 用相同 lm-eval 版本同时计算 flexible-extract 与 strict-match exact match。
5. 两个终端均正常退出后再读取最终 JSON 并计算成对差异。

## 实验结果

| 方法 | Flexible exact match | Strict exact match |
|---|---:|---:|
| 仓库 AutoRound/MSE W3 | 58.61% | 62.24% |
| **LOQ+QDQ W3** | **71.80%** | **68.92%** |
| **绝对提升** | **+13.19pp** | **+6.67pp** |
| 相对提升 | +22.51% | +10.72% |

候选在两个答案抽取口径上都明显改善。若保守地忽略“同一题目成对比较”这一事实、把两个实验臂当作独立样本，则 flexible 与 strict 差异对应的标准化幅度仍分别约为 7.18 和 3.61。该计算不是正式的 paired bootstrap，但足以表明结果远大于逐题均值的常规标准误。

这条证据与已有结果方向一致：Qwen3-4B W3 的 WikiText-2 PPL 从 15.8988 降到 12.2790，六任务宏平均从 61.15% 升到 64.28%；现在完整 GSM8K CoT 又提高 13.19pp。因而方法改善不是单一 PPL 代理指标，也不是只对多项选择任务有效。

## 结论

LOQ+QDQ 在 Qwen3-4B W3 的困难自回归推理上取得强正结果，完整 GSM8K CoT flexible exact match 达到 71.80%，比仓库强基线高 13.19pp。该结果支持方法的核心动机：在量化部署流形上约束参数更新，同时用末端分布目标抑制会沿生成轨迹累积的误差，比纯隐藏状态 MSE 更能保护长链推理。

当前报告不声称超过 FP 模型，因为本轮没有加入 FP generation 对照；论文中应将结论表述为“显著超过同预算仓库 W3 量化基线”，并把 FP recovery 留作后续增强证据。

## 结果文件

- 成对汇总：`code/research_propagation/results/generation_qwen3_4b_w3_s42_20260822/paired_summary.json`
- 基线：`code/research_propagation/results/generation_qwen3_4b_w3_s42_20260822/repo_mse_w3_s42.json`
- 候选：`code/research_propagation/results/generation_qwen3_4b_w3_s42_20260822/loq_qdq_w3_s42.json`
- 评测程序：`code/research_propagation/evaluate_generation_tasks.py`
