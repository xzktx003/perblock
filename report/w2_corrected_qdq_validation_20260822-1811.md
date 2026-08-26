# W2 修正采样 QDQ 困难设置验证报告

## 实验目的

验证 W2A16 极低位宽下早期 QDQ 正结果是否由周期性 midpoint 采样与 group size 混叠造成，并用确定性哈希分层采样重新建立可审计的困难设置证据。

## 实验原理

主方法以零位移量化器为锚点，只优化 rounding、clipping 和 scale。每次更新后在锚点与候选量化器之间搜索，使抽样部署权重位移满足

\[
\widehat r(\phi)=
\frac{\sum_{i\in S}\left(Q_\phi(W)_i-Q_0(W)_i\right)^2}
{\sum_{i\in S}\left(W_i-Q_0(W)_i\right)^2+\epsilon}\le 0.10.
\]

旧采样器以固定周期选取张量位置，可能和 group size 128 形成别名。本次使用 `deterministic_hash_stratified_v2`：由层名、张量形状和 seed 确定哈希分层位置，每层抽取 4096 个权重，避免固定步长周期。最终额外解包所有部署权重，精确统计全模型代码翻转与位移。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 量化：W2A16，对称权重量化，group size 128
- 校准集：`NeelNanda/pile-10k`
- 校准：16 条，长度 512，seed 42
- 优化：30 iterations，batch size 2，SignSGD
- 方法：LOQ 中间块 Huber + 末块 Band-RKL/FKL + QDQ 抽样信赖域
- QDQ：预算 0.10，每层 4096 样本，16 个投影网格步
- GPU：物理 GPU 7；量化与 PPL 均在同卡完成
- PPL：WikiText-2 raw test，sequence length 2048，146 段，298,862 个预测 token，bfloat16
- 测试工具：`quantize_consumer_projected.py`、`evaluate_ppl.py`、`audit_packed_qdq.py`

## 实验步骤

1. 以和仓库 AutoRound/MSE 相同的模型、校准数据、样本数、迭代数和 seed 运行 W2 候选。
2. 每次量化参数更新后用哈希分层样本执行 QDQ 投影。
3. 导出真实 packed W2 检查点并在完整 WikiText-2 上测 2048 PPL。
4. 解包锚点与候选的 252 个量化张量，审计全部 3,633,315,840 个 2-bit 代码。
5. 与仓库 MSE、旧 midpoint 采样和旧预算 0.20 结果比较。

## 实验结果

| 方法 | W2 WikiText-2 PPL | 相对仓库 MSE |
|---|---:|---:|
| 仓库 AutoRound/MSE | 281.085823 | 0.00% |
| 旧 midpoint QDQ，预算 0.10 | 52.158097 | -81.45% |
| 旧 midpoint QDQ，预算 0.20 | 50.264588 | -82.12% |
| **修正哈希分层 QDQ，预算 0.10** | **49.610647** | **-82.35%** |

修正版本相对旧预算 0.10 结果继续降低 4.88% PPL，也略优于旧预算 0.20 结果 1.30%，因此早期改善并非周期采样器制造的假阳性。

优化期共执行 7,560 次 QDQ 检查，其中 6,602 次发生投影，投影率 87.33%；抽样平均候选位移比为 0.16803，投影后为 0.09236，符合优化期抽样预算。训练范围审计仍显示基础参数可训练违规数为 0、优化器与基础参数重叠数为 0。

精确部署审计覆盖 252 个张量、3,633,315,840 个代码，其中 82,408,766 个代码相对锚点发生变化，翻转率为 2.2681%。全模型精确 QDQ 位移比为 0.19211，最大单层为 0.46086。候选的 FP 权重重构 SSE 为 277,856.87，略高于锚点的 277,342.23，但 PPL 大幅改善，说明结果不是普通 MSE 最小化或锚点回退。

## 结论

修正采样器后的 W2 PPL 为 49.6106，明显优于仓库 AutoRound/MSE 的 281.0858，困难位宽结果通过真实性复核。由于全局精确位移比仍高于优化期抽样预算，当前方法必须准确称为“抽样 QDQ 信赖域”，不能声称预算对所有部署权重构成严格上界。

W2 的绝对 PPL 仍显著高于 FP 模型的 10.0557，因此该结果证明的是极低位宽下的相对修复能力，而不是无损量化。后续准确率表应以 W3 为主，W2 作为压力测试，避免用单一 PPL 掩盖下游能力是否仍可用。

## 结果文件

- 修正候选：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_20260822/loq_qdq_hash_v2_d010_gpu7_s42/`
- PPL：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_20260822/loq_qdq_hash_v2_d010_gpu7_s42/ppl_wikitext2_2048.json`
- 精确部署审计：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_20260822/loq_qdq_hash_v2_d010_gpu7_s42/exact_packed_qdq_audit.json`
