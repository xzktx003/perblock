# W2 全预算公平对比与失效边界报告

## 实验目的

在完全相同的校准预算下比较仓库强 AutoRound/MSE 基线与 LOQ+QDQ 候选，检验早期低预算 W2 正结果能否在论文级协议下保持。该实验不是超参数筛选，也不用于种子消融；它回答的是当前方法在 2-bit 离散部署流形上的适用边界。

## 实验原理

基线使用 AutoRound 的 activation-imatrix scale 初始化与 WrapperV2，并在冻结原始权重的前提下优化量化参数的隐藏状态 MSE。候选保留同一初始化和包装器，但将优化目标路由为中间块 Huber 重构、末块 Band-RKL/FKL，并在每次量化参数更新后施加锚点误差归一化的 post-QDQ 权重位移约束：

\[
\widehat r(\phi)=
\frac{\sum_{i\in S}(Q_\phi(W)_i-Q_0(W)_i)^2}
{\sum_{i\in S}(W_i-Q_0(W)_i)^2+\epsilon}\le 0.10.
\]

验证集 PPL 只用于安全选择，测试集 PPL 只用于最终报告。候选只有在验证集不劣于仓库锚点时才允许被选中。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 量化：W2A16，对称权重量化，group size 128
- 校准集：`NeelNanda/pile-10k`
- 校准预算：512 条、sequence length 2048、1000 iterations、batch size 8
- 优化器：SignSGD；cosine scheduler；最小学习率比例 0.05
- 两个实验臂均启用 AutoRound `alg_ext` 的 activation-imatrix 初始化与 WrapperV2
- 候选：LOQ + QDQ weight displacement budget 0.10，每层 4096 个哈希分层样本，16 个投影网格
- 训练范围：只优化 rounding、clipping、scale；原始权重冻结
- 选择集：WikiText-2 raw validation，sequence length 2048，128 段、262,016 个预测 token
- 测试集：WikiText-2 raw test，sequence length 2048，146 段、298,862 个预测 token
- 数值精度：bfloat16
- GPU：物理 GPU 1；两个实验臂按顺序执行，未并发
- 测试工具：`quantize_consumer_projected.py`、`evaluate_ppl.py`、`safe_select_quantized_model.py`

## 实验步骤

1. 用同一模型、校准数据、样本数、长度、迭代数、batch size、初始化和优化器训练 AutoRound/MSE 基线。
2. 在完全相同预算下训练 LOQ+QDQ 候选，仅替换路由目标并加入部署位移约束。
3. 分别导出真实 packed W2 检查点。
4. 先测 validation PPL，依据预注册规则选择模型。
5. 冻结选择决定后，再汇报 test PPL。

## 实验结果

| 方法 | Validation PPL | Test PPL | 相对强基线 Test 变化 | 选择结果 |
|---|---:|---:|---:|---|
| AutoRound/MSE，全预算 | **30.0332** | **28.9316** | 0.00% | **选中** |
| LOQ+QDQ，全预算 | 39.0681 | 37.7918 | +30.62% | 拒绝 |

候选在 validation 上增加 9.0349 PPL（+30.08%），在 test 上增加 8.8602 PPL（+30.62%）；两个 split 方向一致，因此不是选择集偶然性。安全选择器输出 `reject_candidate`，最终返回仓库强基线。

候选优化期间执行 252,000 次 sampled-QDQ 检查，其中 32,967 次发生投影，投影率 13.08%；抽样平均候选位移比为 0.09016，投影后为 0.08776。基础参数可训练违规数与优化器重叠数均为 0，因而退化不能归因于误训练 FP 权重。

## 与早期低预算 W2 结果的关系

早期 16×512、30-iteration 协议得到仓库 MSE PPL 281.09、LOQ+QDQ PPL 49.61。完整 512×2048、1000-iteration 公平协议把 MSE 基线降到 28.93，并反转候选相对排序。这说明早期“相对 MSE 提升 82%”主要证明 LOQ+QDQ 在欠优化基线下收敛更快，不能作为优于强 W2 基线的论文结论。

该结果同时给出一个方法性信号：在 W2 下，初始化/重构能力足够强时，末端分布目标和固定相对位移预算会把量化器推离更好的重构解。W3 中有效的目标组合不能无条件迁移到更离散的 W2 流形。后续若继续攻 W2，需要引入由离散代码稳定性与传播敏感度共同决定的自适应目标路由，而不是继续扫描固定 QDQ 阈值。

## 结论

当前 LOQ+QDQ 方法在全预算 Qwen3-4B W2A16 上失败，不能声称在 W2 超过强 AutoRound/MSE。仓库安全选择机制工作正常，部署时不会交付退化候选。论文主结论应聚焦已经跨模型规模、跨架构成立的 W3 结果；W2 应作为明确的失效边界和下一代机制的设计依据。

## 结果文件

- 汇总：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_best_20260822-1938/ppl_summary.json`
- 协议：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_best_20260822-1938/run_protocol.json`
- 基线：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_best_20260822-1938/autoround_mse_best/`
- 候选：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_best_20260822-1938/loq_qdq_weight_d010/`
