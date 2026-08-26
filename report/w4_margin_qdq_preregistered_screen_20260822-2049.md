# W4 决策边界损失预注册筛选实验报告

## 实验目的

针对 W4 中“PPL 改善、六任务准确率混合”的现象，检验 teacher top-1 margin hinge 是否能同时改善决策边界稳定性，并在不明显牺牲语言建模性能的前提下成为主方法组件。

## 实验原理

FP teacher 的 top-1 token 与最强竞争 token 之间形成决策 margin。量化模型若跨越该边界，即使整体 KL 较小，也可能改变离散任务答案。实验在 terminal distribution loss 上加入 inverse-margin-weighted hinge，只优化量化器 rounding、clipping 与 scale 参数，FP 权重保持冻结。

为防止结果后选，候选结果产生前已写入筛选协议：相对无 margin incumbent，validation PPL 最多回退 0.2%，top-1 agreement 与 fragile agreement 不下降，mean margin violation 不增加。只有单个通过全部门槛的候选才允许运行 WikiText-2 test 与六项任务；否则拒绝该扩展。

## 实验配置

- 模型：Qwen3-4B-Instruct-2507
- 量化：W4A16，group size 128，`alg_ext=false`
- 校准：Pile-10k，128 × 512 tokens，200 iterations，batch size 8，seed 42
- QDQ：weight metric，budget 0.10，4096 sampled weights/layer
- margin：cap 4.0，`lambda ∈ {0.05, 0.10}`
- 筛选 PPL：WikiText-2 validation，sequence length 2048，128 segments
- 对齐诊断：WikiText-2 validation，16 × 2048 tokens，temperature 0.65
- FP 权重：完全冻结
- GPU：A100 80GB；实际峰值约 5.45GB（量化脚本报告）

## 实验步骤

1. 在候选完成前固化 `selection_protocol.json`。
2. 分别训练 `lambda=0.05` 与 `lambda=0.10` 的量化器参数。
3. 仅在 validation split 计算 PPL 与 teacher-alignment 指标。
4. 严格逐项执行预注册门槛，不修改阈值。
5. 运行安全选择器；若没有合格候选则回退仓库 checkpoint，不运行 test/六任务。

## 实验结果

| 配置 | Val PPL | Top-1 | Fragile agree | Confident flip | Margin violation | 预注册结论 |
|---|---:|---:|---:|---:|---:|---|
| 无 margin incumbent | 10.8080 | 0.90587 | 0.69685 | 0.01558 | 0.26217 | 参照 |
| λ=0.05 | 10.8586 | 0.90700 | 0.70020 | 0.01529 | 0.25648 | 拒绝：PPL +0.467% |
| λ=0.10 | 10.8971 | 0.90724 | 0.70244 | 0.01579 | 0.25239 | 拒绝：PPL +0.824% |

预注册 PPL 上限为 10.8297。两个候选确实提高 top-1/fragile agreement 并降低 margin violation，说明损失优化了目标风险；但都超过 PPL 回退上限，因此不存在合格候选。

## 选择结果

- margin 扩展：不进入当前主方法。
- WikiText-2 test：未运行，符合预注册 test policy。
- 六任务：未运行，符合预注册 test policy。
- 最终 W4 checkpoint：仓库标准 MSE/AutoRound 锚点。
- 机器可读结果：`code/research_propagation/results/w4_margin_screen_qwen3_4b_s42_20260822/summary.json`。

## 结论

该 margin hinge 是有效但存在 Pareto 代价的诊断性创新：增大权重可单调改善 margin violation，却持续损伤 PPL。当前简单加权和不足以同时达到两个目标，故不能作为最终组件。后续若继续，应采用显式约束/拉格朗日对偶或只在高风险 token 上稀疏激活，而不是继续扫固定系数。
