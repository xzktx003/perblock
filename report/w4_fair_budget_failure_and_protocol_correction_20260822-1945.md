# W4 公平预算负结果与评测协议修正（2026-08-22 19:45）

## 实验目的

验证传播感知 LOQ + QDQ 信赖域在仓库既有 W4 研究预算下，是否至少不劣于仓库的 AutoRound MSE 基线；同时检查先前主要在 W3/INT2 场景使用的 `alg_ext` 是否能直接迁移到 W4。

## 实验原理

候选方法冻结浮点权重，仅优化量化舍入、clipping 与 scale，并用 block response loss、terminal Band-RKL 以及 anchor-error-normalized post-QDQ weight displacement trust projection 约束更新。安全门以相同 checkpoint、校准语料、随机种子和 WikiText-2 PPL 比较候选与仓库基线；候选较差时拒绝进入下游任务评测。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- 位宽：W4A16，group size 128
- 校准集：NeelNanda/pile-10k
- 校准预算：128 samples × sequence length 512 × 200 iterations
- batch size：8
- seed：42
- 基线：AutoRound MSE，不启用 `alg_ext`
- 候选：LOQ + QDQ(weight, displacement budget 0.10)，启用 `alg_ext`
- PPL：WikiText-2 raw test，sequence length 2048，298,862 个有效 token
- GPU：物理 GPU 5，A100 80GB；候选峰值显存 5.66GB（不含同卡其他进程）
- 测试工具：`code/research_propagation/evaluate_ppl.py`

## 实验步骤

1. 在同一模型、校准样本、seed 和优化预算下生成仓库 MSE checkpoint。
2. 生成启用传播损失、QDQ 信赖域和 `alg_ext` 的候选 checkpoint。
3. 用同一 evaluator 对两个 checkpoint 运行 WikiText-2 PPL。
4. 按候选 PPL 不高于基线的硬门槛决定是否接受候选。

## 实验结果

| 方法 | WikiText-2 PPL ↓ | 相对基线 |
|---|---:|---:|
| AutoRound MSE W4 | 10.547766 | — |
| LOQ + QDQ + `alg_ext` | 10.575456 | +0.2625% |

安全门结果：**失败，拒绝候选**。候选绝对恶化 0.027690 PPL。因为安全门已经失败，本配置不继续运行六项准确率评测。

原始证据：

- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_20260822-1902/ppl_summary.json`
- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_20260822-1902/run_protocol.json`
- 两个 checkpoint 各自的 `ppl_wikitext2_2048.json`

## 诊断与协议修正

1. 本次比较暴露出一个配置混杂：仓库 W4 基线未启用 `alg_ext`，候选却启用了主要为 INT2/3 设计、且实现中明确提示 W4 覆盖有限的扩展。因此该结果只能证明“当前组合不可接受”，不能归因于 QDQ 本身。
2. 已修改公平预算 runner：W4 候选默认关闭 `alg_ext`；仅 W2/W3 候选启用。
3. 已启动 W4 配方兼容复测，并预注册 QDQ displacement budget 0.02、0.05、0.10 的小型筛选，用于验证更高位宽是否需要更紧信赖域。
4. 进一步发现原脚本用 test PPL 进行接受/拒绝，会造成模型选择泄漏。已给 evaluator 增加 `--split validation|test`，后续协议改为 validation 选择、冻结配置后 test 报告。本次 test 负结果仅作为诊断，不作为超参数选择后的论文主结果。

## 结论

“W3 有效”不能自动外推到 W4。当前 W4 `alg_ext` 组合确实比仓库原方法差，已被安全门拒绝。下一阶段只接受同时满足配方兼容、validation 选择无泄漏、test PPL 不退化的候选；否则 W4 主结果继续使用仓库原方法。

## 剩余风险

- 单 seed 尚不足以证明 W4 稳定性。
- W4 PPL 接近浮点模型，提升空间较小，需要多 seed 和六任务指标确认微小差异是否有行为意义。
- QDQ 半径筛选必须以 validation 或校准代理指标完成，不能根据已观察的 test 结果挑选。
