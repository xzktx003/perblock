# W4 配方兼容 LOQ+QDQ 验证报告（2026-08-22 20:03）

## 实验目的

在仓库既有 W4 校准预算下，消除 INT2/3 `alg_ext` 配置混杂，验证传播路由目标与 QDQ 信赖域能否在不破坏仓库强基线的前提下改善 W4；并用独立 validation split 检查 QDQ 半径是否需要针对 W4 调节。

## 实验原理

候选冻结全精度模型权重，仅训练部署所需 rounding、clipping 和 scale。中间块使用 Huber response reconstruction，末块使用冻结 norm+LM head 上的 Band-RKL/FKL；每步在真实 quantize-dequantize 后权重上检查 anchor-error-normalized displacement。若候选已位于信赖域内，投影是恒等映射；若多个连续参数落在同一离散量化单元，则不同半径可能导出相同 packed checkpoint。

## 实验配置

- 模型：Qwen3-4B-Instruct-2507
- 量化：W4A16，group size 128
- 校准集：NeelNanda/pile-10k
- 校准预算：128 samples，sequence length 512，200 iterations，batch size 8
- seed：42
- 基线：仓库 AutoRound MSE，`alg_ext=false`
- 候选：LOQ + weight-QDQ，`alg_ext=false`
- QDQ 半径：0.02、0.05、0.10
- QDQ 抽样：每层 4,096 weights，16-step grid，deterministic hash stratified v2
- 选择指标：WikiText-2 raw validation PPL，sequence length 2048
- 冻结报告指标：WikiText-2 raw test PPL，sequence length 2048
- 测试工具：`code/research_propagation/evaluate_ppl.py`
- GPU：A100 80GB；候选量化峰值显存约 5.4GB（不含同卡其他进程）

## 实验步骤

1. 复用公平配对实验生成的仓库 W4 MSE checkpoint。
2. 在完全相同校准样本、seed 和预算下，关闭 `alg_ext`，分别运行三个 QDQ 半径。
3. 在 validation split 上比较基线与候选。
4. 对三个候选的所有 packed safetensors shards 计算 SHA-256，确认半径是否改变部署模型。
5. 保留预先跨位宽使用的 0.10 配置；只对该冻结 checkpoint 报告 test PPL。

## 实验结果

| 方法 | Validation PPL ↓ | Test PPL ↓ | 相对基线 Test |
|---|---:|---:|---:|
| AutoRound MSE | 11.017384 | 10.547766 | — |
| LOQ+QDQ，δ=0.02 | 10.808048 | 与 δ=0.10 字节相同 | — |
| LOQ+QDQ，δ=0.05 | 10.808048 | 与 δ=0.10 字节相同 | — |
| LOQ+QDQ，δ=0.10 | 10.808048 | 10.337484 | -1.9936% |

Validation 相对改善 1.9001%。以 FP PPL 10.055701 为参照，候选恢复了仓库 MSE 与 FP 之间 42.73% 的额外 PPL 缺口。

三个候选的三份模型 shard SHA-256 逐一相同：

- `0eee8dbb00dc81a037d6283c7aec4b7c6798d674e54744265c39a265af57f3a0`
- `b2416412f82626650551171b8552a9cdb8d610883a14c8e55bbf41fde5b92bde`
- `c49c4b8c7985dca3816c01b5889b04d5875be301f613d5dd8d4b9efc6e7ed896`

每个候选进行了 50,400 次 QDQ 检查，仅 2 次投影触发，触发率约 0.00397%。因此 W4 的正向结果主要验证传播路由目标；QDQ 在 W4 是近似不活跃的安全保护。与之相对，W3 无 QDQ 候选 PPL 18.5867、带 QDQ 候选 12.2790，说明信赖域的因果作用集中在更脆弱的低位宽工作区。

## 对照负结果

候选若错误启用 `alg_ext`，test PPL 为 10.575456，比仓库基线差 0.2625%，已经由安全门拒绝。这证明不能把 INT2/3 配方机械迁移到 W4，也说明安全选择机制确实会保留仓库原方法而非强行接受新候选。

## 结论

W4 配方兼容候选通过 validation 选择门和冻结 test 报告：PPL 由 10.5478 降到 10.3375。不同 QDQ 半径没有形成真正的超参数选择，因为其 packed checkpoint 字节级相同；保留 δ=0.10 不构成根据 test 调参。六项任务配对评测正在运行，完成前不声称 W4 下游准确率改善。

## 原始证据

- `code/research_propagation/results/w4_trust_budget_screen_qwen3_4b_s42_20260822/summary.json`
- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_20260822-1902/autoround_mse_standard/`
- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_no_alg_ext_20260822-1936/loq_qdq_weight_d010/`
- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_no_alg_ext_20260822-1941-d002/loq_qdq_weight_d0p02/`
- `code/research_propagation/results/qwen3_4b_instruct_w4_s42_standard_no_alg_ext_20260822-1941-d005/loq_qdq_weight_d0p05/`

## 剩余风险

- 当前只有 seed 42；W4 差异小于 W3，需要补多 seed。
- PPL 改善不自动保证六项准确率、推理和生成质量改善。
- W4 中 QDQ 几乎不活跃，所以 W4 不能单独支撑信赖域创新；其主要因果证据仍来自 W3 无约束消融和 exact packed audit。
