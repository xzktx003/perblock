# W4 仓库锚点安全门控实验报告

## 实验目的

验证新量化目标出现“PPL 改善但下游准确率下降”时，最终流程能否自动保留仓库原方法，而不是依靠人工挑选或事后解释。

## 实验原理

将仓库标准 AutoRound/MSE checkpoint 视为无条件可部署锚点。候选模型只有在 WikiText-2 validation 上同时通过以下五个非退化门槛时才可替换锚点：

1. PPL 不增加；
2. FP teacher top-1 agreement 不下降；
3. teacher fragile-token top-1 agreement 不下降；
4. confident flip rate 不增加；
5. mean teacher-margin violation 不增加。

选择器只读取 validation 产物，禁止读取 WikiText-2 test 和六项任务结果，从协议上避免 test leakage。若任一检查失败，输出 manifest 必须选择仓库锚点。

## 实验配置

- 模型：Qwen3-4B-Instruct-2507
- 量化：W4A16，group size 128
- 校准：Pile-10k，128 samples，sequence length 512，200 iterations，seed 42
- PPL：WikiText-2 validation，sequence length 2048
- 对齐诊断：WikiText-2 validation，16 segments × 2048 tokens，temperature 0.65
- 仓库锚点：标准 MSE/AutoRound
- 候选：Huber + terminal Band-KL + weight-QDQ trust region，margin loss 关闭
- 工具：`safe_select_quantized_model.py`

## 实验步骤

1. 读取同配方仓库锚点的 validation PPL 与 teacher-alignment 指标。
2. 读取候选 checkpoint 的相同指标。
3. 逐项计算候选相对锚点的差值并执行严格非退化判断。
4. 将检查、差值、拒绝原因和最终 checkpoint 写入不含 test 指标的 JSON manifest。
5. 使用完整单元测试验证选择器、决策损失、PPL CLI 与量化约束代码。

## 实验结果

| 指标 | 仓库锚点 | 候选 | 结果 |
|---|---:|---:|---|
| validation PPL | 11.0174 | 10.8080 | 通过 |
| top-1 agreement | 0.90431 | 0.90587 | 通过 |
| fragile agreement | 0.69249 | 0.69685 | 通过 |
| confident flip rate | 0.01609 | 0.01558 | 通过 |
| mean margin violation | 0.25716 | 0.26217 | **失败** |

候选虽改善 PPL、整体 agreement 和 flip rate，但剩余错误的平均决策边界缺口更深，未通过第五项门槛。选择器因此输出：

- `kind = repository_anchor`
- `reason = all_candidates_rejected;_safe_fallback_selected`

这与冻结后的六任务结果一致：仓库锚点 macro 为 68.61%，候选为 68.44%，候选不应替换仓库模型。

## 验证结果

- `PYTHONPATH=code pytest -q code/research_propagation/tests`
- 结果：63 passed，0 failed。
- 决策清单：`code/research_propagation/results/w4_safe_selection_qwen3_4b_s42_20260822/current_no_margin_vs_repo_anchor.json`

## 结论与限制

安全回退已成为可执行协议而非人工约定，因此当前失败的 W4 扩展不会让最终仓库效果变差。该门控目前基于 WikiText-2 teacher alignment，尚不能替代跨域 validation；后续 margin 候选也必须先通过同一预注册筛选，再运行 test PPL 和六任务评测。
