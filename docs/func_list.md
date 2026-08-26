# 功能清单

## 研究脚本

| 功能 | 路径 | 状态 | 说明 |
|---|---|---|---|
| Adaptive LOQ 量化 | `code/research_rkd/research_0612/scripts/quantize_adaptive.py` | 已有 | 支持 `none`、`lalw`、`als`、`lalw_als` |
| LALR / LALR+ALS adaptive mode | `code/research_rkd/research_0612/scripts/quantize_adaptive.py` | 新增 | 支持 `lalr`、`lalr_als`，按 `alpha_weight` 调整中间层学习率，默认裁剪到 `[0.25, 4.0]` |
| lm-eval task override include path | `code/research_rkd/research_0518/scripts/evaluate_full_tasks.py` | 新增 | 支持 `--lm-eval-include-path`，用于加载 repo-local lm-eval task 配置 |
| TruthfulQA repo-local override | `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/` | 新增 | 将 `truthfulqa_mc2` 数据源修正为 `truthfulqa/truthful_qa`，避免修改 conda site-packages |

## 测试

| 测试 | 路径 | 覆盖点 |
|---|---|---|
| LALR focused unit tests | `code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py` | mode 注册、lr 调整与 clip、LALR 不乘 loss scalar |
| TruthfulQA override smoke | 手动命令见 `docs/experiment_execution_log.md` | TaskManager 本地 YAML 命中、dataset 817 条加载、`process_results_mc2` 可执行 |
