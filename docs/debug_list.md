# Bug 修复记录

## 2026-07-14：TruthfulQA lm-eval 数据集 URI 失效

| 项 | 内容 |
|---|---|
| 问题现象 | P5 6-task no-BBH 评测 `truthfulqa_mc2` 失败，报错 `Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'` |
| 根因 | 当前 lm-eval 内置 TruthfulQA YAML 使用 `dataset_path: truthful_qa`；在当前 Hugging Face datasets/hub 组合下该路径无法解析为合法 repo id |
| 修复 | 在仓库内新增 `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/` override，将数据源改为 `truthfulqa/truthful_qa`；同时给 `evaluate_full_tasks.py` 增加 `--lm-eval-include-path` 以通过 `TaskManager(include_path=...)` 加载本地 task |
| 验证 | `py_compile` 通过；TaskManager 命中本地 `truthfulqa_mc2.yaml`；`truthfulqa/truthful_qa` validation 加载 817 条；P5 TruthfulQA 单项完成并得到 score `0.543094` |
