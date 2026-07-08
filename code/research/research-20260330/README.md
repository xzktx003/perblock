# research-20260330

本目录保存 2026-03-30 到 2026-03-31 对 online decoding metric 的最终闭环研究。研究目标不是重复证明离线 self_guided 很强，而是围绕以下四点收敛：

1. 复盘并吸收 `research/research-202603` 及后续子研究的有效结论。
2. 从 motivation 到 method 给出完整数学链路，并明确 online metric 为什么成立、为什么需要 hybrid。
3. 保留全部代码、数据、日志、json 和图表；量化模型目录只作为中间产物，可在复现结束后单独删除。
4. 实验模型固定为 Qwen3-0.6B，路径为 `/data02/datasets/Qwen3-0.6B`，环境固定为 `calib_bench`。

最终结论是：单独的 online delta trajectory guidance 只能修复 20260324 的一部分目标函数错位问题，但还不足以给出稳定泛化的校准集；真正满足当前研究宗旨的方案，是“bounded online exploration + sequence-level rerank”的 hybrid online+rerank 方案。

## 最终结论

下表是当前最终 full benchmark 结果。`overall mean` 是 5 个 MCQ 任务加 1 个 HumanEval 任务的均值，`mcq mean` 是 5 个 MCQ 任务的均值，`HumanEval` 是 `pass@1,create_test`。

| method | overall mean | mcq mean | HumanEval | mean gap vs fp |
| --- | ---: | ---: | ---: | ---: |
| fp | 0.3431 | 0.3714 | 0.2012 | 0.0000 |
| hybrid_online_rerank | 0.3119 | 0.3389 | 0.1768 | -0.0312 |
| mmlu | 0.3010 | 0.3258 | 0.1768 | -0.0421 |
| poe_full | 0.2999 | 0.3245 | 0.1768 | -0.0432 |
| self_guided | 0.2911 | 0.3164 | 0.1646 | -0.0519 |
| wikitext2 | 0.2901 | 0.3115 | 0.1829 | -0.0530 |
| gsm8k | 0.2853 | 0.3095 | 0.1646 | -0.0577 |
| gpqa | 0.2762 | 0.2960 | 0.1768 | -0.0669 |
| delta_traj_pool_center | 0.2591 | 0.2768 | 0.1707 | -0.0840 |
| humaneval | 0.2569 | 0.2656 | 0.2134 | -0.0862 |

核心观察：

1. `hybrid_online_rerank` 是当前最强的非 FP 方法，在 6 任务 overall mean 和 5 任务 MCQ mean 上都排第一。
2. `humaneval` 单域校准集在 HumanEval 单任务上最高，但 overall mean 倒数第二，说明“针对代码域过拟合”不能替代“跨任务泛化”。
3. `delta_traj_pool_center` 相比 20260324 的 online absolute potential 已经更合理，但仍显著落后 hybrid，说明“online metric 修正”必须和“sequence-level final selection”联合使用。
4. hybrid 的优势不是来自某一个单独因子，而是来自 trajectory score 与 rerank score 的互补结合；候选池中两者相关系数仅 `0.0526`，说明它们几乎正交。

## 与研究目标的对齐

1. 旧研究已被完整吸收：历史 sampled 参考分数保留在 `results/final_summary/summary.json` 中，包括 `20260323 pool_center = 0.3730`、`20260323-v2 self_guided = 0.4289`、`20260324 poe_full = 0.3577`。
2. 数学链路已经从“online absolute reward 为什么失败”推导到“delta potential 为什么有界”“hybrid geometric mean 为什么需要双信号互补”，详见 [REPORT.md](./REPORT.md)。
3. 所有生成数据、日志、最终评测 json 和图表均已保留在当前目录；旧的 delta-only summary 仍保留在 `./results/summary/`，新的最终 summary 在 `./results/final_summary/`。
4. 所有最终结果均基于 `/data02/datasets/Qwen3-0.6B` 与 `calib_bench` 环境完成。

## 方法概览

```mermaid
flowchart TD
    A[目标: 找到稳定泛化的校准集策略] --> B[复盘旧研究]
    B --> C[20260323-v2: sequence-level self_guided 有效]
    B --> D[20260324: online absolute potential 失效]
    D --> E[问题 1: reference 太短]
    D --> F[问题 2: 把绝对势函数累加到搜索轨迹]
    E --> G[用 self_guided teacher prefix trajectory 取代 bootstrap reference]
    F --> H[把绝对势函数改成 delta potential]
    G --> I[online bounded exploration]
    H --> I
    I --> J[生成 192 条 online candidate pool]
    J --> K[用 pool-center + logprob 做 sequence-level rerank]
    K --> L[trajectory score 与 rerank score 融合]
    L --> M[dedup 后选出 128 条 hybrid 校准集]
    M --> N[量化 Qwen3-0.6B]
    N --> O[full benchmark: 5 MCQ + HumanEval]
```

hybrid 方案由三个分数构成：

1. prefix trajectory potential

$$
\Phi_k = 2\sqrt{M_k^{\mathrm{shape}} M_k^{\mathrm{strength}}} - 1
$$

2. bounded online exploration

$$
\Delta_k = \Phi_k - \Phi_{k-1}, \qquad
\mathrm{Score}_{\mathrm{online}}(y) = \log p_\theta(y) + \lambda \sum_{k=1}^K \Delta_k
$$

3. final hybrid rerank

$$
T(x) = \sqrt{\mathrm{final\_core\_match}(x) \cdot \mathrm{path\_monotonicity}(x)}
$$

$$
R(x) = \sqrt{\mathrm{pool\_center\_score}(x) \cdot \mathrm{logit\_term}(x)}
$$

$$
H(x) = \sqrt{T(x)R(x)}
$$

其中 `T(x)` 负责“是否沿着 teacher trajectory 稳定前进”，`R(x)` 负责“最终序列是否仍然落在高质量 calibration pool 的中心区域”。

## 关键图表

### Overall 排名

![](./results/final_summary/overall_mean_score_comparison.png)

### MCQ 与 HumanEval 取舍

![](./results/final_summary/mcq_vs_humaneval_tradeoff.png)

### 各任务相对 FP 的差值热图

![](./results/final_summary/task_gap_heatmap.png)

### Hybrid 候选池分数分解

![](./results/final_summary/hybrid_score_scatter.png)

### 校准文本统计

![](./results/final_summary/calibration_text_metrics.png)

## 关键产物

- 最终 HumanEval 合并结果：`./results/qwen3_06b_humaneval_eval_merged.json`
- 最终总评测结果：`./results/qwen3_06b_final_eval_merged.json`
- 最终图表与 summary：`./results/final_summary/`
- hybrid 候选池：`./data/qwen3_06b_hybrid_online_candidates_192x512.jsonl`
- hybrid 最终校准集：`./data/qwen3_06b_hybrid_online_rerank_128x512.jsonl`
- hybrid 候选打分：`./data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.candidate_scores.json`
- hybrid 选择元数据：`./data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json`
- delta-only 旧版 summary：`./results/summary/`
- 正式报告： [REPORT.md](./REPORT.md)

## 主要脚本

- `online_metric_utils.py`: all-block trajectory scorer 与公共工具
- `compute_reference_trajectory.py`: 从 teacher calibration set 提取 prefix trajectory reference
- `guided_decoding_delta_trajectory.py`: online bounded exploration 生成脚本
- `build_hybrid_online_rerank_set.py`: 从 192 条候选中做 rerank、dedup 和最终 top-k 选择
- `quantize_calib_dataset.py`: 使用本地 calibration set 量化
- `evaluate_external_lm_tasks.py`: MCQ + HumanEval 统一评测，现已支持 `--humaneval-batch-size`
- `merge_eval_results.py`: 合并多份评测 json
- `summarize_hybrid_research.py`: 生成最终 summary.json 与所有图表

## Reproduction

### 1. Build teacher trajectory reference

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/compute_reference_trajectory.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl \
  --out-file research/research-20260330/results/self_guided_prefix_reference.json \
  --records-file research/research-20260330/results/self_guided_prefix_reference_records.jsonl \
  --chunk-size 128 \
  --max-samples 128 \
  --loss-mode prefix \
  --strength-std-floor 0.35 \
  --decay-std-floor 0.02 \
  --coverage-std-floor 0.002 \
  --entropy-std-floor 0.01 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```

### 2. Generate the 192-sequence online candidate pool

Part A:

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/guided_decoding_delta_trajectory.py \
  --model /data02/datasets/Qwen3-0.6B \
  --reference-file research/research-20260330/results/self_guided_prefix_reference.json \
  --out-file research/research-20260330/data/qwen3_06b_hybrid_online_candidates_part_a_96x512.jsonl \
  --num-sequences 96 \
  --target-length 512 \
  --chunk-size 128 \
  --num-beams 2 \
  --max-attempts 4096 \
  --guidance-scale 1.0 \
  --loss-mode prefix \
  --repetition-penalty 1.08 \
  --no-repeat-ngram-size 6 \
  --seed 20260330 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```

Part B:

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/guided_decoding_delta_trajectory.py \
  --model /data02/datasets/Qwen3-0.6B \
  --reference-file research/research-20260330/results/self_guided_prefix_reference.json \
  --out-file research/research-20260330/data/qwen3_06b_hybrid_online_candidates_part_b_96x512.jsonl \
  --num-sequences 96 \
  --target-length 512 \
  --chunk-size 128 \
  --num-beams 2 \
  --max-attempts 4096 \
  --guidance-scale 1.0 \
  --loss-mode prefix \
  --repetition-penalty 1.08 \
  --no-repeat-ngram-size 6 \
  --seed 20260331 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```

Merge the two pools:

```bash
cat \
  research/research-20260330/data/qwen3_06b_hybrid_online_candidates_part_a_96x512.jsonl \
  research/research-20260330/data/qwen3_06b_hybrid_online_candidates_part_b_96x512.jsonl \
  > research/research-20260330/data/qwen3_06b_hybrid_online_candidates_192x512.jsonl
```

### 3. Build the final hybrid calibration set

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/build_hybrid_online_rerank_set.py \
  --model /data02/datasets/Qwen3-0.6B \
  --reference-file research/research-20260330/results/self_guided_prefix_reference.json \
  --candidate-file research/research-20260330/data/qwen3_06b_hybrid_online_candidates_192x512.jsonl \
  --out-file research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl \
  --target-size 128 \
  --loss-mode prefix \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```

### 4. Quantize with the hybrid calibration set

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/quantize_calib_dataset.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl \
  --output-dir research/research-20260330/results/qmodel_qwen3_06b_hybrid_online_rerank \
  --scheme W4A16 \
  --seqlen 512 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --trust-remote-code
```

### 5. Run HumanEval with the batched setting

HumanEval 必须使用 batched 配置，否则量化模型会极慢。下列四组命令与最终结果一致：

```bash
CUDA_VISIBLE_DEVICES=4 /data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/evaluate_external_lm_tasks.py \
  --fp-model /data02/datasets/Qwen3-0.6B \
  --quant-model self_guided=research/calib_grad_study_20260323-v2/results/qmodel_qwen3_06b_self_guided \
  --quant-model poe_full=research/calib_grad_study_20260324/results/qmodel_qwen3_06b_poe_full \
  --tasks humaneval \
  --humaneval-batch-size 4 \
  --humaneval-max-batch-size 16 \
  --out-file research/research-20260330/results/qwen3_06b_humaneval_eval_core_sg_poe.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --allow-unsafe-code-eval

CUDA_VISIBLE_DEVICES=5 /data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/evaluate_external_lm_tasks.py \
  --fp-model /data02/datasets/Qwen3-0.6B \
  --quant-model delta_traj_pool_center=research/research-20260330/results/qmodel_qwen3_06b_delta_traj_pool_center \
  --quant-model hybrid_online_rerank=research/research-20260330/results/qmodel_qwen3_06b_hybrid_online_rerank \
  --tasks humaneval \
  --humaneval-batch-size 4 \
  --humaneval-max-batch-size 16 \
  --out-file research/research-20260330/results/qwen3_06b_humaneval_eval_delta_hybrid.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --allow-unsafe-code-eval

CUDA_VISIBLE_DEVICES=6 /data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/evaluate_external_lm_tasks.py \
  --fp-model /data02/datasets/Qwen3-0.6B \
  --quant-model gpqa=research/research-20260330/results/qmodel_qwen3_06b_gpqa \
  --quant-model wikitext2=research/research-20260330/results/qmodel_qwen3_06b_wikitext2 \
  --quant-model mmlu=research/research-20260330/results/qmodel_qwen3_06b_mmlu \
  --tasks humaneval \
  --humaneval-batch-size 4 \
  --humaneval-max-batch-size 16 \
  --out-file research/research-20260330/results/qwen3_06b_humaneval_eval_independent_a.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --allow-unsafe-code-eval

CUDA_VISIBLE_DEVICES=7 /data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/evaluate_external_lm_tasks.py \
  --fp-model /data02/datasets/Qwen3-0.6B \
  --quant-model humaneval=research/research-20260330/results/qmodel_qwen3_06b_humaneval \
  --quant-model gsm8k=research/research-20260330/results/qmodel_qwen3_06b_gsm8k \
  --tasks humaneval \
  --humaneval-batch-size 4 \
  --humaneval-max-batch-size 16 \
  --out-file research/research-20260330/results/qwen3_06b_humaneval_eval_independent_b.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --allow-unsafe-code-eval
```

### 6. Merge all results and generate the final summary

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/merge_eval_results.py \
  --eval-file research/research-20260330/results/qwen3_06b_humaneval_eval_core_sg_poe.json \
  --eval-file research/research-20260330/results/qwen3_06b_humaneval_eval_delta_hybrid.json \
  --eval-file research/research-20260330/results/qwen3_06b_humaneval_eval_independent_a.json \
  --eval-file research/research-20260330/results/qwen3_06b_humaneval_eval_independent_b.json \
  --out-file research/research-20260330/results/qwen3_06b_humaneval_eval_merged.json

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/merge_eval_results.py \
  --eval-file research/research-20260330/results/qwen3_06b_mcq_eval_merged.json \
  --eval-file research/research-20260330/results/qwen3_06b_humaneval_eval_merged.json \
  --out-file research/research-20260330/results/qwen3_06b_final_eval_merged.json

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/summarize_hybrid_research.py \
  --final-eval research/research-20260330/results/qwen3_06b_final_eval_merged.json \
  --mcq-eval research/research-20260330/results/qwen3_06b_mcq_eval_merged.json \
  --hybrid-selected research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl \
  --hybrid-meta research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json \
  --candidate-scores research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.candidate_scores.json \
  --reference-file research/research-20260330/results/self_guided_prefix_reference.json \
  --out-dir research/research-20260330/results/final_summary
```

## Cleanup

如果只保留研究资产而不保留中间模型，可以删除以下目录，而不影响最终报告复现：

- `./results/qmodel_qwen3_06b_hybrid_online_rerank/`
- `./results/qmodel_qwen3_06b_delta_traj_pool_center/`
- `./results/qmodel_qwen3_06b_gpqa/`
- `./results/qmodel_qwen3_06b_wikitext2/`
- `./results/qmodel_qwen3_06b_mmlu/`
- `./results/qmodel_qwen3_06b_humaneval/`
- `./results/qmodel_qwen3_06b_gsm8k/`

代码、jsonl、summary、日志和正式报告应全部保留。