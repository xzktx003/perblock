# calib_grad_study_20260323-v2

本目录保存 20260323-v2 的 data-free / self-generated calibration 研究代码、结果和图表。

## 主要脚本

- generate_self_guided_candidates.py: 数据自由自生成候选池
- compute_all_block_gradients.py: 整网 block 输入梯度统计
- build_generated_calibration_sets.py: 生成池上的 guided / prior-free / random 筛样
- quantize_calib_dataset.py: 量化脚本
- evaluate_external_lm_tasks.py: 离线多任务评测
- summarize_v2_study.py: 图表与汇总

## 关键结果路径

- 自生成候选池: ./data/self_gen_pool_160x512.jsonl
- 梯度统计: ./results/all_block_gradients/
- 筛样结果: ./results/selected_sets/
- 量化模型:
  - ./results/qmodel_qwen3_06b_self_guided/
  - ./results/qmodel_qwen3_06b_self_prior_free/
  - ./results/qmodel_qwen3_06b_self_random/
- 外部评测: ./results/external_eval/external_eval_full_limit20.json
- 图表与汇总: ./results/summary/
- 正式报告: ./REPORT.md

## 复现实验命令

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py \
  --model /data02/datasets/Qwen3-0.6B \
  --out-file research/calib_grad_study_20260323-v2/data/self_gen_pool_160x512.jsonl \
  --num-sequences 160 \
  --target-length 512 \
  --prefix-min 4 \
  --prefix-max 8 \
  --max-attempts 4096 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python research/calib_grad_study_20260323-v2/compute_all_block_gradients.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset self_gen=research/calib_grad_study_20260323-v2/data/self_gen_pool_160x512.jsonl \
  --out-dir research/calib_grad_study_20260323-v2/results/all_block_gradients \
  --max-samples 160 \
  --max-length 512 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py \
  --candidate-file research/calib_grad_study_20260323-v2/data/self_gen_pool_160x512.jsonl \
  --gradient-root research/calib_grad_study_20260323-v2/results/all_block_gradients \
  --dataset-name self_gen \
  --out-dir research/calib_grad_study_20260323-v2/results/selected_sets \
  --target-size 128
```