# Calibration Gradient Study 20260323

本目录用于开展“整网每个 decoder block 的输入梯度强度”研究，并把实验脚本、图表、量化结果和最终报告统一收敛到同一个目录下。

## 研究目标

1. 统计 Qwen3-0.6B 在不同校准域上，整网 loss 反传到每一个 block 输入位置时的梯度强度分布。
2. 分析层间梯度强度如何随深度变化，并用更细的图表和统计量支撑结论。
3. 尝试两种基于梯度响应的样本挑选方法：
   - 候选池中心匹配
   - 不依赖候选池先验统计的单样本 prior-free 指标
4. 在 5 到 8 个外部测试集上验证：梯度响应挑选出的 mixed calibration set 是否比单域校准集更稳健。

## 核心脚本

- compute_all_block_gradients.py
  - 采集每个样本在 28 个 decoder block 输入处的梯度强度。
- build_gradient_selected_mixed_sets.py
  - 构建 pool-center 与 prior-free 两种 mixed calibration set。
- quantize_calib_dataset.py
  - 用指定 calibration jsonl 量化模型。
- evaluate_external_lm_tasks.py
  - 在本地缓存的离线多项选择测试集上评测 FP 和多个量化模型。
- summarize_study.py
  - 生成层级热力图、策略对比图和综合 summary json。

## 运行环境

统一使用 calib_bench：

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python ...
```

基础模型：

```bash
/data02/datasets/Qwen3-0.6B
```

已有单域量化模型：

```bash
qmodel_qwen3_06b_wiki
qmodel_qwen3_06b_gsm8k
qmodel_qwen3_06b_mmlu
qmodel_qwen3_06b_humaneval
qmodel_qwen3_06b_gpqa
```

## 建议执行顺序

### 1. 生成 wiki 校准集

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/prepare_wikitext2_calib.py \
  --model /data02/datasets/Qwen3-0.6B \
  --out-file research/calib_grad_study_20260323/data/wikitext2_train_calib_128_512.jsonl \
  --split train \
  --num-samples 128 \
  --seqlen 512 \
  --trust-remote-code
```

### 2. 计算全网 block 输入梯度

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/compute_all_block_gradients.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset wiki=research/calib_grad_study_20260323/data/wikitext2_train_calib_128_512.jsonl \
  --dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
  --dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
  --dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
  --dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
  --out-dir research/calib_grad_study_20260323/results/all_block_gradients \
  --max-samples 128 \
  --max-length 512 \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```

### 3. 构建两种 mixed calibration set

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/build_gradient_selected_mixed_sets.py \
  --gradient-root research/calib_grad_study_20260323/results/all_block_gradients \
  --dataset wiki=research/calib_grad_study_20260323/data/wikitext2_train_calib_128_512.jsonl \
  --dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
  --dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
  --dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
  --dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
  --out-dir research/calib_grad_study_20260323/results/selected_sets \
  --target-size 128 \
  --max-per-dataset 40
```

### 4. 分别量化两种 mixed set

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/quantize_calib_dataset.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset research/calib_grad_study_20260323/results/selected_sets/pool_center_mix128.jsonl \
  --output-dir research/calib_grad_study_20260323/results/qmodel_qwen3_06b_pool_center \
  --scheme W4A16 \
  --seqlen 512 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --trust-remote-code

/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/quantize_calib_dataset.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset research/calib_grad_study_20260323/results/selected_sets/prior_free_mix128.jsonl \
  --output-dir research/calib_grad_study_20260323/results/qmodel_qwen3_06b_prior_free \
  --scheme W4A16 \
  --seqlen 512 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --trust-remote-code
```

### 5. 外部任务泛化评测

推荐离线任务：arc_easy,arc_challenge,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/evaluate_external_lm_tasks.py \
  --fp-model /data02/datasets/Qwen3-0.6B \
  --quant-model wiki=qmodel_qwen3_06b_wiki \
  --quant-model gsm8k=qmodel_qwen3_06b_gsm8k \
  --quant-model mmlu=qmodel_qwen3_06b_mmlu \
  --quant-model humaneval=qmodel_qwen3_06b_humaneval \
  --quant-model gpqa=qmodel_qwen3_06b_gpqa \
  --quant-model pool_center=research/calib_grad_study_20260323/results/qmodel_qwen3_06b_pool_center \
  --quant-model prior_free=research/calib_grad_study_20260323/results/qmodel_qwen3_06b_prior_free \
  --tasks arc_easy,arc_challenge,pubmedqa,medqa,ceval_computer_network,ceval_college_physics,cmmlu_astronomy,cmmlu_machine_learning \
  --out-file research/calib_grad_study_20260323/results/external_eval/external_tasks.json \
  --batch-size 8 \
  --max-batch-size 16 \
  --dtype bfloat16 \
  --device-map cuda:0 \
  --trust-remote-code
```

### 6. 汇总图表与最终 summary

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/calib_grad_study_20260323/summarize_study.py \
  --gradient-root research/calib_grad_study_20260323/results/all_block_gradients \
  --selection-dir research/calib_grad_study_20260323/results/selected_sets \
  --external-eval research/calib_grad_study_20260323/results/external_eval/external_tasks.json \
  --out-dir research/calib_grad_study_20260323/results/summary
```

最终报告请写入 REPORT.md，并引用 results/summary 下的图表。