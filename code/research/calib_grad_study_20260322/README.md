# Calibration Gradient Study 20260322

本目录是一次完整、可复现的研究闭环，目标是回答下面两个问题：

1. 不同校准集为什么会导致不同的量化鲁棒性。
2. 能否从“整网 loss 反传到第一个 block 时的梯度响应”中构造一个能筛选更稳健校准集的 metric。

这次研究的核心结论是：

1. 整网 first-block 输入梯度分布与之前 blockwise reconstruction 中看到的梯度均值不是同一种信号。
2. 单看梯度强度不够，既要看“方向是否接近候选池中心”，也要看“强度是否接近候选池的典型尺度”。
3. 用这个 metric 构造的 mixed calibration set 在闭环验证里优于所有单域校准集。

当前最关键的结果文件：

1. results/summary_with_poolmatch/summary_metrics.json
2. results/summary_with_poolmatch/quant_model_mean_ce_gap.png
3. results/cross_domain_eval_with_poolmatch/cross_domain_eval.json
4. results/poolmatch_mix128.jsonl
5. results/poolmatch_mix128.jsonl.meta.json
6. REPORT.md

## 目录说明

- compute_first_block_gradients.py
	- 计算整网 loss 反传到第一个 decoder block 时的输入梯度 profile。
	- 同时保存 first block 内各线性层参数梯度均值，便于和 blockwise reconstruction 对比。
- evaluate_cross_domain_ce.py
	- 评估 FP 模型和多个量化模型在多域数据上的 average CE / PPL。
- summarize_results.py
	- 汇总 whole-model 梯度、blockwise 梯度、跨域 CE 结果，生成图和 summary json。
- prepare_wikitext2_calib.py
	- 生成和其他本地校准集同规格的 wiki 版 128 x 512 校准集。
- build_pool_matched_mixed_set.py
	- 用 pool-matched metric 从多域候选样本里选出 128 条 mixed 校准数据。
- quantize_calib_dataset.py
	- 对指定本地校准集执行 AutoRound 量化。
- REPORT.md
	- 正式研究报告，包含时间顺序、命令、公式推导、实验发现和结论。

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

## 实验执行顺序与命令

### 1. 生成本地 wiki 校准集

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/prepare_wikitext2_calib.py \
	--model /data02/datasets/Qwen3-0.6B \
	--out-file research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl \
	--split train \
	--num-samples 128 \
	--seqlen 512 \
	--trust-remote-code
```

### 2. 计算 whole-model first-block 梯度响应

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/compute_first_block_gradients.py \
	--model /data02/datasets/Qwen3-0.6B \
	--dataset wiki=research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl \
	--dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
	--dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
	--dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
	--dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
	--out-dir research/calib_grad_study_20260322/results/whole_firstblock_gradients \
	--max-samples 128 \
	--max-length 512 \
	--device cuda:0 \
	--dtype bfloat16 \
	--trust-remote-code
```

### 3. 评估已有单域量化模型的跨域 CE/PPL

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/evaluate_cross_domain_ce.py \
	--fp-model /data02/datasets/Qwen3-0.6B \
	--quant-model wiki=qmodel_qwen3_06b_wiki \
	--quant-model gsm8k=qmodel_qwen3_06b_gsm8k \
	--quant-model mmlu=qmodel_qwen3_06b_mmlu \
	--quant-model humaneval=qmodel_qwen3_06b_humaneval \
	--quant-model gpqa=qmodel_qwen3_06b_gpqa \
	--dataset wiki=research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl \
	--dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
	--dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
	--dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
	--dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
	--out-dir research/calib_grad_study_20260322/results/cross_domain_eval \
	--max-samples 128 \
	--max-length 512 \
	--device cuda:0 \
	--dtype bfloat16 \
	--trust-remote-code
```

### 4. 汇总 whole-model 与 blockwise 信号差异

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/summarize_results.py \
	--gradient-root research/calib_grad_study_20260322/results/whole_firstblock_gradients \
	--cross-domain-eval research/calib_grad_study_20260322/results/cross_domain_eval/cross_domain_eval.json \
	--blockwise-grad wiki=qwen3_06b_wiki_block0_gradmean.pth \
	--blockwise-grad gsm8k=qwen3_06b_gsm8k_block0_gradmean.pth \
	--blockwise-grad mmlu=qwen3_06b_mmlu_block0_gradmean.pth \
	--blockwise-grad humaneval=qwen3_06b_humaneval_block0_gradmean.pth \
	--blockwise-grad gpqa=qwen3_06b_gpqa_block0_gradmean.pth \
	--out-dir research/calib_grad_study_20260322/results/summary
```

### 5. 用 pool-matched metric 生成 mixed 校准集

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/build_pool_matched_mixed_set.py \
	--gradient-root research/calib_grad_study_20260322/results/whole_firstblock_gradients \
	--dataset wiki=research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl \
	--dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
	--dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
	--dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
	--dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
	--out-file research/calib_grad_study_20260322/results/poolmatch_mix128.jsonl \
	--target-size 128 \
	--max-per-dataset 40
```

该 mixed set 的来源分布见 results/poolmatch_mix128.jsonl.meta.json：

```text
wiki: 39
gsm8k: 30
mmlu: 25
humaneval: 5
gpqa: 29
```

### 6. 用 mixed 校准集重新量化 0.6B

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/quantize_calib_dataset.py \
	--model /data02/datasets/Qwen3-0.6B \
	--dataset research/calib_grad_study_20260322/results/poolmatch_mix128.jsonl \
	--output-dir research/calib_grad_study_20260322/results/qmodel_qwen3_06b_poolmatch \
	--scheme W4A16 \
	--seqlen 512 \
	--nsamples 128 \
	--iters 200 \
	--batch-size 8 \
	--device-map 0 \
	--trust-remote-code
```

说明：该脚本会显式把工作区根目录插到 sys.path 最前面，避免误用环境里旧版 auto_round 包。

### 7. 闭环评估 mixed 模型

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/evaluate_cross_domain_ce.py \
	--fp-model /data02/datasets/Qwen3-0.6B \
	--quant-model wiki=qmodel_qwen3_06b_wiki \
	--quant-model gsm8k=qmodel_qwen3_06b_gsm8k \
	--quant-model mmlu=qmodel_qwen3_06b_mmlu \
	--quant-model humaneval=qmodel_qwen3_06b_humaneval \
	--quant-model gpqa=qmodel_qwen3_06b_gpqa \
	--quant-model poolmatch=research/calib_grad_study_20260322/results/qmodel_qwen3_06b_poolmatch \
	--dataset wiki=research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl \
	--dataset gsm8k=calib_dataset_128samples_512seqlen/gsm8k_train_calib.json \
	--dataset mmlu=calib_dataset_128samples_512seqlen/mmlu_val_calib.json \
	--dataset humaneval=calib_dataset_128samples_512seqlen/humaneval_calib.json \
	--dataset gpqa=calib_dataset_128samples_512seqlen/gpqa_calib.json \
	--out-dir research/calib_grad_study_20260322/results/cross_domain_eval_with_poolmatch \
	--max-samples 128 \
	--max-length 512 \
	--device cuda:0 \
	--dtype bfloat16 \
	--trust-remote-code
```

### 8. 更新最终汇总结果

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
	research/calib_grad_study_20260322/summarize_results.py \
	--gradient-root research/calib_grad_study_20260322/results/whole_firstblock_gradients \
	--cross-domain-eval research/calib_grad_study_20260322/results/cross_domain_eval_with_poolmatch/cross_domain_eval.json \
	--blockwise-grad wiki=qwen3_06b_wiki_block0_gradmean.pth \
	--blockwise-grad gsm8k=qwen3_06b_gsm8k_block0_gradmean.pth \
	--blockwise-grad mmlu=qwen3_06b_mmlu_block0_gradmean.pth \
	--blockwise-grad humaneval=qwen3_06b_humaneval_block0_gradmean.pth \
	--blockwise-grad gpqa=qwen3_06b_gpqa_block0_gradmean.pth \
	--out-dir research/calib_grad_study_20260322/results/summary_with_poolmatch
```

## 关键结果

来自 results/summary_with_poolmatch/summary_metrics.json：

1. whole-model first-block input profile cosine 几乎恒等，跨域都在 0.9987 到 0.9997 之间。
2. whole-model 梯度与 blockwise gradmean 的同域 cosine 接近 0，说明这两种信号几乎正交。
3. 和跨域量化退化最相关的量不是单独的 strength，而是 pool-centered metric：
	 - strength_match_to_pool vs mean CE gap: Pearson = -0.8448, Spearman = -0.90
	 - pool_matched_grad_robustness vs mean CE gap: Pearson = -0.8379, Spearman = -0.70
4. 闭环量化验证中，mixed 校准集最好：

```text
poolmatch  mean_ce_gap_vs_fp = 0.02940
wiki       mean_ce_gap_vs_fp = 0.04798
mmlu       mean_ce_gap_vs_fp = 0.04810
gpqa       mean_ce_gap_vs_fp = 0.05533
gsm8k      mean_ce_gap_vs_fp = 0.05796
humaneval  mean_ce_gap_vs_fp = 0.07186
```

相对最好单域模型 wiki，poolmatch 把平均 CE gap 再降了 0.01858，约 38.7%。

## 主要输出文件

- results/whole_firstblock_gradients/
	- 每个数据集的 whole-model first-block 梯度响应与 summary。
- results/cross_domain_eval/
	- 五个单域量化模型的跨域 CE/PPL 评估。
- results/summary/
	- 不含 mixed 模型时的初版分析图与 summary。
- results/poolmatch_mix128.jsonl
	- metric-guided mixed calibration set。
- results/qmodel_qwen3_06b_poolmatch/
	- mixed set 重新量化得到的新模型。
- results/cross_domain_eval_with_poolmatch/
	- 加入 mixed 模型后的闭环评估结果。
- results/summary_with_poolmatch/
	- 最终版图表和 machine-readable summary。

## 建议先看的图

1. results/summary_with_poolmatch/quant_model_mean_ce_gap.png
2. results/summary_with_poolmatch/whole_grad_cosine.png
3. results/summary_with_poolmatch/blockwise_grad_cosine.png
4. results/summary_with_poolmatch/input_profile_cosine.png

如果需要完整推导、研究过程和讨论，看 REPORT.md。