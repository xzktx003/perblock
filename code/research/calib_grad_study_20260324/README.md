# calib_grad_study_20260324

本目录保存 20260324 的 token-level guided decoding calibration 研究代码、结果和报告。

## 主要脚本

- guided_decoding_calibration.py: 在线 chunk-level beam guidance 生成校准集
- quantize_calib_dataset.py: 量化脚本
- evaluate_external_lm_tasks.py: 外部离线多任务评测
- REPORT.md: 正式研究报告

## 研究目标

相对于 20260323-v2 的 sequence-level 候选池重排，本轮把 all-block 响应 metric 前移到解码期间：

1. 每生成一个固定长度 chunk，就对当前 beam prefix 计算局部 all-block 输入梯度响应。
2. 用 product-of-experts 形式，把语言模型 beam posterior 与梯度几何 posterior 融合。
3. 不再依赖“先生成一大池完整句子，再离线筛选”的主流程，而是在生成阶段直接引导句子朝量化更稳健的方向推进。

## 建议命令

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python research/calib_grad_study_20260324/guided_decoding_calibration.py \
  --model /data02/datasets/Qwen3-0.6B \
  --out-file research/calib_grad_study_20260324/data/qwen3_06b_poe_full_128x512.jsonl \
  --strategy poe_full \
  --num-sequences 128 \
  --target-length 512 \
  --chunk-size 64 \
  --num-beams 3 \
  --bootstrap-out research/calib_grad_study_20260324/results/bootstrap_prior_qwen3_06b.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --trust-remote-code
```