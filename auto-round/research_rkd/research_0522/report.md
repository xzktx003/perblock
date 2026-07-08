# 2026-05-22 有偏校准集下 MSE vs Overlap 实验报告

## 本轮范围

本轮先收敛到一组最直接的对照：Qwen3-8B + W4，只比较原始校准集和 WikiText2 两种数据源，在相同三任务上对比 MSE 与 overlap 目标。

这里的“原始校准集”直接复用 0519 已完成结果，对应 AutoRound 默认使用的 NeelNanda/pile-10k；“WikiText2”是本轮新补跑的有偏文本校准集。

## 固定实验设置

- 模型：Qwen3-8B (/data01/datasets/Qwen3-8B)
- bit：W4
- 任务：MMLU，TruthfulQA MC2，ARC Challenge
- AutoRound：group_size=128，seqlen=512，nsamples=128，iters=200，batch_size=8
- Overlap 目标：temperature=0.5，topk=64，num_positions=32，head_focus=0.2，abnormal_peak=0.2
- GPU：仅使用 0 号卡

## 校准集

- 原始校准集：NeelNanda/pile-10k（复用 research_rkd/research_0519 已完成结果）
- WikiText2：research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl

## 总览表

| 校准集 | FP 均值 | MSE 均值 | Overlap 均值 | Overlap-MSE | Probe MSE overlap | Probe Overlap overlap | Probe Δ | 任务胜/负/平 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始校准集（pile-10k） | 0.6125 | 0.6133 | 0.5958 | -0.0175 | 0.8768 | 0.9269 | 0.0501 | 0/3/0 |
| WikiText2 | 0.6125 | 0.5971 | 0.5945 | -0.0027 | 0.9036 | 0.9187 | 0.0151 | 1/2/0 |

说明：

- 均值只按本轮共同任务 MMLU、TruthfulQA MC2、ARC Challenge 计算，避免和 0519 的六任务均值混用。
- “任务胜/负/平”按 overlap 相对 MSE 在三个共同任务上的逐项比较统计。

## 三任务明细

| 校准集 | 目标 | MMLU | TruthfulQA MC2 | ARC Challenge | 三任务均值 |
| --- | --- | --- | --- | --- | --- |
| 原始校准集（pile-10k） | FP | 0.7295 | 0.5441 | 0.5640 | 0.6125 |
| 原始校准集（pile-10k） | MSE | 0.7219 | 0.5412 | 0.5768 | 0.6133 |
| 原始校准集（pile-10k） | Overlap+Head+Peak | 0.7104 | 0.5385 | 0.5384 | 0.5958 |
| WikiText2 | FP | 0.7295 | 0.5441 | 0.5640 | 0.6125 |
| WikiText2 | MSE | 0.7211 | 0.5303 | 0.5401 | 0.5971 |
| WikiText2 | Overlap+Head+Peak | 0.7065 | 0.5379 | 0.5392 | 0.5945 |

## 分析

- 把校准集从 pile-10k 换成 WikiText2 后，MSE 三任务均值从 0.6133 降到 0.5971，说明这组三任务对偏置文本校准集确实更敏感。
- overlap 在 WikiText2 上仍未整体超过 MSE，但相对 MSE 的均值差只剩 -0.0027，明显小于 pile-10k 下的 -0.0175，说明它在有偏校准集上更接近“止损”而不是继续放大损失。
- 最明显的修复点出现在 TruthfulQA MC2：WikiText2 下 overlap 比 MSE 回升 0.0076；ARC Challenge 基本打平，仅差 -0.0009；MMLU 仍然落后 0.0146。
- probe overlap 在两组校准集上都高于 MSE，但 downstream 收益并不自动等价。pile-10k 的 probe Δ 更大（+0.0501），却没有转成任务分数优势；WikiText2 的 probe Δ 只有 +0.0151，但任务侧已经能看到更明显的“缩小相对 MSE 劣势”。

## 当前结论

在这轮先跑的 WikiText2 对比里，overlap 还没有把三任务均值拉到高于 MSE，但已经表现出比 pile-10k 更强的抗偏置能力：MSE 本身掉得更明显时，overlap 至少能把均值差从 -0.0175 缩到 -0.0027，并在 TruthfulQA MC2 上实现正向回补。

如果后续继续扩展到 GSM8K-Train 或 MMLU-Val，优先看它们是否复现同样的现象：MSE 在偏置校准集上先掉，overlap 再把其中一部分差距拉回来。
