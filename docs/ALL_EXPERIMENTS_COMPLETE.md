# 实验完整记录

> 本文件记录仓库内新增或复核过的实验，包含成功和失败结果，避免重复踩坑。详细执行日志见 `docs/experiment_execution_log.md`。

## 2026-07-14：P0 LALW loss-scalar no-op 机制审计与 checkpoint diff

### 实验目的

验证当前 `research_0612` 的 LALW 实现是否在默认 AutoRound SignSGD 优化器下真实改变优化轨迹。

### 方法原理

审计 `quantize_adaptive.py`、`BaseCompressor` 和 `SignSGD` 的实际代码路径；用一个最小 torch 参数优化例子比较 `alpha=1.0` 与 `alpha=7.0` 的更新轨迹、best step 和梯度符号；再运行真实 AutoRound tiny checkpoint diff，对比 current-alpha LALW 与 alpha=1 LALW 的 safetensors 权重。

### 关键参数

| 参数 | 值 |
|---|---|
| AutoRound 源码 | `code/auto_round/` |
| 默认 optimizer | `SignSGD` |
| 默认 momentum | `0.0` |
| toy alpha | `1.0` vs `7.0` |
| toy steps | 5 |
| toy lr | 0.01 |
| weight decay | 0 |
| checkpoint diff model | `/data01/datasets/Qwen3-8B` |
| checkpoint diff dataset | `code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True` |
| checkpoint diff setting | `seqlen=64, nsamples=2, iters=2, batch_size=1, seed=42` |

### 结果数据

toy SignSGD：

| momentum | final params 是否一致 | best step 是否一致 | 梯度符号是否一致 |
|---:|---|---|---|
| 0.0 | 是 | 是 | 是 |
| 0.9 | 是 | 是 | 是 |

真实 checkpoint diff：

| 指标 | 结果 |
|---|---:|
| current-alpha checkpoint | `code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_current_tiny/` |
| alpha=1 checkpoint | `code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_alpha1_tiny/` |
| diff summary | `code/research_rkd/research_0612/results_p0_noop/p0_checkpoint_diff_summary.json` |
| safetensors shard 数 | 7 |
| tensor 总数 | 903 |
| 完全一致 tensor 数 | 903 |
| 不同 tensor 数 | 0 |
| 最大绝对差 | 0.0 |
| 非零差异元素数 | 0 |

完整命令和输出摘要已写入 `docs/experiment_execution_log.md` 的 P0 章节。

### 结论

在当前默认 `SignSGD + momentum=0 + positive alpha_weight` 配置下，LALW 的 loss-scalar 版本已被 tiny checkpoint diff 确认为 no-op。论文方法应转向 LALR 或其他会改变更新轨迹的实现，不能把当前 loss-scalar LALW 作为主要贡献。

## 2026-07-14：P1 LALR 最小实现与 tiny checkpoint diff

### 实验目的

验证把层难度从 loss scalar 改为 learning-rate scalar 后，是否能真实改变 AutoRound / SignSGD 的优化轨迹和最终 checkpoint。

### 方法原理

新增 `lalr` / `lalr_als` adaptive mode。对中间层使用：

```text
effective_middle_lr(layer) = middle_lr * clip(alpha_weight(layer), lalr_min_scale, lalr_max_scale)
```

同时 `lalr` 不再对 hidden loss 乘 `alpha_weight`，避免重复使用 no-op loss-scalar 机制。

### 关键参数

| 参数 | 值 |
|---|---|
| mode | `lalr` |
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| seqlen / nsamples / iters / batch_size | `64 / 2 / 2 / 1` |
| lalr_min_scale | 0.25 |
| lalr_max_scale | 4.0 |
| 对比 baseline | `lalw_arabic_alpha1_tiny` |

### 结果数据

单元测试：

| 测试命令 | 结果 |
|---|---|
| `python -m pytest -q code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py` | 3 passed |

checkpoint diff：

| 指标 | 结果 |
|---|---:|
| LALR checkpoint | `code/research_rkd/research_0612/results_p1_lalr/models/lalr_arabic_current_tiny/` |
| diff summary | `code/research_rkd/research_0612/results_p1_lalr/p1_lalr_vs_alpha1_diff_summary.json` |
| tensor 总数 | 903 |
| 完全一致 tensor 数 | 791 |
| 不同 tensor 数 | 112 |
| 非零差异元素数 | 164,072,128 |
| 最大绝对差 | 4,294,722,048.0 |

### 结论

LALR tiny diff 已证明 layer-adaptive lr 会真实改变 checkpoint，不是 P0 那种 no-op。下一步应运行 Arabic 7-task smoke，判断这种变化是否有下游收益；如果没有收益，则需要做 lr scale clip / sqrt-alpha / raw-alpha 消融，而不是直接扩展到完整主表。

## 2026-07-14：P2 LALR Arabic 正式量化与 smoke3

### 实验目的

验证 LALR 在正式 Qwen3-8B W4A16 量化设置下是否能带来下游任务收益。

### 方法原理

使用 `lalr` 模式，将每层 `alpha_weight` 通过 clip 后乘到中间层学习率上，不再乘 hidden loss。

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| lalr_min_scale / lalr_max_scale | `0.25 / 4.0` |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p2_lalr/models/lalr_arabic/` |
| tuning time | 450.30s |
| peak vram | 7.38GB |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |

### 结论

LALR 单独虽然能改变 checkpoint，但当前 `[0.25, 4.0]` clip 设置在 Arabic smoke3 上低于 `als_arabic` 和 `lalw_als_arabic`。后续必须优先验证 `lalr_als`，并准备对 `rho`、clip 范围或 alpha 公式做消融。TruthfulQA 当前因 lm-eval/HF URI 兼容问题未纳入 smoke3，需单独修复后补跑。

## 2026-07-14：P3 LALR+ALS Arabic 正式量化与 smoke3

### 实验目的

验证 `lalr_als` 是否能结合 LALR 的真实 checkpoint 变化与 ALS 的 loss selection 收益，从而超过 `als_arabic` 或 `lalw_als_arabic`。

### 方法原理

在 `lalr_als` 中，中间层不再对 hidden loss 乘 `alpha_weight`，而是将 `alpha_weight` 经 clip 后乘到每层学习率上；同时沿用 ALS 的 Huber/MSE 分层选择。

```text
effective_middle_lr(layer) = middle_lr * clip(alpha_weight(layer), 0.25, 4.0)
```

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| lalr_min_scale / lalr_max_scale | `0.25 / 4.0` |
| ALS selection | 18 Huber / 18 MSE |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p2_lalr/models/lalr_als_arabic/` |
| tuning time | 447.07s |
| peak vram | 7.28GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |
| `lalr_als_arabic` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |

关键 delta：

| 对比 | delta |
|---|---:|
| `lalr_als_arabic` vs `als_arabic` | -0.0062 |
| `lalr_als_arabic` vs `lalw_als_arabic` | -0.0026 |
| `lalr_als_arabic` vs `lalr_arabic` | +0.0044 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p2_lalr/eval.lalr_als_arabic.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p2_lalr/p2_lalr_als_arabic_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p2_lalr/logs/quantize_lalr_als_arabic.log` |
| eval log | `code/research_rkd/research_0612/results_p2_lalr/logs/eval_lalr_als_arabic_smoke3.log` |

### 结论

`lalr_als` 比 `lalr` 单独更好，说明 ALS 部分仍有贡献；但当前 `[0.25, 4.0]` LALR 缩放仍低于 `als_arabic` 和 `lalw_als_arabic`。因此这条配置不能作为论文主结果继续扩表，应先做 LALR scale/rho/sqrt-alpha 消融，找到能超过 `lalw_als_arabic` 或 `als_arabic` 的配置后再补完整 7 任务和多 seed。

## 2026-07-14：P4-a LALR+ALS clip `[0.5, 2.0]` 缩放消融

### 实验目的

验证 P3 的 `[0.25, 4.0]` LALR 缩放是否过强。P4-a 将每层 LR multiplier 限制到 `[0.5, 2.0]`，测试更保守的 layer-adaptive LR 是否更稳。

### 方法原理

沿用 `lalr_als`，只调整 clip：

```text
effective_middle_lr(layer) = middle_lr * clip(alpha_weight(layer), 0.5, 2.0)
```

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| lalr_min_scale / lalr_max_scale | `0.5 / 2.0` |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_clip0p5_2p0/` |
| tuning time | 444.88s |
| peak vram | 7.28GB |
| quantized layers | 252 / 253 |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| `lalr_als_arabic` `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |

关键 delta：

| 对比 | delta |
|---|---:|
| `[0.5,2.0]` vs `[0.25,4.0]` | +0.0033 |
| `[0.5,2.0]` vs `lalw_als_arabic` | +0.0007 |
| `[0.5,2.0]` vs `als_arabic` | -0.0028 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_clip0p5_2p0.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4a_lalr_als_clip0p5_2p0_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_clip0p5_2p0.log` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_clip0p5_2p0_smoke3.log` |

### 结论

P4-a 通过第一 gate，超过 `lalw_als_arabic`，但未通过第二 gate，仍低于 `als_arabic`。这说明更保守的 LALR clip 确实修复了一部分 P3 的退化，但还不足以作为最终主方法。下一步继续 P4-b：`lalr_als` clip `[0.25, 2.0]`。

## 2026-07-14：P4-b LALR+ALS clip `[0.25, 2.0]` 缩放消融

### 实验目的

验证在限制高 alpha 放大的同时，保留低 alpha 抑制是否能进一步优于 P4-a。

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| lalr_min_scale / lalr_max_scale | `0.25 / 2.0` |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_clip0p25_2p0/` |
| tuning time | 448.81s |
| peak vram | 7.41GB |
| quantized layers | 252 / 253 |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| `lalr_als_arabic` `[0.25,2.0]` | 0.7160 | 0.5580 | 0.4720 | 0.5820 |

关键 delta：

| 对比 | delta |
|---|---:|
| `[0.25,2.0]` vs `[0.5,2.0]` | -0.0040 |
| `[0.25,2.0]` vs `lalw_als_arabic` | -0.0032 |
| `[0.25,2.0]` vs `als_arabic` | -0.0068 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_clip0p25_2p0.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4b_lalr_als_clip0p25_2p0_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_clip0p25_2p0.log` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_clip0p25_2p0_smoke3.log` |

### 结论

P4-b 失败，未通过第一 gate，且明显低于 P4-a。低 alpha 抑制在当前配置下不可靠，主要拖累 MathQA。后续不扩展 `[0.25,2.0]`，继续测试 sqrt-alpha 或 rho-mix。

## 2026-07-14：P4-c sqrt-alpha LALR+ALS clip `[0.5, 2.0]`

### 实验目的

验证 sqrt-alpha 是否能在保留层难度排序的同时压缩动态范围，从而优于 raw alpha clip。

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| lalr_scale_mode | `sqrt` |
| lalr_min_scale / lalr_max_scale | `0.5 / 2.0` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| valid calibration samples | 86 / 128 |

### 代码验证

| 验证 | 结果 |
|---|---|
| `pytest -q code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py` | 5 passed |
| `py_compile quantize_adaptive.py test_quantize_adaptive_lalr.py` | passed |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_sqrt_clip0p5_2p0/` |
| tuning time | 476.31s |
| peak vram | 7.41GB |
| quantized layers | 252 / 253 |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| sqrt `[0.5,2.0]` | 0.7130 | 0.5589 | 0.4754 | 0.5824 |

关键 delta：

| 对比 | delta |
|---|---:|
| sqrt `[0.5,2.0]` vs raw `[0.5,2.0]` | -0.0036 |
| sqrt `[0.5,2.0]` vs `lalw_als_arabic` | -0.0028 |
| sqrt `[0.5,2.0]` vs `als_arabic` | -0.0064 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_sqrt_clip0p5_2p0.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4c_lalr_als_sqrt_clip0p5_2p0_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_sqrt_clip0p5_2p0.log` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_sqrt_clip0p5_2p0_smoke3.log` |

### 结论

P4-c 失败。sqrt-alpha 没有超过 raw `[0.5,2.0]`，也没有通过第一 gate。当前最佳 LALR 配置仍是 raw clip `[0.5,2.0]`，但它仍低于 `als_arabic`。

## 2026-07-14：P4-d rho_mix 0.25 LALR+ALS clip `[0.5, 2.0]`

### 实验目的

验证把 LALR scale 拉回 1 附近后，是否可以比 raw `[0.5,2.0]` 更稳。P4-d 使用 `rho_mix`，rho=`0.25`，实际 scale 范围为 0.875 到 1.250。

### 方法原理

```text
clipped = clip(alpha_weight, 0.5, 2.0)
scale = 1 + rho * (clipped - 1)
```

rho=`0.25` 时，层间学习率差异被压缩为原 raw clip 的四分之一，用来判断 P4-a 是否仍然“扰动过强”。

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| lalr_scale_mode | `rho_mix` |
| lalr_rho | 0.25 |
| lalr_min_scale / lalr_max_scale | `0.5 / 2.0` |
| actual scale range | 0.875 - 1.250 |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p25_clip0p5_2p0/` |
| tuning time | 445.83s |
| peak vram | 7.38GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| sqrt `[0.5,2.0]` | 0.7130 | 0.5589 | 0.4754 | 0.5824 |
| rho_mix 0.25 `[0.5,2.0]` | 0.7174 | 0.5555 | 0.4744 | 0.5824 |

关键 delta：

| 对比 | delta |
|---|---:|
| rho_mix 0.25 vs raw `[0.5,2.0]` | -0.0036 |
| rho_mix 0.25 vs `lalw_als_arabic` | -0.0028 |
| rho_mix 0.25 vs `als_arabic` | -0.0064 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_rhomix0p25_clip0p5_2p0.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4d_lalr_als_rhomix0p25_clip0p5_2p0_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_rhomix0p25_clip0p5_2p0.log` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_rhomix0p25_clip0p5_2p0_smoke3.log` |

### 结论

P4-d 失败。rho_mix 0.25 虽然让 MMLU 达到 0.7174，但 ARC-C 和 MathQA 下滑，最终均值 0.5824，低于 P4-a raw `[0.5,2.0]` 的 0.5860，也低于 `lalw_als_arabic` 和 `als_arabic`。这说明“把 LALR 信号弱化到接近 1”没有解决问题；当前最佳 LALR 配置仍是 P4-a。下一步继续 P4-e rho_mix 0.5，作为 rho-mix 消融的最后一个点。

## 2026-07-14：P4-e rho_mix 0.5 LALR+ALS clip `[0.5, 2.0]`

### 实验目的

验证中等强度的 rho_mix LALR 是否优于 P4-a raw clip 和 P4-d rho=0.25。P4-e 使用 rho=`0.5`，实际 scale 范围为 0.750 到 1.500。

### 方法原理

```text
clipped = clip(alpha_weight, 0.5, 2.0)
scale = 1 + 0.5 * (clipped - 1)
```

这个设置保留一半的 raw LALR 层间差异，避免 P3 `[0.25,4.0]` 过强，同时又比 P4-d 的 rho=0.25 更有辨识度。

### 关键参数

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | Arabic |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| lalr_scale_mode | `rho_mix` |
| lalr_rho | 0.5 |
| lalr_min_scale / lalr_max_scale | `0.5 / 2.0` |
| actual scale range | 0.750 - 1.500 |
| valid calibration samples | 86 / 128 |

### 结果数据

量化：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p5_clip0p5_2p0/` |
| tuning time | 444.65s |
| peak vram | 7.31GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

smoke3：

| 方法 | MMLU | ARC-C | MathQA | 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| rho_mix 0.25 `[0.5,2.0]` | 0.7174 | 0.5555 | 0.4744 | 0.5824 |
| rho_mix 0.5 `[0.5,2.0]` | 0.7196 | 0.5751 | 0.4750 | 0.5899 |

关键 delta：

| 对比 | delta |
|---|---:|
| rho_mix 0.5 vs raw `[0.5,2.0]` | +0.0039 |
| rho_mix 0.5 vs rho_mix 0.25 | +0.0075 |
| rho_mix 0.5 vs `lalw_als_arabic` | +0.0046 |
| rho_mix 0.5 vs `als_arabic` | +0.0011 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.smoke3.json` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4e_lalr_als_rhomix0p5_clip0p5_2p0_smoke3_comparison.json` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_rhomix0p5_clip0p5_2p0.log` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_smoke3.log` |

### 结论

P4-e 通过第一 gate 和第二 gate，是当前最佳 LALR 配置。它超过 `lalw_als_arabic` 0.0046，也超过 `als_arabic` 0.0011。收益主要来自 ARC-C，MMLU 接近 `als_arabic`，MathQA 仍弱于 `als_arabic`。下一步必须进入 P5 完整 7-task 验证；在 P5 前不能声称论文级主结果已经成立。

## 2026-07-14：P5 rho_mix 0.5 LALR+ALS 5-task fallback

### 实验目的

验证 P4-e 的最佳 LALR 配置是否能从 smoke3 扩展到更接近主表的标准任务。原计划为 7-task：`agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa`。

### 方法原理

沿用 P4-e：

```text
clipped = clip(alpha_weight, 0.5, 2.0)
scale = 1 + 0.5 * (clipped - 1)
```

即在 ALS 基础上用 layer difficulty 调整 per-layer middle learning rate，实际 scale 范围 0.750 到 1.500。

### 关键参数

| 参数 | 值 |
|---|---|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p5_clip0p5_2p0/` |
| mode | `lalr_als` |
| calibration | Arabic |
| valid calibration samples | 86 / 128 |
| lalr_scale_mode | `rho_mix` |
| lalr_rho | 0.5 |
| lalr_min_scale / lalr_max_scale | `0.5 / 2.0` |
| eval dtype | bfloat16 |
| eval batch size | 16 |

### 执行与阻塞记录

| 阶段 | 状态 | 说明 |
|---|---|---|
| 7-task | 部分完成 | AGIEval、MMLU、GSM8K 完成；BBH 卡在 Hugging Face xet/CAS 下载 `SaylorTwift/bbh`，GPU util 0%，产生 `.incomplete` blob |
| 6-task no-BBH | 失败 | TruthfulQA 复现 `Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'` |
| 5-task no-BBH no-TruthfulQA | 完成 | 任务为 `agieval,mmlu,gsm8k,arc_challenge,mathqa` |

### 结果数据

| 任务 | score |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 5-task mean | 0.6393 |

同口径 5-task 对比：

| 方法 | 5-task mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6481 | -0.0088 |
| W4-MSE Arabic | 0.6312 | +0.0081 |
| LOQ Arabic | 0.6285 | +0.0107 |
| LALW Arabic | 0.6339 | +0.0054 |
| ALS Arabic | 0.6374 | +0.0019 |
| LALW+ALS Arabic | 0.6380 | +0.0013 |
| LALR+ALS rho_mix 0.5 | 0.6393 | 0.0000 |

产物：

| 产物 | 路径 |
|---|---|
| 5-task eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.5task_no_bbh_no_truthfulqa.json` |
| 5-task eval log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_5task_no_bbh_no_truthfulqa.log` |
| comparison summary | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_5task_no_bbh_no_truthfulqa_comparison.json` |
| partial 7-task JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.7task.json` |
| TruthfulQA failure log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_6task_no_bbh.log` |

### 结论

P5 fallback 是小幅正结果：在相同 5 个任务上，LALR+ALS rho_mix 0.5 超过 ALS +0.0019，超过历史 LALW+ALS +0.0013。该段为当时的阶段性记录；后续 P5-c/P5-d 已补齐 TruthfulQA 和 BBH，并在完整 7-task 上否定了 LALR 主 claim。

## 2026-07-14：P5-b/P5-c 评测环境修复

### 实验目的

补齐 P5 主表的两个环境阻塞项：BBH 的 Hugging Face xet/CAS 下载阻塞，以及 TruthfulQA 的失效 dataset URI。

### 方法与关键参数

BBH 使用 no-xet 环境重跑：

| 参数 | 值 |
|---|---|
| `HF_HUB_DISABLE_XET` | `1` |
| `HF_HUB_ENABLE_HF_TRANSFER` | `0` |
| `HF_DATASETS_CACHE` | `code/research_rkd/research_0612/results_p5_lalr_full/hf_cache_no_xet` |
| 当前任务 | `agieval,mmlu,gsm8k,bbh,arc_challenge,mathqa` |

TruthfulQA 使用 repo-local lm-eval override：

| 项 | 值 |
|---|---|
| include path | `code/research_rkd/research_0612/lm_eval_tasks` |
| task | `truthfulqa_mc2` |
| dataset_path | `truthfulqa/truthful_qa` |
| eval script 参数 | `--lm-eval-include-path code/research_rkd/research_0612/lm_eval_tasks` |

### 当前结果

| 项 | 状态 |
|---|---|
| BBH | 已越过原 xet/CAS 下载失败点，正在标准 `generate_until` 阶段运行 |
| TruthfulQA dataset | 817 条 validation 可加载 |
| TruthfulQA task | 本地 `truthfulqa_mc2` YAML 被 TaskManager 命中 |
| TruthfulQA metric | `process_results_mc2` smoke 通过 |
| TruthfulQA eval | 已完成，score = 0.543094 |
| 6-task no-BBH merged | 已完成，mean = 0.623247 |

### 结论

P5 的 TruthfulQA 阻塞已解除。TruthfulQA 单项对 LALR+ALS rho_mix 0.5 不利：0.5431 低于 ALS 0.5461 和 LALW+ALS 0.5465。合并后的 6-task no-BBH 均值为 0.623247，仍略高于 ALS +0.00110、略高于历史 LALW+ALS +0.00051，但优势已经很薄。该段为补齐 BBH 前的阶段性记录；后续 P5-d 已完成完整 7-task 并给出失败 gate。

## 2026-07-14：P5-d rho_mix 0.5 LALR+ALS 完整 7-task 收敛

### 实验目的

补齐 BBH 和 TruthfulQA 后，对 P4-e 最佳配置 `lalr_als_arabic_rhomix0p5_clip0p5_2p0` 做完整标准 7-task 判断。

### 关键结果

| 任务 | score |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| BBH | 0.7431 |
| TruthfulQA | 0.5431 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 7-task mean | 0.6404 |

同口径 7-task 对比：

| 方法 | 7-task mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6544 | -0.0141 |
| W4-MSE Arabic | 0.6384 | +0.0020 |
| LOQ Arabic | 0.6336 | +0.0067 |
| LALW Arabic | 0.6384 | +0.0020 |
| ALS Arabic | 0.6428 | -0.0025 |
| LALW+ALS Arabic | 0.6450 | -0.0046 |
| LALR+ALS rho_mix 0.5 | 0.6404 | 0.0000 |

产物：

| 产物 | 路径 |
|---|---|
| 6-task no-TruthfulQA eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.6task_no_truthfulqa.json` |
| 6-task no-TruthfulQA comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_6task_no_truthfulqa_comparison.json` |
| 7-task merged eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.7task_merged.json` |
| 7-task merged comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_7task_merged_comparison.json` |

### 结论

P5 gate 失败。LALR+ALS rho_mix 0.5 的完整 7-task 均值低于 ALS 和 LALW+ALS，不能作为论文主结果。它仍比 W4-MSE、LOQ、LALW 略高，但幅度不足，且主要负项来自 BBH 和 TruthfulQA。

最终研究判断：LALR 机制本身是有效的，因为 P1 已证明它能改变 checkpoint，P4-e 也显示局部任务可提升；但它不是稳定的主方法。论文主线不应围绕 LALR 展开，除非后续提出新的约束或任务自适应策略并重新通过完整 7-task。
