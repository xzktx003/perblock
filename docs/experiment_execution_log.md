# Per-Block 实验执行日志

> 目的：按 `docs/experiment_data_and_plan.md` 从 P0 到 P5 持续推进实验，并把每轮命令、产物、结果和结论集中记录在这里。本文档是执行台账，不替代最终论文表格。

## 0. 当前执行状态

| 项 | 状态 |
|---|---|
| 当前阶段 | P0-P5 已完成；P5 gate 失败，不进入 P6 主 claim 扩展 |
| 当前结论 | P0 已确认 loss-scalar LALW 是 no-op；P1 tiny diff 已确认 LALR 能真实改变 checkpoint；P4-e rho_mix 0.5 `[0.5,2.0]` 在 smoke3 上短暂超过 `als_arabic`，但 P5 完整 7-task 均值 0.6404，低于 ALS 0.6428 和 LALW+ALS 0.6450 |
| 已完成 | P0 代码路径审计；P0 toy SignSGD 复现；P0 current-alpha vs alpha=1 tiny checkpoint diff；P1 LALR 实现与单元测试；P1 LALR tiny checkpoint diff；P2 `lalr_arabic` 正式量化与 smoke3；P3 `lalr_als_arabic` 正式量化与 smoke3；P4-a/P4-b/P4-c/P4-d/P4-e 缩放消融；P5 5-task fallback；P5 TruthfulQA 修复与单项补跑；P5 BBH 补跑；P5 完整 7-task 合并与 gate 决策 |
| 未完成 | 无 P0-P5 必需项；P6 因 P5 gate 失败按计划停止 |
| 继续条件 | 若要继续，需要另起新实验计划：转向 ALS/LOQ/Band-RKL 主线，或重新设计带任务/层级约束的 LALR |

## 1. 环境与已有产物快照

记录时间：2026-07-14 01:26:46 CST

### 1.1 硬件

`nvidia-smi` 初始盘点显示当前机器有 8 张 A100-SXM4-80GB，盘点时 GPU 0-7 显存占用为 0 MiB、利用率 0%。因此 P0 复现实验具备运行条件。

### 1.2 代码与脚本

| 用途 | 路径 |
|---|---|
| 实验计划 | `docs/experiment_data_and_plan.md` |
| 当前论文草稿 | `docs/perblock_iclr_paper_draft_cn.md` |
| 0612 自适应量化脚本 | `code/research_rkd/research_0612/scripts/quantize_adaptive.py` |
| 0612 主 pipeline | `code/research_rkd/research_0612/scripts/run_master_pipeline.sh` |
| AutoRound 本地源码 | `code/auto_round/` |
| LALW / ALS 分析文件 | `code/research_rkd/research_0612/results/weight_distribution_analysis.json` |

### 1.3 已有 0612 checkpoint

| checkpoint | adaptive mode | calibration |
|---|---|---|
| `lalw_pile` | `lalw` | Pile-10k |
| `als_pile` | `als` | Pile-10k |
| `lalw_als_pile` | `lalw_als` | Pile-10k |
| `lalw_arabic` | `lalw` | Arabic calibration |
| `als_arabic` | `als` | Arabic calibration |
| `lalw_als_arabic` | `lalw_als` | Arabic calibration |
| `lalw_gsm8k` | `lalw` | GSM8K calibration |
| `lalw_als_gsm8k` | `lalw_als` | GSM8K calibration |

### 1.4 已有 7 任务评测摘要

以下均从 `code/research_rkd/research_0612/results/qwen3_8b/bit4/eval.*.json` 抽取，任务集合为 `agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa`。

| 方法 | 校准集 | 均值 |
|---|---|---:|
| `lalw_pile` | Pile-10k | 0.6442 |
| `als_pile` | Pile-10k | 0.6437 |
| `lalw_als_pile` | Pile-10k | 0.6461 |
| `lalw_arabic` | Arabic | 0.6383 |
| `als_arabic` | Arabic | 0.6428 |
| `lalw_als_arabic` | Arabic | 0.6450 |
| `lalw_gsm8k` | GSM8K | 0.6453 |
| `lalw_als_gsm8k` | GSM8K | 0.6466 |

当前对 P0 最有价值的现象是：`lalw_arabic` 均值 0.6383，与文档中的 W4-MSE Arabic 均值 0.6383 一致；`lalw_als_arabic` 的主要收益更可能来自 ALS 或二者组合中的非 LALW 部分，而不是 loss-scalar LALW 本身。后续 checkpoint diff 已确认 tiny 设置下 current-alpha 与 alpha=1 的权重完全一致。

## 2. P0：LALW loss-scalar no-op 审计

### 2.1 问题定义

当前 LALW 实现在中间层 hidden loss 返回前乘以每层正标量：

```python
return hidden_loss * loss_weight
```

其中 `loss_weight` 来自 `lalw_weights[block_name]["alpha_weight"]`。当前分析文件中共有 36 个 `alpha_weight`，范围为 0.0136 到 11.8060，均为正数。

如果优化器是无 momentum、无 weight decay 的 SignSGD，那么对任意正数 `alpha`：

```text
sign(grad(alpha * loss)) = sign(alpha * grad(loss)) = sign(grad(loss))
```

同时，如果一个 block 内所有迭代的 loss 都被同一个正数 `alpha` 等比例缩放，则 best-iteration 的 argmin 也不改变。因此理论上 checkpoint 应该不变。

### 2.2 源码证据

| 证据 | 文件与行号 | 含义 |
|---|---|---|
| 默认 momentum 为 0.0 | `code/auto_round/compressors/base.py:459` | 未显式传入 momentum 时不启用 momentum |
| optimizer 固定为 SignSGD | `code/auto_round/compressors/base.py:577`，`code/auto_round/compressors/base.py:3870` | `BaseCompressor._get_optimizer()` 返回 `SignSGD` |
| 当前实验未传 momentum | `code/research_rkd/research_0612/scripts/quantize_adaptive.py:234` 起的 `AutoRound(...)` | 脚本没有传入 `momentum`，因此使用默认 0.0 |
| SignSGD 更新只使用梯度符号 | `code/auto_round/sign_sgd.py:389` | `param.add_(torch.sign(d_p), alpha=-lr)` |
| best checkpoint 按 loss 标量比较 | `code/auto_round/compressors/base.py:3567` | 同一 block 内正比例缩放不改变 best iter |

### 2.3 最小复现实验

命令要点：

```bash
PYTHONPATH=$PWD/code /data01/home/chenzx/anaconda3/envs/calib_bench/bin/python - <<'PY'
import torch
from auto_round.sign_sgd import SignSGD

def run(alpha, momentum=0.0):
    torch.manual_seed(7)
    p = torch.nn.Parameter(torch.tensor([0.8, -0.2, 0.05], dtype=torch.float32))
    opt = SignSGD([p], lr=0.01, momentum=momentum, weight_decay=0)
    best_loss = float("inf")
    best_step = None
    for i in range(5):
        opt.zero_grad()
        raw = ((p - torch.tensor([0.3, 0.4, -0.1])) ** 2).sum()
        loss = alpha * raw
        loss.backward()
        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best_step = i
        opt.step()
    return p.detach().clone(), best_step, best_loss
PY
```

结果摘要：

| momentum | alpha 对比 | final params 是否一致 | best step 是否一致 | 解释 |
|---:|---|---|---|---|
| 0.0 | 1.0 vs 7.0 | 是 | 是，均为 step 4 | 默认实验条件下正标量 loss-scalar 不改变 SignSGD 轨迹 |
| 0.9 | 1.0 vs 7.0 | 是 | 是，均为 step 4 | 固定正标量在该 toy case 中连 momentum 轨迹也一致；但真实多项 loss/权重衰减时需单独审计 |

精确输出：

```text
momentum 0.0
final_equal True final_a [0.7500000596046448, -0.1499999761581421, 0.0] final_b [0.7500000596046448, -0.1499999761581421, 0.0]
best_step_equal True best_steps 4 4 best_losses 0.5372999906539917 3.7610998153686523
grad_sign_equal_all True
momentum 0.9
final_equal True final_a [0.7500000596046448, -0.1499999761581421, 0.0] final_b [0.7500000596046448, -0.1499999761581421, 0.0]
best_step_equal True best_steps 4 4 best_losses 0.5372999906539917 3.7610998153686523
grad_sign_equal_all True
```

### 2.4 P0 当前判断

当前证据足以支持一个强烈的工程判断：

1. `lalw` 模式的 `alpha_weight` 是正的逐层常数。
2. 当前 0612 脚本没有启用 Adam，也没有传入 momentum。
3. AutoRound 默认 optimizer 是 SignSGD。
4. 在这种配置下，单纯对中间层 loss 乘正标量，理论上不改变每一步参数更新方向。
5. 对单个 block 而言，所有迭代 loss 被同一个正标量缩放，也不改变 best iter 选择。

因此，在当前实现里，`LALW` 很可能不是一个真实生效的方法贡献；论文中不应把 loss-scalar LALW 当成核心贡献。下一节 checkpoint diff 已进一步支持该结论。

### 2.5 P0 checkpoint diff

为了避免只停留在源码推导，已运行一个真实 AutoRound 小规模 checkpoint diff：

| 实验 | 设置 | 目的 | 状态 |
|---|---|---|---|
| P0-diff-current | Arabic calibration，tiny smoke，current alpha | 生成当前 LALW tiny checkpoint | 完成 |
| P0-diff-alpha1 | Arabic calibration，tiny smoke，all alpha=1 | 生成 alpha=1 tiny checkpoint | 完成 |
| P0-diff-tensor | 对比两个 checkpoint 的 safetensors 权重 | 判断真实代码路径是否完全等价 | 完成 |

实际 tiny smoke 参数：

```text
model=/data01/datasets/Qwen3-8B
dataset=code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True
bits=4
group_size=128
seqlen=64
nsamples=2
iters=2
batch_size=1
seed=42
device_map=0
middle_lr=0.5
last_lr=0.25
```

说明：`middle_lr=0.5`、`last_lr=0.25` 来自脚本默认公式 `1.0 / iters` 与 `0.5 / iters`；两个对比 checkpoint 完全一致，因此这个 tiny 设置虽然不代表正式精度，但足以验证当前代码路径下 alpha 缩放没有改变权重结果。

#### 2.5.1 产物路径

| 产物 | 路径 |
|---|---|
| alpha=1 分析 JSON | `code/research_rkd/research_0612/results_p0_noop/weight_distribution_analysis_alpha1.json` |
| current-alpha tiny checkpoint | `code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_current_tiny/` |
| alpha=1 tiny checkpoint | `code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_alpha1_tiny/` |
| tensor diff summary | `code/research_rkd/research_0612/results_p0_noop/p0_checkpoint_diff_summary.json` |

#### 2.5.2 运行命令

current-alpha：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_current_tiny \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 64 --nsamples 2 --iters 2 \
  --batch-size 1 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalw \
  --analysis-path code/research_rkd/research_0612/results/weight_distribution_analysis.json \
  --experiment-name p0_lalw_arabic_current_tiny
```

alpha=1：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_alpha1_tiny \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 64 --nsamples 2 --iters 2 \
  --batch-size 1 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalw \
  --analysis-path code/research_rkd/research_0612/results_p0_noop/weight_distribution_analysis_alpha1.json \
  --experiment-name p0_lalw_arabic_alpha1_tiny
```

#### 2.5.3 量化日志要点

| checkpoint | LALW weight range | tuning time | peak vram | 保存路径 |
|---|---:|---:|---:|---|
| current-alpha | 0.014 - 11.806 | 52.96s | 5.69GB | `results_p0_noop/models/lalw_arabic_current_tiny/` |
| alpha=1 | 1.000 - 1.000 | 50.54s | 5.69GB | `results_p0_noop/models/lalw_arabic_alpha1_tiny/` |

loss 数值按 alpha 发生变化，但最终权重没有变化。例如 layer0 current-alpha loss 为 0.001998，alpha=1 loss 为 0.000278，比例约等于 layer0 的 `alpha_weight=7.1768`。这符合“loss 标量变了，但 SignSGD 更新符号不变”的预期。

#### 2.5.4 tensor diff 结果

对两个 checkpoint 的 7 个 safetensors shard 做逐 tensor 比较：

| 指标 | 结果 |
|---|---:|
| shard 文件集合是否一致 | true |
| tensor 总数 | 903 |
| 完全一致 tensor 数 | 903 |
| 不同 tensor 数 | 0 |
| 最大绝对差 | 0.0 |
| 非零差异元素总数 | 0 |

结论：P0 tiny checkpoint diff 已确认，在真实 `quantize_adaptive.py -> AutoRound -> SignSGD` 路径下，current-alpha LALW 与 alpha=1 生成的所有权重 tensor 完全一致。

判定规则：

| 结果 | 解释 |
|---|---|
| checkpoint tensor 完全一致或只有非权重元数据差异 | P0 基本闭环：LALW loss-scalar 是 no-op；当前结果属于这一类 |
| checkpoint tensor 有系统性差异 | 需要定位差异来源：随机采样、best-loss 逻辑、scheduler、minmax 参数、非 hidden loss 分支或 nondeterminism |
| tiny diff 一致但正式 200 iters 不一致 | 需要追加完整 alpha=1 vs current alpha 复现实验 |

## 3. P1：LALR 最小实现与 checkpoint diff

### 3.1 实现变更

新增 `lalr` / `lalr_als` 两个 adaptive mode，位置在 `code/research_rkd/research_0612/scripts/quantize_adaptive.py`。

核心行为：

| mode | hidden loss 是否乘 alpha | middle layer lr 是否乘 alpha scale | ALS 是否启用 |
|---|---|---|---|
| `lalw` | 是 | 否 | 否 |
| `lalw_als` | 是 | 否 | 是 |
| `lalr` | 否 | 是 | 否 |
| `lalr_als` | 否 | 是 | 是 |

LALR 使用 `alpha_weight` 作为每层学习率倍率，并通过参数裁剪：

```text
effective_middle_lr(layer) = middle_lr * clip(alpha_weight(layer), lalr_min_scale, lalr_max_scale)
```

当前默认：

```text
lalr_min_scale=0.25
lalr_max_scale=4.0
```

选择 clip 的原因：现有 `alpha_weight` 范围是 0.0136 到 11.8060，直接乘 lr 可能过激；P1 先验证机制有效，正式精度实验再做 clip / raw / sqrt-alpha 消融。

### 3.2 单元测试

新增测试文件：

```text
code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py
```

测试命令：

```bash
PYTHONPATH=$PWD/code:$PWD/code/research_rkd/research_0612/scripts \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
-m pytest -q code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py
```

结果：

```text
3 passed, 2 warnings in 5.95s
```

覆盖点：

| 测试 | 目的 | 结果 |
|---|---|---|
| mode 注册 | `lalr` / `lalr_als` 出现在 `ADAPTIVE_MODES` | 通过 |
| lr 调整 | 中间层 lr 按 alpha clip 后变化，末层仍使用 `last_lr` | 通过 |
| loss 不缩放 | `lalr` 不再乘 loss scalar，`lalw` 仍保持旧行为 | 通过 |

### 3.3 LALR tiny checkpoint

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p1_lalr/models/lalr_arabic_current_tiny \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 64 --nsamples 2 --iters 2 \
  --batch-size 1 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalr \
  --analysis-path code/research_rkd/research_0612/results/weight_distribution_analysis.json \
  --lalr-min-scale 0.25 \
  --lalr-max-scale 4.0 \
  --experiment-name p1_lalr_arabic_current_tiny
```

日志要点：

| 项 | 结果 |
|---|---:|
| LALW alpha range | 0.014 - 11.806 |
| LALR lr scale range | 0.250 - 4.000 |
| tuning time | 50.88s |
| peak vram | 5.69GB |
| checkpoint | `code/research_rkd/research_0612/results_p1_lalr/models/lalr_arabic_current_tiny/` |

与 P0 no-op 不同，LALR 日志中已有多个 layer 的 best iter 从 0 变成 1，例如 `model.layers.7`、`model.layers.10`、`model.layers.11` 等，说明改变 lr 后优化轨迹发生变化。

### 3.4 LALR vs alpha=1 baseline tensor diff

对比对象：

| 角色 | 路径 |
|---|---|
| baseline | `code/research_rkd/research_0612/results_p0_noop/models/lalw_arabic_alpha1_tiny/` |
| LALR | `code/research_rkd/research_0612/results_p1_lalr/models/lalr_arabic_current_tiny/` |
| diff summary | `code/research_rkd/research_0612/results_p1_lalr/p1_lalr_vs_alpha1_diff_summary.json` |

结果：

| 指标 | 结果 |
|---|---:|
| shard 文件集合是否一致 | true |
| tensor 总数 | 903 |
| 完全一致 tensor 数 | 791 |
| 不同 tensor 数 | 112 |
| 非零差异元素总数 | 164,072,128 |
| 最大绝对差 | 4,294,722,048.0 |

结论：P1 tiny diff 确认 `lalr` 已经真实改变 checkpoint，不是 no-op。注意 `qweight` 是打包整数格式，最大绝对差数值很大本身不代表精度崩溃，只代表 bit-packed 权重发生大量变化；后续必须通过任务评测判断收益。

## 4. 后续计划挂起条件

P0 tiny 结果已经证明当前 loss-scalar LALW 是 no-op；P1 tiny 结果证明 LALR 会真实改变权重。下一步不建议继续在原 LALW 上做大规模实验，应把主线改为 LALR / LALR+ALS。

建议的后续顺序：

| 优先级 | 实验 | 目的 | 当前建议 |
|---|---|---|---|
| P1 | LALR tiny diff | 验证 layer-wise lr 能真实改变 checkpoint | 已完成 |
| P2 | LALR Arabic 7-task smoke | 检查最有利 setting 是否保留收益 | 下一步 |
| P3 | ALS-only 与 LALR+ALS 拆分 | 判断历史收益到底来自 ALS 还是 LALR | P2 后做 |
| P4 | 完整 7-task / hard-task 复核 | 生成论文主表候选 | 仅在 P2/P3 有收益后做 |
| P5 | 多 seed / 多模型 | 评估 ICLR 可信度 | 最后做 |

## 5. P2：LALR Arabic 正式量化与 smoke3 评测

### 5.1 目的

验证 P1 中“会真实改变 checkpoint”的 LALR，在正式量化参数下是否能带来下游收益。该实验只测试 `lalr` 单独效果，不包含 ALS。

### 5.2 正式量化设置

| 项 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| output | `code/research_rkd/research_0612/results_p2_lalr/models/lalr_arabic/` |
| calibration | `code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True` |
| adaptive mode | `lalr` |
| seqlen / nsamples / iters / batch size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| LALR clip | `[0.25, 4.0]` |
| last objective | `band_rkl_kl_joint` |

命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p2_lalr/models/lalr_arabic \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
  --batch-size 8 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalr \
  --analysis-path code/research_rkd/research_0612/results/weight_distribution_analysis.json \
  --lalr-min-scale 0.25 \
  --lalr-max-scale 4.0 \
  --experiment-name p2_lalr_arabic
```

量化结果：

| 指标 | 结果 |
|---|---:|
| valid calibration samples | 86 / 128 |
| tuning time | 450.30s |
| peak vram | 7.38GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |

注意：Arabic 数据在 `seqlen=512` 下有效样本只有 86，AutoRound 明确警告样本不足可能降低量化精度。该条件与后续分数解释相关。

### 5.3 smoke 评测

原计划的 4-task smoke 为 `mmlu,truthfulqa_mc2,arc_challenge,mathqa`。其中 `truthfulqa_mc2` 在当前环境中触发 lm-eval/HF URI 兼容问题：

```text
Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'.
Repository id must be 'namespace/name', got 'truthful_qa'.
```

因此当前 P2 暂时采用 smoke3：`mmlu,arc_challenge,mathqa`。TruthfulQA 需要后续单独修复任务加载环境后补跑。

产物：

| 产物 | 路径 |
|---|---|
| MMLU partial eval | `code/research_rkd/research_0612/results_p2_lalr/eval.lalr_arabic.smoke4.json` |
| ARC-C + MathQA eval | `code/research_rkd/research_0612/results_p2_lalr/eval.lalr_arabic.remaining2.json` |
| merged smoke3 | `code/research_rkd/research_0612/results_p2_lalr/eval.lalr_arabic.smoke3_merged.json` |
| comparison summary | `code/research_rkd/research_0612/results_p2_lalr/p2_lalr_arabic_smoke3_comparison.json` |

### 5.4 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |

关键 delta：

| 对比 | delta |
|---|---:|
| `lalr_arabic` vs best historical smoke3 (`als_arabic`) | -0.0106 |
| `lalr_arabic` vs `lalw_als_arabic` | -0.0070 |

### 5.5 P2 当前结论

`lalr` 单独不是当前最优方向。它确实改变了 checkpoint，但在 Arabic smoke3 上低于 `als_arabic` 和历史 `lalw_als_arabic`。下一步必须验证 `lalr_als`，如果 `lalr_als` 仍低于 `als` / `lalw_als`，则当前 LALR clip/rho 需要重新设计，不应直接进入多 seed 和多模型主表。

## 6. P3：LALR+ALS Arabic 正式量化与 smoke3 评测

### 6.1 目的

验证 `lalr_als` 是否能把 P2 中 LALR 真实改变 checkpoint 的性质，与历史上相对有效的 ALS loss selection 结合起来，从而超过 `als_arabic` 或 `lalw_als_arabic`。

### 6.2 正式量化设置

与 P2 `lalr_arabic` 保持同一主设置，只把 `--adaptive-mode` 从 `lalr` 改为 `lalr_als`。

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | `code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True` |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| LALR clip | `[0.25, 4.0]` |
| ALS selection | 18 Huber / 18 MSE |
| last objective | `band_rkl_kl_joint` |

命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p2_lalr/models/lalr_als_arabic \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
  --batch-size 8 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalr_als \
  --analysis-path code/research_rkd/research_0612/results/weight_distribution_analysis.json \
  --lalr-min-scale 0.25 \
  --lalr-max-scale 4.0 \
  --experiment-name p3_lalr_als_arabic
```

量化结果：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p2_lalr/models/lalr_als_arabic/` |
| valid calibration samples | 86 / 128 |
| tuning time | 447.07s |
| peak vram | 7.28GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

注意：Arabic 数据在 `seqlen=512` 下仍只有 86 条有效样本，和 P2 一样需要在解释中作为限制条件。

### 6.3 smoke3 评测

继续使用稳定任务集合 `mmlu,arc_challenge,mathqa`。`truthfulqa_mc2` 暂不纳入本轮，因为当前 lm-eval/HF URI 兼容问题会导致任务加载失败；这不是模型失败，但会污染本轮方法比较。

命令：

```bash
env -u ALL_PROXY -u all_proxy CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0518/scripts/evaluate_full_tasks.py \
  --model-spec lalr_als_arabic=code/research_rkd/research_0612/results_p2_lalr/models/lalr_als_arabic \
  --tasks mmlu,arc_challenge,mathqa \
  --out-file code/research_rkd/research_0612/results_p2_lalr/eval.lalr_als_arabic.smoke3.json \
  --batch-size 16 \
  --device cuda:0 \
  --transformers-src code/research/research-20260406/third_party/transformers_main \
  --trust-remote-code \
  --task-by-task \
  --allow-missing-fp
```

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p2_lalr/eval.lalr_als_arabic.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p2_lalr/logs/eval_lalr_als_arabic_smoke3.log` |
| comparison summary | `code/research_rkd/research_0612/results_p2_lalr/p2_lalr_als_arabic_smoke3_comparison.json` |

### 6.4 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |
| `lalr_als_arabic` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |

关键 delta：

| 对比 | delta |
|---|---:|
| `lalr_als_arabic` vs best historical smoke3 (`als_arabic`) | -0.0062 |
| `lalr_als_arabic` vs `lalw_als_arabic` | -0.0026 |
| `lalr_als_arabic` vs `lalr_arabic` | +0.0044 |

### 6.5 P3 当前结论

`lalr_als` 比 `lalr` 单独更好，说明 ALS loss selection 对当前 LALR 路线仍有帮助；但它仍没有超过 `als_arabic` 和历史 `lalw_als_arabic`。因此当前 `[0.25, 4.0]` clip 的 LALR/LALR+ALS 不应直接扩到完整 7 任务主表，也不应进入多 seed 主实验。

下一步应把 P4 从“直接扩完整评测”改为“LALR 缩放消融”：

| 优先级 | 实验 | 目的 | gate |
|---|---|---|---|
| P4-a | `lalr_als` clip `[0.5, 2.0]` | 降低极端层学习率扰动 | smoke3 均值超过 0.5853 才扩展 |
| P4-b | `lalr_als` clip `[0.25, 2.0]` | 保留低权重抑制，限制高权重放大 | smoke3 均值超过 0.5853 才扩展 |
| P4-c | sqrt-alpha LALR，clip `[0.5, 2.0]` | 将 alpha 动态范围压缩为更温和的 lr scale | smoke3 均值超过 0.5853 才扩展 |
| P4-d | rho 混合：`scale = (1-rho) + rho * clipped_alpha`，rho=`0.25/0.5` | 判断当前 LALR 是否过强 | smoke3 均值超过 0.5853 才扩展 |

只有某个 P4 配置在 smoke3 上至少超过 `lalw_als_arabic`，最好超过 `als_arabic`，才值得补 TruthfulQA、扩 7 任务、再做多 seed。

## 7. P4-a：LALR+ALS clip `[0.5, 2.0]` 缩放消融

### 7.1 目的

验证 P3 的 `[0.25, 4.0]` 是否因为学习率缩放过强而低于 ALS。P4-a 将 LALR scale 限制在更保守的 `[0.5, 2.0]`，其余设置保持不变。

### 7.2 正式量化设置

| 参数 | 值 |
|---|---|
| model | `/data01/datasets/Qwen3-8B` |
| calibration | `code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True` |
| mode | `lalr_als` |
| seqlen / nsamples / iters / batch_size | `512 / 128 / 200 / 8` |
| middle lr / last lr | `0.005 / 0.0025` |
| LALR clip | `[0.5, 2.0]` |
| ALS selection | 18 Huber / 18 MSE |

命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/code \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_clip0p5_2p0 \
  --dataset code/research/research_0528/exp1_biased_calib/data/arabic_calib.jsonl:concat=True \
  --middle-objective huber \
  --last-objective band_rkl_kl_joint \
  --last-block model.layers.35 \
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
  --batch-size 8 --device-map 0 --seed 42 \
  --trust-remote-code --force-llm-mode \
  --topk 64 --num-positions 32 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --lambda-fwd-kl 0.1 \
  --huber-delta 1.0 \
  --adaptive-mode lalr_als \
  --analysis-path code/research_rkd/research_0612/results/weight_distribution_analysis.json \
  --lalr-min-scale 0.5 \
  --lalr-max-scale 2.0 \
  --experiment-name p4a_lalr_als_arabic_clip0p5_2p0
```

量化结果：

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_clip0p5_2p0/` |
| valid calibration samples | 86 / 128 |
| tuning time | 444.88s |
| peak vram | 7.28GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

### 7.3 smoke3 评测

任务集合仍为 `mmlu,arc_challenge,mathqa`，用于和 P2/P3 保持完全可比。

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_clip0p5_2p0.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_clip0p5_2p0_smoke3.log` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4a_lalr_als_clip0p5_2p0_smoke3_comparison.json` |

### 7.4 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `lalw_arabic` | 0.7203 | 0.5461 | 0.4777 | 0.5814 |
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_arabic` | 0.7160 | 0.5469 | 0.4717 | 0.5782 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| `lalr_als_arabic` `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |

关键 delta：

| 对比 | delta |
|---|---:|
| `[0.5,2.0]` vs `[0.25,4.0]` | +0.0033 |
| `[0.5,2.0]` vs `lalw_als_arabic` | +0.0007 |
| `[0.5,2.0]` vs `als_arabic` | -0.0028 |

### 7.5 P4-a 当前结论

P4-a 通过第一 gate：它超过了历史 `lalw_als_arabic` smoke3 均值 0.5853，说明 P3 的主要问题很可能是 LALR 缩放过强，保守 clip 有收益。

但 P4-a 尚未通过第二 gate：它仍低于 `als_arabic` 0.5888。因此当前不应直接进入多 seed；可以视为“有希望但未收敛”的配置。下一步继续运行 P4-b：clip `[0.25, 2.0]`，判断是否保留低 alpha 抑制同时限制高 alpha 放大能进一步提升。

## 8. P4-b：LALR+ALS clip `[0.25, 2.0]` 缩放消融

### 8.1 目的

验证是否可以在限制高 alpha 放大的同时保留低 alpha 抑制。与 P4-a 相比，P4-b 只把 min scale 从 0.5 降到 0.25。

### 8.2 量化结果

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_clip0p25_2p0/` |
| valid calibration samples | 86 / 128 |
| tuning time | 448.81s |
| peak vram | 7.41GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_clip0p25_2p0.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_clip0p25_2p0_smoke3.log` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4b_lalr_als_clip0p25_2p0_smoke3_comparison.json` |

### 8.3 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| `lalr_als_arabic` `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| `lalr_als_arabic` `[0.25,2.0]` | 0.7160 | 0.5580 | 0.4720 | 0.5820 |

关键 delta：

| 对比 | delta |
|---|---:|
| `[0.25,2.0]` vs `[0.5,2.0]` | -0.0040 |
| `[0.25,2.0]` vs `[0.25,4.0]` | -0.0006 |
| `[0.25,2.0]` vs `lalw_als_arabic` | -0.0032 |
| `[0.25,2.0]` vs `als_arabic` | -0.0068 |

### 8.4 P4-b 当前结论

P4-b 失败，未通过第一 gate，也明显低于 P4-a。当前证据说明低 alpha 抑制可能过强，尤其 MathQA 从 P4-a 的 0.4821 降到 0.4720。后续不应扩展 `[0.25,2.0]`。

当前 P4 排序：

| 排名 | 配置 | smoke3 均值 | 判断 |
|---:|---|---:|---|
| 1 | `lalr_als` `[0.5,2.0]` | 0.5860 | 当前最佳 LALR 配置，通过弱 gate |
| 2 | `lalr_als` `[0.25,4.0]` | 0.5826 | 原始 P3，低于弱 gate |
| 3 | `lalr_als` `[0.25,2.0]` | 0.5820 | 失败，不扩展 |

下一步进入 P4-c：sqrt-alpha LALR，clip `[0.5,2.0]`。该实验需要先给 `quantize_adaptive.py` 增加 LALR scale 公式参数。

## 9. P4-c：sqrt-alpha LALR+ALS clip `[0.5, 2.0]`

### 9.1 代码变更与验证

为支持 P4-c/P4-d/P4-e，`quantize_adaptive.py` 新增：

| 参数 | 说明 |
|---|---|
| `--lalr-scale-mode raw` | 默认行为，等价于此前的 `clip(alpha)` |
| `--lalr-scale-mode sqrt` | 使用 `sqrt(alpha)` 后再 clip |
| `--lalr-scale-mode rho_mix` | 使用 `1 + rho * (clip(alpha)-1)` 后再 clip |
| `--lalr-rho` | `rho_mix` 的混合强度 |

验证：

```bash
PYTHONPATH=$PWD/code:$PWD/code/research_rkd/research_0612/scripts \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
-m pytest -q code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py
```

结果：`5 passed, 2 warnings`。

```bash
PYTHONPATH=$PWD/code:$PWD/code/research_rkd/research_0612/scripts \
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
-m py_compile \
code/research_rkd/research_0612/scripts/quantize_adaptive.py \
code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py
```

结果：通过。

### 9.2 目的

P4-c 测试 sqrt-alpha 是否能比 raw alpha 更温和地保留层难度排序。理论预期是压缩 alpha 动态范围，避免 P3 `[0.25,4.0]` 的强扰动，同时不完全丢失层间差异。

### 9.3 量化结果

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_sqrt_clip0p5_2p0/` |
| valid calibration samples | 86 / 128 |
| scale mode | `sqrt` |
| clip | `[0.5, 2.0]` |
| tuning time | 476.31s |
| peak vram | 7.41GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_sqrt_clip0p5_2p0.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_sqrt_clip0p5_2p0_smoke3.log` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4c_lalr_als_sqrt_clip0p5_2p0_smoke3_comparison.json` |

### 9.4 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| `lalr_als_arabic` sqrt `[0.5,2.0]` | 0.7130 | 0.5589 | 0.4754 | 0.5824 |

关键 delta：

| 对比 | delta |
|---|---:|
| sqrt `[0.5,2.0]` vs raw `[0.5,2.0]` | -0.0036 |
| sqrt `[0.5,2.0]` vs `lalw_als_arabic` | -0.0028 |
| sqrt `[0.5,2.0]` vs `als_arabic` | -0.0064 |

### 9.5 P4-c 当前结论

P4-c 失败，未通过第一 gate。sqrt-alpha 压缩并没有改善结果，反而主要拖累 MMLU 和 MathQA。当前 P4 最佳仍是 raw clip `[0.5,2.0]`。

下一步进入 P4-d：`rho_mix`，rho=`0.25`。该实验比 sqrt 更直接地把 scale 拉回 1 附近，用于判断“少量层自适应”是否比 raw clip 更好。

## 10. P4-d：rho_mix 0.25 LALR+ALS clip `[0.5, 2.0]`

### 10.1 目的

P4-d 测试更弱的 layer-adaptive lr 信号。公式为：

```text
clipped = clip(alpha_weight, 0.5, 2.0)
scale = 1 + 0.25 * (clipped - 1)
```

因此实际 scale 范围被压缩到 `[0.875, 1.250]`。如果 P3/P4-a 的问题主要是 lr 扰动过强，那么 P4-d 应该比 raw `[0.5,2.0]` 更稳；如果层自适应信号太弱，则会退回接近普通 ALS。

### 10.2 量化结果

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p25_clip0p5_2p0/` |
| valid calibration samples | 86 / 128 |
| scale mode | `rho_mix` |
| rho | 0.25 |
| actual scale range | 0.875 - 1.250 |
| clip | `[0.5, 2.0]` |
| tuning time | 445.83s |
| peak vram | 7.38GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_rhomix0p25_clip0p5_2p0.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_rhomix0p25_clip0p5_2p0_smoke3.log` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_rhomix0p25_clip0p5_2p0.log` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4d_lalr_als_rhomix0p25_clip0p5_2p0_smoke3_comparison.json` |

### 10.3 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| `lalr_als_arabic` raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| `lalr_als_arabic` sqrt `[0.5,2.0]` | 0.7130 | 0.5589 | 0.4754 | 0.5824 |
| `lalr_als_arabic` rho_mix 0.25 `[0.5,2.0]` | 0.7174 | 0.5555 | 0.4744 | 0.5824 |

关键 delta：

| 对比 | delta |
|---|---:|
| rho_mix 0.25 vs raw `[0.5,2.0]` | -0.0036 |
| rho_mix 0.25 vs sqrt `[0.5,2.0]` | -0.0000 |
| rho_mix 0.25 vs `lalw_als_arabic` | -0.0028 |
| rho_mix 0.25 vs `als_arabic` | -0.0064 |

### 10.4 P4-d 当前结论

P4-d 失败，未通过第一 gate。它的 MMLU 略高，但 ARC-C 和 MathQA 明显拖累，最终均值几乎等于 P4-c sqrt-alpha，低于 P4-a raw clip `[0.5,2.0]`。

当前 P4 排序：

| 排名 | 配置 | smoke3 均值 | 判断 |
|---:|---|---:|---|
| 1 | `lalr_als` raw `[0.5,2.0]` | 0.5860 | 当前最佳 LALR 配置，通过弱 gate，未通过强 gate |
| 2 | `lalr_als` `[0.25,4.0]` | 0.5826 | 原始 P3，低于弱 gate |
| 3 | `lalr_als` sqrt `[0.5,2.0]` | 0.5824 | 失败 |
| 4 | `lalr_als` rho_mix 0.25 `[0.5,2.0]` | 0.5824 | 失败 |
| 5 | `lalr_als` `[0.25,2.0]` | 0.5820 | 失败 |

下一步进入 P4-e：`rho_mix`，rho=`0.5`。如果 P4-e 仍无法超过 `als_arabic`，则 LALR 暂不具备作为主方法扩展到多 seed 的证据；最多将 P4-a 作为弱 gate 候选补完整 7-task。

## 11. P4-e：rho_mix 0.5 LALR+ALS clip `[0.5, 2.0]`

### 11.1 目的

P4-e 测试比 P4-d 更强、但仍弱于 raw clip 的 layer-adaptive lr 信号。公式为：

```text
clipped = clip(alpha_weight, 0.5, 2.0)
scale = 1 + 0.5 * (clipped - 1)
```

实际 scale 范围为 `[0.750, 1.500]`。它是 P4 rho-mix 消融中最关键的一点：如果 P4-d 太弱、raw P4-a 又略弱于 ALS，那么 rho=0.5 可能处在更合适的中间强度。

### 11.2 量化结果

| 指标 | 结果 |
|---|---:|
| checkpoint | `code/research_rkd/research_0612/results_p4_lalr_sweep/models/lalr_als_arabic_rhomix0p5_clip0p5_2p0/` |
| valid calibration samples | 86 / 128 |
| scale mode | `rho_mix` |
| rho | 0.5 |
| actual scale range | 0.750 - 1.500 |
| clip | `[0.5, 2.0]` |
| tuning time | 444.65s |
| peak vram | 7.31GB |
| quantized layers | 252 / 253 |
| not quantized | `lm_head` |
| safetensors shards | 7 |

产物：

| 产物 | 路径 |
|---|---|
| eval JSON | `code/research_rkd/research_0612/results_p4_lalr_sweep/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.smoke3.json` |
| eval log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_smoke3.log` |
| quantization log | `code/research_rkd/research_0612/results_p4_lalr_sweep/logs/quantize_lalr_als_arabic_rhomix0p5_clip0p5_2p0.log` |
| comparison summary | `code/research_rkd/research_0612/results_p4_lalr_sweep/p4e_lalr_als_rhomix0p5_clip0p5_2p0_smoke3_comparison.json` |

### 11.3 smoke3 对比结果

| 方法 | MMLU | ARC-C | MathQA | smoke3 均值 |
|---|---:|---:|---:|---:|
| `als_arabic` | 0.7202 | 0.5614 | 0.4848 | 0.5888 |
| `lalw_als_arabic` | 0.7160 | 0.5580 | 0.4817 | 0.5853 |
| `lalr_als_arabic` `[0.25,4.0]` | 0.7135 | 0.5597 | 0.4747 | 0.5826 |
| `lalr_als_arabic` raw `[0.5,2.0]` | 0.7170 | 0.5589 | 0.4821 | 0.5860 |
| `lalr_als_arabic` rho_mix 0.25 `[0.5,2.0]` | 0.7174 | 0.5555 | 0.4744 | 0.5824 |
| `lalr_als_arabic` rho_mix 0.5 `[0.5,2.0]` | 0.7196 | 0.5751 | 0.4750 | 0.5899 |

关键 delta：

| 对比 | delta |
|---|---:|
| rho_mix 0.5 vs raw `[0.5,2.0]` | +0.0039 |
| rho_mix 0.5 vs rho_mix 0.25 | +0.0075 |
| rho_mix 0.5 vs `lalw_als_arabic` | +0.0046 |
| rho_mix 0.5 vs `als_arabic` | +0.0011 |

### 11.4 P4-e 当前结论

P4-e 通过两个 smoke3 gate，并成为当前最佳 LALR 配置。它的主要收益来自 ARC-C：0.5751 明显高于 `als_arabic` 0.5614 和 P4-a 0.5589；MMLU 接近 `als_arabic`，MathQA 仍偏弱。

这说明 LALR 不是完全无效，但有效区间很窄：太强的 raw `[0.25,4.0]`、太弱的 rho=0.25、sqrt-alpha 和低 min scale 都失败，rho=0.5 `[0.5,2.0]` 当前最合理。

下一步进入 P5：对 `lalr_als_arabic_rhomix0p5_clip0p5_2p0` 跑完整标准 7 任务。若 TruthfulQA 继续因 lm-eval/HF URI 问题失败，则记录失败并先形成 6-task 临时表。

## 12. P5：rho_mix 0.5 LALR+ALS 标准任务扩展，当前为 5-task fallback

### 12.1 目的

P5 用于验证 P4-e 的 smoke3 优势是否能扩展到更接近主表的任务集合。目标配置为：

```text
lalr_als_arabic_rhomix0p5_clip0p5_2p0
```

原计划评测标准 7 任务：

```text
agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa
```

### 12.2 执行过程与阻塞

7-task 评测先完成了 AGIEval、MMLU、GSM8K，随后卡在 BBH 数据下载阶段。诊断证据：

| 项 | 证据 |
|---|---|
| partial 7-task JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.7task.json` |
| 7-task log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_7task.log` |
| 卡点 | `SaylorTwift/bbh` 通过 Hugging Face xet/CAS 下载 `word_sorting` |
| 进程状态 | GPU util 0%，线程等待，输出停在 `.incomplete` blob |
| xet 日志 | CAS `500 Internal Server Error` 后停在 retry |

随后尝试 6-task-no-BBH：

```text
agieval,mmlu,gsm8k,truthfulqa_mc2,arc_challenge,mathqa
```

TruthfulQA 复现已知 lm-eval / HF URI 问题：

```text
Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'.
Repository id must be 'namespace/name', got 'truthful_qa'.
```

因此当前先形成 5-task fallback：

```text
agieval,mmlu,gsm8k,arc_challenge,mathqa
```

### 12.3 5-task fallback 结果

| 任务 | primary metric | score |
|---|---|---:|
| AGIEval | `acc,none` | 0.5510 |
| MMLU | `acc,none` | 0.7196 |
| GSM8K | `exact_match,flexible-extract` | 0.8757 |
| ARC-C | `acc_norm,none` | 0.5751 |
| MathQA | `acc_norm,none` | 0.4750 |
| mean | - | 0.6393 |

产物：

| 产物 | 路径 |
|---|---|
| 5-task eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.5task_no_bbh_no_truthfulqa.json` |
| 5-task eval log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_5task_no_bbh_no_truthfulqa.log` |
| comparison summary | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_5task_no_bbh_no_truthfulqa_comparison.json` |
| 6-task TruthfulQA failure log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_6task_no_bbh.log` |

### 12.4 同口径历史对比

下表只比较相同 5 个任务，不能直接替代 7-task 主表。

| 方法 | AGIEval | MMLU | GSM8K | ARC-C | MathQA | 5-task mean | delta vs LALR |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP | 0.5693 | 0.7290 | 0.8825 | 0.5648 | 0.4948 | 0.6481 | -0.0088 |
| W4-MSE Arabic | 0.5450 | 0.7180 | 0.8810 | 0.5418 | 0.4700 | 0.6312 | +0.0081 |
| LOQ Arabic | 0.5489 | 0.7166 | 0.8704 | 0.5452 | 0.4616 | 0.6285 | +0.0107 |
| LALW Arabic | 0.5564 | 0.7203 | 0.8688 | 0.5461 | 0.4777 | 0.6339 | +0.0054 |
| ALS Arabic | 0.5455 | 0.7202 | 0.8749 | 0.5614 | 0.4848 | 0.6374 | +0.0019 |
| LALW+ALS Arabic | 0.5472 | 0.7160 | 0.8870 | 0.5580 | 0.4817 | 0.6380 | +0.0013 |
| LALR+ALS rho_mix 0.5 | 0.5510 | 0.7196 | 0.8757 | 0.5751 | 0.4750 | 0.6393 | 0.0000 |

### 12.5 当前结论

P5 fallback 给出“弱正结果”，但还不是论文级主结论：

1. 同口径 5-task 上，P4-e LALR+ALS rho_mix 0.5 超过 W4-MSE、LOQ、ALS 和历史 LALW+ALS。
2. 优势仍很小：相对 ALS 只有 +0.0019，相对历史 LALW+ALS 只有 +0.0013。
3. 收益主要来自 ARC-C；MathQA 仍低于 ALS，GSM8K 也低于历史 LALW+ALS。
4. BBH 和 TruthfulQA 目前是数据/环境阻塞，不应被当作方法失败，但也不能跳过后直接声称 7-task 成立。

下一步 P5-b 应优先修复 BBH 缓存或替换为可稳定加载的 BBH 任务源；P5-c 修复 TruthfulQA URI 问题。只有补齐 7-task 后仍领先，才进入 P6 多 seed、多模型和强 baseline。

## 13. P5-b / P5-c 环境修复进展

### 13.1 P5-b：BBH no-xet 路径恢复运行

为绕过 `SaylorTwift/bbh` 的 Hugging Face xet/CAS 下载阻塞，已使用以下环境变量重跑 6-task no-TruthfulQA：

```bash
HF_HUB_DISABLE_XET=1
HF_HUB_ENABLE_HF_TRANSFER=0
HF_DATASETS_CACHE=code/research_rkd/research_0612/results_p5_lalr_full/hf_cache_no_xet
```

当前运行任务：

```text
agieval,mmlu,gsm8k,bbh,arc_challenge,mathqa
```

运行状态：

| 项 | 状态 |
|---|---|
| 目标输出 | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.6task_no_truthfulqa.json` |
| 日志 | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_6task_no_truthfulqa.log` |
| 已确认 | BBH 数据加载已越过此前 xet/CAS 失败点 |
| 当前阶段 | `generate_until`，标准 BBH CoT 设置 `max_gen_toks=1024`，耗时较长 |

截至本次记录，进度已推进到 `161/6511` generate requests，GPU 进程仍活跃，未判定为 hang。

### 13.2 P5-c：TruthfulQA repo-local override 已验证

TruthfulQA 失败根因为当前 lm-eval YAML 使用：

```yaml
dataset_path: truthful_qa
```

该路径在当前 Hugging Face datasets/hub 组合下会触发：

```text
Invalid HF URI 'hf://datasets/truthful_qa@.../.huggingface.yaml'
```

已采用 repo-local override，避免修改 conda site-packages：

| 文件 | 作用 |
|---|---|
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/truthfulqa_mc1.yaml` | 将 `dataset_path` 改为 `truthfulqa/truthful_qa` |
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/truthfulqa_mc2.yaml` | 保持 `truthfulqa_mc2` task 名称和 mc2 metric |
| `code/research_rkd/research_0612/lm_eval_tasks/truthfulqa/utils.py` | 提供 `process_results_mc2` |
| `code/research_rkd/research_0518/scripts/evaluate_full_tasks.py` | 新增 `--lm-eval-include-path`，通过 `TaskManager(include_path=...)` 载入本地 task |

验证结果：

| 验证 | 结果 |
|---|---|
| `py_compile` | 通过 |
| TaskManager 索引 | `truthfulqa_mc2` 命中本地 YAML |
| dataset smoke | `load_dataset('truthfulqa/truthful_qa', 'multiple_choice', split='validation')` 得到 817 条 |
| task 实例化 | `ConfigurableTask` 可创建，`DATASET_PATH=truthfulqa/truthful_qa` |
| metric smoke | `process_results_mc2` 可执行 |

### 13.3 P5-c：TruthfulQA 单项已完成

已在物理 GPU1 上单独补跑 TruthfulQA；命令使用 `CUDA_VISIBLE_DEVICES=1`，脚本内 `--device cuda:0` 对应可见设备 0，即物理 GPU1。

结果：

| 项 | 值 |
|---|---:|
| `truthfulqa_mc2` | 0.543094 |
| num examples | 817 |

产物：

| 产物 | 路径 |
|---|---|
| TruthfulQA eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.truthfulqa_mc2.json` |
| TruthfulQA eval log | `code/research_rkd/research_0612/results_p5_lalr_full/logs/eval_lalr_als_arabic_rhomix0p5_clip0p5_2p0_truthfulqa_mc2.log` |

同口径 TruthfulQA 单项对比：

| 方法 | TruthfulQA |
|---|---:|
| FP | 0.5442 |
| W4-MSE Arabic | 0.5435 |
| LOQ Arabic | 0.5364 |
| LALW Arabic | 0.5325 |
| ALS Arabic | 0.5461 |
| LALW+ALS Arabic | 0.5465 |
| LALR+ALS rho_mix 0.5 | 0.5431 |

结论：TruthfulQA 是负向信号。LALR+ALS rho_mix 0.5 低于 ALS 和 LALW+ALS，接近 W4-MSE，略低于 FP。

### 13.4 P5-c 合并为 6-task no-BBH

将已完成的 5-task fallback 与 TruthfulQA 单项合并，形成 no-BBH 6-task 临时表：

```text
agieval,mmlu,gsm8k,truthfulqa_mc2,arc_challenge,mathqa
```

| 任务 | score |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| TruthfulQA | 0.5431 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 6-task no-BBH mean | 0.6232 |

同口径历史对比：

| 方法 | 6-task no-BBH mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6308 | -0.0075 |
| W4-MSE Arabic | 0.6166 | +0.0067 |
| LOQ Arabic | 0.6132 | +0.0101 |
| LALW Arabic | 0.6170 | +0.0063 |
| ALS Arabic | 0.6222 | +0.0011 |
| LALW+ALS Arabic | 0.6227 | +0.0005 |
| LALR+ALS rho_mix 0.5 | 0.6232 | 0.0000 |

产物：

| 产物 | 路径 |
|---|---|
| 6-task no-BBH merged JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.6task_no_bbh_fixed_truthfulqa.json` |
| 6-task no-BBH comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_6task_no_bbh_fixed_truthfulqa_comparison.json` |

阶段结论：补入 TruthfulQA 后，LALR+ALS rho_mix 0.5 仍然略高于 ALS 和历史 LALW+ALS，但 margin 已进一步缩小到 +0.0011 / +0.0005。完整 P5 判断仍取决于 BBH。

## 14. P5-d：BBH 完成与完整 7-task 收敛结论

### 14.1 BBH 结果

BBH 标准 CoT 评测已完成。no-xet cache 路径成功绕过此前 Hugging Face xet/CAS 下载阻塞。

| 项 | 值 |
|---|---:|
| BBH score | 0.743050 |
| primary metric | `exact_match,get-answer` |
| generate requests | 6511 / 6511 |

产物：

| 产物 | 路径 |
|---|---|
| 6-task no-TruthfulQA eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.6task_no_truthfulqa.json` |
| 6-task no-TruthfulQA comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_6task_no_truthfulqa_comparison.json` |
| 7-task merged eval JSON | `code/research_rkd/research_0612/results_p5_lalr_full/eval.lalr_als_arabic_rhomix0p5_clip0p5_2p0.7task_merged.json` |
| 7-task merged comparison | `code/research_rkd/research_0612/results_p5_lalr_full/p5_lalr_als_rhomix0p5_clip0p5_2p0_7task_merged_comparison.json` |

BBH 单项对比：

| 方法 | BBH |
|---|---:|
| FP | 0.7963 |
| W4-MSE Arabic | 0.7692 |
| LOQ Arabic | 0.7564 |
| LALW Arabic | 0.7667 |
| ALS Arabic | 0.7669 |
| LALW+ALS Arabic | 0.7784 |
| LALR+ALS rho_mix 0.5 | 0.7431 |

结论：BBH 是强负向信号。LALR+ALS rho_mix 0.5 明显低于 ALS、LALW+ALS、W4-MSE 和 LOQ。

### 14.2 6-task no-TruthfulQA 结果

任务：

```text
agieval,mmlu,gsm8k,bbh,arc_challenge,mathqa
```

| 方法 | 6-task no-TruthfulQA mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6728 | -0.0162 |
| W4-MSE Arabic | 0.6542 | +0.0024 |
| LOQ Arabic | 0.6499 | +0.0067 |
| LALW Arabic | 0.6560 | +0.0006 |
| ALS Arabic | 0.6590 | -0.0024 |
| LALW+ALS Arabic | 0.6614 | -0.0048 |
| LALR+ALS rho_mix 0.5 | 0.6566 | 0.0000 |

BBH 加入后，LALR+ALS rho_mix 0.5 已经低于 ALS 和 LALW+ALS。

### 14.3 完整 7-task merged 结果

完整任务：

```text
agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa
```

| 任务 | LALR+ALS rho_mix 0.5 |
|---|---:|
| AGIEval | 0.5510 |
| MMLU | 0.7196 |
| GSM8K | 0.8757 |
| BBH | 0.7431 |
| TruthfulQA | 0.5431 |
| ARC-C | 0.5751 |
| MathQA | 0.4750 |
| 7-task mean | 0.6404 |

同口径历史对比：

| 方法 | 7-task mean | LALR - baseline |
|---|---:|---:|
| FP | 0.6544 | -0.0141 |
| W4-MSE Arabic | 0.6384 | +0.0020 |
| LOQ Arabic | 0.6336 | +0.0067 |
| LALW Arabic | 0.6384 | +0.0020 |
| ALS Arabic | 0.6428 | -0.0025 |
| LALW+ALS Arabic | 0.6450 | -0.0046 |
| LALR+ALS rho_mix 0.5 | 0.6404 | 0.0000 |

### 14.4 P5 gate 决策

P5 gate 失败。理由：

1. 完整 7-task 上，LALR+ALS rho_mix 0.5 低于 ALS `0.0025`，低于历史 LALW+ALS `0.0046`。
2. 5-task fallback 的小幅优势主要来自 ARC-C；补入 TruthfulQA 后优势变薄，补入 BBH 后优势消失。
3. BBH 和 TruthfulQA 都是 P4 smoke3 没覆盖到的负向任务，说明 LALR 的收益不具备任务级稳定性。
4. P0 已证明原 loss-scalar LALW 在 SignSGD 下 no-op；LALR 虽然机制有效，但当前最优配置无法成为主方法。

当前收敛结论：LALR 可以作为机制修正、消融和负结果写入论文，但不应作为 ICLR 投稿主贡献。后续主线应回到 ALS/LOQ/Band-RKL 等更稳定方向，或者将 LALR 限定为“ARC-C 等局部任务收益”的 appendix 结果。
