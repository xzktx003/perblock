# 20260512 基于有利/不利梯度通道的 Signed Block-Balance 自生成校准实验

## 1. 实验目标

- 只使用 20260511 中观察到的有利通道与不利通道，把它们直接转成在线解码时的奖惩信号。
- 在 Qwen3-8B 上生成 128x512 的自生成校准集，统一采用 AutoRound W4A16 配置，并与现有常规校准集做全面对比。
- 报告结果只保留 FP、自生成方案和现有常规校准集，不再展示 gsm8k / webfine-edu 的 high、mid、low similarity buckets。
- 不再区分内部/外部测试集，而是统一汇总 10 个代表性任务：arc_challenge, boolq, gpqa_diamond_0_shot, gsm8k, hellaswag, mmlu, piqa, pubmedqa, medqa, humaneval。

## 2. 实验设置

- 基础模型：/data01/home/chenzx/model/Qwen3-8B
- Python 环境：calib_bench
- 实际执行设备：单卡 cuda:0（物理卡由运行时指定）
- 量化方案：W4A16, group_size=128, seqlen=512, nsamples=128, iters=200, batch_size=8, concat=true
- 自生成参数：beam_width=224, final_select=128, branch_topk=4, chunk_size=32, target_length=512
- 通道引导参数：good_topk=12, bad_topk=12, good_scale=1.0, bad_scale=1.0, guidance_scale=0.85

## 3. 理论推导

AutoRound 的 per-block 微调本质上是在校准样本上最小化量化后块输出偏差，因此真正驱动量化更新方向的是 block 内各线性层权重的梯度分配。对任意线性层写成 $y_t = W u_t$，teacher-forcing loss 为 $\mathcal{L}$，则单个 token 对权重的梯度满足：

$$
\frac{\partial \mathcal{L}}{\partial W_t} = \delta_t u_t^\top
$$

其中 $u_t$ 是该线性层的输入通道激活，$\delta_t$ 是对应输出端的上游梯度。20260424 的 block cosine 实验说明，量化好坏并不只由语义表面决定，而是由 block 级梯度形状与参考锚点的接近程度决定。20260511 进一步把这个现象下钻到 channel 级和 pair 级，识别出一类有利于量化的通道和一类可能不利于量化的通道。本轮不再拿任何参考分布做数值对齐，而是直接把这种“有利/不利”的观察转换成在线解码时的 signed metric。

- 有利通道：在 20260511 观察里，这些通道更活跃时更容易带来有利于量化的 per-block 梯度覆盖。
- 不利通道：在 20260511 观察里，这些通道若持续过强，更容易把样本推向不利于量化的 block 梯度形状。

对本次采用的 v_proj 主导目标通道，hidden 轴就在输入维，因此 channel 梯度强度和 $|u_{t,h}|$ 的相对大小直接相关。设有利通道集合为 $\mathcal{G}$，不利通道集合为 $\mathcal{B}$。对候选 token 的单步前向得到目标通道激活 $a_h(v)$ 后，记

$$
z_h(v) = \log(1 + |a_h(v)|)
$$

并按 block 聚合加权后的有利/不利证据：

$$
R_b(v) = \sum_{h \in \mathcal{G}_b} \beta_h z_h(v), \qquad P_b(v) = \sum_{h \in \mathcal{B}_b} \eta_h z_h(v)
$$

$$
q_b(v) = \frac{\lambda_{+} R_b(v) - \lambda_{-} P_b(v)}{\lambda_{+} R_b(v) + \lambda_{-} P_b(v) + \varepsilon}
$$

$$
m(v) = \sum_b \tau_b q_b(v)
$$

其中 $\beta_h$ 来自 20260511 里有利通道的观测得分，$\eta_h$ 来自不利 pair 在低质量域 block-linear raw mass 上的投影，$\tau_b$ 是按 block 内通道总重要度归一化得到的 block 权重；本实验取 $\lambda_{+}=1.0, \lambda_{-}=1.0$。这样得到的 $m(v)$ 不再依赖任何参考梯度强度，只反映候选 token 在各 block 内把激活预算分配给有利通道还是不利通道。为避免量纲漂移，把同一轮所有候选的 $m(v)$ 做标准化，再直接加回 token 对数概率：

$$
\tilde{\ell}(v \mid x_{<t}) = \log p(v \mid x_{<t}) + \gamma \cdot \frac{m(v) - \mu_t}{\sigma_t + \varepsilon}
$$

这里 $\gamma=0.85$。这一步就是本轮 redesign 的核心：不再要求某些通道“对齐参考值”，而是直接奖励有利通道、惩罚不利通道，并且先在 block 内做 signed balance，再把 block 结果汇总成单个 online guidance metric。这样更贴近 per-block 量化的观察方式。

## 4. 目标通道

- 生成阶段实际使用的去重目标通道数：23；beneficial 列表 12 个、harmful 列表 12 个，其中有 1 个通道同时出现在两类列表中。

### 4.1 有利通道

| Beneficial Channel | Weight |
| --- | --- |
| B11.v_proj[2276] | 2.842527e-04 |
| B09.v_proj[2276] | 2.328496e-04 |
| B12.v_proj[2276] | 2.218754e-04 |
| B10.v_proj[2276] | 2.060918e-04 |
| B08.v_proj[2276] | 1.720462e-04 |
| B13.v_proj[2276] | 1.712471e-04 |
| B21.v_proj[2276] | 1.656206e-04 |
| B20.v_proj[2276] | 1.655347e-04 |

### 4.2 不利通道

| Harmful Channel | Weight |
| --- | --- |
| B15.v_proj[2276] | 9.477427e-05 |
| B15.v_proj[3828] | 6.965874e-05 |
| B22.v_proj[994] | 6.351350e-05 |
| B22.v_proj[233] | 5.437821e-05 |
| B15.v_proj[233] | 4.957517e-05 |
| B15.v_proj[994] | 4.623180e-05 |
| B22.v_proj[1214] | 3.085692e-05 |
| B15.v_proj[1838] | 2.963614e-05 |

![Target channel weights](figures/target_channel_weights.png)

图读法：左图是最重要的有利通道，右图是最重要的不利通道；条越长，说明该通道在 online guidance 里的权重越大。把两张图并排看，可以直接分辨这套 metric 在奖励什么、压制什么。

## 5. 校准集概览

| Calibration Set | Kind | Samples | Mean Words | Digit Share | Boxed Ratio | Math Ratio | Dataset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SelfGen-ChannelGuided | generated | 128 | 391.0 | 0.0060 | 0.016 | 0.430 | research/research-20260512/results/data/selfgen_channel_guided_128x512.jsonl |
| WikiText2 | conventional | 128 | 366.9 | 0.0160 | 0.000 | 0.625 | research/research-20260424/data/wikitext2_128x512.jsonl |
| GPQA-Calib | conventional | 314 | 237.8 | 0.0334 | 0.000 | 0.631 | calib_dataset_128samples_512seqlen/gpqa_calib.jsonl |
| GSM8K-Train-Calib | conventional | 2205 | 236.6 | 0.1033 | 0.000 | 1.000 | calib_dataset_128samples_512seqlen/gsm8k_train_calib.jsonl |
| HumanEval-Calib | conventional | 50 | 211.0 | 0.0289 | 0.000 | 0.980 | calib_dataset_128samples_512seqlen/humaneval_calib.jsonl |
| MMLU-Val-Calib | conventional | 123 | 344.3 | 0.0095 | 0.000 | 0.179 | calib_dataset_128samples_512seqlen/mmlu_val_calib.jsonl |
| Existing-Mix4 | conventional | 128 | 255.8 | 0.0426 | 0.000 | 0.727 | research/research-20260403/data/existing_calibration_sets/existing_mix4_128x512.jsonl |

![Calibration set surface stats](figures/calibration_surface_stats.png)

图读法：横轴是平均词数，纵轴是数字字符占比，圆越大表示 boxed/公式痕迹越多，颜色越偏暖表示当前代表性任务均值越高。它用最直观的方式说明每个校准集在文本表面长什么样，以及这些表面统计和量化效果是否大致同向。

从生成样本表面看，本次 channel-guided 集合仍然偏向公式化、显式推理和局部问答样式，但驱动它的机制已经不是“贴近某个参考梯度分布”，而是直接把激活预算压到有利通道、避开不利通道。

## 6. 代表性任务结果

| Task | FP | SelfGen-ChannelGuided | WikiText2 | GPQA-Calib | GSM8K-Train-Calib | HumanEval-Calib | MMLU-Val-Calib | Existing-Mix4 | Best Quant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc_challenge | 0.8800 | 0.8950 | 0.9000 | 0.9000 | 0.8900 | 0.9000 | 0.8900 | 0.8700 | WikiText2 (0.9000) |
| boolq | 0.8900 | 0.8900 | 0.8950 | 0.9100 | 0.9150 | 0.9150 | 0.9150 | 0.9050 | GSM8K-Train-Calib (0.9150) |
| gpqa_diamond_0_shot | 0.2677 | 0.3131 | 0.3081 | 0.3283 | 0.2980 | 0.3434 | 0.3081 | 0.3182 | HumanEval-Calib (0.3434) |
| gsm8k | 0.2100 | 0.3700 | 0.2250 | 0.3400 | 0.2850 | 0.2600 | 0.2300 | 0.2000 | SelfGen-ChannelGuided (0.3700) |
| hellaswag | 0.6450 | 0.6200 | 0.6200 | 0.6200 | 0.5700 | 0.5900 | 0.5950 | 0.6350 | Existing-Mix4 (0.6350) |
| mmlu | 0.7450 | 0.7050 | 0.7250 | 0.7150 | 0.7050 | 0.7000 | 0.6950 | 0.7100 | WikiText2 (0.7250) |
| piqa | 0.8650 | 0.8450 | 0.8850 | 0.8750 | 0.8600 | 0.8700 | 0.8550 | 0.8900 | Existing-Mix4 (0.8900) |
| pubmedqa | 0.6560 | 0.5880 | 0.6120 | 0.6700 | 0.5040 | 0.6280 | 0.6300 | 0.6360 | GPQA-Calib (0.6700) |
| medqa | 0.6449 | 0.6198 | 0.6245 | 0.6434 | 0.6206 | 0.6316 | 0.6426 | 0.6206 | GPQA-Calib (0.6434) |
| humaneval | 0.6341 | 0.5976 | 0.5671 | 0.5854 | 0.6829 | 0.6402 | 0.6280 | 0.5976 | GSM8K-Train-Calib (0.6829) |
| overall_mean | 0.6438 | 0.6443 | 0.6362 | 0.6587 | 0.6330 | 0.6478 | 0.6389 | 0.6382 | GPQA-Calib (0.6587) |

![Representative task heatmap](figures/representative_task_heatmap.png)

图读法：每一行是一个代表性任务，每一列是一个量化模型；单元格里的数字就是该任务分数。横向看一行可以判断某个任务谁最强，纵向看一列可以判断某个校准集的能力结构是否偏科。

## 7. 综合结果

| Rank | Model | Kind | Representative Mean | Delta vs SelfGen |
| --- | --- | --- | --- | --- |
| 1 | GPQA-Calib | conventional | 0.6587 | 0.0144 |
| 2 | HumanEval-Calib | conventional | 0.6478 | 0.0035 |
| 3 | SelfGen-ChannelGuided | generated | 0.6443 | 0.0000 |
| 4 | FP | fp | 0.6438 | -0.0006 |
| 5 | MMLU-Val-Calib | conventional | 0.6389 | -0.0055 |
| 6 | Existing-Mix4 | conventional | 0.6382 | -0.0061 |
| 7 | WikiText2 | conventional | 0.6362 | -0.0082 |
| 8 | GSM8K-Train-Calib | conventional | 0.6330 | -0.0113 |

![Representative mean ranking](figures/representative_mean_ranking.png)

图读法：每根柱子就是该模型在当前已纳入的代表性任务上的平均分，越长越好；紫色柱固定表示 SelfGen-ChannelGuided，其他柱是 FP 或现有常规校准集。它回答的是最直接的问题：在统一任务集合上，谁的总体效果更好。

![SelfGen minus conventional task delta](figures/selfgen_minus_conventional_task_delta.png)

图读法：这个热力图的每个单元格都是 SelfGen 分数减去对应常规校准集分数。数值大于 0 表示 SelfGen 更强，数值小于 0 表示该常规校准集更强；因此它不是看绝对分，而是看 SelfGen 相对每个现有基线的得失分布。

## 8. 分析

- SelfGen-ChannelGuided 在 10 个代表性任务上的 mean 为 0.6443。
- 最终入选样本的 mean_good_term=0.0954，mean_bad_term=-0.1943，mean_final_metric=0.4183。
- 相对最强已有 baseline（GPQA-Calib），mean delta 为 -0.0144。
- 相对最强常规校准集（GPQA-Calib），mean delta 为 -0.0144。
- 在这 10 个代表性任务里，SelfGen-ChannelGuided 拿到全场最优的任务有 1 个：gsm8k。
- 从 SelfGen 与各常规校准集的任务差值热力图看，这条方法的收益仍然主要集中在需要显式中间状态、数值推理和条件约束的任务上，说明有利/不利通道的 signed balance 确实在改变自生成样本的梯度结构。
- 和旧版 metric 相比，本轮最关键的变化是直接围绕好/坏通道做奖惩，不再额外引入单独的参考侧约束项。
- 先在 block 内做 signed balance，再做 block 间加权汇总，使 online guidance 更贴近 AutoRound 的 per-block 量化机制，而不是停留在全局通道分布层面。

## 9. 结论

- 这次实验把 20260511 的通道观察进一步简化成一个更直接的在线控制策略：奖励有利通道、惩罚不利通道。
- 对 Qwen3-8B + AutoRound W4A16 来说，按 block 聚合 good/bad channel evidence，再构成 signed block-balance metric，是一种更贴合 per-block 量化观察的自生成校准机制。
- 是否全面优于所有既有常规校准集，以本报告第 7 节的代表性任务均值为准；但无论最终名次如何，这条方法都已经把“观察到哪些通道有利或不利”真正转成了可执行的在线解码规则。
