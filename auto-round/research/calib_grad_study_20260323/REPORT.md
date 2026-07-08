# 全网 Block 输入梯度响应驱动的校准集研究

## 1. 研究目标

本研究延续 20260322 的 first-block 梯度分析，但把观测对象升级为 Qwen3-0.6B 整个 decoder stack 的每一个 block 输入梯度强度。目标有三项：

1. 更细粒度地刻画不同校准域样本在 28 个 decoder block 上的梯度传播形态。
2. 基于这种形态设计可复现的筛样 metric，并构造 mixed calibration set。
3. 验证这种梯度响应驱动的 mixed set 是否比单一领域校准集具有更强的量化后泛化能力。

全部实验均在 calib_bench 环境中完成，代码与结果统一保存在当前目录下。

## 2. 实验配置

- 基础模型：/data02/datasets/Qwen3-0.6B
- 模型结构：Qwen3ForCausalLM，28 个 decoder block
- 量化方式：AutoRound，W4A16
- 校准源域：wiki、gsm8k、mmlu、humaneval、gpqa
- 外部鲁棒评测任务：arc_easy、arc_challenge、pubmedqa、medqa、ceval_computer_network、ceval_college_physics、cmmlu_astronomy、cmmlu_machine_learning
- 外部评测预算：每个任务抽样 20 条离线缓存样本

相关脚本：

- 梯度采集：./compute_all_block_gradients.py
- 样本筛选：./build_gradient_selected_mixed_sets.py
- 量化：./quantize_calib_dataset.py
- 外部评测：./evaluate_external_lm_tasks.py
- 汇总出图：./summarize_study.py

## 3. 数学定义

记第 $l$ 个 decoder block 的输入 hidden state 为 $h_l(x)$，语言模型训练损失为 $\mathcal{L}(x)$。对样本 $x$ 定义 block 输入梯度强度：

$$
s_l(x)=\left\|\frac{\partial \mathcal{L}(x)}{\partial h_l(x)}\right\|_2^2,\quad l=0,1,\ldots,L-1
$$

其中本实验 $L=28$。总响应强度定义为：

$$
S(x)=\sum_{l=0}^{L-1}s_l(x)
$$

归一化 block 响应分布为：

$$
p_l(x)=\frac{s_l(x)}{S(x)}
$$

于是可以得到两个描述样本梯度传播形态的核心量：

1. 响应熵占比

$$
H_{\mathrm{ratio}}(x)=\frac{-\sum_l p_l(x)\log p_l(x)}{\log L}
$$

2. 有效 block 覆盖率

$$
B_{\mathrm{eff}}(x)=\frac{\exp\left(-\sum_l p_l(x)\log p_l(x)\right)}{L}
$$

这两个量都在回答同一个问题：梯度是否只集中在最前几层，还是能向更多 block 扩散。

另外，为了表征层间变化平滑度，记 $z_l(x)=\log(s_l(x)+\varepsilon)$，则二阶差分定义为：

$$
\Delta^2 z_l(x)=z_{l+2}(x)-2z_{l+1}(x)+z_l(x)
$$

对应的平滑项为：

$$
R_{\mathrm{smooth}}(x)=\exp\left(-\frac{1}{L-2}\sum_{l=0}^{L-3}|\Delta^2 z_l(x)|\right)
$$

### 3.1 Pool-center metric

把对数响应向量去均值并单位化：

$$
\tilde z(x)=\frac{z(x)-\bar z(x)\mathbf 1}{\|z(x)-\bar z(x)\mathbf 1\|_2}
$$

对所有候选样本求形状中心 $c$，然后定义：

$$
\mathrm{score}_{\mathrm{pool}}(x)=\cos(\tilde z(x),c)\cdot \exp\left(-|\log S(x)-\mu_{\log S}|\right)
$$

其中 $\mu_{\log S}$ 是候选池总强度对数均值。这个分数偏向选择“梯度形状更典型、总强度也更接近总体中心”的样本。

### 3.2 Prior-free metric

不依赖任何候选池中心，只使用样本自身响应定义：

$$
\mathrm{score}_{\mathrm{prior-free}}(x)=\frac{S(x)}{1+S(x)}\cdot B_{\mathrm{eff}}(x)\cdot R_{\mathrm{smooth}}(x)
$$

它偏向选择“总响应强、覆盖更广、层间变化更平滑”的样本，因此更强调单样本自身的梯度可传播性。

## 4. 全网梯度统计

五个校准域的总体统计如下：

| 数据集 | mean total strength | mean entropy ratio | mean effective-block ratio |
| --- | ---: | ---: | ---: |
| wiki | 8.8713 | 0.0864 | 0.0477 |
| gsm8k | 16.4967 | 0.1158 | 0.0527 |
| mmlu | 11.7779 | 0.0921 | 0.0486 |
| humaneval | 3.7763 | 0.1243 | 0.0542 |
| gpqa | 10.1064 | 0.1069 | 0.0511 |

核心现象有三点：

1. 所有域都呈现极强的前层集中现象。第 0 个 block 输入平均独占了 93.12% 到 95.57% 的总梯度能量。
2. 尾部层仍然保留稳定但极弱的区分信号。第 20 到 27 个 block 的总占比只有 $4.2\times10^{-5}$ 到 $1.45\times10^{-4}$。
3. 域间差异主要不在“是否首层主导”，而在“首层之后衰减得有多快”。gsm8k 的总强度最大，但 humaneval 的熵和有效覆盖率更高，说明代码样本更容易把梯度扩散到更深层。

这意味着：只看 first-block 强度会丢掉“衰减曲线形状”的信息，而整网 block-profile 可以把“强响应但极度前层集中”和“强响应且较均匀扩散”区分开来。

## 5. 两种筛样策略的行为差异

### 5.1 Pool-center

选中 128 条候选样本时，各域分布为：

- wiki: 40
- gsm8k: 30
- gpqa: 28
- mmlu: 25
- humaneval: 5

对应样本平均统计：

- 平均 pool-center score: 0.92895
- 平均响应熵占比: 0.10447
- 平均有效覆盖率: 0.05071
- 平均总强度: 7.51796

这个结果说明 pool-center 策略会主动压制极端强响应样本，转而保留“响应形状稳定、接近池中心”的典型样本。

### 5.2 Prior-free

选中 128 条候选样本时，各域分布为：

- gsm8k: 40
- gpqa: 40
- mmlu: 33
- humaneval: 8
- wiki: 7

对应样本平均统计：

- 平均 prior-free score: 0.03732
- 平均响应熵占比: 0.11574
- 平均有效覆盖率: 0.05265
- 平均总强度: 13.08889

prior-free 明显偏向高强度、高覆盖样本，因此会更积极地吸收 gsm8k 与 gpqa 这类高响应数据。

## 6. 量化预算与有效窗口数

虽然两种 mixed set 都按 128 条文本导出，但由于原始文本长度不均匀，真正可形成的 512-token 校准窗口数不同：

| 校准集 | 文本条数 | 总 token 数 | 可形成的完整 512-token 窗口 |
| --- | ---: | ---: | ---: |
| pool_center_mix128 | 128 | 55959 | 109 |
| prior_free_mix128 | 128 | 42875 | 83 |

这意味着本轮量化比较实际上是在“相同条数、不同 token 预算”下完成的。这个限制不会改变梯度分析结论，但会影响量化绝对精度，尤其对 prior-free 更不利。

## 7. 外部鲁棒评测结果

评测文件：./results/external_eval/external_eval_full_limit20.json

8 个外部任务上的平均准确率如下：

| 模型 | mean score | mean gap vs FP |
| --- | ---: | ---: |
| fp | 0.4299 | 0.0000 |
| pool_center | 0.3730 | -0.0569 |
| gsm8k | 0.3530 | -0.0770 |
| mmlu | 0.3296 | -0.1003 |
| prior_free | 0.3158 | -0.1141 |
| wiki | 0.2977 | -0.1322 |
| gpqa | 0.2977 | -0.1322 |
| humaneval | 0.2776 | -0.1523 |

最关键的结论：

1. pool_center 是所有量化模型里的最佳者，mean score = 0.3730。
2. pool_center 相比五个单域量化模型的平均 mean score 高出 0.0619。
3. pool_center 相比最强单域基线 gsm8k 仍高出 0.0201。
4. prior_free 的整体均值只略高于五个单域均值 0.0047，但它在 cmmlu_machine_learning 上取得了单任务最优，在 ceval_computer_network 上与最佳单域并列。

因此，本轮实验支持下面这个更精确的结论：

> 基于全网 block 输入梯度形状的 mixed calibration set，尤其是 pool-center 策略，在跨 8 个外部任务的平均泛化表现上优于任何单一领域校准集。

这比“所有梯度驱动策略都全面优于单域”更符合实验事实，也更严谨。

### 7.1 每任务观察

- pool_center 在 pubmedqa 上达到 0.95，与最佳单域持平。
- pool_center 在 ceval_college_physics 和 cmmlu_astronomy 上与最佳单域并列。
- prior_free 在 cmmlu_machine_learning 上达到 0.45，优于最强单域 0.35。
- prior_free 在高难知识任务上有一定长尾优势，但因为 token 预算更低，整体均值被明显拉低。

## 8. 机制解释

为什么 pool-center 能在整体上优于单域？

从上面的定义看，量化校准的根本目的是让校准样本诱导出的 Hessian 近似和真实部署分布尽可能接近。虽然我们没有直接估计 Hessian，但输入梯度强度分布 $s_l(x)$ 提供了一个低成本代理：

1. $S(x)$ 刻画样本对整体参数更新的驱动力大小。
2. $p_l(x)$ 刻画这种驱动力如何在不同层之间分配。
3. $\tilde z(x)$ 则保留了层间相对形状，而去掉绝对尺度偏置。

因此，选取更接近候选池中心的样本，等价于尽量逼近“跨域平均梯度传播形状”。当量化参数在这种更接近总体均值的校准分布上被拟合时，它自然不容易过度偏向某一个单域，从而在外部任务上更稳。

prior-free 方法的逻辑不同。它不试图拟合总体均值，而是优先选取“单样本自身就具有较强、较广、较平滑响应”的数据。这种策略更容易挑中高信息密度样本，但也更容易因为文本更短、域分布更尖锐而在有限 token 预算下牺牲稳定性。

## 9. 图表索引

- 平均 log 梯度热图：./results/summary/block_mean_log_strength_heatmap.png
- 变异系数热图：./results/summary/block_response_cv_heatmap.png
- 归一化响应热图：./results/summary/block_normalized_response_heatmap.png
- 二阶差分热图：./results/summary/block_second_difference_heatmap.png
- 层级响应折线图：./results/summary/block_profile_lines.png
- 双 metric 散点图：./results/summary/selection_score_scatter.png
- 外部任务相对差距热图：./results/summary/external_task_relative_gap_heatmap.png
- 外部泛化排名柱状图：./results/summary/external_generalization_ranking.png
- 汇总指标：./results/summary/summary_metrics.json

## 10. 最终结论

本次研究得到三个稳定结论：

1. Qwen3-0.6B 的输入梯度响应在所有域上都高度集中于最前层，但不同域在“后续衰减曲线”上有稳定差异，因此整网 block-profile 比 first-block 标量更有辨识力。
2. 基于整网梯度形状构造 mixed calibration set 是有效的，其中 pool-center 策略最稳定。
3. 在 8 个外部任务的 sampled 评测中，pool_center mixed 校准模型取得了所有量化模型中的最佳平均表现，并优于每一个单域量化基线。

## 11. 局限与下一步

本轮最主要的限制是 mixed set 的真实 token 预算没有完全对齐，导致 prior_free 只形成了 83 个完整 512-token 窗口，pool_center 形成了 109 个窗口。下一步应直接把筛样目标改成“固定 token 预算下的最优梯度覆盖”，而不是“固定文本条数下的筛样”。

如果补做这一版预算对齐实验，prior-free 的表现很可能会更接近它在单任务上展现出的潜力上限。