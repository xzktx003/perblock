# Token-Level Guided Decoding Calibration 研究报告

本报告对应 20260324 研究，目标是在 20260322、20260323、20260323-v2 三轮结果的基础上，把 calibration set 的构造从 sequence-level 后验筛样推进到解码期间的在线引导。

当前文档已完成正式结果回填。结论先行：本轮 token-level online guidance 在方法上完成了从 sequence-level reranking 到 decoding-time guidance 的推进，但在 Qwen3-0.6B 的闭环量化效果上明显退步，没有复现 20260323-v2 的接近 FP 表现。

## 1. 研究目标

前三轮研究提供了三条连续线索：

1. 20260322 说明 first-block 梯度“典型性”与跨域量化稳健性有关。
2. 20260323 说明真正有效的不是单层强度，而是 all-block 响应形状与衰减曲线。
3. 20260323-v2 说明即使不依赖外部校准域，也可以先自生成，再用 sequence-level all-block metric 做筛样，获得几乎追平 FP 的量化效果。

这轮研究进一步追问：

> 如果整句生成完再筛样是有效的，那么能否把这种 metric 直接前移到解码过程，使得模型在生成每一个 chunk 时，就朝着“量化泛化更好、block 梯度传播更强且衰减更慢”的方向搜索？

本轮的目标分成四项：

1. 在研究目录下建立 20260324 新实验闭环，所有代码和结果独立保存。
2. 把 sequence-level logits-geometry fusion 推进到 token-level / chunk-level guided decoding。
3. 给 metric 与 logits 的融合提供明确的概率化解释，而不是经验加减乘除。
4. 先在 Qwen3-0.6B 上验证量化收益，再决定是否继续外推到 Qwen3-1.7B 与 Llama-3.2-1B-Instruct。

## 2. 与前三轮的关系

### 2.1 20260322：first-block pool matching

20260322 使用 whole-model loss 反传到第一个 block 输入处的梯度 profile，得到 pool-center / strength-match 之类的 sequence-level 典型性指标，并据此构造了 poolmatch calibration set。

闭环结果是：

$$
\Delta_{\mathrm{CE}}(\text{poolmatch}, \mathrm{FP}) = 0.0294
$$

它显著优于当时最好的单域校准集，说明“梯度几何中心”确实能指导 calibration data 选择。

### 2.2 20260323：all-block profile

20260323 把观测对象从 first-block 扩展到整个 decoder stack 的 28 个 block 输入梯度强度，说明真正稳定的量化校准样本不只是“第一层反应大”，而是：

1. 总体响应强度较高。
2. 响应在更多 block 上可传播。
3. 对数响应曲线衰减更慢、起伏更平滑。

pool_center mixed set 在 8 个外部任务 sampled 评测上达到：

$$
\mathrm{mean\ score}=0.3730
$$

优于所有单域量化模型。

### 2.3 20260323-v2：data-free self-generated + sequence-level reranking

20260323-v2 进一步说明，即使没有现成 calibration data，也可以先让模型自生成 160 条完整 512-token 序列，再用 sequence-level all-block + logprob 融合分数做筛样，得到 128 条 self_guided calibration。

闭环结果几乎追平 FP：

$$
\mathrm{mean\ score}(\text{self\_guided})=0.4289,\quad
\mathrm{mean\ score}(\mathrm{FP})=0.4299
$$

这轮工作是本次 token-level guided decoding 的直接前置。

### 2.4 20260324：从 reranking 到 decoding-time guidance

前三轮仍有一个共同限制：

> 好样本是生成完或收集完之后才被识别出来的。

而本轮方法试图把“识别”变成“引导”：

1. 不再先生成完整句子集合。
2. 每生成固定长度 chunk 后，就估计当前 beam prefix 的局部 all-block 响应。
3. 在 beam search 过程中在线重排序，从而把句子生长轨迹拉向更适合量化校准的方向。

## 3. 方法设计

### 3.1 记号

设自回归模型为 $p_\theta$，当前 beam prefix 为：

$$
y_{1:t} = (y_1, y_2, \dots, y_t)
$$

每经过一个固定长度 chunk，定义该 chunk 的局部损失：

$$
\mathcal{L}_{\mathrm{chunk}}(y_{1:t})
= -\frac{1}{m}\sum_{i=t-m+1}^{t} \log p_\theta(y_i \mid y_{<i})
$$

其中 $m$ 是 chunk size。本轮主实验使用固定 chunk 长度，目的是在引导强度和额外 backward 开销之间取得平衡。

记第 $l$ 个 block 输入 hidden state 为 $h_l(y_{1:t})$，则对应的局部响应定义为：

$$
s_l(y_{1:t}) = \left\|\frac{\partial \mathcal{L}_{\mathrm{chunk}}(y_{1:t})}{\partial h_l(y_{1:t})}\right\|_2^2
$$

总响应强度：

$$
S(y_{1:t}) = \sum_{l=0}^{L-1} s_l(y_{1:t})
$$

对数响应向量：

$$
z(y_{1:t}) = \log(s(y_{1:t}) + \varepsilon)
$$

去均值并单位化后的形状向量：

$$
	ilde z(y_{1:t})
= \frac{z(y_{1:t}) - \bar z(y_{1:t})\mathbf{1}}{\|z(y_{1:t}) - \bar z(y_{1:t})\mathbf{1}\|_2}
$$

### 3.2 慢衰减指标

为了直接刻画“梯度响应强且衰减慢”的倾向，本轮不再只看总强度，还显式引入对数响应曲线对层号的线性衰减率。

设层号为 $l \in \{0, \dots, L-1\}$，拟合：

$$
z_l(y_{1:t}) \approx a + b l
$$

则定义：

$$
r_{\mathrm{decay}}(y_{1:t}) = -b
$$

其中 $r_{\mathrm{decay}}$ 越小，说明衰减越慢；越大说明曲线掉得越快。

### 3.3 不是经验加法，而是 product-of-experts

本轮的核心不是把 logprob 和 metric 简单加权，而是把 beam search 看成一个最大后验估计问题。

基础 beam posterior 可写为：

$$
q_{\mathrm{lm}}(y_{1:t}) \propto p_\theta(y_{1:t})^{1/\tau}
$$

其中 $\tau$ 是 beam posterior 的温度尺度。

另一方面，用 bootstrap chunk statistics 构造一个“量化友好几何先验” $q_g$。它由三个专家组成：

1. 形状专家：希望局部 all-block profile 接近 bootstrap 中心。
2. 强度专家：希望 log-strength 落在 bootstrap 典型区间。
3. 衰减专家：希望衰减率落在“慢衰减但不过度异常”的区间。

形状项采用 von Mises-Fisher 风格能量：

$$
\log q_{\mathrm{shape}}(y_{1:t}) \propto \kappa \cos(\tilde z(y_{1:t}), c)
$$

其中 $c$ 是 bootstrap 中心，$\kappa$ 是集中参数。

强度项采用 log-normal 近似：

$$
\log q_{\mathrm{strength}}(y_{1:t})
= \log \mathcal{N}(\log S(y_{1:t}); \mu_S, \sigma_S^2)
$$

衰减项采用 normal 近似：

$$
\log q_{\mathrm{decay}}(y_{1:t})
= \log \mathcal{N}(r_{\mathrm{decay}}(y_{1:t}); \mu_r, \sigma_r^2)
$$

于是完整的 product-of-experts posterior 为：

$$
q_{\mathrm{poe}}(y_{1:t})
\propto
q_{\mathrm{lm}}(y_{1:t})
\cdot
q_{\mathrm{shape}}(y_{1:t})^{\alpha}
\cdot
q_{\mathrm{strength}}(y_{1:t})^{\beta}
\cdot
q_{\mathrm{decay}}(y_{1:t})^{\gamma}
$$

因此 beam 重排序分数是：

$$
\log q_{\mathrm{poe}}(y_{1:t})
=
\frac{1}{\tau} \log p_\theta(y_{1:t})
+ \alpha \kappa \cos(\tilde z(y_{1:t}), c)
+ \beta \log \mathcal{N}(\log S(y_{1:t}); \mu_S, \sigma_S^2)
+ \gamma \log \mathcal{N}(r_{\mathrm{decay}}(y_{1:t}); \mu_r, \sigma_r^2)
+ C
$$

这就是本轮所谓的 logits-geometry fusion 的严格解释：

> 不是人为相加，而是在语言模型 posterior 上叠加一个量化友好的几何后验。

### 3.4 在线重排机制

本轮主流程如下：

1. 用短随机 prefix 提供多样性起点。
2. 在 chunk 内按 beam posterior 正常扩展。
3. 每完成一个 chunk，就对当前 beam prefix 计算一次局部 all-block 响应。
4. 用上面的 PoE posterior 对 beam 累积分数做一次重排。
5. 继续下一 chunk，直到生成完整 512-token 序列。

因此，校准文本是在生成时被引导出来的，而不是事后从候选池中筛出来的。

## 4. 消融设计

为了验证融合方式本身，而不是只验证“加了某个经验分数”，本轮至少比较以下几种在线策略：

1. `lm_only`：纯 beam search，不引入梯度引导。
2. `poe_shape`：只保留形状专家。
3. `poe_shape_strength`：形状 + 强度。
4. `poe_full`：形状 + 强度 + 慢衰减。

消融分两层：

1. 在线生成层面：比较生成序列的 mean logprob、mean chunk bonus、局部强度与衰减统计。
2. 闭环量化层面：选择表现最好的融合方式进入正式 0.6B 量化与外部评测。

## 5. 实验设置

### 5.1 当前主实验

- 基础模型：/data02/datasets/Qwen3-0.6B
- 环境：calib_bench
- 目标校准集：128 条，长度精确对齐为 512 token
- 在线引导：chunk-level local backward + beam reranking
- 正式生成策略：`poe_full`
- 正式生成参数：`num_beams=2`，`chunk_size=128`，`bootstrap_sequences=8`，`bootstrap_length=128`
- 反重复约束：`repetition_penalty=1.08`，`no_repeat_ngram_size=6`
- 正式生成结果：128 条序列共尝试 322 次，耗时 7750.9 秒，mean sequence logprob = -1.9490，mean chunk guidance bonus = 2.5954
- bootstrap 统计：`log_strength_mean=2.1390`，`log_strength_std=0.9161`，`decay_mean=0.3308`，`decay_std=0.0292`
- 量化配置：AutoRound `W4A16`，`nsamples=128`，`seqlen=512`，`iters=200`，`batch_size=8`
- 量化结果：Qwen3-0.6B 在 142.4 秒内完成量化，196/197 个可量化层成功量化，未量化层仅 `lm_head`

### 5.2 外部评测集

延续 20260323 与 20260323-v2 的 8 个外部任务：

- arc_easy
- arc_challenge
- pubmedqa
- medqa
- ceval_computer_network
- ceval_college_physics
- cmmlu_astronomy
- cmmlu_machine_learning

本轮将每个任务样本数扩充到 100 以上，并把单任务运行时控制在可接受范围内。正式结果部分将记录：

1. 每任务样本数：统一扩充到 120。
2. FP 模型平均单任务耗时：2.37 秒，最慢任务 3.36 秒。
3. 量化模型平均单任务耗时：5.15 秒，最慢任务 6.95 秒。

## 6. 正式结果与分析

### 6.1 8 任务 120 样本正式结果

本轮正式评测比较 FP 与 `poe_full` 量化模型，结果如下：

| 模型 | mean score | mean gap vs FP | mean task time (s) | max task time (s) |
| --- | --- | --- | --- | --- |
| FP | 0.4383 | 0.0000 | 2.37 | 3.36 |
| 20260324 `poe_full` | 0.3577 | -0.0805 | 5.15 | 6.95 |

分任务结果如下：

| 任务 | FP | `poe_full` | gap |
| --- | --- | --- | --- |
| arc_easy | 0.5083 | 0.4167 | -0.0917 |
| arc_challenge | 0.3833 | 0.2917 | -0.0917 |
| pubmedqa | 0.7750 | 0.5000 | -0.2750 |
| medqa | 0.3333 | 0.2833 | -0.0500 |
| ceval_computer_network | 0.3684 | 0.4211 | +0.0526 |
| ceval_college_physics | 0.4211 | 0.3158 | -0.1053 |
| cmmlu_astronomy | 0.3250 | 0.3083 | -0.0167 |
| cmmlu_machine_learning | 0.3917 | 0.3250 | -0.0667 |

可以看到，本轮方法只在 `ceval_computer_network` 上略有提升，其余 7 个任务均弱于 FP，其中 `pubmedqa` 跌幅最大。

### 6.2 与前三轮最佳结果对比

将本轮结果与前三轮最佳方案并列，得到：

| 研究 | 最佳方法 | mean score / 核心指标 | 相对 FP |
| --- | --- | --- | --- |
| 20260322 | poolmatch | mean CE gap vs FP = 0.0294 | 第一轮以 CE gap 为主，不直接可比准确率 |
| 20260323 | pool_center | 0.3730 | -0.0569 |
| 20260323-v2 | self_guided | 0.4289 | -0.0010 |
| 20260324 | `poe_full` | 0.3577 | -0.0805 |

因此，20260324 虽然在方法形式上更“在线”，但闭环效果不仅没有超过 20260323-v2，甚至低于 20260323 的 `pool_center`。

### 6.3 失败模式分析

本轮最重要的负面结论不是“PoE 理论不成立”，而是：

1. 在线引导确实改变了生成轨迹，但改变方向过强地偏向了某类高梯度、慢衰减的局部模式。
2. 这些模式在长序列自生成时容易演化成 instruction/QA 模板化和重复性文本。
3. 即使加入 `repetition_penalty` 与 `no_repeat_ngram_size`，也只能部分缓解表层重复，不能根治分布坍缩。
4. 一旦生成分布本身退化，后续量化看到的校准集就不再代表真实推理分布，于是外部任务表现整体下滑。

换言之，20260323-v2 的 sequence-level reranking 之所以强，关键并不只是 metric 本身，而是它保留了“先生成多样候选、再做全局筛选”的缓冲层；本轮直接把几何先验塞进解码搜索，削弱了这种多样性缓冲。

### 6.4 效率分析

从候选利用率看，20260324 不再需要先构造一个完整候选池，再离线对全部完整序列打分；保留下来的 128 条样本都是在线引导直接得到的。

但从 wall-clock 看，本轮正式生成耗时 7750.9 秒，远高于“先生成再筛选”的轻量后处理预期，原因是每个 chunk 都引入一次局部 backward。也就是说：

1. 20260324 提高了在线候选利用率。
2. 但它没有带来时间效率优势。
3. 在效果还明显退步的情况下，这一额外开销目前没有被收益抵消。

## 7. 与前三轮的对比框架

本轮已经按下面四类基线完成比较：

1. 20260322：poolmatch，比较 CE gap vs FP。
2. 20260323：pool_center / prior_free，比较 sampled 外部任务 mean score。
3. 20260323-v2：self_guided / self_prior_free / self_random，比较 data-free sequence-level reranking。
4. 20260324：online token-level guided decoding，比较闭环量化效果与校准集构建路径。

当前已知前三轮关键数字为：

| 研究 | 最佳方法 | 核心指标 |
| --- | --- | --- |
| 20260322 | poolmatch | mean CE gap vs FP = 0.0294 |
| 20260323 | pool_center | external mean score = 0.3730 |
| 20260323-v2 | self_guided | external mean score = 0.4289 |
| 20260324 | poe_full | external mean score = 0.3577 |

比较结论很直接：

1. 如果目标是闭环量化效果，20260323-v2 仍然是目前最优方案。
2. 如果目标是验证“在线几何先验能否直接指导解码”，答案是可以，但当前实现会显著恶化生成分布。
3. 因而 20260324 更像一次重要的负面实验：它证明了 metric 前移到 decoding 阶段并不自动带来更好的 calibration quality。

## 8. 当前产物

- guided_decoding_calibration.py: 在线引导解码主脚本
- quantize_calib_dataset.py: 量化脚本
- evaluate_external_lm_tasks.py: 外部评测脚本

## 9. 结论与下一步

本轮已经完成以下闭环：

1. 完成 `poe_full` 正式 128x512 online-guided calibration 生成。
2. 完成 Qwen3-0.6B 的 W4A16 量化。
3. 完成 8 个外部任务、120 样本/任务的正式评测。
4. 完成与 20260322、20260323、20260323-v2 的主结论对比。

基于当前结果，下一步不建议直接扩展到 Qwen3-1.7B 或 Llama-3.2-1B-Instruct，而应先在 0.6B 上解决以下问题：

1. 把在线引导从“每个 chunk 都硬重排”改成“候选池生成 + 轻量在线约束 + 末端 reranking”的混合式方案。
2. 对 `lm_only`、`poe_shape`、`poe_shape_strength` 做更小规模但完整的生成-量化消融，确认问题究竟来自 shape expert、strength/decay expert，还是来自在线干预本身。
3. 为生成质量增加更强的约束，例如最小熵、多样性约束、模板惩罚或前缀任务混合，而不是只靠重复惩罚。